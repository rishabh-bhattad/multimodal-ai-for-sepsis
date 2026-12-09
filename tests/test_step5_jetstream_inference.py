"""Unit tests for Jetstream2 Qwen3.8-27B zero-shot and few-shot inference."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pandas as pd
import pytest

from src.step5_evaluation import PREDICTION_COLUMNS
from src.step5_jetstream_inference import (
    build_messages,
    extract_chat_sepsis_probability,
    query_jetstream_stay,
    run_inference_mode,
    select_few_shot_exemplars,
)


def _fake_choice(top_logprobs: list[dict[str, object]], text: str = "Non-Sepsis") -> dict:
    return {
        "message": {"role": "assistant", "content": text},
        "logprobs": {
            "content": [
                {
                    "token": top_logprobs[0]["token"],
                    "logprob": top_logprobs[0]["logprob"],
                    "top_logprobs": top_logprobs,
                }
            ]
        },
    }


def test_extract_probability_uses_logsumexp_over_prefixes():
    choice = _fake_choice([
        {"token": "Non", "logprob": -0.3},
        {"token": "S", "logprob": -1.3},
        {"token": "Se", "logprob": -6.3},
        {"token": "Ins", "logprob": -8.0},
    ])
    prob, diag = extract_chat_sepsis_probability(choice)
    expected_pos = math.log(math.exp(-1.3) + math.exp(-6.3))
    expected_neg = -0.3
    expected_prob = 1.0 / (1.0 + math.exp(expected_neg - expected_pos))
    assert math.isclose(prob, expected_prob, rel_tol=1e-6)
    assert diag["pos_matched"] == 2
    assert diag["neg_matched"] == 1


def test_extract_probability_fallback_when_one_class_outside_top5():
    choice = _fake_choice([
        {"token": "Non", "logprob": -0.01},
        {"token": "N", "logprob": -5.0},
    ])
    prob, diag = extract_chat_sepsis_probability(choice)
    assert 0.0 <= prob < 0.05
    assert diag["pos_matched"] == 0
    assert diag["neg_matched"] == 2


def test_select_few_shot_exemplars_balanced_and_deterministic():
    train = [
        {"stay_id": i, "subject_id": 100 + i, "label": i % 2,
         "prompt_text": f"stay {i}", "target_completion": "Sepsis" if i % 2 else "Non-Sepsis"}
        for i in range(10)
    ]
    ex1 = select_few_shot_exemplars(train, n_per_class=1, seed=42)
    ex2 = select_few_shot_exemplars(train, n_per_class=1, seed=42)
    assert ex1 == ex2
    assert [e["label"] for e in ex1] == [1, 0]

    msgs = build_messages("target stay", ex1)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[-1]["content"] == "target stay"


def test_run_inference_mode_writes_parquet_and_resumes(tmp_path: Path, monkeypatch):
    dataset = {
        "train": [
            {"stay_id": 1, "subject_id": 10, "label": 1, "prompt_text": "tr1", "target_completion": "Sepsis"},
            {"stay_id": 2, "subject_id": 11, "label": 0, "prompt_text": "tr2", "target_completion": "Non-Sepsis"},
        ],
        "validation": [
            {"stay_id": 3, "subject_id": 12, "label": 1, "prompt_text": "val1", "target_completion": "Sepsis"},
            {"stay_id": 4, "subject_id": 13, "label": 0, "prompt_text": "val2", "target_completion": "Non-Sepsis"},
        ],
        "test": [
            {"stay_id": 5, "subject_id": 14, "label": 1, "prompt_text": "test1", "target_completion": "Sepsis"},
            {"stay_id": 6, "subject_id": 15, "label": 0, "prompt_text": "test2", "target_completion": "Non-Sepsis"},
        ],
    }

    calls = []

    def fake_query(client, **kwargs):
        calls.append(kwargs["messages"])
        return 0.75, {"generated_token": "S", "pos_logprob": -0.3, "neg_logprob": -1.4,
                      "pos_matched": 1, "neg_matched": 1}

    monkeypatch.setattr("src.step5_jetstream_inference.query_jetstream_stay", fake_query)

    pred_path = run_inference_mode(
        dataset=dataset,
        mode="few_shot",
        output_dir=tmp_path,
        api_base="https://example.invalid/v1",
        model="qwen-3.8-27b",
        api_key=None,
        n_shots_per_class=1,
        shot_seed=42,
        concurrency=2,
        timeout_seconds=10.0,
        smoke=True,
        smoke_size=10,
    )
    assert len(calls) == 4
    assert all(len(m) == 5 for m in calls)  # 2 exemplars (4 turns) + 1 target turn

    df = pd.read_parquet(pred_path)
    assert tuple(df.columns) == PREDICTION_COLUMNS
    assert set(df["split"]) == {"val", "test"}
    assert len(df) == 4

    # Re-running should resume from cache with zero new API calls.
    calls.clear()
    run_inference_mode(
        dataset=dataset,
        mode="few_shot",
        output_dir=tmp_path,
        api_base="https://example.invalid/v1",
        model="qwen-3.8-27b",
        api_key=None,
        n_shots_per_class=1,
        shot_seed=42,
        concurrency=2,
        timeout_seconds=10.0,
        smoke=True,
        smoke_size=10,
    )
    assert len(calls) == 0


def test_query_jetstream_stay_retries_on_429_with_retry_after(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(200, json={"choices": [_fake_choice([
            {"token": "S", "logprob": -0.2},
            {"token": "Non", "logprob": -2.0},
        ])]})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        prob, _ = query_jetstream_stay(
            client,
            api_base="https://example.invalid/v1",
            model="qwen-3.8-27b",
            messages=[{"role": "user", "content": "hi"}],
            max_retries=3,
            backoff_seconds=0.01,
        )
    assert attempts["n"] == 2
    assert 0.8 < prob < 0.95
