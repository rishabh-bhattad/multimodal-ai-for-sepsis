"""Zero-shot and few-shot inference on Qwen3.8-27B via Jetstream2 Inference Service.

Reuses the prepared Hugging Face datasets from earlier pipeline stages
(identical stays, prompts, labels, and patient-level splits) without
fine-tuning, extracts calibrated-free binary logprob scores, and compares
against the completed fine-tuned 8B models and XGBoost baseline.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Mapping, Sequence

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.step5_evaluation import PREDICTION_COLUMNS, _test_predictions
from src.step5_posthoc_analysis import (
    VARIANTS as BASELINE_VARIANTS,
    operating_metrics,
    paired_comparisons,
    select_threshold,
    write_json,
)

DEFAULT_API_BASE = "https://llm.jetstream-cloud.org/qwen-3.8-27b/v1"
DEFAULT_MODEL = "qwen-3.8-27b"
DEFAULT_BASELINE_SUITE = config.DATA_INTERIM / "step5_results" / "corrected_12k_full_02"
DEFAULT_DATASET_DIR = DEFAULT_BASELINE_SUITE / "datasets" / "trag"
DEFAULT_OUTPUT_DIR = config.DATA_INTERIM / "step5_results" / "qwen27b_jetstream"

POS_LABEL = config.STEP4_TARGET_COMPLETION_POSITIVE  # "Sepsis"
NEG_LABEL = config.STEP4_TARGET_COMPLETION_NEGATIVE  # "Non-Sepsis"
POS_PREFIXES = tuple(POS_LABEL[:i] for i in range(1, len(POS_LABEL) + 1))
NEG_PREFIXES = tuple(NEG_LABEL[:i] for i in range(1, len(NEG_LABEL) + 1))


def _logsumexp(values: Sequence[float]) -> float:
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def select_few_shot_exemplars(
    train_dataset: Any,
    n_per_class: int = 1,
    seed: int = config.RANDOM_SEED,
    max_chars: int = 6000,
) -> list[dict[str, Any]]:
    """Deterministically select balanced exemplar stays from the train split only."""
    if n_per_class < 1:
        raise ValueError("n_per_class must be at least 1 for few-shot inference")
    rng = random.Random(seed)
    by_label: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for row in train_dataset:
        label = int(row["label"])
        if label in by_label and len(row["prompt_text"]) <= max_chars:
            by_label[label].append({
                "stay_id": int(row["stay_id"]),
                "subject_id": int(row["subject_id"]),
                "label": label,
                "prompt_text": row["prompt_text"],
                "target_completion": row["target_completion"],
            })
    # Fall back to unconstrained lengths if needed.
    for label in (0, 1):
        if len(by_label[label]) < n_per_class:
            by_label[label] = [
                {
                    "stay_id": int(row["stay_id"]),
                    "subject_id": int(row["subject_id"]),
                    "label": int(row["label"]),
                    "prompt_text": row["prompt_text"],
                    "target_completion": row["target_completion"],
                }
                for row in train_dataset
                if int(row["label"]) == label
            ]
        if len(by_label[label]) < n_per_class:
            raise ValueError(f"Not enough training examples for label {label}")

    chosen_pos = rng.sample(by_label[1], n_per_class)
    chosen_neg = rng.sample(by_label[0], n_per_class)
    exemplars: list[dict[str, Any]] = []
    for pos_ex, neg_ex in zip(chosen_pos, chosen_neg):
        exemplars.append(pos_ex)
        exemplars.append(neg_ex)
    return exemplars


def build_messages(
    prompt_text: str,
    exemplars: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, str]]:
    """Build OpenAI chat messages for zero-shot or multi-turn few-shot inference."""
    messages: list[dict[str, str]] = []
    for ex in exemplars:
        messages.append({"role": "user", "content": str(ex["prompt_text"])})
        messages.append({"role": "assistant", "content": str(ex["target_completion"])})
    messages.append({"role": "user", "content": prompt_text})
    return messages


def extract_chat_sepsis_probability(
    choice_payload: Mapping[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Extract binary sepsis probability from vLLM chat completion first-token logprobs."""
    logprobs_block = choice_payload.get("logprobs") or {}
    content_lps = logprobs_block.get("content") or []
    message = choice_payload.get("message") or {}
    generated_text = (message.get("content") or "").strip()

    if not content_lps:
        raise ValueError("Missing logprobs.content in completion response")

    first_tok = content_lps[0]
    top_lps = first_tok.get("top_logprobs") or []
    if not top_lps:
        tok = first_tok.get("token")
        lp = first_tok.get("logprob")
        if tok is not None and lp is not None:
            top_lps = [{"token": tok, "logprob": lp}]
        else:
            raise ValueError("Missing top_logprobs in first generated token")

    pos_lps: list[float] = []
    neg_lps: list[float] = []
    all_lps: list[float] = []
    for entry in top_lps:
        tok = str(entry.get("token", "")).strip()
        lp = float(entry["logprob"])
        all_lps.append(lp)
        if tok in POS_PREFIXES:
            pos_lps.append(lp)
        elif tok in NEG_PREFIXES:
            neg_lps.append(lp)

    if not pos_lps and not neg_lps:
        raise ValueError(
            f"Neither Sepsis nor Non-Sepsis prefix found in top_logprobs: "
            f"{[e.get('token') for e in top_lps]} (generated={generated_text!r})"
        )

    remaining_mass = max(1e-12, 1.0 - sum(math.exp(lp) for lp in all_lps))
    fallback_lp = min(min(all_lps) - 1.0, math.log(remaining_mass))

    pos_score = _logsumexp(pos_lps) if pos_lps else fallback_lp
    neg_score = _logsumexp(neg_lps) if neg_lps else fallback_lp
    prob = 1.0 / (1.0 + math.exp(neg_score - pos_score))
    prob = max(0.0, min(1.0, float(prob)))

    diagnostics = {
        "generated_token": first_tok.get("token"),
        "pos_logprob": pos_score,
        "neg_logprob": neg_score,
        "pos_matched": len(pos_lps),
        "neg_matched": len(neg_lps),
    }
    return prob, diagnostics


class _RequestPacer:
    """Thread-safe minimum interval and shared 429 cooldown across workers."""

    def __init__(self, min_interval: float = 0.0) -> None:
        self._min_interval = max(0.0, float(min_interval))
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait_turn(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                if now >= self._next_allowed:
                    self._next_allowed = now + self._min_interval
                    return
                delay = self._next_allowed - now
            time.sleep(delay)

    def push_cooldown(self, seconds: float) -> None:
        with self._lock:
            target = time.monotonic() + max(0.0, float(seconds))
            if target > self._next_allowed:
                self._next_allowed = target


def _retry_delay(resp: httpx.Response | None, attempt: int, backoff_seconds: float) -> float:
    if resp is not None and resp.status_code == 429:
        retry_after = resp.headers.get("Retry-After")
        if retry_after is not None:
            try:
                return max(1.0, float(retry_after))
            except ValueError:
                pass
    return min(120.0, backoff_seconds * (2 ** attempt))


def query_jetstream_stay(
    client: httpx.Client,
    *,
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str | None = None,
    top_logprobs: int = 5,
    max_retries: int = 12,
    backoff_seconds: float = 2.0,
    pacer: _RequestPacer | None = None,
) -> tuple[float, dict[str, Any]]:
    """Query the Jetstream2 OpenAI-compatible chat completions endpoint with retries."""
    url = f"{api_base.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        if pacer is not None:
            pacer.wait_turn()
        resp: httpx.Response | None = None
        try:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"Transient HTTP {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise ValueError("Empty choices in Jetstream API response")
            return extract_chat_sepsis_probability(choices[0])
        except (httpx.TransportError, httpx.HTTPStatusError, ValueError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                delay = _retry_delay(resp, attempt, backoff_seconds)
                if pacer is not None:
                    pacer.push_cooldown(delay)
                else:
                    time.sleep(delay)
    raise RuntimeError(f"Jetstream inference failed after {max_retries} attempts: {last_exc}")


def _load_cache(cache_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    cached: dict[tuple[str, int], dict[str, Any]] = {}
    if not cache_path.exists():
        return cached
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cached[(row["split"], int(row["stay_id"]))] = row
    return cached


def _select_smoke_subset(dataset_split: Any, n_stays: int = 10) -> list[dict[str, Any]]:
    """Select a balanced smoke subset (up to n_stays) preserving both classes."""
    pos = [r for r in dataset_split if int(r["label"]) == 1][: n_stays // 2]
    neg = [r for r in dataset_split if int(r["label"]) == 0][: n_stays - len(pos)]
    subset = pos + neg
    if len(subset) < n_stays:
        seen = {int(r["stay_id"]) for r in subset}
        for r in dataset_split:
            if int(r["stay_id"]) not in seen:
                subset.append(r)
                if len(subset) >= n_stays:
                    break
    return subset


def run_inference_mode(
    *,
    dataset: Any,
    mode: str,
    output_dir: Path,
    api_base: str,
    model: str,
    api_key: str | None,
    n_shots_per_class: int,
    shot_seed: int,
    concurrency: int,
    timeout_seconds: float,
    min_interval: float = 2.0,
    smoke: bool,
    smoke_size: int = 10,
) -> Path:
    """Run zero_shot or few_shot inference on validation and test splits with resume support."""
    run_dir = output_dir / "runs" / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_path = run_dir / "predictions_cache.jsonl"

    exemplars: list[dict[str, Any]] = []
    if mode == "few_shot":
        exemplars = select_few_shot_exemplars(
            dataset["train"], n_per_class=n_shots_per_class, seed=shot_seed
        )

    split_map = (("validation", "val"), ("test", "test"))
    records: list[dict[str, Any]] = []
    eval_subjects: set[int] = set()
    for hf_split, pred_split in split_map:
        split_data = _select_smoke_subset(dataset[hf_split], smoke_size) if smoke else dataset[hf_split]
        for row in split_data:
            eval_subjects.add(int(row["subject_id"]))
            records.append({
                "stay_id": int(row["stay_id"]),
                "subject_id": int(row["subject_id"]),
                "split": pred_split,
                "label": int(row["label"]),
                "prompt_text": row["prompt_text"],
            })

    if exemplars:
        exemplar_subjects = {ex["subject_id"] for ex in exemplars}
        if exemplar_subjects & eval_subjects:
            raise ValueError("Few-shot exemplar subject_id overlaps with validation/test splits")

    cached = _load_cache(cache_path)
    pending = [r for r in records if (r["split"], r["stay_id"]) not in cached]
    print(
        f"[{mode}] total={len(records)} cached={len(cached)} pending={len(pending)} "
        f"(exemplars={len(exemplars)})",
        flush=True,
    )

    write_lock = threading.Lock()
    pacer = _RequestPacer(min_interval=min_interval)
    limits = httpx.Limits(max_connections=max(4, concurrency * 2), max_keepalive_connections=max(4, concurrency))
    if pending:
        with httpx.Client(timeout=timeout_seconds, limits=limits) as client, \
             cache_path.open("a", encoding="utf-8") as cache_fh:

            def _process(rec: dict[str, Any]) -> dict[str, Any]:
                messages = build_messages(rec["prompt_text"], exemplars)
                prob, diag = query_jetstream_stay(
                    client,
                    api_base=api_base,
                    model=model,
                    messages=messages,
                    api_key=api_key,
                    pacer=pacer,
                )
                return {
                    "stay_id": rec["stay_id"],
                    "subject_id": rec["subject_id"],
                    "split": rec["split"],
                    "label": rec["label"],
                    "sepsis_probability": prob,
                    **diag,
                }

            done = 0
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                futures = {pool.submit(_process, rec): rec for rec in pending}
                for fut in as_completed(futures):
                    result = fut.result()
                    with write_lock:
                        cache_fh.write(json.dumps(result) + "\n")
                        cache_fh.flush()
                        cached[(result["split"], int(result["stay_id"]))] = result
                        done += 1
                        if done % 50 == 0 or done == len(pending):
                            print(f"[{mode}] completed {done}/{len(pending)}", flush=True)

    ordered_rows = [
        {col: cached[(r["split"], r["stay_id"])][col] for col in PREDICTION_COLUMNS}
        for r in records
    ]
    frame = pd.DataFrame(ordered_rows)
    pred_path = run_dir / "predictions.parquet"
    tmp_pred = pred_path.with_suffix(".tmp.parquet")
    frame.to_parquet(tmp_pred, index=False)
    tmp_pred.replace(pred_path)

    write_json(run_dir / "run_config.json", {
        "mode": mode,
        "model": model,
        "api_base": api_base,
        "n_exemplars": len(exemplars),
        "exemplar_stay_ids": [ex["stay_id"] for ex in exemplars],
        "shot_seed": shot_seed if exemplars else None,
        "smoke": smoke,
        "total_stays": len(frame),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    })
    return pred_path


def evaluate_results(
    *,
    prediction_paths: Mapping[str, Path],
    output_dir: Path,
    baseline_suite: Path | None,
    n_resamples: int = 2000,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Select validation-max-F1 thresholds and run paired test comparisons."""
    comp_dir = output_dir / "comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)

    all_frames: dict[str, pd.DataFrame] = {
        name: pd.read_parquet(path) for name, path in prediction_paths.items()
    }

    if baseline_suite is not None and baseline_suite.exists():
        posthoc_dir = baseline_suite / "posthoc_analysis"
        for variant in BASELINE_VARIANTS:
            test_path = baseline_suite / "runs" / variant / "predictions.parquet"
            val_path = (
                test_path
                if variant == "xgboost"
                else posthoc_dir / f"{variant}_validation.parquet"
            )
            if test_path.exists() and val_path.exists():
                test_df = pd.read_parquet(test_path)
                test_df = test_df[test_df["split"] == "test"]
                if variant == "xgboost":
                    val_df = pd.read_parquet(val_path)
                    val_df = val_df[val_df["split"] == "val"]
                else:
                    val_df = pd.read_parquet(val_path)
                all_frames[f"baseline_{variant}"] = pd.concat([val_df, test_df], ignore_index=True)

    thresholds: dict[str, dict[str, Any]] = {}
    test_frames: dict[str, pd.DataFrame] = {}
    operating_rows: list[dict[str, Any]] = []

    for name, frame in all_frames.items():
        val_df = frame[frame["split"] == "val"]
        test_df = _test_predictions(frame).reset_index()
        sel = select_threshold(val_df["label"], val_df["sepsis_probability"])
        thresholds[name] = sel
        test_frames[name] = frame
        for policy, thr in (("fixed_0.5", 0.5), ("validation_max_f1", sel["threshold"])):
            operating_rows.append({
                "variant": name,
                "policy": policy,
                **operating_metrics(test_df["label"], test_df["sepsis_probability"], thr),
            })

    write_json(comp_dir / "frozen_thresholds.json", thresholds)
    pd.DataFrame(operating_rows).to_csv(comp_dir / "operating_points.csv", index=False)

    summary: dict[str, Any] = {
        "thresholds": thresholds,
        "operating_points": operating_rows,
        "paired_comparisons": [],
    }
    if len(test_frames) >= 2:
        selected_thr = {name: thresholds[name]["threshold"] for name in test_frames}
        pairs = paired_comparisons(test_frames, selected_thr, n_resamples=n_resamples, seed=seed)
        summary["paired_comparisons"] = pairs
        write_json(comp_dir / "paired_comparisons.json", {
            "exploratory": True,
            "calibration": "none",
            "seed": seed,
            "n_resamples": n_resamples,
            "comparisons": pairs,
        })
        pd.DataFrame(pairs).to_csv(comp_dir / "paired_comparisons.csv", index=False)

    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR,
                   help="Prepared HuggingFace DatasetDict directory (default: corrected_12k_full_02 trag)")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR,
                   help="Output directory for predictions and comparison reports")
    p.add_argument("--modes", nargs="+", choices=("zero_shot", "few_shot"),
                   default=["zero_shot", "few_shot"],
                   help="Inference modes to run")
    p.add_argument("--api-base", default=DEFAULT_API_BASE)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--api-key", default=os.environ.get("JETSTREAM_API_KEY"),
                   help="Optional Bearer token (only needed off-network via Open WebUI proxy)")
    p.add_argument("--shots-per-class", type=int, default=1,
                   help="Number of positive + negative train exemplars for few_shot (1 = 2-shot)")
    p.add_argument("--shot-seed", type=int, default=config.RANDOM_SEED)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--min-interval", type=float, default=2.0,
                   help="Minimum seconds between API requests to avoid HTTP 429 rate limits")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--baseline-suite", type=Path, default=DEFAULT_BASELINE_SUITE,
                   help="Completed baseline suite for paired comparison")
    p.add_argument("--skip-baseline-compare", action="store_true")
    p.add_argument("--resamples", type=int, default=2000)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Run all validation and test stays")
    mode.add_argument("--smoke", action="store_true", help="Run 10 validation + 10 test stays")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from datasets import load_from_disk

    smoke = not args.full
    dataset = load_from_disk(str(args.dataset))
    pred_paths: dict[str, Path] = {}
    for mode in args.modes:
        pred_paths[mode] = run_inference_mode(
            dataset=dataset,
            mode=mode,
            output_dir=args.output,
            api_base=args.api_base,
            model=args.model,
            api_key=args.api_key,
            n_shots_per_class=args.shots_per_class,
            shot_seed=args.shot_seed,
            concurrency=args.concurrency,
            timeout_seconds=args.timeout,
            min_interval=args.min_interval,
            smoke=smoke,
        )

    baseline = None if (args.skip_baseline_compare or smoke) else args.baseline_suite
    resamples = 200 if smoke else args.resamples
    evaluate_results(
        prediction_paths=pred_paths,
        output_dir=args.output,
        baseline_suite=baseline,
        n_resamples=resamples,
    )
    print(f"Done. Results saved under {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
