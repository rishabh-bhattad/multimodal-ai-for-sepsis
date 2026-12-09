"""Unit tests for Step 4 CLI, pipeline orchestration, and aggregate validation reporting."""

import json
import logging
import pickle
import sys
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest
from datasets import DatasetDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src import step4_serialization as step4


def test_compute_file_sha256(tmp_path):
    """Verify streaming SHA-256 calculation against known content."""
    test_file = tmp_path / "test.txt"
    test_file.write_text("Multimodal Sepsis Project", encoding="utf-8")
    digest = step4.compute_file_sha256(test_file)
    assert len(digest) == 64
    assert digest == step4.compute_file_sha256(test_file)


def test_load_trajectories_pickle_success_and_errors(tmp_path):
    """Verify loading valid trajectories and error handling on missing/corrupt files."""
    missing = tmp_path / "nonexistent.pkl"
    with pytest.raises(FileNotFoundError):
        step4.load_trajectories_pickle(missing)

    invalid_pkl = tmp_path / "invalid.pkl"
    with invalid_pkl.open("wb") as f:
        pickle.dump(["not", "a", "dict"], f)

    with pytest.raises(ValueError, match="must be a dict"):
        step4.load_trajectories_pickle(invalid_pkl)


def test_load_patient_windows_parquet_success_and_errors(tmp_path):
    """Verify loading valid parquet windows and error handling on schema mismatch."""
    missing = tmp_path / "nonexistent.parquet"
    with pytest.raises(FileNotFoundError):
        step4.load_patient_windows_parquet(missing)

    invalid_df = pd.DataFrame({"some_col": [1, 2, 3]})
    invalid_parquet = tmp_path / "invalid.parquet"
    invalid_df.to_parquet(invalid_parquet)

    with pytest.raises(ValueError, match="missing required columns"):
        step4.load_patient_windows_parquet(invalid_parquet)


def test_main_cli_arguments_and_smoke_run(tmp_path, synthetic_step4_inputs, caplog):
    """Verify CLI flags, argument parsing, error logging, and exit codes."""
    parquet_path, pickle_path = synthetic_step4_inputs
    output_dir = tmp_path / "cli_dataset"

    # Test invalid sample_size
    with pytest.raises(SystemExit) as caught:
        step4.main(["--sample_size", "0"])
    assert caught.value.code == 2

    # Test missing input fails with code 1 without exposing sensitive stack traces
    missing_parquet = tmp_path / "missing.parquet"
    with caplog.at_level(logging.ERROR, logger=step4.logger.name):
        code = step4.main([
            "--windows", str(missing_parquet),
            "--trajectories", str(pickle_path),
            "--output", str(output_dir),
        ])
    assert code == 1
    assert "Step 4 failed (FileNotFoundError)" in caplog.text

    # Test valid smoke CLI run
    code_success = step4.main([
        "--windows", str(parquet_path),
        "--trajectories", str(pickle_path),
        "--output", str(output_dir),
        "--sample_size", "5",
    ])
    assert code_success == 0
    assert output_dir.is_dir()
    assert (output_dir.parent / "step4_validation.json").is_file()


@pytest.fixture
def synthetic_step4_inputs(tmp_path):
    """Build a realistic multi-patient cohort fixture with mixed image modalities and PrimeKG subgraphs."""
    num_patients = 10
    rows = []
    trajectories = {}

    for i in range(1, num_patients + 1):
        subject_id = 10000 + i
        stay_id = 20000 + i
        split = "train" if i <= 6 else "val" if i <= 8 else "test"
        label = 1 if i % 2 == 1 else 0

        stay_subgraphs = {}
        for w in range(config.NUM_WINDOWS):
            start = pd.Timestamp("2020-01-01") + pd.Timedelta(hours=6 * w)
            end = start + pd.Timedelta(hours=6)
            g = nx.MultiDiGraph(window_idx=w, start=start.isoformat(), end=end.isoformat())
            if w == 1:
                g.add_node("d1", node_name="Consolidation")
                g.add_node("d2", node_name="Bacterial Pneumonia")
                g.add_edge("d1", "d2", key="disease_disease", relation="disease_disease")
            elif w == 3 and label == 1:
                g.add_node("d3", node_name="Septic Shock")
                g.add_node("p1", node_name="Microvascular Hypoperfusion")
                g.add_edge("d3", "p1", key="disease_phenotype_positive", relation="disease_phenotype_positive")

            stay_subgraphs[f"window_{w}"] = g

            # Simulate radiograph in window 2 for even patients, window 0 for patients divisible by 3
            cxr = None
            if i % 2 == 0 and w == 2:
                cxr = f"p10/p{subject_id}/s500{i}/img_w2.jpg"
            elif i % 3 == 0 and w == 0:
                cxr = f"p10/p{subject_id}/s500{i}/img_w0.jpg"

            rows.append({
                "stay_id": stay_id,
                "subject_id": subject_id,
                "window_idx": w,
                "window_start": start,
                "window_end": end,
                "split": split,
                "label": label,
                "heart_rate_mean": 75.0 + w * 10,
                "map_latest": 85.0 - w * 7,
                "spo2_mean": 98.0 - w,
                "temp_latest": 37.0 + w * 0.4,
                "resp_rate_mean": 16.0 + w * 2,
                "lactate_latest": 1.1 + w * 0.9,
                "platelets_latest": 240.0 - w * 30,
                "creatinine_latest": 0.8 + w * 0.3,
                "wbc_latest": 9.0 + w * 2,
                "bilirubin_latest": 0.6,
                "cxr_path": cxr,
            })

        trajectories[str(stay_id)] = {
            "subject_id": subject_id,
            "split": split,
            "windows": stay_subgraphs,
        }

    windows_df = pd.DataFrame(rows)
    parquet_path = tmp_path / "patient_windows.parquet"
    windows_df.to_parquet(parquet_path)

    pickle_path = tmp_path / "subgraph_trajectories.pkl"
    with pickle_path.open("wb") as f:
        pickle.dump(trajectories, f)

    return parquet_path, pickle_path


def test_run_step4_pipeline_end_to_end(tmp_path, synthetic_step4_inputs):
    """Verify saved datasets, split isolation, image alignment, and aggregate reporting."""
    parquet_path, pickle_path = synthetic_step4_inputs
    output_dir = tmp_path / "exit_gate_dataset"

    summary = step4.run_step4_pipeline(
        windows_path=parquet_path,
        trajectories_path=pickle_path,
        output_dir=output_dir,
        sample_size=10,
        full=False,
    )

    assert summary["validation"] == "passed"
    assert summary["unique_patients"] == 10
    assert summary["stays"] == 10
    assert summary["windows"] == 40
    assert summary["stays_per_split"] == {"train": 6, "validation": 2, "test": 2}

    report_text = (output_dir.parent / "step4_validation.json").read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert report == summary
    assert {
        "validation", "mode", "unique_patients", "stays", "windows",
        "stays_per_label", "patients_per_split", "stays_per_split",
        "stays_with_images", "total_images_referenced", "input_sha256",
    }.issubset(report)
    assert {"windows", "trajectories"}.issubset(report["input_sha256"])
    for private_value in ("prompt_text", "[TIMELINE:", "10001", "20001"):
        assert private_value not in report_text

    # Verify on-disk dataset reload
    dataset = DatasetDict.load_from_disk(str(output_dir))
    assert set(dataset.keys()) == {"train", "validation", "test"}
    assert {split: len(rows) for split, rows in dataset.items()} == summary["stays_per_split"]

    # Verify column schemas across all splits
    expected_columns = {
        "stay_id", "subject_id", "prompt_text", "image_paths", "target_completion", "label",
    }
    for split_name, split_ds in dataset.items():
        assert expected_columns.issubset(set(split_ds.column_names))
        for row in split_ds:
            assert row["target_completion"] in ("Sepsis", "Non-Sepsis")
            assert row["label"] in (0, 1)
            # Verify 1-to-1 multimodal alignment
            assert row["prompt_text"].count("<image>") == len(row["image_paths"])
            # Verify 4 chronological timeline headers
            for w in range(4):
                expected_hdr = f"[TIMELINE: T - {24 - 6*w} hours to T - {24 - 6*(w+1)} hours]"
                assert expected_hdr in row["prompt_text"]

    # Verify strict subject-level split disjointness
    train_subjects = set(dataset["train"]["subject_id"])
    val_subjects = set(dataset["validation"]["subject_id"])
    test_subjects = set(dataset["test"]["subject_id"])

    assert train_subjects.isdisjoint(val_subjects)
    assert train_subjects.isdisjoint(test_subjects)
    assert val_subjects.isdisjoint(test_subjects)


def test_step4_deterministic_serialization(tmp_path, synthetic_step4_inputs):
    """Verify that prompt serialization is bit-for-bit deterministic across repeated pipeline runs."""
    parquet_path, pickle_path = synthetic_step4_inputs
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    step4.run_step4_pipeline(
        windows_path=parquet_path,
        trajectories_path=pickle_path,
        output_dir=out1,
        sample_size=10,
    )
    step4.run_step4_pipeline(
        windows_path=parquet_path,
        trajectories_path=pickle_path,
        output_dir=out2,
        sample_size=10,
    )

    ds1 = DatasetDict.load_from_disk(str(out1))
    ds2 = DatasetDict.load_from_disk(str(out2))

    for split in ("train", "validation", "test"):
        assert ds1[split]["prompt_text"] == ds2[split]["prompt_text"]
        assert ds1[split]["image_paths"] == ds2[split]["image_paths"]
        assert ds1[split]["target_completion"] == ds2[split]["target_completion"]
