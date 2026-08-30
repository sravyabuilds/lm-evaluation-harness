import csv
import json
import stat
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.bpb_eval.eval_artifacts import EvalArtifactStore, config_sha256


NOW = datetime(2026, 8, 27, 4, 30, 0, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path):
    model_dir = tmp_path / "model"
    (model_dir / "checkpoints").mkdir(parents=True)
    return EvalArtifactStore(model_dir)


def test_create_attempt_uses_model_local_timestamped_layout(store):
    config = {"tasks": ["mmlu"], "seeds": {"python": 0}}
    attempt = store.create_attempt(260_000, "mmlu", config, timestamp=NOW)

    assert attempt.attempt_dir.relative_to(store.model_dir) == Path(
        "evals/checkpoint_260000/mmlu/attempts/"
        f"20260827T043000.000000Z-{config_sha256(config)[:12]}"
    )
    assert attempt.outputs_dir.is_dir()
    assert attempt.scores_dir.is_dir()
    manifest = json.loads(attempt.manifest_path.read_text())
    assert manifest["config"] == config
    assert manifest["config_hash"] == config_sha256(config)
    assert json.loads(attempt.status_path.read_text())["state"] == "created"
    assert stat.S_IMODE(attempt.manifest_path.stat().st_mode) == 0o664
    assert stat.S_IMODE(attempt.attempt_dir.stat().st_mode) == 0o2775

    with pytest.raises(FileExistsError):
        store.create_attempt(260_000, "mmlu", config, timestamp=NOW)


def test_successful_selected_attempt_populates_json_and_csv_summary(store):
    store.write_checkpoint_manifest(
        260_000,
        {"revision": "step_260000-abc", "tokens_seen": 136_314_880_000},
    )
    attempt = store.create_attempt(
        260_000,
        "mmlu",
        {"tasks": ["mmlu"], "fewshot": 5},
        metadata={"source_run_id": "training-run"},
        timestamp=NOW,
    )
    store.write_status(attempt, "running", timestamp=NOW + timedelta(seconds=1))
    metrics = [
        {
            "task": "mmlu",
            "metric": "acc",
            "filter": "none",
            "value": 0.51,
            "stderr": 0.01,
            "samples": 14_042,
            "higher_is_better": True,
            "aggregation": "mean",
            "dataset_revision": "abc123",
        },
        {
            "task": "mmlu",
            "metric": "bpb",
            "value": 0.82,
            "higher_is_better": False,
        },
    ]
    store.write_metrics(
        attempt, reversed(metrics), timestamp=NOW + timedelta(seconds=2)
    )
    store.write_status(
        attempt,
        "succeeded",
        details={"wandb_run_url": "https://wandb.example/eval"},
        timestamp=NOW + timedelta(seconds=3),
    )
    store.select_attempt(
        260_000,
        "mmlu",
        attempt.attempt_id,
        reason="validated",
        timestamp=NOW + timedelta(seconds=4),
    )
    summary = store.build_summary(260_000, timestamp=NOW + timedelta(seconds=5))

    assert summary["checkpoint"]["tokens_seen"] == 136_314_880_000
    evaluation = summary["evaluations"][0]
    assert evaluation["selected_attempt"] == attempt.attempt_id
    assert evaluation["attempts"] == [
        {
            "attempt_id": attempt.attempt_id,
            "completed_at": "2026-08-27T04:30:03Z",
            "config_hash": attempt.config_hash,
            "created_at": "2026-08-27T04:30:00Z",
            "details": {"wandb_run_url": "https://wandb.example/eval"},
            "selected": True,
            "started_at": "2026-08-27T04:30:01Z",
            "status": "succeeded",
        }
    ]
    assert evaluation["metadata"]["source_run_id"] == "training-run"
    assert evaluation["details"]["wandb_run_url"].endswith("/eval")
    assert {(row["metric"], row["value"]) for row in evaluation["metrics"]} == {
        ("acc", 0.51),
        ("bpb", 0.82),
    }
    assert evaluation["metrics"][0]["dataset_revision"] == "abc123"

    with (store.checkpoint_dir(260_000) / "eval_summary.csv").open(
        newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert {row["metric"] for row in rows} == {"acc", "bpb"}
    acc_row = next(row for row in rows if row["metric"] == "acc")
    assert json.loads(acc_row["extra_json"]) == {"dataset_revision": "abc123"}
    assert (
        stat.S_IMODE(
            (store.checkpoint_dir(260_000) / "eval_summary.json").stat().st_mode
        )
        == 0o664
    )


def test_reruns_are_immutable_and_selection_is_explicit(store):
    first = store.create_attempt(280_000, "gpqa", {"seed": 1}, timestamp=NOW)
    second = store.create_attempt(
        280_000,
        "gpqa",
        {"seed": 1},
        timestamp=NOW + timedelta(seconds=1),
    )
    for attempt, value in ((first, 0.3), (second, 0.4)):
        store.write_metrics(attempt, [{"metric": "acc", "value": value}])
        store.write_status(attempt, "succeeded")

    store.select_attempt(280_000, "gpqa", first.attempt_id)
    first_summary = store.build_summary(280_000)["evaluations"][0]
    assert first_summary["metrics"][0]["value"] == 0.3
    assert {item["attempt_id"] for item in first_summary["attempts"]} == {
        first.attempt_id,
        second.attempt_id,
    }
    assert next(
        item
        for item in first_summary["attempts"]
        if item["attempt_id"] == first.attempt_id
    )["selected"]
    store.select_attempt(280_000, "gpqa", second.attempt_id)
    assert store.build_summary(280_000)["evaluations"][0]["metrics"][0]["value"] == 0.4
    assert first.attempt_dir.is_dir()

    with pytest.raises(ValueError, match="terminal attempt"):
        store.write_metrics(first, [{"metric": "acc", "value": 0.9}])
    with pytest.raises(ValueError, match="Cannot modify terminal"):
        store.write_status(first, "succeeded")


def test_unselected_benchmark_is_visible_but_has_no_summary_metrics(store):
    attempt = store.create_attempt(300_000, "hellaswag", {"seed": 1}, timestamp=NOW)

    summary = store.build_summary(300_000)

    assert summary["evaluations"] == [
        {
            "attempts": [
                {
                    "attempt_id": attempt.attempt_id,
                    "completed_at": None,
                    "config_hash": config_sha256({"seed": 1}),
                    "created_at": "2026-08-27T04:30:00Z",
                    "details": {},
                    "selected": False,
                    "started_at": None,
                    "status": "created",
                }
            ],
            "benchmark": "hellaswag",
            "metrics": [],
            "selected_attempt": None,
            "status": "unselected",
        }
    ]
    with (store.checkpoint_dir(300_000) / "eval_summary.csv").open(
        newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["benchmark"] == "hellaswag"
    assert rows[0]["status"] == "unselected"
    assert rows[0]["metric"] == ""


def test_checkpoint_manifest_is_immutable(store):
    first = {"revision": "first", "tokens_seen": 10}
    path = store.write_checkpoint_manifest(20_000, first)

    assert store.write_checkpoint_manifest(20_000, first) == path
    with pytest.raises(FileExistsError, match="different data"):
        store.write_checkpoint_manifest(20_000, {"revision": "other"})


def test_selection_rejects_incomplete_attempt_and_invalid_benchmark(store):
    attempt = store.create_attempt(20_000, "arc_easy", {"seed": 1}, timestamp=NOW)

    with pytest.raises(ValueError, match="Only succeeded"):
        store.select_attempt(20_000, "arc_easy", attempt.attempt_id)
    with pytest.raises(ValueError, match="Benchmark"):
        store.create_attempt(20_000, "../escape", {}, timestamp=NOW)


def test_concurrent_attempt_creation_preserves_every_unique_attempt(store):
    timestamps = [NOW + timedelta(microseconds=index) for index in range(12)]

    def create(timestamp):
        return store.create_attempt(320_000, "mmlu", {"seed": 1}, timestamp=timestamp)

    with ThreadPoolExecutor(max_workers=6) as pool:
        attempts = list(pool.map(create, timestamps))

    assert len({attempt.attempt_id for attempt in attempts}) == len(timestamps)
    assert all(attempt.manifest_path.is_file() for attempt in attempts)
