from argparse import Namespace
from pathlib import Path

import pytest

from scripts.bpb_eval.checkpoint_eval import (
    DEFAULT_WANDB_PROJECT,
    _driver_command,
    _family_suite,
    canonical_metric_rows,
    checkpoint_identity,
    metrics_for_wandb,
    parse_args,
)


def test_checkpoint_identity_requires_exact_complete_step(tmp_path):
    checkpoint = tmp_path / "step_260000"
    checkpoint.mkdir()
    (checkpoint / ".metadata").write_bytes(b"metadata")
    (checkpoint / "metadata.json").write_text('{"step": 260000}\n')
    (checkpoint / "__0_0.distcp").write_bytes(b"weights-a")
    (checkpoint / "__1_0.distcp").write_bytes(b"weights-b")

    identity = checkpoint_identity(checkpoint, 260_000, tokens_seen=133_927_753_944)

    assert identity["path"] == str(checkpoint.resolve())
    assert identity["step"] == 260_000
    assert identity["distcp_shards"] == 2
    assert identity["distcp_bytes"] == len(b"weights-aweights-b")
    assert identity["tokens_seen"] == 133_927_753_944
    assert len(identity["metadata_sha256"]) == 64

    with pytest.raises(ValueError, match="does not match step"):
        checkpoint_identity(checkpoint, 280_000)


def test_checkpoint_eval_uses_dedicated_wandb_project_by_default(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("WANDB_PROJECT", raising=False)

    args = parse_args(
        [
            "run",
            "--model-dir",
            str(tmp_path / "model"),
            "--step",
            "260000",
            "--benchmark",
            "arc_easy",
            "--model",
            str(tmp_path / "model" / "eval_hf" / "step_260000"),
            "--revision",
            "step_260000-revision",
            "--training-run-id",
            "training-run",
        ]
    )

    assert args.wandb_project == DEFAULT_WANDB_PROJECT == "on-device evals"


def test_canonical_rows_keep_every_leaf_metric_and_add_family_aggregates():
    detail = [
        {
            "Task": "arc_easy",
            "Metric": "acc_norm",
            "Filter": "none",
            "Value": 0.55,
            "StdErr": 0.01,
            "Samples": 2376,
            "Dataset Revision Status": "Verified dataset revision: abc",
        },
        {
            "Task": "arc_easy",
            "Metric": "acc",
            "Filter": "none",
            "Value": 0.50,
            "StdErr": 0.01,
            "Samples": 2376,
            "Dataset Revision Status": "Verified dataset revision: abc",
        },
        {
            "Task": "arc_easy",
            "Metric": "bpb",
            "Filter": "none",
            "Value": 1.1,
            "StdErr": None,
            "Samples": 2376,
            "Dataset Revision Status": "Verified dataset revision: abc",
        },
    ]
    family = {
        "name": "arc_easy",
        "primary_metrics": ["acc_norm", "acc"],
        "aggregation": "single",
    }
    summary = {
        "Original Metric": "acc_norm",
        "Original Value": 0.55,
        "BPB": 1.1,
    }
    results = [
        {
            "higher_is_better": {
                "arc_easy": {"acc_norm": True, "acc": True, "bpb": False}
            }
        }
    ]

    rows = canonical_metric_rows(detail, summary, family, results)

    leaf = [row for row in rows if row["scope"] == "task"]
    aggregate = [row for row in rows if row["scope"] == "benchmark"]
    assert {row["metric"] for row in leaf} == {"acc_norm", "acc", "bpb"}
    assert {(row["metric"], row["kind"]) for row in aggregate} == {
        ("acc_norm", "task_metric"),
        ("bpb", "bpb"),
    }
    assert next(row for row in aggregate if row["metric"] == "bpb")[
        "higher_is_better"
    ] is False


def test_wandb_metric_names_separate_leaf_and_benchmark_rows():
    metrics = [
        {
            "scope": "task",
            "task": "arc_easy",
            "metric": "acc_norm",
            "filter": "none",
            "value": 0.5,
            "stderr": 0.01,
            "samples": 2376,
        },
        {
            "scope": "benchmark",
            "task": "arc_easy",
            "metric": "acc_norm",
            "filter": "none",
            "value": 0.55,
            "stderr": None,
            "samples": None,
        },
    ]

    values = metrics_for_wandb(metrics)

    assert values["task:arc_easy"]["acc_norm,none"] == 0.5
    assert values["benchmark:arc_easy"]["acc_norm,none"] == 0.55


def test_family_filter_and_ray_command_are_one_benchmark_only(tmp_path):
    suite = {
        "models": [],
        "families": [
            {"name": "mmlu", "phase": "non_code"},
            {"name": "gpqa", "phase": "non_code"},
        ],
    }
    model_spec = {"name": "/models/step_260000", "revision": "step-260k"}
    filtered, family = _family_suite(suite, "mmlu", model_spec)
    args = Namespace(
        driver_python=Path("/venv/bin/python"),
        suite=tmp_path / "suite.json",
        workers_per_model=8,
        worker_python=Path("/worker/python"),
        model_seed=0,
        random_seed=0,
        numpy_random_seed=1234,
        torch_random_seed=1234,
        fewshot_random_seed=1234,
        limit=None,
        allow_unsafe=False,
    )

    command = _driver_command(
        args=args,
        family=family,
        model_spec=model_spec,
        results_dir=tmp_path / "raw",
        attempt_id="attempt-id",
    )

    assert filtered["families"] == [family]
    assert filtered["models"] == [model_spec]
    assert command[command.index("--include-family") + 1] == "mmlu"
    assert "gpqa" not in command
