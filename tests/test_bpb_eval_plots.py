import csv
import json
import stat
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.bpb_eval.plot_checkpoint_curves import (
    build_plot_data,
    generate_plots,
    load_plot_config,
)


def _write_summary(
    model_dir: Path,
    step: int,
    *,
    task_value: float = 0.5,
    bpb_value: float = 1.5,
    tokens_seen: int | None = None,
    aggregate: bool = True,
    checkpoint_identity: str | None = None,
) -> Path:
    checkpoint = {"step": step, "name": f"checkpoint_{step}"}
    if tokens_seen is not None:
        checkpoint["tokens_seen"] = tokens_seen
    task_metrics = [
        {
            "task": "hellaswag_leaf_a",
            "metric": "acc_norm",
            "filter": "none",
            "value": task_value - 0.1,
            "scope": "task",
        },
        {
            "task": "hellaswag_leaf_b",
            "metric": "acc_norm",
            "filter": "none",
            "value": task_value + 0.1,
            "scope": "task",
        },
    ]
    bpb_metrics = [
        {
            "task": "hellaswag_leaf_a",
            "metric": "bpb",
            "filter": "none",
            "value": bpb_value + 0.1,
            "scope": "task",
        },
        {
            "task": "hellaswag_leaf_b",
            "metric": "bpb",
            "filter": "none",
            "value": bpb_value - 0.1,
            "scope": "task",
        },
    ]
    if aggregate:
        task_metrics.append(
            {
                "task": "combined_hellaswag_result",
                "metric": "acc_norm",
                "filter": "none",
                "value": task_value,
                "scope": "benchmark",
                "kind": "task_metric",
                "higher_is_better": True,
            }
        )
        bpb_metrics.append(
            {
                "task": "combined_hellaswag_result",
                "metric": "bpb",
                "filter": "none",
                "value": bpb_value,
                "scope": "benchmark",
                "kind": "bpb",
                "higher_is_better": False,
            }
        )
    summary = {
        "schema_version": 1,
        "checkpoint": checkpoint,
        "generated_at": "2026-08-27T00:00:00Z",
        "evaluations": [
            {
                "benchmark": "hellaswag",
                "selected_attempt": "20260827T000000Z-aabbccdd",
                "status": "succeeded",
                "metrics": task_metrics + bpb_metrics,
            }
        ],
    }
    if checkpoint_identity is not None:
        summary["checkpoint_manifest"] = {
            "schema_version": 1,
            "checkpoint": {"metadata_sha256": checkpoint_identity},
        }
    path = model_dir / "evals" / f"checkpoint_{step}" / "eval_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary), encoding="utf-8")
    return path


def _write_config(tmp_path: Path, primary: Path, reference: Path) -> Path:
    config = {
        "schema_version": 1,
        "plot_name": "dolma_comparison",
        "x_axis": "tokens",
        "series": [
            {
                "id": "dolma_2n",
                "label": "Dolma 2-node",
                "role": "primary",
                "model_dir": str(primary),
                "token_accounting": {"tokens_per_step": 100},
            },
            {
                "id": "fineweb_2n",
                "label": "FineWeb 2-node",
                "role": "reference",
                "model_dir": str(reference),
                "token_accounting": {
                    "global_batch_size": 2,
                    "sequence_length": 100,
                },
            },
        ],
        "benchmarks": [
            {
                "id": "hellaswag",
                "label": "HellaSwag",
                "task_metric": {"metric": "acc_norm", "filter": "none"},
            }
        ],
        "baselines": [
            {
                "id": "qwen_0_8b",
                "label": "Qwen 0.8B",
                "values": {
                    "task_metrics": {"hellaswag": 0.6},
                    "bpb": {"hellaswag": 1.2},
                },
            }
        ],
        "random_baselines": {"hellaswag": 0.25},
    }
    path = tmp_path / "plot-config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_plot_data_uses_benchmark_aggregates_and_allows_unequal_horizons(tmp_path):
    primary = tmp_path / "primary"
    reference = tmp_path / "reference"
    _write_summary(primary, 20, task_value=0.51, tokens_seen=2_000)
    _write_summary(primary, 40, task_value=0.52)
    _write_summary(reference, 20, task_value=0.49)
    config = load_plot_config(_write_config(tmp_path, primary, reference))

    rows, inputs = build_plot_data(config)

    task_rows = [
        row
        for row in rows
        if row["plot_kind"] == "task_metrics" and row["point_kind"] == "series"
    ]
    assert [
        (row["series_id"], row["step"], row["x_value"], row["value"])
        for row in task_rows
    ] == [
        ("dolma_2n", 20, 2_000, 0.51),
        ("dolma_2n", 40, 4_000, 0.52),
        ("fineweb_2n", 20, 4_000, 0.49),
    ]
    assert len(inputs) == 3
    assert all(len(item["sha256"]) == 64 for item in inputs)
    assert any(row["point_kind"] == "baseline" for row in rows)
    assert any(row["point_kind"] == "random_baseline" for row in rows)


def test_plot_data_rejects_an_ambiguous_leaf_only_metric(tmp_path):
    primary = tmp_path / "primary"
    reference = tmp_path / "reference"
    _write_summary(primary, 20, aggregate=False)
    _write_summary(reference, 20)
    config = load_plot_config(_write_config(tmp_path, primary, reference))

    with pytest.raises(ValueError, match=r"Metric selector.*ambiguous"):
        build_plot_data(config)


def test_plot_data_prefers_typed_benchmark_row_for_single_family_duplicate(tmp_path):
    primary = tmp_path / "primary"
    reference = tmp_path / "reference"
    for model_dir, value in ((primary, 0.51), (reference, 0.49)):
        summary_path = _write_summary(model_dir, 20, task_value=value)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = summary["evaluations"][0]["metrics"]
        benchmark_task = next(
            row for row in metrics if row.get("kind") == "task_metric"
        )
        benchmark_bpb = next(row for row in metrics if row.get("kind") == "bpb")
        benchmark_task["task"] = "hellaswag"
        benchmark_bpb["task"] = "hellaswag"
        metrics.extend(
            [
                {
                    "task": "hellaswag",
                    "metric": "acc_norm",
                    "filter": "none",
                    "value": value,
                    "scope": "task",
                },
                {
                    "task": "hellaswag",
                    "metric": "bpb",
                    "filter": "none",
                    "value": 1.5,
                    "scope": "task",
                },
            ]
        )
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
    config_path = _write_config(tmp_path, primary, reference)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["benchmarks"][0]["task_metric"]["task"] = "hellaswag"
    config["benchmarks"][0]["bpb_metric"] = {
        "metric": "bpb",
        "filter": "none",
        "task": "hellaswag",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    rows, _ = build_plot_data(load_plot_config(config_path))

    task_values = [
        row["value"]
        for row in rows
        if row["plot_kind"] == "task_metrics" and row["point_kind"] == "series"
    ]
    assert task_values == [0.51, 0.49]


def test_generate_plots_writes_versioned_outputs_under_primary_evals(tmp_path):
    primary = tmp_path / "primary"
    reference = tmp_path / "reference"
    _write_summary(primary, 20)
    _write_summary(reference, 20)
    config_path = _write_config(tmp_path, primary, reference)

    def fake_renderer(rows, config, plot_kind, output_path):
        assert rows
        assert config["plot_name"] == "dolma_comparison"
        output_path.write_bytes(f"fake-{plot_kind}".encode())

    output = generate_plots(
        config_path,
        generated_at=datetime(2026, 8, 27, tzinfo=timezone.utc),
        renderer=fake_renderer,
    )

    assert output.parent == primary / "evals" / "plots" / "dolma_comparison"
    assert (output / "all_task_metrics.png").is_file()
    assert (output / "all_bpb.png").is_file()
    assert (output / "plot_config.resolved.json").is_file()
    assert stat.S_IMODE(output.stat().st_mode) == 0o2775
    assert stat.S_IMODE((output / "all_task_metrics.png").stat().st_mode) == 0o664
    with (output / "plot_data.csv").open(newline="", encoding="utf-8") as handle:
        exported_rows = list(csv.DictReader(handle))
    assert exported_rows
    manifest = json.loads((output / "plot_manifest.json").read_text(encoding="utf-8"))
    assert manifest["x_axis"] == "tokens"
    assert len(manifest["inputs"]) == 2
    assert {item["path"] for item in manifest["outputs"]} == {
        "all_task_metrics.png",
        "all_bpb.png",
        "plot_config.resolved.json",
        "plot_data.csv",
    }


def test_matplotlib_renderer_writes_both_combined_figures_when_available(tmp_path):
    pytest.importorskip("matplotlib")
    primary = tmp_path / "primary"
    reference = tmp_path / "reference"
    _write_summary(primary, 20)
    _write_summary(reference, 20)

    output = generate_plots(_write_config(tmp_path, primary, reference))

    for name in ("all_task_metrics.png", "all_bpb.png"):
        contents = (output / name).read_bytes()
        assert contents.startswith(b"\x89PNG\r\n\x1a\n")


def test_lineage_segments_stitch_parent_and_resumed_run(tmp_path):
    parent = tmp_path / "parent"
    resumed = tmp_path / "resumed"
    _write_summary(parent, 20, task_value=0.45, tokens_seen=2_000)
    parent_seam = _write_summary(
        parent,
        40,
        task_value=0.50,
        tokens_seen=4_000,
        checkpoint_identity="same-resume-checkpoint",
    )
    resumed_seam = _write_summary(
        resumed,
        0,
        task_value=0.50,
        tokens_seen=0,
        checkpoint_identity="same-resume-checkpoint",
    )
    _write_summary(resumed, 20, task_value=0.55, tokens_seen=2_000)
    config = {
        "schema_version": 1,
        "plot_name": "resumed-lineage",
        "x_axis": "tokens",
        "series": [
            {
                "id": "training-lineage",
                "label": "Parent + resumed",
                "role": "primary",
                "segments": [
                    {"id": "parent", "model_dir": str(parent)},
                    {
                        "id": "resumed",
                        "model_dir": str(resumed),
                        "step_offset": 40,
                        "token_offset": 4_000,
                    },
                ],
            }
        ],
        "benchmarks": [
            {
                "id": "hellaswag",
                "label": "HellaSwag",
                "task_metric": {"metric": "acc_norm", "filter": "none"},
            }
        ],
    }
    config_path = tmp_path / "lineage.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    rows, inputs = build_plot_data(load_plot_config(config_path))

    task_rows = [
        row
        for row in rows
        if row["plot_kind"] == "task_metrics" and row["point_kind"] == "series"
    ]
    assert [
        (row["step"], row["tokens"], row["value"], row["source_segment"])
        for row in task_rows
    ] == [
        (20, 2_000, 0.45, "parent"),
        (40, 4_000, 0.50, "resumed"),
        (60, 6_000, 0.55, "resumed"),
    ]
    assert len(inputs) == 4
    assert {item["segment_id"] for item in inputs} == {"parent", "resumed"}
    seam_row = next(row for row in task_rows if row["step"] == 40)
    assert set(seam_row["source_summaries"].split(";")) == {
        str(parent_seam.resolve()),
        str(resumed_seam.resolve()),
    }


def test_lineage_overlap_rejects_different_checkpoint_revisions(tmp_path):
    parent = tmp_path / "parent"
    resumed = tmp_path / "resumed"
    _write_summary(parent, 40, checkpoint_identity="parent-revision")
    _write_summary(resumed, 0, checkpoint_identity="different-revision")
    config = {
        "schema_version": 1,
        "plot_name": "bad-lineage",
        "x_axis": "step",
        "series": [
            {
                "id": "training-lineage",
                "label": "Parent + resumed",
                "role": "primary",
                "segments": [
                    {"id": "parent", "model_dir": str(parent)},
                    {
                        "id": "resumed",
                        "model_dir": str(resumed),
                        "step_offset": 40,
                    },
                ],
            }
        ],
        "benchmarks": [
            {
                "id": "hellaswag",
                "label": "HellaSwag",
                "task_metric": {"metric": "acc_norm", "filter": "none"},
            }
        ],
    }
    config_path = tmp_path / "bad-lineage.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="different checkpoint revisions"):
        build_plot_data(load_plot_config(config_path))


def test_lineage_rejects_unoffset_coordinates_behind_parent(tmp_path):
    parent = tmp_path / "parent"
    resumed = tmp_path / "resumed"
    _write_summary(parent, 100)
    _write_summary(resumed, 0)
    _write_summary(resumed, 20)
    config = {
        "schema_version": 1,
        "plot_name": "retrograde-lineage",
        "x_axis": "step",
        "series": [
            {
                "id": "training-lineage",
                "label": "Parent + resumed",
                "role": "primary",
                "segments": [
                    {"id": "parent", "model_dir": str(parent)},
                    {"id": "resumed", "model_dir": str(resumed)},
                ],
            }
        ],
        "benchmarks": [
            {
                "id": "hellaswag",
                "label": "HellaSwag",
                "task_metric": {"metric": "acc_norm", "filter": "none"},
            }
        ],
    }
    config_path = tmp_path / "retrograde-lineage.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="introduces coordinates before"):
        build_plot_data(load_plot_config(config_path))


def test_lineage_plot_snapshot_is_written_below_newest_segment(tmp_path):
    parent = tmp_path / "parent"
    resumed = tmp_path / "resumed"
    _write_summary(parent, 20)
    _write_summary(resumed, 40)
    config = {
        "schema_version": 1,
        "plot_name": "lineage-output",
        "x_axis": "step",
        "series": [
            {
                "id": "lineage",
                "label": "Parent + resumed",
                "role": "primary",
                "segments": [
                    {"id": "parent", "model_dir": str(parent)},
                    {"id": "resumed", "model_dir": str(resumed)},
                ],
            }
        ],
        "benchmarks": [
            {
                "id": "hellaswag",
                "label": "HellaSwag",
                "task_metric": {"metric": "acc_norm", "filter": "none"},
            }
        ],
    }
    config_path = tmp_path / "lineage-output.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    def fake_renderer(rows, _config, plot_kind, output_path):
        assert rows
        output_path.write_bytes(f"fake-{plot_kind}".encode())

    output = generate_plots(config_path, renderer=fake_renderer)

    assert output.parent == resumed / "evals" / "plots" / "lineage-output"
