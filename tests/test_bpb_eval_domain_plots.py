import csv
import json
from pathlib import Path

import pytest

from scripts.bpb_eval.plot_domain_averages import (
    DomainPlotError,
    _load_domains,
    aggregate_rows,
)


DOMAIN_CONFIG = Path(__file__).parents[1] / "scripts/bpb_eval/domain_averages.json"


def _write_basic_skills_summary(path: Path, task_base: float, bpb_base: float) -> Path:
    members = [
        "arithmetic",
        "coding",
        "common_knowledge",
        "logical_reasoning",
        "string_operations",
        "pattern",
    ]
    metrics = []
    for index, member in enumerate(members):
        metrics.extend(
            [
                {
                    "scope": "task",
                    "task": f"basic_skills_{member}_mc",
                    "metric": "acc_per_token",
                    "filter": "none",
                    "value": task_base + index / 100,
                },
                {
                    "scope": "task",
                    "task": f"basic_skills_{member}_rc",
                    "metric": "bpb",
                    "filter": "none",
                    "value": bpb_base + index / 10,
                },
            ]
        )
    summary = {
        "schema_version": 1,
        "checkpoint": {"step": 40_000, "tokens_seen": 10_000_000},
        "evaluations": [
            {
                "benchmark": "basic_skills",
                "status": "succeeded",
                "selected_attempt": "attempt-1",
                "metrics": metrics,
            }
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary), encoding="utf-8")
    return path


def _write_plot_data(
    path: Path,
    summary: Path,
    *,
    missing_benchmark: str | None = None,
) -> Path:
    domains = _load_domains(DOMAIN_CONFIG)
    benchmarks = sorted(
        {
            member
            for domain in domains
            if domain["source"] == "benchmark_aggregates"
            for member in domain["members"]
        }
        | {"basic_skills"}
    )
    fields = [
        "plot_kind",
        "benchmark",
        "point_kind",
        "series_id",
        "series_label",
        "role",
        "step",
        "tokens",
        "x_value",
        "value",
        "source_summary",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for kind in ("task_metrics", "bpb"):
            for index, benchmark in enumerate(benchmarks):
                writer.writerow(
                    {
                        "plot_kind": kind,
                        "benchmark": benchmark,
                        "point_kind": "series",
                        "series_id": "model",
                        "series_label": "Model",
                        "role": "primary",
                        "step": 40_000,
                        "tokens": 10_000_000,
                        "x_value": 40_000,
                        "value": ""
                        if benchmark == missing_benchmark
                        else (
                            0.2 + index / 100
                            if kind == "task_metrics"
                            else 1.0 + index / 10
                        ),
                        "source_summary": str(summary),
                    }
                )
    return path


def test_domain_rows_emit_six_domains_and_no_overall(tmp_path):
    summary = _write_basic_skills_summary(tmp_path / "eval_summary.json", 0.2, 1.0)
    plot_data = _write_plot_data(tmp_path / "plot_data.csv", summary)

    rows = aggregate_rows(
        plot_data, _load_domains(DOMAIN_CONFIG), require_complete=True
    )

    assert {row["domain"] for row in rows} == {
        "common_sense",
        "science",
        "knowledge",
        "math",
        "code_reasoning",
        "olmes_basic_skills",
    }
    assert len(rows) == 12
    assert all("overall" not in row["metric"] for row in rows)


def test_basic_skills_uses_mc_for_task_and_rc_for_bpb(tmp_path):
    summary = _write_basic_skills_summary(tmp_path / "eval_summary.json", 0.2, 1.0)
    plot_data = _write_plot_data(tmp_path / "plot_data.csv", summary)

    rows = aggregate_rows(
        plot_data, _load_domains(DOMAIN_CONFIG), require_complete=True
    )
    basic = {
        row["plot_kind"]: row["value"]
        for row in rows
        if row["domain"] == "olmes_basic_skills"
    }

    assert basic["task_metrics"] == pytest.approx(
        sum(0.2 + i / 100 for i in range(6)) / 6
    )
    assert basic["bpb"] == pytest.approx(sum(1.0 + i / 10 for i in range(6)) / 6)


def test_partial_mode_omits_incomplete_domain_point(tmp_path):
    summary = _write_basic_skills_summary(tmp_path / "eval_summary.json", 0.2, 1.0)
    plot_data = _write_plot_data(
        tmp_path / "plot_data.csv", summary, missing_benchmark="mmlu_pro"
    )

    rows = aggregate_rows(plot_data, _load_domains(DOMAIN_CONFIG))

    assert not any(row["domain"] == "knowledge" for row in rows)
    assert any(row["domain"] == "common_sense" for row in rows)
    with pytest.raises(DomainPlotError, match="missing.*mmlu_pro"):
        aggregate_rows(plot_data, _load_domains(DOMAIN_CONFIG), require_complete=True)
