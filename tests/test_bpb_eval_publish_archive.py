import csv
import json

import pytest

from scripts.bpb_eval.publish_eval_archive import DOMAIN_AVERAGES, model_domain_rows


def _validated_with_domain_files(tmp_path):
    summary = tmp_path / "eval_summary.json"
    summary.write_text("{}\n", encoding="utf-8")
    other_summary = tmp_path / "other_eval_summary.json"
    other_summary.write_text("{}\n", encoding="utf-8")
    metrics = tmp_path / "domain_metrics.csv"
    fields = [
        "plot_kind",
        "metric",
        "domain",
        "point_kind",
        "series_label",
        "step",
        "tokens",
        "value",
        "source_summaries",
    ]
    with metrics.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for plot_kind in ("task_metrics", "bpb"):
            for index, domain in enumerate(sorted(DOMAIN_AVERAGES)):
                writer.writerow(
                    {
                        "plot_kind": plot_kind,
                        "metric": f"{domain}_average",
                        "domain": domain,
                        "point_kind": "series",
                        "series_label": "Logical lineage",
                        "step": 280_000,
                        "tokens": 70_000_000,
                        "value": 0.1 + index / 100,
                        "source_summaries": f"{summary};{other_summary}",
                    }
                )
    manifest = tmp_path / "domain_manifest.json"
    manifest.write_text(
        json.dumps({"domains": {domain: {} for domain in DOMAIN_AVERAGES}}),
        encoding="utf-8",
    )
    return {
        "model": {
            "label": "Physical run",
            "plot_series_label": "Logical lineage",
            "training_run_id": "run-id",
            "steps": [40_000],
            "revisions": {"40000": "revision-40000"},
            "domain_metrics": {"csv": str(metrics), "manifest": str(manifest)},
        },
        "summaries": [
            {
                "step": 40_000,
                "tokens_seen": 10_000_000,
                "json": summary,
            }
        ],
    }


def test_domain_archive_rows_are_per_domain_and_never_overall(tmp_path):
    rows, files = model_domain_rows(_validated_with_domain_files(tmp_path))

    assert len(rows) == 12
    assert {row["benchmark"] for row in rows} == {
        f"domain_average/{domain}" for domain in DOMAIN_AVERAGES
    }
    assert all("overall" not in row["benchmark"] for row in rows)
    assert {row["checkpoint_step"] for row in rows} == {40_000}
    assert {row["tokens_seen"] for row in rows} == {10_000_000}
    assert set(files) == {"domain_metrics.csv", "domain_manifest.json"}


def test_domain_archive_rejects_missing_coverage(tmp_path):
    validated = _validated_with_domain_files(tmp_path)
    metrics = tmp_path / "domain_metrics.csv"
    lines = metrics.read_text(encoding="utf-8").splitlines()
    metrics.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="derived coverage mismatch"):
        model_domain_rows(validated)


def test_domain_archive_deduplicates_identical_shared_parent_rows(tmp_path):
    validated = _validated_with_domain_files(tmp_path)
    metrics = tmp_path / "domain_metrics.csv"
    lines = metrics.read_text(encoding="utf-8").splitlines()
    metrics.write_text("\n".join([*lines, lines[1]]) + "\n", encoding="utf-8")

    rows, _ = model_domain_rows(validated)

    assert len(rows) == 12


def test_domain_archive_rejects_conflicting_shared_parent_rows(tmp_path):
    validated = _validated_with_domain_files(tmp_path)
    metrics = tmp_path / "domain_metrics.csv"
    with metrics.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    duplicate = dict(rows[0])
    duplicate["value"] = str(float(duplicate["value"]) + 0.1)
    with metrics.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writerow(duplicate)

    with pytest.raises(ValueError, match="conflicting duplicate"):
        model_domain_rows(validated)
