import csv
import json

import pytest

from scripts.bpb_eval.publish_eval_archive import DOMAIN_AVERAGES, model_domain_rows


def _validated_with_domain_files(tmp_path):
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
                        "step": 40_000,
                        "tokens": 10_000_000,
                        "value": 0.1 + index / 100,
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
        "summaries": [{"step": 40_000, "tokens_seen": 10_000_000}],
    }


def test_domain_archive_rows_are_per_domain_and_never_overall(tmp_path):
    rows, files = model_domain_rows(_validated_with_domain_files(tmp_path))

    assert len(rows) == 12
    assert {row["benchmark"] for row in rows} == {
        f"domain_average/{domain}" for domain in DOMAIN_AVERAGES
    }
    assert all("overall" not in row["benchmark"] for row in rows)
    assert set(files) == {"domain_metrics.csv", "domain_manifest.json"}


def test_domain_archive_rejects_missing_coverage(tmp_path):
    validated = _validated_with_domain_files(tmp_path)
    metrics = tmp_path / "domain_metrics.csv"
    lines = metrics.read_text(encoding="utf-8").splitlines()
    metrics.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="derived coverage mismatch"):
        model_domain_rows(validated)
