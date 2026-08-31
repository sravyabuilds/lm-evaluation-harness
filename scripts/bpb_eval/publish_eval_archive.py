#!/usr/bin/env python3
"""Validate and publish consolidated checkpoint evaluation archives to W&B."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def benchmark_metric(evaluation: dict[str, Any], kind: str) -> dict[str, Any]:
    matches = [
        metric
        for metric in evaluation.get("metrics", [])
        if metric.get("scope") == "benchmark" and metric.get("kind") == kind
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{evaluation.get('benchmark')}: expected one benchmark-level {kind}, "
            f"found {len(matches)}"
        )
    return matches[0]


def selected_wandb(evaluation: dict[str, Any]) -> dict[str, Any]:
    selected = evaluation.get("selected_attempt")
    for attempt in evaluation.get("attempts", []):
        if attempt.get("attempt_id") == selected:
            return attempt.get("details", {}).get("wandb", {})
    return evaluation.get("details", {}).get("wandb", {})


def validate_model(model: dict[str, Any], harness_commit: str) -> dict[str, Any]:
    model_dir = Path(model["model_dir"]).resolve()
    expected_benchmarks = set(model["benchmarks"])
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for step in model["steps"]:
        checkpoint_dir = model_dir / "evals" / f"checkpoint_{step}"
        summary_path = checkpoint_dir / "eval_summary.json"
        summary_csv_path = checkpoint_dir / "eval_summary.csv"
        if not summary_path.is_file() or not summary_csv_path.is_file():
            raise FileNotFoundError(f"missing checkpoint summary at {checkpoint_dir}")

        summary = load_json(summary_path)
        checkpoint = summary.get("checkpoint", {})
        if checkpoint.get("step") != step:
            raise ValueError(f"{summary_path}: checkpoint step mismatch")
        if not isinstance(checkpoint.get("tokens_seen"), int):
            raise TypeError(f"{summary_path}: exact tokens_seen is required")

        evaluations = {
            entry.get("benchmark"): entry for entry in summary.get("evaluations", [])
        }
        missing = expected_benchmarks - set(evaluations)
        extra = set(evaluations) - expected_benchmarks
        unsafe_extra = {
            benchmark
            for benchmark in extra
            if not (
                evaluations[benchmark].get("status") == "unselected"
                and evaluations[benchmark].get("selected_attempt") is None
                and not evaluations[benchmark].get("metrics")
            )
        }
        if missing or unsafe_extra:
            raise ValueError(
                f"{summary_path}: benchmark mismatch; missing={sorted(missing)}, "
                f"unsafe_extra={sorted(unsafe_extra)}"
            )

        expected_revision = model["revisions"][str(step)]
        attempt_manifests: list[dict[str, Any]] = []

        for benchmark in sorted(expected_benchmarks):
            evaluation = evaluations[benchmark]
            if evaluation.get("status") != "succeeded" or not evaluation.get(
                "selected_attempt"
            ):
                raise ValueError(
                    f"{summary_path}: {benchmark} lacks a selected succeeded attempt"
                )
            attempt_path = (
                checkpoint_dir
                / benchmark
                / "attempts"
                / evaluation["selected_attempt"]
                / "attempt_manifest.json"
            )
            if not attempt_path.is_file():
                raise FileNotFoundError(
                    f"missing selected attempt manifest: {attempt_path}"
                )
            attempt_manifest = load_json(attempt_path)
            attempt_config = attempt_manifest.get("config", {})
            observed_commit = attempt_config.get("harness_commit")
            observed_revision = attempt_config.get("model", {}).get("revision")
            if observed_commit != harness_commit:
                raise ValueError(
                    f"{attempt_path}: harness commit {observed_commit!r} != {harness_commit!r}"
                )
            if observed_revision != expected_revision:
                raise ValueError(
                    f"{attempt_path}: revision {observed_revision!r} != {expected_revision!r}"
                )
            attempt_checkpoint = attempt_config.get("checkpoint", {})
            if (
                attempt_checkpoint.get("step") != step
                or attempt_checkpoint.get("tokens_seen") != checkpoint["tokens_seen"]
            ):
                raise ValueError(f"{attempt_path}: checkpoint identity mismatch")
            if (
                attempt_manifest.get("metadata", {}).get("training_run_id")
                != model["training_run_id"]
            ):
                raise ValueError(f"{attempt_path}: training run identity mismatch")
            selected_files = {
                "attempt_manifest.json": attempt_path,
                "status.json": attempt_path.parent / "status.json",
                "scores/family_summary.json": attempt_path.parent
                / "scores"
                / "family_summary.json",
                "scores/metrics.csv": attempt_path.parent / "scores" / "metrics.csv",
                "scores/metrics.json": attempt_path.parent / "scores" / "metrics.json",
            }
            for relative, selected_path in selected_files.items():
                if not selected_path.is_file():
                    raise FileNotFoundError(
                        f"missing selected final output {relative}: {selected_path}"
                    )
            status = load_json(selected_files["status.json"])
            if status.get("state") != "succeeded":
                raise ValueError(
                    f"{selected_files['status.json']}: status is not succeeded"
                )
            attempt_manifests.append(
                {
                    "benchmark": benchmark,
                    "files": [
                        {
                            "relative_path": relative,
                            "path": selected_path,
                            "sha256": sha256(selected_path),
                        }
                        for relative, selected_path in selected_files.items()
                    ],
                }
            )
            wandb_details = selected_wandb(evaluation)
            for field in ("run_id", "run_url"):
                if not wandb_details.get(field):
                    raise ValueError(f"{summary_path}: {benchmark} lacks W&B {field}")
            if wandb_details.get("training_run_id") != model["training_run_id"]:
                raise ValueError(
                    f"{summary_path}: {benchmark} W&B training run mismatch"
                )
            for kind in ("task_metric", "bpb"):
                metric = benchmark_metric(evaluation, kind)
                value = metric.get("value")
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(
                        f"{summary_path}: {benchmark} {kind} has non-finite value {value!r}"
                    )
                rows.append(
                    {
                        "model_label": model["label"],
                        "training_run_id": model["training_run_id"],
                        "checkpoint_step": step,
                        "tokens_seen": checkpoint["tokens_seen"],
                        "checkpoint_revision": expected_revision,
                        "benchmark": benchmark,
                        "kind": kind,
                        "metric": metric.get("metric"),
                        "value": value,
                        "higher_is_better": metric.get("higher_is_better"),
                        "selected_attempt": evaluation["selected_attempt"],
                        "eval_wandb_run_id": wandb_details.get("run_id"),
                        "eval_wandb_run_url": wandb_details.get("run_url"),
                        "completed_at": evaluation.get("completed_at"),
                    }
                )

        summaries.append(
            {
                "step": step,
                "tokens_seen": checkpoint["tokens_seen"],
                "revision": expected_revision,
                "json": summary_path,
                "csv": summary_csv_path,
                "json_sha256": sha256(summary_path),
                "csv_sha256": sha256(summary_csv_path),
                "attempt_manifests": attempt_manifests,
            }
        )

    return {
        "model": model,
        "model_dir": model_dir,
        "rows": rows,
        "summaries": summaries,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


DOMAIN_AVERAGES = {
    "common_sense",
    "science",
    "knowledge",
    "math",
    "code_reasoning",
    "olmes_basic_skills",
}


def model_domain_rows(
    validated: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    model = validated["model"]
    domain_config = model.get("domain_metrics")
    if not domain_config:
        return [], {}
    files = {
        "domain_metrics.csv": Path(domain_config["csv"]).resolve(),
        "domain_manifest.json": Path(domain_config["manifest"]).resolve(),
    }
    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing derived model metric file {name}: {path}")

    manifest_domains = set(load_json(files["domain_manifest.json"]).get("domains", {}))
    if manifest_domains != DOMAIN_AVERAGES:
        raise ValueError(
            f"{files['domain_manifest.json']}: domain mismatch; "
            f"missing={sorted(DOMAIN_AVERAGES - manifest_domains)}, "
            f"extra={sorted(manifest_domains - DOMAIN_AVERAGES)}"
        )

    checkpoint_tokens = {
        entry["step"]: entry["tokens_seen"] for entry in validated["summaries"]
    }
    summaries_by_path = {
        str(entry["json"].resolve()): entry for entry in validated["summaries"]
    }
    rows: list[dict[str, Any]] = []
    observed: dict[tuple[int, str, str], tuple[str, float]] = {}
    with files["domain_metrics.csv"].open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "plot_kind",
            "metric",
            "domain",
            "point_kind",
            "series_label",
            "step",
            "tokens",
            "value",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{files['domain_metrics.csv']}: missing fields {sorted(missing)}"
            )
        for line_number, row in enumerate(reader, start=2):
            plot_series_label = model.get("plot_series_label", model["label"])
            if row["point_kind"] != "series":
                continue
            source_summaries = {
                str(Path(value).resolve())
                for value in (row.get("source_summaries") or "").split(";")
                if value
            }
            matched_summaries = [
                summaries_by_path[path]
                for path in sorted(source_summaries & summaries_by_path.keys())
            ]
            if source_summaries:
                if not matched_summaries:
                    continue
                coordinates = {
                    (entry["step"], entry["tokens_seen"]) for entry in matched_summaries
                }
                if len(coordinates) != 1:
                    raise ValueError(
                        f"{files['domain_metrics.csv']}:{line_number}: domain row "
                        "maps to multiple checkpoints in one model"
                    )
                step, tokens = coordinates.pop()
            else:
                if row["series_label"] != plot_series_label:
                    continue
                step = int(row["step"])
                tokens = int(row["tokens"])
            plot_kind = row["plot_kind"]
            domain = row["domain"]
            if step not in checkpoint_tokens:
                raise ValueError(
                    f"{files['domain_metrics.csv']}:{line_number}: unexpected step {step}"
                )
            if tokens != checkpoint_tokens[step]:
                raise ValueError(
                    f"{files['domain_metrics.csv']}:{line_number}: token mismatch"
                )
            if plot_kind not in {"task_metrics", "bpb"}:
                raise ValueError(
                    f"{files['domain_metrics.csv']}:{line_number}: bad plot_kind"
                )
            if domain not in DOMAIN_AVERAGES:
                raise ValueError(
                    f"{files['domain_metrics.csv']}:{line_number}: bad domain {domain!r}"
                )
            value = float(row["value"])
            if not math.isfinite(value):
                raise ValueError(
                    f"{files['domain_metrics.csv']}:{line_number}: non-finite average"
                )
            key = (step, plot_kind, domain)
            if key in observed:
                if observed[key] == (row["metric"], value):
                    continue
                raise ValueError(
                    f"{files['domain_metrics.csv']}:{line_number}: conflicting "
                    f"duplicate {key}"
                )
            observed[key] = (row["metric"], value)
            rows.append(
                {
                    "model_label": model["label"],
                    "training_run_id": model["training_run_id"],
                    "checkpoint_step": step,
                    "tokens_seen": tokens,
                    "checkpoint_revision": model["revisions"][str(step)],
                    "benchmark": f"domain_average/{domain}",
                    "kind": "task_metric" if plot_kind == "task_metrics" else "bpb",
                    "metric": row["metric"],
                    "value": value,
                    "higher_is_better": plot_kind == "task_metrics",
                    "selected_attempt": "derived-from-selected-benchmarks",
                    "eval_wandb_run_id": "",
                    "eval_wandb_run_url": "",
                    "completed_at": "",
                }
            )
    expected = {
        (step, plot_kind, domain)
        for step in model["steps"]
        for plot_kind in ("task_metrics", "bpb")
        for domain in DOMAIN_AVERAGES
    }
    if set(observed) != expected:
        raise ValueError(
            f"{files['domain_metrics.csv']}: derived coverage mismatch; "
            f"missing={sorted(expected - set(observed))}, "
            f"extra={sorted(set(observed) - expected)}"
        )
    return rows, files


def artifact_version_ref(entity: str, project: str, artifact: Any) -> str:
    version = artifact.version
    if not version:
        raise RuntimeError(f"artifact {artifact.name} has no committed version")
    return f"{entity}/{project}/{artifact.name.split(':', 1)[0]}:{version}"


def publish_model(
    validated: dict[str, Any],
    config: dict[str, Any],
    staging: Path,
) -> dict[str, Any]:
    import wandb

    model = validated["model"]
    model_harness_commit = model.get("harness_commit", config["harness_commit"])
    model_stage = staging / model["artifact_name"]
    model_stage.mkdir(parents=True)
    derived_rows, derived_files = model_domain_rows(validated)
    all_metric_rows = validated["rows"] + derived_rows
    metrics_csv = model_stage / "checkpoint_metrics.csv"
    write_csv(metrics_csv, all_metric_rows)

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact_name": model["artifact_name"],
        "artifact_type": "evaluation-results",
        "label": model["label"],
        "training_run_id": model["training_run_id"],
        "training_run_url": model["training_run_url"],
        "model_dir": str(validated["model_dir"]),
        "harness_commit": model_harness_commit,
        "steps": model["steps"],
        "benchmarks": model["benchmarks"],
        "metric_rows": len(all_metric_rows),
        "raw_metric_rows": len(validated["rows"]),
        "derived_domain_metric_rows": len(derived_rows),
        "derived_domain_files": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in derived_files.items()
        },
        "checkpoint_summaries": [
            {
                key: (
                    [
                        {
                            inner_key: (
                                [
                                    {
                                        file_key: str(file_value)
                                        if isinstance(file_value, Path)
                                        else file_value
                                        for file_key, file_value in file_item.items()
                                    }
                                    for file_item in inner_value
                                ]
                                if inner_key == "files"
                                else str(inner_value)
                                if isinstance(inner_value, Path)
                                else inner_value
                            )
                            for inner_key, inner_value in item.items()
                        }
                        for item in value
                    ]
                    if key == "attempt_manifests"
                    else str(value)
                    if isinstance(value, Path)
                    else value
                )
                for key, value in entry.items()
            }
            for entry in validated["summaries"]
        ],
    }
    manifest_path = model_stage / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    run = wandb.init(
        entity=config["entity"],
        project=config["project"],
        name=f"consolidate-{model['training_run_id']}-{config['publication_id']}",
        group=config["comparison_name"],
        job_type="consolidate-evaluation-results",
        config={
            "training_run_id": model["training_run_id"],
            "training_run_url": model["training_run_url"],
            "model_dir": str(validated["model_dir"]),
            "steps": model["steps"],
            "harness_commit": model_harness_commit,
        },
        reinit="finish_previous",
    )
    artifact = wandb.Artifact(
        model["artifact_name"],
        type="evaluation-results",
        description=f"Selected checkpoint evaluation summaries for {model['label']}",
        metadata={
            "training_run_id": model["training_run_id"],
            "training_run_url": model["training_run_url"],
            "steps": model["steps"],
            "benchmark_count": len(model["benchmarks"]),
            "harness_commit": model_harness_commit,
        },
    )
    artifact.ttl = None
    artifact.add_file(str(metrics_csv), name="checkpoint_metrics.csv")
    artifact.add_file(str(manifest_path), name="bundle_manifest.json")
    for name, path in derived_files.items():
        artifact.add_file(str(path), name=f"derived/{name}")
    for summary in validated["summaries"]:
        prefix = f"checkpoints/checkpoint_{summary['step']}"
        artifact.add_file(str(summary["json"]), name=f"{prefix}/eval_summary.json")
        artifact.add_file(str(summary["csv"]), name=f"{prefix}/eval_summary.csv")
        for attempt in summary["attempt_manifests"]:
            for selected_file in attempt["files"]:
                artifact.add_file(
                    str(selected_file["path"]),
                    name=(
                        f"{prefix}/benchmarks/{attempt['benchmark']}/"
                        f"{selected_file['relative_path']}"
                    ),
                )
    committed = run.log_artifact(artifact, aliases=model["aliases"])
    committed.wait()
    run.summary["artifact_version"] = committed.version
    run.summary["metric_rows"] = len(all_metric_rows)
    run.summary["derived_domain_metric_rows"] = len(derived_rows)
    run_url = run.url
    artifact_url = committed.url
    ref = artifact_version_ref(config["entity"], config["project"], committed)
    run.finish()
    return {
        "name": model["artifact_name"],
        "ref": ref,
        "url": artifact_url,
        "run_url": run_url,
        "version": committed.version,
    }


def validate_plots(config: dict[str, Any]) -> list[dict[str, Any]]:
    plots: list[dict[str, Any]] = []
    domain_directories = config.get("domain_average_directories", {})
    if domain_directories and set(domain_directories) != set(
        config["plot_directories"]
    ):
        raise ValueError(
            "domain_average_directories must name the same axes as plot_directories"
        )
    for axis, directory_value in config["plot_directories"].items():
        directory = Path(directory_value).resolve()
        required = [
            "all_task_metrics.png",
            "all_bpb.png",
            "plot_data.csv",
            "plot_config.resolved.json",
            "plot_manifest.json",
        ]
        for name in required:
            path = directory / name
            if not path.is_file():
                raise FileNotFoundError(f"missing {axis} plot output: {path}")
        plot = {
            "axis": axis,
            "directory": directory,
            "files": {name: directory / name for name in required},
            "domain_files": {},
        }
        if axis in domain_directories:
            domain_directory = Path(domain_directories[axis]).resolve()
            domain_required = [
                "domain_task_metrics.png",
                "domain_bpb.png",
                "domain_metrics.csv",
                "domain_manifest.json",
            ]
            for name in domain_required:
                path = domain_directory / name
                if not path.is_file():
                    raise FileNotFoundError(
                        f"missing {axis} domain-average plot output: {path}"
                    )
            plot["domain_directory"] = domain_directory
            plot["domain_files"] = {
                name: domain_directory / name for name in domain_required
            }
        plots.append(plot)
    return plots


def publish_comparison(
    config: dict[str, Any],
    plots: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    staging: Path,
) -> dict[str, Any]:
    import wandb

    run = wandb.init(
        entity=config["entity"],
        project=config["project"],
        name=f"compare-{config['comparison_name']}-{config['publication_id']}",
        group=config["comparison_name"],
        job_type="compare-evaluation-results",
        config={
            "source_artifacts": [source["ref"] for source in sources],
            "harness_commit": config["harness_commit"],
            "axes": sorted(config["plot_directories"]),
        },
        reinit="finish_previous",
    )
    for source in sources:
        run.use_artifact(source["ref"], type="evaluation-results")

    comparison_stage = staging / config["comparison_artifact_name"]
    comparison_stage.mkdir(parents=True)
    source_manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_artifacts": sources,
        "harness_commit": config["harness_commit"],
        "reference_csv": {
            "path": config["reference_csv"],
            "sha256": sha256(Path(config["reference_csv"])),
        },
        "random_baselines": {
            "path": config["random_baselines"],
            "sha256": sha256(Path(config["random_baselines"])),
        },
        "domain_average_outputs": [
            {
                "axis": plot["axis"],
                "files": {
                    name: {"path": str(path), "sha256": sha256(path)}
                    for name, path in plot["domain_files"].items()
                },
            }
            for plot in plots
            if plot["domain_files"]
        ],
    }
    source_manifest_path = comparison_stage / "comparison_manifest.json"
    source_manifest_path.write_text(
        json.dumps(source_manifest, indent=2) + "\n", encoding="utf-8"
    )

    artifact = wandb.Artifact(
        config["comparison_artifact_name"],
        type="evaluation-report",
        description=config["comparison_description"],
        metadata={
            "source_artifacts": [source["ref"] for source in sources],
            "harness_commit": config["harness_commit"],
            "axes": [plot["axis"] for plot in plots],
        },
    )
    artifact.ttl = None
    artifact.add_file(str(source_manifest_path), name="comparison_manifest.json")
    artifact.add_file(
        config["reference_csv"], name="references/qwen35_reference_metrics.csv"
    )
    artifact.add_file(
        config["random_baselines"], name="references/random_baselines.json"
    )

    media: dict[str, Any] = {}
    for plot in plots:
        axis = plot["axis"]
        for name, path in plot["files"].items():
            artifact.add_file(str(path), name=f"plots/{axis}/{name}")
        for name, path in plot["domain_files"].items():
            artifact.add_file(str(path), name=f"plots/{axis}/domain_averages/{name}")
        media[f"plots/{axis}/task_metrics"] = wandb.Image(
            str(plot["files"]["all_task_metrics.png"]),
            caption=f"All task metrics — {axis} axis",
        )
        media[f"plots/{axis}/bpb"] = wandb.Image(
            str(plot["files"]["all_bpb.png"]),
            caption=f"All BPB metrics — {axis} axis",
        )
        if plot["domain_files"]:
            media[f"plots/{axis}/domain_task_metrics"] = wandb.Image(
                str(plot["domain_files"]["domain_task_metrics.png"]),
                caption=f"Domain-specific task averages — {axis} axis",
            )
            media[f"plots/{axis}/domain_bpb"] = wandb.Image(
                str(plot["domain_files"]["domain_bpb.png"]),
                caption=f"Domain-specific BPB averages — {axis} axis",
            )
    run.log(media)
    committed = run.log_artifact(artifact, aliases=["latest", "complete"])
    committed.wait()
    run.summary["artifact_version"] = committed.version
    run.summary["source_artifacts"] = [source["ref"] for source in sources]
    result = {
        "name": config["comparison_artifact_name"],
        "ref": artifact_version_ref(config["entity"], config["project"], committed),
        "url": committed.url,
        "run_id": run.id,
        "run_name": run.name,
        "run_url": run.url,
        "version": committed.version,
        "media_keys": sorted(media),
    }
    run.finish()
    return result


def create_report(
    config: dict[str, Any],
    sources: list[dict[str, Any]],
    comparison: dict[str, Any],
) -> str:
    import wandb
    import wandb_workspaces.reports.v2 as wr

    source_lines = "\n".join(
        f"- [{source['name']}:{source['version']}]({source['url']})"
        for source in sources
    )
    comparison_run = wandb.Api().run(
        f"{config['entity']}/{config['project']}/{comparison['run_id']}"
    )
    run_files = [item.name for item in comparison_run.files()]
    media_sections = [
        (
            "All benchmark curves",
            [
                ("plots/step/task_metrics", "Step axis — all task metrics"),
                ("plots/step/bpb", "Step axis — all BPB metrics"),
                ("plots/tokens/task_metrics", "Token axis — all task metrics"),
                ("plots/tokens/bpb", "Token axis — all BPB metrics"),
            ],
        ),
        (
            "Domain-specific averages",
            [
                (
                    "plots/step/domain_task_metrics",
                    "Step axis — average on domain-specific task metrics",
                ),
                (
                    "plots/step/domain_bpb",
                    "Step axis — average on domain-specific BPB",
                ),
                (
                    "plots/tokens/domain_task_metrics",
                    "Token axis — average on domain-specific task metrics",
                ),
                (
                    "plots/tokens/domain_bpb",
                    "Token axis — average on domain-specific BPB",
                ),
            ],
        ),
    ]
    curve_blocks: list[Any] = []
    for section_title, media_order in media_sections:
        section_blocks: list[Any] = []
        for media_key, caption in media_order:
            if media_key not in comparison["media_keys"]:
                continue
            prefix = f"media/images/{media_key}_"
            matches = [name for name in run_files if name.startswith(prefix)]
            if len(matches) != 1:
                raise ValueError(
                    f"expected one logged image for {media_key}, found {matches}"
                )
            section_blocks.extend(
                [
                    wr.H3(text=caption),
                    wr.Image(
                        url=comparison_run.file(matches[0]).url.replace(" ", "%20"),
                        caption=caption,
                    ),
                ]
            )
        if section_blocks:
            curve_blocks.extend([wr.H2(text=section_title), *section_blocks])

    coverage_blocks = [
        wr.H1(text="Evaluation coverage"),
        wr.MarkdownBlock(
            text=(
                f"Harness commit: `{config['harness_commit']}`\n\n"
                f"Source artifacts:\n{source_lines}\n\n"
                f"Comparison artifact: "
                f"[{comparison['name']}:{comparison['version']}]({comparison['url']})"
            )
        ),
        wr.H1(text="Checkpoint curves"),
        *curve_blocks,
    ]
    default_notes = [
        wr.H1(text="Your research notes"),
        wr.P(
            text=(
                "Add hypotheses, anomalies, interpretation, and follow-up decisions here. "
                "This section is intentionally editable and is not overwritten by the publisher."
            )
        ),
    ]
    existing_report_url = config.get("existing_report_url")
    if existing_report_url:
        report = wr.Report.from_url(existing_report_url)
        notes_index = next(
            (
                index
                for index, block in enumerate(report.blocks)
                if isinstance(block, wr.H1) and block.text == "Your research notes"
            ),
            None,
        )
        notes = (
            report.blocks[notes_index:] if notes_index is not None else default_notes
        )
        report.title = config["report_title"]
        report.description = config["comparison_description"]
        report.width = "fluid"
        report.blocks = [*coverage_blocks, *notes]
    else:
        report = wr.Report(
            entity=config["entity"],
            project=config["project"],
            title=config["report_title"],
            description=config["comparison_description"],
            width="fluid",
            blocks=[*coverage_blocks, *default_notes],
        )
    report.save()
    return report.url


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Validate/publish only this training run ID; repeat as needed",
    )
    parser.add_argument("--publish", action="store_true")
    parser.add_argument(
        "--publish-results-only",
        action="store_true",
        help="Publish only per-model evaluation-results artifacts; do not plot or compare",
    )
    parser.add_argument("--create-report", action="store_true")
    parser.add_argument(
        "--report-from-receipt",
        type=Path,
        help="Create the editable report from an already-published receipt",
    )
    args = parser.parse_args()

    config = load_json(args.config)
    if args.report_from_receipt:
        receipt = load_json(args.report_from_receipt)
        if receipt.get("report_url"):
            raise ValueError(
                f"receipt already has a report URL: {receipt['report_url']}"
            )
        report_url = create_report(
            config,
            receipt["source_artifacts"],
            receipt["comparison_artifact"],
        )
        receipt["report_url"] = report_url
        receipt["report_created_at"] = datetime.now(timezone.utc).isoformat()
        receipt_paths = {
            args.report_from_receipt,
            *(Path(path) for path in receipt.get("model_local_receipts", [])),
        }
        for receipt_path in receipt_paths:
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(
                json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(receipt, indent=2))
        return 0

    models = config["models"]
    if args.model:
        selected = set(args.model)
        models = [model for model in models if model["training_run_id"] in selected]
        missing = selected - {model["training_run_id"] for model in models}
        if missing:
            parser.error(f"unknown --model training run ID(s): {sorted(missing)}")
    validated = [
        validate_model(model, model.get("harness_commit", config["harness_commit"]))
        for model in models
    ]
    derived_counts = {
        entry["model"]["training_run_id"]: len(model_domain_rows(entry)[0])
        for entry in validated
    }
    print(
        json.dumps(
            {
                "validated_models": [
                    entry["model"]["training_run_id"] for entry in validated
                ],
                "metric_rows": {
                    entry["model"]["training_run_id"]: (
                        len(entry["rows"])
                        + derived_counts[entry["model"]["training_run_id"]]
                    )
                    for entry in validated
                },
                "derived_domain_metric_rows": derived_counts,
            },
            indent=2,
        )
    )
    if args.publish_results_only:
        with tempfile.TemporaryDirectory(prefix="eval-results-") as temporary:
            staging = Path(temporary)
            sources = [publish_model(entry, config, staging) for entry in validated]
            receipts = []
            for entry, source in zip(validated, sources, strict=True):
                receipt = {
                    "schema_version": 1,
                    "published_at": datetime.now(timezone.utc).isoformat(),
                    "entity": config["entity"],
                    "project": config["project"],
                    "training_run_id": entry["model"]["training_run_id"],
                    "source_artifact": source,
                    "plots_included": False,
                }
                receipt_path = (
                    entry["model_dir"]
                    / "evals"
                    / "archive_receipts"
                    / f"{entry['model']['artifact_name']}.json"
                )
                receipt_path.parent.mkdir(parents=True, exist_ok=True)
                receipt_path.write_text(
                    json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
                )
                receipts.append({**receipt, "receipt_path": str(receipt_path)})
            print(json.dumps({"published_results": receipts}, indent=2))
        return 0

    if not args.publish:
        return 0

    plots = validate_plots(config)
    with tempfile.TemporaryDirectory(prefix="eval-archive-") as temporary:
        staging = Path(temporary)
        sources = []
        for entry in validated:
            existing = entry["model"].get("published_artifact")
            sources.append(existing or publish_model(entry, config, staging))
        comparison = publish_comparison(config, plots, sources, staging)
        report_url = (
            create_report(config, sources, comparison) if args.create_report else None
        )
        receipt_name = f"{config['comparison_artifact_name']}.json"
        receipt_paths = {
            Path(config["receipt_path"]),
            *(
                entry["model_dir"] / "evals" / "archive_receipts" / receipt_name
                for entry in validated
            ),
        }
        receipt = {
            "schema_version": 1,
            "published_at": datetime.now(timezone.utc).isoformat(),
            "entity": config["entity"],
            "project": config["project"],
            "source_artifacts": sources,
            "comparison_artifact": comparison,
            "report_url": report_url,
            "model_local_receipts": sorted(str(path) for path in receipt_paths),
        }
        for receipt_path in receipt_paths:
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(
                json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
