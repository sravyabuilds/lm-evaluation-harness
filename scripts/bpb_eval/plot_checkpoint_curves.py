#!/usr/bin/env python3
"""Render checkpoint curves directly from model-local eval summaries.

The JSON configuration names one primary series, any number of reference or
control series, benchmark metric selectors, and optional horizontal baselines.
Each series is discovered from either one model directory or an ordered list of
lineage segments.  Segments let a resumed training run continue the same curve
as its parent while preserving every source summary in the plot manifest.  The
two output figures and their resolved inputs are written below the primary
series' newest model directory unless ``output_model_dir`` is configured.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


SCHEMA_VERSION = 1
PLOT_KINDS = ("task_metrics", "bpb")
ROLES = ("primary", "reference", "control")
PLOT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
CSV_FIELDS = (
    "plot_kind",
    "benchmark",
    "benchmark_label",
    "point_kind",
    "series_id",
    "series_label",
    "role",
    "step",
    "tokens",
    "x_value",
    "metric",
    "filter",
    "value",
    "higher_is_better",
    "source_summary",
    "source_summaries",
    "source_segment",
    "source_step",
    "selected_attempt",
)

ROLE_STYLES = {
    "primary": {"color": "#2563EB", "marker": "o", "linewidth": 2.1},
    "reference": {"color": "#0D9488", "marker": "s", "linewidth": 2.0},
    "control": {"color": "#D97706", "marker": "D", "linewidth": 2.0},
}
BASELINE_COLORS = ("#D97706", "#059669", "#0891B2", "#4B5563")
DIRECTORY_MODE = 0o2775
FILE_MODE = 0o664


def _ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(DIRECTORY_MODE)
    return path


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _finite_number(value: Any, where: str, *, allow_none: bool = False) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Expected a number at {where}, found {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Expected a finite number at {where}, found {value!r}")
    return result


def _nonempty_string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a non-empty string at {where}")
    return value.strip()


def _resolve_path(value: Any, where: str, base_dir: Path) -> Path:
    raw = _nonempty_string(value, where)
    path = Path(raw).expanduser()
    return (base_dir / path).resolve() if not path.is_absolute() else path.resolve()


def _validate_selector(
    value: Any, where: str, *, default_metric: str | None = None
) -> dict[str, str]:
    if value is None and default_metric is not None:
        return {"metric": default_metric}
    if not isinstance(value, dict):
        raise TypeError(f"Expected an object at {where}")
    selector = {"metric": _nonempty_string(value.get("metric"), f"{where}.metric")}
    for key in ("task", "filter"):
        if key in value:
            selector[key] = _nonempty_string(value[key], f"{where}.{key}")
    return selector


def _optional_integer(value: Any, where: str, *, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Expected an integer at {where}, found {value!r}")
    return value


def _token_accounting(value: Any, where: str) -> dict[str, float] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise TypeError(f"Expected an object at {where}")
    if "tokens_per_step" in value:
        tokens_per_step = _finite_number(
            value["tokens_per_step"], f"{where}.tokens_per_step"
        )
    else:
        batch = _finite_number(
            value.get("global_batch_size"), f"{where}.global_batch_size"
        )
        sequence = _finite_number(
            value.get("sequence_length"), f"{where}.sequence_length"
        )
        tokens_per_step = batch * sequence
    if tokens_per_step <= 0:
        raise ValueError(f"{where} must be positive")
    return {"tokens_per_step": tokens_per_step}


def load_plot_config(path: Path) -> dict[str, Any]:
    """Load, validate, and resolve a plot configuration."""
    path = path.resolve()
    config = _read_json(path)
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported plot config schema_version in {path}: "
            f"{config.get('schema_version')!r}"
        )
    plot_name = _nonempty_string(config.get("plot_name"), "plot_name")
    if not PLOT_NAME_RE.fullmatch(plot_name):
        raise ValueError(
            "plot_name may contain only letters, numbers, dots, underscores, "
            "and hyphens"
        )
    x_axis = config.get("x_axis", "step")
    if x_axis not in {"step", "tokens"}:
        raise ValueError("x_axis must be 'step' or 'tokens'")

    raw_series = config.get("series")
    if not isinstance(raw_series, list) or not raw_series:
        raise ValueError("series must be a non-empty list")
    series = []
    seen_series = set()
    role_counts = dict.fromkeys(ROLES, 0)
    for index, item in enumerate(raw_series):
        where = f"series[{index}]"
        if not isinstance(item, dict):
            raise TypeError(f"Expected an object at {where}")
        series_id = _nonempty_string(item.get("id"), f"{where}.id")
        if series_id in seen_series:
            raise ValueError(f"Duplicate series id: {series_id}")
        seen_series.add(series_id)
        role = item.get("role")
        if role not in ROLES:
            raise ValueError(f"{where}.role must be one of {ROLES}")
        role_counts[role] += 1
        style = dict(ROLE_STYLES[role])
        if "style" in item:
            if not isinstance(item["style"], dict):
                raise ValueError(f"Expected an object at {where}.style")
            for key in ("color", "marker", "linestyle"):
                if key in item["style"]:
                    style[key] = _nonempty_string(
                        item["style"][key], f"{where}.style.{key}"
                    )
            if "linewidth" in item["style"]:
                style["linewidth"] = _finite_number(
                    item["style"]["linewidth"], f"{where}.style.linewidth"
                )
        style.setdefault("linestyle", "-")

        resolved_accounting = _token_accounting(
            item.get("token_accounting"), f"{where}.token_accounting"
        )

        raw_segments = item.get("segments")
        if raw_segments is None:
            model_dir = _resolve_path(
                item.get("model_dir"), f"{where}.model_dir", path.parent
            )
            segments = [
                {
                    "id": "main",
                    "model_dir": str(model_dir),
                    "step_offset": 0,
                    "token_offset": 0,
                    "min_step": None,
                    "max_step": None,
                    "token_accounting": resolved_accounting,
                }
            ]
        else:
            if "model_dir" in item:
                raise ValueError(
                    f"{where} cannot define both model_dir and segments; use "
                    "output_model_dir to choose the plot destination"
                )
            if not isinstance(raw_segments, list) or not raw_segments:
                raise ValueError(f"{where}.segments must be a non-empty list")
            segments = []
            seen_segment_ids: set[str] = set()
            for segment_index, segment in enumerate(raw_segments):
                segment_where = f"{where}.segments[{segment_index}]"
                if not isinstance(segment, dict):
                    raise TypeError(f"Expected an object at {segment_where}")
                segment_id = _nonempty_string(
                    segment.get("id", f"segment-{segment_index + 1}"),
                    f"{segment_where}.id",
                )
                if segment_id in seen_segment_ids:
                    raise ValueError(
                        f"Duplicate segment id {segment_id!r} in series {series_id!r}"
                    )
                seen_segment_ids.add(segment_id)
                minimum = segment.get("min_step")
                maximum = segment.get("max_step")
                if minimum is not None:
                    minimum = _optional_integer(minimum, f"{segment_where}.min_step")
                    if minimum < 0:
                        raise ValueError(f"{segment_where}.min_step cannot be negative")
                if maximum is not None:
                    maximum = _optional_integer(maximum, f"{segment_where}.max_step")
                    if maximum < 0:
                        raise ValueError(f"{segment_where}.max_step cannot be negative")
                if minimum is not None and maximum is not None and minimum > maximum:
                    raise ValueError(f"{segment_where}.min_step cannot exceed max_step")
                segment_accounting = _token_accounting(
                    segment.get("token_accounting"),
                    f"{segment_where}.token_accounting",
                )
                segments.append(
                    {
                        "id": segment_id,
                        "model_dir": str(
                            _resolve_path(
                                segment.get("model_dir"),
                                f"{segment_where}.model_dir",
                                path.parent,
                            )
                        ),
                        "step_offset": _optional_integer(
                            segment.get("step_offset"),
                            f"{segment_where}.step_offset",
                        ),
                        "token_offset": _optional_integer(
                            segment.get("token_offset"),
                            f"{segment_where}.token_offset",
                        ),
                        "min_step": minimum,
                        "max_step": maximum,
                        "token_accounting": segment_accounting
                        if segment_accounting is not None
                        else resolved_accounting,
                    }
                )
            model_dir = _resolve_path(
                item.get("output_model_dir", segments[-1]["model_dir"]),
                f"{where}.output_model_dir",
                path.parent,
            )

        series.append(
            {
                "id": series_id,
                "label": _nonempty_string(
                    item.get("label", series_id), f"{where}.label"
                ),
                "role": role,
                "model_dir": str(model_dir),
                "segments": segments,
                "token_accounting": resolved_accounting,
                "style": style,
            }
        )
    if role_counts["primary"] != 1:
        raise ValueError("Exactly one series must have role='primary'")

    raw_benchmarks = config.get("benchmarks")
    if not isinstance(raw_benchmarks, list) or not raw_benchmarks:
        raise ValueError("benchmarks must be a non-empty list")
    benchmarks = []
    seen_benchmarks = set()
    for index, item in enumerate(raw_benchmarks):
        where = f"benchmarks[{index}]"
        if not isinstance(item, dict):
            raise TypeError(f"Expected an object at {where}")
        benchmark_id = _nonempty_string(item.get("id"), f"{where}.id")
        if benchmark_id in seen_benchmarks:
            raise ValueError(f"Duplicate benchmark id: {benchmark_id}")
        seen_benchmarks.add(benchmark_id)
        benchmarks.append(
            {
                "id": benchmark_id,
                "evaluation": _nonempty_string(
                    item.get("evaluation", benchmark_id), f"{where}.evaluation"
                ),
                "label": _nonempty_string(
                    item.get("label", benchmark_id), f"{where}.label"
                ),
                "task_metric": _validate_selector(
                    item.get("task_metric"), f"{where}.task_metric"
                ),
                "bpb_metric": _validate_selector(
                    item.get("bpb_metric"),
                    f"{where}.bpb_metric",
                    default_metric="bpb",
                ),
            }
        )

    raw_baselines = config.get("baselines", [])
    if not isinstance(raw_baselines, list):
        raise TypeError("baselines must be a list")
    baselines = []
    seen_baselines = set()
    for index, item in enumerate(raw_baselines):
        where = f"baselines[{index}]"
        if not isinstance(item, dict):
            raise TypeError(f"Expected an object at {where}")
        baseline_id = _nonempty_string(item.get("id"), f"{where}.id")
        if baseline_id in seen_baselines:
            raise ValueError(f"Duplicate baseline id: {baseline_id}")
        seen_baselines.add(baseline_id)
        values = item.get("values")
        if not isinstance(values, dict):
            raise TypeError(f"Expected an object at {where}.values")
        resolved_values: dict[str, dict[str, float | None]] = {}
        for kind in PLOT_KINDS:
            raw_kind = values.get(kind, {})
            if not isinstance(raw_kind, dict):
                raise TypeError(f"Expected an object at {where}.values.{kind}")
            unknown = set(raw_kind) - seen_benchmarks
            if unknown:
                raise ValueError(
                    f"Unknown benchmark(s) at {where}.values.{kind}: {sorted(unknown)}"
                )
            resolved_values[kind] = {
                benchmark: _finite_number(
                    value,
                    f"{where}.values.{kind}.{benchmark}",
                    allow_none=True,
                )
                for benchmark, value in raw_kind.items()
            }
        baselines.append(
            {
                "id": baseline_id,
                "label": _nonempty_string(
                    item.get("label", baseline_id), f"{where}.label"
                ),
                "color": _nonempty_string(
                    item.get("color", BASELINE_COLORS[index % len(BASELINE_COLORS)]),
                    f"{where}.color",
                ),
                "linestyle": _nonempty_string(
                    item.get("linestyle", ":"), f"{where}.linestyle"
                ),
                "values": resolved_values,
            }
        )

    raw_random = config.get("random_baselines", {})
    if not isinstance(raw_random, dict):
        raise TypeError("random_baselines must be an object")
    unknown_random = set(raw_random) - seen_benchmarks
    if unknown_random:
        raise ValueError(
            f"Unknown random baseline benchmark(s): {sorted(unknown_random)}"
        )
    random_baselines = {
        benchmark: _finite_number(
            value, f"random_baselines.{benchmark}", allow_none=True
        )
        for benchmark, value in raw_random.items()
    }

    figure = config.get("figure", {})
    if not isinstance(figure, dict):
        raise TypeError("figure must be an object")
    dpi = int(figure.get("dpi", 180))
    if dpi <= 0:
        raise ValueError("figure.dpi must be positive")
    columns = int(
        figure.get("columns", min(5, max(1, math.ceil(math.sqrt(len(benchmarks))))))
    )
    if columns <= 0:
        raise ValueError("figure.columns must be positive")

    return {
        "schema_version": SCHEMA_VERSION,
        "plot_name": plot_name,
        "x_axis": x_axis,
        "series": series,
        "benchmarks": benchmarks,
        "baselines": baselines,
        "random_baselines": random_baselines,
        "figure": {"dpi": dpi, "columns": columns},
        "source_config": str(path),
    }


def _checkpoint_tokens(
    summary: dict[str, Any],
    series: dict[str, Any],
    segment: dict[str, Any],
    *,
    required: bool,
) -> int | None:
    checkpoint = summary["checkpoint"]
    exact = checkpoint.get("tokens_seen")
    if exact is None:
        manifest = summary.get("checkpoint_manifest")
        if isinstance(manifest, dict):
            manifest_checkpoint = manifest.get("checkpoint")
            if isinstance(manifest_checkpoint, dict):
                exact = manifest_checkpoint.get("tokens_seen")
    if exact is not None:
        value = _finite_number(exact, "checkpoint.tokens_seen")
        if value < 0:
            raise ValueError("checkpoint.tokens_seen cannot be negative")
        if not value.is_integer():
            raise ValueError("checkpoint.tokens_seen must be an integer")
        result = int(value) + segment["token_offset"]
        if result < 0:
            raise ValueError(
                f"Segment {segment['id']!r} produces a negative token count"
            )
        return result
    accounting = segment.get("token_accounting") or series.get("token_accounting")
    if accounting is not None:
        step = checkpoint.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("checkpoint.step must be a non-negative integer")
        result = step * accounting["tokens_per_step"] + segment["token_offset"]
        if not result.is_integer():
            raise ValueError(
                f"Derived token count is not an integer for {series['id']}"
            )
        if result < 0:
            raise ValueError(
                f"Segment {segment['id']!r} produces a negative token count"
            )
        return int(result)
    if required:
        raise ValueError(
            f"Series {series['id']!r} needs checkpoint.tokens_seen or token_accounting "
            "when x_axis='tokens'"
        )
    return None


def _selected_metric(
    evaluation: dict[str, Any],
    selector: dict[str, str],
    *,
    expected_kind: str,
    source: Path,
) -> dict[str, Any] | None:
    if evaluation.get("status") != "succeeded" or not evaluation.get(
        "selected_attempt"
    ):
        return None
    metrics = evaluation.get("metrics", [])
    if not isinstance(metrics, list):
        raise TypeError(f"Expected a metrics list in {source}")
    matches = []
    for row in metrics:
        if not isinstance(row, dict) or row.get("metric") != selector["metric"]:
            continue
        if "task" in selector and row.get("task") != selector["task"]:
            continue
        if "filter" in selector and row.get("filter") != selector["filter"]:
            continue
        matches.append(row)
    if not matches:
        return None
    if len(matches) > 1:
        matching_kind = [row for row in matches if row.get("kind") == expected_kind]
        if len(matching_kind) == 1:
            matches = matching_kind
    if len(matches) > 1 and "task" not in selector:
        aggregate = [
            row
            for row in matches
            if row.get("scope") == "benchmark"
            or row.get("task") in {None, "", evaluation.get("benchmark")}
        ]
        matching_kind = [row for row in aggregate if row.get("kind") == expected_kind]
        if len(matching_kind) == 1:
            aggregate = matching_kind
        if len(aggregate) == 1:
            matches = aggregate
    if len(matches) != 1:
        identities = [
            (row.get("task"), row.get("metric"), row.get("filter")) for row in matches
        ]
        raise ValueError(
            f"Metric selector {selector} is ambiguous in {source}: {identities}. "
            "Add task and/or filter to the plot config."
        )
    value = matches[0].get("value")
    if value is None:
        return None
    _finite_number(value, f"metric value in {source}")
    return matches[0]


def _checkpoint_identity(summary: dict[str, Any]) -> str | None:
    manifest = summary.get("checkpoint_manifest")
    checkpoint = manifest.get("checkpoint") if isinstance(manifest, dict) else None
    if not isinstance(checkpoint, dict):
        return None
    for key in ("metadata_sha256", "trainer_metadata_sha256"):
        value = checkpoint.get(key)
        if isinstance(value, str) and value:
            return f"{key}:{value}"
    return None


def _merge_lineage_point(
    existing: dict[str, Any], incoming: dict[str, Any], series_id: str
) -> dict[str, Any]:
    existing_identity = existing["checkpoint_identity"]
    incoming_identity = incoming["checkpoint_identity"]
    if (
        existing_identity is not None
        and incoming_identity is not None
        and existing_identity != incoming_identity
    ):
        raise ValueError(
            f"Lineage series {series_id!r} maps different checkpoint revisions to "
            f"x={incoming['x_value']}: {existing_identity!r} vs {incoming_identity!r}"
        )
    for coordinate in ("step", "tokens"):
        left = existing[coordinate]
        right = incoming[coordinate]
        if left is not None and right is not None and left != right:
            token_axis_overlap = (
                coordinate == "step"
                and existing["x_value"] == existing["tokens"]
                and incoming["x_value"] == incoming["tokens"]
            )
            if token_axis_overlap:
                continue
            raise ValueError(
                f"Lineage series {series_id!r} has conflicting {coordinate} "
                f"at x={incoming['x_value']}: {left} vs {right}"
            )
    merged_rows: dict[tuple[str, str], dict[str, Any]] = {
        (row["plot_kind"], row["benchmark"]): row for row in existing["rows"]
    }
    for row in incoming["rows"]:
        key = (row["plot_kind"], row["benchmark"])
        previous = merged_rows[key]
        if (
            previous["value"] is not None
            and row["value"] is not None
            and previous["value"] != row["value"]
        ):
            raise ValueError(
                f"Lineage series {series_id!r} has conflicting {key} values at "
                f"x={incoming['x_value']}: {previous['value']} vs {row['value']}"
            )
        previous_sources = {
            value
            for value in previous.get(
                "source_summaries", previous.get("source_summary", "")
            ).split(";")
            if value
        }
        incoming_sources = {
            value
            for value in row.get(
                "source_summaries", row.get("source_summary", "")
            ).split(";")
            if value
        }
        selected = (
            row if row["value"] is not None or previous["value"] is None else previous
        )
        merged_rows[key] = {
            **selected,
            "source_summaries": ";".join(sorted(previous_sources | incoming_sources)),
        }
    return {
        **incoming,
        "checkpoint_identity": incoming_identity or existing_identity,
        "rows": list(merged_rows.values()),
    }


def _summary_rows_for_series(
    series: dict[str, Any], config: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    points: dict[int, dict[str, Any]] = {}
    inputs: list[dict[str, Any]] = []
    for segment_index, segment in enumerate(series["segments"]):
        earlier_coordinates = set(points)
        segment_coordinates: list[int] = []
        evals_dir = Path(segment["model_dir"]) / "evals"
        summaries = sorted(evals_dir.glob("checkpoint_*/eval_summary.json"))
        if not summaries:
            raise ValueError(f"No checkpoint eval summaries found below {evals_dir}")
        for path in summaries:
            summary = _read_json(path)
            if summary.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"Unsupported eval summary schema_version in {path}")
            checkpoint = summary.get("checkpoint")
            if not isinstance(checkpoint, dict):
                raise TypeError(f"Missing checkpoint object in {path}")
            source_step = checkpoint.get("step")
            if (
                isinstance(source_step, bool)
                or not isinstance(source_step, int)
                or source_step < 0
            ):
                raise ValueError(f"Invalid checkpoint.step in {path}: {source_step!r}")
            if segment["min_step"] is not None and source_step < segment["min_step"]:
                continue
            if segment["max_step"] is not None and source_step > segment["max_step"]:
                continue
            step = source_step + segment["step_offset"]
            if step < 0:
                raise ValueError(
                    f"Segment {segment['id']!r} maps step {source_step} below zero"
                )
            tokens = _checkpoint_tokens(
                summary,
                series,
                segment,
                required=config["x_axis"] == "tokens",
            )
            x_value = step if config["x_axis"] == "step" else tokens
            assert x_value is not None
            segment_coordinates.append(x_value)
            evaluations = summary.get("evaluations", [])
            if not isinstance(evaluations, list):
                raise TypeError(f"Expected an evaluations list in {path}")
            by_benchmark: dict[str, dict[str, Any]] = {}
            for evaluation in evaluations:
                if not isinstance(evaluation, dict):
                    raise TypeError(f"Expected evaluation objects in {path}")
                name = evaluation.get("benchmark")
                if not isinstance(name, str):
                    raise TypeError(f"Evaluation without a benchmark in {path}")
                if name in by_benchmark:
                    raise ValueError(f"Duplicate evaluation {name!r} in {path}")
                by_benchmark[name] = evaluation

            resolved_path = str(path.resolve())
            inputs.append(
                {
                    "path": resolved_path,
                    "sha256": _sha256(path),
                    "series_id": series["id"],
                    "segment_id": segment["id"],
                    "segment_index": segment_index,
                    "source_step": source_step,
                    "plotted_step": step,
                    "plotted_tokens": tokens,
                }
            )
            point_rows = []
            for benchmark in config["benchmarks"]:
                evaluation = by_benchmark.get(benchmark["evaluation"])
                for kind, selector_key in (
                    ("task_metrics", "task_metric"),
                    ("bpb", "bpb_metric"),
                ):
                    metric = (
                        _selected_metric(
                            evaluation,
                            benchmark[selector_key],
                            expected_kind="task_metric"
                            if kind == "task_metrics"
                            else "bpb",
                            source=path,
                        )
                        if evaluation is not None
                        else None
                    )
                    value = metric.get("value") if metric is not None else None
                    higher = (
                        metric.get("higher_is_better")
                        if metric is not None
                        else kind == "task_metrics"
                    )
                    point_rows.append(
                        {
                            "plot_kind": kind,
                            "benchmark": benchmark["id"],
                            "benchmark_label": benchmark["label"],
                            "point_kind": "series",
                            "series_id": series["id"],
                            "series_label": series["label"],
                            "role": series["role"],
                            "step": step,
                            "tokens": tokens,
                            "x_value": x_value,
                            "metric": benchmark[selector_key]["metric"],
                            "filter": benchmark[selector_key].get("filter", ""),
                            "value": value,
                            "higher_is_better": higher,
                            "source_summary": resolved_path,
                            "source_summaries": resolved_path,
                            "source_segment": segment["id"],
                            "source_step": source_step,
                            "selected_attempt": (
                                evaluation.get("selected_attempt", "")
                                if evaluation is not None
                                else ""
                            ),
                        }
                    )
            point = {
                "x_value": x_value,
                "step": step,
                "tokens": tokens,
                "checkpoint_identity": _checkpoint_identity(summary),
                "rows": point_rows,
            }
            if x_value in points:
                points[x_value] = _merge_lineage_point(
                    points[x_value], point, series["id"]
                )
            else:
                points[x_value] = point
        if earlier_coordinates and segment_coordinates:
            previous_max = max(earlier_coordinates)
            retrograde = sorted(
                coordinate
                for coordinate in segment_coordinates
                if coordinate < previous_max and coordinate not in earlier_coordinates
            )
            if retrograde:
                raise ValueError(
                    f"Lineage segment {segment['id']!r} introduces coordinates before "
                    f"the preceding segment ends at {previous_max}: {retrograde[:5]}. "
                    "Derive step_offset/token_offset from training metadata and verify "
                    "the resume seam."
                )
    rows = [row for x_value in sorted(points) for row in points[x_value]["rows"]]
    return rows, inputs


def build_plot_data(
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Build long-form plot rows and a hashed input-summary inventory."""
    rows = []
    inputs = []
    for series in config["series"]:
        series_rows, series_inputs = _summary_rows_for_series(series, config)
        rows.extend(series_rows)
        inputs.extend(series_inputs)
    for baseline in config["baselines"]:
        for kind in PLOT_KINDS:
            for benchmark in config["benchmarks"]:
                if benchmark["id"] not in baseline["values"][kind]:
                    continue
                rows.append(
                    {
                        "plot_kind": kind,
                        "benchmark": benchmark["id"],
                        "benchmark_label": benchmark["label"],
                        "point_kind": "baseline",
                        "series_id": baseline["id"],
                        "series_label": baseline["label"],
                        "role": "baseline",
                        "step": None,
                        "tokens": None,
                        "x_value": None,
                        "metric": benchmark[
                            "task_metric" if kind == "task_metrics" else "bpb_metric"
                        ]["metric"],
                        "filter": benchmark[
                            "task_metric" if kind == "task_metrics" else "bpb_metric"
                        ].get("filter", ""),
                        "value": baseline["values"][kind][benchmark["id"]],
                        "higher_is_better": kind == "task_metrics",
                        "source_summary": "",
                        "selected_attempt": "",
                    }
                )
    for benchmark in config["benchmarks"]:
        if benchmark["id"] not in config["random_baselines"]:
            continue
        rows.append(
            {
                "plot_kind": "task_metrics",
                "benchmark": benchmark["id"],
                "benchmark_label": benchmark["label"],
                "point_kind": "random_baseline",
                "series_id": "random",
                "series_label": "Uniform random",
                "role": "random_baseline",
                "step": None,
                "tokens": None,
                "x_value": None,
                "metric": benchmark["task_metric"]["metric"],
                "filter": benchmark["task_metric"].get("filter", ""),
                "value": config["random_baselines"][benchmark["id"]],
                "higher_is_better": True,
                "source_summary": "",
                "selected_attempt": "",
            }
        )
    return rows, inputs


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    path.chmod(FILE_MODE)


def render_combined(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    plot_kind: str,
    output_path: Path,
) -> None:
    """Render one multi-panel figure for task metrics or BPB."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.ticker import FuncFormatter
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib; install the lm_eval 'plots' extra"
        ) from exc

    benchmarks = config["benchmarks"]
    columns = min(config["figure"]["columns"], len(benchmarks))
    panel_rows = math.ceil(len(benchmarks) / columns)
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(
        panel_rows,
        columns,
        figsize=(4.1 * columns, 3.05 * panel_rows + 0.9),
        sharex=True,
        squeeze=False,
    )
    axes_flat = list(axes.flat)
    all_x = [
        row["x_value"]
        for row in rows
        if row["point_kind"] == "series" and row["x_value"] is not None
    ]
    for axis, benchmark in zip(axes_flat, benchmarks, strict=False):
        benchmark_rows = [
            row
            for row in rows
            if row["plot_kind"] == plot_kind and row["benchmark"] == benchmark["id"]
        ]
        for line in (
            row
            for row in benchmark_rows
            if row["point_kind"] in {"baseline", "random_baseline"}
            and row["value"] is not None
        ):
            if line["point_kind"] == "random_baseline":
                axis.axhline(
                    line["value"], color="#6B7280", linestyle="--", linewidth=1.5
                )
            else:
                baseline = next(
                    item
                    for item in config["baselines"]
                    if item["id"] == line["series_id"]
                )
                axis.axhline(
                    line["value"],
                    color=baseline["color"],
                    linestyle=baseline["linestyle"],
                    linewidth=1.6,
                )
        for series in config["series"]:
            points = sorted(
                (
                    row
                    for row in benchmark_rows
                    if row["point_kind"] == "series"
                    and row["series_id"] == series["id"]
                ),
                key=lambda row: row["x_value"],
            )
            if not points:
                continue
            axis.plot(
                [row["x_value"] for row in points],
                [math.nan if row["value"] is None else row["value"] for row in points],
                markersize=4.0,
                **series["style"],
            )
        axis.set_title(benchmark["label"], fontweight="semibold")
        selector = benchmark[
            "task_metric" if plot_kind == "task_metrics" else "bpb_metric"
        ]
        directions = {
            row["higher_is_better"]
            for row in benchmark_rows
            if row["point_kind"] == "series"
            and row["value"] is not None
            and isinstance(row["higher_is_better"], bool)
        }
        direction_marker = ""
        if len(directions) == 1:
            direction_marker = " (↑)" if directions.pop() else " (↓)"
        axis.set_ylabel(f"{selector['metric']}{direction_marker}")
        axis.set_xlabel(
            "Checkpoint step" if config["x_axis"] == "step" else "Training tokens seen"
        )
        axis.grid(True, alpha=0.28)
        axis.tick_params(axis="x", labelbottom=True)
        if config["x_axis"] == "step":
            axis.xaxis.set_major_formatter(
                FuncFormatter(lambda value, _position: f"{value / 1000:g}K")
            )
        else:
            axis.xaxis.set_major_formatter(
                FuncFormatter(lambda value, _position: f"{value / 1e9:g}B")
            )
    for axis in axes_flat[len(benchmarks) :]:
        axis.set_visible(False)
    if all_x:
        minimum, maximum = min(all_x), max(all_x)
        padding = max((maximum - minimum) * 0.03, maximum * 0.01, 1)
        for axis in axes_flat[: len(benchmarks)]:
            axis.set_xlim(max(0, minimum - padding), maximum + padding)

    legend = [
        Line2D(
            [0],
            [0],
            label=series["label"],
            markersize=4.0,
            **series["style"],
        )
        for series in config["series"]
    ]
    legend.extend(
        Line2D(
            [0],
            [0],
            label=baseline["label"],
            color=baseline["color"],
            linestyle=baseline["linestyle"],
            linewidth=1.6,
        )
        for baseline in config["baselines"]
    )
    if config["random_baselines"] and plot_kind == "task_metrics":
        legend.append(
            Line2D(
                [0],
                [0],
                label="Uniform random",
                color="#6B7280",
                linestyle="--",
                linewidth=1.5,
            )
        )
    metric_name = "task metrics" if plot_kind == "task_metrics" else "BPB"
    figure.suptitle(
        f"{config['plot_name']} — all {metric_name}",
        fontsize=15,
        fontweight="bold",
    )
    figure.legend(
        handles=legend,
        loc="lower center",
        ncol=min(4, max(1, len(legend))),
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0.08, 1, 0.96))
    figure.savefig(output_path, dpi=config["figure"]["dpi"], bbox_inches="tight")
    plt.close(figure)
    output_path.chmod(FILE_MODE)


def generate_plots(
    config_path: Path,
    *,
    generated_at: datetime | None = None,
    renderer: Callable[[list[dict[str, Any]], dict[str, Any], str, Path], None]
    | None = None,
) -> Path:
    """Generate figures and provenance files, returning the output directory."""
    config_path = config_path.resolve()
    config = load_plot_config(config_path)
    rows, inputs = build_plot_data(config)
    primary = next(series for series in config["series"] if series["role"] == "primary")
    parent = Path(primary["model_dir"]) / "evals" / "plots" / config["plot_name"]
    _ensure_directory(parent)
    config_hash = _canonical_sha256(
        {key: value for key, value in config.items() if key != "source_config"}
    )
    moment = generated_at or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone.utc)
    timestamp = moment.strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = parent / f"{timestamp}-{config_hash[:8]}"
    if output_dir.exists():
        raise FileExistsError(f"Plot output already exists: {output_dir}")
    render = renderer or render_combined
    temporary = Path(tempfile.mkdtemp(prefix=f".{timestamp}-", dir=parent))
    temporary.chmod(DIRECTORY_MODE)
    try:
        resolved_path = temporary / "plot_config.resolved.json"
        resolved_path.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        resolved_path.chmod(FILE_MODE)
        data_path = temporary / "plot_data.csv"
        _write_csv(data_path, rows)
        task_path = temporary / "all_task_metrics.png"
        bpb_path = temporary / "all_bpb.png"
        render(rows, config, "task_metrics", task_path)
        render(rows, config, "bpb", bpb_path)
        task_path.chmod(FILE_MODE)
        bpb_path.chmod(FILE_MODE)
        outputs = [resolved_path, data_path, task_path, bpb_path]
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "plot_name": config["plot_name"],
            "generated_at": moment.isoformat().replace("+00:00", "Z"),
            "x_axis": config["x_axis"],
            "config_source": str(config_path),
            "config_source_sha256": _sha256(config_path),
            "resolved_config_sha256": config_hash,
            "inputs": sorted(inputs, key=lambda item: item["path"]),
            "outputs": [
                {"path": path.name, "sha256": _sha256(path)} for path in outputs
            ],
        }
        manifest_path = temporary / "plot_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest_path.chmod(FILE_MODE)
        temporary.rename(output_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return output_dir


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to a version-1 plot config")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    output = generate_plots(args.config)
    print(output)
    print(output / "all_task_metrics.png")
    print(output / "all_bpb.png")


if __name__ == "__main__":
    main()
