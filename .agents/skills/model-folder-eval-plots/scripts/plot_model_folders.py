#!/usr/bin/env python3
"""Generate checkpoint curves from selected model-local evaluation summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Sequence


DIRECTORY_MODE = 0o2775
FILE_MODE = 0o664
PLOT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
ROLES = ("primary", "reference", "control")
KINDS = ("task_metric", "bpb")
STYLES = (
    {"color": "#2563EB", "marker": "o", "linestyle": "-", "linewidth": 2.1},
    {"color": "#0D9488", "marker": "s", "linestyle": "-", "linewidth": 2.0},
    {"color": "#D97706", "marker": "D", "linestyle": "-", "linewidth": 2.0},
    {"color": "#059669", "marker": "^", "linestyle": "-", "linewidth": 2.0},
    {"color": "#4B5563", "marker": "v", "linestyle": "-", "linewidth": 2.0},
    {"color": "#0891B2", "marker": "P", "linestyle": "-", "linewidth": 2.0},
    {"color": "#65A30D", "marker": "X", "linestyle": "-", "linewidth": 2.0},
    {"color": "#CA8A04", "marker": "*", "linestyle": "-", "linewidth": 2.0},
)
BASELINE_STYLES = (
    {"color": "#D97706", "linestyle": ":"},
    {"color": "#059669", "linestyle": ":"},
    {"color": "#0891B2", "linestyle": ":"},
    {"color": "#4B5563", "linestyle": ":"},
)
LABELS = {
    "arc_challenge": "ARC Challenge",
    "arc_easy": "ARC Easy",
    "basic_skills": "Basic Skills",
    "bbeh": "BBEH",
    "bbh": "BBH",
    "boolq": "BoolQ",
    "csqa": "CommonsenseQA",
    "gpqa": "GPQA",
    "gsm8k": "GSM8K",
    "hellaswag": "HellaSwag",
    "math": "Minerva MATH",
    "mmlu": "MMLU",
    "mmlu_pro": "MMLU-Pro",
    "mmlu_redux": "MMLU-Redux",
    "piqa": "PIQA",
    "socialiqa": "SocialIQA",
    "supergpqa": "SuperGPQA",
    "winogrande": "WinoGrande",
}


class InputError(ValueError):
    """Raised for an invalid comparison request or artifact set."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"Cannot read JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise InputError(f"Expected a JSON object in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-._").lower()
    return slug or "model"


def _humanize(benchmark: str) -> str:
    return LABELS.get(benchmark, benchmark.replace("_", " ").title())


def _resolve_harness_repo(value: Path | None) -> Path:
    candidates = []
    if value is not None:
        candidates.append(value)
    configured = os.environ.get("LM_EVAL_HARNESS")
    if configured:
        candidates.append(Path(configured))
    candidates.extend(
        [
            Path.cwd(),
            Path("/mnt/shared/sravya/code/lm-evaluation-harness"),
            Path("/data/sravya/code/lm-evaluation-harness"),
        ]
    )
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if (resolved / "scripts/bpb_eval/plot_checkpoint_curves.py").is_file():
            return resolved
    raise InputError(
        "Cannot locate lm-evaluation-harness; pass --harness-repo or set "
        "LM_EVAL_HARNESS"
    )


def _selected_aggregates(
    summary: dict[str, Any], source: Path
) -> dict[str, dict[str, dict[str, str]]]:
    evaluations = summary.get("evaluations")
    if not isinstance(evaluations, list):
        raise InputError(f"Expected evaluations list in {source}")
    selected: dict[str, dict[str, dict[str, str]]] = {}
    for evaluation in evaluations:
        if not isinstance(evaluation, dict):
            raise InputError(f"Expected evaluation objects in {source}")
        if evaluation.get("status") != "succeeded" or not evaluation.get(
            "selected_attempt"
        ):
            continue
        benchmark = evaluation.get("benchmark")
        if not isinstance(benchmark, str) or not benchmark:
            raise InputError(f"Selected evaluation without benchmark in {source}")
        metrics = evaluation.get("metrics")
        if not isinstance(metrics, list):
            raise InputError(f"Expected metrics list for {benchmark} in {source}")
        by_kind: dict[str, dict[str, str]] = {}
        for kind in KINDS:
            matches = [
                metric
                for metric in metrics
                if isinstance(metric, dict)
                and metric.get("scope") == "benchmark"
                and metric.get("kind") == kind
            ]
            if len(matches) > 1:
                identities = [
                    (row.get("task"), row.get("metric"), row.get("filter"))
                    for row in matches
                ]
                raise InputError(
                    f"Ambiguous {kind} aggregates for {benchmark} in {source}: "
                    f"{identities}"
                )
            if not matches:
                continue
            row = matches[0]
            metric = row.get("metric")
            if not isinstance(metric, str) or not metric:
                raise InputError(
                    f"Aggregate without metric for {benchmark} in {source}"
                )
            selector = {"metric": metric}
            for key in ("task", "filter"):
                value = row.get(key)
                if isinstance(value, str) and value:
                    selector[key] = value
            by_kind[kind] = selector
        if by_kind:
            selected[benchmark] = by_kind
    return selected


def _summaries(model_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    paths = sorted((model_dir / "evals").glob("checkpoint_*/eval_summary.json"))
    if not paths:
        raise InputError(
            f"No checkpoint eval summaries found below {model_dir / 'evals'}"
        )
    output = []
    seen_steps = set()
    for path in paths:
        summary = _read_json(path)
        if summary.get("schema_version") != 1:
            raise InputError(f"Unsupported eval summary schema in {path}")
        checkpoint = summary.get("checkpoint")
        if not isinstance(checkpoint, dict):
            raise InputError(f"Missing checkpoint object in {path}")
        step = checkpoint.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise InputError(f"Invalid checkpoint step in {path}: {step!r}")
        if step in seen_steps:
            raise InputError(f"Duplicate checkpoint step {step} below {model_dir}")
        seen_steps.add(step)
        output.append((path, summary))
    return output


def _selector_key(selector: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(selector.items()))


def discover_benchmarks(
    all_summaries: list[list[tuple[Path, dict[str, Any]]]],
    suite_order: list[str],
    requested: list[str],
) -> list[dict[str, Any]]:
    observed: dict[str, dict[str, dict[tuple[tuple[str, str], ...], list[str]]]] = {}
    for summaries in all_summaries:
        for path, summary in summaries:
            for benchmark, kinds in _selected_aggregates(summary, path).items():
                target = observed.setdefault(benchmark, {})
                for kind, selector in kinds.items():
                    target.setdefault(kind, {}).setdefault(
                        _selector_key(selector), []
                    ).append(str(path))
    if not observed:
        raise InputError("No selected benchmark-level metrics were found")
    for benchmark, kinds in observed.items():
        for kind, choices in kinds.items():
            if len(choices) > 1:
                rendered = {
                    str(dict(choice)): paths for choice, paths in choices.items()
                }
                raise InputError(
                    f"Inconsistent {kind} selector for {benchmark}: {rendered}"
                )
    if requested:
        unknown = sorted(set(requested) - set(observed))
        if unknown:
            raise InputError(
                f"Requested benchmarks have no selected metrics: {unknown}"
            )
        names = list(dict.fromkeys(requested))
    else:
        rank = {name: index for index, name in enumerate(suite_order)}
        names = sorted(observed, key=lambda name: (rank.get(name, len(rank)), name))
    benchmarks = []
    for name in names:
        kinds = observed[name]
        if "task_metric" not in kinds or "bpb" not in kinds:
            missing = sorted(set(KINDS) - set(kinds))
            raise InputError(
                f"Benchmark {name!r} lacks selected aggregate(s) {missing}; "
                "finish its evaluation or exclude it with --benchmark"
            )
        task_selector = dict(next(iter(kinds["task_metric"])))
        bpb_selector = dict(next(iter(kinds["bpb"])))
        benchmarks.append(
            {
                "id": name,
                "evaluation": name,
                "label": _humanize(name),
                "task_metric": task_selector,
                "bpb_metric": bpb_selector,
            }
        )
    return benchmarks


def _suite_order(harness_repo: Path) -> list[str]:
    suite = _read_json(harness_repo / "scripts/bpb_eval/suite.json")
    families = suite.get("families")
    if not isinstance(families, list):
        return []
    return [
        item["name"]
        for item in families
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]


def _suite_baseline_models(harness_repo: Path) -> list[dict[str, str]]:
    suite = _read_json(harness_repo / "scripts/bpb_eval/suite.json")
    models = suite.get("models")
    if not isinstance(models, list):
        raise InputError("Evaluation suite has no models list")
    output = []
    for item in models:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        revision = item.get("revision")
        if (
            isinstance(name, str)
            and isinstance(revision, str)
            and name.startswith("Qwen/Qwen3.5-")
            and name.endswith("-Base")
        ):
            output.append({"name": name, "revision": revision})
    if not output:
        raise InputError("Evaluation suite has no pinned Qwen3.5 base models")
    return output


def _optional_float(value: Any, where: str) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"Expected a number or blank at {where}: {value!r}") from exc
    if not math.isfinite(result):
        raise InputError(f"Expected a finite number at {where}: {value!r}")
    return result


def _baseline_identity(model: dict[str, str]) -> tuple[str, str]:
    name = model["name"]
    match = re.search(r"Qwen3\.5-([0-9.]+B)-Base$", name)
    size = match.group(1) if match else name.rsplit("/", 1)[-1]
    return f"qwen-{size.lower()}", f"Qwen 3.5 {size} Base"


def _load_baseline_summaries(
    paths: list[Path],
    benchmarks: list[dict[str, Any]],
    harness_repo: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not paths:
        return [], []
    pinned = _suite_baseline_models(harness_repo)
    pinned_by_name = {item["name"]: item for item in pinned}
    benchmark_by_name = {item["id"]: item for item in benchmarks}
    values: dict[str, dict[str, dict[str, float]]] = {
        name: {"task_metrics": {}, "bpb": {}} for name in pinned_by_name
    }
    selected_families: dict[str, set[str]] = {name: set() for name in pinned_by_name}
    sources = []
    for raw_path in paths:
        path = raw_path.expanduser().resolve()
        if not path.is_file():
            raise InputError(f"Baseline summary does not exist: {path}")
        source: dict[str, Any] = {
            "path": str(path),
            "sha256": _sha256(path),
            "selected_rows": [],
        }
        sources.append(source)
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        except OSError as exc:
            raise InputError(f"Cannot read baseline summary {path}: {exc}") from exc
        required = {
            "Model",
            "Family",
            "Original Metric",
            "Original Value",
            "BPB",
            "Status / Notes",
        }
        if not rows or not required.issubset(rows[0]):
            raise InputError(
                f"Baseline summary {path} lacks required columns {sorted(required)}"
            )
        for row_number, row in enumerate(rows, start=2):
            model_name = row.get("Model", "")
            family = row.get("Family", "")
            if model_name not in pinned_by_name or family not in benchmark_by_name:
                continue
            if row.get("Status / Notes") != "Complete":
                continue
            if family in selected_families[model_name]:
                continue
            expected_metric = benchmark_by_name[family]["task_metric"]["metric"]
            observed_metric = row.get("Original Metric", "")
            if observed_metric and observed_metric != expected_metric:
                raise InputError(
                    f"Baseline metric mismatch at {path}:{row_number}: {family} "
                    f"uses {observed_metric!r}, expected {expected_metric!r}"
                )
            candidates = {
                "task_metrics": _optional_float(
                    row.get("Original Value"), f"{path}:{row_number} Original Value"
                ),
                "bpb": _optional_float(row.get("BPB"), f"{path}:{row_number} BPB"),
            }
            for kind, candidate in candidates.items():
                if candidate is None:
                    continue
                values[model_name][kind][family] = candidate
            if any(candidate is not None for candidate in candidates.values()):
                selected_families[model_name].add(family)
                source["selected_rows"].append(
                    {"model": model_name, "benchmark": family, "row": row_number}
                )
    baselines = []
    for index, model in enumerate(pinned):
        model_values = values[model["name"]]
        if not any(model_values[kind] for kind in ("task_metrics", "bpb")):
            raise InputError(
                f"No selected baseline rows found for suite model {model['name']}"
            )
        baseline_id, label = _baseline_identity(model)
        baselines.append(
            {
                "id": baseline_id,
                "label": label,
                **BASELINE_STYLES[index % len(BASELINE_STYLES)],
                "values": model_values,
            }
        )
    return baselines, sources


def _aligned(values: list[str], count: int, name: str) -> list[str | None]:
    if not values:
        return [None] * count
    if len(values) != count:
        raise InputError(
            f"{name} must be repeated once per model folder ({count}); "
            f"received {len(values)}"
        )
    return list(values)


def _manifest_path(value: Any, where: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"Expected a non-empty path at {where}")
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _series_from_manifest(path: Path) -> tuple[list[dict[str, Any]], list[Path]]:
    path = path.expanduser().resolve()
    document = _read_json(path)
    if document.get("schema_version") != 1:
        raise InputError(f"Unsupported series manifest schema_version in {path}")
    raw_series = document.get("series")
    if not isinstance(raw_series, list) or not raw_series:
        raise InputError(f"Expected a non-empty series list in {path}")
    base = path.parent
    series: list[dict[str, Any]] = []
    source_dirs: list[Path] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_series):
        where = f"{path}:series[{index}]"
        if not isinstance(raw, dict):
            raise InputError(f"Expected an object at {where}")
        series_id = raw.get("id")
        if not isinstance(series_id, str) or not series_id.strip():
            raise InputError(f"Expected a non-empty id at {where}")
        if series_id in seen_ids:
            raise InputError(f"Duplicate series id {series_id!r} in {path}")
        seen_ids.add(series_id)
        label = raw.get("label")
        if not isinstance(label, str) or not label.strip():
            raise InputError(f"Expected a non-empty label at {where}")
        role = raw.get("role")
        if role not in ROLES:
            raise InputError(f"{where}.role must be one of {ROLES}")
        style = raw.get("style", {})
        if not isinstance(style, dict):
            raise InputError(f"Expected an object at {where}.style")
        item: dict[str, Any] = {
            "id": series_id,
            "label": label,
            "role": role,
            "style": {**STYLES[index % len(STYLES)], **style},
        }
        if "token_accounting" in raw:
            item["token_accounting"] = raw["token_accounting"]
        if "segments" in raw:
            if "model_dir" in raw:
                raise InputError(f"{where} cannot define both model_dir and segments")
            raw_segments = raw["segments"]
            if not isinstance(raw_segments, list) or not raw_segments:
                raise InputError(f"{where}.segments must be a non-empty list")
            segments = []
            for segment_index, raw_segment in enumerate(raw_segments):
                segment_where = f"{where}.segments[{segment_index}]"
                if not isinstance(raw_segment, dict):
                    raise InputError(f"Expected an object at {segment_where}")
                segment = dict(raw_segment)
                model_dir = _manifest_path(
                    segment.get("model_dir"), f"{segment_where}.model_dir", base
                )
                if not model_dir.is_dir():
                    raise InputError(f"Model directory does not exist: {model_dir}")
                segment["model_dir"] = str(model_dir)
                segments.append(segment)
                source_dirs.append(model_dir)
            item["segments"] = segments
            output = raw.get("output_model_dir", segments[-1]["model_dir"])
            output_dir = _manifest_path(output, f"{where}.output_model_dir", base)
            if not output_dir.is_dir():
                raise InputError(f"Output model directory does not exist: {output_dir}")
            item["output_model_dir"] = str(output_dir)
        else:
            model_dir = _manifest_path(raw.get("model_dir"), f"{where}.model_dir", base)
            if not model_dir.is_dir():
                raise InputError(f"Model directory does not exist: {model_dir}")
            item["model_dir"] = str(model_dir)
            source_dirs.append(model_dir)
        series.append(item)
    if sum(item["role"] == "primary" for item in series) != 1:
        raise InputError("Series manifest must define exactly one primary series")
    return series, list(dict.fromkeys(source_dirs))


def _token_accounting(
    raw_values: list[str | None],
    all_summaries: list[list[tuple[Path, dict[str, Any]]]],
) -> list[dict[str, float] | None]:
    accounting: list[dict[str, float] | None] = []
    for index, (raw, summaries) in enumerate(
        zip(raw_values, all_summaries, strict=True)
    ):
        if raw is not None and raw.lower() != "auto":
            try:
                value = float(raw)
            except ValueError as exc:
                raise InputError(
                    f"Invalid --tokens-per-step value for model {index + 1}: {raw!r}"
                ) from exc
            if not value > 0:
                raise InputError("--tokens-per-step values must be positive or 'auto'")
            accounting.append({"tokens_per_step": value})
            continue
        missing = []
        for path, summary in summaries:
            checkpoint = summary["checkpoint"]
            tokens = checkpoint.get("tokens_seen")
            if tokens is None:
                manifest = summary.get("checkpoint_manifest")
                nested = (
                    manifest.get("checkpoint") if isinstance(manifest, dict) else None
                )
                tokens = nested.get("tokens_seen") if isinstance(nested, dict) else None
            if tokens is None:
                missing.append(str(path))
        if missing:
            raise InputError(
                f"Token plot needs --tokens-per-step for model {index + 1}; "
                f"{len(missing)} summaries lack tokens_seen (first: {missing[0]})"
            )
        accounting.append(None)
    return accounting


def _load_overlays(path: Path | None, benchmark_names: set[str]) -> dict[str, Any]:
    if path is None:
        return {"baselines": [], "random_baselines": {}}
    overlays = _read_json(path.expanduser().resolve())
    if overlays.get("schema_version") != 1:
        raise InputError(f"Unsupported overlay schema_version in {path}")
    baselines = overlays.get("baselines", [])
    random = overlays.get("random_baselines", {})
    if not isinstance(baselines, list) or not isinstance(random, dict):
        raise InputError(
            "Overlay baselines must be a list and random_baselines an object"
        )
    referenced = set(random)
    for index, baseline in enumerate(baselines):
        if not isinstance(baseline, dict):
            raise InputError(f"Expected an object at baselines[{index}]")
        values = baseline.get("values")
        if not isinstance(values, dict):
            raise InputError(f"Expected values object at baselines[{index}]")
        for kind in ("task_metrics", "bpb"):
            mapping = values.get(kind, {})
            if not isinstance(mapping, dict):
                raise InputError(f"Expected object at baselines[{index}].values.{kind}")
            referenced.update(mapping)
    unknown = sorted(referenced - benchmark_names)
    if unknown:
        raise InputError(f"Overlay references benchmarks outside this plot: {unknown}")
    return {"baselines": baselines, "random_baselines": random}


def _series_ids(model_dirs: list[Path]) -> list[str]:
    counts: dict[str, int] = {}
    output = []
    for model_dir in model_dirs:
        base = _slug(model_dir.name)
        counts[base] = counts.get(base, 0) + 1
        output.append(base if counts[base] == 1 else f"{base}-{counts[base]}")
    return output


def _simple_series(
    model_dirs: list[Path],
    labels: list[str],
    roles: list[str],
    accounting: list[dict[str, float] | None],
) -> list[dict[str, Any]]:
    ids = _series_ids(model_dirs)
    series = []
    for index, (model_dir, label, role, token_accounting) in enumerate(
        zip(model_dirs, labels, roles, accounting, strict=True)
    ):
        item: dict[str, Any] = {
            "id": ids[index],
            "label": label,
            "role": role,
            "model_dir": str(model_dir),
            "style": dict(STYLES[index % len(STYLES)]),
        }
        if token_accounting is not None:
            item["token_accounting"] = token_accounting
        series.append(item)
    return series


def _build_config(
    *,
    plot_name: str,
    x_axis: str,
    series: list[dict[str, Any]],
    benchmarks: list[dict[str, Any]],
    overlays: dict[str, Any],
    baseline_sources: list[dict[str, Any]],
    columns: int | None,
    dpi: int,
) -> dict[str, Any]:
    figure: dict[str, Any] = {"dpi": dpi}
    if columns is not None:
        figure["columns"] = columns
    return {
        "schema_version": 1,
        "plot_name": plot_name,
        "x_axis": x_axis,
        "series": series,
        "benchmarks": benchmarks,
        "baselines": overlays["baselines"],
        "random_baselines": overlays["random_baselines"],
        "baseline_sources": baseline_sources,
        "figure": figure,
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(DIRECTORY_MODE)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    path.chmod(FILE_MODE)


def _default_plot_python() -> Path:
    configured = os.environ.get("LM_EVAL_PLOT_PYTHON")
    if configured:
        return Path(configured)
    for candidate in (
        Path("/mnt/shared/sravya/code/.lm-eval-plots-venv/bin/python"),
        Path("/data/sravya/code/.lm-eval-plots-venv/bin/python"),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return Path(sys.executable)


def _absolute_executable(path: Path) -> Path:
    """Return an absolute executable path without dereferencing venv symlinks."""

    return Path(os.path.abspath(path.expanduser()))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dirs", nargs="*", type=Path)
    parser.add_argument(
        "--series-manifest",
        type=Path,
        help=(
            "Version-1 JSON manifest defining logical series and ordered resume "
            "segments; mutually exclusive with positional model folders"
        ),
    )
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument("--role", action="append", choices=ROLES, default=[])
    parser.add_argument(
        "--tokens-per-step",
        action="append",
        default=[],
        metavar="NUMBER|auto",
        help="Repeat once per model when token counts are absent from summaries",
    )
    parser.add_argument("--benchmark", action="append", default=[])
    parser.add_argument("--plot-name", default="model-folder-comparison")
    parser.add_argument("--x-axis", choices=("step", "tokens", "both"), default="both")
    parser.add_argument("--overlays", type=Path)
    parser.add_argument(
        "--baseline-summary",
        action="append",
        default=[],
        type=Path,
        help=(
            "Campaign summary CSV containing pinned Qwen base-model rows; "
            "repeat to fill gaps"
        ),
    )
    parser.add_argument("--columns", type=int)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--harness-repo", type=Path)
    parser.add_argument(
        "--harness-python",
        type=Path,
        default=_default_plot_python(),
    )
    parser.add_argument("--config-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not PLOT_NAME_RE.fullmatch(args.plot_name):
        raise InputError(
            "--plot-name may contain only letters, numbers, dots, underscores, and hyphens"
        )
    if args.columns is not None and args.columns < 1:
        raise InputError("--columns must be positive")
    if args.dpi < 1:
        raise InputError("--dpi must be positive")
    harness_repo = _resolve_harness_repo(args.harness_repo)
    axes = ("step", "tokens") if args.x_axis == "both" else (args.x_axis,)
    if args.series_manifest is not None:
        if args.model_dirs:
            raise InputError(
                "--series-manifest is mutually exclusive with positional model folders"
            )
        if args.label or args.role or args.tokens_per_step:
            raise InputError(
                "--label, --role, and --tokens-per-step belong in the series "
                "manifest when --series-manifest is used"
            )
        series, source_dirs = _series_from_manifest(args.series_manifest)
    else:
        if not args.model_dirs:
            raise InputError(
                "Provide at least one model folder or pass --series-manifest"
            )
        model_dirs = [path.expanduser().resolve() for path in args.model_dirs]
        for model_dir in model_dirs:
            if not model_dir.is_dir():
                raise InputError(f"Model directory does not exist: {model_dir}")
        labels_raw = _aligned(args.label, len(model_dirs), "--label")
        labels = [
            raw if raw is not None else model_dir.name
            for raw, model_dir in zip(labels_raw, model_dirs, strict=True)
        ]
        roles_raw = _aligned(args.role, len(model_dirs), "--role")
        roles = [
            raw if raw is not None else ("primary" if index == 0 else "reference")
            for index, raw in enumerate(roles_raw)
        ]
        if roles.count("primary") != 1:
            raise InputError("Exactly one model must have role 'primary'")
        all_summaries_for_accounting = [
            _summaries(model_dir) for model_dir in model_dirs
        ]
        raw_accounting = _aligned(
            args.tokens_per_step, len(model_dirs), "--tokens-per-step"
        )
        accounting = (
            _token_accounting(raw_accounting, all_summaries_for_accounting)
            if "tokens" in axes
            else [None] * len(model_dirs)
        )
        series = _simple_series(model_dirs, labels, roles, accounting)
        source_dirs = model_dirs
    all_summaries = [_summaries(model_dir) for model_dir in source_dirs]
    benchmarks = discover_benchmarks(
        all_summaries, _suite_order(harness_repo), args.benchmark
    )
    overlays = _load_overlays(args.overlays, {item["id"] for item in benchmarks})
    qwen_baselines, baseline_sources = _load_baseline_summaries(
        args.baseline_summary, benchmarks, harness_repo
    )
    duplicate_baselines = {item.get("id") for item in qwen_baselines} & {
        item.get("id") for item in overlays["baselines"]
    }
    if duplicate_baselines:
        raise InputError(
            "Duplicate baseline IDs across summaries and overlays: "
            f"{sorted(duplicate_baselines)}"
        )
    overlays = {
        **overlays,
        "baselines": qwen_baselines + overlays["baselines"],
    }
    configs = []
    for axis in axes:
        suffix = f"-{axis}" if len(axes) > 1 else ""
        configs.append(
            _build_config(
                plot_name=f"{args.plot_name}{suffix}",
                x_axis=axis,
                series=series,
                benchmarks=benchmarks,
                overlays=overlays,
                baseline_sources=baseline_sources,
                columns=args.columns,
                dpi=args.dpi,
            )
        )
    if args.dry_run:
        return {"dry_run": True, "configs": configs}

    primary = next(item for item in series if item["role"] == "primary")
    if "output_model_dir" in primary:
        primary_model_dir = Path(primary["output_model_dir"])
    elif "model_dir" in primary:
        primary_model_dir = Path(primary["model_dir"])
    else:
        primary_model_dir = Path(primary["segments"][-1]["model_dir"])
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    config_dir = (
        primary_model_dir / "evals" / "plot_configs" / args.plot_name / timestamp
    )
    config_paths = []
    for config in configs:
        path = config_dir / f"{config['x_axis']}.json"
        _write_json(path, config)
        config_paths.append(path)
    if args.config_only:
        return {
            "config_only": True,
            "configs": [str(path) for path in config_paths],
        }

    harness_python = _absolute_executable(args.harness_python)
    if not harness_python.is_file() or not os.access(harness_python, os.X_OK):
        raise InputError(f"Harness Python is not executable: {harness_python}")
    plotter = harness_repo / "scripts/bpb_eval/plot_checkpoint_curves.py"
    plots = []
    for config, config_path in zip(configs, config_paths, strict=True):
        completed = subprocess.run(  # noqa: S603 - fixed checked-in plotter command
            [str(harness_python), str(plotter), str(config_path)],
            cwd=harness_repo,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode:
            details = (completed.stdout + completed.stderr)[-8000:]
            raise RuntimeError(
                f"Plot generation failed for {config['x_axis']} axis with exit "
                f"{completed.returncode}:\n{details}"
            )
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        if len(lines) < 3:
            raise RuntimeError(
                f"Unexpected plotter output for {config_path}: {completed.stdout!r}"
            )
        plots.append(
            {
                "x_axis": config["x_axis"],
                "output_dir": lines[0],
                "task_metrics": lines[1],
                "bpb": lines[2],
                "config": str(config_path),
            }
        )
    return {"configs": [str(path) for path in config_paths], "plots": plots}


def main(argv: Sequence[str] | None = None) -> None:
    try:
        result = run(parse_args(argv))
    except (InputError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
