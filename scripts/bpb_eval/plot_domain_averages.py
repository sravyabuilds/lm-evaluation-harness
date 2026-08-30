#!/usr/bin/env python3
"""Render configured domain averages from a checkpoint plot-data snapshot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Sequence


SCHEMA_VERSION = 1
FILE_MODE = 0o664
DIRECTORY_MODE = 0o2775
CSV_FIELDS = (
    "plot_kind",
    "metric",
    "domain",
    "domain_label",
    "point_kind",
    "series_id",
    "series_label",
    "role",
    "step",
    "tokens",
    "x_value",
    "value",
    "members",
    "missing_members",
    "source_summaries",
)


class DomainPlotError(ValueError):
    """Raised when domain inputs are malformed or inconsistent."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DomainPlotError(f"Cannot read JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DomainPlotError(f"Expected a JSON object in {path}")
    return value


def _finite(value: Any, where: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise DomainPlotError(f"Expected a number at {where}, found {value!r}") from exc
    if not math.isfinite(result):
        raise DomainPlotError(f"Expected a finite number at {where}, found {value!r}")
    return result


def _load_domains(path: Path) -> list[dict[str, Any]]:
    document = _load_json(path)
    if document.get("schema_version") != SCHEMA_VERSION:
        raise DomainPlotError(f"Unsupported domain schema_version in {path}")
    raw_domains = document.get("domains")
    if not isinstance(raw_domains, list) or not raw_domains:
        raise DomainPlotError(f"Expected a non-empty domains list in {path}")
    domains = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_domains):
        where = f"{path}:domains[{index}]"
        if not isinstance(raw, dict):
            raise DomainPlotError(f"Expected an object at {where}")
        domain_id = raw.get("id")
        label = raw.get("label")
        members = raw.get("members")
        if not isinstance(domain_id, str) or not domain_id:
            raise DomainPlotError(f"Expected a non-empty id at {where}")
        if domain_id in seen:
            raise DomainPlotError(f"Duplicate domain id {domain_id!r}")
        seen.add(domain_id)
        if not isinstance(label, str) or not label:
            raise DomainPlotError(f"Expected a non-empty label at {where}")
        if (
            not isinstance(members, list)
            or not members
            or not all(isinstance(member, str) and member for member in members)
        ):
            raise DomainPlotError(f"Expected non-empty members at {where}")
        display_members = raw.get("display_members", members)
        if not isinstance(display_members, list) or len(display_members) != len(
            members
        ):
            raise DomainPlotError(
                f"{where}.display_members must align one-to-one with members"
            )
        domains.append(
            {
                "id": domain_id,
                "label": label,
                "members": members,
                "display_members": display_members,
                "source": raw.get("source", "benchmark_aggregates"),
            }
        )
    return domains


def _basic_skills_leaf_values(
    summary_path: Path, domain: dict[str, Any], plot_kind: str
) -> dict[str, float] | None:
    summary = _load_json(summary_path)
    matches = [
        item
        for item in summary.get("evaluations", [])
        if isinstance(item, dict) and item.get("benchmark") == "basic_skills"
    ]
    if len(matches) != 1:
        return None
    evaluation = matches[0]
    if evaluation.get("status") != "succeeded" or not evaluation.get(
        "selected_attempt"
    ):
        return None
    metrics = evaluation.get("metrics", [])
    values: dict[str, float] = {}
    for member in domain["members"]:
        task_suffix = "mc" if plot_kind == "task_metrics" else "rc"
        metric_name = "acc_per_token" if plot_kind == "task_metrics" else "bpb"
        task_name = f"basic_skills_{member}_{task_suffix}"
        rows = [
            row
            for row in metrics
            if isinstance(row, dict)
            and row.get("scope") == "task"
            and row.get("task") == task_name
            and row.get("metric") == metric_name
            and row.get("filter") == "none"
        ]
        if len(rows) != 1:
            return None
        values[member] = _finite(
            rows[0].get("value"), f"{summary_path}:{task_name}/{metric_name}"
        )
    return values


def aggregate_rows(
    plot_data: Path,
    domains: list[dict[str, Any]],
    *,
    require_complete: bool = False,
) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, ...], dict[str, Any]] = {}
    with plot_data.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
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
        }
        missing_fields = required - set(reader.fieldnames or [])
        if missing_fields:
            raise DomainPlotError(
                f"{plot_data}: missing CSV fields {sorted(missing_fields)}"
            )
        for line_number, row in enumerate(reader, start=2):
            if row["plot_kind"] not in {"task_metrics", "bpb"}:
                continue
            identity = (
                (row["step"], row["tokens"], row["x_value"])
                if row["point_kind"] == "series"
                else ("", "", "")
            )
            key = (
                row["plot_kind"],
                row["point_kind"],
                row["series_id"],
                *identity,
            )
            bucket = buckets.setdefault(
                key,
                {
                    "plot_kind": row["plot_kind"],
                    "point_kind": row["point_kind"],
                    "series_id": row["series_id"],
                    "series_label": row["series_label"],
                    "role": row["role"],
                    "step": row["step"],
                    "tokens": row["tokens"],
                    "x_value": row["x_value"],
                    "values": {},
                    "source_summaries": set(),
                    "source_by_benchmark": {},
                },
            )
            if row["value"].strip():
                value = _finite(row["value"], f"{plot_data}:{line_number}")
                previous = bucket["values"].get(row["benchmark"])
                if previous is not None and previous != value:
                    raise DomainPlotError(
                        f"{plot_data}:{line_number}: conflicting value for "
                        f"{key}/{row['benchmark']}"
                    )
                bucket["values"][row["benchmark"]] = value
            row_sources = {
                value
                for value in (row.get("source_summaries") or "").split(";")
                if value
            }
            if not row_sources and row["source_summary"]:
                row_sources.add(row["source_summary"])
            bucket["source_summaries"].update(row_sources)
            bucket["source_by_benchmark"].setdefault(row["benchmark"], set()).update(
                row_sources
            )

    leaf_cache: dict[tuple[Path, str, str], dict[str, float] | None] = {}
    results: list[dict[str, Any]] = []
    for bucket in buckets.values():
        for domain in domains:
            missing: list[str]
            if domain["source"] == "basic_skills_leaf_metrics":
                if bucket["point_kind"] == "series":
                    source_summaries = bucket["source_by_benchmark"].get("basic_skills")
                    if not source_summaries:
                        if require_complete:
                            raise DomainPlotError(
                                f"{plot_data}: cannot resolve a basic_skills summary for "
                                f"{bucket['series_id']} at x={bucket['x_value']}"
                            )
                        continue
                    observed_leaf_values: list[tuple[Path, dict[str, float]]] = []
                    for source_summary in sorted(source_summaries):
                        summary_path = Path(source_summary).resolve()
                        cache_key = (summary_path, bucket["plot_kind"], domain["id"])
                        if cache_key not in leaf_cache:
                            leaf_cache[cache_key] = _basic_skills_leaf_values(
                                summary_path, domain, bucket["plot_kind"]
                            )
                        leaf_values = leaf_cache[cache_key]
                        if leaf_values is None:
                            if require_complete:
                                raise DomainPlotError(
                                    f"{summary_path}: incomplete basic_skills leaf metrics"
                                )
                            observed_leaf_values = []
                            break
                        observed_leaf_values.append((summary_path, leaf_values))
                    if not observed_leaf_values:
                        continue
                    leaf_values = observed_leaf_values[0][1]
                    conflicts = [
                        str(summary_path)
                        for summary_path, candidate in observed_leaf_values[1:]
                        if candidate != leaf_values
                    ]
                    if conflicts:
                        raise DomainPlotError(
                            "Conflicting basic_skills leaf metrics at a lineage seam: "
                            f"{observed_leaf_values[0][0]}, {conflicts}"
                        )
                    present = [leaf_values[member] for member in domain["members"]]
                    missing = []
                else:
                    present = (
                        [bucket["values"]["basic_skills"]]
                        if "basic_skills" in bucket["values"]
                        else []
                    )
                    missing = [] if present else list(domain["display_members"])
            else:
                present = [
                    bucket["values"][member]
                    for member in domain["members"]
                    if member in bucket["values"]
                ]
                missing = [
                    display
                    for member, display in zip(
                        domain["members"], domain["display_members"], strict=True
                    )
                    if member not in bucket["values"]
                ]
            if missing:
                if require_complete:
                    raise DomainPlotError(
                        f"{plot_data}: {bucket['series_id']} at x={bucket['x_value']} "
                        f"is missing {missing} for {domain['id']}"
                    )
                continue
            if not present:
                continue
            results.append(
                {
                    **{
                        field: bucket[field]
                        for field in (
                            "plot_kind",
                            "point_kind",
                            "series_id",
                            "series_label",
                            "role",
                            "step",
                            "tokens",
                            "x_value",
                        )
                    },
                    "metric": f"{domain['id']}_average",
                    "domain": domain["id"],
                    "domain_label": domain["label"],
                    "value": fmean(present),
                    "members": domain["display_members"],
                    "missing_members": missing,
                    "source_summaries": sorted(bucket["source_summaries"]),
                }
            )
    order = {domain["id"]: index for index, domain in enumerate(domains)}
    kind_order = {"task_metrics": 0, "bpb": 1}
    point_order = {"series": 0, "baseline": 1, "random_baseline": 2}
    results.sort(
        key=lambda row: (
            kind_order[row["plot_kind"]],
            order[row["domain"]],
            point_order.get(row["point_kind"], 99),
            row["series_label"],
            _finite(row["x_value"], "x_value") if row["x_value"] else -1,
        )
    )
    return results


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{field: row.get(field, "") for field in CSV_FIELDS},
                    "members": ";".join(row["members"]),
                    "missing_members": ";".join(row["missing_members"]),
                    "source_summaries": ";".join(row["source_summaries"]),
                }
            )


def _compact(value: float) -> str:
    for divisor, suffix in (
        (1_000_000_000, "B"),
        (1_000_000, "M"),
        (1_000, "K"),
    ):
        if abs(value) >= divisor:
            return f"{value / divisor:g}{suffix}"
    return f"{value:g}"


def _render(
    path: Path,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    domains: list[dict[str, Any]],
    plot_kind: str,
    title: str,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter
    except ImportError as exc:
        raise RuntimeError("Domain plotting requires matplotlib") from exc

    columns = min(3, len(domains))
    panel_rows = math.ceil(len(domains) / columns)
    figure, axes = plt.subplots(
        panel_rows,
        columns,
        figsize=(5.8 * columns, 4.4 * panel_rows + 0.7),
        squeeze=False,
    )
    series_styles = {
        item["id"]: item.get("style", {}) for item in config.get("series", [])
    }
    baseline_styles = {
        item["id"]: {
            "color": item.get("color", "#6B7280"),
            "linestyle": item.get("linestyle", ":"),
            "linewidth": 2.0,
        }
        for item in config.get("baselines", [])
    }
    baseline_styles["random"] = {
        "color": "#6B7280",
        "linestyle": "--",
        "linewidth": 1.8,
    }
    handles: dict[str, Any] = {}
    for axis, domain in zip(axes.flat, domains, strict=False):
        selected = [
            row
            for row in rows
            if row["plot_kind"] == plot_kind and row["domain"] == domain["id"]
        ]
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in selected:
            grouped[(row["point_kind"], row["series_id"])].append(row)
        for (point_kind, series_id), group in grouped.items():
            label = group[0]["series_label"]
            if point_kind == "series":
                ordered = sorted(group, key=lambda row: _finite(row["x_value"], "x"))
                style = {
                    "color": "#2563EB",
                    "marker": "o",
                    "linestyle": "-",
                    "linewidth": 2.1,
                    **series_styles.get(series_id, {}),
                }
                (handle,) = axis.plot(
                    [_finite(row["x_value"], "x") for row in ordered],
                    [row["value"] for row in ordered],
                    label=label,
                    **style,
                )
            else:
                style = baseline_styles.get(series_id, baseline_styles["random"])
                handle = axis.axhline(group[0]["value"], label=label, **style)
            handles.setdefault(label, handle)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: _compact(value)))
        axis.set_title(domain["label"], fontweight="bold")
        axis.grid(True, alpha=0.22)
    for axis in list(axes.flat)[len(domains) :]:
        axis.set_visible(False)
    x_label = (
        "Checkpoint step"
        if config.get("x_axis", "step") == "step"
        else "Training tokens seen"
    )
    y_label = (
        "Average task metric (↑)" if plot_kind == "task_metrics" else "Average BPB (↓)"
    )
    for axis in axes[-1, :]:
        axis.set_xlabel(x_label)
    for axis in axes[:, 0]:
        axis.set_ylabel(y_label)
    figure.suptitle(title, fontsize=17, fontweight="bold")
    if handles:
        figure.legend(
            handles.values(),
            handles.keys(),
            loc="lower center",
            ncol=min(4, len(handles)),
            frameon=False,
        )
    figure.tight_layout(rect=(0, 0.08, 1, 0.95))
    figure.savefig(
        path,
        dpi=int(config.get("figure", {}).get("dpi", 180)),
        bbox_inches="tight",
    )
    plt.close(figure)


def generate_domain_plots(
    *,
    plot_data: Path,
    plot_config: Path,
    domains_path: Path,
    output_root: Path,
    title_prefix: str,
    require_complete: bool = False,
    generated_at: datetime | None = None,
) -> Path:
    plot_data = plot_data.resolve()
    plot_config = plot_config.resolve()
    domains_path = domains_path.resolve()
    config = _load_json(plot_config)
    domains = _load_domains(domains_path)
    rows = aggregate_rows(plot_data, domains, require_complete=require_complete)
    if not rows:
        raise DomainPlotError(
            f"No complete domain averages are available in {plot_data}"
        )
    source_hashes = {
        "plot_data.csv": _sha256(plot_data),
        "plot_config.resolved.json": _sha256(plot_config),
        "domain_averages.json": _sha256(domains_path),
    }
    identity = hashlib.sha256(
        json.dumps(source_hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:8]
    moment = generated_at or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    timestamp = moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = output_root.resolve() / f"{timestamp}-{identity}"
    output_dir.mkdir(parents=True, exist_ok=False)
    output_dir.chmod(DIRECTORY_MODE)
    metrics_csv = output_dir / "domain_metrics.csv"
    task_plot = output_dir / "domain_task_metrics.png"
    bpb_plot = output_dir / "domain_bpb.png"
    manifest_path = output_dir / "domain_manifest.json"
    _write_csv(metrics_csv, rows)
    _render(
        task_plot,
        rows,
        config,
        domains,
        "task_metrics",
        f"{title_prefix} — average on domain-specific task metrics",
    )
    _render(
        bpb_plot,
        rows,
        config,
        domains,
        "bpb",
        f"{title_prefix} — average on domain-specific BPB",
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": moment.astimezone(timezone.utc).isoformat(),
        "formula": "one arithmetic mean per configured domain; no cross-domain overall metric",
        "domains": {domain["id"]: domain for domain in domains},
        "basic_skills_policy": {
            "task_metrics": "mean of the configured *_mc acc_per_token task rows",
            "bpb": "mean of the configured *_rc BPB task rows",
        },
        "partial_policy": (
            "incomplete series and baseline domain points are omitted"
            if not require_complete
            else "every series and baseline domain point is required"
        ),
        "sources": source_hashes,
        "outputs": {
            "domain_metrics.csv": _sha256(metrics_csv),
            "domain_task_metrics.png": _sha256(task_plot),
            "domain_bpb.png": _sha256(bpb_plot),
        },
        "row_count": len(rows),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for path in (metrics_csv, task_plot, bpb_plot, manifest_path):
        os.chmod(path, FILE_MODE)
    return output_dir


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-data", type=Path, required=True)
    parser.add_argument("--plot-config", type=Path, required=True)
    parser.add_argument(
        "--domains",
        type=Path,
        default=Path(__file__).with_name("domain_averages.json"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--title-prefix", required=True)
    parser.add_argument("--require-complete", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        output = generate_domain_plots(
            plot_data=args.plot_data,
            plot_config=args.plot_config,
            domains_path=args.domains,
            output_root=args.output_root,
            title_prefix=args.title_prefix,
            require_complete=args.require_complete,
        )
    except (DomainPlotError, RuntimeError) as exc:
        print(f"error: {exc}", file=os.sys.stderr)
        raise SystemExit(2) from exc
    print(output)
    print(output / "domain_task_metrics.png")
    print(output / "domain_bpb.png")
    print(output / "domain_metrics.csv")


if __name__ == "__main__":
    main()
