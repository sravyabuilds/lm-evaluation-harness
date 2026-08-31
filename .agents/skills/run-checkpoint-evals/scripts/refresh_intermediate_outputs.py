#!/usr/bin/env python3
"""Refresh deterministic checkpoint plots, W&B artifacts, and an editable report.

The input is a version-1 archive configuration extended with a ``refresh``
object.  This command invokes only checked-in evaluation tooling; it has no
arbitrary command, hook, notebook, or inline-code execution interface.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Sequence


SCHEMA_VERSION = 1
FILE_MODE = 0o664
DIRECTORY_MODE = 0o2775


class RefreshError(ValueError):
    """Raised when a refresh configuration or checkpoint snapshot is invalid."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _absolute_executable(path: Path) -> Path:
    """Return an absolute executable path without dereferencing venv symlinks."""

    return Path(os.path.abspath(path.expanduser()))


def _primary_model_dir(primary: dict[str, Any]) -> Path:
    for key in ("output_model_dir", "model_dir"):
        value = primary.get(key)
        if isinstance(value, str) and value:
            return Path(value)
    segments = primary.get("segments")
    if isinstance(segments, list) and segments:
        last_segment = segments[-1]
        if isinstance(last_segment, dict):
            value = last_segment.get("model_dir")
            if isinstance(value, str) and value:
                return Path(value)
    raise RefreshError("Primary plot series has no model output directory")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RefreshError(f"Cannot read JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RefreshError(f"Expected a JSON object in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(DIRECTORY_MODE)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, FILE_MODE)
        os.replace(temporary, path)
        path.chmod(FILE_MODE)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _path(value: Any, where: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise RefreshError(f"Expected a non-empty path at {where}")
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def _run(command: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(  # noqa: S603 - commands are fixed checked-in tools
        command,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        details = (completed.stdout + completed.stderr)[-12_000:]
        raise RuntimeError(
            f"Checked-in command failed with exit {completed.returncode}: "
            f"{command[1]}\n{details}"
        )
    return completed


def _run_json(command: list[str], *, cwd: Path) -> dict[str, Any]:
    completed = _run(command, cwd=cwd)
    try:
        value = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Expected JSON from {command[1]}, received: {completed.stdout[-4000:]!r}"
        ) from exc
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object from {command[1]}")
    return value


def _plot_command(
    config: dict[str, Any],
    config_path: Path,
    *,
    python: Path,
    dry_run: bool,
) -> list[str]:
    repo = _repo_root()
    refresh = config.get("refresh")
    if not isinstance(refresh, dict):
        raise RefreshError("Archive configuration needs a refresh object")
    command = [
        str(python),
        str(
            repo
            / ".agents/skills/model-folder-eval-plots/scripts/plot_model_folders.py"
        ),
    ]
    if "series_manifest" in refresh:
        command.extend(
            [
                "--series-manifest",
                str(
                    _path(
                        refresh["series_manifest"],
                        "refresh.series_manifest",
                        config_path.parent,
                    )
                ),
            ]
        )
    else:
        models = config.get("models")
        if not isinstance(models, list) or not models:
            raise RefreshError("Archive configuration needs a non-empty models list")
        for index, model in enumerate(models):
            if not isinstance(model, dict):
                raise RefreshError(f"Expected an object at models[{index}]")
            command.append(
                str(
                    _path(
                        model.get("model_dir"),
                        f"models[{index}].model_dir",
                        config_path.parent,
                    )
                )
            )
        for model in models:
            command.extend(["--label", str(model["label"])])
        for index, model in enumerate(models):
            command.extend(
                [
                    "--role",
                    str(model.get("role", "primary" if index == 0 else "reference")),
                ]
            )
    command.extend(
        [
            "--plot-name",
            str(refresh.get("plot_name", config["comparison_name"])),
            "--x-axis",
            str(refresh.get("x_axis", "both")),
            "--harness-repo",
            str(repo),
            "--harness-python",
            str(python),
        ]
    )
    baseline_summaries = refresh.get(
        "baseline_summaries", [config.get("reference_csv")]
    )
    if not isinstance(baseline_summaries, list):
        raise RefreshError("refresh.baseline_summaries must be a list")
    for index, value in enumerate(baseline_summaries):
        if value is None:
            continue
        command.extend(
            [
                "--baseline-summary",
                str(
                    _path(
                        value,
                        f"refresh.baseline_summaries[{index}]",
                        config_path.parent,
                    )
                ),
            ]
        )
    overlay = refresh.get("overlays", config.get("random_baselines"))
    if overlay is not None:
        command.extend(
            [
                "--overlays",
                str(_path(overlay, "refresh.overlays", config_path.parent)),
            ]
        )
    for benchmark in refresh.get("benchmarks", []):
        command.extend(["--benchmark", str(benchmark)])
    if "columns" in refresh:
        command.extend(["--columns", str(refresh["columns"])])
    if "dpi" in refresh:
        command.extend(["--dpi", str(refresh["dpi"])])
    if dry_run:
        command.append("--dry-run")
    return command


def _selected_attempt_manifest(
    model_dir: Path,
    step: int,
    benchmark: str,
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    attempt_id = evaluation.get("selected_attempt")
    if not isinstance(attempt_id, str) or not attempt_id:
        raise RefreshError(f"checkpoint {step}/{benchmark} has no selected attempt")
    path = (
        model_dir
        / "evals"
        / f"checkpoint_{step}"
        / benchmark
        / "attempts"
        / attempt_id
        / "attempt_manifest.json"
    )
    if not path.is_file():
        raise RefreshError(f"Missing selected attempt manifest: {path}")
    return _read_json(path)


def _snapshot_model(
    raw_model: dict[str, Any],
    config_path: Path,
    *,
    domain_config_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model = copy.deepcopy(raw_model)
    model_dir = _path(model.get("model_dir"), "model.model_dir", config_path.parent)
    model["model_dir"] = str(model_dir)
    benchmarks = model.get("benchmarks")
    if (
        not isinstance(benchmarks, list)
        or not benchmarks
        or not all(isinstance(item, str) and item for item in benchmarks)
    ):
        raise RefreshError(
            f"Model {model.get('training_run_id')!r} needs a benchmark list"
        )
    steps: list[int] = []
    revisions: dict[str, str] = {}
    summary_hashes: dict[str, str] = {}
    commits: set[str] = set()
    incomplete: dict[int, list[str]] = {}
    for summary_path in sorted(
        (model_dir / "evals").glob("checkpoint_*/eval_summary.json")
    ):
        summary = _read_json(summary_path)
        checkpoint = summary.get("checkpoint")
        if not isinstance(checkpoint, dict) or not isinstance(
            checkpoint.get("step"), int
        ):
            raise RefreshError(f"Invalid checkpoint in {summary_path}")
        step = checkpoint["step"]
        evaluations = {
            item.get("benchmark"): item
            for item in summary.get("evaluations", [])
            if isinstance(item, dict) and isinstance(item.get("benchmark"), str)
        }
        missing = [
            benchmark
            for benchmark in benchmarks
            if benchmark not in evaluations
            or evaluations[benchmark].get("status") != "succeeded"
            or not evaluations[benchmark].get("selected_attempt")
        ]
        if missing:
            incomplete[step] = missing
            continue
        observed_revisions: set[str] = set()
        observed_commits: set[str] = set()
        for benchmark in benchmarks:
            manifest = _selected_attempt_manifest(
                model_dir, step, benchmark, evaluations[benchmark]
            )
            attempt_config = manifest.get("config")
            if not isinstance(attempt_config, dict):
                raise RefreshError(
                    f"Selected attempt lacks config for {step}/{benchmark}"
                )
            revision = attempt_config.get("model", {}).get("revision")
            commit = attempt_config.get("harness_commit")
            if not isinstance(revision, str) or not revision:
                raise RefreshError(
                    f"Selected attempt lacks model revision for {step}/{benchmark}"
                )
            if not isinstance(commit, str) or not commit:
                raise RefreshError(
                    f"Selected attempt lacks harness commit for {step}/{benchmark}"
                )
            observed_revisions.add(revision)
            observed_commits.add(commit)
        if len(observed_revisions) != 1 or len(observed_commits) != 1:
            raise RefreshError(
                f"Checkpoint {step} mixes revisions or harness commits: "
                f"revisions={sorted(observed_revisions)}, "
                f"commits={sorted(observed_commits)}"
            )
        steps.append(step)
        revisions[str(step)] = observed_revisions.pop()
        summary_hashes[str(step)] = _sha256(summary_path)
        commits.update(observed_commits)
    if not steps:
        raise RefreshError(
            f"No checkpoints have all requested benchmarks below {model_dir}"
        )
    if len(commits) != 1:
        raise RefreshError(
            f"Model {model.get('training_run_id')!r} mixes harness commits: "
            f"{sorted(commits)}"
        )
    model["steps"] = sorted(steps)
    model["revisions"] = revisions
    model["harness_commit"] = next(iter(commits))
    published_snapshot = {
        "steps": model["steps"],
        "revisions": model["revisions"],
        "benchmarks": benchmarks,
        "harness_commit": model["harness_commit"],
        "eval_summary_sha256": summary_hashes,
    }
    if domain_config_sha256 is not None:
        published_snapshot["domain_config_sha256"] = domain_config_sha256
    if model.get("published_snapshot") != published_snapshot:
        model.pop("published_artifact", None)
    model["published_snapshot"] = published_snapshot
    return model, {
        "training_run_id": model["training_run_id"],
        "complete_steps": sorted(steps),
        "incomplete_steps": {
            str(step): missing for step, missing in incomplete.items()
        },
        "harness_commit": model["harness_commit"],
    }


def _resolved_archive_config(
    config: dict[str, Any],
    config_path: Path,
    plots: list[dict[str, Any]],
    domain_outputs: dict[str, Path],
    timestamp: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    resolved = copy.deepcopy(config)
    resolved.pop("refresh", None)
    models = []
    coverage = []
    domain_output = domain_outputs.get("step") or next(iter(domain_outputs.values()))
    domain_manifest_path = domain_output / "domain_manifest.json"
    domain_manifest = _read_json(domain_manifest_path)
    source_hashes = domain_manifest.get("sources")
    domain_config_sha256 = (
        source_hashes.get("domain_averages.json")
        if isinstance(source_hashes, dict)
        else None
    )
    if not isinstance(domain_config_sha256, str) or not domain_config_sha256:
        raise RefreshError(
            f"Domain manifest lacks sources/domain_averages.json: "
            f"{domain_manifest_path}"
        )
    domain_metrics = {
        "csv": str(domain_output / "domain_metrics.csv"),
        "manifest": str(domain_manifest_path),
    }
    for raw_model in config["models"]:
        model, model_coverage = _snapshot_model(
            raw_model,
            config_path,
            domain_config_sha256=domain_config_sha256,
        )
        model["domain_metrics"] = domain_metrics
        models.append(model)
        coverage.append(model_coverage)
    resolved["models"] = models
    commits = sorted({model["harness_commit"] for model in models})
    resolved["harness_commit"] = commits[0] if len(commits) == 1 else "mixed"
    resolved["publication_id"] = (
        f"{config.get('publication_id', config['comparison_name'])}-refresh-{timestamp}"
    )
    resolved["plot_directories"] = {
        item["x_axis"]: str(Path(item["output_dir"]).resolve()) for item in plots
    }
    resolved["domain_average_directories"] = {
        axis: str(path) for axis, path in domain_outputs.items()
    }
    for field in ("reference_csv", "random_baselines", "receipt_path"):
        resolved[field] = str(_path(config[field], field, config_path.parent))
    return resolved, coverage


def _apply_publication_state(
    source_config: dict[str, Any],
    resolved_config: dict[str, Any],
    publication_receipt: dict[str, Any],
) -> None:
    sources = publication_receipt.get("source_artifacts")
    if not isinstance(sources, list):
        raise RefreshError("Publication receipt lacks source_artifacts")
    sources_by_name = {
        source.get("name"): source
        for source in sources
        if isinstance(source, dict) and isinstance(source.get("name"), str)
    }
    resolved_by_run = {
        model["training_run_id"]: model for model in resolved_config["models"]
    }
    for model in source_config["models"]:
        resolved_model = resolved_by_run.get(model.get("training_run_id"))
        if resolved_model is None:
            raise RefreshError(
                f"Publication omitted model {model.get('training_run_id')!r}"
            )
        source = sources_by_name.get(resolved_model["artifact_name"])
        if source is None:
            raise RefreshError(
                f"Publication omitted artifact {resolved_model['artifact_name']!r}"
            )
        model["published_artifact"] = source
        model["published_snapshot"] = resolved_model["published_snapshot"]
    report_url = publication_receipt.get("report_url")
    if isinstance(report_url, str) and report_url:
        source_config["existing_report_url"] = report_url


def refresh(
    config_path: Path,
    *,
    python: Path,
    publish_python: Path,
    dry_run: bool,
    no_publish: bool,
    no_intermediate_report: bool,
    no_config_update: bool,
) -> dict[str, Any]:
    repo = _repo_root()
    config_path = config_path.expanduser().resolve()
    config = _read_json(config_path)
    if config.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise RefreshError(f"Unsupported refresh schema_version in {config_path}")
    plot_result = _run_json(
        _plot_command(config, config_path, python=python, dry_run=dry_run), cwd=repo
    )
    if dry_run:
        return {"dry_run": True, "plot_plan": plot_result}
    plots = plot_result.get("plots")
    if not isinstance(plots, list) or not plots:
        raise RuntimeError("Plot helper returned no plot outputs")
    refresh_config = config["refresh"]
    domains_path = _path(
        refresh_config.get(
            "domains", str(repo / "scripts/bpb_eval/domain_averages.json")
        ),
        "refresh.domains",
        config_path.parent,
    )
    domain_outputs: dict[str, Path] = {}
    for plot in plots:
        axis = plot["x_axis"]
        output_dir = Path(plot["output_dir"]).resolve()
        title_prefix = str(refresh_config.get("title_prefix", config["report_title"]))
        title_axis = "checkpoint step" if axis == "step" else "training tokens"
        completed = _run(
            [
                str(python),
                str(repo / "scripts/bpb_eval/plot_domain_averages.py"),
                "--plot-data",
                str(output_dir / "plot_data.csv"),
                "--plot-config",
                str(output_dir / "plot_config.resolved.json"),
                "--domains",
                str(domains_path),
                "--output-root",
                str(output_dir / "domain_averages"),
                "--title-prefix",
                f"{title_prefix} — {title_axis}",
            ],
            cwd=repo,
        )
        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError("Domain plot helper returned no output directory")
        domain_outputs[axis] = Path(lines[0]).resolve()

    moment = datetime.now(timezone.utc)
    timestamp = moment.strftime("%Y%m%dT%H%M%S%fZ")
    resolved, coverage = _resolved_archive_config(
        config, config_path, plots, domain_outputs, timestamp
    )
    primary_config = _read_json(Path(plots[0]["config"]))
    primary = next(
        item for item in primary_config["series"] if item["role"] == "primary"
    )
    refresh_root = (
        _primary_model_dir(primary)
        / "evals"
        / "refreshes"
        / str(config["comparison_name"])
    )
    version_dir = refresh_root / timestamp
    version_dir.mkdir(parents=True, exist_ok=False)
    version_dir.chmod(DIRECTORY_MODE)
    resolved_path = version_dir / "archive_config.resolved.json"
    _atomic_json(resolved_path, resolved)

    publication_receipt: dict[str, Any] | None = None
    if not no_publish:
        command = [
            str(publish_python),
            str(repo / "scripts/bpb_eval/publish_eval_archive.py"),
            "--config",
            str(resolved_path),
            "--publish",
        ]
        if not no_intermediate_report:
            command.append("--create-report")
        _run(command, cwd=repo)
        receipt_path = Path(resolved["receipt_path"])
        publication_receipt = _read_json(receipt_path)
        if not no_config_update:
            _apply_publication_state(config, resolved, publication_receipt)
            _atomic_json(config_path, config)

    receipt = {
        "schema_version": SCHEMA_VERSION,
        "refreshed_at": moment.isoformat(),
        "source_config": str(config_path),
        "resolved_config": str(resolved_path),
        "coverage": coverage,
        "plots": plots,
        "domain_outputs": {axis: str(path) for axis, path in domain_outputs.items()},
        "published": not no_publish,
        "intermediate_report_enabled": not no_intermediate_report,
        "publication_receipt": publication_receipt,
    }
    _atomic_json(version_dir / "refresh_receipt.json", receipt)
    _atomic_json(refresh_root / "latest.json", receipt)
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(os.environ.get("LM_EVAL_PLOT_PYTHON", sys.executable)),
        help="Python environment containing matplotlib",
    )
    parser.add_argument(
        "--publish-python",
        type=Path,
        help=(
            "Python environment containing W&B and wandb-workspaces; defaults "
            "to WANDB_EVAL_PUBLISH_PYTHON or --python"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-publish", action="store_true")
    parser.add_argument(
        "--no-intermediate-report",
        action="store_true",
        help="Publish artifacts without creating or updating the editable report",
    )
    parser.add_argument(
        "--no-config-update",
        action="store_true",
        help="Do not persist the first generated report URL into the source config",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    python = _absolute_executable(args.python)
    if not python.is_file() or not os.access(python, os.X_OK):
        raise SystemExit(f"error: Python is not executable: {python}")
    configured_publish_python = args.publish_python or os.environ.get(
        "WANDB_EVAL_PUBLISH_PYTHON"
    )
    publish_python = (
        _absolute_executable(Path(configured_publish_python))
        if configured_publish_python
        else python
    )
    if not publish_python.is_file() or not os.access(publish_python, os.X_OK):
        raise SystemExit(f"error: Publish Python is not executable: {publish_python}")
    try:
        result = refresh(
            args.config,
            python=python,
            publish_python=publish_python,
            dry_run=args.dry_run,
            no_publish=args.no_publish,
            no_intermediate_report=args.no_intermediate_report,
            no_config_update=args.no_config_update,
        )
    except (RefreshError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
