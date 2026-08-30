#!/usr/bin/env python3
"""Run one benchmark into a model-local, provenance-rich eval attempt.

This coordinator deliberately keeps the persistent layout independent from the
Ray execution layout.  A Ray invocation may use several shards, but its final
results belong to exactly one benchmark attempt below
``<model_dir>/evals/checkpoint_<step>/<benchmark>/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Sequence


try:
    from scripts.bpb_eval.eval_artifacts import (
        FILE_MODE,
        EvalArtifactStore,
        config_sha256,
        format_timestamp,
    )
    from scripts.bpb_eval.merge_results import (
        build_summary,
        extract_rows,
        load_results,
        task_family_map,
        validate_results,
        validate_summary_for_release,
    )
    from scripts.bpb_eval.wandb_logging import (
        EvalAttemptIdentity,
        WandbEvalSettings,
        start_eval_wandb_run,
    )
except ModuleNotFoundError:  # direct ``python scripts/.../checkpoint_eval.py``
    from eval_artifacts import (  # type: ignore[no-redef]
        FILE_MODE,
        EvalArtifactStore,
        config_sha256,
        format_timestamp,
    )
    from merge_results import (  # type: ignore[no-redef]
        build_summary,
        extract_rows,
        load_results,
        task_family_map,
        validate_results,
        validate_summary_for_release,
    )
    from wandb_logging import (  # type: ignore[no-redef]
        EvalAttemptIdentity,
        WandbEvalSettings,
        start_eval_wandb_run,
    )


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE = Path(__file__).with_name("suite.json")
DEFAULT_WANDB_PROJECT = "on-device evals"
SEED_DEFAULTS = {
    "model": 0,
    "python": 0,
    "numpy": 1234,
    "torch": 1234,
    "fewshot": 1234,
}


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_identity(
    checkpoint_path: Path,
    step: int,
    *,
    tokens_seen: int | None = None,
) -> dict[str, Any]:
    """Validate and describe one completed distributed checkpoint."""
    checkpoint_path = checkpoint_path.resolve()
    if checkpoint_path.name != f"step_{step}":
        raise ValueError(
            f"Checkpoint directory {checkpoint_path.name!r} does not match step {step}"
        )
    metadata = checkpoint_path / ".metadata"
    trainer_metadata = checkpoint_path / "metadata.json"
    shards = sorted(checkpoint_path.glob("*.distcp"))
    missing = [
        str(path)
        for path in (checkpoint_path, metadata, trainer_metadata)
        if not path.exists()
    ]
    if missing or not shards:
        raise FileNotFoundError(
            f"Checkpoint is incomplete; missing={missing}, distcp_shards={len(shards)}"
        )
    empty = [
        str(path)
        for path in [metadata, trainer_metadata, *shards]
        if path.stat().st_size <= 0
    ]
    if empty:
        raise ValueError(f"Checkpoint contains empty files: {empty}")
    identity: dict[str, Any] = {
        "path": str(checkpoint_path),
        "step": step,
        "metadata_sha256": sha256_file(metadata),
        "trainer_metadata_sha256": sha256_file(trainer_metadata),
        "distcp_shards": len(shards),
        "distcp_bytes": sum(path.stat().st_size for path in shards),
    }
    if tokens_seen is not None:
        if tokens_seen < 0:
            raise ValueError("tokens_seen must be non-negative")
        identity["tokens_seen"] = tokens_seen
    return identity


def _git_head() -> str | None:
    try:
        return subprocess.check_output(  # noqa: S603 - fixed read-only Git command
            [  # noqa: S607 - Git is intentionally resolved from PATH
                "git",
                "-c",
                f"safe.directory={ROOT}",
                "rev-parse",
                "HEAD",
            ],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _family_suite(
    suite: dict[str, Any], benchmark: str, model_spec: dict[str, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    matches = [family for family in suite["families"] if family["name"] == benchmark]
    if len(matches) != 1:
        available = sorted(family["name"] for family in suite["families"])
        raise ValueError(
            f"Benchmark {benchmark!r} is not a unique suite family; "
            f"available={available}"
        )
    filtered = dict(suite)
    filtered["models"] = [model_spec]
    filtered["families"] = matches
    return filtered, matches[0]


def _higher_is_better(
    results: list[dict[str, Any]], task: str, metric: str
) -> bool | None:
    observed = set()
    for result in results:
        mapping = result.get("higher_is_better", {})
        task_mapping = mapping.get(task, {}) if isinstance(mapping, dict) else {}
        if isinstance(task_mapping, dict) and metric in task_mapping:
            value = task_mapping[metric]
            if isinstance(value, bool):
                observed.add(value)
    if len(observed) > 1:
        raise ValueError(f"Conflicting higher_is_better values for {task}/{metric}")
    if observed:
        return observed.pop()
    if metric == "bpb" or metric.endswith("loss"):
        return False
    return None


def canonical_metric_rows(
    detail: list[dict[str, Any]],
    family_summary: dict[str, Any],
    family: dict[str, Any],
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return all leaf metrics plus the benchmark-level primary and BPB scores."""
    rows = []
    for row in detail:
        rows.append(
            {
                "task": row["Task"],
                "metric": row["Metric"],
                "filter": row["Filter"],
                "value": row["Value"],
                "stderr": row["StdErr"],
                "samples": row["Samples"],
                "higher_is_better": _higher_is_better(
                    results, row["Task"], row["Metric"]
                ),
                "aggregation": "leaf",
                "scope": "task",
                "dataset_revision_status": row["Dataset Revision Status"],
            }
        )

    benchmark = family["name"]
    original_metric = family_summary.get("Original Metric")
    original_value = family_summary.get("Original Value")
    if (
        isinstance(original_metric, str)
        and original_metric
        and original_value is not None
    ):
        primary_candidates = family.get("primary_metrics", [])
        primary_metric = (
            primary_candidates[0] if len(primary_candidates) == 1 else original_metric
        )
        rows.append(
            {
                "task": benchmark,
                "metric": primary_metric,
                "filter": family.get("primary_filter", "none"),
                "value": original_value,
                "stderr": None,
                "samples": None,
                "higher_is_better": True,
                "aggregation": family["aggregation"],
                "scope": "benchmark",
                "kind": "task_metric",
            }
        )
    if family_summary.get("BPB") is not None:
        rows.append(
            {
                "task": benchmark,
                "metric": "bpb",
                "filter": "none",
                "value": family_summary["BPB"],
                "stderr": None,
                "samples": None,
                "higher_is_better": False,
                "aggregation": family["aggregation"],
                "scope": "benchmark",
                "kind": "bpb",
            }
        )
    return rows


def metrics_for_wandb(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Namespace every metric so task and benchmark aggregates cannot collide."""
    values: dict[str, dict[str, Any]] = {}
    for row in metrics:
        scope = str(row.get("scope", "task"))
        task = str(row["task"])
        bucket = values.setdefault(f"{scope}:{task}", {})
        key = f"{row['metric']},{row.get('filter', 'none')}"
        bucket[key] = row["value"]
        if row.get("stderr") is not None:
            bucket[f"{key}:stderr"] = row["stderr"]
        if row.get("samples") is not None:
            bucket[f"{key}:samples"] = row["samples"]
    return values


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    path.chmod(FILE_MODE)


def _driver_command(
    *,
    args: argparse.Namespace,
    family: dict[str, Any],
    model_spec: dict[str, str],
    results_dir: Path,
    attempt_id: str,
) -> list[str]:
    command = [
        str(args.driver_python),
        str(Path(__file__).with_name("ray_driver.py")),
        "--phase",
        family["phase"],
        "--suite",
        str(args.suite),
        "--results-dir",
        str(results_dir),
        "--workers-per-model",
        str(args.workers_per_model),
        "--include-family",
        family["name"],
        "--model-spec",
        json.dumps(model_spec, separators=(",", ":")),
        "--shard-prefix",
        attempt_id,
        "--worker-python",
        str(args.worker_python),
        "--model-seed",
        str(args.model_seed),
        "--random-seed",
        str(args.random_seed),
        "--numpy-random-seed",
        str(args.numpy_random_seed),
        "--torch-random-seed",
        str(args.torch_random_seed),
        "--fewshot-random-seed",
        str(args.fewshot_random_seed),
    ]
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
    if args.allow_unsafe:
        command.append("--allow-unsafe")
    return command


def run_benchmark(args: argparse.Namespace) -> Path:
    """Run, validate, select, summarize, and W&B-log one benchmark attempt."""
    model_dir = args.model_dir.resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    model_path = args.model.resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"HF model export does not exist: {model_path}")
    suite_path = args.suite.resolve()
    if not suite_path.is_file():
        raise FileNotFoundError(f"Evaluation suite does not exist: {suite_path}")
    args.suite = suite_path
    checkpoint_path = (
        args.checkpoint_path.resolve()
        if args.checkpoint_path
        else model_dir / "checkpoints" / f"step_{args.step}"
    )
    checkpoint = checkpoint_identity(
        checkpoint_path, args.step, tokens_seen=args.tokens_seen
    )
    model_spec = {"name": str(model_path), "revision": args.revision}
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    benchmark_suite, family = _family_suite(suite, args.benchmark, model_spec)
    if family["phase"] in {"python_code", "multiple"} and not args.allow_unsafe:
        raise ValueError(
            f"Benchmark {args.benchmark!r} executes generated code; pass "
            "--allow-unsafe only inside the documented external sandbox"
        )
    seeds = {
        "model": args.model_seed,
        "python": args.random_seed,
        "numpy": args.numpy_random_seed,
        "torch": args.torch_random_seed,
        "fewshot": args.fewshot_random_seed,
    }
    config = {
        "schema_version": 1,
        "benchmark": args.benchmark,
        "phase": family["phase"],
        "suite_id": suite["suite_id"],
        "suite_sha256": sha256_file(suite_path),
        "model": model_spec,
        "checkpoint": checkpoint,
        "harness_commit": _git_head(),
        "workers_per_model": args.workers_per_model,
        "limit": args.limit,
        "allow_unsafe": args.allow_unsafe,
        "seeds": seeds,
    }
    moment = datetime.now(timezone.utc)
    predicted_attempt_id = f"{format_timestamp(moment)}-{config_sha256(config)[:12]}"
    identity = EvalAttemptIdentity(
        training_run_id=args.training_run_id,
        training_run_url=args.training_run_url,
        checkpoint_step=args.step,
        benchmark=args.benchmark,
        attempt_id=predicted_attempt_id,
    )
    wandb_settings = WandbEvalSettings(
        project=args.wandb_project or "",
        entity=args.wandb_entity,
        enabled=not args.no_wandb,
        mode=args.wandb_mode,
        failure_policy="warn" if args.wandb_optional else "raise",
        tags=tuple(args.wandb_tag),
    )
    wandb_run = start_eval_wandb_run(
        settings=wandb_settings,
        identity=identity,
        eval_config=config,
    )
    store = EvalArtifactStore(model_dir)
    try:
        store.write_checkpoint_manifest(args.step, checkpoint)
        attempt = store.create_attempt(
            args.step,
            args.benchmark,
            config,
            metadata={
                "training_run_id": args.training_run_id,
                "training_run_url": args.training_run_url,
                "wandb": wandb_run.metadata.to_dict(),
            },
            timestamp=moment,
        )
        if attempt.attempt_id != predicted_attempt_id:
            raise AssertionError(
                "Attempt ID disagrees with its W&B evaluation identity"
            )
        raw_dir = attempt.outputs_dir / "raw"
        logs_dir = attempt.outputs_dir / "logs"
        raw_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.chmod(0o2775)
        logs_dir.chmod(0o2775)
        command = _driver_command(
            args=args,
            family=family,
            model_spec=model_spec,
            results_dir=raw_dir,
            attempt_id=attempt.attempt_id,
        )
        _write_json(attempt.outputs_dir / "command.json", command)
        store.write_status(
            attempt,
            "running",
            details={"wandb": wandb_run.metadata.to_dict()},
        )
        driver_log = logs_dir / "ray_driver.log"
        with driver_log.open("w", encoding="utf-8") as log:
            completed = subprocess.run(  # noqa: S603 - argv only, never a shell
                command,
                cwd=ROOT,
                env=dict(os.environ),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                text=True,
            )
        driver_log.chmod(FILE_MODE)
        if completed.returncode:
            raise RuntimeError(
                f"Ray benchmark driver exited {completed.returncode}; log={driver_log}"
            )

        results = load_results(raw_dir)
        family_by_task = task_family_map(benchmark_suite)
        validate_results(results, benchmark_suite, family_by_task)
        detail = extract_rows(results, family_by_task)
        summaries = build_summary(detail, benchmark_suite)
        validate_summary_for_release(summaries, benchmark_suite)
        if len(summaries) != 1:
            raise ValueError(f"Expected one family summary, received {len(summaries)}")
        metrics = canonical_metric_rows(detail, summaries[0], family, results)
        store.write_metrics(attempt, metrics)
        _write_json(attempt.scores_dir / "family_summary.json", summaries[0])
        wandb_run.log_metrics(metrics_for_wandb(metrics))
        wandb_metadata = wandb_run.finish(evaluation_status="completed").to_dict()
        store.write_status(
            attempt,
            "succeeded",
            details={
                "driver_log": str(driver_log),
                "result_shards": len(results),
                "wandb": wandb_metadata,
            },
        )
        selection_path = attempt.benchmark_dir / "selected_attempt.json"
        if not selection_path.exists() or args.select:
            store.select_attempt(
                args.step,
                args.benchmark,
                attempt.attempt_id,
                reason=(
                    "first validated attempt"
                    if not selection_path.exists()
                    else "explicitly selected checkpoint_eval rerun"
                ),
            )
        store.build_summary(args.step)
        return attempt.attempt_dir
    except BaseException as error:
        final_metadata = wandb_run.finish(evaluation_status="failed").to_dict()
        if "attempt" in locals():
            try:
                store.write_status(
                    attempt,
                    "failed",
                    details={
                        "error_type": type(error).__name__,
                        "wandb": final_metadata,
                    },
                )
                store.build_summary(args.step)
            except Exception as cleanup_error:  # noqa: BLE001 - preserve original error
                print(
                    f"warning: failed to record evaluation failure: {cleanup_error}",
                    file=sys.stderr,
                )
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run and record one benchmark")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--step", type=int, required=True)
    run.add_argument("--checkpoint-path", type=Path)
    run.add_argument("--tokens-seen", type=int)
    run.add_argument("--benchmark", required=True)
    run.add_argument("--model", type=Path, required=True, help="HF export to evaluate")
    run.add_argument("--revision", required=True)
    run.add_argument("--training-run-id", required=True)
    run.add_argument("--training-run-url")
    run.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    run.add_argument("--workers-per-model", type=int, default=8)
    run.add_argument("--driver-python", type=Path, default=Path(sys.executable))
    run.add_argument("--worker-python", type=Path, default=Path(sys.executable))
    run.add_argument("--limit", type=float)
    run.add_argument("--allow-unsafe", action="store_true")
    run.add_argument("--model-seed", type=int, default=SEED_DEFAULTS["model"])
    run.add_argument("--random-seed", type=int, default=SEED_DEFAULTS["python"])
    run.add_argument("--numpy-random-seed", type=int, default=SEED_DEFAULTS["numpy"])
    run.add_argument("--torch-random-seed", type=int, default=SEED_DEFAULTS["torch"])
    run.add_argument(
        "--fewshot-random-seed", type=int, default=SEED_DEFAULTS["fewshot"]
    )
    run.add_argument(
        "--wandb-project",
        default=os.environ.get("WANDB_PROJECT") or DEFAULT_WANDB_PROJECT,
    )
    run.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    run.add_argument("--wandb-mode", choices=("online", "offline", "disabled"))
    run.add_argument("--wandb-tag", action="append", default=[])
    run.add_argument("--wandb-optional", action="store_true")
    run.add_argument("--no-wandb", action="store_true")
    run.add_argument(
        "--select",
        action="store_true",
        help="Explicitly replace an existing selected attempt with this rerun.",
    )

    select = subparsers.add_parser(
        "select", help="select an existing succeeded attempt"
    )
    select.add_argument("--model-dir", type=Path, required=True)
    select.add_argument("--step", type=int, required=True)
    select.add_argument("--benchmark", required=True)
    select.add_argument("--attempt-id", required=True)
    select.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    _validate_run_args(args, parser)
    return args


def _validate_run_args(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    if args.command != "run":
        return
    if args.step < 0:
        parser.error("--step must be non-negative")
    if args.workers_per_model < 1:
        parser.error("--workers-per-model must be positive")
    if not args.no_wandb and not args.wandb_project:
        parser.error("--wandb-project is required unless --no-wandb is passed")
    if args.no_wandb and args.wandb_mode:
        parser.error("--wandb-mode cannot be combined with --no-wandb")


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "run":
        print(run_benchmark(args))
    else:
        store = EvalArtifactStore(args.model_dir)
        path = store.select_attempt(
            args.step, args.benchmark, args.attempt_id, reason=args.reason
        )
        store.build_summary(args.step)
        print(path)


if __name__ == "__main__":
    main()
