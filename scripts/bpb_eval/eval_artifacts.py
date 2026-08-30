"""Store checkpoint evaluation results next to a model's checkpoints.

This module owns only the durable, model-local artifact layout.  Evaluation
launching, benchmark aggregation, W&B logging, and plotting remain separate
concerns.  It can be imported by a runner or used through its small CLI.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


SCHEMA_VERSION = 1
DIRECTORY_MODE = 0o2775
FILE_MODE = 0o664
TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled"})
STATES = frozenset({"created", "running", *TERMINAL_STATES})
SLUG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SUMMARY_COLUMNS = (
    "schema_version",
    "checkpoint_step",
    "benchmark",
    "attempt_id",
    "config_hash",
    "status",
    "task",
    "metric",
    "filter",
    "value",
    "stderr",
    "samples",
    "higher_is_better",
    "aggregation",
    "extra_json",
)
METRIC_COLUMNS = (
    "task",
    "metric",
    "filter",
    "value",
    "stderr",
    "samples",
    "higher_is_better",
    "aggregation",
    "extra_json",
)
METRIC_CORE_FIELDS = frozenset(METRIC_COLUMNS) - {"extra_json"}


def utc_now() -> datetime:
    """Return an aware UTC timestamp."""
    return datetime.now(timezone.utc)


def format_timestamp(value: datetime) -> str:
    """Return a compact, filesystem-safe UTC timestamp with microseconds."""
    if value.tzinfo is None:
        raise ValueError("Attempt timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def iso_timestamp(value: datetime | None = None) -> str:
    """Return an ISO-8601 UTC timestamp."""
    timestamp = value or utc_now()
    if timestamp.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware")
    return timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_json(value: Any) -> str:
    """Serialize a value deterministically for hashing."""
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def config_sha256(config: Mapping[str, Any]) -> str:
    """Return the stable SHA-256 digest of an evaluation configuration."""
    return hashlib.sha256(canonical_json(dict(config)).encode("utf-8")).hexdigest()


def _validate_step(step: int) -> int:
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("Checkpoint step must be a non-negative integer")
    return step


def _validate_slug(value: str, kind: str) -> str:
    if not isinstance(value, str) or not SLUG_PATTERN.fullmatch(value):
        raise ValueError(
            f"{kind} must match {SLUG_PATTERN.pattern!r}; received {value!r}"
        )
    return value


def _ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(DIRECTORY_MODE)
    return path


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write_text(path: Path, text: str) -> None:
    _ensure_directory(path.parent)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            os.chmod(handle.name, FILE_MODE)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        path.chmod(FILE_MODE)
        _fsync_directory(path.parent)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _atomic_write_json(path: Path, value: Any) -> None:
    text = json.dumps(
        value,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )
    _atomic_write_text(path, f"{text}\n")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def _exclusive_lock(directory: Path):
    """Take a process-safe advisory lock scoped to one checkpoint."""
    _ensure_directory(directory)
    lock_path = directory / ".artifact.lock"
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, FILE_MODE)
    os.chmod(lock_path, FILE_MODE)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


@dataclass(frozen=True)
class AttemptPaths:
    """Stable paths and identity for one benchmark evaluation attempt."""

    model_dir: Path
    step: int
    benchmark: str
    attempt_id: str
    config_hash: str

    @property
    def checkpoint_dir(self) -> Path:
        return self.model_dir / "evals" / f"checkpoint_{self.step}"

    @property
    def benchmark_dir(self) -> Path:
        return self.checkpoint_dir / self.benchmark

    @property
    def attempt_dir(self) -> Path:
        return self.benchmark_dir / "attempts" / self.attempt_id

    @property
    def outputs_dir(self) -> Path:
        return self.attempt_dir / "outputs"

    @property
    def scores_dir(self) -> Path:
        return self.attempt_dir / "scores"

    @property
    def manifest_path(self) -> Path:
        return self.attempt_dir / "attempt_manifest.json"

    @property
    def status_path(self) -> Path:
        return self.attempt_dir / "status.json"

    @property
    def metrics_json_path(self) -> Path:
        return self.scores_dir / "metrics.json"

    @property
    def metrics_csv_path(self) -> Path:
        return self.scores_dir / "metrics.csv"


class EvalArtifactStore:
    """Manage durable evaluation artifacts beneath ``<model>/evals``."""

    def __init__(self, model_dir: Path | str):
        self.model_dir = Path(model_dir).resolve()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {self.model_dir}")
        self.evals_dir = _ensure_directory(self.model_dir / "evals")

    def checkpoint_dir(self, step: int) -> Path:
        return self.evals_dir / f"checkpoint_{_validate_step(step)}"

    def write_checkpoint_manifest(
        self,
        step: int,
        checkpoint: Mapping[str, Any],
    ) -> Path:
        """Write immutable checkpoint identity metadata, or verify an exact match."""
        step = _validate_step(step)
        checkpoint_dir = _ensure_directory(self.checkpoint_dir(step))
        path = checkpoint_dir / "checkpoint_manifest.json"
        checkpoint_data = dict(checkpoint)
        canonical_json(checkpoint_data)
        with _exclusive_lock(checkpoint_dir):
            if path.exists():
                existing = _load_json(path)
                if existing.get("checkpoint") != checkpoint_data:
                    raise FileExistsError(
                        "Checkpoint manifest already exists with different data: "
                        f"{path}"
                    )
                return path
            _atomic_write_json(
                path,
                {
                    "schema_version": SCHEMA_VERSION,
                    "checkpoint": checkpoint_data,
                    "step": step,
                    "written_at": iso_timestamp(),
                },
            )
        return path

    def create_attempt(
        self,
        step: int,
        benchmark: str,
        config: Mapping[str, Any],
        *,
        metadata: Mapping[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> AttemptPaths:
        """Create a new immutable-identity attempt and return its paths."""
        step = _validate_step(step)
        benchmark = _validate_slug(benchmark, "Benchmark")
        config_data = dict(config)
        metadata_data = dict(metadata or {})
        digest = config_sha256(config_data)
        created = timestamp or utc_now()
        attempt_id = f"{format_timestamp(created)}-{digest[:12]}"
        paths = AttemptPaths(
            model_dir=self.model_dir,
            step=step,
            benchmark=benchmark,
            attempt_id=attempt_id,
            config_hash=digest,
        )
        checkpoint_dir = _ensure_directory(paths.checkpoint_dir)
        with _exclusive_lock(checkpoint_dir):
            # mkdir is deliberately non-idempotent: no attempt may be overwritten.
            paths.attempt_dir.mkdir(parents=True, exist_ok=False)
            paths.attempt_dir.chmod(DIRECTORY_MODE)
            _ensure_directory(paths.outputs_dir)
            _ensure_directory(paths.scores_dir)
            created_at = iso_timestamp(created)
            _atomic_write_json(
                paths.manifest_path,
                {
                    "schema_version": SCHEMA_VERSION,
                    "attempt_id": attempt_id,
                    "benchmark": benchmark,
                    "checkpoint": {
                        "name": f"checkpoint_{step}",
                        "step": step,
                    },
                    "config": config_data,
                    "config_hash": digest,
                    "created_at": created_at,
                    "metadata": metadata_data,
                },
            )
            _atomic_write_json(
                paths.status_path,
                {
                    "schema_version": SCHEMA_VERSION,
                    "state": "created",
                    "updated_at": created_at,
                },
            )
        return paths

    def attempt(
        self,
        step: int,
        benchmark: str,
        attempt_id: str,
    ) -> AttemptPaths:
        """Load and validate the identity of an existing attempt."""
        step = _validate_step(step)
        benchmark = _validate_slug(benchmark, "Benchmark")
        _validate_slug(attempt_id, "Attempt ID")
        manifest_path = (
            self.checkpoint_dir(step)
            / benchmark
            / "attempts"
            / attempt_id
            / "attempt_manifest.json"
        )
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Attempt manifest does not exist: {manifest_path}")
        manifest = _load_json(manifest_path)
        expected_checkpoint = {"name": f"checkpoint_{step}", "step": step}
        if (
            manifest.get("attempt_id") != attempt_id
            or manifest.get("benchmark") != benchmark
            or manifest.get("checkpoint") != expected_checkpoint
        ):
            raise ValueError(
                f"Attempt manifest identity does not match its path: {manifest_path}"
            )
        config_hash = manifest.get("config_hash")
        if not isinstance(config_hash, str) or config_hash != config_sha256(
            manifest.get("config", {})
        ):
            raise ValueError(
                f"Attempt manifest config hash is invalid: {manifest_path}"
            )
        return AttemptPaths(self.model_dir, step, benchmark, attempt_id, config_hash)

    def write_status(
        self,
        attempt: AttemptPaths,
        state: str,
        *,
        details: Mapping[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Atomically advance an attempt's lifecycle status."""
        if state not in STATES:
            raise ValueError(f"Status must be one of {sorted(STATES)}")
        self._validate_attempt(attempt)
        changed = timestamp or utc_now()
        with _exclusive_lock(attempt.checkpoint_dir):
            current = _load_json(attempt.status_path)
            old_state = current.get("state")
            if old_state in TERMINAL_STATES:
                raise ValueError(
                    f"Cannot modify terminal attempt {attempt.attempt_id} "
                    f"with status {old_state!r}"
                )
            allowed = {
                "created": {"created", "running", *TERMINAL_STATES},
                "running": {"running", *TERMINAL_STATES},
                "succeeded": {"succeeded"},
                "failed": {"failed"},
                "cancelled": {"cancelled"},
            }
            if state not in allowed.get(old_state, set()):
                raise ValueError(
                    f"Invalid status transition: {old_state!r} -> {state!r}"
                )
            if state == "succeeded" and not attempt.metrics_json_path.is_file():
                raise FileNotFoundError(
                    "A successful attempt must have scores/metrics.json before "
                    f"completion: {attempt.attempt_dir}"
                )
            updated = dict(current)
            updated["state"] = state
            updated["updated_at"] = iso_timestamp(changed)
            if state == "running" and "started_at" not in updated:
                updated["started_at"] = iso_timestamp(changed)
            if state in TERMINAL_STATES and "completed_at" not in updated:
                updated["completed_at"] = iso_timestamp(changed)
            if details is not None:
                updated["details"] = dict(details)
            _atomic_write_json(attempt.status_path, updated)
        return updated

    def write_metrics(
        self,
        attempt: AttemptPaths,
        metrics: Iterable[Mapping[str, Any]],
        *,
        timestamp: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Atomically write all final metrics for a non-terminal attempt."""
        self._validate_attempt(attempt)
        normalized = [
            self._normalize_metric(attempt.benchmark, metric) for metric in metrics
        ]
        normalized.sort(
            key=lambda metric: (
                str(metric.get("task", "")),
                str(metric["metric"]),
                str(metric.get("filter", "")),
            )
        )
        with _exclusive_lock(attempt.checkpoint_dir):
            status = _load_json(attempt.status_path)
            if status.get("state") in TERMINAL_STATES:
                raise ValueError(
                    f"Cannot replace metrics for terminal attempt {attempt.attempt_id}"
                )
            document = {
                "schema_version": SCHEMA_VERSION,
                "attempt_id": attempt.attempt_id,
                "benchmark": attempt.benchmark,
                "metrics": normalized,
                "written_at": iso_timestamp(timestamp),
            }
            _atomic_write_json(attempt.metrics_json_path, document)
            _atomic_write_text(
                attempt.metrics_csv_path,
                self._metrics_csv(normalized, METRIC_COLUMNS),
            )
        return normalized

    def select_attempt(
        self,
        step: int,
        benchmark: str,
        attempt_id: str,
        *,
        reason: str | None = None,
        timestamp: datetime | None = None,
    ) -> Path:
        """Select one successful attempt as the canonical benchmark result."""
        attempt = self.attempt(step, benchmark, attempt_id)
        with _exclusive_lock(attempt.checkpoint_dir):
            status = _load_json(attempt.status_path)
            if status.get("state") != "succeeded":
                raise ValueError(
                    f"Only succeeded attempts can be selected; "
                    f"{attempt_id} is {status.get('state')!r}"
                )
            if not attempt.metrics_json_path.is_file():
                raise FileNotFoundError(attempt.metrics_json_path)
            selection = {
                "schema_version": SCHEMA_VERSION,
                "attempt_id": attempt_id,
                "config_hash": attempt.config_hash,
                "selected_at": iso_timestamp(timestamp),
            }
            if reason is not None:
                selection["reason"] = reason
            path = attempt.benchmark_dir / "selected_attempt.json"
            _atomic_write_json(path, selection)
        return path

    def build_summary(
        self,
        step: int,
        *,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Atomically rebuild a checkpoint summary from selected attempts."""
        step = _validate_step(step)
        checkpoint_dir = _ensure_directory(self.checkpoint_dir(step))
        with _exclusive_lock(checkpoint_dir):
            evaluations = []
            benchmark_dirs = sorted(
                path
                for path in checkpoint_dir.iterdir()
                if path.is_dir() and SLUG_PATTERN.fullmatch(path.name)
            )
            for benchmark_dir in benchmark_dirs:
                selected_path = benchmark_dir / "selected_attempt.json"
                selection = _load_json(selected_path) if selected_path.is_file() else {}
                selected_attempt_id = selection.get("attempt_id")
                attempts = []
                attempts_dir = benchmark_dir / "attempts"
                if attempts_dir.is_dir():
                    for attempt_dir in sorted(
                        path for path in attempts_dir.iterdir() if path.is_dir()
                    ):
                        manifest_path = attempt_dir / "attempt_manifest.json"
                        status_path = attempt_dir / "status.json"
                        if not manifest_path.is_file() or not status_path.is_file():
                            raise FileNotFoundError(
                                "Incomplete evaluation attempt directory: "
                                f"{attempt_dir}"
                            )
                        manifest = _load_json(manifest_path)
                        status = _load_json(status_path)
                        attempt_summary = {
                            "attempt_id": manifest.get("attempt_id"),
                            "completed_at": status.get("completed_at"),
                            "config_hash": manifest.get("config_hash"),
                            "created_at": manifest.get("created_at"),
                            "details": status.get("details", {}),
                            "selected": manifest.get("attempt_id")
                            == selected_attempt_id,
                            "started_at": status.get("started_at"),
                            "status": status.get("state"),
                        }
                        attempts.append(attempt_summary)
                if not selected_path.is_file():
                    evaluations.append(
                        {
                            "attempts": attempts,
                            "benchmark": benchmark_dir.name,
                            "metrics": [],
                            "selected_attempt": None,
                            "status": "unselected",
                        }
                    )
                    continue
                attempt_id = selected_attempt_id
                attempt = self.attempt(step, benchmark_dir.name, attempt_id)
                status = _load_json(attempt.status_path)
                if status.get("state") != "succeeded":
                    raise ValueError(
                        f"Selected attempt is not succeeded: {attempt.attempt_dir}"
                    )
                metrics_document = _load_json(attempt.metrics_json_path)
                if (
                    metrics_document.get("attempt_id") != attempt_id
                    or metrics_document.get("benchmark") != benchmark_dir.name
                ):
                    raise ValueError(
                        f"Metrics identity does not match selected attempt: "
                        f"{attempt.metrics_json_path}"
                    )
                manifest = _load_json(attempt.manifest_path)
                evaluation = {
                    "attempts": attempts,
                    "benchmark": benchmark_dir.name,
                    "completed_at": status.get("completed_at"),
                    "config_hash": attempt.config_hash,
                    "details": status.get("details", {}),
                    "metadata": manifest.get("metadata", {}),
                    "metrics": metrics_document.get("metrics", []),
                    "selected_attempt": attempt_id,
                    "started_at": status.get("started_at"),
                    "status": "succeeded",
                }
                evaluations.append(evaluation)
            summary = {
                "schema_version": SCHEMA_VERSION,
                "checkpoint": {
                    "name": f"checkpoint_{step}",
                    "step": step,
                },
                "evaluations": evaluations,
                "generated_at": iso_timestamp(timestamp),
            }
            if (checkpoint_dir / "checkpoint_manifest.json").is_file():
                checkpoint_manifest = _load_json(
                    checkpoint_dir / "checkpoint_manifest.json"
                )
                summary["checkpoint_manifest"] = checkpoint_manifest
                checkpoint_metadata = checkpoint_manifest.get("checkpoint", {})
                if "tokens_seen" in checkpoint_metadata:
                    summary["checkpoint"]["tokens_seen"] = checkpoint_metadata[
                        "tokens_seen"
                    ]
            _atomic_write_json(checkpoint_dir / "eval_summary.json", summary)
            _atomic_write_text(
                checkpoint_dir / "eval_summary.csv",
                self._summary_csv(summary),
            )
        return summary

    def load_summary(self, step: int) -> dict[str, Any]:
        """Load an existing checkpoint summary."""
        path = self.checkpoint_dir(step) / "eval_summary.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        return _load_json(path)

    def _validate_attempt(self, attempt: AttemptPaths) -> None:
        if attempt.model_dir.resolve() != self.model_dir:
            raise ValueError("Attempt belongs to a different model directory")
        loaded = self.attempt(attempt.step, attempt.benchmark, attempt.attempt_id)
        if loaded.config_hash != attempt.config_hash:
            raise ValueError("Attempt config hash does not match its manifest")

    @staticmethod
    def _normalize_metric(
        benchmark: str,
        metric: Mapping[str, Any],
    ) -> dict[str, Any]:
        record = dict(metric)
        name = record.get("metric")
        if not isinstance(name, str) or not name:
            raise ValueError("Every metric record needs a non-empty 'metric' string")
        task = record.setdefault("task", benchmark)
        if not isinstance(task, str) or not task:
            raise ValueError("Metric 'task' must be a non-empty string")
        metric_filter = record.setdefault("filter", "none")
        if not isinstance(metric_filter, str) or not metric_filter:
            raise ValueError("Metric 'filter' must be a non-empty string")
        if "value" not in record:
            raise ValueError("Every metric record needs a 'value'")
        for field in ("value", "stderr"):
            value = record.get(field)
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Metric {field!r} must be finite or null")
        samples = record.get("samples")
        if samples is not None and (
            isinstance(samples, bool) or not isinstance(samples, int) or samples < 0
        ):
            raise ValueError("Metric 'samples' must be a non-negative integer or null")
        higher_is_better = record.get("higher_is_better")
        if higher_is_better is not None and not isinstance(higher_is_better, bool):
            raise ValueError("Metric 'higher_is_better' must be boolean or null")
        canonical_json(record)
        return record

    @staticmethod
    def _metrics_csv(
        metrics: list[dict[str, Any]],
        columns: tuple[str, ...],
        prefix: Mapping[str, Any] | None = None,
    ) -> str:
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        prefix_data = dict(prefix or {})
        prefix_columns = set(prefix_data)
        for metric in metrics:
            extra = {
                key: value
                for key, value in metric.items()
                if key not in METRIC_CORE_FIELDS
            }
            row = {**prefix_data}
            row.update({key: metric.get(key) for key in METRIC_CORE_FIELDS})
            row["extra_json"] = canonical_json(extra) if extra else ""
            writer.writerow({column: row.get(column) for column in columns})
        if not metrics and prefix_data:
            row = {**prefix_data, "extra_json": ""}
            writer.writerow({column: row.get(column) for column in columns})
        assert not (prefix_columns - set(columns))
        return output.getvalue()

    def _summary_csv(self, summary: Mapping[str, Any]) -> str:
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=SUMMARY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        step = summary["checkpoint"]["step"]
        for evaluation in summary["evaluations"]:
            prefix = {
                "schema_version": SCHEMA_VERSION,
                "checkpoint_step": step,
                "benchmark": evaluation["benchmark"],
                "attempt_id": evaluation.get("selected_attempt"),
                "config_hash": evaluation.get("config_hash"),
                "status": evaluation["status"],
            }
            metrics = evaluation.get("metrics", [])
            rows = self._metrics_csv(metrics, SUMMARY_COLUMNS, prefix).splitlines()
            # The helper's first row is a header; retain only its data rows.
            for row in csv.DictReader(rows):
                writer.writerow(row)
        return output.getvalue()


def _read_json_object(path: Path) -> dict[str, Any]:
    value = _load_json(path)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    checkpoint = subparsers.add_parser("checkpoint", help="write checkpoint identity")
    checkpoint.add_argument("--model-dir", type=Path, required=True)
    checkpoint.add_argument("--step", type=int, required=True)
    checkpoint.add_argument("--manifest", type=Path, required=True)

    start = subparsers.add_parser("start", help="create a benchmark attempt")
    start.add_argument("--model-dir", type=Path, required=True)
    start.add_argument("--step", type=int, required=True)
    start.add_argument("--benchmark", required=True)
    start.add_argument("--config", type=Path, required=True)
    start.add_argument("--metadata", type=Path)

    status = subparsers.add_parser("status", help="advance attempt status")
    status.add_argument("--model-dir", type=Path, required=True)
    status.add_argument("--step", type=int, required=True)
    status.add_argument("--benchmark", required=True)
    status.add_argument("--attempt-id", required=True)
    status.add_argument("--state", choices=sorted(STATES), required=True)
    status.add_argument("--details", type=Path)

    metrics = subparsers.add_parser("metrics", help="write final metric records")
    metrics.add_argument("--model-dir", type=Path, required=True)
    metrics.add_argument("--step", type=int, required=True)
    metrics.add_argument("--benchmark", required=True)
    metrics.add_argument("--attempt-id", required=True)
    metrics.add_argument("--input", type=Path, required=True)

    select = subparsers.add_parser("select", help="select a successful attempt")
    select.add_argument("--model-dir", type=Path, required=True)
    select.add_argument("--step", type=int, required=True)
    select.add_argument("--benchmark", required=True)
    select.add_argument("--attempt-id", required=True)
    select.add_argument("--reason")

    summarize = subparsers.add_parser("summarize", help="rebuild checkpoint summary")
    summarize.add_argument("--model-dir", type=Path, required=True)
    summarize.add_argument("--step", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    store = EvalArtifactStore(args.model_dir)
    if args.command == "checkpoint":
        print(
            store.write_checkpoint_manifest(args.step, _read_json_object(args.manifest))
        )
    elif args.command == "start":
        metadata = _read_json_object(args.metadata) if args.metadata else None
        attempt = store.create_attempt(
            args.step,
            args.benchmark,
            _read_json_object(args.config),
            metadata=metadata,
        )
        print(attempt.attempt_dir)
    elif args.command == "status":
        attempt = store.attempt(args.step, args.benchmark, args.attempt_id)
        details = _read_json_object(args.details) if args.details else None
        store.write_status(attempt, args.state, details=details)
        print(attempt.status_path)
    elif args.command == "metrics":
        document = _load_json(args.input)
        records = document.get("metrics") if isinstance(document, dict) else document
        if not isinstance(records, list):
            raise TypeError(
                "Metrics input must be a JSON list or an object with 'metrics'"
            )
        attempt = store.attempt(args.step, args.benchmark, args.attempt_id)
        store.write_metrics(attempt, records)
        print(attempt.metrics_json_path)
    elif args.command == "select":
        print(
            store.select_attempt(
                args.step,
                args.benchmark,
                args.attempt_id,
                reason=args.reason,
            )
        )
    elif args.command == "summarize":
        store.build_summary(args.step)
        print(store.checkpoint_dir(args.step) / "eval_summary.json")


if __name__ == "__main__":
    main()
