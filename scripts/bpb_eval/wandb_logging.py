"""Optional coordinator-side W&B logging for checkpoint evaluations."""

from __future__ import annotations

import importlib
import math
import numbers
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal


FailurePolicy = Literal["warn", "raise"]
RunStatus = Literal["active", "disabled", "failed", "finished"]


class WandbLoggingError(RuntimeError):
    """Raised when required W&B evaluation logging fails."""


@dataclass(frozen=True)
class WandbEvalSettings:
    """W&B destination and failure behavior for an evaluation coordinator."""

    project: str
    entity: str | None = None
    enabled: bool = True
    mode: str | None = None
    failure_policy: FailurePolicy = "warn"
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.enabled and not self.project.strip():
            raise ValueError("A W&B project is required when logging is enabled")
        if self.failure_policy not in {"warn", "raise"}:
            raise ValueError("failure_policy must be 'warn' or 'raise'")


@dataclass(frozen=True)
class EvalAttemptIdentity:
    """Identity shared by local artifacts and their coordinator W&B run."""

    training_run_id: str
    checkpoint_step: int
    benchmark: str
    attempt_id: str
    training_run_url: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("training_run_id", "benchmark", "attempt_id"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be empty")
        if self.checkpoint_step < 0:
            raise ValueError("checkpoint_step must be non-negative")

    @property
    def group(self) -> str:
        return f"{self.training_run_id}-checkpoint_{self.checkpoint_step}"

    @property
    def name(self) -> str:
        return (
            f"checkpoint_{self.checkpoint_step}-{self.benchmark}-{self.attempt_id}"
        )


@dataclass(frozen=True)
class WandbRunMetadata:
    """Small, JSON-serializable W&B reference suitable for an attempt manifest."""

    status: RunStatus
    run_id: str | None
    run_url: str | None
    project: str | None
    entity: str | None
    group: str
    name: str
    job_type: str
    training_run_id: str
    training_run_url: str | None
    checkpoint_step: int
    benchmark: str
    attempt_id: str
    failure_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def flatten_metrics(
    metrics: Mapping[str, Any], *, prefix: str = "metrics"
) -> dict[str, Any]:
    """Flatten nested metric mappings into W&B-safe slash-delimited scalar keys."""
    flattened: dict[str, Any] = {}

    def visit(value: Any, path: tuple[str, ...]) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                if not isinstance(key, str) or not key:
                    raise TypeError("Metric mapping keys must be non-empty strings")
                visit(child, (*path, key))
            return
        if value is None or isinstance(value, (str, bool, numbers.Real)):
            if isinstance(value, numbers.Real) and not isinstance(value, bool):
                value = float(value)
                if math.isfinite(value) and value.is_integer():
                    value = int(value)
            flattened["/".join(path)] = value
            return
        raise TypeError(
            f"Metric {'/'.join(path)!r} must be a scalar or nested mapping; "
            f"got {type(value).__name__}"
        )

    base = (prefix,) if prefix else ()
    visit(metrics, base)
    return flattened


class EvalWandbRun:
    """One coordinator-owned W&B run for one benchmark attempt."""

    def __init__(
        self,
        *,
        settings: WandbEvalSettings,
        identity: EvalAttemptIdentity,
        run: Any | None,
        status: RunStatus,
        failure_type: str | None = None,
    ) -> None:
        self._settings = settings
        self._identity = identity
        self._run = run
        self._status = status
        self._failure_type = failure_type

    @property
    def active(self) -> bool:
        return self._status == "active" and self._run is not None

    @property
    def metadata(self) -> WandbRunMetadata:
        run_id = getattr(self._run, "id", None) if self._run is not None else None
        run_url = None
        if self._run is not None:
            run_url = getattr(self._run, "url", None)
            if not run_url and callable(getattr(self._run, "get_url", None)):
                run_url = self._run.get_url()
        return WandbRunMetadata(
            status=self._status,
            run_id=str(run_id) if run_id else None,
            run_url=str(run_url) if run_url else None,
            project=self._settings.project if self._settings.enabled else None,
            entity=self._settings.entity,
            group=self._identity.group,
            name=self._identity.name,
            job_type="evaluation",
            training_run_id=self._identity.training_run_id,
            training_run_url=self._identity.training_run_url,
            checkpoint_step=self._identity.checkpoint_step,
            benchmark=self._identity.benchmark,
            attempt_id=self._identity.attempt_id,
            failure_type=self._failure_type,
        )

    def _fail(self, operation: str, error: Exception) -> None:
        self._status = "failed"
        self._failure_type = type(error).__name__
        if self._settings.failure_policy == "raise":
            raise WandbLoggingError(
                f"Required W&B evaluation logging failed during {operation}"
            ) from error
        warnings.warn(
            f"W&B evaluation logging failed during {operation} "
            f"({type(error).__name__}); evaluation will continue",
            RuntimeWarning,
            stacklevel=2,
        )

    def log_metrics(self, metrics: Mapping[str, Any]) -> dict[str, Any]:
        """Log every scalar metric once and make it part of the final summary."""
        if not self.active:
            return {}
        flattened = flatten_metrics(metrics)
        try:
            self._run.log(flattened)
            self._run.summary.update(flattened)
        except Exception as error:  # W&B raises several SDK-specific exceptions
            self._fail("metric logging", error)
        return flattened

    def finish(self, *, evaluation_status: str = "completed") -> WandbRunMetadata:
        """Finish the W&B run and return metadata for the local attempt manifest."""
        if self._run is None or self._status in {"disabled", "finished"}:
            return self.metadata
        prior_status = self._status
        try:
            self._run.summary.update({"evaluation/status": evaluation_status})
            self._run.finish(exit_code=0 if evaluation_status == "completed" else 1)
            if prior_status == "active":
                self._status = "finished"
        except Exception as error:  # W&B raises several SDK-specific exceptions
            if prior_status == "failed":
                warnings.warn(
                    "W&B evaluation run could not be closed after an earlier "
                    f"logging failure ({type(error).__name__})",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return self.metadata
            self._fail("run finalization", error)
        return self.metadata

    def __enter__(self) -> EvalWandbRun:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        self.finish(evaluation_status="failed" if exc_type is not None else "completed")
        return False


def start_eval_wandb_run(
    *,
    settings: WandbEvalSettings,
    identity: EvalAttemptIdentity,
    eval_config: Mapping[str, Any],
    wandb_module: Any | None = None,
) -> EvalWandbRun:
    """Start one W&B run from the evaluation coordinator, never from workers."""
    if not settings.enabled:
        return EvalWandbRun(
            settings=settings,
            identity=identity,
            run=None,
            status="disabled",
        )

    identity_config = asdict(identity)
    config = dict(eval_config)
    config["evaluation_identity"] = identity_config
    init_args: dict[str, Any] = {
        "project": settings.project,
        "name": identity.name,
        "group": identity.group,
        "job_type": "evaluation",
        "config": config,
        "tags": [
            "evaluation",
            identity.benchmark,
            f"checkpoint-{identity.checkpoint_step}",
            *settings.tags,
        ],
        # Ensure the coordinator creates an evaluation run instead of attaching
        # to an unrelated active training run in the same Python process.
        "reinit": True,
    }
    if settings.entity:
        init_args["entity"] = settings.entity
    if settings.mode:
        init_args["mode"] = settings.mode

    try:
        wandb = wandb_module or importlib.import_module("wandb")
        run = wandb.init(**init_args)
        if run is None:
            raise RuntimeError("wandb.init returned no run")
        return EvalWandbRun(
            settings=settings,
            identity=identity,
            run=run,
            status="active",
        )
    except Exception as error:  # Includes an unavailable optional dependency
        logger = EvalWandbRun(
            settings=settings,
            identity=identity,
            run=None,
            status="failed",
            failure_type=type(error).__name__,
        )
        if settings.failure_policy == "raise":
            raise WandbLoggingError(
                "Required W&B evaluation logging failed during initialization"
            ) from error
        warnings.warn(
            "W&B evaluation logging failed during initialization "
            f"({type(error).__name__}); evaluation will continue",
            RuntimeWarning,
            stacklevel=2,
        )
        return logger
