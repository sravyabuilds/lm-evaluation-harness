from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from scripts.bpb_eval.wandb_logging import (
    EvalAttemptIdentity,
    WandbEvalSettings,
    WandbLoggingError,
    flatten_metrics,
    start_eval_wandb_run,
)


@dataclass
class FakeRun:
    id: str = "eval-run-id"
    url: str = "https://wandb.example/eval-run-id"
    logs: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    finish_calls: list[int] = field(default_factory=list)

    def log(self, values):
        self.logs.append(values)

    def finish(self, *, exit_code):
        self.finish_calls.append(exit_code)


class FakeWandb:
    def __init__(self, run=None, error=None):
        self.run = run or FakeRun()
        self.error = error
        self.init_calls = []

    def init(self, **kwargs):
        self.init_calls.append(kwargs)
        if self.error:
            raise self.error
        return self.run


@pytest.fixture()
def identity():
    return EvalAttemptIdentity(
        training_run_id="n9938iqn",
        training_run_url="https://wandb.example/training/n9938iqn",
        checkpoint_step=260_000,
        benchmark="mmlu",
        attempt_id="20260827T010203Z-a13c9e2f",
    )


def test_one_coordinator_run_logs_config_metrics_summary_and_metadata(identity):
    wandb = FakeWandb()
    logger = start_eval_wandb_run(
        settings=WandbEvalSettings(
            project="on-device pretraining",
            entity="adcock-agi",
            tags=("dola3",),
        ),
        identity=identity,
        eval_config={"seeds": {"fewshot": 1234}, "harness_commit": "abc123"},
        wandb_module=wandb,
    )

    assert len(wandb.init_calls) == 1
    init = wandb.init_calls[0]
    assert init["job_type"] == "evaluation"
    assert init["group"] == "n9938iqn-checkpoint_260000"
    assert init["name"] == (
        "checkpoint_260000-mmlu-20260827T010203Z-a13c9e2f"
    )
    assert init["reinit"] is True
    assert init["config"]["evaluation_identity"]["benchmark"] == "mmlu"
    assert init["config"]["seeds"] == {"fewshot": 1234}
    assert init["tags"] == ["evaluation", "mmlu", "checkpoint-260000", "dola3"]

    logged = logger.log_metrics(
        {
            "arc_easy": {
                "acc,none": 0.5,
                "acc_stderr,none": 0.01,
                "samples": 2376,
            },
            "multiple": {"bpb": None},
        }
    )
    assert logged == {
        "metrics/arc_easy/acc,none": 0.5,
        "metrics/arc_easy/acc_stderr,none": 0.01,
        "metrics/arc_easy/samples": 2376,
        "metrics/multiple/bpb": None,
    }
    assert wandb.run.logs == [logged]
    assert {key: wandb.run.summary[key] for key in logged} == logged

    metadata = logger.finish().to_dict()
    assert metadata["status"] == "finished"
    assert metadata["run_id"] == "eval-run-id"
    assert metadata["run_url"] == "https://wandb.example/eval-run-id"
    assert metadata["training_run_url"].endswith("/training/n9938iqn")
    assert wandb.run.summary["evaluation/status"] == "completed"
    assert wandb.run.finish_calls == [0]


def test_disabled_logging_is_a_true_noop(identity):
    wandb = FakeWandb(error=AssertionError("init must not run"))
    logger = start_eval_wandb_run(
        settings=WandbEvalSettings(project="", enabled=False),
        identity=identity,
        eval_config={},
        wandb_module=wandb,
    )

    assert not logger.active
    assert logger.log_metrics({"mmlu": {"acc": object()}}) == {}
    assert logger.finish().status == "disabled"
    assert wandb.init_calls == []


def test_initialization_is_fail_soft_without_leaking_exception_text(identity):
    secret = "secret-token-must-not-appear"
    wandb = FakeWandb(error=RuntimeError(secret))

    with pytest.warns(RuntimeWarning) as caught:
        logger = start_eval_wandb_run(
            settings=WandbEvalSettings(project="evals", failure_policy="warn"),
            identity=identity,
            eval_config={},
            wandb_module=wandb,
        )

    assert logger.metadata.status == "failed"
    assert logger.metadata.failure_type == "RuntimeError"
    assert secret not in str(caught[0].message)


def test_required_initialization_raises_a_stable_wrapper(identity):
    with pytest.raises(WandbLoggingError, match="initialization"):
        start_eval_wandb_run(
            settings=WandbEvalSettings(project="evals", failure_policy="raise"),
            identity=identity,
            eval_config={},
            wandb_module=FakeWandb(error=RuntimeError("credentials unavailable")),
        )


def test_metric_logging_can_fail_soft_and_marks_reference_failed(identity):
    class BrokenRun(FakeRun):
        def log(self, values):
            raise ConnectionError("network and credential detail")

    wandb = FakeWandb(run=BrokenRun())
    logger = start_eval_wandb_run(
        settings=WandbEvalSettings(project="evals", failure_policy="warn"),
        identity=identity,
        eval_config={},
        wandb_module=wandb,
    )

    with pytest.warns(RuntimeWarning, match="ConnectionError"):
        logger.log_metrics({"mmlu": {"acc": 0.5}})

    assert logger.metadata.status == "failed"
    assert logger.metadata.failure_type == "ConnectionError"
    assert logger.finish().status == "failed"
    assert wandb.run.finish_calls == [0]


def test_flatten_metrics_rejects_non_scalar_values():
    with pytest.raises(TypeError, match="must be a scalar"):
        flatten_metrics({"mmlu": {"samples": [1, 2, 3]}})


def test_context_manager_marks_failed_evaluations(identity):
    wandb = FakeWandb()

    with pytest.raises(ValueError, match="evaluation failed"):
        with start_eval_wandb_run(
            settings=WandbEvalSettings(project="evals"),
            identity=identity,
            eval_config={},
            wandb_module=wandb,
        ):
            raise ValueError("evaluation failed")

    assert wandb.run.summary["evaluation/status"] == "failed"
    assert wandb.run.finish_calls == [1]
