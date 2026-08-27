import json
import signal
import stat
import sys
import tempfile
from pathlib import Path

import pytest

from scripts.bpb_eval import run_eval
from scripts.bpb_eval.merge_results import build_summary
from scripts.bpb_eval.ray_driver import (
    RAY_PROPAGATED_ENV_NAMES,
    VLLM_PORT_BASE,
    VLLM_PORT_STRIDE,
    build_shards,
    run_worker_command,
    select_models,
    worker_subprocess_env,
)
from scripts.bpb_eval.run_eval import ROOT, _git, _source_snapshot_sha256


SUITE_PATH = Path(__file__).parents[1] / "scripts" / "bpb_eval" / "suite.json"
CAMPAIGN_PATH = SUITE_PATH.parent


def load_suite():
    return json.loads(SUITE_PATH.read_text(encoding="utf-8"))


def test_campaign_installs_and_preflights_pinned_runtime_dependencies():
    constraints = (CAMPAIGN_PATH / "constraints.txt").read_text(encoding="utf-8")
    runner = (CAMPAIGN_PATH / "run_ray.sh").read_text(encoding="utf-8")
    bootstrap = (CAMPAIGN_PATH / "bootstrap_worker_venv.py").read_text(encoding="utf-8")

    assert "accelerate==1.14.0" in constraints
    assert "antlr4-python3-runtime==4.11.0" in constraints
    assert "math-verify==0.9.0" in constraints
    assert "sympy==1.14.0" in constraints
    assert "accelerate==1.14.0" in runner
    assert "accelerate==1.14.0" in bootstrap
    assert "[vllm,math]" in runner
    assert "[vllm,math]" in bootstrap
    assert "import accelerate" in bootstrap
    assert "import antlr4" in bootstrap


def test_runtime_provenance_is_independent_of_worker_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert _git(["rev-parse", "--show-toplevel"]) == str(ROOT)
    assert len(_source_snapshot_sha256()) == 64


def test_runner_forwards_seed_overrides_without_eval_caches(tmp_path, monkeypatch):
    captured = {}

    def fake_simple_evaluate(**kwargs):
        captured.update(kwargs)
        return {"config": {}, "configs": {"arc_easy": {"num_fewshot": 4}}}

    output = tmp_path / "result.json"
    monkeypatch.setattr(run_eval, "simple_evaluate", fake_simple_evaluate)
    monkeypatch.setattr(
        run_eval,
        "load_task_objects",
        lambda task_names, num_fewshot_by_task, model_metadata: (
            "task-manager",
            ["configured-arc-easy"],
        ),
    )
    monkeypatch.setattr(run_eval, "runtime_manifest", dict)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_eval.py",
            "--model",
            "model",
            "--revision",
            "revision",
            "--tasks",
            "arc_easy",
            "--num-fewshot-by-task",
            '{"arc_easy": 4}',
            "--output",
            str(output),
            "--model-seed",
            "1",
            "--random-seed",
            "1",
            "--numpy-random-seed",
            "5678",
            "--torch-random-seed",
            "5678",
            "--fewshot-random-seed",
            "5678",
        ],
    )

    run_eval.main()

    assert captured["model_args"]["seed"] == 1
    assert captured["random_seed"] == 1
    assert captured["numpy_random_seed"] == 5678
    assert captured["torch_random_seed"] == 5678
    assert captured["fewshot_random_seed"] == 5678
    assert captured["tasks"] == ["configured-arc-easy"]
    assert captured["task_manager"] == "task-manager"
    assert captured["use_cache"] is None
    assert captured["cache_requests"] is False
    assert captured["rewrite_requests_cache"] is False
    assert captured["delete_requests_cache"] is False
    shard = json.loads(output.read_text(encoding="utf-8"))["bpb_eval_shard"]
    assert stat.S_IMODE(output.stat().st_mode) == 0o664
    assert shard["cache"] == {"model_responses": False, "requests": False}
    assert shard["num_fewshot_by_task"] == {"arc_easy": 4}
    assert shard["seeds"] == {
        "model": 1,
        "python": 1,
        "numpy": 5678,
        "torch": 5678,
        "fewshot": 5678,
    }


def test_suite_has_requested_23_families_plus_basic_skills():
    suite = load_suite()
    family_names = {family["name"] for family in suite["families"]}

    assert suite["suite_id"] == "lm-eval-bpb-23-plus-basic-skills-v7"
    assert len(family_names) == 24
    assert "basic_skills" in family_names
    assert {"boolq", "mmlu_redux"}.issubset(family_names)
    assert suite["excluded"] == ["mrcr", "ruler"]
    assert not family_names.intersection(suite["excluded"])
    assert {model["name"] for model in suite["models"]} == {
        "Qwen/Qwen3.5-0.8B-Base",
        "Qwen/Qwen3.5-2B-Base",
    }


def test_suite_has_requested_fewshot_policy_and_source_selectors():
    families = {family["name"]: family for family in load_suite()["families"]}

    assert {
        name: families[name]["num_fewshot"]
        for name in ("mmlu", "mmlu_pro", "bbh", "bbeh", "gpqa", "gsm8k", "math")
    } == {
        "mmlu": 5,
        "mmlu_pro": 5,
        "bbh": 3,
        "bbeh": 0,
        "gpqa": 5,
        "gsm8k": 4,
        "math": 4,
    }
    assert families["gpqa"]["selector"] == "gpqa_main_n_shot"
    assert families["gpqa"]["aggregation"] == "single"
    assert families["supergpqa"]["selector"] == "supergpqa_five_shot"
    assert families["supergpqa"]["fixed_num_fewshot"] == 5
    assert "num_fewshot" not in families["supergpqa"]
    assert families["boolq"] == {
        "name": "boolq",
        "selector": "boolq",
        "phase": "non_code",
        "primary_metrics": ["acc"],
        "aggregation": "single",
        "weight": 1,
    }
    assert families["mmlu_redux"] == {
        "name": "mmlu_redux",
        "selector": "mmlu_redux_generative",
        "phase": "non_code",
        "num_fewshot": 5,
        "primary_metrics": ["exact_match"],
        "primary_filter": "default",
        "aggregation": "micro",
        "weight": 57,
    }
    assert load_suite()["dataset_revisions"]["fxmarty/mmlu-redux-2.0-ok"] == (
        "8dd06e599d20d57e83b590d497c95869a2d18781"
    )


def test_non_code_shards_resolve_to_unique_leaf_tasks():
    shards, family_by_task = build_shards(load_suite(), "non_code", 8)
    tasks = [task for shard in shards for task in shard["tasks"]]
    bpb_mode = {
        task: shard["compute_bpb"] for shard in shards for task in shard["tasks"]
    }

    assert len(shards) == 8
    assert len(tasks) == len(set(tasks)) == len(family_by_task)
    assert {shard["compute_bpb"] for shard in shards} == {True, False}
    assert bpb_mode["basic_skills_arithmetic_rc"] is True
    assert bpb_mode["basic_skills_arithmetic_mc"] is False
    assert bpb_mode["mmlu_abstract_algebra"] is False
    assert bpb_mode["mmlu_abstract_algebra_continuation"] is True
    assert bpb_mode["boolq"] is True
    assert bpb_mode["mmlu_redux_abstract_algebra_generative"] is True
    num_fewshot = {
        task: count
        for shard in shards
        for task, count in shard["num_fewshot_by_task"].items()
    }
    assert num_fewshot["mmlu_abstract_algebra"] == 5
    assert num_fewshot["mmlu_abstract_algebra_continuation"] == 5
    assert num_fewshot["mmlu_redux_abstract_algebra_generative"] == 5
    assert num_fewshot["gsm8k"] == 4
    assert num_fewshot["gpqa_main_n_shot"] == 5
    assert "gpqa_diamond_n_shot" not in tasks
    assert "gpqa_extended_n_shot" not in tasks
    assert "supergpqa_five_shot" not in num_fewshot
    assert not any("ruler" in task or "mrcr" in task for task in tasks)


def test_boolq_and_mmlu_redux_summary_reports_original_metric_and_bpb():
    families = {
        family["name"]: family
        for family in load_suite()["families"]
        if family["name"] in {"boolq", "mmlu_redux"}
    }
    suite = {
        "models": [{"name": "model"}],
        "families": [families["boolq"], families["mmlu_redux"]],
    }
    _, family_by_task = build_shards(suite, "non_code", 2)
    rows = []
    for task, family_name in family_by_task.items():
        original_metric = "acc" if family_name == "boolq" else "exact_match"
        original_filter = "none" if family_name == "boolq" else "default"
        for metric, filter_name, value in (
            (original_metric, original_filter, 0.5),
            ("bpb", "none", 1.5),
        ):
            rows.append(
                {
                    "Model": "model",
                    "Family": family_name,
                    "Task": task,
                    "Metric": metric,
                    "Filter": filter_name,
                    "Value": value,
                    "Samples": 1,
                }
            )

    summaries = {row["Family"]: row for row in build_summary(rows, suite)}

    assert summaries["boolq"]["Original Metric"] == "acc"
    assert summaries["mmlu_redux"]["Original Metric"] == "exact_match"
    for summary in summaries.values():
        assert summary["Original Value"] == 0.5
        assert summary["BPB"] == 1.5
        assert summary["Status / Notes"] == "Complete"


def test_phase_can_split_gated_family_without_changing_the_suite():
    _, public_families = build_shards(
        load_suite(), "non_code", 8, exclude_families={"gpqa"}
    )
    gpqa_shards, gpqa_families = build_shards(
        load_suite(), "non_code", 8, include_families={"gpqa"}
    )

    assert set(gpqa_families.values()) == {"gpqa"}
    assert set(gpqa_families) == {"gpqa_main_n_shot"}
    assert "gpqa" not in set(public_families.values())
    assert set(public_families).isdisjoint(gpqa_families)
    assert len(gpqa_shards) == 1


def test_family_filter_rejects_names_outside_the_phase():
    with pytest.raises(ValueError, match="does not belong to phase"):
        build_shards(load_suite(), "non_code", 8, include_families={"humaneval"})


def test_model_filter_selects_exact_suite_model_and_rejects_unknown():
    suite = load_suite()
    model_name = suite["models"][1]["name"]

    assert select_models(suite, [model_name]) == [suite["models"][1]]
    with pytest.raises(ValueError, match="Model filter is not in the suite"):
        select_models(suite, ["not-a-suite-model"])


def test_external_model_specs_replace_suite_models():
    suite = load_suite()
    specs = [
        json.dumps({"name": "/models/one", "revision": "step_100"}),
        json.dumps({"name": "/models/two", "revision": "step_100"}),
    ]

    assert select_models(suite, [], specs) == [
        {"name": "/models/one", "revision": "step_100"},
        {"name": "/models/two", "revision": "step_100"},
    ]
    with pytest.raises(ValueError, match="cannot be combined"):
        select_models(suite, [suite["models"][0]["name"]], specs)


def test_worker_subprocess_env_assigns_disjoint_vllm_port_range(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setenv("VLLM_PORT", "9999")
    monkeypatch.setenv("VLLM_CACHE_ROOT", "/shared/vllm-cache")
    monkeypatch.setattr("scripts.bpb_eval.ray_driver.os.getpid", lambda: 4321)

    env = worker_subprocess_env()

    assert env["VLLM_PORT"] == str(VLLM_PORT_BASE + 7 * VLLM_PORT_STRIDE)
    assert env["VLLM_CACHE_ROOT"] == str(
        Path(tempfile.gettempdir()) / "lm-eval-vllm-4321-gpu7"
    )


def test_worker_command_terminates_only_after_final_output_validates(
    tmp_path, monkeypatch
):
    output = tmp_path / "result.json"
    output.write_text(
        json.dumps(
            {
                "results": {"task": {"acc,none": 0.5}},
                "configs": {"task": {}},
                "bpb_eval_runtime": {},
                "bpb_eval_shard": {},
            }
        ),
        encoding="utf-8",
    )
    calls = {}

    class FakeProcess:
        pid = 4321

        def poll(self):
            return None

        def wait(self, timeout=None):
            calls["wait_timeout"] = timeout
            return -signal.SIGTERM

    def fake_popen(command, **kwargs):
        calls["command"] = command
        calls["popen_kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr("scripts.bpb_eval.ray_driver.subprocess.Popen", fake_popen)
    monkeypatch.setattr(
        "scripts.bpb_eval.ray_driver.os.killpg",
        lambda pid, sig: calls.setdefault("killpg", (pid, sig)),
    )

    returncode, forced_teardown = run_worker_command(
        ["python", "run_eval.py"],
        log=None,
        output=output,
        env={},
        valid_output_exit_grace_seconds=0,
        process_group_exit_grace_seconds=3,
        poll_seconds=0,
    )

    assert returncode == 0
    assert forced_teardown is True
    assert calls["killpg"] == (4321, signal.SIGTERM)
    assert calls["wait_timeout"] == 3
    assert calls["popen_kwargs"]["start_new_session"] is True


def test_ray_propagates_the_local_gpqa_data_path():
    assert "LM_EVAL_GPQA_DATA_DIR" in RAY_PROPAGATED_ENV_NAMES


def test_all_phase_never_allocates_more_than_requested_workers():
    shards, _ = build_shards(load_suite(), "all", 8)

    assert len(shards) <= 8
    assert {shard["compute_bpb"] for shard in shards} == {True, False}


def test_basic_skills_summary_uses_mc_original_and_rc_bpb():
    family = next(
        family
        for family in load_suite()["families"]
        if family["name"] == "basic_skills"
    )
    suite = {"models": [{"name": "model"}], "families": [family]}
    rows = []
    for task, acc_per_token, acc in (
        ("basic_skills_arithmetic_rc", 0.25, 0.9),
        ("basic_skills_arithmetic_mc", 0.8, 0.5),
    ):
        metrics = [("acc_per_token", acc_per_token), ("acc", acc)]
        metrics.append(("bpb", 1.5 if task.endswith("_rc") else 999.0))
        for metric, value in metrics:
            rows.append(
                {
                    "Model": "model",
                    "Family": "basic_skills",
                    "Task": task,
                    "Metric": metric,
                    "Filter": "none",
                    "Value": value,
                    "Samples": 1,
                }
            )

    summary = build_summary(rows, suite)[0]

    assert summary["Original Metric"] == "acc_per_token"
    assert summary["Original Value"] == pytest.approx(0.8)
    assert summary["BPB"] == pytest.approx(1.5)


def test_summary_uses_sample_weighted_bpb_and_bbeh_adjusted_harmonic():
    suite = {
        "models": [{"name": "model"}],
        "families": [
            {
                "name": "bbeh",
                "selector": "bbeh",
                "primary_metrics": ["bbeh_acc"],
                "aggregation": "bbeh_adjusted_harmonic",
            }
        ],
    }
    rows = []
    for task, acc, task_bpb, samples in (
        ("bbeh_boardgame_qa", 0.0, 1.0, 1),
        ("bbeh_boolean_expressions", 0.5, 3.0, 2),
    ):
        for metric, value in (
            ("bbeh_acc", acc),
            ("bpb", task_bpb),
        ):
            rows.append(
                {
                    "Model": "model",
                    "Family": "bbeh",
                    "Task": task,
                    "Metric": metric,
                    "Filter": "none",
                    "Value": value,
                    "Samples": samples,
                }
            )

    summary = build_summary(rows, suite)[0]

    assert summary["Original Value"] == pytest.approx(2 / (100 + 1 / 0.51))
    assert summary["BPB"] == pytest.approx((1 * 1 + 3 * 2) / 3)


def test_per_variant_families_are_reported_without_overlap_aggregation():
    family = dict(
        next(family for family in load_suite()["families"] if family["name"] == "gpqa")
    )
    family["aggregation"] = "per_variant"
    suite = {"models": [{"name": "model"}], "families": [family]}
    rows = []
    for task, acc, bpb in (
        ("gpqa_main_n_shot", 0.4, 1.4),
        ("gpqa_diamond_n_shot", 0.5, 1.2),
        ("gpqa_extended_n_shot", 0.3, 1.6),
    ):
        rows.extend(
            [
                {
                    "Model": "model",
                    "Family": "gpqa",
                    "Task": task,
                    "Metric": "acc",
                    "Filter": "none",
                    "Value": acc,
                    "Samples": 1,
                },
                {
                    "Model": "model",
                    "Family": "gpqa",
                    "Task": task,
                    "Metric": "bpb",
                    "Filter": "none",
                    "Value": bpb,
                    "Samples": 1,
                },
            ]
        )

    summary = build_summary(rows, suite)[0]

    assert summary["Original Value"] is None
    assert summary["BPB"] is None
    assert summary["Status / Notes"] == (
        "Complete; See Task Metrics for source GPQA variants"
    )


def test_summary_honors_the_family_primary_filter():
    suite = {
        "models": [{"name": "model"}],
        "families": [
            {
                "name": "gsm8k",
                "selector": "gsm8k",
                "primary_metrics": ["exact_match"],
                "primary_filter": "strict-match",
                "aggregation": "single",
            }
        ],
    }
    rows = [
        {
            "Model": "model",
            "Family": "gsm8k",
            "Task": "gsm8k",
            "Metric": "exact_match",
            "Filter": filter_name,
            "Value": value,
            "Samples": 10,
        }
        for filter_name, value in (
            ("flexible-extract", 0.8),
            ("strict-match", 0.5),
        )
    ]

    summary = build_summary(rows, suite)[0]

    assert summary["Original Value"] == 0.5


def test_multipl_e_summary_marks_bpb_unavailable():
    suite = {
        "models": [{"name": "model"}],
        "families": [
            {
                "name": "multiple",
                "selector": "multiple_pass_at_1",
                "primary_metrics": ["pass@1"],
                "aggregation": "micro",
                "compute_bpb": False,
                "bpb_status": "N/A: no canonical translated completions",
            }
        ],
    }
    rows = [
        {
            "Model": "model",
            "Family": "multiple",
            "Task": "multiple_humaneval_cpp",
            "Metric": "pass@1",
            "Filter": "create_test",
            "Value": 0.25,
            "Samples": 10,
        }
    ]

    summary = build_summary(rows, suite)[0]

    assert summary["Original Value"] == 0.25
    assert summary["BPB"] is None
    assert summary["Status / Notes"].startswith("N/A")
