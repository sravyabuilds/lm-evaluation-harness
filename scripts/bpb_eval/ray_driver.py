"""Distribute pinned lm-eval shards over the booked B200 Ray cluster."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from lm_eval.tasks import TaskManager
from lm_eval.tasks._index import Kind


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE = Path(__file__).with_name("suite.json")
RESULT_DIRECTORY_MODE = 0o2775
RESULT_FILE_MODE = 0o664
VLLM_PORT_BASE = 20000
VLLM_PORT_STRIDE = 100
VALID_OUTPUT_EXIT_GRACE_SECONDS = 120
PROCESS_GROUP_EXIT_GRACE_SECONDS = 15
WORKER_POLL_SECONDS = 1
RAY_PROPAGATED_ENV_NAMES = (
    "HF_HOME",
    "HF_TOKEN_PATH",
    "LM_EVAL_GPQA_DATA_DIR",
    "LM_EVAL_PYTHON_EXECUTOR",
    "LM_EVAL_MULTIPLE_EXECUTOR",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("smoke", "non_code", "python_code", "multiple", "all"),
        required=True,
    )
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--workers-per-model", type=int, default=8)
    parser.add_argument(
        "--include-family",
        action="append",
        default=[],
        help="Run only this suite family; repeat to select more than one.",
    )
    parser.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="Skip this suite family; repeat to exclude more than one.",
    )
    parser.add_argument(
        "--include-model",
        action="append",
        default=[],
        help="Run only this exact suite model name; repeat to select more than one.",
    )
    parser.add_argument(
        "--model-spec",
        action="append",
        default=[],
        help=(
            "Replace suite models with this JSON object containing name and revision; "
            "repeat to evaluate multiple external checkpoints."
        ),
    )
    parser.add_argument(
        "--shard-prefix",
        help="Unique output/manifest prefix for a split phase run.",
    )
    parser.add_argument("--worker-python", default=sys.executable)
    parser.add_argument("--limit", type=float)
    parser.add_argument("--allow-unsafe", action="store_true")
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--numpy-random-seed", type=int, default=1234)
    parser.add_argument("--torch-random-seed", type=int, default=1234)
    parser.add_argument("--fewshot-random-seed", type=int, default=1234)
    return parser.parse_args()


def resolve_leaves(manager: TaskManager, selector: str) -> list[str]:
    leaves: list[str] = []
    seen: set[str] = set()

    def visit(name: str | dict[str, Any]) -> None:
        if isinstance(name, dict):
            children = name.get("task", [])
            if isinstance(children, str):
                children = [children]
            for child in children:
                visit(child)
            return
        if name in seen:
            return
        seen.add(name)
        entry = manager.task_index[name]
        if entry.kind in {Kind.TASK, Kind.PY_TASK}:
            leaves.append(name)
        elif entry.kind is Kind.GROUP:
            for child in entry.cfg["task"]:
                visit(child)
        elif entry.kind is Kind.TAG:
            for child in sorted(entry.tags):
                visit(child)
        else:
            raise ValueError(f"Unsupported task registry entry: {name} ({entry.kind})")

    visit(selector)
    return leaves


def select_models(
    suite: dict[str, Any],
    include_models: list[str],
    model_specs: list[str] | None = None,
) -> list[dict[str, str]]:
    if model_specs:
        if include_models:
            raise ValueError("--include-model cannot be combined with --model-spec")
        selected_models = [json.loads(spec) for spec in model_specs]
        if any(
            not isinstance(model, dict)
            or set(model) != {"name", "revision"}
            or not all(isinstance(model[key], str) and model[key] for key in model)
            for model in selected_models
        ):
            raise ValueError(
                "Each --model-spec must be a JSON object with non-empty name and "
                "revision strings"
            )
        model_names = [model["name"] for model in selected_models]
        if len(model_names) != len(set(model_names)):
            raise ValueError("--model-spec model names must be unique")
        return selected_models
    selected_models = suite["models"]
    if not include_models:
        return selected_models
    available_models = {model["name"] for model in selected_models}
    unknown_models = set(include_models) - available_models
    if unknown_models:
        raise ValueError(f"Model filter is not in the suite: {sorted(unknown_models)}")
    return [model for model in selected_models if model["name"] in include_models]


def worker_subprocess_env() -> dict[str, str]:
    """Give each Ray worker disjoint vLLM ports and compilation caches."""
    env = dict(os.environ)
    visible_devices = env.get("CUDA_VISIBLE_DEVICES", "").split(",", 1)[0]
    try:
        gpu_index = int(visible_devices)
    except ValueError as error:
        raise RuntimeError(
            "Ray evaluation workers require a numeric CUDA_VISIBLE_DEVICES slot"
        ) from error
    env["VLLM_PORT"] = str(VLLM_PORT_BASE + gpu_index * VLLM_PORT_STRIDE)
    cache_root = Path(tempfile.gettempdir()) / (
        f"lm-eval-vllm-{os.getpid()}-gpu{gpu_index}"
    )
    env["VLLM_CACHE_ROOT"] = str(cache_root)
    return env


def completed_output_is_valid(output: Path) -> bool:
    """Return whether run_eval atomically published its final result payload."""
    try:
        payload = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and all(
        key in payload
        for key in ("results", "configs", "bpb_eval_runtime", "bpb_eval_shard")
    )


def run_worker_command(
    command: list[str],
    *,
    log: Any,
    output: Path,
    env: dict[str, str],
    valid_output_exit_grace_seconds: float = VALID_OUTPUT_EXIT_GRACE_SECONDS,
    process_group_exit_grace_seconds: float = PROCESS_GROUP_EXIT_GRACE_SECONDS,
    poll_seconds: float = WORKER_POLL_SECONDS,
) -> tuple[int, bool]:
    """Run one shard and recover from a post-result vLLM teardown hang.

    ``run_eval.py`` publishes its JSON via an atomic rename at the very end of
    successful evaluation. Some vLLM EngineCore processes can nevertheless
    remain alive during interpreter teardown. Once that final payload has
    validated continuously for the configured grace period, terminate only
    the shard's process group and treat the already-published result as the
    successful outcome.
    """
    process = subprocess.Popen(  # noqa: S603 - fixed interpreter and script
        command,
        text=True,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    valid_since: float | None = None
    while True:
        returncode = process.poll()
        if returncode is not None:
            return returncode, False

        if completed_output_is_valid(output):
            now = time.monotonic()
            valid_since = now if valid_since is None else valid_since
            if now - valid_since >= valid_output_exit_grace_seconds:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=process_group_exit_grace_seconds)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                return 0, True
        else:
            valid_since = None
        time.sleep(poll_seconds)


def leaf_weight(family: dict[str, Any], task: str, leaf_count: int) -> float:
    base = float(family["weight"]) / max(leaf_count, 1)
    if "supergpqa" in task:
        return max(base, 120)
    if task.startswith("bbeh_"):
        return max(base, 4)
    if task.startswith("bbh_"):
        return max(base, 3)
    if task.startswith("mmlu_pro_"):
        return max(base, 5)
    if task.startswith("gpqa_") and ("cot" in task or "generative" in task):
        return max(base, 8)
    if task.startswith("multiple_"):
        return max(base, 10)
    return max(base, 1)


def build_shards(
    suite: dict[str, Any],
    phase: str,
    worker_count: int,
    *,
    include_families: set[str] | None = None,
    exclude_families: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    manager = TaskManager()
    if phase == "smoke":
        families = [
            {
                "name": "arc_easy",
                "selector": "arc_easy",
                "phase": "non_code",
                "compute_bpb": True,
                "weight": 1,
            }
        ]
    else:
        phases = {"non_code", "python_code", "multiple"} if phase == "all" else {phase}
        families = [family for family in suite["families"] if family["phase"] in phases]

    available_families = {family["name"] for family in families}
    include_families = include_families or set()
    exclude_families = exclude_families or set()
    unknown = (include_families | exclude_families) - available_families
    if unknown:
        raise ValueError(
            f"Family filter does not belong to phase {phase!r}: {sorted(unknown)}"
        )
    if include_families:
        families = [family for family in families if family["name"] in include_families]
    if exclude_families:
        families = [
            family for family in families if family["name"] not in exclude_families
        ]

    weighted_tasks: list[tuple[float, str, bool, int | None]] = []
    task_families: dict[str, str] = {}
    for family in families:
        num_fewshot = family.get("num_fewshot")
        if num_fewshot is not None and (
            not isinstance(num_fewshot, int) or num_fewshot < 0
        ):
            raise ValueError(
                f"Family {family['name']!r} num_fewshot must be a non-negative integer"
            )
        original_leaves = resolve_leaves(manager, family["selector"])
        compute_family_bpb = family.get("compute_bpb", True)
        bpb_leaves = (
            resolve_leaves(manager, family.get("bpb_selector", family["selector"]))
            if compute_family_bpb
            else []
        )
        all_leaves = list(dict.fromkeys([*original_leaves, *bpb_leaves]))
        bpb_leaf_set = set(bpb_leaves)
        for leaf in all_leaves:
            previous = task_families.setdefault(leaf, family["name"])
            if previous != family["name"]:
                raise ValueError(
                    f"Task {leaf} belongs to both {previous} and {family['name']}"
                )
            weighted_tasks.append(
                (
                    leaf_weight(family, leaf, len(all_leaves)),
                    leaf,
                    leaf in bpb_leaf_set,
                    num_fewshot,
                )
            )
    if not weighted_tasks:
        raise ValueError("Family filters selected no task leaves")

    # BPB support changes the request graph, so never mix BPB and non-BPB
    # tasks in a shard. Greedy bin packing keeps the long generative leaves
    # spread across the available model replicas.
    tasks_by_mode = {
        compute_bpb: sorted(
            (item for item in weighted_tasks if item[2] is compute_bpb), reverse=True
        )
        for compute_bpb in (True, False)
    }
    active_modes = [mode for mode, tasks in tasks_by_mode.items() if tasks]
    allocations = {mode: 1 for mode in active_modes}
    target_workers = min(worker_count, len(weighted_tasks))
    while sum(allocations.values()) < target_workers:
        candidates = [
            mode
            for mode in active_modes
            if allocations[mode] < len(tasks_by_mode[mode])
        ]
        if not candidates:
            break
        mode = max(
            candidates,
            key=lambda candidate: (
                sum(item[0] for item in tasks_by_mode[candidate])
                / allocations[candidate]
            ),
        )
        allocations[mode] += 1

    shards: list[dict[str, Any]] = []
    for compute_bpb in active_modes:
        tasks = tasks_by_mode[compute_bpb]
        bins = [
            {
                "weight": 0.0,
                "tasks": [],
                "compute_bpb": compute_bpb,
                "num_fewshot_by_task": {},
            }
            for _ in range(allocations[compute_bpb])
        ]
        for weight, task, _, num_fewshot in tasks:
            target = min(bins, key=lambda item: item["weight"])
            target["tasks"].append(task)
            target["weight"] += weight
            if num_fewshot is not None:
                target["num_fewshot_by_task"][task] = num_fewshot
        shards.extend(bins)
    return shards, task_families


def run_shard(
    *,
    model: dict[str, str],
    shard_id: str,
    tasks: list[str],
    num_fewshot_by_task: dict[str, int],
    compute_bpb: bool,
    results_dir: str,
    limit: float | None,
    allow_unsafe: bool,
    python_executable: str,
    model_seed: int,
    random_seed: int,
    numpy_random_seed: int,
    torch_random_seed: int,
    fewshot_random_seed: int,
    data_parallel_size: int = 1,
) -> dict[str, Any]:
    output = Path(results_dir) / model["name"].replace("/", "__") / f"{shard_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.parent.chmod(RESULT_DIRECTORY_MODE)
    command = [
        python_executable,
        str(ROOT / "scripts/bpb_eval/run_eval.py"),
        "--model",
        model["name"],
        "--revision",
        model["revision"],
        "--tasks",
        ",".join(tasks),
        "--num-fewshot-by-task",
        json.dumps(num_fewshot_by_task, sort_keys=True),
        "--output",
        str(output),
        "--model-seed",
        str(model_seed),
        "--random-seed",
        str(random_seed),
        "--numpy-random-seed",
        str(numpy_random_seed),
        "--torch-random-seed",
        str(torch_random_seed),
        "--fewshot-random-seed",
        str(fewshot_random_seed),
    ]
    if compute_bpb:
        command.append("--compute-bpb")
    if allow_unsafe:
        command.append("--confirm-run-unsafe-code")
    if limit is not None:
        command.extend(["--limit", str(limit)])
    if data_parallel_size > 1:
        command.extend(["--data-parallel-size", str(data_parallel_size)])

    log_path = output.with_suffix(".log")
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        returncode, forced_teardown = run_worker_command(
            command,
            log=log,
            output=output,
            env=worker_subprocess_env(),
        )
    log_path.chmod(RESULT_FILE_MODE)
    status = {
        "model": model["name"],
        "shard_id": shard_id,
        "tasks": tasks,
        "num_fewshot_by_task": num_fewshot_by_task,
        "compute_bpb": compute_bpb,
        "data_parallel_size": data_parallel_size,
        "returncode": returncode,
        "forced_teardown_after_valid_output": forced_teardown,
        "elapsed_seconds": time.time() - started,
        "output": str(output),
        "log": str(log_path),
        "seeds": {
            "model": model_seed,
            "python": random_seed,
            "numpy": numpy_random_seed,
            "torch": torch_random_seed,
            "fewshot": fewshot_random_seed,
        },
    }
    if returncode:
        raise RuntimeError(json.dumps(status))
    return status


def main() -> None:
    args = parse_args()
    if args.workers_per_model < 1:
        raise ValueError("--workers-per-model must be positive")
    if args.phase in {"python_code", "multiple", "all"} and not args.allow_unsafe:
        raise ValueError(
            f"Phase {args.phase!r} contains executable-code metrics; pass "
            "--allow-unsafe only inside the documented external sandbox setup"
        )
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    selected_models = select_models(suite, args.include_model, args.model_spec)
    shards, task_families = build_shards(
        suite,
        args.phase,
        args.workers_per_model,
        include_families=set(args.include_family),
        exclude_families=set(args.exclude_family),
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.chmod(RESULT_DIRECTORY_MODE)
    shard_prefix = args.shard_prefix or args.phase
    launch_manifest = {
        "suite": suite,
        "phase": args.phase,
        "limit": args.limit,
        "workers_per_model": args.workers_per_model,
        "include_families": args.include_family,
        "exclude_families": args.exclude_family,
        "selected_models": selected_models,
        "shard_prefix": shard_prefix,
        "task_families": task_families,
        "shards": shards,
        "cache": {
            "model_responses": False,
            "requests": False,
        },
        "seeds": {
            "model": args.model_seed,
            "python": args.random_seed,
            "numpy": args.numpy_random_seed,
            "torch": args.torch_random_seed,
            "fewshot": args.fewshot_random_seed,
        },
    }
    launch_manifest_path = args.results_dir / f"launch-{shard_prefix}.json"
    launch_manifest_path.write_text(
        json.dumps(launch_manifest, indent=2) + "\n", encoding="utf-8"
    )
    launch_manifest_path.chmod(RESULT_FILE_MODE)

    import ray

    propagated_env = {
        name: os.environ[name]
        for name in RAY_PROPAGATED_ENV_NAMES
        if os.environ.get(name)
    }
    ray.init(
        address="auto",
        log_to_driver=True,
        runtime_env={"env_vars": propagated_env} if propagated_env else None,
    )
    remote_run_shard = ray.remote(num_gpus=1, num_cpus=8, max_calls=1)(run_shard)
    refs = []
    for model in selected_models:
        for index, shard in enumerate(shards):
            refs.append(
                remote_run_shard.remote(
                    model=model,
                    shard_id=f"{shard_prefix}-{index:02d}",
                    tasks=shard["tasks"],
                    num_fewshot_by_task=shard["num_fewshot_by_task"],
                    compute_bpb=shard["compute_bpb"],
                    results_dir=str(args.results_dir),
                    limit=args.limit,
                    allow_unsafe=args.allow_unsafe,
                    python_executable=args.worker_python,
                    model_seed=args.model_seed,
                    random_seed=args.random_seed,
                    numpy_random_seed=args.numpy_random_seed,
                    torch_random_seed=args.torch_random_seed,
                    fewshot_random_seed=args.fewshot_random_seed,
                )
            )

    completed_statuses = []
    while refs:
        done, refs = ray.wait(refs, num_returns=1, timeout=30)
        if not done:
            print(f"Waiting for {len(refs)} shard(s)...", flush=True)
            continue
        status = ray.get(done[0])
        completed_statuses.append(status)
        print(json.dumps(status, sort_keys=True), flush=True)

    completed_manifest_path = args.results_dir / f"completed-{shard_prefix}.json"
    completed_manifest_path.write_text(
        json.dumps(completed_statuses, indent=2) + "\n", encoding="utf-8"
    )
    completed_manifest_path.chmod(RESULT_FILE_MODE)


if __name__ == "__main__":
    main()
