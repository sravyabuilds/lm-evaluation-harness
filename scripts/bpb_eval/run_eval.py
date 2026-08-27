"""Run one model/task shard and write an atomic lm-eval result JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any

from lm_eval import simple_evaluate
from lm_eval.tasks import TaskManager
from lm_eval.utils import handle_non_serializable


ROOT = Path(__file__).resolve().parents[2]
RESULT_FILE_MODE = 0o664
PINNED_PACKAGES = (
    "lm_eval",
    "transformers",
    "torch",
    "datasets",
    "accelerate",
    "antlr4-python3-runtime",
    "math-verify",
    "sympy",
    "tokenizers",
    "vllm",
    "ray",
    "numpy",
    "setuptools",
)
GIT = shutil.which("git")


def load_task_objects(
    task_names: list[str],
    num_fewshot_by_task: dict[str, int],
    model_metadata: dict[str, Any],
) -> tuple[TaskManager, list[Any]]:
    """Load registered task configs before applying per-leaf shot overrides."""
    task_manager = TaskManager(metadata=model_metadata)
    loaded = task_manager.load(task_names)
    task_objects = []
    for task_name in task_names:
        task = loaded["tasks"][task_name]
        if task_name in num_fewshot_by_task:
            task.set_config("num_fewshot", num_fewshot_by_task[task_name])
        task_objects.append(task)
    return task_manager, task_objects


def _load_hf_token() -> None:
    """Load a mounted token without printing it or copying it to results."""
    if os.environ.get("HF_TOKEN"):
        return
    token_path = os.environ.get("HF_TOKEN_PATH")
    if token_path and Path(token_path).is_file():
        os.environ["HF_TOKEN"] = Path(token_path).read_text(encoding="utf-8").strip()


def _git(args: list[str]) -> str | None:
    if GIT is None:
        return None
    try:
        return subprocess.check_output(  # noqa: S603 - fixed git executable
            [GIT, "-c", f"safe.directory={ROOT}", *args],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_snapshot_sha256() -> str | None:
    if GIT is None:
        return None
    try:
        output = subprocess.check_output(  # noqa: S603 - fixed git executable
            [
                GIT,
                "-c",
                f"safe.directory={ROOT}",
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ],
            cwd=ROOT,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    digest = hashlib.sha256()
    for raw_path in sorted(path for path in output.split(b"\0") if path):
        path = Path(os.fsdecode(raw_path))
        if not path.is_file():
            continue
        digest.update(raw_path)
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def runtime_manifest() -> dict:
    versions = {}
    for package in PINNED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "git_commit": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
        "source_snapshot_sha256": _source_snapshot_sha256(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "vllm_port": os.environ.get("VLLM_PORT"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument(
        "--num-fewshot-by-task",
        default="{}",
        help="JSON object mapping task leaves to campaign-specific shot counts.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compute-bpb", action="store_true")
    parser.add_argument("--confirm-run-unsafe-code", action="store_true")
    parser.add_argument("--limit", type=float)
    parser.add_argument("--batch-size", default="auto")
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--bootstrap-iters", type=int, default=0)
    parser.add_argument("--data-parallel-size", type=int, default=1)
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--numpy-random-seed", type=int, default=1234)
    parser.add_argument("--torch-random-seed", type=int, default=1234)
    parser.add_argument("--fewshot-random-seed", type=int, default=1234)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _load_hf_token()
    task_names = [task for task in args.tasks.split(",") if task]
    num_fewshot_by_task = json.loads(args.num_fewshot_by_task)
    if not isinstance(num_fewshot_by_task, dict):
        raise TypeError("--num-fewshot-by-task must decode to a JSON object")
    unknown_tasks = set(num_fewshot_by_task) - set(task_names)
    if unknown_tasks:
        raise ValueError(
            f"Few-shot overrides are not in this shard: {sorted(unknown_tasks)}"
        )
    for task, num_fewshot in num_fewshot_by_task.items():
        if not isinstance(num_fewshot, int) or num_fewshot < 0:
            raise ValueError(
                f"Few-shot override for {task!r} must be a non-negative integer"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model_args = {
        "pretrained": args.model,
        "revision": args.revision,
        "tokenizer_revision": args.revision,
        "dtype": "bfloat16",
        "trust_remote_code": False,
        "gpu_memory_utilization": 0.75,
        "max_model_len": args.max_model_len,
        "max_num_seqs": 256,
        # The cluster image's CUDA headers cannot build FlashInfer's TRT-LLM
        # decode JIT, while FlashAttention v4 on sm100 rejects Qwen3.5's
        # head_dim=256 sequence-used tensors. Triton's backend supports this
        # exact text-only BF16 configuration without either JIT path.
        "attention_backend": "TRITON_ATTN",
        # Qwen3.5 base checkpoints share a multimodal architecture, but this
        # campaign is text-only. Avoid loading/profiling the unused vision
        # tower while preserving the exact language-model weights/tokenizer.
        "language_model_only": True,
        "seed": args.model_seed,
        "data_parallel_size": args.data_parallel_size,
    }
    task_manager, task_objects = load_task_objects(
        task_names,
        num_fewshot_by_task,
        model_args,
    )
    results = simple_evaluate(
        model="vllm",
        model_args=model_args,
        tasks=task_objects,
        task_manager=task_manager,
        batch_size=args.batch_size,
        limit=args.limit,
        bootstrap_iters=args.bootstrap_iters,
        compute_bpb=args.compute_bpb,
        confirm_run_unsafe_code=args.confirm_run_unsafe_code,
        use_cache=None,
        cache_requests=False,
        rewrite_requests_cache=False,
        delete_requests_cache=False,
        random_seed=args.random_seed,
        numpy_random_seed=args.numpy_random_seed,
        torch_random_seed=args.torch_random_seed,
        fewshot_random_seed=args.fewshot_random_seed,
        log_samples=False,
    )
    if results is None:
        raise RuntimeError("lm-eval returned no rank-zero results")
    result_configs = results.get("configs", {})
    for task, expected in num_fewshot_by_task.items():
        actual = result_configs.get(task, {}).get("num_fewshot")
        if actual != expected:
            raise RuntimeError(
                f"Task {task!r} ran with num_fewshot={actual!r}; expected {expected}"
            )
    results["bpb_eval_runtime"] = runtime_manifest()
    results["bpb_eval_shard"] = {
        "tasks": task_names,
        "num_fewshot_by_task": num_fewshot_by_task,
        "compute_bpb": args.compute_bpb,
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
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=args.output.parent, delete=False
    ) as handle:
        json.dump(
            results,
            handle,
            indent=2,
            ensure_ascii=False,
            default=handle_non_serializable,
        )
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(args.output)
    args.output.chmod(RESULT_FILE_MODE)


if __name__ == "__main__":
    main()
