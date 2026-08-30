#!/usr/bin/env python3
"""Resolve and export one Harkathon distributed checkpoint for lm-eval."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


DEFAULT_HARKATHON_ROOT = Path(
    os.environ.get(
        "HARKATHON_ROOT",
        "/mnt/shared/sravya/code/pretraining/Harkathon",
    )
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    checkpoint = path.expanduser().resolve(strict=True)
    if not checkpoint.is_dir():
        raise NotADirectoryError(checkpoint)
    metadata = checkpoint / ".metadata"
    if not metadata.is_file() or metadata.stat().st_size == 0:
        raise FileNotFoundError(
            f"Distributed checkpoint has no non-empty .metadata: {checkpoint}"
        )
    shards = sorted(checkpoint.glob("*.distcp"))
    if not shards or any(shard.stat().st_size == 0 for shard in shards):
        raise FileNotFoundError(
            f"Distributed checkpoint has no complete .distcp shards: {checkpoint}"
        )
    metadata_sha256 = sha256(metadata)
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_name": checkpoint.name,
        "metadata_sha256": metadata_sha256,
        "distcp_shards": len(shards),
        "revision": f"{checkpoint.name}-{metadata_sha256[:16]}",
    }


def inspect_export(path: Path) -> dict[str, Any]:
    export = path.expanduser().resolve(strict=True)
    required = (export / "config.json", export / "tokenizer_config.json")
    missing = [str(path) for path in required if not path.is_file()]
    weights = sorted(export.glob("*.safetensors"))
    if missing or not weights or any(path.stat().st_size == 0 for path in weights):
        raise FileNotFoundError(
            f"Incomplete Hugging Face export {export}; missing={missing}, "
            f"weight_files={len(weights)}"
        )
    return {
        "export": str(export),
        "weight_files": [path.name for path in weights],
        "weight_bytes": sum(path.stat().st_size for path in weights),
        "weight_sha256": {path.name: sha256(path) for path in weights},
    }


def configure_harkathon_imports(source_root: str | Path) -> Path:
    """Put Harkathon's pinned Megatron fork first for this and spawned processes."""

    root = Path(source_root).expanduser().resolve(strict=True)
    megatron_root = root / "third-party" / "Megatron-LM"
    if not megatron_root.is_dir():
        raise FileNotFoundError(
            f"Harkathon's pinned Megatron-LM checkout is missing: {megatron_root}"
        )

    required = [str(megatron_root), str(root)]
    inherited = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    pythonpath = required + [
        entry for entry in inherited if entry and entry not in required
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join(pythonpath)
    for entry in reversed(required):
        while entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)
    return root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--harkathon-root", type=Path, default=DEFAULT_HARKATHON_ROOT)
    parser.add_argument("--ray-address", default="auto")
    parser.add_argument("--record", type=Path)
    return parser.parse_args()


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    checkpoint = inspect_checkpoint(args.checkpoint)
    harkathon_root = args.harkathon_root.expanduser().resolve(strict=True)

    import ray

    def convert(checkpoint_path: str, source_root: str) -> dict[str, Any]:
        configured_root = configure_harkathon_imports(source_root)
        os.chdir(configured_root)
        from harkathon.framework.benchmark.hf_export import ensure_hf_export

        started = time.time()
        export_path = ensure_hf_export(Path(checkpoint_path))
        return {
            **inspect_export(export_path),
            "elapsed_seconds": time.time() - started,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }

    ray.init(address=args.ray_address, log_to_driver=True)
    try:
        remote_convert = ray.remote(num_gpus=1, num_cpus=16, max_calls=1)(convert)
        exported = ray.get(
            remote_convert.remote(checkpoint["checkpoint"], str(harkathon_root))
        )
    finally:
        ray.shutdown()

    status = {
        **checkpoint,
        **exported,
        "harkathon_root": str(harkathon_root),
    }
    if args.record is not None:
        write_json_atomic(args.record, status)
    print(json.dumps(status, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
