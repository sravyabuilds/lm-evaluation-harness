"""GPQA task support for pinned local data files."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from lm_eval.api.task import ConfigurableTask


GPQA_DATA_REPOSITORY = "Idavidrein/gpqa"
GPQA_DATA_REVISION = "633f5ee89ab8ad4522a9f850766b73f62147ffdd"
GPQA_DATA_FILES = {
    "gpqa_main": "gpqa_main.csv",
    "gpqa_diamond": "gpqa_diamond.csv",
    "gpqa_extended": "gpqa_extended.csv",
}
GPQA_DATA_SHA256 = {
    "gpqa_main": "acdeeac8f622267f2cd727d7d474202ea08dec80f7d3c3593b3ef8644f19b8e3",
    "gpqa_diamond": "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305",
    "gpqa_extended": "0926ee24949d02ed6748eb75a2611546c34479e30ddc42efd01d6f1681aaa48a",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_gpqa_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Use verified local CSV data when ``LM_EVAL_GPQA_DATA_DIR`` is set."""
    configured = dict(config)
    configured.pop("class", None)
    data_dir = os.environ.get("LM_EVAL_GPQA_DATA_DIR")
    if not data_dir:
        return configured

    dataset_config = configured.get("dataset_name")
    if dataset_config not in GPQA_DATA_FILES:
        raise ValueError(
            f"GPQA config {dataset_config!r} is not an evaluable question set; "
            f"expected one of {sorted(GPQA_DATA_FILES)}"
        )
    csv_path = Path(data_dir).resolve() / GPQA_DATA_FILES[dataset_config]
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Pinned local GPQA file is missing for {dataset_config}: {csv_path}"
        )
    actual_sha256 = _sha256(csv_path)
    expected_sha256 = GPQA_DATA_SHA256[dataset_config]
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Local GPQA file hash mismatch for {dataset_config}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )

    metadata = dict(configured.get("metadata") or {})
    metadata.update(
        {
            "dataset_repository": GPQA_DATA_REPOSITORY,
            "dataset_revision": GPQA_DATA_REVISION,
            "dataset_config": dataset_config,
            "local_data_file": csv_path.name,
            "local_data_sha256": actual_sha256,
        }
    )
    configured.update(
        {
            "dataset_path": "csv",
            "dataset_name": None,
            "dataset_kwargs": {"data_files": {"train": str(csv_path)}},
            "metadata": metadata,
        }
    )
    return configured


class GPQATask(ConfigurableTask):
    """Load GPQA from Hugging Face or an exact verified local mirror."""

    def __init__(self, *args, config=None, **kwargs):
        super().__init__(
            *args,
            config=configure_gpqa_dataset(config or {}),
            **kwargs,
        )
