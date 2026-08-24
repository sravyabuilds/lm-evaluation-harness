import importlib.util
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).parents[1]
    / ".agents"
    / "skills"
    / "run-checkpoint-evals"
    / "scripts"
    / "prepare_harkathon_checkpoint.py"
)
SPEC = importlib.util.spec_from_file_location("prepare_harkathon_checkpoint", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_distributed_checkpoint_identity_is_content_derived(tmp_path):
    checkpoint = tmp_path / "step_100"
    checkpoint.mkdir()
    (checkpoint / ".metadata").write_bytes(b"metadata")
    (checkpoint / "__0_0.distcp").write_bytes(b"weights")

    inspected = MODULE.inspect_checkpoint(checkpoint)

    assert inspected["checkpoint"] == str(checkpoint.resolve())
    assert inspected["distcp_shards"] == 1
    assert inspected["revision"] == (
        f"step_100-{MODULE.sha256(checkpoint / '.metadata')[:16]}"
    )


def test_hf_export_requires_config_tokenizer_and_nonempty_weights(tmp_path):
    export = tmp_path / "eval_hf"
    export.mkdir()
    (export / "config.json").write_text("{}", encoding="utf-8")
    (export / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    weight = export / "model.safetensors"
    weight.write_bytes(b"weights")

    inspected = MODULE.inspect_export(export)

    assert inspected["weight_files"] == ["model.safetensors"]
    assert inspected["weight_bytes"] == len(b"weights")
    assert inspected["weight_sha256"] == {
        "model.safetensors": MODULE.sha256(weight)
    }

    weight.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="Incomplete Hugging Face export"):
        MODULE.inspect_export(export)
