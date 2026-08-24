# Harkathon distributed checkpoints

Read this only when the supplied checkpoint contains `.metadata` and
`*.distcp` instead of Hugging Face `*.safetensors`.

## Resolve and inspect

Resolve a `latest` symlink once. A usable step is a directory with a non-empty
`.metadata` file and at least one non-empty `*.distcp` shard. Record the
metadata SHA-256; it identifies the distributed checkpoint used by the export.

The training mount commonly appears as `/data/sravya/...` on the host and
`/mnt/shared/sravya/...` inside the KubeRay pods. Translate only that mount
prefix and verify both paths resolve to the same step.

## Export on the Ray cluster

The bundled script calls Harkathon's maintained `ensure_hf_export` helper in a
one-GPU Ray task, validates the resulting HF files, hashes the output weights,
and returns a stable revision label.

```bash
python .agents/skills/run-checkpoint-evals/scripts/prepare_harkathon_checkpoint.py \
  /mnt/shared/sravya/path/to/checkpoints/step_100 \
  --harkathon-root /mnt/shared/sravya/code/pretraining/Harkathon \
  --record /mnt/shared/sravya/results/step_100-conversion.json
```

Run this from the Ray head with the cluster's Python environment. The command
connects to the existing Ray cluster; it does not create or book nodes. Its JSON
output supplies `export` and `revision` for the campaign `MODEL_SPEC`.

Fail rather than evaluating when the distributed checkpoint is incomplete, the
export lacks config/tokenizer/weights, or its output hashes cannot be recorded.
Do not point lm-eval directly at `.distcp` files.
