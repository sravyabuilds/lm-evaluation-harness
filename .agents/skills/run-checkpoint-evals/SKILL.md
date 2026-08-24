---
name: run-checkpoint-evals
description: Run this repository's pinned lm-eval campaign for user-supplied Hugging Face or Harkathon checkpoints, including every completed checkpoint from explicitly identified W&B runs, on an authorized Ray GPU cluster. Validate and aggregate original task metrics and per-example BPB. Do not use for training or unsandboxed executable-code evaluation.
---

# Run Checkpoint Evals

Evaluate immutable checkpoints with the campaign in `scripts/bpb_eval`, and
return release-quality original metrics and per-example byte-normalized NLL
(BPB). The runtime is this repository's `lm_eval` implementation; OLMES is only
the source provenance for migrated task definitions and BPB behavior, never the
evaluation runner. Read `scripts/bpb_eval/README.md` and
`scripts/bpb_eval/suite.json` before launching because they define the current
tasks, shots, metrics, pins, seeds, and sandbox exclusions.

Run release campaigns from a clean checkout of this repository's `main` branch.
Record `git rev-parse HEAD` with the results. Do not switch branches, pull,
commit, push, or publish merely to satisfy this requirement; those mutations
still need user authorization.

## Authority and scope

- Launch only on cluster capacity the user has authorized. Do not interfere
  with unrelated Ray jobs or cluster resources.
- Treat a moving `latest` pointer as discovery only: resolve it once, report and
  pin the exact complete step, and never chase it during the campaign.
- Run `non_code` by default. Do not run `python_code`, `multiple`, or `all`
  unless the user has explicitly requested executable-code metrics and the
  external sandbox documented in `lm_eval/tasks/CODE_EXECUTION.md` is ready.
- Do not update a spreadsheet, commit, push, or publish results unless the user
  also requests that mutation.

## Select the campaign mode

- For one checkpoint or a run's current latest checkpoint, follow the workflow
  below once.
- When the user requests every checkpoint from one or more W&B runs, read
  [references/wandb-checkpoint-campaigns.md](references/wandb-checkpoint-campaigns.md)
  and apply this workflow independently to every complete, content-pinned
  checkpoint. A W&B group or workspace URL is discovery context, not permission
  to evaluate unrelated runs in the group.

## Prepare the checkpoint

1. Resolve the supplied checkpoint to an exact canonical path. If it is a
   symlink, record both the requested path and resolved step.
2. Classify the format:
   - A Hugging Face export must contain `config.json`, tokenizer configuration,
     and one or more `*.safetensors` files.
   - A Harkathon distributed checkpoint contains `.metadata` and `*.distcp`.
     Read [references/harkathon-checkpoints.md](references/harkathon-checkpoints.md)
     and use the bundled preparation script.
3. Give the checkpoint a stable revision label. Prefer the preparation script's
   `<step>-<metadata-sha256-prefix>` label. For another local HF export, record a
   content hash and use a non-empty content-derived label. Use an immutable Hub
   commit for Hub models.
4. Keep the exact export path and revision together as one `MODEL_SPEC` JSON
   object. Use the identical object for launch and aggregation.

## Preflight

- Confirm the repository and checkpoint/export paths are visible at the same
  shared paths on the Ray head and workers.
- Check `ray status` before launch. Account for occupied GPUs and do not kill
  jobs you did not start.
- Make GPQA available either through an accepted mounted HF token or the pinned
  local mirror in `LM_EVAL_GPQA_DATA_DIR`. Never print a token.
- Use a unique results directory and shard prefix. Never reuse a directory from
  another checkpoint or seed campaign.
- Require a clean Git tree for a release run. Result validation intentionally
  rejects a dirty source tree; commit intended harness changes before spending
  the full evaluation budget.
- Run a small smoke slice when the checkpoint format, model architecture, or
  harness/runtime changed. A previously validated export using the unchanged
  campaign may proceed directly to the full phase.

## Launch

Run from the shared repository path on the Ray head. For one model, set
`--workers-per-model` to the number of GPUs the user allocated; each worker uses
one GPU for throughput.

```bash
MODEL_SPEC='{"name":"/mnt/shared/models/step_100/eval_hf","revision":"step_100-0123456789abcdef"}'
RESULTS_DIR=/mnt/shared/results/step-100-non-code-YYYYMMDDTHHMMSSZ
PREFIX=step-100-non-code-YYYYMMDDTHHMMSSZ

scripts/bpb_eval/run_ray.sh non_code "${RESULTS_DIR}" \
  --workers-per-model 16 \
  --model-spec "${MODEL_SPEC}" \
  --shard-prefix "${PREFIX}"
```

Do not add cache flags: this campaign disables both model-response and request
caches. Preserve the default seeds unless the user requests another campaign:
model/Python `0`, NumPy/Torch/few-shot `1234`.

## Monitor and finish

- Keep the owning launch process attached or otherwise recoverable. Report
  completed shard counts and scan owned logs for tracebacks, CUDA OOMs, and
  task failures.
- Expect most shards to finish before SuperGPQA. Its 26,529-prompt shard can be
  the long pole; a low early percentage is not itself a failure.
- Count atomic shard JSONs, not Ray shutdown messages. Some completed vLLM
  workers may linger after writing valid JSON.
- Do not interrupt the driver until every expected shard JSON exists and the
  release exporter below passes. After validation, stop only lingering processes
  from this launch and confirm the allocated GPUs return to idle.

## Validate and aggregate

Pass the same `MODEL_SPEC` used at launch. Without `--allow-incomplete`, this
checks exact model/tokenizer revisions, source identity, pinned runtime versions,
full sample counts, task uniqueness/completeness, and dataset/source revisions
before writing outputs.

```bash
python scripts/bpb_eval/merge_results.py \
  --results-dir "${RESULTS_DIR}" \
  --output "${RESULTS_DIR}/checkpoint-evals.xlsx" \
  --model-spec "${MODEL_SPEC}"
```

Report the exact checkpoint, revision, shards/tasks validated, seeds, cache
state, original metric and BPB per requested family, output paths, GPU release,
and any excluded or blocked phase. Clearly state if `latest` advanced after the
pinned step was selected.
