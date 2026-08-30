# Running Checkpoint Evaluations with Codex

This repository includes the `run-checkpoint-evals` Codex skill for planning,
running, resuming, plotting, and publishing model-local checkpoint evaluations.
The skill uses the checked-in workflow under `scripts/bpb_eval`; it must not
replace evaluation, aggregation, or plotting steps with ad hoc scripts or
notebooks.

## Invoke the skill

Start a Codex request with `$run-checkpoint-evals`, followed by the exact run,
checkpoint policy, cluster, capacity, and publication requirements.

For a new evaluation campaign:

```text
$run-checkpoint-evals Evaluate this W&B run: <run URL>

Use the evals Ray cluster and up to 64 GPUs.
Evaluate every 40K checkpoint plus the latest checkpoint when it is not a
multiple of 40K. Use the checked-in workflow only. Generate step- and
token-axis plots and update the intermediate W&B artifacts and report as
results arrive.
```

For existing model-local results without launching evaluations:

```text
$run-checkpoint-evals Use the selected results already stored in these model
folders:

- /path/to/fineweb
- /path/to/dolma-parent
- /path/to/dolma-resumed

Regenerate step- and token-axis plots, domain averages, W&B artifacts, and the
editable comparison report. Do not launch new evaluations.
```

## Parent and resumed runs

Tell the skill whether the resumed trainer preserved or restarted its step and
token counters. If counters restarted, provide the parent endpoint so the
checked-in workflow can calculate explicit offsets. For example:

```text
$run-checkpoint-evals Evaluate and plot these as one continuous training
lineage:

Parent model folder: /path/to/parent
Resumed model folder: /path/to/resumed

The resumed run restarted its step counter at zero. The parent ends at step
240000 and 62,914,560,000 tokens. Evaluate every 40K checkpoint plus the
latest. Update intermediate plots, artifacts, and the existing W&B report by
default.
```

The generated series manifest orders parent segments before resumed segments.
It records source folders, source steps, offsets, summary hashes, and checkpoint
identities. A conflicting metric or checkpoint revision at the resume seam is
an error rather than an implicit choice between runs.

## Intermediate results are the default

After selected results change, the skill runs the checked-in intermediate
refresh workflow. Each refresh creates immutable local step- and token-axis
plot snapshots, versions changed W&B result artifacts, versions the comparison
artifact, and creates or updates one editable W&B report. Unchanged model
result artifacts are reused.

Incomplete benchmark curves may appear in intermediate plots. A domain-average
point is omitted until every configured domain member is available, and result
artifacts include only complete checkpoints. Refresh receipts record incomplete
coverage.

Use these explicit requests to change the default:

- Say `do not generate an intermediate report` to publish artifacts without
  creating or updating the editable report.
- Say `local plots only` to generate local plots and receipts without publishing
  to W&B.
- Say `do not launch new evaluations` when refreshing results already present
  in model folders.

## Direct refresh command

Agents should normally invoke the skill rather than assemble commands manually.
For a reproducible operator-run refresh, start from
`.agents/skills/run-checkpoint-evals/references/refresh-config.example.json`,
run a dry plan, and then publish:

```bash
"${LM_EVAL_PLOT_PYTHON}" \
  .agents/skills/run-checkpoint-evals/scripts/refresh_intermediate_outputs.py \
  --config /path/to/refresh-config.json \
  --dry-run

"${LM_EVAL_PLOT_PYTHON}" \
  .agents/skills/run-checkpoint-evals/scripts/refresh_intermediate_outputs.py \
  --config /path/to/refresh-config.json \
  --publish-python "${WANDB_EVAL_PUBLISH_PYTHON}"
```

The plotting environment needs matplotlib. The publication environment needs
W&B and `wandb-workspaces`; installing this repository with
`pip install -e '.[wandb,plots]'` provides both optional dependency sets.
