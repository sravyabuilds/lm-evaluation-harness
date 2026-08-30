---
name: model-folder-eval-plots
description: Generate deterministic task-metric, BPB, and domain-average checkpoint curves from model-local eval summaries, including parent/resumed training lineages. Use for plot-only model-folder work; use run-checkpoint-evals when checkpoints must be evaluated, monitored, archived, or published to W&B.
---

# Model Folder Eval Plots

Use selected metrics from
`<model>/evals/checkpoint_<N>/eval_summary.json` as the only curve input. Never
scrape logs, copy spreadsheet values, or write an ad hoc plotting script. If a
requested plot is unsupported, add a tested option to the checked-in renderer
before producing the figure.

## Establish the comparison

Resolve every model folder to an exact shared path. Classify one logical series
as primary and the others as references or controls. Confirm the step/token
axes and baseline sources. Do not invent reference or random-baseline values.

For ordinary independent runs, call the bundled helper with positional model
folders. It discovers consistent selected benchmark aggregates, writes durable
configs below the primary model, and invokes `plot_checkpoint_curves.py`.

```bash
"${LM_EVAL_PLOT_PYTHON}" \
  .agents/skills/model-folder-eval-plots/scripts/plot_model_folders.py \
  /mnt/shared/models/dolma-2n \
  /mnt/shared/models/fineweb-2n \
  --label "Dolma3 — 2 nodes" \
  --label "FineWeb — 2 nodes" \
  --role primary \
  --role reference \
  --plot-name dolma-fineweb-comparison \
  --x-axis both \
  --baseline-summary scripts/bpb_eval/qwen35_reference_metrics.csv \
  --overlays /mnt/shared/eval-configs/random-baselines.json \
  --harness-repo /mnt/shared/code/lm-evaluation-harness \
  --harness-python "${LM_EVAL_PLOT_PYTHON}"
```

Use `--dry-run` before a new path, lineage, selector, or token-accounting setup.
Exact `tokens_seen` values win. Supply aligned `--tokens-per-step` values only
when ordinary-run summaries lack exact counts.

## Parent and resumed runs

Read [references/resumed-runs.md](references/resumed-runs.md) and pass
`--series-manifest` when multiple model folders form one logical curve. The
renderer records segment provenance and fails if overlapping resume points have
different checkpoint identities or metric values.

## Baselines and outputs

`--baseline-summary` reads pinned Qwen rows from the canonical campaign CSV.
Sources merge in order: the first complete model/benchmark row wins and later
files only fill gaps. Every path, SHA-256, and selected row is recorded. Read
[references/plot-overlays.md](references/plot-overlays.md) for manually sourced
static or random baselines.

Each axis produces one large `all_task_metrics.png`, one large `all_bpb.png`, a
resolved config, long-form CSV, and hashed manifest. Generate the configured
domain figures with `scripts/bpb_eval/plot_domain_averages.py`. For automatic
intermediate W&B artifacts and editable report updates, use
`$run-checkpoint-evals` and its `refresh_intermediate_outputs.py` command.

Keep plot snapshots and receipts; there is no automatic cleanup policy.
