---
name: model-folder-eval-plots
description: Evaluate checkpoints into model-local artifacts and generate combined task-metric and BPB checkpoint curves from a list of model folders. Use for Harkathon model directories containing checkpoints, eval_hf exports, or evals summaries; do not use for spreadsheet-only legacy results or unsandboxed executable-code benchmarks.
---

# Model Folder Eval Plots

Use the model directory as the durable source of truth:

```text
<model>/
├── checkpoints/step_<N>/
├── eval_hf/step_<N>/
└── evals/
    ├── checkpoint_<N>/eval_summary.json
    └── plots/<plot-name>/<timestamp>-<hash>/
```

Read `scripts/bpb_eval/README.md` and `scripts/bpb_eval/suite.json` from the
target `lm-evaluation-harness` checkout before launching evaluations. Preserve
the suite's pins, shot policy, seeds, cache settings, and code-execution gates.

## Establish the comparison

Resolve every supplied model folder to an exact shared path. Treat the first as
the primary series unless the user says otherwise; classify the rest as
references or controls. Confirm labels, step or token axes, and any static or
random baselines. Do not invent baseline values. Model folders alone are enough
for plotting existing summaries, but not enough to infer missing W&B run IDs or
authorize GPU evaluation.

## Run missing evaluations

For an explicitly requested evaluation campaign:

1. Select complete `checkpoints/step_<N>` directories in the requested range
   and cadence. A distributed checkpoint needs non-empty `.metadata`,
   `metadata.json`, and `*.distcp` files.
2. Reuse a complete matching `eval_hf/step_<N>` export. If it is absent, use
   `.agents/skills/run-checkpoint-evals/scripts/prepare_harkathon_checkpoint.py`
   from this repository and retain its content-derived revision.
3. Inspect `<model>/evals/checkpoint_<N>/eval_summary.json`. Skip a benchmark
   only when it already has a selected, succeeded attempt for the exact
   checkpoint revision. Never replace a selection unless the user requested a
   reevaluation; only then pass `--select`.
4. Run one safe suite family per `checkpoint_eval.py run` invocation. Use the
   exact model folder, checkpoint path, HF export, revision, training W&B run
   identity, and token count. New attempts default to the `on-device evals`
   W&B project. Keep W&B enabled unless the user explicitly requests otherwise.
5. Parallelize independent benchmark invocations only within the GPU capacity
   the user authorized. Run `non_code` families by default. Executable-code
   families require separate authorization and the documented external sandbox.
6. Require every selected attempt to finish successfully and rebuild each
   `eval_summary.json` before plotting. Report failures rather than substituting
   older or spreadsheet-derived values.

A single benchmark invocation has this shape:

```bash
"${LM_EVAL_PYTHON}" scripts/bpb_eval/checkpoint_eval.py run \
  --model-dir "${MODEL_DIR}" \
  --step "${STEP}" \
  --checkpoint-path "${MODEL_DIR}/checkpoints/step_${STEP}" \
  --tokens-seen "${TOKENS_SEEN}" \
  --benchmark "${BENCHMARK}" \
  --model "${MODEL_DIR}/eval_hf/step_${STEP}" \
  --revision "${REVISION}" \
  --training-run-id "${TRAINING_RUN_ID}" \
  --training-run-url "${TRAINING_RUN_URL}" \
  --wandb-entity "${WANDB_ENTITY}" \
  --workers-per-model "${WORKERS}" \
  --driver-python "${LM_EVAL_PYTHON}" \
  --worker-python "${LM_EVAL_WORKER_PYTHON}"
```

Run it from a clean shared harness checkout. Never print credentials or embed
them in campaign scripts.

## Generate plots from available summaries

Use the bundled helper. It discovers benchmark-level selected task metrics and
BPB directly from every model's summaries, writes durable plot configs under
the primary model's `evals/plot_configs`, and delegates rendering to
`plot_checkpoint_curves.py`.

```bash
"${LM_EVAL_PLOT_PYTHON:-/mnt/shared/sravya/code/.lm-eval-plots-venv/bin/python}" \
  .agents/skills/model-folder-eval-plots/scripts/plot_model_folders.py \
  /mnt/shared/models/dolma-2n \
  /mnt/shared/models/fineweb-2n \
  /mnt/shared/models/dolma-8n \
  --label "Dolma3 — 2 nodes" \
  --label "FineWeb — 2 nodes" \
  --label "Dolma3 — 8 nodes" \
  --role primary \
  --role reference \
  --role control \
  --plot-name dolma-fineweb-comparison \
  --x-axis both \
  --baseline-summary scripts/bpb_eval/qwen35_reference_metrics.csv \
  --overlays /mnt/shared/eval-configs/qwen-overlays.json \
  --harness-repo /mnt/shared/sravya/code/lm-evaluation-harness \
  --harness-python "${LM_EVAL_PLOT_PYTHON:-/mnt/shared/sravya/code/.lm-eval-plots-venv/bin/python}"
```

`--baseline-summary` reads Qwen horizontal-line values from the canonical
`scripts/bpb_eval/qwen35_reference_metrics.csv` file or directly from one or
more campaign summary CSVs. Sources are merged in argument order: the first
complete row for each model and benchmark wins, and later files only fill gaps.
Each source path, SHA-256, and selected row is retained in the durable plot
config, making precedence auditable. Use `--overlays` for random baselines or
other manually sourced static models; it is not needed for Qwen when baseline
summaries are supplied.

Evaluation and plotting intentionally use separate environments. Keep the Ray
driver and workers on `LM_EVAL_PYTHON`; use the lightweight
`/mnt/shared/sravya/code/.lm-eval-plots-venv/bin/python` for plotting. The
helper discovers that plot environment automatically when it exists.

Use `--dry-run` first when paths, selectors, or token accounting are new. Exact
`tokens_seen` values in summaries take precedence. If any summary lacks them,
provide one aligned `--tokens-per-step` value per model (`auto` for models with
exact counts). Read [references/plot-overlays.md](references/plot-overlays.md)
when horizontal baselines are requested.

Each requested axis produces one large `all_task_metrics.png` and one large
`all_bpb.png`, plus the resolved config, long-form CSV, and hashed manifest.
Keep these artifacts; this skill has no automatic cleanup policy.
