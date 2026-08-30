# Model-local evaluation workflow

Read this when running, rerunning, or selecting checkpoint benchmark attempts.

## Durable layout

```text
<model>/
├── checkpoints/step_<N>/
├── eval_hf/step_<N>/
└── evals/
    ├── checkpoint_<N>/
    │   ├── checkpoint_manifest.json
    │   ├── <benchmark>/
    │   │   ├── selected_attempt.json
    │   │   └── attempts/<timestamp>-<config-hash>/
    │   │       ├── attempt_manifest.json
    │   │       ├── status.json
    │   │       ├── outputs/
    │   │       └── scores/
    │   ├── eval_summary.json
    │   └── eval_summary.csv
    ├── plots/
    ├── refreshes/
    └── archive_receipts/
```

`checkpoint_eval.py` is the only supported coordinator for a benchmark attempt.
It writes the checkpoint identity, creates a timestamped attempt, runs the
pinned family, validates and aggregates shards, records the W&B run, selects the
first success, and rebuilds the checkpoint summary.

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

Use one invocation per safe suite family. Parallelize independent invocations
only within the user's GPU allocation. New attempts default to the dedicated
`on-device evals` project; configure a different project through the supported
CLI option or environment rather than editing the script.

## Reuse and reevaluation

Skip a benchmark only when its selected succeeded attempt has the exact
checkpoint content revision and campaign identity requested now. Never replace
a selection merely because another attempt exists. When reevaluation was
requested, run normally to create a new attempt and pass `--select` only after
that attempt validates successfully.

`eval_summary.json` is the plotting and archiving interface. Do not scrape logs,
copy spreadsheet values, or read unselected attempt metrics into a curve.
