# W&B checkpoint campaigns

Read this when the user asks to monitor named W&B runs and evaluate every
checkpoint they dump.

## Establish exact scope

- Resolve the W&B entity, project, and exact run IDs. Confirm the selected run
  count and names; do not treat every run in a group as authorized.
- Map each run ID to its checkpoint root using run configuration, logs, and the
  shared filesystem. Do not rely on a display-name resemblance alone.
- Record the W&B run URL, canonical checkpoint root, campaign harness commit,
  suite hash, model/Python seed, NumPy/Torch/few-shot seed, and cache-disabled
  state in a durable ledger under the shared results directory.

## Discover complete checkpoints

Include complete checkpoints that existed when monitoring began and complete
checkpoints dumped later. Resolve moving `latest` links only for discovery;
queue canonical `step_*` directories.

A Harkathon checkpoint becomes eligible only when `.metadata` and every
expected `*.distcp` shard are non-empty and no file is still being written.
Prefer a trainer completion marker when available. Otherwise require the file
list, sizes, and mtimes to remain unchanged across two polls before exporting.
Hash `.metadata` and use the resulting immutable revision from
`prepare_harkathon_checkpoint.py`.

Key each ledger item by W&B run ID, canonical checkpoint path, checkpoint
content revision, harness commit, suite hash, and seeds. Track `discovered`,
`ready`, `exporting`, `evaluating`, `validated`, `plotted`, `published`,
`sheet_written`, and `failed` states with timestamps and output paths. Reconcile
the ledger with existing exports, model-local summaries, refresh receipts, W&B
artifacts, and requested sheet rows after a restart so a checkpoint is not
evaluated, published, or inserted twice.

## Schedule and monitor

- Check Ray capacity before each launch. Use only GPUs the user allocated and
  leave training or unrelated jobs undisturbed. Parallelize independent
  checkpoints only when enough authorized GPUs are idle; otherwise queue them.
- Use the `non_code` phase unless executable-code evaluation was separately
  authorized and sandboxed. Disable all caches and preserve the campaign seeds.
- Treat the monitor as persistent work. Keep its process, log, ledger, and PID
  on the shared mount so it can be inspected and resumed.
- After selected results change, run the checked-in intermediate refresh
  workflow. Plot and editable-report refreshes are the default; skip the report
  only when the user explicitly requested `--no-intermediate-report`.
- Send a heartbeat at least every 30 minutes while either W&B run is active or
  an evaluation is outstanding. Include run states, newest discovered steps,
  queued/running/validated counts, current shard progress, available GPUs, and
  errors. Also report discovery, launch, validation, or failure events promptly.
- Retry a transient export or evaluation failure at most twice after checking
  that its owned processes and partial outputs are safe to resume. Leave a
  persistent failure in the ledger and report it rather than looping forever.

Monitoring is complete only when all selected W&B runs are terminal, no new
complete checkpoint appears across two further polls, every discovered
checkpoint is either validated or explicitly failed, all validated results are
written to the requested destination, and owned GPU processes have exited.

## Write requested sheets

For the existing evaluation workbook, add exactly one model row per validated
checkpoint to each of the `BPB` and `Task Metrics` tabs. Use a stable label such
as `<wandb-run-name>-step<N>`, preserve the shot row, formulas, formats, and
metric ordering, and verify the written ranges by reading them back. Put only
per-example averaged byte-normalized NLL in `BPB`; put original task metrics in
`Task Metrics`. Flag any schema mismatch or unavailable metric instead of
silently shifting columns.
