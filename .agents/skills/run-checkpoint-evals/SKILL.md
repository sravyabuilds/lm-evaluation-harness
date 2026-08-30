---
name: run-checkpoint-evals
description: Plan, run, resume, monitor, plot, and publish this repository's pinned model-local checkpoint evaluations for explicitly identified W&B runs or model folders. Use for Harkathon or Hugging Face checkpoints and intermediate W&B reports; do not use for training, spreadsheet-only legacy results, or unsandboxed executable-code evaluation.
---

# Run Checkpoint Evals

Use the checked-in workflow in `scripts/bpb_eval` and keep the model directory
as the durable source of truth. Read `scripts/bpb_eval/README.md` and
`scripts/bpb_eval/suite.json` before launching because they define the current
tasks, shots, pins, seeds, cache policy, and sandbox exclusions.

## Use code, not improvised analysis

Run evaluation, aggregation, plotting, domain averaging, archiving, and report
refreshes only through the checked-in scripts named by this skill. Do not write
an ad hoc Python snippet, notebook, shell parser, or one-off plotting program to
produce campaign results. If the repository does not support a required
operation, stop and add a tested script or option through normal code review
before using it on evaluation data.

Run release campaigns from a clean checkout and record the exact harness commit.
Do not switch branches, pull, commit, push, publish, update a spreadsheet, or
change W&B access merely to satisfy the workflow; those mutations still require
the user's authorization.

## Select the mode

- For checkpoint discovery, cadence selection, or persistent monitoring of
  exact W&B run IDs, read
  [references/wandb-checkpoint-campaigns.md](references/wandb-checkpoint-campaigns.md).
- For Harkathon `.distcp` preparation, read
  [references/harkathon-checkpoints.md](references/harkathon-checkpoints.md).
- For model-local attempts, reruns, selection, and storage, read
  [references/model-local-workflow.md](references/model-local-workflow.md).
- For resumed-run lineage plots and automatic intermediate W&B refreshes, read
  [references/intermediate-reports.md](references/intermediate-reports.md).

## Non-negotiable campaign rules

- Launch only on capacity the user authorized and never stop unrelated jobs.
- Pin a moving `latest` checkpoint once; evaluate canonical complete step paths.
- Run `non_code` by default. Executable-code phases require an explicit request
  and the external sandbox documented in `lm_eval/tasks/CODE_EXECUTION.md`.
- Reuse a selected success only when checkpoint revision, harness commit, suite,
  benchmark, seeds, and cache policy match. A requested reevaluation creates a
  timestamped attempt and changes selection only with `--select`.
- Keep W&B enabled for each attempt unless the user explicitly requests an
  offline or fail-soft test. Never print or embed credentials.
- Preserve final scores, manifests, summaries, W&B links, plots, and receipts.
  Do not retain large generated samples by default and do not apply automatic
  cleanup.

## Intermediate outputs are the default

After any checkpoint gains new selected results, run the checked-in
`refresh_intermediate_outputs.py` workflow. It regenerates immutable step/token
plot snapshots from all currently available summaries, publishes new W&B
artifact versions, and updates one editable report in place. It also omits an
incomplete domain point rather than fabricating an average.

Skip the editable report only when the user explicitly asks for no intermediate
report, using `--no-intermediate-report`. Use `--no-publish` only for an
explicitly requested local plot-only refresh. Final publication uses the same
command and data path as intermediate publication; there is no separate manual
plotting path.

## Finish

Validate every selected attempt and summary, confirm expected task/BPB coverage,
record excluded or failed work, and report exact output, artifact, run, and
report URLs. Confirm owned GPU work has exited. If a watched training run
advanced after selection, state which immutable step was actually evaluated.
