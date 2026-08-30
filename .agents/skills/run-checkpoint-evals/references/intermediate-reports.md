# Resumed runs and intermediate reports

Read this when a new training run resumes from an older run, or when plots and
W&B reports should update before the full evaluation campaign finishes.

## Model a resume as one logical series

Create a version-1 series manifest. Order segments from oldest to newest. A
segment may define `step_offset` or `token_offset` when the resumed trainer
restarts its counters, and `min_step`/`max_step` when only part of a source run
belongs in the lineage.

```json
{
  "schema_version": 1,
  "series": [
    {
      "id": "dolma-lineage",
      "label": "Dolma parent + resumed",
      "role": "primary",
      "segments": [
        {
          "id": "parent",
          "model_dir": "/mnt/shared/models/dolma-parent",
          "max_step": 240000
        },
        {
          "id": "resumed",
          "model_dir": "/mnt/shared/models/dolma-resumed",
          "step_offset": 240000,
          "token_offset": 62914560000
        }
      ]
    },
    {
      "id": "fineweb-reference",
      "label": "FineWeb — 2 nodes",
      "role": "reference",
      "model_dir": "/mnt/shared/models/fineweb"
    }
  ]
}
```

Offsets are added to the source summary values. Prefer exact `tokens_seen` plus
`token_offset`; use segment-level `token_accounting` only when summaries do not
contain exact counts. Derive offsets from recorded trainer resume metadata, not
from visual curve alignment. The renderer records source segment, source step,
summary path, and SHA-256 for every plotted point and rejects coordinates that
move backward behind the preceding segment.

If two segments map to the same x coordinate, the renderer merges them only
when checkpoint identities and overlapping metrics agree. It fails on a
different checkpoint revision or score instead of hiding the conflict.

## Refresh current results

Start from
[refresh-config.example.json](refresh-config.example.json), resolve its paths,
and run a dry plan before the first publication:

```bash
"${LM_EVAL_PLOT_PYTHON}" \
  .agents/skills/run-checkpoint-evals/scripts/refresh_intermediate_outputs.py \
  --config /mnt/shared/eval-configs/dolma-resume-refresh.json \
  --dry-run
```

Then run the same command without `--dry-run` after selected results change:

```bash
"${LM_EVAL_PLOT_PYTHON}" \
  .agents/skills/run-checkpoint-evals/scripts/refresh_intermediate_outputs.py \
  --config /mnt/shared/eval-configs/dolma-resume-refresh.json \
  --publish-python "${WANDB_EVAL_PUBLISH_PYTHON}"
```

The command has no arbitrary hook interface. It invokes only these checked-in
programs:

- `plot_model_folders.py`
- `plot_checkpoint_curves.py`
- `plot_domain_averages.py`
- `publish_eval_archive.py`

Plotting and publication may use separate environments. `--python` (or
`LM_EVAL_PLOT_PYTHON`) needs matplotlib; `--publish-python` (or
`WANDB_EVAL_PUBLISH_PYTHON`) needs W&B and `wandb-workspaces`.

Every refresh writes immutable step/token plot directories and a versioned
refresh receipt, then updates `latest.json`. W&B result and comparison artifacts
receive new versions with TTL disabled. The first publication writes its report
URL into the source config; later refreshes update that report in place and
preserve its research-notes section.

The refresh also records each result artifact and the exact published checkpoint
snapshot in the source config. A later refresh reuses an unchanged model artifact
and creates a new version only for a model whose complete steps, revisions,
benchmarks, harness commit, selected eval-summary contents, or domain definition
changed.

Intermediate plots use all currently selected benchmark results. A domain point
appears only after every configured member for that domain is available. Result
artifacts archive only checkpoints that have all benchmarks listed for that
model; the refresh receipt identifies incomplete checkpoints and missing
families.

Use `--no-intermediate-report` only when the user asked not to create or update
the editable report. It still publishes artifacts. Use `--no-publish` for a
local plot-only snapshot.
