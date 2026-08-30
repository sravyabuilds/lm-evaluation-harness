# BPB evaluation campaign

This directory defines the reproducible Qwen3.5 evaluation campaign for the 23
benchmark families in `suite.json`, plus the separately requested OLMES Basic
Skills suite. MRCR and RULER are deliberately excluded.

## What pinning means

Recording a version is provenance; enforcing a version is pinning. This
campaign does both:

- `constraints.txt` makes the installer require exact runtime versions.
- `suite.json` passes immutable model revisions and records dataset/source
  revisions. The selected built-in task YAMLs also pass those dataset revisions
  to Hugging Face rather than loading a mutable branch.
- Every result shard records the lm-eval Git commit, dirty-state source hash,
  model revision, tokenizer revision, package versions, prompts, seeds, and task
  configs.

Pinning prevents a future install or mutable Hub `main` branch from silently
changing scores. It does not promise compatibility forever: upgrades should be
made deliberately, validated on a smoke slice, and recorded as a new campaign
manifest.

## Metrics

`--compute-bpb` keeps every task's original metric and adds one `bpb` metric:
each example's teacher-forced gold-continuation negative log-likelihood is
divided by that continuation's UTF-8 byte length and `ln(2)`, then examples are
averaged with equal weight. There is no pooled corpus-level BPB variant.

MultiPL-E is the principled exception. Its official release has prompts and
tests but no canonical translated reference completions, so BPB is undefined
and reported as N/A. Its tests are never substituted as a fake BPB target.

Both migrated Basic Skills prompt forms (RC and MC) expose `acc_per_token`, and
raw `acc` remains available as a diagnostic metric. The campaign's original
task-metric summary uses only the MC forms, which show the answer choices and
score their letter labels. BPB uses only the RC forms, whose targets are natural
answer continuations rather than answer labels.

BoolQ reports its original accuracy and scores the natural `yes`/`no`
continuation for BPB. MMLU-Redux uses five deterministic, subject-matched
demonstrations from the pinned original MMLU `dev` split with its
generative-letter exact-match metric, while its BPB request scores the full
correct answer text from a question-only `Answer:` prompt. Both family summaries
are sample-weighted, so their BPB values remain per-example averages across the
complete benchmark.

The campaign fixes the requested prompt policy in `suite.json`: MMLU,
MMLU-Redux, and MMLU-Pro are 5-shot, BBH is 3-shot, SuperGPQA uses its official
fixed five-shot prompt, BBEH is 0-shot, GPQA is 5-shot, and GSM8K and Minerva
MATH are 4-shot.
The same demonstration prefix conditions BPB before the final benchmark item is
rewritten to its natural-answer continuation form. SuperGPQA is marked
separately as a fixed prompt so lm-eval does not sample another five examples on
top of its five source demonstrations. GPQA and GSM8K are the only two of these
families whose example selection depends on `fewshot_random_seed`.

The default campaign reports `gpqa_main` (448 questions). The task integration
also supports the overlapping `gpqa_diamond` (198) and `gpqa_extended` (546)
source variants for explicit standalone runs. The fourth official file,
`gpqa_experts`, is retained for provenance but is an expert-metadata table
without questions or answers, so its model metrics are N/A.

## Ray launch

The launch is non-interactive and uses one GPU per shard. A smoke run should be
completed before a full phase:

```bash
scripts/bpb_eval/run_ray.sh smoke /mnt/shared/sravya/bpb/smoke --limit 2
scripts/bpb_eval/run_ray.sh non_code /mnt/shared/sravya/bpb/full
```

The two pinned models run concurrently with eight replicas each by default,
using all 16 booked B200 GPUs. The models need only one B200 each; the other GPUs
are for throughput, not memory. `ray_driver.py` resolves group/tag selectors to
leaf tasks and balances expensive generation tasks across persistent shards.
Model-response and request caches are disabled. Seeds default to the lm-eval
tuple `(python=0, numpy=1234, torch=1234, fewshot=1234)` with vLLM model seed
`0`; all five can be overridden through `run_ray.sh` and are recorded in every
launch manifest and result shard.
`--include-model` can isolate one exact suite model per driver when several
seed/model combinations share the cluster concurrently.
Each Ray GPU slot also receives a disjoint 100-port vLLM range below the
cluster's ephemeral-port range, preventing concurrent engine startups on the
same eight-GPU worker from racing for the same transient Torch distributed
port.

Gated families can be split from the public-data run without changing the
release suite or colliding with its result files:

```bash
scripts/bpb_eval/run_ray.sh non_code results \
  --exclude-family gpqa --shard-prefix non-code-public
scripts/bpb_eval/run_ray.sh non_code results \
  --include-family gpqa --shard-prefix gpqa
```

After accepting the GPQA terms, either mount an accepted Hugging Face token on
the Ray head and workers, or provide an exact local mirror of the pinned source
files. The local path must be readable at the same path on every Ray node. The
task fails closed if a file is missing or its SHA-256 does not match the suite
pin:

```bash
export LM_EVAL_GPQA_DATA_DIR=/mnt/shared/sravya/datasets/gpqa/633f5ee89ab8ad4522a9f850766b73f62147ffdd
scripts/bpb_eval/run_ray.sh non_code results \
  --include-family gpqa --shard-prefix gpqa
```

The `python_code` and `multiple` phases are double-gated and must only be run
with their external sandbox configured. Generated programs must not execute in
the Ray model-serving process. Python tasks require `LM_EVAL_PYTHON_EXECUTOR`
using the protocol in `lm_eval/tasks/CODE_EXECUTION.md`. MultiPL-E additionally
requires the JSONL adapter documented in `lm_eval/tasks/multiple/README.md`.

After fetching the shard directory, build the spreadsheet with:

```bash
python scripts/bpb_eval/merge_results.py \
  --results-dir results \
  --output qwen35-bpb.xlsx
```

For an external or local checkpoint launched with `--model-spec`, pass that
same JSON object to the exporter so validation uses the exact checkpoint and
revision recorded by the shards:

```bash
MODEL_SPEC='{"name":"/mnt/shared/models/step_100/hf","revision":"step_100-0123456789abcdef"}'
python scripts/bpb_eval/merge_results.py \
  --results-dir results \
  --output step-100.xlsx \
  --model-spec "${MODEL_SPEC}"
```

The workbook contains family summaries, every original/BPB leaf-task metric,
and the complete pin/runtime manifest. The exporter computes the official BBEH
adjusted harmonic mean from the 23 per-task accuracies and family BPB as the
sample-weighted mean of leaf-task BPB values.

## Model-local evaluation artifacts

`eval_artifacts.py` stores every benchmark separately under the model directory:

```text
<model>/evals/checkpoint_<step>/<benchmark>/attempts/<UTC>-<config-hash>/
├── attempt_manifest.json
├── status.json
├── outputs/
└── scores/
    ├── metrics.json
    └── metrics.csv
```

Reruns always receive a new timestamped attempt directory. After a successful
attempt is explicitly selected, `summarize` writes checkpoint-level
`eval_summary.json` and `eval_summary.csv` containing every selected metric.
The JSON summary also keeps a compact inventory of every attempt, including
timestamps, status, selection state, and W&B details, without copying metrics
from unselected reruns.
All writes managed by the artifact layer are atomic, checkpoint-locked, and
group-readable. There is no automatic retention or cleanup policy; these are
durable evaluation records. Run
`python scripts/bpb_eval/eval_artifacts.py --help` for the standalone
`checkpoint`, `start`, `status`, `metrics`, `select`, and `summarize` commands.

`checkpoint_eval.py` is the coordinator that applies this layout while running
one suite family. It preserves every leaf metric, adds the benchmark-level
original metric and BPB aggregates, validates the result shards, selects the
first successful attempt, and rebuilds the checkpoint summary. A later rerun is
retained but replaces the selected attempt only when `--select` is passed.

```bash
python scripts/bpb_eval/checkpoint_eval.py run \
  --model-dir /mnt/shared/models/my-training-run \
  --step 260000 \
  --benchmark mmlu \
  --model /mnt/shared/models/my-training-run/eval_hf/step_260000 \
  --revision step_260000-0123456789abcdef \
  --training-run-id n9938iqn \
  --training-run-url https://wandb.ai/entity/project/runs/n9938iqn \
  --wandb-entity entity \
  --workers-per-model 8
```

The coordinator creates one W&B run per benchmark attempt with
`job_type=evaluation`, groups it by training run and checkpoint, logs every
scalar metric, and records its run ID and URL in the local attempt metadata and
checkpoint summary. New runs default to the dedicated `on-device evals`
project; set `WANDB_PROJECT` or pass `--wandb-project` to override it. W&B is
required by default; use `--wandb-optional` for a fail-soft run or the explicit
`--no-wandb` escape hatch for offline testing.
Install the coordinator and plot dependencies with
`pip install -e '.[wandb,plots]'` in the environment that invokes these scripts.

## Checkpoint plots

`plot_checkpoint_curves.py` reads selected metrics directly from each series'
`evals/checkpoint_*/eval_summary.json`. Its JSON config declares the primary,
reference, and control curves; the original metric for each benchmark; static
model baselines; random baselines; and either a checkpoint-step or
training-token x-axis. Start from `plot_config.example.json`, replace the model
paths and baseline values, then run:

```bash
python scripts/bpb_eval/plot_checkpoint_curves.py path/to/plot_config.json
```

Each invocation writes `all_task_metrics.png`, `all_bpb.png`, the long-form plot
data, the resolved config, and a hashed manifest beneath
`<primary-model>/evals/plots/<plot-name>/<timestamp>-<config-hash>/`. Series may
end at different checkpoints. Ambiguous leaf metrics fail closed instead of
being silently treated as benchmark aggregates.

A series can also define ordered `segments` instead of one `model_dir`. This
stitches a parent and resumed training run into one logical curve while retaining
the source model folder and source step for every point. Segment-level
`step_offset`, `token_offset`, `min_step`, `max_step`, and token accounting
support trainers that restart counters or change batch size at resume. A
duplicate seam is merged only when the checkpoint identity and overlapping
metrics agree.

`plot_domain_averages.py` consumes a generated `plot_data.csv` and resolved plot
config. The default `domain_averages.json` defines Common Sense, Science,
Knowledge, Math, Code / Reasoning, and OLMES Basic Skills. It writes separate
task-metric and BPB figures plus a long-form domain CSV and manifest; it never
computes a cross-domain overall value. In an intermediate snapshot, incomplete
domain points are omitted unless `--require-complete` is requested.

## Intermediate W&B refreshes

`.agents/skills/run-checkpoint-evals/scripts/refresh_intermediate_outputs.py`
is the supported end-to-end refresh command. Its version-1 archive config names
the model artifacts, comparison, baselines, optional resumed-run series
manifest, and stable report. A dry run resolves the plot plan without mutation:

```bash
python .agents/skills/run-checkpoint-evals/scripts/refresh_intermediate_outputs.py \
  --config /mnt/shared/eval-configs/campaign-refresh.json \
  --dry-run \
  --publish-python "${WANDB_EVAL_PUBLISH_PYTHON}"
```

Without `--dry-run`, it invokes only checked-in plotting, domain, and W&B
publishing programs. It creates immutable plot snapshots, archives every fully
complete checkpoint, publishes new result and comparison artifact versions,
and creates or updates one editable report. Intermediate reports are enabled by
default; `--no-intermediate-report` publishes artifacts without changing a
report, and `--no-publish` produces only local plots and receipts.
