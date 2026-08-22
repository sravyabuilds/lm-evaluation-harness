# BPB evaluation campaign

This directory defines the reproducible Qwen3.5 evaluation campaign requested
for the 22 benchmark families in `suite.json`, plus the separately requested
OLMES Basic Skills suite. MRCR and RULER are deliberately excluded.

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

The campaign fixes the requested prompt policy in `suite.json`: MMLU and
MMLU-Pro are 5-shot, BBH is 3-shot, SuperGPQA uses its official fixed five-shot
prompt, BBEH is 0-shot, GPQA is 5-shot, and GSM8K and Minerva MATH are 4-shot.
The same demonstration prefix conditions BPB before the final benchmark item is
rewritten to its natural-answer continuation form. SuperGPQA is marked
separately as a fixed prompt so lm-eval does not sample another five examples on
top of its five source demonstrations. GPQA and GSM8K are the only two of these
families whose example selection depends on `fewshot_random_seed`.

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

The workbook contains family summaries, every original/BPB leaf-task metric,
and the complete pin/runtime manifest. The exporter computes the official BBEH
adjusted harmonic mean from the 23 per-task accuracies and family BPB as the
sample-weighted mean of leaf-task BPB values.
