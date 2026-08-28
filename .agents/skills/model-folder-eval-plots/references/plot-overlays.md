# Plot overlays

Read this only when plots need manually supplied static model baselines or
random baselines. Prefer `--baseline-summary` for evaluated Qwen baselines.

Pass `--overlays` a JSON object with the baseline values agreed for this
comparison. Benchmark keys must match benchmark names in the selected
`eval_summary.json` files. Values may be `null` when a baseline is intentionally
unavailable; the plotter omits that line.

```json
{
  "schema_version": 1,
  "baselines": [
    {
      "id": "qwen-0.8b",
      "label": "Qwen 0.8B",
      "color": "#D97706",
      "linestyle": ":",
      "values": {
        "task_metrics": {
          "hellaswag": 0.0,
          "gpqa": 0.0
        },
        "bpb": {
          "hellaswag": 0.0,
          "gpqa": 0.0
        }
      }
    }
  ],
  "random_baselines": {
    "hellaswag": 0.25,
    "gpqa": 0.25
  }
}
```

The numeric zeroes above are schema examples, not approved baseline values.
Replace them with sourced values before rendering. Random baselines apply only
to original task metrics, never BPB.
