# Plotting parent and resumed runs

Read this when two or more training-run folders should appear as one continuous
logical curve.

Create a version-1 series manifest and pass it with `--series-manifest`. Series
may be ordinary single-folder entries or ordered segment lists.

```json
{
  "schema_version": 1,
  "series": [
    {
      "id": "parent-resumed",
      "label": "Parent + resumed",
      "role": "primary",
      "segments": [
        {
          "id": "parent",
          "model_dir": "/mnt/shared/models/parent",
          "max_step": 240000
        },
        {
          "id": "resumed",
          "model_dir": "/mnt/shared/models/resumed",
          "step_offset": 240000,
          "token_offset": 62914560000
        }
      ]
    },
    {
      "id": "reference",
      "label": "Reference run",
      "role": "reference",
      "model_dir": "/mnt/shared/models/reference"
    }
  ]
}
```

`step_offset` and `token_offset` default to zero. They are added to the source
summary values and are intended for trainers that reset counters at resume.
`min_step` and `max_step` filter a segment before offsets are applied.

Use exact summary token counts whenever available. A segment can define its own
`token_accounting` when its batch size differs and exact counts are absent:

```json
{
  "tokens_per_step": 262144
}
```

At a duplicated x coordinate, the later segment fills missing selected metrics
from the earlier segment. The checkpoint identity and every metric present in
both must agree. A conflicting resume seam fails instead of choosing one run.

The resolved plot CSV records `source_segment`, `source_step`, and
`source_summary`. The plot manifest hashes every source summary, including both
copies of a validated resume seam.
