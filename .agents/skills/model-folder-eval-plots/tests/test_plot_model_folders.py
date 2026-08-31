import csv
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "plot_model_folders.py"
SPEC = importlib.util.spec_from_file_location("plot_model_folders", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def write_harness(root: Path) -> Path:
    suite = root / "scripts" / "bpb_eval" / "suite.json"
    suite.parent.mkdir(parents=True)
    suite.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "name": "Qwen/Qwen3.5-0.8B-Base",
                        "revision": "revision-08b",
                    },
                    {
                        "name": "Qwen/Qwen3.5-2B-Base",
                        "revision": "revision-2b",
                    },
                ],
                "families": [{"name": "hellaswag"}],
            }
        ),
        encoding="utf-8",
    )
    (suite.parent / "plot_checkpoint_curves.py").write_text("", encoding="utf-8")
    return root


def write_baseline_summary(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "Model",
        "Family",
        "Original Metric",
        "Original Value",
        "BPB",
        "Status / Notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for model, task, bpb in (
            ("Qwen/Qwen3.5-0.8B-Base", 0.6, 1.1),
            ("Qwen/Qwen3.5-2B-Base", 0.7, 1.0),
        ):
            writer.writerow(
                {
                    "Model": model,
                    "Family": "hellaswag",
                    "Original Metric": "acc_norm",
                    "Original Value": task,
                    "BPB": bpb,
                    "Status / Notes": "Complete",
                }
            )
    return path


def write_summary(model: Path, step: int, tokens: int | None = None) -> None:
    checkpoint = {"name": f"checkpoint_{step}", "step": step}
    if tokens is not None:
        checkpoint["tokens_seen"] = tokens
    summary = {
        "schema_version": 1,
        "checkpoint": checkpoint,
        "evaluations": [
            {
                "benchmark": "hellaswag",
                "status": "succeeded",
                "selected_attempt": "attempt-1",
                "metrics": [
                    {
                        "scope": "benchmark",
                        "kind": "task_metric",
                        "task": "hellaswag",
                        "metric": "acc_norm",
                        "filter": "none",
                        "value": 0.5,
                    },
                    {
                        "scope": "benchmark",
                        "kind": "bpb",
                        "task": "hellaswag",
                        "metric": "bpb",
                        "filter": "none",
                        "value": 1.2,
                    },
                ],
            }
        ],
    }
    path = model / "evals" / f"checkpoint_{step}" / "eval_summary.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(summary), encoding="utf-8")


class PlotModelFoldersTests(unittest.TestCase):
    def test_absolute_executable_preserves_virtualenv_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            interpreter = root / "python-real"
            interpreter.write_text("", encoding="utf-8")
            link = root / "venv" / "bin" / "python"
            link.parent.mkdir(parents=True)
            link.symlink_to(interpreter)

            resolved = MODULE._absolute_executable(
                Path(os.path.relpath(link, start=Path.cwd()))
            )

            self.assertEqual(resolved, link.absolute())
            self.assertTrue(resolved.is_symlink())

    def test_dry_run_discovers_metrics_and_both_axes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            harness = write_harness(root / "harness")
            primary = root / "primary"
            reference = root / "reference"
            write_summary(primary, 20_000, 10_000_000)
            write_summary(reference, 20_000, 5_000_000)
            args = MODULE.parse_args(
                [
                    str(primary),
                    str(reference),
                    "--harness-repo",
                    str(harness),
                    "--label",
                    "Primary",
                    "--label",
                    "Reference",
                    "--role",
                    "primary",
                    "--role",
                    "reference",
                    "--dry-run",
                ]
            )

            result = MODULE.run(args)

            self.assertTrue(result["dry_run"])
            self.assertEqual(
                [item["x_axis"] for item in result["configs"]], ["step", "tokens"]
            )
            benchmark = result["configs"][0]["benchmarks"][0]
            self.assertEqual(benchmark["task_metric"]["metric"], "acc_norm")
            self.assertEqual(benchmark["bpb_metric"]["metric"], "bpb")
            self.assertEqual(
                [item["role"] for item in result["configs"][0]["series"]],
                ["primary", "reference"],
            )

    def test_token_axis_requires_exact_counts_or_accounting(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            harness = write_harness(root / "harness")
            model = root / "model"
            write_summary(model, 20_000)
            args = MODULE.parse_args(
                [str(model), "--harness-repo", str(harness), "--dry-run"]
            )

            with self.assertRaisesRegex(MODULE.InputError, "tokens-per-step"):
                MODULE.run(args)

            args = MODULE.parse_args(
                [
                    str(model),
                    "--harness-repo",
                    str(harness),
                    "--tokens-per-step",
                    "262144",
                    "--dry-run",
                ]
            )
            result = MODULE.run(args)
            token_series = result["configs"][1]["series"][0]
            self.assertEqual(
                token_series["token_accounting"], {"tokens_per_step": 262144.0}
            )

    def test_config_only_writes_below_primary_evals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            harness = write_harness(root / "harness")
            model = root / "model"
            write_summary(model, 20_000, 5_000_000)
            args = MODULE.parse_args(
                [
                    str(model),
                    "--harness-repo",
                    str(harness),
                    "--x-axis",
                    "step",
                    "--plot-name",
                    "test-curves",
                    "--config-only",
                ]
            )

            result = MODULE.run(args)

            config_path = Path(result["configs"][0])
            self.assertTrue(config_path.is_file())
            self.assertEqual(config_path.name, "step.json")
            self.assertIn(
                model / "evals" / "plot_configs" / "test-curves", config_path.parents
            )

    def test_baseline_summaries_use_pinned_suite_models_and_record_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            harness = write_harness(root / "harness")
            model = root / "model"
            write_summary(model, 20_000, 5_000_000)
            baseline = write_baseline_summary(root / "base.summary.csv")
            args = MODULE.parse_args(
                [
                    str(model),
                    "--harness-repo",
                    str(harness),
                    "--baseline-summary",
                    str(baseline),
                    "--dry-run",
                ]
            )

            result = MODULE.run(args)

            config = result["configs"][0]
            self.assertEqual(
                [item["id"] for item in config["baselines"]],
                ["qwen-0.8b", "qwen-2b"],
            )
            self.assertEqual(
                config["baselines"][1]["values"]["task_metrics"]["hellaswag"],
                0.7,
            )
            self.assertEqual(config["baseline_sources"][0]["path"], str(baseline))
            self.assertEqual(len(config["baseline_sources"][0]["sha256"]), 64)

    def test_series_manifest_preserves_resume_segments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            harness = write_harness(root / "harness")
            parent = root / "parent"
            resumed = root / "resumed"
            reference = root / "reference"
            write_summary(parent, 40_000, 10_000_000)
            write_summary(resumed, 0, 0)
            write_summary(reference, 40_000, 10_000_000)
            manifest = root / "lineage.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "series": [
                            {
                                "id": "resumed-lineage",
                                "label": "Parent + resumed",
                                "role": "primary",
                                "segments": [
                                    {"id": "parent", "model_dir": str(parent)},
                                    {
                                        "id": "resumed",
                                        "model_dir": str(resumed),
                                        "step_offset": 40_000,
                                        "token_offset": 10_000_000,
                                    },
                                ],
                            },
                            {
                                "id": "reference",
                                "label": "Reference",
                                "role": "reference",
                                "model_dir": str(reference),
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            args = MODULE.parse_args(
                [
                    "--series-manifest",
                    str(manifest),
                    "--harness-repo",
                    str(harness),
                    "--dry-run",
                ]
            )

            result = MODULE.run(args)

            primary = result["configs"][0]["series"][0]
            self.assertEqual(primary["id"], "resumed-lineage")
            self.assertEqual(
                [segment["id"] for segment in primary["segments"]],
                ["parent", "resumed"],
            )
            self.assertEqual(primary["segments"][1]["step_offset"], 40_000)
            self.assertEqual(primary["segments"][1]["token_offset"], 10_000_000)

    def test_series_manifest_rejects_positional_model_folders(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            harness = write_harness(root / "harness")
            model = root / "model"
            write_summary(model, 20_000, 5_000_000)
            manifest = root / "lineage.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "series": [
                            {
                                "id": "model",
                                "label": "Model",
                                "role": "primary",
                                "model_dir": str(model),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            args = MODULE.parse_args(
                [
                    str(model),
                    "--series-manifest",
                    str(manifest),
                    "--harness-repo",
                    str(harness),
                    "--dry-run",
                ]
            )

            with self.assertRaisesRegex(MODULE.InputError, "mutually exclusive"):
                MODULE.run(args)


if __name__ == "__main__":
    unittest.main()
