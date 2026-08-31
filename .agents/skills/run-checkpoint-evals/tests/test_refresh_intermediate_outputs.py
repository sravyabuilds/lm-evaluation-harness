import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts/refresh_intermediate_outputs.py"
SPEC = importlib.util.spec_from_file_location("refresh_intermediate_outputs", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
REPO = Path(__file__).parents[4]


def write_selected_summary(
    model_dir: Path,
    step: int,
    *,
    benchmarks: tuple[str, ...] = ("hellaswag",),
    incomplete: tuple[str, ...] = (),
    task_value: float = 0.5,
) -> None:
    evaluations = []
    for benchmark in benchmarks:
        attempt_id = f"attempt-{benchmark}"
        succeeded = benchmark not in incomplete
        evaluations.append(
            {
                "benchmark": benchmark,
                "status": "succeeded" if succeeded else "unselected",
                "selected_attempt": attempt_id if succeeded else None,
                "metrics": (
                    [
                        {
                            "scope": "benchmark",
                            "kind": "task_metric",
                            "task": benchmark,
                            "metric": "acc_norm",
                            "filter": "none",
                            "value": task_value,
                        },
                        {
                            "scope": "benchmark",
                            "kind": "bpb",
                            "task": benchmark,
                            "metric": "bpb",
                            "filter": "none",
                            "value": 1.2,
                        },
                    ]
                    if succeeded
                    else []
                ),
            }
        )
        if succeeded:
            attempt = (
                model_dir
                / "evals"
                / f"checkpoint_{step}"
                / benchmark
                / "attempts"
                / attempt_id
            )
            attempt.mkdir(parents=True, exist_ok=True)
            (attempt / "attempt_manifest.json").write_text(
                json.dumps(
                    {
                        "config": {
                            "harness_commit": "commit-123",
                            "model": {"revision": f"revision-{step}"},
                        }
                    }
                ),
                encoding="utf-8",
            )
    checkpoint = model_dir / "evals" / f"checkpoint_{step}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    (checkpoint / "eval_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "checkpoint": {"step": step, "tokens_seen": step * 100},
                "evaluations": evaluations,
            }
        ),
        encoding="utf-8",
    )
    (checkpoint / "eval_summary.csv").write_text("header\n", encoding="utf-8")


class RefreshIntermediateOutputsTests(unittest.TestCase):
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

    def test_segmented_primary_series_uses_last_model_dir_for_refresh(self) -> None:
        primary = {
            "role": "primary",
            "segments": [
                {"model_dir": "/models/parent"},
                {"model_dir": "/models/resumed"},
            ],
        }

        primary_model_dir = MODULE._primary_model_dir(primary)

        self.assertEqual(primary_model_dir, Path("/models/resumed"))

    def test_primary_series_prefers_explicit_output_model_dir(self) -> None:
        primary = {
            "role": "primary",
            "output_model_dir": "/models/output",
            "segments": [{"model_dir": "/models/resumed"}],
        }

        self.assertEqual(MODULE._primary_model_dir(primary), Path("/models/output"))

    def test_primary_series_requires_output_model_dir(self) -> None:
        with self.assertRaisesRegex(MODULE.RefreshError, "no model output directory"):
            MODULE._primary_model_dir({"role": "primary", "segments": []})

    def test_snapshot_uses_only_complete_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_dir = root / "model"
            model_dir.mkdir()
            write_selected_summary(model_dir, 40_000)
            write_selected_summary(model_dir, 80_000, incomplete=("hellaswag",))
            config_path = root / "config.json"
            config_path.write_text("{}", encoding="utf-8")
            model, coverage = MODULE._snapshot_model(
                {
                    "label": "Model",
                    "training_run_id": "run-id",
                    "training_run_url": "https://wandb.invalid/run-id",
                    "artifact_name": "eval-results-run-id",
                    "aliases": ["latest"],
                    "model_dir": str(model_dir),
                    "benchmarks": ["hellaswag"],
                },
                config_path,
            )

            self.assertEqual(model["steps"], [40_000])
            self.assertEqual(model["revisions"], {"40000": "revision-40000"})
            self.assertEqual(model["harness_commit"], "commit-123")
            self.assertEqual(
                set(model["published_snapshot"]["eval_summary_sha256"]), {"40000"}
            )
            self.assertEqual(coverage["incomplete_steps"], {"80000": ["hellaswag"]})

            published = {
                "label": "Model",
                "training_run_id": "run-id",
                "training_run_url": "https://wandb.invalid/run-id",
                "artifact_name": "eval-results-run-id",
                "aliases": ["latest"],
                "model_dir": str(model_dir),
                "benchmarks": ["hellaswag"],
                "published_artifact": {
                    "name": "eval-results-run-id",
                    "ref": "entity/project/eval-results-run-id:v1",
                    "version": "v1",
                },
                "published_snapshot": model["published_snapshot"],
            }
            reused, _ = MODULE._snapshot_model(published, config_path)
            self.assertEqual(
                reused["published_artifact"]["ref"],
                "entity/project/eval-results-run-id:v1",
            )

            write_selected_summary(model_dir, 40_000, task_value=0.6)
            changed, _ = MODULE._snapshot_model(published, config_path)
            self.assertNotIn("published_artifact", changed)
            self.assertNotEqual(
                changed["published_snapshot"]["eval_summary_sha256"],
                model["published_snapshot"]["eval_summary_sha256"],
            )

    def test_resolved_config_wires_domain_metrics_into_each_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_dir = root / "model"
            model_dir.mkdir()
            write_selected_summary(model_dir, 40_000)
            config_path = root / "config.json"
            reference = root / "reference.csv"
            overlays = root / "overlays.json"
            receipt = root / "receipt.json"
            for path in (reference, overlays):
                path.write_text("placeholder\n", encoding="utf-8")
            domain_output = root / "domain-output"
            domain_output.mkdir()
            (domain_output / "domain_metrics.csv").write_text(
                "header\n", encoding="utf-8"
            )
            (domain_output / "domain_manifest.json").write_text(
                json.dumps({"sources": {"domain_averages.json": "domain-config-hash"}}),
                encoding="utf-8",
            )
            config = {
                "comparison_name": "comparison",
                "reference_csv": str(reference),
                "random_baselines": str(overlays),
                "receipt_path": str(receipt),
                "models": [
                    {
                        "label": "Model",
                        "training_run_id": "run-id",
                        "training_run_url": "https://wandb.invalid/run-id",
                        "artifact_name": "eval-results-run-id",
                        "aliases": ["latest"],
                        "model_dir": str(model_dir),
                        "benchmarks": ["hellaswag"],
                    }
                ],
            }

            resolved, _ = MODULE._resolved_archive_config(
                config,
                config_path,
                [{"x_axis": "step", "output_dir": str(root / "plots")}],
                {"step": domain_output},
                "timestamp",
            )

            model = resolved["models"][0]
            self.assertEqual(
                model["domain_metrics"],
                {
                    "csv": str(domain_output / "domain_metrics.csv"),
                    "manifest": str(domain_output / "domain_manifest.json"),
                },
            )
            self.assertEqual(
                model["published_snapshot"]["domain_config_sha256"],
                "domain-config-hash",
            )

    def test_dry_run_builds_lineage_plot_plan_without_publishing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = root / "parent"
            resumed = root / "resumed"
            parent.mkdir()
            resumed.mkdir()
            write_selected_summary(parent, 40_000)
            write_selected_summary(resumed, 0)
            series_manifest = root / "series.json"
            series_manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "series": [
                            {
                                "id": "lineage",
                                "label": "Parent + resumed",
                                "role": "primary",
                                "segments": [
                                    {"id": "parent", "model_dir": str(parent)},
                                    {
                                        "id": "resumed",
                                        "model_dir": str(resumed),
                                        "step_offset": 40_000,
                                        "token_offset": 4_000_000,
                                    },
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            overlays = root / "overlays.json"
            overlays.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "baselines": [],
                        "random_baselines": {"hellaswag": 0.25},
                    }
                ),
                encoding="utf-8",
            )
            config = root / "archive.json"
            config.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "entity": "entity",
                        "project": "eval-results",
                        "comparison_name": "lineage",
                        "comparison_artifact_name": "eval-comparison-lineage",
                        "comparison_description": "Lineage",
                        "report_title": "Lineage",
                        "reference_csv": str(
                            REPO / "scripts/bpb_eval/qwen35_reference_metrics.csv"
                        ),
                        "random_baselines": str(overlays),
                        "receipt_path": str(root / "receipt.json"),
                        "models": [],
                        "refresh": {
                            "series_manifest": str(series_manifest),
                            "plot_name": "lineage",
                            "x_axis": "both",
                            "benchmarks": ["hellaswag"],
                            "overlays": str(overlays),
                        },
                    }
                ),
                encoding="utf-8",
            )

            result = MODULE.refresh(
                config,
                python=Path(MODULE.sys.executable),
                publish_python=Path(MODULE.sys.executable),
                dry_run=True,
                no_publish=False,
                no_intermediate_report=False,
                no_config_update=False,
            )

            self.assertTrue(result["dry_run"])
            configs = result["plot_plan"]["configs"]
            self.assertEqual([item["x_axis"] for item in configs], ["step", "tokens"])
            self.assertEqual(len(configs[0]["series"][0]["segments"]), 2)

    def test_reports_are_enabled_by_default(self) -> None:
        args = MODULE.parse_args(["--config", "archive.json"])
        self.assertFalse(args.no_intermediate_report)
        self.assertFalse(args.no_publish)

    def test_publication_state_persists_artifact_snapshot_and_report(self) -> None:
        source = {
            "models": [
                {
                    "training_run_id": "run-id",
                    "artifact_name": "eval-results-run-id",
                }
            ]
        }
        resolved = {
            "models": [
                {
                    "training_run_id": "run-id",
                    "artifact_name": "eval-results-run-id",
                    "published_snapshot": {"steps": [40_000]},
                }
            ]
        }
        receipt = {
            "source_artifacts": [
                {
                    "name": "eval-results-run-id",
                    "ref": "entity/project/eval-results-run-id:v2",
                    "version": "v2",
                }
            ],
            "report_url": "https://wandb.invalid/report",
        }

        MODULE._apply_publication_state(source, resolved, receipt)

        self.assertEqual(source["models"][0]["published_artifact"]["version"], "v2")
        self.assertEqual(source["models"][0]["published_snapshot"], {"steps": [40_000]})
        self.assertEqual(source["existing_report_url"], receipt["report_url"])


if __name__ == "__main__":
    unittest.main()
