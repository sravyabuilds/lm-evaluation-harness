import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.tasks.commonsense_qa import utils as commonsense_qa_utils
from lm_eval.tasks.gpqa.n_shot.task import (
    GPQA_DATA_SHA256,
    configure_gpqa_dataset,
)
from lm_eval.tasks.gpqa.zeroshot import utils as gpqa_utils
from lm_eval.tasks.mmlu_pro import utils as mmlu_pro_utils
from lm_eval.tasks.supergpqa import utils as supergpqa_utils
from lm_eval.tasks.winogrande import preprocess_winogrande as winogrande_utils
from lm_eval.utils import apply_template


TASKS_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks"


def test_boolq_bpb_uses_the_gold_yes_or_no_continuation():
    config = load_yaml(TASKS_DIR / "super_glue" / "boolq" / "default.yaml")
    doc = {
        "passage": "The sky appears blue in daylight.",
        "question": "does the sky appear blue",
        "label": 1,
    }

    assert apply_template(config["doc_to_text"], doc).endswith("\nAnswer:")
    assert config["doc_to_choice"][doc[config["doc_to_target"]]] == "yes"
    assert config["metric_list"] == [{"metric": "acc"}]


def test_commonsense_qa_bpb_uses_question_and_full_correct_choice():
    doc = {
        "question": "Where would someone buy food? ",
        "choices": {
            "label": ["C", "A", "B"],
            "text": ["library", "grocery store", "garage"],
        },
        "answerKey": "A",
    }

    assert commonsense_qa_utils.bpb_text(doc) == (
        "Question: Where would someone buy food?\nAnswer:"
    )
    assert commonsense_qa_utils.bpb_target(doc) == "grocery store"


def test_winogrande_bpb_reconstructs_gold_sentence_exactly():
    doc = {
        "sentence": "Felicia thanked Katrina because _ had helped.",
        "option1": "Felicia",
        "option2": "Katrina",
        "answer": "2",
    }

    context = winogrande_utils.bpb_text(doc)
    target = winogrande_utils.bpb_target(doc)

    assert context == "Felicia thanked Katrina because "
    assert target == "Katrina had helped."
    assert context + target == doc["sentence"].replace("_", "Katrina")


def test_mmlu_pro_bpb_excludes_options_and_scores_full_correct_choice():
    doc = {
        "question": "What is 2 + 2?",
        "options": ["3", "4", "5"],
        "answer_index": 1,
        "cot_content": "A: Let's think step by step. The answer is B.",
    }

    assert mmlu_pro_utils.bpb_text(doc) == "Question: What is 2 + 2?\nAnswer:"
    assert mmlu_pro_utils.bpb_target(doc) == "4"
    assert "Options:" in mmlu_pro_utils.doc_to_text(doc)


def test_mmlu_redux_bpb_scores_the_full_correct_choice_not_its_letter():
    config = load_yaml(
        TASKS_DIR / "mmlu-redux" / "generative" / "_default_template_yaml"
    )
    doc = {
        "question": " What is 2 + 2? ",
        "choices": ["3", "4", "5", "6"],
        "answer": 1,
    }

    assert apply_template(config["doc_to_bpb_text"], doc) == (
        "Question: What is 2 + 2?\nAnswer:"
    )
    assert apply_template(config["doc_to_bpb_target"], doc) == "4"
    assert apply_template(config["doc_to_target"], doc) == "B"
    assert config["dataset_kwargs"]["revision"] == (
        "8dd06e599d20d57e83b590d497c95869a2d18781"
    )
    assert config["fewshot_config"] == {
        "sampler": "first_n",
        "target_delimiter": " ",
    }


def test_mmlu_redux_uses_pinned_subject_matched_mmlu_dev_examples():
    config = load_yaml(
        TASKS_DIR / "mmlu-redux" / "generative" / "_default_template_yaml"
    )
    task_class = config["class"]
    task = object.__new__(task_class)
    task._config = SimpleNamespace(dataset_name="abstract_algebra")
    fewshot_docs = object()

    with patch("datasets.load_dataset", return_value=fewshot_docs) as load_dataset:
        assert task.fewshot_docs() is fewshot_docs

    load_dataset.assert_called_once_with(
        "cais/mmlu",
        "abstract_algebra",
        split="dev",
        revision="c30699e8356da336a370243923dbaf21066bb9fe",
    )


def test_gpqa_bpb_resolves_shuffled_label_to_full_correct_answer():
    doc = {
        "Question": "Which process emits light?",
        "choice1": "Absorption",
        "choice2": "Fluorescence",
        "choice3": "Conduction",
        "choice4": "Convection",
        "answer": "(B)",
    }

    assert gpqa_utils.bpb_text(doc) == ("Question: Which process emits light?\nAnswer:")
    assert gpqa_utils.bpb_target(doc) == "Fluorescence"


def test_gpqa_local_data_override_is_pinned_and_preserves_online_default(
    tmp_path, monkeypatch
):
    online = {
        "class": object(),
        "dataset_path": "Idavidrein/gpqa",
        "dataset_name": "gpqa_main",
        "dataset_kwargs": {"revision": "pinned-revision"},
        "metadata": {"version": 2.2},
    }
    monkeypatch.delenv("LM_EVAL_GPQA_DATA_DIR", raising=False)

    assert configure_gpqa_dataset(online) == {
        key: value for key, value in online.items() if key != "class"
    }

    csv_path = tmp_path / "gpqa_main.csv"
    csv_path.write_text("Question,Correct Answer\n", encoding="utf-8")
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    monkeypatch.setitem(GPQA_DATA_SHA256, "gpqa_main", digest)
    monkeypatch.setenv("LM_EVAL_GPQA_DATA_DIR", str(tmp_path))

    local = configure_gpqa_dataset(online)

    assert local["dataset_path"] == "csv"
    assert local["dataset_name"] is None
    assert local["dataset_kwargs"] == {"data_files": {"train": str(csv_path.resolve())}}
    assert local["metadata"] == {
        "version": 2.2,
        "dataset_repository": "Idavidrein/gpqa",
        "dataset_revision": "633f5ee89ab8ad4522a9f850766b73f62147ffdd",
        "dataset_config": "gpqa_main",
        "local_data_file": "gpqa_main.csv",
        "local_data_sha256": digest,
    }


def test_gpqa_local_data_fails_closed_for_missing_wrong_or_metadata_config(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("LM_EVAL_GPQA_DATA_DIR", str(tmp_path))
    base = {"dataset_path": "Idavidrein/gpqa", "dataset_name": "gpqa_main"}

    with pytest.raises(FileNotFoundError, match="Pinned local GPQA file is missing"):
        configure_gpqa_dataset(base)

    (tmp_path / "gpqa_main.csv").write_text("wrong\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        configure_gpqa_dataset(base)

    with pytest.raises(ValueError, match="not an evaluable question set"):
        configure_gpqa_dataset({**base, "dataset_name": "gpqa_experts"})


def test_supergpqa_bpb_excludes_options_and_scores_full_correct_choice():
    doc = {
        "question": "Which option is correct?",
        "options": ["Alpha", "Beta", "Gamma"],
        "answer_letter": "B",
    }

    assert supergpqa_utils.bpb_text(doc) == (
        "Question: Which option is correct?\nAnswer:"
    )
    assert supergpqa_utils.bpb_target(doc) == "Beta"
    assert "A) Alpha" in supergpqa_utils.doc_to_text(doc)


def test_supergpqa_five_shot_bpb_keeps_fixed_demos_and_natural_final_query():
    doc = {
        "question": "Which option is correct?",
        "options": ["Alpha", "Beta", "Gamma"],
        "answer_letter": "B",
    }

    context = supergpqa_utils.bpb_text_five_shot(doc)

    assert context.count("Question:") == 6
    assert "A refracting telescope" in context
    assert context.endswith("Question: Which option is correct?\nAnswer:")
    assert "A) Alpha" not in context


def test_bpb_overrides_are_wired_without_replacing_original_prompts():
    configs = (
        TASKS_DIR / "commonsense_qa" / "default.yaml",
        TASKS_DIR / "winogrande" / "default.yaml",
        TASKS_DIR / "mmlu_pro" / "mmlu_pro_biology.yaml",
        TASKS_DIR / "gpqa" / "zeroshot" / "gpqa_main_zeroshot.yaml",
        TASKS_DIR / "gpqa" / "n_shot" / "gpqa_main_n_shot.yaml",
        TASKS_DIR / "supergpqa" / "supergpqa.yaml",
        TASKS_DIR / "supergpqa" / "supergpqa_five_shot.yaml",
    )

    for path in configs:
        config = load_yaml(path)
        assert config["doc_to_text"] is not None
        assert callable(config["doc_to_bpb_text"])
        assert callable(config["doc_to_bpb_target"])
