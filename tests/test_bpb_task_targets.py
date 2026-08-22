from pathlib import Path

from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.tasks.commonsense_qa import utils as commonsense_qa_utils
from lm_eval.tasks.gpqa.zeroshot import utils as gpqa_utils
from lm_eval.tasks.mmlu_pro import utils as mmlu_pro_utils
from lm_eval.tasks.supergpqa import utils as supergpqa_utils
from lm_eval.tasks.winogrande import preprocess_winogrande as winogrande_utils


TASKS_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks"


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
