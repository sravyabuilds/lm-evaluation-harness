from pathlib import Path

import pytest

from lm_eval.tasks._yaml_loader import load_yaml


@pytest.mark.parametrize("task", ["humaneval", "humaneval_plus"])
def test_humaneval_generation_prompt_has_no_target_delimiter(task):
    task_dir = Path("lm_eval/tasks/humaneval")
    config = load_yaml(task_dir / f"{task}.yaml", resolve_func=False)

    assert config["target_delimiter"] == ""
