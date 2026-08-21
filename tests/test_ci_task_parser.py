from tests.utils import parser


def _write_yaml(path, content):
    path.write_text(content, encoding="utf-8")
    return str(path)


def test_parser_collapses_changed_group_hierarchy_and_covered_tasks(tmp_path):
    parent = _write_yaml(
        tmp_path / "parent.yaml",
        "group: parent\ntask:\n  - child\n",
    )
    child = _write_yaml(
        tmp_path / "child.yaml",
        "group: child\ntask:\n  - covered_task\n",
    )
    covered = _write_yaml(
        tmp_path / "covered.yaml",
        "task: covered_task\n",
    )
    independent = _write_yaml(
        tmp_path / "independent.yaml",
        "task: independent_task\n",
    )

    assert set(parser([parent, child, covered, independent])) == {
        "parent",
        "independent_task",
    }


def test_parser_preserves_changed_tasks_when_no_group_changed(tmp_path):
    first = _write_yaml(tmp_path / "first.yaml", "task: first_task\n")
    second = _write_yaml(tmp_path / "second.yaml", "task: second_task\n")

    assert set(parser([first, second])) == {"first_task", "second_task"}


def test_parser_keeps_maximal_group_when_changed_groups_overlap(tmp_path):
    complete = _write_yaml(
        tmp_path / "complete.yaml",
        "group: complete\ntask:\n  - first_task\n  - second_task\n",
    )
    subset = _write_yaml(
        tmp_path / "subset.yaml",
        "group: subset\ntask:\n  - first_task\n",
    )
    first = _write_yaml(tmp_path / "first.yaml", "task: first_task\n")
    second = _write_yaml(tmp_path / "second.yaml", "task: second_task\n")

    assert parser([complete, subset, first, second]) == ["complete"]
