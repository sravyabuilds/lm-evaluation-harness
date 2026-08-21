import os

from lm_eval.tasks._yaml_loader import load_yaml


# {{{CI}}}
# This is the path where the output for the changed files for the tasks folder is stored
# FILE_PATH = file_path = ".github/outputs/tasks_all_changed_and_modified_files.txt"


# reads a text file and returns a list of words
# used to read the output of the changed txt from tj-actions/changed-files
def load_changed_files(file_path: str) -> list[str]:
    with open(file_path, encoding="utf-8") as f:
        content = f.read()
        words_list = list(content.split())
    return words_list


# checks the txt file for list of changed files.
# if file ends with .yaml then check yaml and load the config.
# if the config task is a string, it's a task config.
# if the config task is a list, it's a group config.
def parser(full_path: list[str]) -> list[str]:
    tasks = set()
    groups = {}
    for x in full_path:
        if x.endswith(".yaml") and os.path.exists(x):
            config = load_yaml(x, resolve_func=False)
            if isinstance(config["task"], str):
                tasks.add(config["task"])
            elif isinstance(config["task"], list):
                groups[config["group"]] = config["task"]

    referenced_groups = {
        item
        for members in groups.values()
        for item in members
        if isinstance(item, str) and item in groups
    }
    top_level_groups = set(groups) - referenced_groups

    def group_tasks(group_name: str, seen: set[str]) -> set[str]:
        if group_name in seen:
            return set()
        seen.add(group_name)

        leaves = set()
        for item in groups[group_name]:
            if isinstance(item, str):
                if item in groups:
                    leaves.update(group_tasks(item, seen))
                else:
                    leaves.add(item)
            elif isinstance(item, dict):
                nested_group = item.get("group")
                nested_tasks = item.get("task", [])
                if isinstance(nested_group, str) and isinstance(nested_tasks, list):
                    groups.setdefault(nested_group, nested_tasks)
                    leaves.update(group_tasks(nested_group, seen))
        return leaves

    group_leaf_tasks = {
        group_name: group_tasks(group_name, set()) for group_name in top_level_groups
    }
    maximal_groups = {
        group_name
        for group_name, leaves in group_leaf_tasks.items()
        if not any(
            leaves < other_leaves
            or (leaves == other_leaves and group_name > other_group)
            for other_group, other_leaves in group_leaf_tasks.items()
            if other_group != group_name
        )
    }
    covered_tasks = set().union(
        *(group_leaf_tasks[group_name] for group_name in maximal_groups)
    )

    # Loading a changed group alongside its changed leaves makes TaskManager
    # reject the request as a duplicate. The group already exercises those
    # leaves, so keep only top-level groups and independently changed tasks.
    return list(maximal_groups | (tasks - covered_tasks))


def new_tasks() -> list[str] | None:
    FILENAME = ".github/outputs/tasks_all_changed_and_modified_files.txt"
    if os.path.exists(FILENAME):
        # If tasks folder has changed then we get the list of files from FILENAME
        # and parse the yaml files to get the task names.
        return parser(load_changed_files(FILENAME))
    if os.getenv("API") is not None:
        # Or if API has changed then we set the ENV variable API to True
        # and run  given tasks.
        return ["arc_easy", "hellaswag", "piqa", "wikitext"]
    # if both not true just do arc_easy
    return None
