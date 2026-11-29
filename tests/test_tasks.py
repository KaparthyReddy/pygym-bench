import pytest

from pygym import load_tasks, verify
from pygym.tasks import get_task

TASKS = load_tasks()


def test_suite_is_nonempty_and_ids_are_unique():
    ids = [t.id for t in TASKS]
    assert len(ids) >= 12
    assert len(ids) == len(set(ids))


def test_difficulty_filter():
    hard = load_tasks(difficulty="hard")
    assert hard
    assert all(t.difficulty == "hard" for t in hard)


def test_get_task_unknown_raises():
    with pytest.raises(KeyError):
        get_task("does_not_exist")


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_reference_solution_passes_all_tests(task, references):
    code = references[task.id]
    for name, cases in (("visible", task.visible_tests), ("hidden", task.hidden_tests)):
        result = verify(code, task.function_name, cases)
        assert result.all_passed, f"{task.id} ({name}): {result.summary()}"


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_starter_code_fails_hidden_tests(task):
    result = verify(task.starter_code, task.function_name, task.hidden_tests)
    assert not result.all_passed


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_hidden_tests_do_not_leak_visible_ones(task):
    assert task.visible_tests and task.hidden_tests
    for case in task.visible_tests:
        assert case not in task.hidden_tests
    assert len(task.hidden_tests) >= len(task.visible_tests)
