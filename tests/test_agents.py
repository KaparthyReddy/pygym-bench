from pygym import PyGymEnv
from pygym.agents import OllamaAgent
from pygym.rollout import run_episode

FENCE = "`" * 3


def test_extract_code_from_fenced_block():
    text = f"Sure!\n{FENCE}python\ndef f():\n    return 1\n{FENCE}\nDone."
    assert OllamaAgent._extract_code(text) == "def f():\n    return 1\n"


def test_extract_code_falls_back_to_bare_def():
    assert OllamaAgent._extract_code("def f():\n    return 1") == "def f():\n    return 1\n"


def test_extract_code_returns_none_without_code():
    assert OllamaAgent._extract_code("I cannot do that.") is None


def test_agent_loop_with_stubbed_model(monkeypatch, references):
    agent = OllamaAgent(model="stub")
    reply = f"{FENCE}python\n{references['sum_even']}{FENCE}"
    monkeypatch.setattr(agent, "_chat", lambda: reply)
    traj = run_episode(PyGymEnv(), agent, task_id="sum_even")
    assert traj.success
    assert [s.action["type"] for s in traj.steps] == ["edit", "run_tests", "submit"]


def test_agent_repairs_after_failing_visible_tests(monkeypatch, references):
    agent = OllamaAgent(model="stub")
    wrong = f"{FENCE}python\ndef sum_even(nums):\n    return 0\n{FENCE}"
    right = f"{FENCE}python\n{references['sum_even']}{FENCE}"
    replies = iter([wrong, right])
    monkeypatch.setattr(agent, "_chat", lambda: next(replies))
    traj = run_episode(PyGymEnv(), agent, task_id="sum_even")
    assert traj.success
    assert [s.action["type"] for s in traj.steps] == ["edit", "run_tests", "edit", "run_tests", "submit"]
