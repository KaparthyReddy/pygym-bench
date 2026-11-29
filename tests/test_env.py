import pytest

from pygym import PyGymEnv
from pygym.reward import INVALID_ACTION, STEP_COST, TRUNCATION_PENALTY


def test_step_before_reset_raises():
    env = PyGymEnv()
    with pytest.raises(RuntimeError):
        env.step({"type": "submit"})


def test_reset_returns_observation_and_info():
    env = PyGymEnv()
    obs, info = env.reset(task_id="two_sum")
    assert obs["task_id"] == "two_sum"
    assert obs["steps_left"] == 6
    assert "def two_sum" in obs["current_code"]
    assert info["difficulty"] == "medium"


def test_seeded_reset_is_reproducible():
    a, b = PyGymEnv(), PyGymEnv()
    assert a.reset(seed=7)[1]["task_id"] == b.reset(seed=7)[1]["task_id"]


def test_reference_solution_earns_full_reward(references):
    env = PyGymEnv()
    env.reset(task_id="fizzbuzz")
    env.step({"type": "edit", "code": references["fizzbuzz"]})
    _, reward, terminated, truncated, info = env.step({"type": "submit"})
    assert terminated and not truncated
    assert info["success"] is True
    assert reward == pytest.approx(STEP_COST + 1.0)


def test_submitting_starter_code_fails():
    env = PyGymEnv()
    env.reset(task_id="sum_even")
    _, reward, terminated, _, info = env.step({"type": "submit"})
    assert terminated
    assert info["success"] is False
    assert reward == pytest.approx(STEP_COST)


def test_run_tests_gives_feedback_without_ending(references):
    env = PyGymEnv()
    env.reset(task_id="sum_even")
    env.step({"type": "edit", "code": references["sum_even"]})
    obs, reward, terminated, truncated, _ = env.step({"type": "run_tests"})
    assert "Passed 2/2" in obs["feedback"]
    assert not terminated and not truncated
    assert reward == pytest.approx(STEP_COST)


@pytest.mark.parametrize("bad", [{"type": "dance"}, "nonsense", {"type": "edit", "code": "   "}])
def test_invalid_actions_are_penalised(bad):
    env = PyGymEnv()
    env.reset(task_id="sum_even")
    _, reward, terminated, _, info = env.step(bad)
    assert reward == pytest.approx(INVALID_ACTION)
    assert not terminated
    assert info["invalid"] is True


def test_running_out_of_steps_truncates():
    env = PyGymEnv(max_steps=2)
    env.reset(task_id="sum_even")
    env.step({"type": "run_tests"})
    _, reward, terminated, truncated, info = env.step({"type": "run_tests"})
    assert truncated and not terminated
    assert info["success"] is False
    assert reward == pytest.approx(STEP_COST + TRUNCATION_PENALTY)


def test_step_after_episode_end_raises():
    env = PyGymEnv()
    env.reset(task_id="sum_even")
    env.step({"type": "submit"})
    with pytest.raises(RuntimeError):
        env.step({"type": "run_tests"})
