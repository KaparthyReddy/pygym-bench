import pytest

from pygym import PyGymEnv
from pygym.agents import OracleAgent, StarterAgent
from pygym.rollout import SCHEMA, read_jsonl, run_episode, write_jsonl


def test_oracle_episode_succeeds():
    traj = run_episode(PyGymEnv(), OracleAgent(), task_id="two_sum")
    assert traj.success
    assert traj.schema == SCHEMA
    assert [s.action["type"] for s in traj.steps] == ["edit", "run_tests", "submit"]
    assert traj.total_reward == pytest.approx(0.97)


def test_starter_episode_fails():
    traj = run_episode(PyGymEnv(), StarterAgent(), task_id="two_sum")
    assert not traj.success
    assert len(traj.steps) == 1
    assert traj.total_reward == pytest.approx(-0.01)


def test_jsonl_roundtrip(tmp_path):
    env = PyGymEnv()
    trajs = [run_episode(env, OracleAgent(), task_id=t) for t in ("sum_even", "fizzbuzz")]
    path = write_jsonl(trajs, tmp_path / "nested" / "out.jsonl")
    rows = read_jsonl(path)
    assert len(rows) == 2
    assert rows[0]["task_id"] == "sum_even"
    assert rows[0]["num_steps"] == 3
    assert rows[0]["steps"][0]["action"]["type"] == "edit"
