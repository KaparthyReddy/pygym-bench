from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA = "pygym.trajectory.v1"


@dataclass
class StepRecord:
    t: int
    action: dict
    feedback: str
    reward: float
    terminated: bool
    truncated: bool
    info: dict = field(default_factory=dict)


@dataclass
class Trajectory:
    task_id: str
    difficulty: str
    agent: str
    model: str | None
    success: bool
    total_reward: float
    steps: list[StepRecord]
    final_code: str
    schema: str = SCHEMA

    def to_dict(self) -> dict:
        d = asdict(self)
        d["num_steps"] = len(self.steps)
        return d


def run_episode(env, agent, task_id: str | None = None, seed: int | None = None) -> Trajectory:
    """Run one episode and return the full trajectory (this is the shared JSONL schema)."""
    obs, info = env.reset(task_id=task_id, seed=seed)
    agent.reset()
    steps: list[StepRecord] = []
    total = 0.0
    last_info: dict = info
    terminated = truncated = False

    while not (terminated or truncated):
        action = agent.act(obs)
        obs, reward, terminated, truncated, last_info = env.step(action)
        total += reward
        steps.append(
            StepRecord(
                t=len(steps) + 1,
                action=action,
                feedback=obs["feedback"],
                reward=round(reward, 4),
                terminated=terminated,
                truncated=truncated,
                info=last_info,
            )
        )

    return Trajectory(
        task_id=env.task.id,
        difficulty=env.task.difficulty,
        agent=getattr(agent, "name", type(agent).__name__),
        model=getattr(agent, "model", None),
        success=bool(last_info.get("success", False)),
        total_reward=round(total, 4),
        steps=steps,
        final_code=env.code,
    )


def write_jsonl(trajectories: list[Trajectory], path: str | Path, append: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", encoding="utf-8") as f:
        for traj in trajectories:
            f.write(json.dumps(traj.to_dict()) + "\n")
    return path


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
