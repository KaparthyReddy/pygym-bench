#!/usr/bin/env python3
"""Run an agent over the PyGym task suite and save trajectories as JSONL."""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

from pygym import PyGymEnv, load_tasks
from pygym.agents import OllamaAgent, OracleAgent, StarterAgent
from pygym.rollout import run_episode, write_jsonl


def build_agent(args):
    if args.agent == "oracle":
        return OracleAgent()
    if args.agent == "starter":
        return StarterAgent()
    return OllamaAgent(model=args.model, host=args.host, temperature=args.temperature)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", choices=["oracle", "starter", "ollama"], default="oracle")
    p.add_argument("--model", default="llama3.2", help="Ollama model name (see `ollama list`)")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--difficulty", choices=["easy", "medium", "hard"])
    p.add_argument("--tasks", help="comma-separated task ids")
    p.add_argument("--episodes", type=int, default=1, help="episodes per task")
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--out", help="output JSONL path (default: runs/<agent>_<timestamp>.jsonl)")
    args = p.parse_args()

    tasks = load_tasks(difficulty=args.difficulty)
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = [t for t in tasks if t.id in wanted]
    if not tasks:
        raise SystemExit("No tasks selected.")

    env = PyGymEnv(tasks=tasks, max_steps=args.max_steps)
    agent = build_agent(args)

    trajectories = []
    for task in tasks:
        for _ in range(args.episodes):
            traj = run_episode(env, agent, task_id=task.id)
            trajectories.append(traj)
            status = "PASS" if traj.success else "FAIL"
            print(f"{task.id:<34}{task.difficulty:<8}{status}  reward={traj.total_reward:+.2f}  steps={len(traj.steps)}")

    by_diff = defaultdict(list)
    for t in trajectories:
        by_diff[t.difficulty].append(t)
    print("\n=== Summary ===")
    for diff in ("easy", "medium", "hard"):
        group = by_diff.get(diff)
        if group:
            wins = sum(t.success for t in group)
            print(f"{diff:<8}{wins}/{len(group)} solved   mean reward {sum(t.total_reward for t in group) / len(group):+.3f}")
    wins = sum(t.success for t in trajectories)
    mean_r = sum(t.total_reward for t in trajectories) / len(trajectories)
    print(f"{'overall':<8}{wins}/{len(trajectories)} solved   mean reward {mean_r:+.3f}")

    out = Path(args.out) if args.out else Path("runs") / f"{agent.name.replace(':', '-')}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    write_jsonl(trajectories, out)
    print(f"\nTrajectories saved to {out}")


if __name__ == "__main__":
    main()
