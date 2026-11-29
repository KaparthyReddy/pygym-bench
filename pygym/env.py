from __future__ import annotations

import random

from .models import Task
from .reward import INVALID_ACTION, STEP_COST, TRUNCATION_PENALTY, outcome_reward
from .tasks import load_tasks
from .verifier import verify


class PyGymEnv:
    """Gym-style environment: the agent writes a Python function, tests it, and submits.

    Observation: dict with task_id, prompt, function_name, current_code, feedback, steps_left.
    Actions: {"type": "edit", "code": str} | {"type": "run_tests"} | {"type": "submit"}
    """

    def __init__(self, tasks: list[Task] | None = None, max_steps: int = 6, timeout: float = 5.0):
        self.tasks = tasks if tasks is not None else load_tasks()
        if not self.tasks:
            raise ValueError("No tasks loaded.")
        self._by_id = {t.id: t for t in self.tasks}
        self.max_steps = max_steps
        self.timeout = timeout
        self._rng = random.Random()
        self.task: Task | None = None
        self.code = ""
        self.steps = 0
        self.done = True

    def reset(self, task_id: str | None = None, seed: int | None = None):
        if seed is not None:
            self._rng.seed(seed)
        self.task = self._by_id[task_id] if task_id else self._rng.choice(self.tasks)
        self.code = self.task.starter_code
        self.steps = 0
        self.done = False
        info = {"task_id": self.task.id, "difficulty": self.task.difficulty}
        return self._obs("Episode started. Use an `edit` action to write your solution."), info

    def step(self, action: dict):
        if self.task is None or self.done:
            raise RuntimeError("Call reset() before step().")

        self.steps += 1
        reward = STEP_COST
        terminated = False
        info: dict = {}
        kind = action.get("type") if isinstance(action, dict) else None
        info["action_type"] = kind

        if kind == "edit":
            code = action.get("code")
            if isinstance(code, str) and code.strip():
                self.code = code
                feedback = "Code updated."
            else:
                reward, feedback = INVALID_ACTION, "Invalid edit: `code` must be a non-empty string."
                info["invalid"] = True
        elif kind == "run_tests":
            res = verify(self.code, self.task.function_name, self.task.visible_tests, self.timeout)
            feedback = "Visible tests: " + res.summary()
            info["visible_pass_fraction"] = res.pass_fraction
        elif kind == "submit":
            res = verify(self.code, self.task.function_name, self.task.hidden_tests, self.timeout)
            reward += outcome_reward(res)
            terminated = True
            feedback = f"Submitted. Hidden tests passed: {res.passed}/{res.total}."
            info.update(success=res.all_passed, hidden_pass_fraction=res.pass_fraction, verifier_error=res.error)
        else:
            reward, feedback = INVALID_ACTION, "Unknown action. Use edit, run_tests or submit."
            info["invalid"] = True

        truncated = (not terminated) and self.steps >= self.max_steps
        if truncated:
            reward += TRUNCATION_PENALTY
            feedback += " Out of steps."
            info["success"] = False

        self.done = terminated or truncated
        return self._obs(feedback), reward, terminated, truncated, info

    def _obs(self, feedback: str) -> dict:
        t = self.task
        return {
            "task_id": t.id,
            "prompt": t.prompt,
            "function_name": t.function_name,
            "current_code": self.code,
            "feedback": feedback,
            "steps_left": self.max_steps - self.steps,
        }
