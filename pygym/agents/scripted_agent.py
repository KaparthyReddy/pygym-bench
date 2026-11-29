from __future__ import annotations

import json

from ..tasks.loader import SUITE_DIR
from .base import Agent


class StarterAgent(Agent):
    """Floor baseline: submits the starter code untouched. Should score ~0."""

    name = "starter"

    def act(self, obs: dict) -> dict:
        return {"type": "submit"}


class OracleAgent(Agent):
    """Ceiling baseline: reads the hidden reference solution from the suite files.

    Used to sanity-check the environment and verifier. It should score ~1.0 on every task.
    """

    name = "oracle"

    def __init__(self) -> None:
        self._refs: dict[str, str] = {}
        for path in sorted(SUITE_DIR.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            for item in data if isinstance(data, list) else [data]:
                self._refs[item["id"]] = item["reference_solution"]
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def act(self, obs: dict) -> dict:
        script = [
            {"type": "edit", "code": self._refs[obs["task_id"]]},
            {"type": "run_tests"},
            {"type": "submit"},
        ]
        action = script[min(self._i, len(script) - 1)]
        self._i += 1
        return action
