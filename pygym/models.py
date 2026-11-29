from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Case:
    """One input/expected-output pair for a task function."""

    args: list[Any]
    expected: Any


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    difficulty: str
    prompt: str
    function_name: str
    starter_code: str
    visible_tests: tuple[Case, ...]
    hidden_tests: tuple[Case, ...]

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        def cases(items):
            return tuple(Case(args=list(c["args"]), expected=c["expected"]) for c in items)

        return cls(
            id=d["id"],
            title=d["title"],
            difficulty=d.get("difficulty", "easy"),
            prompt=d["prompt"],
            function_name=d["function_name"],
            starter_code=d.get("starter_code", ""),
            visible_tests=cases(d["visible_tests"]),
            hidden_tests=cases(d["hidden_tests"]),
        )
