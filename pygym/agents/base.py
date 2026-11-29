from __future__ import annotations

from abc import ABC, abstractmethod


class Agent(ABC):
    """Minimal agent interface: map an observation dict to an action dict."""

    name: str = "agent"
    model: str | None = None

    def reset(self) -> None:
        """Called at the start of every episode."""

    @abstractmethod
    def act(self, obs: dict) -> dict:
        ...
