from __future__ import annotations

import re

import requests

from .base import Agent

FENCE = "`" * 3
CODE_RE = re.compile(FENCE + r"(?:python|py)?[ \t]*\n(.*?)" + FENCE, re.DOTALL)
PASSED_RE = re.compile(r"Passed (\d+)/(\d+)")

SYSTEM_PROMPT = (
    "You are an expert Python programmer. You solve one function-writing task at a time. "
    "Always reply with the COMPLETE function in a single " + FENCE + "python code block, "
    "with no extra commentary and no test code."
)


class OllamaAgent(Agent):
    """LLM agent backed by a local Ollama model (free, no API keys).

    A small scaffold drives the loop: edit -> run_tests -> (fix | submit).
    The model writes and repairs code, and the scaffold decides when to test and submit.
    """

    def __init__(
        self,
        model: str = "llama3.2",
        host: str = "http://localhost:11434",
        temperature: float = 0.2,
        request_timeout: float = 180.0,
    ) -> None:
        self.model = model
        self.name = f"ollama:{model}"
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.request_timeout = request_timeout
        self.reset()

    def reset(self) -> None:
        self._messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self._phase = "edit"
        self._first = True

    # ----- policy -----
    def act(self, obs: dict) -> dict:
        if obs["steps_left"] <= 1:
            return {"type": "submit"}

        if self._phase == "edit":
            if self._first:
                user = (
                    f"{obs['prompt']}\n\nFunction name: {obs['function_name']}\n"
                    f"Starter code:\n{FENCE}python\n{obs['current_code']}{FENCE}\n"
                    "Write the complete function."
                )
                self._first = False
            else:
                user = (
                    f"Feedback on your last attempt:\n{obs['feedback']}\n\n"
                    f"Fix your solution. Reply with the complete function in one {FENCE}python code block."
                )
            self._messages.append({"role": "user", "content": user})
            reply = self._chat()
            self._messages.append({"role": "assistant", "content": reply})
            code = self._extract_code(reply)
            if code is None:
                return {"type": "edit", "code": ""}  # invalid on purpose: env penalises it
            self._phase = "test"
            return {"type": "edit", "code": code}

        if self._phase == "test":
            self._phase = "review"
            return {"type": "run_tests"}

        # phase == "review": look at the visible-test feedback
        match = PASSED_RE.search(obs["feedback"])
        all_ok = bool(match) and match.group(1) == match.group(2) and "Error" not in obs["feedback"]
        if all_ok:
            return {"type": "submit"}
        self._phase = "edit"
        return self.act(obs)

    # ----- helpers -----
    def _chat(self) -> str:
        try:
            resp = requests.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": self._messages,
                    "stream": False,
                    "options": {"temperature": self.temperature},
                },
                timeout=self.request_timeout,
            )
            resp.raise_for_status()
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.host}. Start it with `ollama serve` "
                f"and make sure the model exists (`ollama list`)."
            ) from e
        return resp.json()["message"]["content"]

    @staticmethod
    def _extract_code(text: str) -> str | None:
        blocks = CODE_RE.findall(text)
        if blocks:
            return blocks[-1].strip() + "\n"
        if "def " in text:
            return text[text.index("def "):].strip() + "\n"
        return None
