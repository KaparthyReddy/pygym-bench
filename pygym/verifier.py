from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .models import Case
from .sandbox import run_in_subprocess


@dataclass
class VerifierResult:
    passed: int
    total: int
    error: str | None = None
    failures: list[str] = field(default_factory=list)
    stdout: str = ""
    timed_out: bool = False

    @property
    def pass_fraction(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def all_passed(self) -> bool:
        return self.error is None and self.total > 0 and self.passed == self.total

    def summary(self, show_details: bool = True) -> str:
        if self.error:
            return f"Error: {self.error}"
        text = f"Passed {self.passed}/{self.total} tests."
        if show_details and self.failures:
            text += " Failures: " + " | ".join(self.failures[:3])
        return text


def verify(code: str, function_name: str, cases: tuple[Case, ...] | list[Case], timeout: float = 5.0) -> VerifierResult:
    """Run `code` against `cases` and return a structured verdict."""
    case_dicts = [asdict(c) for c in cases]
    raw = run_in_subprocess(code, function_name, case_dicts, timeout=timeout)
    results = raw.get("results", [])
    passed = sum(1 for r in results if r["ok"])
    failures = [r["error"] for r in results if not r["ok"] and r["error"]]
    total = len(case_dicts)
    return VerifierResult(
        passed=passed,
        total=total,
        error=raw.get("error"),
        failures=failures,
        stdout=raw.get("stdout", ""),
        timed_out=raw.get("timed_out", False),
    )
