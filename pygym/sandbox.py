from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

RUNNER = Path(__file__).with_name("_runner.py")
MAX_STDOUT_CHARS = 1000


def _limit_resources() -> None:
    """Best-effort CPU cap for the child process (POSIX only)."""
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    except Exception:
        pass


def _clip(text) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text[:MAX_STDOUT_CHARS]


def run_in_subprocess(
    code: str,
    function_name: str,
    cases: list[dict],
    timeout: float = 5.0,
    per_case_timeout: float = 1.0,
) -> dict:
    """Run candidate code against cases in an isolated child process.

    Returns {"error": str|None, "results": [{"ok", "error"}], "stdout": str, "timed_out": bool}.
    This is process isolation only, not a security boundary.
    """
    token = "@@PYGYM_" + secrets.token_hex(8) + "@@"
    with tempfile.TemporaryDirectory(prefix="pygym_") as tmp:
        code_path = Path(tmp) / "solution.py"
        code_path.write_text(code, encoding="utf-8")
        cmd = [sys.executable, "-I", str(RUNNER), str(code_path), function_name, token, str(per_case_timeout)]
        kwargs = {"preexec_fn": _limit_resources} if os.name == "posix" else {}
        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps(cases),
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
                **kwargs,
            )
        except subprocess.TimeoutExpired as e:
            return {"error": "timeout", "results": [], "stdout": _clip(e.stdout), "timed_out": True}

    payload = None
    visible_lines = []
    for line in proc.stdout.splitlines():
        if line.startswith(token):
            try:
                payload = json.loads(line[len(token):])
            except json.JSONDecodeError:
                payload = None
        else:
            visible_lines.append(line)

    stdout = _clip("\n".join(visible_lines).strip())
    if payload is None:
        tail = (proc.stderr or "").strip().splitlines()[-1:] or ["no result produced"]
        return {"error": f"crash: {tail[0]}"[:300], "results": [], "stdout": stdout, "timed_out": False}

    payload["stdout"] = stdout
    payload["timed_out"] = False
    return payload
