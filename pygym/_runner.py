"""Executed in a child process by sandbox.py. Do not import this module directly.

argv: <code_path> <function_name> <token> <per_case_timeout>
stdin: JSON list of {"args": [...], "expected": ...}
The result is printed as a single line prefixed with a random token so that
stray prints from candidate code cannot be mistaken for the verdict.
"""
import json
import signal
import sys


class _CaseTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _CaseTimeout()


def _emit(token, payload):
    sys.stdout.write("\n" + token + json.dumps(payload) + "\n")
    sys.stdout.flush()


def _norm(value):
    try:
        return json.loads(json.dumps(value))
    except Exception:
        return repr(value)


def main():
    code_path, fn_name, token, per_case = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])

    ns = {"__name__": "solution"}
    try:
        with open(code_path, encoding="utf-8") as f:
            source = f.read()
        exec(compile(source, "solution.py", "exec"), ns)
    except BaseException as e:  # includes SystemExit from candidate code
        _emit(token, {"error": f"load_error: {type(e).__name__}: {e}"[:300], "results": []})
        return

    fn = ns.get(fn_name)
    if not callable(fn):
        _emit(token, {"error": f"missing_function: {fn_name}", "results": []})
        return

    try:
        cases = json.loads(sys.stdin.read())
    except Exception as e:
        _emit(token, {"error": f"bad_cases: {e}"[:300], "results": []})
        return

    use_alarm = hasattr(signal, "setitimer")
    if use_alarm:
        signal.signal(signal.SIGALRM, _on_alarm)

    results = []
    for case in cases:
        ok, err = False, None
        try:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, per_case)
            actual = _norm(fn(*case["args"]))
            expected = _norm(case["expected"])
            ok = actual == expected
            if not ok:
                err = f"args={case['args']!r} expected={expected!r} got={actual!r}"[:300]
        except _CaseTimeout:
            err = f"args={case['args']!r} case_timeout"[:300]
        except BaseException as e:
            err = f"args={case['args']!r} {type(e).__name__}: {e}"[:300]
        finally:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
        results.append({"ok": ok, "error": err})

    _emit(token, {"error": None, "results": results})


if __name__ == "__main__":
    main()
