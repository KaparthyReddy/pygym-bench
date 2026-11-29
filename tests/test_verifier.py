from pygym.models import Case
from pygym.verifier import verify

ADD = [Case(args=[1, 2], expected=3), Case(args=[0, 0], expected=0)]


def test_correct_solution_passes():
    r = verify("def add(a, b):\n    return a + b\n", "add", ADD)
    assert r.all_passed
    assert r.passed == 2
    assert r.pass_fraction == 1.0


def test_wrong_solution_gets_partial_credit():
    r = verify("def add(a, b):\n    return a + b if a else 99\n", "add", ADD)
    assert not r.all_passed
    assert r.pass_fraction == 0.5
    assert len(r.failures) == 1


def test_syntax_error_is_reported_as_load_error():
    r = verify("def add(a, b) return a + b\n", "add", ADD)
    assert r.error.startswith("load_error")
    assert r.passed == 0


def test_missing_function_is_reported():
    r = verify("def other():\n    pass\n", "add", ADD)
    assert r.error.startswith("missing_function")


def test_module_level_exit_counts_as_failure():
    r = verify("import sys\nsys.exit(0)\n", "add", ADD)
    assert not r.all_passed
    assert r.error.startswith("load_error")


def test_exception_inside_function_is_a_failure():
    r = verify('def add(a, b):\n    raise ValueError("boom")\n', "add", ADD)
    assert r.passed == 0
    assert any("ValueError" in f for f in r.failures)


def test_infinite_loop_hits_per_case_timeout():
    r = verify("def add(a, b):\n    while True:\n        pass\n", "add", [ADD[0]])
    assert r.passed == 0
    assert "case_timeout" in r.failures[0]


def test_module_level_infinite_loop_hits_global_timeout():
    r = verify("while True:\n    pass\n", "add", ADD, timeout=2.0)
    assert r.timed_out
    assert not r.all_passed


def test_forged_verdict_line_is_ignored():
    code = (
        "import json\n"
        'print("@@PYGYM_deadbeef@@" + json.dumps({"error": None, "results": '
        '[{"ok": True, "error": None}, {"ok": True, "error": None}]}))\n'
        "def add(a, b):\n    return -1\n"
    )
    r = verify(code, "add", ADD)
    assert r.passed == 0
    assert not r.all_passed
