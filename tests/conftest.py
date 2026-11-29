import json

import pytest

from pygym.tasks.loader import SUITE_DIR


@pytest.fixture(scope="session")
def references():
    """Map task id -> reference solution source (kept in the suite JSON files)."""
    refs = {}
    for path in sorted(SUITE_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data if isinstance(data, list) else [data]:
            refs[item["id"]] = item["reference_solution"]
    return refs
