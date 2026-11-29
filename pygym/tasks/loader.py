from __future__ import annotations

import json
from pathlib import Path

from ..models import Task

SUITE_DIR = Path(__file__).parent / "suite"


def load_tasks(suite_dir: str | Path | None = None, difficulty: str | None = None) -> list[Task]:
    directory = Path(suite_dir) if suite_dir else SUITE_DIR
    tasks: list[Task] = []
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else [data]
        tasks.extend(Task.from_dict(item) for item in items)
    if difficulty:
        tasks = [t for t in tasks if t.difficulty == difficulty]
    return tasks


def get_task(task_id: str) -> Task:
    for task in load_tasks():
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown task id: {task_id}")
