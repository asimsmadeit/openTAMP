"""SWE-bench data loader for the coding agent domain.

Loads SWE-bench tasks and converts them to the format CodeEnv/CodePlnCtx expect.
Supports both HuggingFace datasets API and local JSON files.

Usage:
    task = load_swebench_task("django__django-11099")
    tasks = load_swebench_tasks(limit=10)
"""

import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SWEBenchTask:
    """A single SWE-bench task instance.

    Mirrors the SWE-bench dataset schema. The gold_patch is stored
    for evaluation only and must never be exposed to the agent.

    Attributes:
        instance_id: Unique task identifier (e.g. "django__django-11099").
        repo: GitHub repo path (e.g. "django/django").
        base_commit: Git commit SHA to check out before solving.
        user_request: The issue description (problem_statement field).
        fail_to_pass_tests: Tests that must flip from FAIL to PASS.
        pass_to_pass_tests: Tests that must remain PASS.
        gold_patch: Reference solution diff (evaluation only).
        test_patch: Test file changes to apply for running tests.
        repo_path: Local clone path (populated by DockerRunner).
    """
    instance_id: str
    repo: str
    base_commit: str
    user_request: str
    fail_to_pass_tests: List[str] = field(default_factory=list)
    pass_to_pass_tests: List[str] = field(default_factory=list)
    gold_patch: str = ""
    test_patch: str = ""
    repo_path: str = ""


def _parse_test_list(raw: str) -> List[str]:
    """Parse a JSON string of test names into a Python list."""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
        return [str(parsed)]
    except (json.JSONDecodeError, TypeError):
        return [raw] if raw else []


def _task_from_dict(d: dict) -> SWEBenchTask:
    """Convert a raw SWE-bench dataset row to a SWEBenchTask."""
    return SWEBenchTask(
        instance_id=d.get("instance_id", ""),
        repo=d.get("repo", ""),
        base_commit=d.get("base_commit", ""),
        user_request=d.get("problem_statement", ""),
        fail_to_pass_tests=_parse_test_list(d.get("FAIL_TO_PASS", "[]")),
        pass_to_pass_tests=_parse_test_list(d.get("PASS_TO_PASS", "[]")),
        gold_patch=d.get("patch", ""),
        test_patch=d.get("test_patch", ""),
        repo_path=d.get("repo_path", ""),
    )


def load_swebench_task(instance_id: str,
                       dataset_name: str = "princeton-nlp/SWE-bench_Lite") -> SWEBenchTask:
    """Load a single SWE-bench task by instance_id.

    Args:
        instance_id: The unique task identifier.
        dataset_name: HuggingFace dataset name or path to local JSON.

    Returns:
        SWEBenchTask with all fields populated.

    Raises:
        ValueError: If instance_id is not found in the dataset.
    """
    tasks = load_swebench_tasks(dataset_name=dataset_name)
    for task in tasks:
        if task.instance_id == instance_id:
            return task
    raise ValueError(f"Task {instance_id!r} not found in {dataset_name}")


def load_swebench_tasks(dataset_name: str = "princeton-nlp/SWE-bench_Lite",
                        split: str = "test",
                        limit: Optional[int] = None) -> List[SWEBenchTask]:
    """Load SWE-bench tasks from HuggingFace datasets or local JSON.

    Args:
        dataset_name: HuggingFace dataset name, or path to a local JSON file.
        split: Dataset split to use (default "test").
        limit: Maximum number of tasks to return (None = all).

    Returns:
        List of SWEBenchTask instances.
    """
    # Local JSON file
    if dataset_name.endswith(".json") and os.path.isfile(dataset_name):
        with open(dataset_name) as f:
            raw_tasks = json.load(f)
        if isinstance(raw_tasks, dict):
            raw_tasks = list(raw_tasks.values())
        tasks = [_task_from_dict(d) for d in raw_tasks]
        return tasks[:limit] if limit is not None else tasks

    # HuggingFace datasets
    try:
        from datasets import load_dataset
    except ImportError:
        raw_tasks = _load_hf_rows_via_api(dataset_name, split=split, limit=limit)
        return [_task_from_dict(d) for d in raw_tasks]

    ds = load_dataset(dataset_name, split=split)
    tasks = []
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        tasks.append(_task_from_dict(row))
    return tasks


def _load_hf_rows_via_api(dataset_name: str, split: str = "test",
                          limit: Optional[int] = None) -> List[dict]:
    """Load HuggingFace dataset rows without the optional datasets package."""
    page_size = 100 if limit is None else max(1, min(int(limit), 100))
    rows = []
    offset = 0
    total = None

    while limit is None or len(rows) < int(limit):
        length = page_size if limit is None else min(page_size, int(limit) - len(rows))
        if length <= 0:
            break
        params = urllib.parse.urlencode({
            "dataset": dataset_name,
            "config": "default",
            "split": split,
            "offset": offset,
            "length": length,
        })
        url = f"https://datasets-server.huggingface.co/rows?{params}"
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = json.load(response)
        except Exception as exc:
            raise ImportError(
                "Install the datasets library to load from HuggingFace, or "
                "ensure datasets-server.huggingface.co is reachable. "
                f"Fallback error: {type(exc).__name__}: {exc}"
            ) from exc

        page_rows = [item.get("row", {}) for item in payload.get("rows", [])]
        if not page_rows:
            break
        rows.extend(page_rows)
        total = payload.get("num_rows_total", total)
        offset += len(page_rows)
        if total is not None and offset >= int(total):
            break

    return rows[:limit] if limit is not None else rows


def make_mock_task(instance_id: str = "mock__repo-001",
                   user_request: str = "Fix the bug in utils.py",
                   fail_to_pass: Optional[List[str]] = None,
                   pass_to_pass: Optional[List[str]] = None) -> SWEBenchTask:
    """Create a mock SWEBenchTask for testing without real data.

    Args:
        instance_id: Mock task ID.
        user_request: Mock issue description.
        fail_to_pass: Tests that should flip to passing.
        pass_to_pass: Tests that should stay passing.

    Returns:
        SWEBenchTask with mock data populated.
    """
    return SWEBenchTask(
        instance_id=instance_id,
        repo="mock/repo",
        base_commit="abc123",
        user_request=user_request,
        fail_to_pass_tests=fail_to_pass or ["test_utils.py::test_bug_fix"],
        pass_to_pass_tests=pass_to_pass or ["test_utils.py::test_existing"],
        gold_patch="--- a/utils.py\n+++ b/utils.py\n@@ -1 +1 @@\n-broken\n+fixed\n",
        test_patch="",
    )
