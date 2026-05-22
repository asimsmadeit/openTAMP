"""Validate code-domain trace collection artifacts."""

import argparse
import json
import sys
from pathlib import Path


def check_code_data(run_dir):
    """Return a validation report for a collected code-domain run."""
    run_path = Path(run_dir)
    manifest_path = run_path / "manifest.json"
    events_path = run_path / "events.jsonl"
    episodes_path = run_path / "episodes.jsonl"
    errors = []

    manifest = _read_json(manifest_path, errors, "manifest")
    events = _read_jsonl(events_path, errors)
    episodes = _read_optional_jsonl(episodes_path, errors)
    artifact_dir = Path(manifest.get("artifacts_dir", run_path / "artifacts"))
    artifact_index = _load_artifact_index(artifact_dir, errors)

    task_ids = set()
    action_counts = {}
    artifact_refs = []
    for idx, event in enumerate(events):
        action = event.get("action_name")
        task_id = event.get("task_id")
        if task_id:
            task_ids.add(task_id)
        action_counts[action or "missing"] = action_counts.get(action or "missing", 0) + 1
        _check_event_schema(idx, event, errors)
        artifact_refs.extend(_artifact_refs(event))

    for artifact_id in artifact_refs:
        record = artifact_index.get(artifact_id)
        if record is None:
            errors.append(f"artifact {artifact_id!r} referenced by event but missing from index")
            continue
        payload_path = Path(record.get("path", ""))
        if not payload_path.exists():
            errors.append(f"artifact {artifact_id!r} payload missing: {payload_path}")

    for failure in manifest.get("failures", []) or []:
        if not failure.get("task_id") or not failure.get("stage") or not failure.get("reason"):
            errors.append(f"failure record is missing task_id/stage/reason: {failure!r}")

    episode_status_counts = {}
    episode_task_ids = set()
    for idx, episode in enumerate(episodes):
        _check_episode_schema(idx, episode, errors)
        task_id = episode.get("task_id")
        if task_id:
            episode_task_ids.add(task_id)
        status = episode.get("status", "missing")
        episode_status_counts[status] = episode_status_counts.get(status, 0) + 1

    if episodes:
        missing_episode_tasks = task_ids - episode_task_ids
        if missing_episode_tasks:
            errors.append(
                "events contain task ids missing from episodes: "
                + ", ".join(sorted(missing_episode_tasks))
            )
        tasks_total = manifest.get("tasks_total")
        if tasks_total is not None and len(episodes) != tasks_total:
            errors.append(
                f"episodes count {len(episodes)} does not match tasks_total {tasks_total}"
            )

    return {
        "run_id": manifest.get("run_id", run_path.name),
        "tasks_total": manifest.get("tasks_total", 0),
        "tasks_solved": manifest.get("tasks_solved", 0),
        "tasks_failed": manifest.get("tasks_failed", 0),
        "task_ids": sorted(task_ids),
        "events": len(events),
        "events_by_action": action_counts,
        "episodes": len(episodes),
        "episodes_by_status": episode_status_counts,
        "artifact_refs": len(artifact_refs),
        "artifact_index_entries": len(artifact_index),
        "errors": errors,
        "ok": not errors,
    }


def _check_event_schema(idx, event, errors):
    action = event.get("action_name")
    if not action:
        errors.append(f"event {idx} missing action_name")
        return
    if not event.get("task_id"):
        errors.append(f"event {idx} missing task_id")

    if action == "localize":
        outcome = event.get("outcome") or {}
        if outcome.get("success"):
            if not event.get("candidate_files"):
                errors.append(f"event {idx} localize success missing candidate_files")
            if not event.get("selected_file"):
                errors.append(f"event {idx} localize success missing selected_file")
    elif action == "repair":
        outcome = event.get("outcome") or {}
        if outcome.get("patch_applied"):
            if not event.get("selected_file"):
                errors.append(f"event {idx} repair patch_applied missing selected_file")
            if not event.get("patch_artifact_id"):
                errors.append(f"event {idx} repair patch_applied missing patch_artifact_id")
    elif action == "validate":
        if "all_tests_pass" not in event:
            errors.append(f"event {idx} validate missing all_tests_pass")
        if event.get("test_results") is None:
            errors.append(f"event {idx} validate missing test_results")


def _check_episode_schema(idx, episode, errors):
    if not episode.get("task_id"):
        errors.append(f"episode {idx} missing task_id")
    if not episode.get("attempt_id"):
        errors.append(f"episode {idx} missing attempt_id")
    status = episode.get("status")
    if status not in {"solved", "failed"}:
        errors.append(f"episode {idx} has invalid status: {status!r}")
    start_idx = episode.get("event_start_idx")
    end_idx = episode.get("event_end_idx")
    if not isinstance(start_idx, int) or not isinstance(end_idx, int):
        errors.append(f"episode {idx} missing integer event bounds")
    elif end_idx < start_idx:
        errors.append(f"episode {idx} has negative event range")
    if status == "failed":
        failure = episode.get("failure")
        if not isinstance(failure, dict) or not failure.get("stage") or not failure.get("reason"):
            errors.append(f"episode {idx} failed without stage/reason failure record")


def _artifact_refs(event):
    refs = []
    for key, value in event.items():
        if key.endswith("_artifact_id") and value:
            refs.append(value)
    return refs


def _load_artifact_index(artifact_dir, errors):
    index_path = artifact_dir / "index.jsonl"
    if not index_path.exists():
        errors.append(f"artifact index missing: {index_path}")
        return {}
    records = {}
    with index_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            records[record["artifact_id"]] = record
    return records


def _read_json(path, errors, label):
    if not path.exists():
        errors.append(f"{label} missing: {path}")
        return {}
    return json.loads(path.read_text())


def _read_jsonl(path, errors):
    if not path.exists():
        errors.append(f"events missing: {path}")
        return []
    events = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def _read_optional_jsonl(path, errors):
    if not path.exists():
        return []
    return _read_jsonl(path, errors)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    report = check_code_data(args.run_dir)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
