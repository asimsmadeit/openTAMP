"""Summarize a code-domain trace collection run."""

import argparse
import json
from collections import Counter
from pathlib import Path


def summarize_run(run_dir):
    run_path = Path(run_dir)
    manifest_path = run_path / "manifest.json"
    events_path = run_path / "events.jsonl"
    episodes_path = run_path / "episodes.jsonl"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    events = []
    if events_path.exists():
        with events_path.open() as f:
            events = [json.loads(line) for line in f if line.strip()]
    episodes = []
    if episodes_path.exists():
        with episodes_path.open() as f:
            episodes = [json.loads(line) for line in f if line.strip()]

    failures = manifest.get("failures", [])
    artifact_dir = Path(manifest.get("artifacts_dir", run_path / "artifacts"))
    artifact_count = (
        len([p for p in artifact_dir.rglob("*") if p.is_file()])
        if artifact_dir.exists() else 0
    )
    return {
        "run_id": manifest.get("run_id", run_path.name),
        "tasks_total": manifest.get("tasks_total", 0),
        "tasks_solved": manifest.get("tasks_solved", 0),
        "tasks_failed": manifest.get("tasks_failed", 0),
        "failure_categories": dict(Counter(f.get("stage", "unknown") for f in failures)),
        "events": len(events),
        "events_by_action": dict(Counter(e.get("action_name", "unknown") for e in events)),
        "episodes": len(episodes),
        "episodes_by_status": dict(Counter(e.get("status", "unknown") for e in episodes)),
        "artifact_count": artifact_count,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print(json.dumps(summarize_run(args.run_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
