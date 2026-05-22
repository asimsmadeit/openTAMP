"""Export code-domain repair traces in SWE-bench prediction format."""

import argparse
import json
from pathlib import Path


def export_swebench_predictions(trace, out, model_name="opentamp-code-agent"):
    """Write the latest repair patch per task as SWE-bench predictions JSONL."""
    events_path = _events_path(trace)
    out_path = Path(out)
    patches_by_task = {}
    task_order = []

    with events_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("action_name") != "repair":
                continue
            task_id = event.get("task_id")
            patch = event.get("repo_diff_label") or event.get("patch_label")
            if not task_id or not patch:
                continue
            if task_id not in patches_by_task:
                task_order.append(task_id)
            patches_by_task[task_id] = patch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for task_id in task_order:
            f.write(json.dumps({
                "instance_id": task_id,
                "model_name_or_path": model_name,
                "model_patch": patches_by_task[task_id],
            }) + "\n")

    return {
        "events_path": str(events_path),
        "out": str(out_path),
        "num_predictions": len(task_order),
        "task_ids": task_order,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, help="Trace directory or events.jsonl path.")
    parser.add_argument("--out", required=True, help="Output predictions.jsonl path.")
    parser.add_argument("--model-name", default="opentamp-code-agent")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    summary = export_swebench_predictions(
        trace=args.trace,
        out=args.out,
        model_name=args.model_name,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def _events_path(trace):
    path = Path(trace)
    if path.is_dir():
        path = path / "events.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Could not find events file: {path}")
    return path


if __name__ == "__main__":
    main()
