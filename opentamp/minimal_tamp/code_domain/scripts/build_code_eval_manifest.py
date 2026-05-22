"""Build a final planner-vs-policy evaluation manifest from run directories."""

import argparse
import calendar
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


STANDARD_ABLATIONS = ("belief_off", "judge_off", "observation_only")


def build_code_eval_manifest(planner_run, policy_run, out,
                             train_metrics=None, ablations=None,
                             ablation_root=None, official_harness=False,
                             official_dataset="SWE-bench/SWE-bench_Lite",
                             official_split=None, official_max_workers=1,
                             official_timeout=None, official_cache_level="env",
                             official_report_dir=None,
                             official_dry_run=False):
    planner_path = Path(planner_run)
    policy_path = Path(policy_run)
    out_path = Path(out)
    planner_metrics = _run_metrics(planner_path)
    policy_metrics = _run_metrics(policy_path)
    planner_tasks = set(planner_metrics["task_ids"])
    policy_tasks = set(policy_metrics["task_ids"])
    discovered_ablations = _discover_ablation_runs(ablation_root, out_path)
    discovered_ablations.update(ablations or {})
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "planner_direct": planner_metrics,
        "policy_direct": policy_metrics,
        "same_heldout_set": planner_tasks == policy_tasks,
        "heldout_task_ids": sorted(planner_tasks & policy_tasks),
        "task_id_mismatch": {
            "planner_only": sorted(planner_tasks - policy_tasks),
            "policy_only": sorted(policy_tasks - planner_tasks),
        },
        "train_metrics": _read_json(train_metrics) if train_metrics else None,
        "ablations": _read_ablations(discovered_ablations),
    }
    if official_harness:
        report_root = Path(official_report_dir) if official_report_dir else (
            out_path.parent / "official_harness_reports"
        )
        manifest["official_harness"] = {
            "planner_direct": _official_harness_eval(
                planner_path,
                planner_metrics,
                label="planner_direct",
                dataset=official_dataset,
                split=official_split,
                max_workers=official_max_workers,
                timeout=official_timeout,
                cache_level=official_cache_level,
                report_root=report_root,
                dry_run=official_dry_run,
            ),
            "policy_direct": _official_harness_eval(
                policy_path,
                policy_metrics,
                label="policy_direct",
                dataset=official_dataset,
                split=official_split,
                max_workers=official_max_workers,
                timeout=official_timeout,
                cache_level=official_cache_level,
                report_root=report_root,
                dry_run=official_dry_run,
            ),
        }
        manifest["official_harness"]["ablations"] = {
            name: _official_harness_eval(
                Path(run_metrics["run_dir"]),
                run_metrics,
                label=f"ablation_{name}",
                dataset=official_dataset,
                split=official_split,
                max_workers=official_max_workers,
                timeout=official_timeout,
                cache_level=official_cache_level,
                report_root=report_root,
                dry_run=official_dry_run,
            )
            for name, run_metrics in manifest["ablations"].items()
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def _run_metrics(run_path):
    manifest = _read_json(run_path / "manifest.json") or {}
    episodes = _read_jsonl(run_path / "episodes.jsonl")
    events = _read_jsonl(run_path / "events.jsonl")
    task_ids = sorted({
        event.get("task_id") for event in events if event.get("task_id")
    } or {
        episode.get("task_id") for episode in episodes if episode.get("task_id")
    })
    tasks_total = int(manifest.get("tasks_total") or len(task_ids))
    tasks_solved = int(manifest.get("tasks_solved") or 0)
    wall_clock_sec = _duration_sec(
        manifest.get("started_at"),
        manifest.get("finished_at"),
    )
    return {
        "run_dir": str(run_path),
        "runner": manifest.get("runner"),
        "inference_mode": manifest.get("inference_mode"),
        "dataset": manifest.get("dataset"),
        "split": manifest.get("split"),
        "ablation": manifest.get("ablation", {}),
        "tasks_total": tasks_total,
        "tasks_solved": tasks_solved,
        "tasks_failed": int(manifest.get("tasks_failed") or max(0, tasks_total - tasks_solved)),
        "success_rate": tasks_solved / tasks_total if tasks_total else 0.0,
        "wall_clock_sec": wall_clock_sec,
        "wall_clock_sec_per_task": wall_clock_sec / tasks_total if tasks_total else 0.0,
        "api_cost_estimate": sum(
            float(event.get("api_cost_estimate") or 0.0) for event in events
        ),
        "fail_to_pass_remaining_failures": _remaining_failures(events, "fail_to_pass_tests"),
        "pass_to_pass_regression_count": _remaining_failures(events, "pass_to_pass_tests"),
        "failures_by_stage": dict(Counter(
            failure.get("stage", "unknown")
            for failure in manifest.get("failures", []) or []
        )),
        "events": len(events),
        "events_by_action": dict(Counter(
            event.get("action_name", "unknown") for event in events
        )),
        "episodes": len(episodes),
        "task_ids": task_ids,
        "predictions_path": manifest.get("predictions_path"),
        "predictions": manifest.get("predictions"),
    }


def _remaining_failures(events, test_list_key):
    count = 0
    for event in events:
        if event.get("action_name") != "validate":
            continue
        validation = event.get("validation_results") or {}
        if validation:
            if test_list_key == "fail_to_pass_tests":
                count += sum(
                    1 for record in validation.values()
                    if record.get("category") == "fail_to_pass"
                    and not bool(record.get("passed", False))
                )
            elif test_list_key == "pass_to_pass_tests":
                count += sum(
                    1 for record in validation.values()
                    if record.get("category") == "pass_to_pass"
                    and record.get("status") == "regression"
                )
            continue
        test_results = event.get("test_results") or {}
        for test_name in event.get(test_list_key, []) or []:
            if test_name in test_results and not bool(test_results[test_name]):
                count += 1
    return count


def _read_ablations(ablations):
    return {
        name: _run_metrics(Path(path))
        for name, path in ablations.items()
    }


def _official_harness_eval(run_path, run_metrics, label, dataset, split,
                           max_workers, timeout, cache_level, report_root,
                           dry_run=False):
    from opentamp.minimal_tamp.code_domain.scripts.export_swebench_predictions import (
        export_swebench_predictions,
    )
    from opentamp.minimal_tamp.code_domain.scripts.run_swebench_harness_eval import (
        run_swebench_harness_eval,
    )

    predictions_path = run_metrics.get("predictions_path")
    if not predictions_path or not Path(predictions_path).exists():
        predictions_path = str(Path(run_path) / "predictions.jsonl")
        export_swebench_predictions(
            trace=run_path,
            out=predictions_path,
            model_name=f"opentamp-code-agent-{Path(run_path).name}",
        )

    task_ids = run_metrics.get("task_ids", []) or []
    report_dir = Path(report_root) / label
    result = run_swebench_harness_eval(
        predictions=predictions_path,
        dataset=dataset or run_metrics.get("dataset") or "SWE-bench/SWE-bench_Lite",
        split=split or run_metrics.get("split") or "test",
        run_id=f"{Path(run_path).name}-{label}",
        max_workers=max_workers,
        instance_ids=task_ids,
        cache_level=cache_level,
        timeout=timeout,
        report_dir=report_dir,
        dry_run=dry_run,
    )
    return {
        "run_dir": str(run_path),
        "predictions_path": str(predictions_path),
        "task_ids": task_ids,
        "cmd": result.get("cmd"),
        "returncode": result.get("returncode"),
        "report_path": result.get("report_path"),
        "metrics": result.get("metrics"),
        "stdout_tail": (result.get("stdout") or "")[-2000:],
        "stderr_tail": (result.get("stderr") or "")[-2000:],
    }


def _discover_ablation_runs(ablation_root, out_path):
    roots = []
    if ablation_root:
        roots.append(Path(ablation_root))
    default_root = Path(out_path).parent / "ablations"
    if default_root.exists():
        roots.append(default_root)

    discovered = {}
    for root in roots:
        if not root.exists():
            continue
        for name in STANDARD_ABLATIONS:
            match = _find_ablation_run(root, name)
            if match is not None:
                discovered[name] = str(match)
    return discovered


def _find_ablation_run(root, name):
    direct = root / name
    if (direct / "manifest.json").exists():
        return direct
    for manifest_path in root.rglob("manifest.json"):
        run_dir = manifest_path.parent
        if run_dir.name == name:
            return run_dir
        manifest = _read_json(manifest_path) or {}
        ablation = manifest.get("ablation") or {}
        if bool(ablation.get(name)):
            return run_dir
    return None


def _read_json(path):
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _duration_sec(started_at, finished_at):
    start = _parse_time(started_at)
    end = _parse_time(finished_at)
    if start is None or end is None:
        return 0.0
    return max(0.0, end - start)


def _parse_time(value):
    if not value:
        return None
    text = str(value)
    try:
        if text.endswith("Z"):
            return calendar.timegm(time.strptime(text, "%Y-%m-%dT%H:%M:%SZ"))
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planner-run", required=True)
    parser.add_argument("--policy-run", required=True)
    parser.add_argument("--out", default="experiment_logs/code_eval/final/manifest.json")
    parser.add_argument("--train-metrics", default=None)
    parser.add_argument(
        "--ablation-root",
        default=None,
        help=(
            "Directory containing standard ablation run dirs. Runs named or "
            "manifest-marked belief_off, judge_off, and observation_only are "
            "included automatically."
        ),
    )
    parser.add_argument(
        "--ablation",
        action="append",
        default=[],
        metavar="NAME=RUN_DIR",
        help="Optional ablation run directory, repeatable.",
    )
    parser.add_argument(
        "--official-harness",
        action="store_true",
        help="Run official SWE-bench harness on exported predictions.",
    )
    parser.add_argument("--official-dataset", default="SWE-bench/SWE-bench_Lite")
    parser.add_argument("--official-split", default=None)
    parser.add_argument("--official-max-workers", type=int, default=1)
    parser.add_argument("--official-timeout", type=int, default=None)
    parser.add_argument("--official-cache-level", default="env")
    parser.add_argument("--official-report-dir", default=None)
    parser.add_argument(
        "--official-dry-run",
        action="store_true",
        help="Build official harness commands without executing them.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    ablations = {}
    for item in args.ablation:
        name, sep, path = item.partition("=")
        if not sep:
            raise ValueError("--ablation must be NAME=RUN_DIR")
        ablations[name] = path
    manifest = build_code_eval_manifest(
        planner_run=args.planner_run,
        policy_run=args.policy_run,
        out=args.out,
        train_metrics=args.train_metrics,
        ablations=ablations,
        ablation_root=args.ablation_root,
        official_harness=args.official_harness,
        official_dataset=args.official_dataset,
        official_split=args.official_split,
        official_max_workers=args.official_max_workers,
        official_timeout=args.official_timeout,
        official_cache_level=args.official_cache_level,
        official_report_dir=args.official_report_dir,
        official_dry_run=args.official_dry_run,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
