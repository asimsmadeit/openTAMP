"""Run official SWE-bench evaluation on exported code-domain predictions."""

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path


def run_swebench_harness_eval(
    predictions,
    dataset="princeton-nlp/SWE-bench_Lite",
    split="test",
    run_id="opentamp-code-agent",
    max_workers=1,
    instance_ids=None,
    cache_level="env",
    clean=False,
    timeout=None,
    report_dir=None,
    dry_run=False,
):
    """Invoke the official SWE-bench harness for patch grading."""
    if not dry_run and importlib.util.find_spec("swebench") is None:
        raise RuntimeError(
            "The official SWE-bench package is not installed. Install it with "
            "`pip install -e .` from the SWE-bench repo before running this script."
        )

    predictions_path = Path(predictions)
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    cmd = [
        sys.executable,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        dataset,
        "--split",
        split,
        "--predictions_path",
        str(predictions_path),
        "--max_workers",
        str(max_workers),
        "--run_id",
        run_id,
        "--cache_level",
        cache_level,
    ]
    if clean:
        cmd.extend(["--clean", "True"])
    if timeout is not None:
        cmd.extend(["--timeout", str(timeout)])
    if report_dir is not None:
        report_path = Path(report_dir)
        report_path.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--report_dir", str(report_path)])
    if instance_ids:
        cmd.append("--instance_ids")
        cmd.extend(list(instance_ids))

    if dry_run:
        return {
            "cmd": cmd,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "report_path": None,
            "report": None,
            "metrics": None,
        }

    result = subprocess.run(cmd, capture_output=True, text=True)
    report_path = _report_path_from_output(result.stdout, report_dir)
    report = _read_report(report_path)
    return {
        "cmd": cmd,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "report_path": str(report_path) if report_path else None,
        "report": report,
        "metrics": _report_metrics(report),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--dataset", default="princeton-nlp/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--run-id", default="opentamp-code-agent")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--instance-ids", nargs="*", default=None)
    parser.add_argument("--cache-level", default="env")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--report-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    result = run_swebench_harness_eval(
        predictions=args.predictions,
        dataset=args.dataset,
        split=args.split,
        run_id=args.run_id,
        max_workers=args.max_workers,
        instance_ids=args.instance_ids,
        cache_level=args.cache_level,
        clean=args.clean,
        timeout=args.timeout,
        report_dir=args.report_dir,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["returncode"] not in (None, 0):
        raise SystemExit(result["returncode"])


def _report_path_from_output(stdout, report_dir=None):
    match = re.search(r"Report written to\s+(.+?\.json)", stdout or "")
    if not match:
        return None
    path = Path(match.group(1).strip())
    if not path.is_absolute() and report_dir is not None:
        candidate = Path(report_dir) / path
        if candidate.exists():
            return candidate
    return path


def _read_report(path):
    if path is None or not Path(path).exists():
        return None
    return json.loads(Path(path).read_text())


def _report_metrics(report):
    if not report:
        return None
    total = int(report.get("total_instances") or 0)
    resolved = int(report.get("resolved_instances") or 0)
    return {
        "total_instances": total,
        "submitted_instances": int(report.get("submitted_instances") or 0),
        "completed_instances": int(report.get("completed_instances") or 0),
        "resolved_instances": resolved,
        "unresolved_instances": int(report.get("unresolved_instances") or 0),
        "empty_patch_instances": int(report.get("empty_patch_instances") or 0),
        "error_instances": int(report.get("error_instances") or 0),
        "resolved_ids": report.get("resolved_ids", []) or [],
        "unresolved_ids": report.get("unresolved_ids", []) or [],
        "error_ids": report.get("error_ids", []) or [],
        "official_success_rate": resolved / total if total else 0.0,
    }


if __name__ == "__main__":
    main()
