"""Evaluate offline code-domain policies against planner trace decisions."""

import argparse
import json
from pathlib import Path

from opentamp.minimal_tamp.code_domain.dataset import CodeTraceDataset
from opentamp.minimal_tamp.code_domain.policy import (
    evaluate_failure_classifier,
    evaluate_file_ranker,
    evaluate_strategy_classifier,
    load_failure_classifier,
    load_file_ranker,
    load_strategy_classifier,
)


def evaluate_code_policy(data, model, out=None, device="cpu", split="all"):
    dataset = CodeTraceDataset.from_path(data)
    ranker, feature_builder, train_metrics = load_file_ranker(model, device=device)
    eval_dataset = _select_eval_dataset(dataset, train_metrics, split)
    metrics = evaluate_file_ranker(ranker, eval_dataset, feature_builder, device=device)
    metrics.update({
        "metric_scope": _metric_scope(data, train_metrics, split),
        "eval_split": split,
        "policy_kind": train_metrics.get("policy_kind", "unknown"),
    })
    strategy_path = _strategy_path(model)
    if strategy_path.exists():
        strategy_model, strategy_features, labels, strategy_train_metrics = (
            load_strategy_classifier(strategy_path, device=device)
        )
        metrics["strategy_classifier"] = evaluate_strategy_classifier(
            strategy_model,
            eval_dataset,
            strategy_features,
            labels,
            device=device,
        )
        metrics["strategy_train_metrics"] = {
            k: v for k, v in strategy_train_metrics.items() if k != "predictions"
        }
    failure_path = _failure_path(model)
    if failure_path.exists():
        failure_model, failure_features, labels, failure_train_metrics = (
            load_failure_classifier(failure_path, device=device)
        )
        metrics["failure_classifier"] = evaluate_failure_classifier(
            failure_model,
            eval_dataset,
            failure_features,
            labels,
            device=device,
        )
        metrics["failure_train_metrics"] = {
            k: v for k, v in failure_train_metrics.items() if k != "predictions"
        }
    metrics["train_metrics"] = {
        k: v for k, v in train_metrics.items() if k != "predictions"
    }
    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True))
    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--split",
        choices=["all", "train", "validation", "test"],
        default="all",
        help="Evaluate all events or the task split stored in the checkpoint.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    metrics = evaluate_code_policy(
        data=args.data,
        model=args.model,
        out=args.out,
        device=args.device,
        split=args.split,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


def _select_eval_dataset(dataset, train_metrics, split):
    if split == "all":
        return dataset
    task_ids = (
        train_metrics.get("split", {})
        .get("task_ids", {})
        .get(split, [])
    )
    return dataset.subset_by_task_ids(task_ids)


def _metric_scope(data, train_metrics, split):
    source_path = train_metrics.get("data", {}).get("source_path")
    same_trace = source_path == str(Path(data).resolve())
    if split == "all":
        return "same_trace_all" if same_trace else "external_trace_all"
    prefix = "same_trace" if same_trace else "external_trace"
    return f"{prefix}_{split}_by_task_id"


def _strategy_path(model):
    path = Path(model)
    if path.is_dir():
        return path / "strategy_classifier.pt"
    return path.parent / "strategy_classifier.pt"


def _failure_path(model):
    path = Path(model)
    if path.is_dir():
        failure_path = path / "failure_classifier.pt"
        return failure_path if failure_path.exists() else path / "retry_classifier.pt"
    failure_path = path.parent / "failure_classifier.pt"
    return failure_path if failure_path.exists() else path.parent / "retry_classifier.pt"


if __name__ == "__main__":
    main()
