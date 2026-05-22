"""Train offline code-domain decision policies from JSONL traces."""

import argparse
import json
from pathlib import Path

from opentamp.minimal_tamp.code_domain.dataset import CodeTraceDataset, build_patch_bank
from opentamp.minimal_tamp.code_domain.policy import (
    POLICY_KIND,
    build_failure_label_map,
    build_strategy_label_map,
    evaluate_failure_classifier,
    evaluate_file_ranker,
    evaluate_strategy_classifier,
    save_failure_classifier,
    save_file_ranker,
    save_strategy_classifier,
    train_failure_classifier,
    train_file_ranker,
    train_strategy_classifier,
)


def train_code_policy(data, out, epochs=50, lr=1e-3, hidden_dim=64,
                      text_dim=64, seed=0, device="cpu",
                      val_frac=0.0, test_frac=0.2, head="all",
                      observation_only=False):
    dataset = CodeTraceDataset.from_path(data)
    splits, split_ids = dataset.split_by_task_id(
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
    )
    train_dataset = splits["train"]
    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    requested_head = _normalize_head(head)

    trained_heads = []
    file_model = None
    file_features = None
    file_metrics = None
    strategy_metrics = None
    failure_metrics = None

    if requested_head in {"all", "file"}:
        file_model, file_features, _ = train_file_ranker(
            train_dataset,
            epochs=epochs,
            lr=lr,
            hidden_dim=hidden_dim,
            text_dim=text_dim,
            seed=seed,
            device=device,
            observation_only=observation_only,
        )
        file_metrics = _split_metrics(
            lambda ds: evaluate_file_ranker(
                file_model, ds, file_features, device=device
            ),
            splits,
        )
        trained_heads.append("file_ranker")

    if requested_head in {"all", "strategy"} and dataset.strategy_samples:
        if not train_dataset.strategy_samples:
            raise ValueError("No train split repair strategy samples found")
        label_to_idx = build_strategy_label_map(dataset)
        strategy_model, strategy_features, labels, _ = train_strategy_classifier(
            train_dataset,
            label_to_idx=label_to_idx,
            epochs=epochs,
            lr=lr,
            hidden_dim=hidden_dim,
            text_dim=text_dim,
            seed=seed,
            device=device,
            observation_only=observation_only,
        )
        strategy_metrics = _split_metrics(
            lambda ds: evaluate_strategy_classifier(
                strategy_model,
                ds,
                strategy_features,
                labels,
                device=device,
            ),
            splits,
        )
        save_strategy_classifier(
            strategy_model,
            strategy_features,
            labels,
            out_path,
            metrics=strategy_metrics,
        )
        trained_heads.append("strategy_classifier")

    if requested_head in {"all", "retry"} and dataset.failure_samples:
        if not train_dataset.failure_samples:
            raise ValueError("No train split retry/failure samples found")
        failure_labels = build_failure_label_map(dataset)
        failure_model, failure_features, labels, _ = train_failure_classifier(
            train_dataset,
            label_to_idx=failure_labels,
            epochs=epochs,
            lr=lr,
            hidden_dim=hidden_dim,
            text_dim=text_dim,
            seed=seed,
            device=device,
            observation_only=observation_only,
        )
        failure_metrics = _split_metrics(
            lambda ds: evaluate_failure_classifier(
                failure_model,
                ds,
                failure_features,
                labels,
                device=device,
            ),
            splits,
        )
        save_failure_classifier(
            failure_model,
            failure_features,
            labels,
            out_path,
            metrics=failure_metrics,
        )
        trained_heads.append("failure_classifier")

    if requested_head != "all" and not trained_heads:
        raise ValueError(f"No samples available for head: {head}")

    patch_bank = build_patch_bank(train_dataset)
    (out_path / "patch_bank.json").write_text(
        json.dumps(patch_bank, indent=2, sort_keys=True)
    )

    metrics = {
        "policy_kind": POLICY_KIND,
        "requested_head": requested_head,
        "observation_only": bool(observation_only),
        "ablation": {
            "observation_only": bool(observation_only),
        },
        "heads": [*trained_heads, "patch_retriever"],
        "data": {
            "source_path": str(Path(data).resolve()),
            "tasks": len(dataset.task_ids),
            "events": len(dataset.events),
            "file_samples": len(dataset.file_samples),
            "strategy_samples": len(dataset.strategy_samples),
            "failure_samples": len(dataset.failure_samples),
        },
        "split": {
            "kind": "task_id",
            "seed": int(seed),
            "val_frac": float(val_frac or 0.0),
            "test_frac": float(test_frac or 0.0),
            "task_ids": split_ids,
            "sample_counts": {
                name: {
                    "events": len(ds.events),
                    "file_samples": len(ds.file_samples),
                    "strategy_samples": len(ds.strategy_samples),
                    "failure_samples": len(ds.failure_samples),
                }
                for name, ds in splits.items()
            },
        },
        "file_ranker": file_metrics,
        "strategy_classifier": strategy_metrics,
        "failure_classifier": failure_metrics,
        "file_samples": len(dataset.file_samples),
        "strategy_samples": len(dataset.strategy_samples),
        "failure_samples": len(dataset.failure_samples),
        "patch_bank_size": len(patch_bank),
        "planner_agreement_rate": _primary_agreement(
            requested_head, file_metrics, strategy_metrics, failure_metrics
        ),
        "metric_scope": _primary_scope(
            requested_head, file_metrics, strategy_metrics, failure_metrics
        ),
        "baseline_note": (
            "Deterministic SHA-256 bag-of-words baseline; use held-out split "
            "metrics for generalization claims. Patch generation is a "
            "nearest-trace retrieval baseline."
        ),
    }
    if file_model is not None:
        save_file_ranker(file_model, file_features, out_path, metrics=metrics)
    else:
        _write_metrics(out_path, metrics)
    return metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--text-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--val-frac", type=float, default=0.0)
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--head", choices=["all", "file", "strategy", "retry"],
                        default="all")
    parser.add_argument(
        "--observation-only",
        action="store_true",
        help="Train heads from observation vectors only; omit request/path/context/belief features.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    metrics = train_code_policy(
        data=args.data,
        out=args.out,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        text_dim=args.text_dim,
        seed=args.seed,
        device=args.device,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        head=args.head,
        observation_only=args.observation_only,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


def _split_metrics(evaluate_fn, splits):
    return {
        name: _strip_predictions(evaluate_fn(dataset))
        for name, dataset in splits.items()
    }


def _strip_predictions(metrics):
    return {
        key: value for key, value in metrics.items()
        if key != "predictions"
    }


def _normalize_head(head):
    head = str(head or "all").lower()
    if head in {"failure", "failure_classifier"}:
        return "retry"
    if head in {"file_ranker"}:
        return "file"
    if head in {"strategy_classifier"}:
        return "strategy"
    if head not in {"all", "file", "strategy", "retry"}:
        raise ValueError(f"Unknown policy head: {head}")
    return head


def _write_metrics(out_path, metrics):
    (Path(out_path) / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True)
    )


def _primary_agreement(head, file_metrics, strategy_metrics, failure_metrics):
    metrics_by_head = _ordered_metric_blocks(
        head, file_metrics, strategy_metrics, failure_metrics
    )
    for metrics in metrics_by_head:
        value = _split_metric_value(metrics, "planner_agreement_rate")
        if value is not None:
            return value
    return 0.0


def _primary_scope(head, file_metrics, strategy_metrics, failure_metrics):
    metrics_by_head = _ordered_metric_blocks(
        head, file_metrics, strategy_metrics, failure_metrics
    )
    for metrics in metrics_by_head:
        split_name = _first_nonempty_split(metrics)
        if split_name:
            if split_name == "train":
                return "train_same_trace_no_holdout"
            return f"heldout_{split_name}_by_task_id"
    return "no_samples"


def _ordered_metric_blocks(head, file_metrics, strategy_metrics, failure_metrics):
    blocks = {
        "file": file_metrics,
        "strategy": strategy_metrics,
        "retry": failure_metrics,
    }
    if head == "all":
        return [blocks["file"], blocks["strategy"], blocks["retry"]]
    return [blocks.get(head)]


def _split_metric_value(split_metrics, metric_name):
    if not split_metrics:
        return None
    for name in ("test", "validation", "train"):
        metrics = split_metrics.get(name) or {}
        if _has_samples(metrics):
            return metrics.get(metric_name, 0.0)
    return None


def _first_nonempty_split(split_metrics):
    if not split_metrics:
        return None
    for name in ("test", "validation", "train"):
        metrics = split_metrics.get(name) or {}
        if _has_samples(metrics):
            return name
    return None


def _has_samples(metrics):
    for key in ("file_samples", "strategy_samples", "failure_samples"):
        if metrics.get(key, 0):
            return True
    return False


if __name__ == "__main__":
    main()
