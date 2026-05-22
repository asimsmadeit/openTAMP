"""Create fixed task-id splits for code-domain collection and evaluation."""

import argparse
import json
from pathlib import Path

from opentamp.minimal_tamp.code_domain.dataset import split_task_ids
from opentamp.minimal_tamp.code_domain.swebench_loader import (
    load_swebench_tasks,
    make_mock_task,
)


def make_code_task_splits(dataset="princeton-nlp/SWE-bench_Lite",
                          split="test", limit=50,
                          out="experiment_logs/code_eval/final",
                          seed=0, heldout_frac=0.2):
    tasks = _load_tasks(dataset, split, limit)
    task_ids = sorted({
        task.instance_id for task in tasks if getattr(task, "instance_id", "")
    })
    split_ids = split_task_ids(
        task_ids,
        val_frac=0.0,
        test_frac=heldout_frac,
        seed=seed,
    )
    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)

    all_ids = sorted(split_ids["train"] + split_ids["test"])
    paths = {
        "all": out_path / "all_task_ids.txt",
        "train": out_path / "train_task_ids.txt",
        "heldout": out_path / "heldout_task_ids.txt",
        "manifest": out_path / "task_split_manifest.json",
    }
    _write_lines(paths["all"], all_ids)
    _write_lines(paths["train"], split_ids["train"])
    _write_lines(paths["heldout"], split_ids["test"])

    manifest = {
        "dataset": dataset,
        "split": split,
        "limit": int(limit) if limit is not None else None,
        "seed": int(seed),
        "heldout_frac": float(heldout_frac),
        "tasks_total": len(all_ids),
        "train_count": len(split_ids["train"]),
        "heldout_count": len(split_ids["test"]),
        "paths": {name: str(path) for name, path in paths.items()},
        "task_ids": {
            "all": all_ids,
            "train": split_ids["train"],
            "heldout": split_ids["test"],
        },
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def _load_tasks(dataset, split, limit):
    if dataset == "mock":
        count = int(limit or 1)
        return [
            make_mock_task(instance_id=f"mock__repo-{idx + 1:03d}")
            for idx in range(count)
        ]
    return load_swebench_tasks(dataset_name=dataset, split=split, limit=limit)


def _write_lines(path, rows):
    path.write_text("".join(f"{row}\n" for row in rows))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="princeton-nlp/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--out", default="experiment_logs/code_eval/final")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--heldout-frac", type=float, default=0.2)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    manifest = make_code_task_splits(
        dataset=args.dataset,
        split=args.split,
        limit=args.limit,
        out=args.out,
        seed=args.seed,
        heldout_frac=args.heldout_frac,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
