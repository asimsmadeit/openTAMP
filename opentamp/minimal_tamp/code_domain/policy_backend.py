"""No-LLM backend that runs distilled code-domain policies."""

import json
import os
from pathlib import Path

import numpy as np

from opentamp.minimal_tamp.code_domain.dataset import (
    FileSelectionSample,
    StableTextFeatureEncoder,
    StrategySelectionSample,
)
from opentamp.minimal_tamp.code_domain.policy import (
    load_failure_classifier,
    load_file_ranker,
    load_strategy_classifier,
)


class DistilledCodePolicyBackend:
    """Backend-compatible policy actor for localize/repair samplers.

    The actor has no LLM dependency. It ranks repository files with the
    distilled file head, predicts repair strategy when available, and returns
    a patch from the collected trace patch bank.
    """

    def __init__(self, model_dir, device="cpu", max_candidates=5):
        self.model_dir = Path(model_dir)
        self.device = device
        self.max_candidates = int(max_candidates)
        self.file_ranker, self.file_features, self.train_metrics = load_file_ranker(
            self.model_dir, device=device
        )
        self.strategy_classifier = None
        self.strategy_features = None
        self.strategy_labels = None
        strategy_path = self.model_dir / "strategy_classifier.pt"
        if strategy_path.exists():
            (
                self.strategy_classifier,
                self.strategy_features,
                self.strategy_labels,
                _,
            ) = load_strategy_classifier(strategy_path, device=device)

        self.failure_classifier = None
        self.failure_features = None
        self.failure_labels = None
        failure_path = self.model_dir / "failure_classifier.pt"
        if not failure_path.exists():
            failure_path = self.model_dir / "retry_classifier.pt"
        if failure_path.exists():
            (
                self.failure_classifier,
                self.failure_features,
                self.failure_labels,
                _,
            ) = load_failure_classifier(failure_path, device=device)

        self.patch_bank = _read_patch_bank(self.model_dir / "patch_bank.json")
        self.patch_encoder = StableTextFeatureEncoder(
            dim=self.file_features.text_dim
        )
        self._patch_vectors = [
            self.patch_encoder.encode(_patch_record_text(record))
            for record in self.patch_bank
        ]
        self.last_localize = None
        self.last_strategy = None

    def localize(self, user_request, repo_path="", **kwargs):
        candidates = _list_source_files(repo_path)
        if not candidates:
            return []
        belief = _default_belief()
        sample = FileSelectionSample(
            task_id="policy_inference",
            user_request=user_request,
            candidate_files=candidates,
            selected_file=candidates[0],
            selected_file_index=0,
            belief=belief,
            obs=[],
            event={
                "candidate_file_context": _candidate_file_context(repo_path, candidates),
            },
        )
        features = self.file_features.file_candidate_features(sample)
        order, scores = self.file_ranker.rank(features)
        probs = _softmax(scores)
        ranked = []
        for idx in order[:self.max_candidates]:
            idx = int(idx)
            ranked.append({
                "file": candidates[idx],
                "confidence": float(probs[idx]) if idx < len(probs) else 0.0,
                "reason": "distilled policy file ranker",
            })
        self.last_localize = ranked
        return ranked

    def repair(self, user_request, file_path, file_content="", repo_path="",
               repair_context=None, **kwargs):
        strategy = self.predict_strategy(user_request, file_path)
        self.last_strategy = strategy
        record = self._retrieve_patch(user_request, file_path, strategy)
        if record is None:
            return ""
        return record.get("patch", "")

    def predict_strategy(self, user_request, file_path):
        if self.strategy_classifier is None:
            return None
        sample = StrategySelectionSample(
            task_id="policy_inference",
            user_request=user_request,
            selected_file=file_path,
            strategy_label="",
            belief=_default_belief(),
            obs=[],
            event={},
        )
        features = self.strategy_features.strategy_features(sample).reshape(1, -1)
        probs = self.strategy_classifier.predict(features)[0]
        labels = _idx_to_labels(self.strategy_labels)
        pred_idx = int(np.argmax(probs)) if len(probs) else -1
        if 0 <= pred_idx < len(labels):
            return labels[pred_idx]
        return None

    def predict_failure_decision(self, sample):
        if self.failure_classifier is None:
            return None
        features = self.failure_features.failure_features(sample).reshape(1, -1)
        probs = self.failure_classifier.predict(features)[0]
        labels = _idx_to_labels(self.failure_labels)
        pred_idx = int(np.argmax(probs)) if len(probs) else -1
        if 0 <= pred_idx < len(labels):
            return labels[pred_idx]
        return None

    def _retrieve_patch(self, user_request, file_path, strategy):
        if not self.patch_bank:
            return None
        query_vec = self.patch_encoder.encode(
            " ".join([str(user_request or ""), str(file_path or ""), str(strategy or "")])
        )
        best_record = None
        best_score = float("-inf")
        for record, vec in zip(self.patch_bank, self._patch_vectors):
            if not _record_targets_file(record, file_path):
                continue
            score = _cosine(query_vec, vec)
            record_file = record.get("selected_file", "")
            if record_file == file_path:
                score += 2.0
            elif os.path.basename(record_file) == os.path.basename(file_path):
                score += 0.75
            if strategy and strategy == record.get("strategy_label"):
                score += 0.25
            if score > best_score:
                best_score = score
                best_record = record
        return best_record


def _list_source_files(repo_path, max_files=300):
    if not repo_path or not os.path.isdir(repo_path):
        return []
    files = []
    for root, dirs, filenames in os.walk(repo_path):
        dirs[:] = [
            d for d in dirs
            if not d.startswith(".")
            and d not in {"__pycache__", ".git", ".venv", "venv", "node_modules"}
        ]
        for filename in filenames:
            if filename.endswith((".py", ".js", ".ts", ".java", ".go", ".rs", ".c", ".cpp", ".h")):
                files.append(os.path.relpath(os.path.join(root, filename), repo_path))
                if len(files) >= max_files:
                    return sorted(files)
    return sorted(files)


def _read_patch_bank(path):
    if not path.exists():
        return []
    return json.loads(path.read_text())


def _record_targets_file(record, file_path):
    record_file = record.get("selected_file", "")
    if record_file != file_path:
        return False
    targets = record.get("patch_targets")
    if targets is None:
        targets = _extract_patch_targets(record.get("patch", ""))
    return bool(targets) and all(target == file_path for target in targets)


def _extract_patch_targets(patch):
    targets = []
    for line in str(patch or "").splitlines():
        if not (line.startswith("--- ") or line.startswith("+++ ")):
            continue
        path = line[4:].strip().split("\t", 1)[0]
        if path == "/dev/null":
            continue
        if path.startswith("a/") or path.startswith("b/"):
            path = path[2:]
        if path and path not in targets:
            targets.append(path)
    return targets


def _candidate_file_context(repo_path, candidates, max_chars=2000):
    contexts = {}
    for path in candidates:
        full_path = os.path.join(repo_path, path)
        if not os.path.isfile(full_path):
            continue
        try:
            with open(full_path) as f:
                contexts[path] = f.read(max_chars)
        except OSError:
            contexts[path] = ""
    return contexts


def _patch_record_text(record):
    return " ".join([
        str(record.get("user_request", "")),
        str(record.get("selected_file", "")),
        str(record.get("strategy_label", "")),
        str(record.get("patch", ""))[:1000],
    ])


def _default_belief():
    return {
        "confidence": 1.0,
        "num_hypotheses": 1,
        "certain": True,
        "top_strategy": "fix_logic",
    }


def _softmax(scores):
    scores = np.asarray(scores, dtype=np.float32)
    if scores.size == 0:
        return scores
    shifted = scores - np.max(scores)
    exp_scores = np.exp(shifted)
    denom = float(np.sum(exp_scores))
    if denom <= 0.0:
        return np.zeros_like(scores)
    return exp_scores / denom


def _cosine(left, right):
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(left, right) / denom)


def _idx_to_labels(label_to_idx):
    labels = [None] * len(label_to_idx)
    for label, idx in label_to_idx.items():
        labels[int(idx)] = label
    return labels
