"""Dataset utilities for code-domain planner distillation."""

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class FileSelectionSample:
    """One localize decision from a planner trace."""

    task_id: str
    user_request: str
    candidate_files: list
    selected_file: str
    selected_file_index: int
    belief: dict
    obs: list
    event: dict


@dataclass
class StrategySelectionSample:
    """One repair-strategy decision from a planner trace."""

    task_id: str
    user_request: str
    selected_file: str
    strategy_label: str
    belief: dict
    obs: list
    event: dict


@dataclass
class FailureDecisionSample:
    """One continuation/retry decision from an observed action outcome."""

    task_id: str
    user_request: str
    action_name: str
    selected_file: str
    strategy_label: str
    decision_label: str
    belief: dict
    obs: list
    event: dict


class CodeTraceDataset:
    """Structured view over JSONL events emitted by code-domain collection."""

    def __init__(self, events):
        self.events = list(events)
        self.task_ids = sorted({
            event.get("task_id")
            for event in self.events
            if event.get("task_id")
        })
        self.file_samples = _extract_file_samples(self.events)
        self.strategy_samples = _extract_strategy_samples(self.events)
        self.failure_samples = _extract_failure_samples(self.events)
        self.validate_samples = [
            event for event in self.events if event.get("action_name") == "validate"
        ]

    @classmethod
    def from_path(cls, path):
        return cls(read_events(path))

    def __len__(self):
        return len(self.events)

    def subset_by_task_ids(self, task_ids):
        task_id_set = set(task_ids)
        return CodeTraceDataset([
            event for event in self.events if event.get("task_id") in task_id_set
        ])

    def split_by_task_id(self, val_frac=0.0, test_frac=0.2, seed=0):
        """Return train/validation/test datasets split at task granularity."""
        split_ids = split_task_ids(
            self.task_ids,
            val_frac=val_frac,
            test_frac=test_frac,
            seed=seed,
        )
        return {
            name: self.subset_by_task_ids(ids)
            for name, ids in split_ids.items()
        }, split_ids


class StableTextFeatureEncoder:
    """Small deterministic hashing encoder for request and path text."""

    def __init__(self, dim=64):
        self.dim = int(dim)
        if self.dim <= 0:
            raise ValueError("dim must be positive")

    def encode(self, text):
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _tokens(text)
        if not tokens:
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec


class CodeDecisionFeatureBuilder:
    """Build fixed-size candidate features for file-selection imitation."""

    BELIEF_DIM = 4
    OBS_DIM = 72

    def __init__(self, text_dim=64, use_context_features=True,
                 observation_only=False):
        self.text_encoder = StableTextFeatureEncoder(dim=text_dim)
        self.text_dim = int(text_dim)
        self.use_context_features = bool(use_context_features)
        self.observation_only = bool(observation_only)
        if self.observation_only:
            self.feature_dim = self.OBS_DIM
            return
        multiplier = 4 if self.use_context_features else 2
        self.feature_dim = self.text_dim * multiplier + self.BELIEF_DIM

    def file_candidate_features(self, sample):
        if self.observation_only:
            obs_vec = _obs_features(sample, self.OBS_DIM)
            if not sample.candidate_files:
                return np.zeros((0, self.feature_dim), dtype=np.float32)
            return np.asarray([
                obs_vec.copy() for _ in sample.candidate_files
            ], dtype=np.float32)

        request_vec = self.text_encoder.encode(sample.user_request)
        test_vec = self.text_encoder.encode(_test_context(sample.event))
        belief_vec = _belief_features(sample.belief)
        rows = []
        for path in sample.candidate_files:
            path_vec = self.text_encoder.encode(path)
            if not self.use_context_features:
                rows.append(np.concatenate([request_vec, path_vec, belief_vec]))
                continue
            context_vec = self.text_encoder.encode(_file_context(sample.event, path))
            rows.append(np.concatenate([
                request_vec,
                path_vec,
                context_vec,
                test_vec,
                belief_vec,
            ]))
        if not rows:
            return np.zeros((0, self.feature_dim), dtype=np.float32)
        return np.asarray(rows, dtype=np.float32)

    def strategy_features(self, sample):
        if self.observation_only:
            return _obs_features(sample, self.OBS_DIM)

        request_vec = self.text_encoder.encode(sample.user_request)
        file_vec = self.text_encoder.encode(
            " ".join([
                str(sample.selected_file or ""),
                _file_context(sample.event, sample.selected_file),
                _test_context(sample.event),
            ])
        )
        belief_vec = _belief_features(sample.belief)
        if not self.use_context_features:
            return np.concatenate([request_vec, file_vec, belief_vec]).astype(np.float32)
        zeros = np.zeros(self.text_dim, dtype=np.float32)
        return np.concatenate([request_vec, file_vec, zeros, zeros, belief_vec]).astype(np.float32)

    def failure_features(self, sample):
        if self.observation_only:
            return _obs_features(sample, self.OBS_DIM)

        request_vec = self.text_encoder.encode(sample.user_request)
        context = " ".join([
            str(sample.action_name or ""),
            str(sample.selected_file or ""),
            str(sample.strategy_label or ""),
            str((sample.event.get("outcome") or {}).get("compiles", "")),
            str(sample.event.get("all_tests_pass", "")),
            _file_context(sample.event, sample.selected_file),
            _test_context(sample.event),
        ])
        context_vec = self.text_encoder.encode(context)
        belief_vec = _belief_features(sample.belief)
        if not self.use_context_features:
            return np.concatenate([request_vec, context_vec, belief_vec]).astype(np.float32)
        zeros = np.zeros(self.text_dim, dtype=np.float32)
        return np.concatenate([request_vec, context_vec, zeros, zeros, belief_vec]).astype(np.float32)


def read_events(path):
    """Read code-domain events from a run directory or JSONL file."""
    path = Path(path)
    if path.is_dir():
        path = path / "events.jsonl"
    events = []
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def build_patch_bank(dataset):
    """Return patch records usable by the no-LLM retrieval baseline."""
    if not isinstance(dataset, CodeTraceDataset):
        dataset = CodeTraceDataset.from_path(dataset)
    records = []
    for event in dataset.events:
        if event.get("action_name") != "repair":
            continue
        patch = event.get("patch_label")
        selected_file = event.get("selected_file")
        if not patch or not selected_file:
            continue
        outcome = event.get("outcome") or {}
        records.append({
            "task_id": event.get("task_id", "unknown"),
            "user_request": event.get("user_request", ""),
            "selected_file": selected_file,
            "strategy_label": event.get("strategy_label"),
            "patch": patch,
            "patch_targets": extract_patch_targets(patch),
            "patch_artifact_id": event.get("patch_artifact_id"),
            "compiles": bool(outcome.get("compiles", event.get("compiles", False))),
        })
    return records


def extract_patch_targets(patch):
    """Extract relative file paths targeted by a unified diff."""
    targets = []
    for line in str(patch or "").splitlines():
        if line.startswith("--- ") or line.startswith("+++ "):
            path = line[4:].strip().split("\t", 1)[0]
            if path == "/dev/null":
                continue
            if path.startswith("a/") or path.startswith("b/"):
                path = path[2:]
            if path and path not in targets:
                targets.append(path)
    return targets


def split_task_ids(task_ids, val_frac=0.0, test_frac=0.2, seed=0):
    """Split task ids with at least one train task when possible."""
    ids = sorted(str(task_id) for task_id in task_ids if task_id)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_total = len(ids)
    if n_total <= 1:
        return {"train": ids, "validation": [], "test": []}

    n_test = _split_count(n_total, test_frac)
    n_test = min(n_test, n_total - 1)
    remaining_after_test = n_total - n_test
    n_val = _split_count(n_total, val_frac)
    n_val = min(n_val, max(0, remaining_after_test - 1))

    test_ids = sorted(ids[:n_test])
    val_ids = sorted(ids[n_test:n_test + n_val])
    train_ids = sorted(ids[n_test + n_val:])
    return {"train": train_ids, "validation": val_ids, "test": test_ids}


def _extract_file_samples(events):
    samples = []
    for event in events:
        if event.get("action_name") != "localize":
            continue
        candidates = list(event.get("candidate_files") or [])
        selected_file = event.get("selected_file")
        if selected_file and selected_file not in candidates:
            candidates.append(selected_file)
        if not candidates or not selected_file:
            continue
        selected_idx = event.get("selected_file_index")
        if not isinstance(selected_idx, int) or selected_idx < 0 or selected_idx >= len(candidates):
            selected_idx = candidates.index(selected_file)
        samples.append(FileSelectionSample(
            task_id=event.get("task_id", "unknown"),
            user_request=event.get("user_request", ""),
            candidate_files=candidates,
            selected_file=selected_file,
            selected_file_index=selected_idx,
            belief=dict(event.get("belief") or {}),
            obs=list(event.get("obs") or []),
            event=event,
        ))
    return samples


def _extract_strategy_samples(events):
    samples = []
    for event in events:
        if event.get("action_name") != "repair":
            continue
        strategy_label = event.get("strategy_label")
        if not strategy_label:
            continue
        samples.append(StrategySelectionSample(
            task_id=event.get("task_id", "unknown"),
            user_request=event.get("user_request", ""),
            selected_file=event.get("selected_file", ""),
            strategy_label=str(strategy_label),
            belief=dict(event.get("belief") or {}),
            obs=list(event.get("obs") or []),
            event=event,
        ))
    return samples


def _extract_failure_samples(events):
    samples = []
    for event in events:
        action = event.get("action_name")
        if action not in {"repair", "validate"}:
            continue
        decision = _decision_label(event)
        if not decision:
            continue
        samples.append(FailureDecisionSample(
            task_id=event.get("task_id", "unknown"),
            user_request=event.get("user_request", ""),
            action_name=action,
            selected_file=event.get("selected_file", ""),
            strategy_label=event.get("strategy_label") or (
                (event.get("belief") or {}).get("top_strategy") or ""
            ),
            decision_label=decision,
            belief=dict(event.get("belief") or {}),
            obs=list(event.get("obs") or []),
            event=event,
        ))
    return samples


def _decision_label(event):
    action = event.get("action_name")
    outcome = event.get("outcome") or {}
    if action == "repair":
        if outcome.get("compile_observed") and not outcome.get("compiles", False):
            return "retry_repair"
        if outcome.get("patch_applied") or event.get("patch_label"):
            return "continue_validate"
    elif action == "validate":
        if bool(event.get("all_tests_pass")):
            return "stop_success"
        return "retry_after_validate"
    return None


def _split_count(n_total, frac):
    frac = float(frac or 0.0)
    if frac <= 0.0:
        return 0
    return max(1, int(round(n_total * frac)))


def _belief_features(belief):
    confidence = float(belief.get("confidence") or 0.0)
    num_hypotheses = float(belief.get("num_hypotheses") or 0.0)
    certain = 1.0 if belief.get("certain") else 0.0
    strategy = str(belief.get("top_strategy") or "")
    strategy_digest = hashlib.sha256(strategy.encode("utf-8")).digest()
    strategy_scalar = int.from_bytes(strategy_digest[:4], "big") / float(2**32)
    return np.array([
        confidence,
        math.log1p(num_hypotheses) / math.log(11.0),
        certain,
        strategy_scalar,
    ], dtype=np.float32)


def _obs_features(sample, dim):
    obs = np.asarray(getattr(sample, "obs", []) or [], dtype=np.float32).flatten()
    out = np.zeros(int(dim), dtype=np.float32)
    n = min(len(obs), len(out))
    if n:
        out[:n] = obs[:n]
    return out


def _file_context(event, path):
    contexts = event.get("candidate_file_context") or {}
    if isinstance(contexts, dict):
        context = contexts.get(path)
        if context:
            return str(context)
    return ""


def _test_context(event):
    tests = []
    for key in ("fail_to_pass_tests", "pass_to_pass_tests"):
        tests.extend(str(t) for t in event.get(key, []) or [])
    test_results = event.get("test_results") or {}
    if isinstance(test_results, dict):
        tests.extend(str(name) for name in test_results.keys())
    return " ".join(tests)


def _tokens(text):
    text = str(text or "").lower()
    raw_tokens = re.findall(r"[a-z0-9_./-]+", text)
    split_tokens = []
    for token in raw_tokens:
        split_tokens.append(token)
        split_tokens.extend(part for part in re.split(r"[./_-]+", token) if part)
    return split_tokens
