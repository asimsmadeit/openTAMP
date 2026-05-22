"""Offline policies for code-domain planner distillation."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from opentamp.minimal_tamp.code_domain.dataset import (
    CodeDecisionFeatureBuilder,
    CodeTraceDataset,
)


POLICY_KIND = "sha256_bag_of_words_baseline"


class CodeFileRanker(nn.Module):
    """Score candidate files for a localize decision."""

    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, candidate_features):
        return self.net(candidate_features).squeeze(-1)

    def rank(self, candidate_features):
        with torch.no_grad():
            device = next(self.parameters()).device
            features = _to_tensor(candidate_features, device=device)
            scores = self(features).detach().cpu().numpy()
        order = np.argsort(-scores)
        return order, scores


class CodeStrategyClassifier(nn.Module):
    """Classify repair strategy labels from planner traces."""

    def __init__(self, input_dim, num_labels, hidden_dim=64):
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_labels = int(num_labels)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.num_labels),
        )

    def forward(self, features):
        return self.net(features)

    def predict(self, features):
        with torch.no_grad():
            device = next(self.parameters()).device
            tensor = _to_tensor(features, device=device)
            logits = self(tensor)
            probs = F.softmax(logits, dim=-1).detach().cpu().numpy()
        return probs


class CodeFailureClassifier(nn.Module):
    """Classify continuation/retry decisions from observed outcomes."""

    def __init__(self, input_dim, num_labels, hidden_dim=64):
        super().__init__()
        self.input_dim = int(input_dim)
        self.num_labels = int(num_labels)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.num_labels),
        )

    def forward(self, features):
        return self.net(features)

    def predict(self, features):
        with torch.no_grad():
            device = next(self.parameters()).device
            tensor = _to_tensor(features, device=device)
            logits = self(tensor)
            probs = F.softmax(logits, dim=-1).detach().cpu().numpy()
        return probs


def train_file_ranker(dataset, epochs=50, lr=1e-3, hidden_dim=64, text_dim=64,
                      seed=0, device="cpu", observation_only=False):
    """Train a file-selection ranker on planner localize events."""
    if not isinstance(dataset, CodeTraceDataset):
        dataset = CodeTraceDataset.from_path(dataset)
    if not dataset.file_samples:
        raise ValueError("No localize file-selection samples found")

    torch.manual_seed(seed)
    np.random.seed(seed)
    feature_builder = CodeDecisionFeatureBuilder(
        text_dim=text_dim,
        observation_only=observation_only,
    )
    model = CodeFileRanker(feature_builder.feature_dim, hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(int(epochs)):
        model.train()
        for sample in dataset.file_samples:
            features = _to_tensor(
                feature_builder.file_candidate_features(sample), device=device
            )
            target = torch.tensor([sample.selected_file_index], dtype=torch.long, device=device)
            logits = model(features).unsqueeze(0)
            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    metrics = evaluate_file_ranker(model, dataset, feature_builder, device=device)
    metrics.update({
        "policy_kind": POLICY_KIND,
        "head": "file_ranker",
        "epochs": int(epochs),
        "lr": float(lr),
        "hidden_dim": int(hidden_dim),
        "text_dim": int(text_dim),
        "observation_only": bool(observation_only),
    })
    return model, feature_builder, metrics


def train_strategy_classifier(dataset, label_to_idx=None, epochs=50, lr=1e-3,
                              hidden_dim=64, text_dim=64, seed=0, device="cpu",
                              observation_only=False):
    """Train a repair-strategy classifier on planner repair events."""
    if not isinstance(dataset, CodeTraceDataset):
        dataset = CodeTraceDataset.from_path(dataset)
    if not dataset.strategy_samples:
        raise ValueError("No repair strategy samples found")

    label_to_idx = label_to_idx or build_strategy_label_map(dataset)
    if not label_to_idx:
        raise ValueError("No strategy labels found")

    torch.manual_seed(seed)
    np.random.seed(seed)
    feature_builder = CodeDecisionFeatureBuilder(
        text_dim=text_dim,
        observation_only=observation_only,
    )
    model = CodeStrategyClassifier(
        feature_builder.feature_dim,
        num_labels=len(label_to_idx),
        hidden_dim=hidden_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    features, targets = _strategy_tensors(dataset, feature_builder, label_to_idx, device)
    if features.shape[0] == 0:
        raise ValueError("No strategy samples matched the label map")

    for _ in range(int(epochs)):
        model.train()
        logits = model(features)
        loss = F.cross_entropy(logits, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    metrics = evaluate_strategy_classifier(
        model, dataset, feature_builder, label_to_idx, device=device
    )
    metrics.update({
        "policy_kind": POLICY_KIND,
        "head": "strategy_classifier",
        "epochs": int(epochs),
        "lr": float(lr),
        "hidden_dim": int(hidden_dim),
        "text_dim": int(text_dim),
        "observation_only": bool(observation_only),
        "strategy_labels": _idx_to_labels(label_to_idx),
    })
    return model, feature_builder, label_to_idx, metrics


def train_failure_classifier(dataset, label_to_idx=None, epochs=50, lr=1e-3,
                             hidden_dim=64, text_dim=64, seed=0, device="cpu",
                             observation_only=False):
    """Train a continuation/retry classifier on repair/validate outcomes."""
    if not isinstance(dataset, CodeTraceDataset):
        dataset = CodeTraceDataset.from_path(dataset)
    if not dataset.failure_samples:
        raise ValueError("No failure/continuation samples found")

    label_to_idx = label_to_idx or build_failure_label_map(dataset)
    if not label_to_idx:
        raise ValueError("No failure labels found")

    torch.manual_seed(seed)
    np.random.seed(seed)
    feature_builder = CodeDecisionFeatureBuilder(
        text_dim=text_dim,
        observation_only=observation_only,
    )
    model = CodeFailureClassifier(
        feature_builder.feature_dim,
        num_labels=len(label_to_idx),
        hidden_dim=hidden_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    features, targets = _failure_tensors(dataset, feature_builder, label_to_idx, device)
    if features.shape[0] == 0:
        raise ValueError("No failure samples matched the label map")

    for _ in range(int(epochs)):
        model.train()
        logits = model(features)
        loss = F.cross_entropy(logits, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    metrics = evaluate_failure_classifier(
        model, dataset, feature_builder, label_to_idx, device=device
    )
    metrics.update({
        "policy_kind": POLICY_KIND,
        "head": "failure_classifier",
        "epochs": int(epochs),
        "lr": float(lr),
        "hidden_dim": int(hidden_dim),
        "text_dim": int(text_dim),
        "observation_only": bool(observation_only),
        "failure_labels": _idx_to_labels(label_to_idx),
    })
    return model, feature_builder, label_to_idx, metrics


def evaluate_file_ranker(model, dataset, feature_builder=None, device="cpu"):
    """Report planner-agreement metrics for localize decisions."""
    if not isinstance(dataset, CodeTraceDataset):
        dataset = CodeTraceDataset.from_path(dataset)
    feature_builder = feature_builder or CodeDecisionFeatureBuilder(
        text_dim=(model.input_dim - CodeDecisionFeatureBuilder.BELIEF_DIM) // 4
    )
    model.eval()

    total = 0
    top1 = 0
    top3 = 0
    random_top1 = 0.0
    random_top3 = 0.0
    predictions = []
    for sample in dataset.file_samples:
        features = feature_builder.file_candidate_features(sample)
        order, scores = model.rank(_to_tensor(features, device=device))
        pred_idx = int(order[0]) if len(order) else -1
        n_candidates = max(1, len(sample.candidate_files))
        total += 1
        random_top1 += 1.0 / n_candidates
        random_top3 += min(3, n_candidates) / n_candidates
        if pred_idx == sample.selected_file_index:
            top1 += 1
        if sample.selected_file_index in set(int(i) for i in order[:3]):
            top3 += 1
        predictions.append({
            "task_id": sample.task_id,
            "selected_file": sample.selected_file,
            "predicted_file": (
                sample.candidate_files[pred_idx]
                if 0 <= pred_idx < len(sample.candidate_files) else None
            ),
            "candidate_files": list(sample.candidate_files),
            "scores": [float(x) for x in scores.tolist()],
        })

    top1_acc = top1 / total if total else 0.0
    top3_acc = top3 / total if total else 0.0
    random_top1_acc = random_top1 / total if total else 0.0
    random_top3_acc = random_top3 / total if total else 0.0
    return {
        "file_samples": total,
        "file_top1_accuracy": top1_acc,
        "file_top3_accuracy": top3_acc,
        "file_random_top1_baseline": random_top1_acc,
        "file_random_top3_baseline": random_top3_acc,
        "file_top1_beats_random": top1_acc >= random_top1_acc,
        "planner_agreement_rate": top1_acc,
        "predictions": predictions,
    }


def evaluate_strategy_classifier(model, dataset, feature_builder=None,
                                 label_to_idx=None, device="cpu"):
    """Report planner-agreement metrics for repair strategy decisions."""
    if not isinstance(dataset, CodeTraceDataset):
        dataset = CodeTraceDataset.from_path(dataset)
    feature_builder = feature_builder or CodeDecisionFeatureBuilder(
        text_dim=(model.input_dim - CodeDecisionFeatureBuilder.BELIEF_DIM) // 4
    )
    label_to_idx = label_to_idx or build_strategy_label_map(dataset)
    idx_to_label = _idx_to_labels(label_to_idx)
    model.eval()

    total = 0
    correct = 0
    top3 = 0
    skipped_unknown = 0
    predictions = []
    for sample in dataset.strategy_samples:
        target_idx = label_to_idx.get(sample.strategy_label)
        if target_idx is None:
            skipped_unknown += 1
            continue
        features = feature_builder.strategy_features(sample)
        probs = model.predict(features.reshape(1, -1))[0]
        pred_idx = int(np.argmax(probs)) if len(probs) else -1
        pred_label = idx_to_label[pred_idx] if 0 <= pred_idx < len(idx_to_label) else None
        top_indices = np.argsort(-probs)[:min(3, len(probs))]
        total += 1
        if pred_idx == target_idx:
            correct += 1
        if target_idx in set(int(i) for i in top_indices):
            top3 += 1
        predictions.append({
            "task_id": sample.task_id,
            "selected_file": sample.selected_file,
            "strategy_label": sample.strategy_label,
            "predicted_strategy": pred_label,
            "strategy_scores": {
                idx_to_label[i]: float(score)
                for i, score in enumerate(probs.tolist())
            },
        })

    accuracy = correct / total if total else 0.0
    top3_accuracy = top3 / total if total else 0.0
    random_top1 = 1.0 / len(idx_to_label) if idx_to_label else 0.0
    random_top3 = min(3, len(idx_to_label)) / len(idx_to_label) if idx_to_label else 0.0
    return {
        "strategy_samples": total,
        "strategy_accuracy": accuracy,
        "strategy_top1_accuracy": accuracy,
        "strategy_top3_accuracy": top3_accuracy,
        "strategy_random_top1_baseline": random_top1,
        "strategy_random_top3_baseline": random_top3,
        "strategy_top1_beats_random": accuracy >= random_top1,
        "planner_agreement_rate": accuracy,
        "skipped_unknown_strategy_samples": skipped_unknown,
        "predictions": predictions,
    }


def evaluate_failure_classifier(model, dataset, feature_builder=None,
                                label_to_idx=None, device="cpu"):
    """Report planner-agreement metrics for continuation/retry decisions."""
    if not isinstance(dataset, CodeTraceDataset):
        dataset = CodeTraceDataset.from_path(dataset)
    feature_builder = feature_builder or CodeDecisionFeatureBuilder(
        text_dim=(model.input_dim - CodeDecisionFeatureBuilder.BELIEF_DIM) // 4
    )
    label_to_idx = label_to_idx or build_failure_label_map(dataset)
    idx_to_label = _idx_to_labels(label_to_idx)
    model.eval()

    total = 0
    correct = 0
    top3 = 0
    skipped_unknown = 0
    predictions = []
    for sample in dataset.failure_samples:
        target_idx = label_to_idx.get(sample.decision_label)
        if target_idx is None:
            skipped_unknown += 1
            continue
        features = feature_builder.failure_features(sample)
        probs = model.predict(features.reshape(1, -1))[0]
        pred_idx = int(np.argmax(probs)) if len(probs) else -1
        pred_label = idx_to_label[pred_idx] if 0 <= pred_idx < len(idx_to_label) else None
        top_indices = np.argsort(-probs)[:min(3, len(probs))]
        total += 1
        if pred_idx == target_idx:
            correct += 1
        if target_idx in set(int(i) for i in top_indices):
            top3 += 1
        predictions.append({
            "task_id": sample.task_id,
            "action_name": sample.action_name,
            "decision_label": sample.decision_label,
            "predicted_decision": pred_label,
            "decision_scores": {
                idx_to_label[i]: float(score)
                for i, score in enumerate(probs.tolist())
            },
        })

    accuracy = correct / total if total else 0.0
    top3_accuracy = top3 / total if total else 0.0
    random_top1 = 1.0 / len(idx_to_label) if idx_to_label else 0.0
    random_top3 = min(3, len(idx_to_label)) / len(idx_to_label) if idx_to_label else 0.0
    return {
        "failure_samples": total,
        "failure_accuracy": accuracy,
        "retry_top1_accuracy": accuracy,
        "retry_top3_accuracy": top3_accuracy,
        "retry_random_top1_baseline": random_top1,
        "retry_random_top3_baseline": random_top3,
        "retry_top1_beats_random": accuracy >= random_top1,
        "planner_agreement_rate": accuracy,
        "skipped_unknown_failure_samples": skipped_unknown,
        "predictions": predictions,
    }


def build_strategy_label_map(dataset):
    if not isinstance(dataset, CodeTraceDataset):
        dataset = CodeTraceDataset.from_path(dataset)
    labels = sorted({
        sample.strategy_label
        for sample in dataset.strategy_samples
        if sample.strategy_label
    })
    return {label: idx for idx, label in enumerate(labels)}


def build_failure_label_map(dataset):
    if not isinstance(dataset, CodeTraceDataset):
        dataset = CodeTraceDataset.from_path(dataset)
    labels = sorted({
        sample.decision_label
        for sample in dataset.failure_samples
        if sample.decision_label
    })
    return {label: idx for idx, label in enumerate(labels)}


def save_file_ranker(model, feature_builder, out_dir, metrics=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "policy_kind": POLICY_KIND,
        "heads": ["file_ranker"],
        "model_config": {
            "input_dim": model.input_dim,
            "hidden_dim": model.hidden_dim,
        },
        "feature_config": {
            "text_dim": feature_builder.text_dim,
            "use_context_features": feature_builder.use_context_features,
            "observation_only": feature_builder.observation_only,
        },
        "state_dict": model.state_dict(),
        "metrics": metrics or {},
    }
    model_path = out_dir / "file_ranker.pt"
    torch.save(checkpoint, model_path)
    if metrics is not None:
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    return model_path


def save_strategy_classifier(model, feature_builder, label_to_idx, out_dir, metrics=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "policy_kind": POLICY_KIND,
        "heads": ["strategy_classifier"],
        "model_config": {
            "input_dim": model.input_dim,
            "num_labels": model.num_labels,
            "hidden_dim": model.hidden_dim,
        },
        "feature_config": {
            "text_dim": feature_builder.text_dim,
            "use_context_features": feature_builder.use_context_features,
            "observation_only": feature_builder.observation_only,
        },
        "label_to_idx": dict(label_to_idx),
        "state_dict": model.state_dict(),
        "metrics": metrics or {},
    }
    model_path = out_dir / "strategy_classifier.pt"
    torch.save(checkpoint, model_path)
    return model_path


def save_failure_classifier(model, feature_builder, label_to_idx, out_dir, metrics=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "policy_kind": POLICY_KIND,
        "heads": ["failure_classifier"],
        "model_config": {
            "input_dim": model.input_dim,
            "num_labels": model.num_labels,
            "hidden_dim": model.hidden_dim,
        },
        "feature_config": {
            "text_dim": feature_builder.text_dim,
            "use_context_features": feature_builder.use_context_features,
            "observation_only": feature_builder.observation_only,
        },
        "label_to_idx": dict(label_to_idx),
        "state_dict": model.state_dict(),
        "metrics": metrics or {},
    }
    model_path = out_dir / "failure_classifier.pt"
    torch.save(checkpoint, model_path)
    torch.save(checkpoint, out_dir / "retry_classifier.pt")
    return model_path


def load_file_ranker(path, device="cpu"):
    path = Path(path)
    if path.is_dir():
        path = path / "file_ranker.pt"
    checkpoint = torch.load(path, map_location=device)
    model_config = checkpoint["model_config"]
    feature_config = _feature_config_for_checkpoint(checkpoint)
    model = CodeFileRanker(**model_config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    feature_builder = CodeDecisionFeatureBuilder(**feature_config)
    return model, feature_builder, checkpoint.get("metrics", {})


def load_strategy_classifier(path, device="cpu"):
    path = Path(path)
    if path.is_dir():
        path = path / "strategy_classifier.pt"
    checkpoint = torch.load(path, map_location=device)
    model_config = checkpoint["model_config"]
    feature_config = _feature_config_for_checkpoint(checkpoint)
    model = CodeStrategyClassifier(**model_config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    feature_builder = CodeDecisionFeatureBuilder(**feature_config)
    label_to_idx = dict(checkpoint.get("label_to_idx") or {})
    return model, feature_builder, label_to_idx, checkpoint.get("metrics", {})


def load_failure_classifier(path, device="cpu"):
    path = Path(path)
    if path.is_dir():
        failure_path = path / "failure_classifier.pt"
        retry_path = path / "retry_classifier.pt"
        path = failure_path if failure_path.exists() else retry_path
    checkpoint = torch.load(path, map_location=device)
    model_config = checkpoint["model_config"]
    feature_config = _feature_config_for_checkpoint(checkpoint)
    model = CodeFailureClassifier(**model_config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    feature_builder = CodeDecisionFeatureBuilder(**feature_config)
    label_to_idx = dict(checkpoint.get("label_to_idx") or {})
    return model, feature_builder, label_to_idx, checkpoint.get("metrics", {})


def _strategy_tensors(dataset, feature_builder, label_to_idx, device):
    features = []
    targets = []
    for sample in dataset.strategy_samples:
        target_idx = label_to_idx.get(sample.strategy_label)
        if target_idx is None:
            continue
        features.append(feature_builder.strategy_features(sample))
        targets.append(target_idx)
    if not features:
        return (
            torch.zeros((0, feature_builder.feature_dim), dtype=torch.float32, device=device),
            torch.zeros((0,), dtype=torch.long, device=device),
        )
    return (
        _to_tensor(np.asarray(features, dtype=np.float32), device=device),
        torch.as_tensor(targets, dtype=torch.long, device=device),
    )


def _failure_tensors(dataset, feature_builder, label_to_idx, device):
    features = []
    targets = []
    for sample in dataset.failure_samples:
        target_idx = label_to_idx.get(sample.decision_label)
        if target_idx is None:
            continue
        features.append(feature_builder.failure_features(sample))
        targets.append(target_idx)
    if not features:
        return (
            torch.zeros((0, feature_builder.feature_dim), dtype=torch.float32, device=device),
            torch.zeros((0,), dtype=torch.long, device=device),
        )
    return (
        _to_tensor(np.asarray(features, dtype=np.float32), device=device),
        torch.as_tensor(targets, dtype=torch.long, device=device),
    )


def _feature_config_for_checkpoint(checkpoint):
    feature_config = dict(checkpoint.get("feature_config") or {})
    feature_config.setdefault("observation_only", False)
    if "use_context_features" not in feature_config:
        text_dim = int(feature_config.get("text_dim", 64))
        input_dim = int((checkpoint.get("model_config") or {}).get("input_dim", 0))
        legacy_dim = text_dim * 2 + CodeDecisionFeatureBuilder.BELIEF_DIM
        feature_config["use_context_features"] = input_dim != legacy_dim
    return feature_config


def _idx_to_labels(label_to_idx):
    labels = [None] * len(label_to_idx)
    for label, idx in label_to_idx.items():
        labels[int(idx)] = label
    return labels


def _to_tensor(value, device="cpu"):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=torch.float32)
    return torch.as_tensor(value, dtype=torch.float32, device=device)
