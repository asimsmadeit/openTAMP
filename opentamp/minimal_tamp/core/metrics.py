from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import numpy as np
import time

class Metric(ABC):
    """Abstract Base Class for all metrics."""
    
    def __init__(self):
        self.reset()
        
    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the metric for reporting."""
        pass

    @abstractmethod
    def reset(self):
        """Reset internal state."""
        pass

    @abstractmethod
    def update(self, step_data: Dict[str, Any]):
        """Update metric with data from a single step or episode."""
        pass

    @abstractmethod
    def compute(self) -> Dict[str, float]:
        """Compute the final metric value(s)."""
        pass

# --- Planning Metrics ---

class SuccessRateMetric(Metric):
    def __init__(self):
        super().__init__()
        
    @property
    def name(self) -> str:
        return "success_rate"

    def reset(self):
        self.successes = 0
        self.total = 0

    def update(self, step_data: Dict[str, Any]):
        if 'success' in step_data:
            self.successes += 1 if step_data['success'] else 0
            self.total += 1

    def compute(self) -> Dict[str, float]:
        if self.total == 0:
            return {"success_rate": 0.0}
        return {"success_rate": self.successes / self.total}

class PlanningTimeMetric(Metric):
    def __init__(self):
        super().__init__()
        
    @property
    def name(self) -> str:
        return "planning_time"

    def reset(self):
        self.times = []

    def update(self, step_data: Dict[str, Any]):
        if 'duration' in step_data:
            self.times.append(step_data['duration'])

    def compute(self) -> Dict[str, float]:
        if not self.times:
            return {"mean_planning_time": 0.0}
        return {
            "mean_planning_time": float(np.mean(self.times)),
            "std_planning_time": float(np.std(self.times))
        }

class PlanLengthMetric(Metric):
    def __init__(self):
        super().__init__()

    @property
    def name(self) -> str:
        return "plan_length"

    def reset(self):
        self.lengths = []

    def update(self, step_data: Dict[str, Any]):
        if 'plan_length' in step_data:
            self.lengths.append(step_data['plan_length'])

    def compute(self) -> Dict[str, float]:
        if not self.lengths:
            return {"mean_plan_length": 0.0}
        return {
            "mean_plan_length": float(np.mean(self.lengths)),
            "max_plan_length": float(np.max(self.lengths))
        }

# --- Rollout Metrics ---

class ThroughputMetric(Metric):
    def __init__(self):
        super().__init__()
        self.start_time = time.time()
        self.samples = 0

    @property
    def name(self) -> str:
        return "throughput"

    def reset(self):
        self.start_time = time.time()
        self.samples = 0

    def update(self, step_data: Dict[str, Any]):
        # Can handle direct sample count or inferred from step
        if 'num_samples' in step_data:
            self.samples += step_data['num_samples']
        else:
            self.samples += 1

    def compute(self) -> Dict[str, float]:
        elapsed = time.time() - self.start_time
        if elapsed < 1e-6:
            return {"samples_per_second": 0.0}
        return {"samples_per_second": self.samples / elapsed}

class FailureReasonMetric(Metric):
    def __init__(self):
        super().__init__()
        
    @property
    def name(self) -> str:
        return "failure_reasons"

    def reset(self):
        self.reasons = {}

    def update(self, step_data: Dict[str, Any]):
        reason = step_data.get('failure_reason')
        if reason:
            self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def compute(self) -> Dict[str, float]:
        # Flattens reasons into reason_X: count keys
        return {f"reason_{k}": v for k, v in self.reasons.items()}

# --- Training Metrics ---

class LossMetric(Metric):
    def __init__(self):
        super().__init__()
        
    @property
    def name(self) -> str:
        return "loss"

    def reset(self):
        self.losses = []

    def update(self, step_data: Dict[str, Any]):
        if 'loss' in step_data:
            val = step_data['loss']
            # Handle torch tensors
            if hasattr(val, 'item'):
                val = val.item()
            self.losses.append(val)

    def compute(self) -> Dict[str, float]:
        if not self.losses:
            return {"mean_loss": 0.0}
        return {"mean_loss": float(np.mean(self.losses))}

class GradNormMetric(Metric):
    def __init__(self):
        super().__init__()
        
    @property
    def name(self) -> str:
        return "grad_norm"

    def reset(self):
        self.norms = []

    def update(self, step_data: Dict[str, Any]):
        if 'grad_norm' in step_data:
            val = step_data['grad_norm']
            if hasattr(val, 'item'):
                val = val.item()
            self.norms.append(val)

    def compute(self) -> Dict[str, float]:
        if not self.norms:
            return {"mean_grad_norm": 0.0}
        return {"mean_grad_norm": float(np.mean(self.norms))}

# --- Registry ---

METRIC_REGISTRY = {
    # Planning
    "success_rate": SuccessRateMetric,
    "planning_time": PlanningTimeMetric,
    "plan_length": PlanLengthMetric,
    
    # Rollout
    "throughput": ThroughputMetric,
    "failure_reason": FailureReasonMetric,
    
    # Training
    "loss": LossMetric,
    "grad_norm": GradNormMetric,
}

def get_metric(name: str) -> Metric:
    """Factory method to get a metric instance by name."""
    if name not in METRIC_REGISTRY:
        raise ValueError(f"Metric '{name}' not found in registry. Available: {list(METRIC_REGISTRY.keys())}")
    return METRIC_REGISTRY[name]()
