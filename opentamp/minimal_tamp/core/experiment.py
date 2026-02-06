from typing import List, Dict, Any, Optional, Iterator
from .config import TAMPConfig
import copy
import itertools

class ExperimentSuite:
    """A collection of experiment configurations."""
    
    def __init__(self, name: str = "default_suite"):
        self.name = name
        self.configs: List[TAMPConfig] = []
        
    def add(self, config: TAMPConfig):
        """Add a single configuration to the suite."""
        self.configs.append(config)
        
    def add_sweep(self, base_config: TAMPConfig, param_grid: Dict[str, List[Any]]):
        """
        Add a sweep of configurations based on a parameter grid.
        
        Args:
            base_config: The template configuration.
            param_grid: Dictionary mapping config paths (dot-separated) to lists of values.
                        e.g. {'training.learning_rate': [0.001, 0.0001], 'seed': [1, 2]}
        """
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        
        for combination in itertools.product(*values):
            new_config = base_config.clone()
            trial_suffix = []
            
            for i, key in enumerate(keys):
                val = combination[i]
                self._set_nested_attr(new_config, key, val)
                # Create a meaningful suffix for the trial name
                # Simplify key name (e.g. training.learning_rate -> learning_rate)
                short_key = key.split('.')[-1]
                trial_suffix.append(f"{short_key}={val}")
                
            # Append suffix to base trial name
            suffix_str = "_".join(trial_suffix)
            if new_config.trial_name:
                new_config.trial_name = f"{new_config.trial_name}_{suffix_str}"
            else:
                new_config.trial_name = suffix_str
                
            self.add(new_config)
            
    def _set_nested_attr(self, obj: Any, path: str, value: Any):
        """Set a nested attribute by dot-separated path."""
        parts = path.split('.')
        current = obj
        for part in parts[:-1]:
            if hasattr(current, part):
                current = getattr(current, part)
            else:
                raise AttributeError(f"Object {current} has no attribute {part}")
        
        last_part = parts[-1]
        if hasattr(current, last_part):
            setattr(current, last_part, value)
        else:
             raise AttributeError(f"Object {current} has no attribute {last_part}")

    def __iter__(self) -> Iterator[TAMPConfig]:
        return iter(self.configs)

    def __len__(self) -> int:
        return len(self.configs)
