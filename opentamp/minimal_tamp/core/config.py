from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
import json
import os

@dataclass
class SchedulerConfig:
    """Configuration for Learning Rate Scheduler."""
    cycle_length: int = 6000
    warmup_prop: float = 0.1
    min_lr_scale: float = 0.1

@dataclass
class TrainingConfig:
    """Configuration for Training Phase."""
    max_num_iter: int = 20000
    batch_size: int = 64
    batch_size_recur: int = 8
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    grad_clip_norm: float = 5.0
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    vararg_config: List[int] = field(default_factory=lambda: [0, 0])
    
    # Shared-memory buffer sizes
    buffer_size_recur: int = 2000   # max_size for recurrent policies (hl, hl_param)
    buffer_size: int = 40000        # max_size for non-recurrent policies
    trajectory_buffer_size: int = 500  # max_trajectories for ThreadSafeTrajectoryDataset
    memmap_dir: Optional[str] = None  # Directory used for dataset-backed memmap files
    
    # List of metric names to track during training
    metrics: List[str] = field(default_factory=lambda: ["loss", "grad_norm"])

@dataclass
class RolloutConfig:
    """Configuration for Rollout Phase."""
    interval: int = 5
    video_save_freq: int = 10
    num_rollouts: int = 20
    
    # List of metric names to calculate during rollout
    metrics: List[str] = field(default_factory=lambda: ["success_rate", "throughput", "failure_reason"])

@dataclass
class PlanningConfig:
    """Configuration for Planning Phase."""
    num_plans: int = 20
    save_gifs: bool = True
    debug_breakpoint: bool = True  # If True, breakpoint() at start of plan_only mode
    record_data_for_debug: bool = False  # If True, enable data writing during planning (uses rollout_logic)
    planner_strategy: str = "fd"
    fixed_action_sequence: List[Dict[str, Any]] = field(default_factory=list)
    
    # Metrics specific to planning
    metrics: List[str] = field(default_factory=lambda: ["success_rate", "planning_time", "plan_length"])

@dataclass
class EnvironmentConfig:
    """Configuration for the Simulation Environment."""
    env_type: str = "test_spec"  # String identifier for registry (test_spec for debug_suite)
    domain_file: str = "minimal_tamp/test_newspec_domain/test_newspec_meta.json"
    acts_file: str = "minimal_tamp/test_newspec_domain/test_newspec_acts.json"
    problem_file: str = "minimal_tamp/test_newspec_domain/test_newspec_prob.json"
    plan_logic_type: str = "test_spec"  # Identifier for plan logic registry
    rollout_logic_type: str = "test_spec"  # Identifier for rollout logic registry
    plan_context_type: str = "test_spec"  # Identifier for plan context registry
    img_obs_size: Optional[int] = None  # Image/observation resolution (e.g. 64 or 128). None = env default.
    task_loader_type: str = "none"
    dataset_name: str = ""
    dataset_split: str = "test"
    dataset_limit: Optional[int] = None
    
@dataclass
class TAMPConfig:
    """Main Configuration for TAMP System."""
    trial_name: str = "default_experiment"
    seed: int = 42
    
    # Experiment control
    mode: str = "full" # "full", "planning", "training", "rollout"
    num_plan_servers: int = 8
    num_rollout_servers: int = 8
    num_gpus: int = 1
    use_cuda: bool = True
    
    # Timing (seconds)
    time_before_train: float = 60.0
    time_before_rollout: float = 120.0
    time_before_feedback: float = 180.0
    total_run_time: float = 300.0
    
    # Model specific
    recur_hl: bool = False
    separate_hl_param: bool = False
    img_prefix: Optional[int] = None
    
    # Sub-configs
    env: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    
    # Transient runtime objects (not saved to JSON)
    model_dict: Dict[str, Any] = field(default_factory=dict, repr=False)
    
    def save(self, path: str):
        """Save configuration to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # Exclude model_dict from serialization
        data = asdict(self)
        if 'model_dict' in data:
            del data['model_dict']
            
        with open(path, 'w') as f:
            json.dump(data, f, indent=4)
            
    @classmethod
    def load(cls, path: str) -> 'TAMPConfig':
        """Load configuration from a JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        # Helper to reconstruct nested dataclasses
        def reconstruct(klass, d):
            field_names = set(f.name for f in klass.__dataclass_fields__.values())
            valid_data = {k: v for k, v in d.items() if k in field_names}
            return klass(**valid_data)

        # Basic reconstruction logic (could be made more generic with dacite/pydantic)
        # We manually unpack known nested configs for robustness
        env_data = data.pop('env', {})
        train_data = data.pop('training', {})
        rollout_data = data.pop('rollout', {})
        plan_data = data.pop('planning', {})
        
        sched_data = train_data.pop('scheduler', {})
        train_data['scheduler'] = reconstruct(SchedulerConfig, sched_data)
        
        config = reconstruct(cls, data)
        config.env = reconstruct(EnvironmentConfig, env_data)
        config.training = reconstruct(TrainingConfig, train_data)
        config.rollout = reconstruct(RolloutConfig, rollout_data)
        config.planning = reconstruct(PlanningConfig, plan_data)
        
        return config

    def clone(self) -> 'TAMPConfig':
        """Create a deep copy of the config."""
        import copy
        return copy.deepcopy(self)
