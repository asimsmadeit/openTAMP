"""
Minimal test domain for plan_only mode: stub classes and trivial env for debug_suite.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from opentamp.minimal_tamp.custom_plan_logic import AbstractCustomPlanLogic


class TestSpecPlnCtx:
    """Stub planning context that only stores x0."""

    def __init__(self, x0):
        self.x0 = np.array(x0, dtype=np.float64)
        self.state = self.x0.copy()

    def get_task_object_select(self, plan_action):
        """Blank: return 0 (safe default for rollout's onehot indexing)."""
        return 0


class TestSpecGymEnv(gym.Env):
    """Trivial Gymnasium env with 2D obs [0., 0.] and state [0., 0.]."""

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0]),
            high=np.array([0.0, 0.0]),
            shape=(2,),
            dtype=np.float64,
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0]),
            high=np.array([1.0, 1.0]),
            shape=(2,),
            dtype=np.float64,
        )
        self._state = np.array([0.0, 0.0], dtype=np.float64)
        self.pln_ctx = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._state = np.array([0.0, 0.0], dtype=np.float64)
        return np.array([0.0, 0.0], dtype=np.float64), {}

    def step(self, action):
        return np.array([0.0, 0.0], dtype=np.float64), 0.0, False, False, {}

    def get_state(self):
        return self._state.copy()

    def render(self):
        return np.zeros((64, 64, 3), dtype=np.uint8)


def get_plan_ctx(env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
    """Create TestSpecPlnCtx from env state."""
    x0 = env.get_state()
    pln_ctx = TestSpecPlnCtx(x0)
    env.pln_ctx = pln_ctx
    return pln_ctx


class TestSpecCustomPlanLogic(AbstractCustomPlanLogic):
    """Custom plan logic for test_spec: subclasses AbstractCustomPlanLogic with minimal implementations."""

    def get_plan_ctx(self, env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
        return get_plan_ctx(env, trajectory, model_save_path, acts, config, model_locks)

    def get_controls_from_action(self, plan, act_idx, custom_rollout_logic=None):
        """Return trivial actions and task_params: each a single [0., 0.]."""
        return [np.array([0.0, 0.0])], [np.array([0.0, 0.0])]


class TestSpecCustomRolloutLogic:
    """Minimal rollout logic for plan_only mode."""

    def get_task_param_from_plan_act_at_t(self, plan, act_num, t):
        return np.array([0.0, 0.0], dtype=np.float64)

    def get_action_from_plan_act_at_t(self, plan, act_num, t):
        return np.array([0.0, 0.0], dtype=np.float64)

    def env_step_rollout(self, pln_ctx, plan, act_idx):
        return pln_ctx
