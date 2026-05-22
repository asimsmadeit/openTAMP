"""Rollout data collection logic for the coding agent domain.

Tells the framework what auxiliary info to record at each timestep
during plan execution. Used by the RolloutServer to collect training
data for planner distillation.

The task parameter is an encoding of the user request context.
The task object is which action type is executing (localize=0, repair=1, validate=2).
"""

import numpy as np

from opentamp.minimal_tamp.custom_rollout_logic import AbstractCustomRolloutLogic
from opentamp.minimal_tamp.code_domain.constants import (
    ACTION_TYPE_IDX, ALL_ACTIONS,
)


class CodeCustomRolloutLogic(AbstractCustomRolloutLogic):
    """Rollout logic for collecting coding agent training data.

    Follows the same interface as Nav2DCustomRolloutLogic:
      - get_task_param_dim(): dimension of task parameter vector
      - get_task_object_onehot_size(): number of action types
      - get_auxiliary_info(): per-step auxiliary data for training
      - postproc_obs(): combine observation with task params
      - sample_pop_hook(): package rollout data into training samples
    """

    TASK_PARAM_DIM = 128
    CONTROL_OP_IDX = {
        "search_codebase": 0,
        "select_file": 1,
        "generate_patch": 2,
        "apply_patch": 3,
        "check_syntax": 4,
        "run_tests": 5,
        "evaluate_intent": 6,
    }

    def get_task_param_dim(self):
        return self.TASK_PARAM_DIM

    def get_task_object_onehot_size(self):
        """3 action types: localize, repair, validate."""
        return 3

    def get_task_change_dim(self):
        return 1

    def get_auxiliary_info(self, plan, act_idx, controls_actions,
                          pln_ctx=None, custom_plan_logic=None):
        """Return per-control-step auxiliary data.

        Args:
            plan: The Plan object.
            act_idx: Index of the current action in the plan.
            controls_actions: List of control dicts for this action.
            pln_ctx: CodePlnCtx with user_request and belief.
            custom_plan_logic: CodeCustomPlanLogic instance.

        Returns:
            (controls_task_params, task_object_select_arr)
            - controls_task_params: list of numpy arrays, one per control step
            - task_object_select_arr: list of ints, action type index per step
        """
        n = len(controls_actions)
        act_name = plan.actions[act_idx].name
        act_type_idx = ACTION_TYPE_IDX.get(act_name, 0)

        # Encode user request as task parameter
        task_param = np.zeros(self.TASK_PARAM_DIM, dtype=np.float32)
        if pln_ctx and hasattr(pln_ctx, "user_request") and pln_ctx.user_request:
            # Deterministic hash-based encoding as placeholder
            # Replace with sentence embedding when LLM backend is ready
            h = hash(pln_ctx.user_request) % (2**31)
            rng = np.random.RandomState(h)
            task_param = rng.randn(self.TASK_PARAM_DIM).astype(np.float32)

        controls_task_params = [task_param.copy() for _ in range(n)]
        task_object_select_arr = [act_type_idx] * n

        return controls_task_params, task_object_select_arr

    def postproc_obs(self, obs, task_param, task_name):
        """Concatenate observation with task parameter."""
        return np.concatenate([obs, task_param])

    def encode_control_action(self, action):
        """Encode a code-domain control dict for numeric rollout buffers."""
        if not isinstance(action, dict):
            return np.asarray(action, dtype=np.float32).reshape(-1)
        op = action.get("op", "")
        params = action.get("params", {}) or {}
        op_idx = self.CONTROL_OP_IDX.get(op, -1)
        has_file = 1.0 if params.get("file") or params.get("file_name") else 0.0
        has_patch = 1.0 if params.get("patch") else 0.0
        num_tests = float(len(params.get("tests", []) or []))
        return np.array([op_idx, has_file, has_patch, num_tests], dtype=np.float32)

    def sample_pop_hook(self, plan, env, act_idx, acts, hist_arr_dict, sample_dict):
        """Package collected rollout data into training samples.

        Groups data by action type for per-action policy training.
        Also records HL-level action selection decisions.
        """
        if not hist_arr_dict or not hist_arr_dict.get("obs_hist"):
            return

        obs_arr = hist_arr_dict["obs_hist"]
        actions_arr = hist_arr_dict.get("actions_hist", [])
        task_arr = hist_arr_dict.get("task_hist", [])

        action_names = list(ALL_ACTIONS)

        for t_idx in range(len(obs_arr)):
            act_name_idx = task_arr[t_idx] if t_idx < len(task_arr) else 0

            # Per-action policy samples
            if act_name_idx < len(action_names):
                act_name = action_names[act_name_idx]
                sample_dict.setdefault(act_name, []).append(
                    (obs_arr[t_idx],
                     actions_arr[t_idx] if t_idx < len(actions_arr) else None,
                     t_idx)
                )

            # HL policy: action selection at action boundaries
            sample_dict.setdefault("hl", []).append(
                (obs_arr[t_idx], act_name_idx, t_idx)
            )

    def env_step_rollout(self, env, obs, action, pln_ctx=None):
        """Execute one step in the environment during rollout.

        Args:
            env: CodeEnv instance.
            obs: Current observation.
            action: Control dict ({"op": ..., "params": ...}).
            pln_ctx: CodePlnCtx for belief updates.

        Returns:
            (next_obs, reward, done, info)
        """
        obs_next, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        return obs_next, reward, done, info
