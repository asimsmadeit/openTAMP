"""
Rollout logic for nav_2d domain: supports imitation learning with population/sample logic.
Uses the same pattern as grid_env_config / FullobsNavCustomRolloutLogic.
"""
import numpy as np
from opentamp.minimal_tamp.custom_rollout_logic import FullobsNavCustomRolloutLogic, HL_PARAM_CHANGE_THRESH


def _robot_positions_along_controls(plan, act_idx, controls_actions):
    """
    Compute robot position at the start of each control step.
    Mirrors plan_logic retiming: step_magnitude=0.3 along path.
    Returns list of (2,) arrays, same length as controls_actions.
    """
    action = plan.actions[act_idx]
    ts = action.active_timesteps
    rob = plan.params["rob"]
    pose = rob.pose[:, ts[0] : ts[1] + 1]  # (2, T+1)
    step_magnitude = 0.3

    seg_lengths = []
    for i in range(pose.shape[1] - 1):
        d = np.linalg.norm(pose[:, i + 1] - pose[:, i])
        seg_lengths.append(d)
    cum_lengths = np.concatenate([[0], np.cumsum(seg_lengths)])
    total_length = cum_lengths[-1]

    if total_length < 1e-8:
        return [pose[:, 0].copy()] * max(1, len(controls_actions))

    positions = []
    s = 0.0
    for _ in range(len(controls_actions)):
        seg_idx = np.searchsorted(cum_lengths, s, side="right") - 1
        seg_idx = min(seg_idx, len(seg_lengths) - 1)
        if seg_lengths[seg_idx] < 1e-8:
            positions.append(pose[:, seg_idx + 1].copy())
        else:
            t_local = (s - cum_lengths[seg_idx]) / seg_lengths[seg_idx]
            p0 = pose[:, seg_idx]
            p1 = pose[:, seg_idx + 1]
            pos = p0 + t_local * (p1 - p0)
            positions.append(pos.copy())
        s = min(s + step_magnitude, total_length)
    return positions


class Nav2DCustomRolloutLogic(FullobsNavCustomRolloutLogic):
    """
    Rollout logic for nav_2d domain.
    Uses population logic from FullobsNavCustomRolloutLogic (build_sample_entries, sample_pop_hook).
    Adapts get_auxiliary_info and get_task_param_from_plan_act_at_t for nav_2d actions.
    """

    def get_auxiliary_info(self, plan, act_idx, controls_actions, pln_ctx=None, custom_plan_logic=None):
        """
        Returns (controls_task_params, task_object_select_arr) for each control.
        Task param = ml_targ - robot_pos at start of step (relative target).
        Task object select: 0 for navigate_to_target, 1 for navigate_to_other_room.
        """
        n = len(controls_actions)
        if n == 0:
            return [], []

        act_name = plan.actions[act_idx].name
        acts = getattr(pln_ctx, "acts", None) or ["navigate_to_target", "navigate_to_other_room"]
        task_object_idx = acts.index(act_name) if act_name in acts else 0

        ml_targ = plan.params.get("ml_targ")
        if ml_targ is None:
            targ = np.zeros(2, dtype=np.float32)
        else:
            targ = np.asarray(ml_targ.value[:, 0], dtype=np.float32).flatten()[:2]

        positions = _robot_positions_along_controls(plan, act_idx, controls_actions)
        controls_task_params = [np.asarray(targ - pos, dtype=np.float32) for pos in positions]
        task_object_select_arr = [task_object_idx] * n
        return controls_task_params, task_object_select_arr

    def get_task_param_from_plan_act_at_t(self, plan, act_num, t):
        """Target position relative to robot at timestep t."""
        act_name = plan.actions[act_num].name
        rob = plan.params["rob"]
        ml_targ = plan.params.get("ml_targ")
        if ml_targ is None:
            return np.array([0.0, 0.0], dtype=np.float32)
        targ = np.asarray(ml_targ.value[:, 0]).flatten()[:2]
        rob_pos = np.asarray(rob.pose[:, t]).flatten()[:2]
        return np.asarray(targ - rob_pos, dtype=np.float32)

    def get_action_from_plan_act_at_t(self, plan, act_num, t):
        """Displacement from t to t+1, scaled for env (matches plan_logic retiming)."""
        rob = plan.params["rob"]
        disp = rob.pose[:, t + 1] - rob.pose[:, t]
        return np.asarray(disp * (1.0 / 0.3), dtype=np.float32)  # plan_logic uses /0.3

    def build_sample_entries(self, acts, obs_hist, task_idx, task_param, action, task_object_select, timesteps):
        """
        Nav_2d version: same as parent but uses navigate_to_target, navigate_to_other_room.
        navigate_to_target uses single obs (like navigate_to_found_target).
        """
        out = {}
        if isinstance(timesteps, (int, np.integer)):
            ts_list = [int(timesteps)]
        else:
            ts_list = [int(x) for x in timesteps]

        task_obj_size = self.get_task_object_onehot_size()
        task_param_dim = self.get_task_param_dim()
        acts_len = len(acts)
        raw_obs_len = None

        for k, t in enumerate(ts_list):
            task_id = int(task_idx[k])
            task_name = acts[task_id]

            if obs_hist is not None:
                hl_seq = np.array(obs_hist[: t + 1])
                if task_name in ("navigate_to_target", "navigate_to_other_room"):
                    hl_param_state = np.array(obs_hist[t])
                else:
                    hl_param_state = np.array(obs_hist[: t + 1])

                obj_idx = int(task_object_select[k]) if k < len(task_object_select) else 0
                # task_change=1 whenever the action in the plan changes: task_id, object, or param
                task_change = np.array([1]) if k == 0 else np.array([0])
                if k > 0:
                    prev_task_id = int(task_idx[k - 1])
                    prev_obj = int(task_object_select[k - 1]) if (k - 1) < len(task_object_select) else 0
                    prev_tp = np.asarray(task_param[k - 1], dtype=np.float64)
                    curr_tp = np.asarray(task_param[k], dtype=np.float64)
                    task_id_changed = task_id != prev_task_id
                    objects_changed = obj_idx != prev_obj
                    param_changed = (
                        prev_tp is not None and curr_tp is not None
                        and len(prev_tp) > 0 and len(curr_tp) > 0
                        and np.linalg.norm(curr_tp - prev_tp) > HL_PARAM_CHANGE_THRESH
                        and np.linalg.norm(prev_tp) < 0.5
                    )
                    if task_id_changed or objects_changed or param_changed:
                        task_change = np.array([1])

                # Encode as 100*task_id + 10*object + task_change for vararg [3, 8, 2] or [3, 5, 2]
                encoded = 100 * task_id + 10 * obj_idx + int(task_change.item())
                out.setdefault("hl", []).append((hl_seq, np.array([encoded], dtype=np.int64), t))
                tp = np.array(task_param[k])
                out.setdefault("hl_param_" + task_name, []).append((hl_param_state, tp, t))
                # LL: raw observation + task_param only (no past_acts, past_task_param, past_task_object, task_change)
                obs_full = np.array(obs_hist[t])
                task_change_dim = self.get_task_change_dim()
                if raw_obs_len is None:
                    raw_obs_len = obs_full.shape[0] - acts_len - task_param_dim - task_obj_size - task_change_dim
                raw_obs = obs_full[:raw_obs_len]
                proc_obs = np.concatenate([raw_obs, tp])
                act_t = np.array(action[k])
                out.setdefault(task_name, []).append((proc_obs.astype(np.float32), act_t, t))
        return out

    def sample_pop_hook(self, plan, env, act_idx, acts, hist_arr_dict, sample_dict):
        """Populate sample_dict using nav_2d build_sample_entries."""
        obs_hist_arr = hist_arr_dict["obs_hist"]
        task_hist_arr = hist_arr_dict["task_hist"]
        task_object_select_hist_arr = hist_arr_dict.get(
            "task_object_select_hist", [0] * len(task_hist_arr)
        )
        task_param_hist_arr = hist_arr_dict["task_param_hist"]
        actions_hist_arr = hist_arr_dict["actions_hist"]

        traj = getattr(env, "trajectory", None)
        has_iff = traj and traj.get("inputs_for_earliest_fail_event")
        if has_iff:
            iff = traj["inputs_for_earliest_fail_event"]
            iff_hl = np.asarray(iff["hl"], dtype=np.float32)
            prepended_obs_hist_arr = np.concatenate(
                [iff_hl, np.asarray(obs_hist_arr, dtype=np.float32)], axis=0
            )
            # First timestep of new episode (after correction) signals task change
            self.preprocess_obs_hist_task_change_at_episode_starts(
                prepended_obs_hist_arr, [len(iff_hl)]
            )
            built = self.build_sample_entries(
                acts,
                iff_hl,
                iff["hl_actions_history"],
                iff["hl_param_history"],
                iff["ll_actions_history"],
                iff["hl_selected_objects_history"],
                list(range(traj.get("earliest_fail_idx", len(iff["hl_actions_history"])))),
            )
            for k, vals in built.items():
                sample_dict.setdefault(k, []).extend(vals)
        else:
            prepended_obs_hist_arr = obs_hist_arr

        if len(task_hist_arr) > 0:
            offset = len(prepended_obs_hist_arr) - len(obs_hist_arr)
            ts2 = [offset + i for i in range(len(task_hist_arr))]
            built2 = self.build_sample_entries(
                acts,
                prepended_obs_hist_arr,
                task_hist_arr,
                task_param_hist_arr,
                actions_hist_arr,
                task_object_select_hist_arr,
                ts2,
            )
            for k, vals in built2.items():
                sample_dict.setdefault(k, []).extend(vals)
