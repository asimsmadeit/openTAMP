"""
Rollout logic for nav_2d_belief domain.
- Task params: relative distance from current position to end of action (end_pos - curr_pos)
- Task object select: one-hot (zeros for non-room-change); for navigate_to_other_room: wall of door
  (1=top, 2=right, 3=bottom, 4=left) in the current room
"""
import numpy as np
from opentamp.minimal_tamp.custom_rollout_logic import FullobsNavCustomRolloutLogic, HL_PARAM_CHANGE_THRESH
from opentamp.minimal_tamp.nav_2d_domain.rollout_logic import _robot_positions_along_controls
from opentamp.minimal_tamp.nav_2d_domain.plan_logic import _parse_rooms_doors_from_state
from opentamp.envs.nav_2d_rooms_env import _compute_walls_and_door_connections, _rect_contains_point

# nav_2d_belief actions
NAV_BELIEF_ACTS = ["nav_to_targ_and_observe", "nav_to_certain_targ", "navigate_to_other_room"]
ROOM_CHANGE_ACT = "navigate_to_other_room"


def _room_of_point(pos, rooms):
    """Return room index if point is inside a room, else None."""
    pos = np.asarray(pos, dtype=np.float64)
    for ri, room in enumerate(rooms):
        if _rect_contains_point(room, pos):
            return ri
    return None


def _doors_in_room_order_topleft_clockwise(room_idx, doors, door_connections, room):
    """
    Order door indices for doors that connect to the given room, from top-left corner
    of THAT ROOM going clockwise. Top-left = (rx_lo, ry_hi). Clockwise: right, down, left, up.
    Returns list of (global_door_idx, local_idx) or just global indices in order.
    """
    if not doors or not door_connections or room is None:
        return []
    (rx_lo, ry_lo), (rx_hi, ry_hi) = room
    top_left = (float(rx_lo), float(ry_hi))
    # Doors that connect to this room
    door_centers = []
    for di, door in enumerate(doors):
        ri, rj = door_connections[di] if di < len(door_connections) else (0, 0)
        if ri != room_idx and rj != room_idx:
            continue
        (d0, d1) = door
        cx = (d0[0] + d1[0]) / 2.0
        cy = (d0[1] + d1[1]) / 2.0
        door_centers.append((di, cx, cy))
    # Clockwise from top-left: atan2(dx, -dy) gives right=0, down=90, left=180, up=270
    def sort_key(item):
        di, cx, cy = item
        dx, dy = cx - top_left[0], cy - top_left[1]
        return (np.arctan2(dx, -dy), cx, cy)
    door_centers.sort(key=sort_key)
    return [di for di, _, _ in door_centers]


def _door_wall_for_room(door, room):
    """
    Return 1 (top), 2 (right), 3 (bottom), or 4 (left) based on which wall of the room
    the door is on. Uses door center and room bounds.
    """
    (rx_lo, ry_lo), (rx_hi, ry_hi) = room
    (d0, d1) = door
    cx = (d0[0] + d1[0]) / 2.0
    cy = (d0[1] + d1[1]) / 2.0
    tol = 1e-2
    if abs(cy - ry_hi) < tol:
        return 1  # top
    if abs(cx - rx_hi) < tol:
        return 2  # right
    if abs(cy - ry_lo) < tol:
        return 3  # bottom
    if abs(cx - rx_lo) < tol:
        return 4  # left
    return 0  # default/unknown


def _door_onehot_for_action(plan, act_idx, state, onehot_size):
    """
    Return one-hot array (size onehot_size) for the door in navigate_to_other_room,
    or zeros for non-room-change. Door wall: 1=top, 2=right, 3=bottom, 4=left.
    Index 0 is used for non-room-change or unknown.
    """
    out = np.zeros(onehot_size, dtype=np.float32)
    action = plan.actions[act_idx]
    if action.name != ROOM_CHANGE_ACT:
        out[0] = 1.0
        return out
    pose_len, rooms, doors, door_connections = _parse_rooms_doors_from_state(state)
    if not doors or not rooms:
        out[0] = 1.0
        return out
    robot_pos = state[:2]
    room_idx = _room_of_point(robot_pos, rooms)
    if room_idx is None:
        out[0] = 1.0
        return out
    room = rooms[room_idx]
    door_order = _doors_in_room_order_topleft_clockwise(room_idx, doors, door_connections, room)
    if not door_order:
        out[0] = 1.0
        return out
    # Params: [?robot, ?room, ?other_room, ?door, ?vantage_room, ?vantage_other]
    door_param = action.params[3] if len(action.params) > 3 else None
    if door_param is None:
        out[0] = 1.0
        return out
    door_center = np.asarray(door_param.value[:, 0]).flatten()[:2]
    for di in door_order:
        (d0, d1) = doors[di]
        cx = (d0[0] + d1[0]) / 2.0
        cy = (d0[1] + d1[1]) / 2.0
        if np.linalg.norm(door_center - np.array([cx, cy])) < 1e-6:
            wall = _door_wall_for_room(doors[di], room)
            wall_idx = min(wall, onehot_size - 1) if wall >= 1 else 0
            out[wall_idx] = 1.0
            return out
    out[0] = 1.0
    return out


class Nav2DBeliefCustomRolloutLogic(FullobsNavCustomRolloutLogic):
    """
    Rollout logic for nav_2d_belief domain.
    - Task params: relative distance from current position to end of action (end_pos - curr_pos)
    -     Task object select: one-hot (zeros for non-room-change); door wall (1=top, 2=right,
      3=bottom, 4=left) for navigate_to_other_room
    """

    def get_task_object_onehot_size(self):
        """5: index 0=non-room-change, 1=top, 2=right, 3=bottom, 4=left wall."""
        return 5

    def get_auxiliary_info(self, plan, act_idx, controls_actions, pln_ctx=None, custom_plan_logic=None):
        n = len(controls_actions)
        if n == 0:
            return [], []

        act_name = plan.actions[act_idx].name
        state = np.asarray(pln_ctx.state, dtype=np.float64) if pln_ctx is not None else None
        task_obj_size = self.get_task_object_onehot_size()

        # Task object select: one-hot for door (or zeros for non-room-change)
        if act_name == ROOM_CHANGE_ACT and state is not None:
            task_object_onehot = _door_onehot_for_action(plan, act_idx, state, task_obj_size)
        else:
            task_object_onehot = np.zeros(task_obj_size, dtype=np.float32)
            task_object_onehot[0] = 1.0

        # Task params: relative distance from current position to end of action (end_pos - curr_pos)
        positions = _robot_positions_along_controls(plan, act_idx, controls_actions)
        ts = plan.actions[act_idx].active_timesteps
        rob = plan.params["rob"]
        end_pos = np.asarray(rob.pose[:, ts[1]], dtype=np.float64).flatten()[:2]
        controls_task_params = [np.asarray(end_pos - pos, dtype=np.float32) for pos in positions]

        task_object_select_arr = [task_object_onehot.copy()] * n
        return controls_task_params, task_object_select_arr

    def get_task_param_from_plan_act_at_t(self, plan, act_num, t):
        """Relative distance from current position to end of action."""
        rob = plan.params["rob"]
        ts = plan.actions[act_num].active_timesteps
        curr_pos = np.asarray(rob.pose[:, t], dtype=np.float64).flatten()[:2]
        end_pos = np.asarray(rob.pose[:, ts[1]], dtype=np.float64).flatten()[:2]
        return np.asarray(end_pos - curr_pos, dtype=np.float32)

    def get_action_from_plan_act_at_t(self, plan, act_num, t):
        rob = plan.params["rob"]
        disp = rob.pose[:, t + 1] - rob.pose[:, t]
        return np.asarray(disp * (1.0 / 0.3), dtype=np.float32)

    @staticmethod
    def _task_object_to_index(obj, default=0):
        """Convert task_object (one-hot array or index) to scalar index for HL action encoding."""
        arr = np.asarray(obj)
        if arr.ndim >= 1 and arr.size > 1:
            return int(np.argmax(arr))
        if arr.size == 1:
            return int(arr.item())
        return default

    def build_sample_entries(self, acts, obs_hist, task_idx, task_param, action, task_object_select, timesteps):
        out = {}
        if isinstance(timesteps, (int, np.integer)):
            ts_list = [int(timesteps)]
        else:
            ts_list = [int(x) for x in timesteps]

        task_obj_size = self.get_task_object_onehot_size()
        task_param_dim = self.get_task_param_dim()
        acts_len = len(acts)
        # obs_hist[t] = [raw_obs | past_acts | past_task_param | past_task_object | task_change]; LL needs raw_obs + task_param only
        raw_obs_len = None
        task_change_dim = self.get_task_change_dim()
        if obs_hist is not None and len(obs_hist) > 0:
            raw_obs_len = obs_hist[0].shape[0] - acts_len - task_param_dim - task_obj_size - task_change_dim

        for k, t in enumerate(ts_list):
            task_id = int(task_idx[k])
            task_name = acts[task_id]

            if obs_hist is not None:
                hl_seq = np.array(obs_hist[: t + 1])
                # hl_param_state: base_obs + hl_param from obs_hist/task_param; hl_action, hl_object, task_change from [1:next]
                hl_param_state = np.array(obs_hist[: t + 1], dtype=np.float32).copy()
                ptp_start = raw_obs_len + acts_len
                ptp_end = ptp_start + task_param_dim
                task_obj_start = ptp_end
                task_obj_end = task_obj_start + task_obj_size
                task_change_start = task_obj_end
                # Replace past_task_param with task_param[i-1] (hl_param prediction)
                
                # Shift hl_action, hl_object, task_change by +1
                obs_next = np.array(obs_hist[1: min(t + 2, len(obs_hist)+1)], dtype=np.float32)
                hl_param_state[:min(t+1, len(obs_next)), raw_obs_len:ptp_start] = obs_next[:, raw_obs_len:ptp_start]
                hl_param_state[:min(t+1, len(obs_next)), task_obj_start:task_obj_end] = obs_next[:, task_obj_start:task_obj_end]
                hl_param_state[:min(t+1, len(obs_next)), task_change_start:] = obs_next[:, task_change_start:]

                door_idx = Nav2DBeliefCustomRolloutLogic._task_object_to_index(
                    task_object_select[k] if k < len(task_object_select) else 0
                )
                # task_change from next obs final entry (past_task_change_idx) when present
                task_change = np.array([0.0])
                if k + 1 < len(ts_list):
                    next_t = ts_list[k + 1]
                    task_change = np.array([float(obs_hist[next_t][-1])])
                # Encode as 100*task_id + 10*object + task_change for vararg [3, 5, 2]
                encoded = 100 * task_id + 10 * door_idx + int(task_change.item())
                out.setdefault("hl", []).append((hl_seq, np.array([encoded], dtype=np.int64), t))
                tp = np.array(task_param[k])
                out.setdefault("hl_param_" + task_name, []).append((hl_param_state, tp, t))
                # LL: raw observation + task_param only (no past_acts, past_task_param, past_task_object, task_change)
                obs_full = np.array(obs_hist[t])
                if raw_obs_len is None:
                    raw_obs_len = obs_full.shape[0] - acts_len - task_param_dim - task_obj_size - task_change_dim
                raw_obs = obs_full[:raw_obs_len]
                proc_obs = np.concatenate([raw_obs, tp])
                act_t = np.array(action[k])
                out.setdefault(task_name, []).append((proc_obs.astype(np.float32), act_t, t))
        return out

    def sample_pop_hook(self, plan, env, act_idx, acts, hist_arr_dict, sample_dict):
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
            prepended_obs_hist_arr = np.concatenate(
                [iff_hl, np.asarray(obs_hist_arr, dtype=np.float32)], axis=0
            )
            # First timestep of new episode (after correction) signals task change
            self.preprocess_obs_hist_task_change_at_episode_starts(
                prepended_obs_hist_arr, [len(iff_hl)]
            )
        else:
            prepended_obs_hist_arr = np.asarray(obs_hist_arr, dtype=np.float32).copy()
            self.preprocess_obs_hist_task_change_at_episode_starts(prepended_obs_hist_arr, [0])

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
