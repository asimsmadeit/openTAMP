"""
Sampler for nav_2d planning: uses OSQP/ToySolver to compute robot pose trajectory.
API: (plan, a_num, pln_ctx, param_group) -> param_dict
"""
import copy
import numpy as np

from opentamp.pma.custom_solvers.toy_solver import ToySolver

MIDPOINT_INIT_ACTIONS = {"nav_to_targ_and_observe", "navigate_to_other_room"}
NUM_MIDPOINT_INIT_ATTEMPTS = 1


def _param_vec2(param, attr):
    value = np.asarray(getattr(param, attr), dtype=np.float64)
    return value.reshape(2, -1)[:, 0].copy()


def _sample_point_in_room(room_param):
    low = _param_vec2(room_param, "low_bound")
    high = _param_vec2(room_param, "high_bound")
    margin = 0.25
    if np.any(high - low <= 2 * margin):
        margin = 0.0
    return np.random.uniform(low + margin, high - margin)


def _seed_midpoint_pose(action, ts):
    if action.name not in MIDPOINT_INIT_ACTIONS:
        return

    rob = action.params[0]
    room = action.params[1] if action.name == "navigate_to_other_room" else action.params[2]
    goal_param = action.params[5] if action.name == "navigate_to_other_room" else action.params[1]
    goal_attr = "value"

    start = rob.pose[:, ts[0]].copy()
    midpoint = _sample_point_in_room(room)
    goal = _param_vec2(goal_param, goal_attr)

    n_steps = ts[1] - ts[0] + 1
    mid_idx = n_steps // 2
    first = np.linspace(start, midpoint, mid_idx + 1).T
    second = np.linspace(midpoint, goal, n_steps - mid_idx).T[:, 1:]
    rob.pose[:, ts[0] : ts[1] + 1] = np.concatenate([first, second], axis=1)


def nav_2d_pose_sampler(plan, a_num, pln_ctx, param_group):
    """
    Sample robot pose trajectory using OSQP planner.
    Returns param_dict with pose from the solved plan (cloned).
    """
    max_attempts = NUM_MIDPOINT_INIT_ATTEMPTS if plan.actions[a_num].name in MIDPOINT_INIT_ACTIONS else 1
    plan_clone = None
    action = None
    ts = None
    success = False
    for _ in range(max_attempts):
        plan_clone = copy.deepcopy(plan)
        action = plan_clone.actions[a_num]
        ts = action.active_timesteps

        # Ensure current context is loaded for env objects
        for pred in action.preds:
            pred["pred"].env = pln_ctx

        action.state_inds = pln_ctx.get_state_inds()
        _seed_midpoint_pose(action, ts)

        ll_solver = ToySolver()
        success = ll_solver.solve_action(
            action,
            callback=None,
            n_resamples=1,
            active_ts=(ts[0], ts[1]),
            verbose=False,
            force_init=False,
            init_traj=[],
            debug=False,
        )

        if success:
            break

    if not success:
        return None

    # Extract param_dict from the solved plan (as in OSQP_sampler).
    # fill_param_with_sample expects sample[p.name][attr] to fill arr[:, ts[0]+1:ts[1]+1]
    param_dict = {}
    for p in action.params:
        attr_dict = {}
        for attr in p.attrs:
            if attr in ("name", "_type"):
                continue
            val = getattr(p, attr)
            if not p.is_symbol() and isinstance(val, np.ndarray):
                attr_dict[attr] = val[:, ts[0] + 1 : ts[1] + 1].copy()
            else:
                attr_dict[attr] = val
        param_dict[p.name] = attr_dict

    return param_dict
