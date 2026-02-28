"""
Sampler for nav_2d planning: uses OSQP/ToySolver to compute robot pose trajectory.
API: (plan, a_num, pln_ctx, param_group) -> param_dict
"""
import copy
import numpy as np

from opentamp.pma.custom_solvers.toy_solver import ToySolver


def nav_2d_pose_sampler(plan, a_num, pln_ctx, param_group):
    """
    Sample robot pose trajectory using OSQP planner.
    Returns param_dict with pose from the solved plan (cloned).
    """
    plan_clone = copy.deepcopy(plan)
    action = plan_clone.actions[a_num]
    ts = action.active_timesteps

    # Ensure current context is loaded for env objects
    for pred in action.preds:
        pred["pred"].env = pln_ctx

    action.state_inds = pln_ctx.get_state_inds()

    ll_solver = ToySolver()
    success = ll_solver.solve_action(
        action,
        callback=None,
        n_resamples=5,
        active_ts=(ts[0], ts[1]),
        verbose=False,
        force_init=False,
        init_traj=[],
        debug=False,
    )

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
