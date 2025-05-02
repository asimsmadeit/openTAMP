from opentamp.pma.custom_solvers.toy_solver import ToySolver
import random
import copy
from opentamp.minimal_tamp.env import PlanningEnv, LangEnv, SampleBeliefEnv, NavEnv
from collections import OrderedDict
import numpy as np
from opentamp.minimal_tamp.common_utils import gather_failure_state_at_anum


def refine_op(plan, env, a_num):
    op = plan.actions[a_num]
    ts = op.active_timesteps
    ll_solver = ToySolver()

    # ensure current context is loaded for env objects
    for pred in op.preds:
        pred['pred'].env = env

    # plan.params['ml_targ'].value[:,0] = env.state['rob'].mean(axis=0)

    plan.state_inds = env.get_state_inds() # to populate the solver

    if env.trajectory:
        init_traj = np.array(env.trajectory)
    else:
        init_traj = []

    success = ll_solver.solve(plan, callback=None, n_resamples=5, active_ts=(op.active_timesteps[0], op.active_timesteps[1]), verbose=False, force_init=False, init_traj=init_traj, debug=False)

    # enforce the language model predicates
    success = success and len(op.get_failed_preds(priority=4)) == 0 

    fail_info = 'successful refinement found'

    if not success:
        # logic to add failure information in current action --> can customize this
        fail_info = gather_failure_state_at_anum(plan, a_num)

    return success, fail_info


# for now, returns nearest particle
def ml_obs(pose, x0):
    nearest_particle = x0['rob'][np.argmin(np.linalg.norm(x0['rob'] - pose, axis=1)), :]
    if np.linalg.norm(nearest_particle - pose) < 1.0:
        return nearest_particle
    else:
        return np.array([-10., -10.])


def response_hooks(plan, a_num):
    response_hook_dict = {}
    if plan.actions[a_num].name == 'prep_navigate':
        r = random.random()
        if r < 0.8:
            response_hook_dict = {'rob': 'Hi!'}
        else:
            response_hook_dict = {'rob': 'Hello!'}
    return response_hook_dict


def env_step(env, plan, a_num):
    # get state, roll out, then create new plan object and reset_to_state(x0)
    x0 = env.state.copy()
    x0[:2] = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]
    #response_hook_dict = response_hooks(plan, a_num)
    #for param in x0:
    #    if param in response_hook_dict:
    #        x0[param].append(response_hook_dict[param])
    #    else:
    #        x0[param].append(x0[param][-1]) # carry over prior value
    
    # pose = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]
    # obs = ml_obs(pose, x0)
    # x0 = env.filter_belief_dict_from_obs(plan, plan.actions[a_num].active_timesteps[1], obs)

    new_env = NavEnv(x0, trajectory=env.trajectory)
    return new_env