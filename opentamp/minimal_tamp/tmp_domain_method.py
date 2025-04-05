from opentamp.pma.custom_solvers.toy_solver import ToySolver
import random
from opentamp.minimal_tamp.env import PlanningEnv

def response_hooks(plan, a_num):
    response_hook_dict = {}
    if plan.actions[a_num].name == 'prep_navigate':
        r = random.random()
        if r < 0.8:
            response_hook_dict = {'rob': 'Hi!'}
        else:
            response_hook_dict = {'rob': 'Hello!'}
    return response_hook_dict

def refine_op(plan, a_num):
    op = plan.actions[a_num]
    ll_solver = ToySolver()
    success = ll_solver.solve(plan, callback=None, n_resamples=5, active_ts=(op.active_timesteps[0], op.active_timesteps[1]), verbose=False, force_init=False, init_traj=[], debug=False)

    active_ts = (op.active_timesteps[0], op.active_timesteps[1])
    response_hook_dict = response_hooks(plan, a_num)
    
    for param in plan.response_params:
        param.response.responses = param.response.responses[:op.active_timesteps[0]+1]
    
    if len(plan.response_params) > 0:
        plan.rollout_beliefs(active_ts)
    
    for param in plan.response_params:

        if param.name in response_hook_dict:
            param.response.responses.append(response_hook_dict[param.name])
        else:
            param.response.responses.append(param.response.responses[-1]) # carry over prior value
    
    # enforce the language model predicates
    op.get_failed_preds(priority=4)
    success = success and len(op.get_failed_preds(priority=4)) == 0 

    fail_info = ''

    if not success:
        # logic to add failure information in current action --> can customize this
        fail_info = []
        for a in plan.actions[:a_num]:
            fail_info.extend(a.preds)

        failed_preds = op.get_failed_preds(priority=4)
        failed_pred_dicts = [{'pred': pred[1], 'negated': not pred[0], 'active_timesteps': (pred[2], pred[2]), 'hl_info': 'hl_state'} for pred in failed_preds]
        
        fail_info.extend(failed_pred_dicts)


    return success, fail_info

def env_step(env, plan, a_num):
    # get state, roll out, then create new plan object and reset_to_state(x0)
    x0 = env.state
    x0 += 1 # generic mod of core state here
    new_env = PlanningEnv()
    new_env.reset_to_state(x0)
    return new_env