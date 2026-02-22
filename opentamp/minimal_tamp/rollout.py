from opentamp.minimal_tamp.backtrack_plan_recursive import read_plan_from_files, run_planner, update_state_with_failure, get_problem_from_abs_state, FDPlanner
from opentamp.minimal_tamp.common_utils import gather_failure_state_at_anum
import numpy as np

BACKWARD_SAMPLE = False  ## todo make this a config arg, determines order that frames are populated in
BUFFER_SIZE = 200 # full length of plan
ADD_NOOP = False
DEBUG = False
MAX_REPLAN_ATTEMPTS = 10

## TODO move retiming as part of the "generate trajectory" signature TODO 
# def retime_trajectory(plan, custom_rollout_logic, act_idx):
#     retimed_actions = []
#     retimed_task_params = []
#     ts = plan.actions[act_idx].active_timesteps
#     t = ts[0]
#     curr_action = np.array([0.0, 0.0])
#     curr_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, act_idx, ts[0])
#     curr_considered_action = custom_rollout_logic.get_action_from_plan_act_at_t(plan, act_idx, ts[0]) / 10
#     desired_len = .1
#     while t < ts[1]:
#         dist_travelled = np.linalg.norm(curr_action)
#         act_norm = np.linalg.norm(curr_considered_action)
#         if act_norm + dist_travelled < desired_len:
#             curr_action += curr_considered_action
#             t += 1
#             if t < ts[1]:
#                 curr_considered_action = custom_rollout_logic.get_action_from_plan_act_at_t(plan, act_idx, t) / 10
#         else:
#             remainder = dist_travelled + act_norm - desired_len
#             curr_action += curr_considered_action * (desired_len - dist_travelled) / act_norm
#             retimed_actions.append(curr_action.copy() * 10)
#             retimed_task_params.append(curr_task_param.copy())
#             curr_task_param -= curr_action.copy()
#             curr_action = np.array([0.0, 0.0])
#             curr_considered_action = curr_considered_action.copy() * remainder / act_norm
#             if len(retimed_actions) > 1:
#                 desired_len = .3

#     # add remainder action
#     retimed_actions.append(curr_action.copy() * 10)
#     retimed_task_params.append(curr_task_param.copy())

#     return retimed_actions, retimed_task_params


def rollout_action(plan, env, pln_ctx, custom_plan_logic, custom_rollout_logic, acts, act_idx, init_observation, observations, task_hist_arr, task_object_select_hist_arr, task_params, actions, frames, separate_hl_param=False, save_frames=False):
    """
    Executes a single action from the plan.
    
    This function:
    1. Executes each timestep of the action
    2. Collects observations, actions, and frames
    3. Updates the environment state
    
    Args:
        plan: The Plan object containing the action
        env: The simulation environment
        custom_rollout_logic: Domain-specific execution logic
        act_idx: The index of the action in the plan
        init_observation: Initial observation
        task_param: Task parameters for the action
        sample_arr: Array to store collected samples
        frames_arr: Array to store rendered frames
        
    Returns:
        The final observation after executing the action
    """
    ts = plan.actions[act_idx].active_timesteps
    observation = init_observation
    past_task_param = task_params[-1] if len(task_params) > 0 else np.array([0.0, 0.0])
    past_action = np.array([0.0, 0.0])
    acts_list_idx = acts.index(plan.actions[act_idx].name)
    past_acts_list_idx_onehot = np.zeros(len(acts))
    if act_idx > 0 :
        past_acts_list_idx_onehot[acts.index(plan.actions[act_idx - 1].name)] = 1
    past_task_object_onehot = np.zeros(2, dtype=np.float32)
    if task_object_select_hist_arr:
        past_task_object_onehot[int(task_object_select_hist_arr[-1])] = 1.0
    controls_actions = custom_plan_logic.get_controls_from_action(plan, act_idx, custom_rollout_logic)
    if custom_rollout_logic is not None:
        controls_task_params, task_object_select_arr = custom_rollout_logic.get_auxiliary_info(
            plan, act_idx, controls_actions, pln_ctx, custom_plan_logic
        )
    else:
        controls_task_params = [np.zeros(2, dtype=np.float32) for _ in range(len(controls_actions))]
        task_object_select_arr = [0] * len(controls_actions)

    for idx in range(len(controls_actions)):
        task_param = controls_task_params[idx]
        task_params.append(task_param)
        action = controls_actions[idx]
        new_observation, reward, done, truncated, info = env.step(action)
        actions.append(controls_actions[idx])
        observations.append(np.concatenate([observation, past_acts_list_idx_onehot, past_task_param, past_task_object_onehot]))
        past_action = action
        past_task_param = task_param
        past_acts_list_idx_onehot = np.zeros(len(acts)).astype(np.uint8)
        past_acts_list_idx_onehot[acts.index(plan.actions[act_idx].name)] = 1
        if save_frames and frames is not None:
            frames.append(env.render())
        task_hist_arr.append(acts_list_idx)
        task_object_select = task_object_select_arr[idx]
        task_object_select_hist_arr.append(task_object_select)
        past_task_object_onehot = np.zeros(2, dtype=np.float32)
        if task_object_select is not None:
            past_task_object_onehot[int(task_object_select)] = 1.0
        observation = new_observation
    
    # add in no-ops
    if ADD_NOOP:
        num_no_ops = 2
        for _ in range(num_no_ops):
            observations.append(np.concatenate([observation, past_acts_list_idx_onehot, past_task_param]))
            actions.append(np.array([0.0, 0.0]))
            task_params.append(np.array([0.0, 0.0]))
            task_hist_arr.append(task_hist_arr[-1])
            if save_frames and frames is not None:
                frames.append(env.render())
            past_task_param = np.array([0.0, 0.0])

    return observation

# make custom_rollout_logic optional
def rollout_and_monitor_plan(ot_objs, env, pln_ctx, acts, init_obs, custom_plan_logic, custom_rollout_logic=None, recur_hl=False, label='temp_plan', separate_hl_param=False, plan_lock=None, save_frames=False):
    """
    Executes a plan and handles failures through replanning.
    
    This function:
    1. Generates an initial plan
    2. Executes each action in the plan
    3. Collects samples for learning
    4. If execution fails, replans from the failure point
    
    Args:
        ot_objs: OpenTAMP objects containing domain, problem, and solver
        env: The simulation environment
        acts: List of available action types
        init_obs: Initial observation
        custom_plan_logic: Domain-specific planning logic
        custom_rollout_logic: Domain-specific execution logic
        recur_hl: Whether to use recurrent high-level policy (default: False)
        label: Label for the plan (default: 'temp_plan')
        
    Returns:
        tuple: (plan, env, samples, frames)
            - plan: The executed plan if successful, None otherwise
            - env: The updated environment
            - samples: Dictionary of collected samples for learning
            - frames: List of rendered frames
    """
    start_act, num_fail = 0, 0
    replan_attempts = 0
    current_obs = init_obs

    # run the planner, to get plan to attempt to rollout -- NOTE we start from a new rollout env, not the env generated by the planner
    import time as _time
    _plan_start = _time.time()
    plan, _ = run_planner(ot_objs, pln_ctx, custom_plan_logic, start_act=start_act, label=label, plan_lock=plan_lock) # drop the updated env, need to refine agianst true state
    _plan_elapsed = _time.time() - _plan_start
    if plan is None:
        return None, env, {}, []
    sample_dict = {}
    if separate_hl_param:
        sample_dict = {act: [] for act in acts + ['hl'] + ['hl_param_' + act1 for act1 in acts]}
    else:
        sample_dict = {act: [] for act in acts + ['hl', 'hl_param']}
    
    obs_hist_arr = []
    task_hist_arr = []
    task_object_select_hist_arr = []
    task_param_hist_arr = []
    frame_hist_arr = [] if save_frames else None
    actions_hist_arr = []

    # if plan is unsolvable, return None
    if plan is None:
        return None, env, {}, []

    while True:
        plan_success = False
        for act_idx in range(start_act, len(plan.actions)):
            act = plan.actions[act_idx]

            for pred in act.preds:
                pred['pred'].env = pln_ctx

            if len(act.get_failed_preds(priority=4)) > 0:
                if DEBUG:
                    print('Rollout failure at action: ', act.name, 'with preds: ', act.get_failed_preds(priority=4))
                break

            current_obs = rollout_action(plan, env, pln_ctx, custom_plan_logic, custom_rollout_logic, acts, act_idx, current_obs, obs_hist_arr, task_hist_arr, task_object_select_hist_arr, task_param_hist_arr, actions_hist_arr, frame_hist_arr, separate_hl_param=separate_hl_param, save_frames=save_frames)
            
            pln_ctx = custom_plan_logic.env_step_rollout(pln_ctx, plan, act_idx)
            
            if act_idx == len(plan.actions) - 1:
                plan_success = True

        if plan_success:
            print('Execution monitoring rolled out successfully! (plan time: %.3fs)' % (_plan_elapsed,))
            print(len(obs_hist_arr), len(task_hist_arr), len(task_param_hist_arr), len(actions_hist_arr), len(task_object_select_hist_arr))
            if custom_rollout_logic is not None:
                custom_rollout_logic.sample_pop_hook(plan, env.pln_ctx, act_idx, acts, obs_hist_arr, task_hist_arr, task_object_select_hist_arr, task_param_hist_arr, actions_hist_arr, sample_dict)
            return plan, env, sample_dict, frame_hist_arr

        else:
            if replan_attempts >= MAX_REPLAN_ATTEMPTS:
                return None, env, sample_dict, frame_hist_arr

            fail_info = gather_failure_state_at_anum(plan, act_idx)
            new_abstract_state = update_state_with_failure(fail_info)
            new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, act_idx)
            new_prob_str = ot_objs.hl_solver.translate_problem(new_prob)
            ot_objs.prob_str = new_prob_str
            ot_objs.problem = new_prob
            start_act = act_idx

            if DEBUG:
                print('Replanning from failure point in execution monitoring: ', new_abstract_state)
            plan, _ = run_planner(ot_objs, pln_ctx, custom_plan_logic, start_act=start_act, init_plan=plan, label=label, plan_lock=plan_lock) # if failed, re-plan from the initial state

            if plan is None:
                return None, env, sample_dict, frame_hist_arr

            replan_attempts += 1

def produce_plan(domain_file, acts_file, problem_file, acts, custom_plan_logic,  env, pln_ctx, init_obs, custom_rollout_logic=None, recur_hl=False, label='temp_plan', separate_hl_param=False, plan_lock=None, save_frames=False):
    """
    Produces and executes a plan for the given problem.
    
    This function:
    1. Loads the domain and problem files
    2. Creates OpenTAMP objects
    3. Calls rollout_and_monitor_plan to execute the plan
    
    Args:
        domain_file: Path to the domain file
        acts_file: Path to the actions file
        problem_file: Path to the problem file
        acts: List of available action types
        custom_plan_logic: Domain-specific planning logic
        custom_rollout_logic: Domain-specific execution logic
        env: The simulation environment
        pln_ctx: The planning context
        init_obs: Initial observation
        recur_hl: Whether to use recurrent high-level policy (default: False)
        label: Label for the plan (default: 'temp_plan')
        
    Returns:
        The result of rollout_and_monitor_plan
    """
    ot_objs = read_plan_from_files(domain_file, acts_file, problem_file, custom_plan_logic, pln_ctx)
    return rollout_and_monitor_plan(ot_objs, env, pln_ctx, acts, init_obs, custom_plan_logic, custom_rollout_logic, recur_hl=recur_hl, label=label, separate_hl_param=separate_hl_param, plan_lock=plan_lock, save_frames=save_frames)


def produce_symbolic_plan(domain_file, acts_file, problem_file, custom_plan_logic, env):
    """    
    Produces a symbolic plan for the given problem. Defaults to the initial symbolic plan, without any failure information from refinement or execution monitoring.
    
    This function:
    1. Loads the domain and problem files
    2. Creates OpenTAMP objects
    3. Calls rollout_and_monitor_plan to execute the plan
    
    Args:
        domain_file: Path to the domain file
        acts_file: Path to the actions file
        problem_file: Path to the problem file
        pln_ctx: The planning context

    Returns:
        The symbolic plan
    """
    ot_objs = read_plan_from_files(domain_file, acts_file, problem_file, custom_plan_logic, env)
    symbolic_planner = FDPlanner()
    plan = symbolic_planner.plan(ot_objs)
    return plan
