from opentamp.minimal_tamp.backtrack_plan_recursive import read_plan_from_files, run_planner, update_state_with_failure, get_problem_from_abs_state
from opentamp.minimal_tamp.common_utils import gather_failure_state_at_anum
import numpy as np

BACKWARD_SAMPLE = True  ## todo make this a config arg, determines order that frames are populated in
BUFFER_SIZE = 20

def rollout_action(plan, env, custom_rollout_logic, act_idx, init_observation, task_param, sample_arr, frames_arr, separate_hl_param=False):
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
        act_idx: The index of the action in the pla@n
        init_observation: Initial observation
        task_param: Task parameters for the action
        sample_arr: Array to store collected samples
        frames_arr: Array to store rendered frames
        
    Returns:
        The final observation after executing the action
    """
    ts = plan.actions[act_idx].active_timesteps
    observation = init_observation
    for t in range(ts[0], ts[1]):
        action = custom_rollout_logic.get_action_from_plan_act_at_t(plan, act_idx, t)
        new_observation, reward, done, truncated, info = env.step(action)
        frame = env.render()
        frames_arr.append(frame)
        prostproc_obs = custom_rollout_logic.postproc_obs(observation, task_param, plan.actions[act_idx].name)
        sample_arr.append((prostproc_obs, action))
        observation = new_observation
    return observation

def rollout_and_monitor_plan(ot_objs, env, acts, init_obs, custom_plan_logic, custom_rollout_logic, recur_hl=False, label='temp_plan', separate_hl_param=False, plan_lock=None):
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
    plan, final_env = run_planner(ot_objs, env.pln_ctx, custom_plan_logic, start_act=start_act, label=label, plan_lock=plan_lock) # drop the updated env, need to refine agianst true state
    if separate_hl_param:
        samples, frames = {act: [] for act in acts + ['hl'] + ['hl_param_' + act1 for act1 in acts]}, []
    else:
        samples, frames = {act: [] for act in acts + ['hl', 'hl_param']}, []
    init_obs_arr = [init_obs.copy()]

    # if plan is unsolvable, return None
    if plan is None:
        return None, env, samples, frames

    while True:
        plan_success = False
        for act_idx in range(start_act, len(plan.actions)):
            act = plan.actions[act_idx]

            for pred in act.preds:
                pred['pred'].env = env.pln_ctx

            if len(act.get_failed_preds(priority=4)) > 0:
                print('Rollout failure at action: ', act.name, 'with preds: ', act.get_failed_preds(priority=4))
                break

            for act_lst_idx, act_lst in enumerate(acts):
                if act_lst == act.name:
                    if BACKWARD_SAMPLE:
                        frame_stack = init_obs_arr[:BUFFER_SIZE]
                    else:
                        frame_stack = init_obs_arr[-BUFFER_SIZE:]

                    if recur_hl:
                        samples['hl'].extend([(np.vstack(frame_stack), act_lst_idx) for _ in range(act.active_timesteps[1] - act.active_timesteps[0])])
                        if separate_hl_param:
                            samples['hl_param_' + act.name].extend([(np.vstack(frame_stack), custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, act_idx, act.active_timesteps[0])) for _ in range(act.active_timesteps[1] - act.active_timesteps[0])])
                        else:
                            samples['hl_param'].extend([(np.vstack(frame_stack), custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, act_idx, act.active_timesteps[0])) for _ in range(act.active_timesteps[1] - act.active_timesteps[0])])
                    else:
                        samples['hl'].extend([(init_obs, act_lst_idx) for _ in range(act.active_timesteps[1] - act.active_timesteps[0])])
                        if separate_hl_param:
                            samples['hl_param_' + act.name].extend([(init_obs, custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, act_idx, act.active_timesteps[0])) for _ in range(act.active_timesteps[1] - act.active_timesteps[0])])
                        else:
                            samples['hl_param'].extend([(init_obs, custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, act_idx, act.active_timesteps[0])) for _ in range(act.active_timesteps[1] - act.active_timesteps[0])])
                    break

            last_hl_param = samples['hl_param_' + act.name][-1][1] if separate_hl_param else samples['hl_param'][-1][1]

            init_obs = rollout_action(plan, env, custom_rollout_logic, act_idx, init_obs, last_hl_param, samples[act.name], frames)
            if BACKWARD_SAMPLE:
                init_obs_arr.insert(0, init_obs.copy())
            else:
                init_obs_arr.append(init_obs.copy())
            env.pln_ctx = custom_rollout_logic.env_step_rollout(env.pln_ctx, plan, act_idx, samples) # advance by one action, if successful
            if act_idx == len(plan.actions) - 1:
                if BACKWARD_SAMPLE:
                    frame_stack = init_obs_arr[:BUFFER_SIZE]
                else:
                    frame_stack = init_obs_arr[-BUFFER_SIZE:]

                if recur_hl:
                    samples['hl'].extend([(np.vstack(frame_stack), len(acts)) for _ in range(20)])
                else:
                    samples['hl'].extend([(init_obs, len(acts)) for _ in range(20)])
                plan_success = True

        if plan_success:
            print('Execution monitoring rolled out successfully!')
            return plan, env, samples, frames

        else:
            fail_info = gather_failure_state_at_anum(plan, act_idx)
            new_abstract_state = update_state_with_failure(fail_info)
            new_prob = get_problem_from_abs_state(plan, ot_objs.problem, new_abstract_state, act_idx)
            new_prob_str = ot_objs.hl_solver.translate_problem(new_prob)
            ot_objs.prob_str = new_prob_str
            ot_objs.problem = new_prob
            start_act = act_idx

            print('Replanning from failure point in execution monitoring: ', new_abstract_state)
            plan, _ = run_planner(ot_objs, env.pln_ctx, custom_plan_logic, start_act=start_act, init_plan=plan, label=label, plan_lock=plan_lock) # if failed, re-plan from the initial state

            if plan is None:
                return None, env, samples, frames

def produce_plan(domain_file, acts_file, problem_file, acts, custom_plan_logic, custom_rollout_logic, env, pln_ctx, init_obs, recur_hl=False, label='temp_plan', separate_hl_param=False, plan_lock=None):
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
    ot_objs = read_plan_from_files(domain_file, acts_file, problem_file, pln_ctx)
    env.pln_ctx = pln_ctx # planning environment for the planner
    return rollout_and_monitor_plan(ot_objs, env, acts, init_obs, custom_plan_logic, custom_rollout_logic, recur_hl=recur_hl, label=label, separate_hl_param=separate_hl_param, plan_lock=plan_lock)
