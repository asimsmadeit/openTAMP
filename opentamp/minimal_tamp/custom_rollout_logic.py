import numpy as np
import copy
from opentamp.minimal_tamp.env import NavEnv

class AbstractCustomRolloutLogic:
    def __init__(self):
        pass

    def get_action_from_plan_act_at_t(self, plan, act_num, t):
        """
        Extracts a low-level action from the plan at time t.
        
        This method converts a high-level plan action into a concrete
        low-level action that can be executed in the environment.
        
        Args:
            plan: The Plan object containing the action
            act_num: The index of the action in the plan
            t: The timestep within the action
            
        Returns:
            The low-level action to execute
        """
        raise NotImplementedError("Subclasses must implement this method")
    
    def get_task_param_from_plan_act_at_t(self, plan, act_num, t):
        """
        Extracts task parameters from the plan at time t.
        
        Task parameters provide additional context for the action,
        such as target positions or object properties.
        
        Args:
            plan: The Plan object containing the action
            act_num: The index of the action in the plan
            t: The timestep within the action
            
        Returns:
            Task parameters as a numpy array
        """
        return np.array([0.0])
    
    def env_step_rollout(self, env, plan, a_num):
        """
        Updates the environment during rollout.
        
        This method simulates the execution of an action during rollout
        and returns an updated environment reflecting the new state.
        
        Args:
            env: The planning context environment
            plan: The Plan object containing the executed action
            a_num: The index of the executed action in the plan
            
        Returns:
            The updated planning context environment
        """
        raise NotImplementedError("Subclasses must implement this method")
    
    def postproc_obs(self, obs, task_param, task_name):
        """
        Processes observations with task parameters, to return combined state representation.
        
        This method combines raw observations with task parameters
        to create a more informative state representation.

        By default, this method concatenates the raw observation and task parameters.
        
        Args:
            obs: The raw observation
            task_param: Task parameters
            
        Returns:
            Processed observation
        """
        return np.concatenate([obs, task_param])
    
    def sample_pop_hook(self, plan, act_idx, acts, obs_hist_arr, task_param_hist_arr, sample_dict):
        """
        Populates sample and frame dictionaries with data collected during action execution.
        
        This hook method is called after each action is executed during rollout to collect
        training data. It determines how observations, actions, and frames are organized
        and stored in the sample and frame dictionaries for later use in training.
        
        The method can be overridden by subclasses to implement domain-specific logic
        for data collection, such as:
        - Filtering or preprocessing observations
        - Organizing samples by action type
        - Adding domain-specific metadata
        - Implementing custom frame storage strategies
        
        Args:
            plan: The plan object
            act_idx: Index of the action that was just executed
            acts: List of actions in the plan
            obs_hist_arr: List of observations collected during the action execution
            task_param_hist_arr: List of task parameters collected during the action execution
            sample_dict: Dictionary to store training samples, organized by action type
        """
        pass # if not interested in training, this need not be implemented -- by default don't populate the sample_dict


class FullobsNavCustomRolloutLogic(AbstractCustomRolloutLogic):
    def get_action_from_plan_act_at_t(self, plan, act_num, t):
        base_action = plan.params['rob'].pose[:,t+1] - plan.params['rob'].pose[:,t]
        return np.concatenate([base_action * 10])
    
    def get_task_param_from_plan_act_at_t(self, plan, act_num, t):
        act_name = plan.actions[act_num].name
        if act_name == 'navigate_to_vantage_and_observe':
            return plan.params['rob'].pose[:, t] - plan.params['vantage'].value[:, 0]
        elif act_name == 'navigate_to_target':
            return plan.params['rob'].pose[:, t] - plan.params['ml_targ'].value[:, 0]
    
    def env_step_rollout(self, env, plan, a_num):
        return NavEnv(env.state, belief_dict=env.belief_dict, trajectory=env.trajectory)
    
    def sample_pop_hook(self, plan, act_idx, acts, obs_hist_arr, task_param_hist_arr, actions_hist_arr, sample_dict):
        ts = plan.actions[act_idx].active_timesteps
        for i, act in enumerate(acts):
            if act == plan.actions[act_idx].name:
                act_lst_idx = i
                break

        for t in range(ts[0], ts[1]):
            sample_dict['hl'].append((np.array(obs_hist_arr[:t+1]), act_lst_idx))
            sample_dict['hl_param_'+acts[act_lst_idx]].append((np.array(obs_hist_arr[:t+1]), task_param_hist_arr[t]))

            # Process observation and add to action-specific sample dictionary, predicting the actual actions
            processed_obs = self.postproc_obs(
                obs_hist_arr[t], 
                task_param_hist_arr[t], 
                acts[act_lst_idx]
            )
            sample_dict[acts[act_lst_idx]].append((processed_obs, actions_hist_arr[t]))

        # append no-op samples at end of each action
        num_no_ops = 2
        sample_dict['hl'].extend([(obs_hist_arr[-1], act_lst_idx) for _ in range(num_no_ops)]) ## add a bunch of no-op samples for final action
        sample_dict['hl_param_'+acts[act_lst_idx]].extend([(obs_hist_arr[-1], np.zeros(2,)) for _ in range(num_no_ops)])
        processed_obs = self.postproc_obs(
            obs_hist_arr[-1], 
            np.zeros(2,), 
            acts[act_lst_idx]
        )
        sample_dict[acts[act_lst_idx]].extend([(processed_obs, np.zeros(2,)) for _ in range(num_no_ops)])


class SimpleNavCustomRolloutLogicOneRoom(FullobsNavCustomRolloutLogic):
    def compute_obs(self, targ_pose, rob_pose):
        if np.linalg.norm(targ_pose - rob_pose) < 2.0:
            return targ_pose
        else:
            return np.array([-10., -10.])

    def env_step_rollout(self, env, plan, a_num):
        # get state, roll out, then create new plan object and reset_to_state(x0)
        x0 = env.state.copy()
        x0[:2] = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]
        obs = self.compute_obs(x0[2:4], x0[:2])
        belief_dict = env.filter_belief_dict_from_obs(plan, plan.actions[a_num].active_timesteps[1], obs)

        plan.params['ml_targ'].value[:, 0] = belief_dict['rob'][0,:] # take an arbitrary element of target belief
        
        new_env = NavEnv(x0, belief_dict=copy.deepcopy(belief_dict), trajectory=env.trajectory)

        return new_env
    