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
    
    def env_step_rollout(self, env, plan, a_num, new_samples):
        """
        Updates the environment during rollout.
        
        This method simulates the execution of an action during rollout
        and returns an updated environment reflecting the new state.
        
        Args:
            env: The planning context environment
            plan: The Plan object containing the executed action
            a_num: The index of the executed action in the plan
            new_samples: Dictionary of collected samples
            
        Returns:
            The updated planning context environment
        """
        raise NotImplementedError("Subclasses must implement this method")
    
    def postproc_obs(self, obs, task_param, task_name):
        """
        Processes observations with task parameters, to return combined state representation.
        
        This method combines raw observations with task parameters
        to create a more informative state representation.
        
        Args:
            obs: The raw observation
            task_param: Task parameters
            
        Returns:
            Processed observation
        """
        return obs
    

class SimpleNavCustomRolloutLogic(AbstractCustomRolloutLogic):
    def get_action_from_plan_act_at_t(self, plan, act_num, t):
        base_action = plan.params['rob'].pose[:,t+1] - plan.params['rob'].pose[:,t]
        return np.concatenate([base_action * 10])
    
    def get_task_param_from_plan_act_at_t(self, plan, act_num, t):
        abs_dest_pose_overall = plan.params['rob'].pose[:, plan.actions[act_num].active_timesteps[1]]  # return the pose robot is navigating to 
        if abs_dest_pose_overall[0] <= 8.0 or plan.actions[act_num].name == "navigate_to_other_room":
            abs_dest_pose_in_room = abs_dest_pose_overall
        else:
            abs_dest_pose_in_room = abs_dest_pose_overall - np.array([8., 0.])
        return np.concatenate([abs_dest_pose_in_room])
    
    def postproc_obs(self, obs, task_param, task_name):
        if task_name == "navigate_to_other_room":
            # no adjustment in second room, task param was predicting room crossing
            return np.concatenate([obs, task_param - obs[:2] + np.array([8., 8.])])
        else:
            if obs[0] <= 0.0:
                return np.concatenate([obs, task_param - obs[:2] + np.array([8., 8.])])
            else:
                # add offset to take into account the fact that the hl_param predicts in-room abs poses
                return np.concatenate([obs, task_param - obs[:2] + np.array([16., 8.])])
        
    def compute_obs(self, targ_pose, rob_pose):
        if np.linalg.norm(targ_pose - rob_pose) < 2.0:
            return targ_pose
        else:
            return np.array([-10., -10.])

    def env_step_rollout(self, env, plan, a_num, new_samples):
        # get state, roll out, then create new plan object and reset_to_state(x0)
        x0 = env.state.copy()
        x0[:2] = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]
        obs = self.compute_obs(x0[4:6], x0[:2])
        belief_dict = env.filter_belief_dict_from_obs(plan, plan.actions[a_num].active_timesteps[1], obs)

        plan.params['ml_targ'].value[:, 0] = belief_dict['rob'][0,:] # take an arbitrary element of target belief
        
        new_env = NavEnv(x0, belief_dict=copy.deepcopy(belief_dict), trajectory=env.trajectory)

        return new_env
    