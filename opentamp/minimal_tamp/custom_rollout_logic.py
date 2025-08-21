import numpy as np
import copy
from opentamp.minimal_tamp.env import NavEnv, NavEnvNineRoomRandomFloorplan
from opentamp.minimal_tamp.rollout import ADD_NOOP

MAX_SEQ_LEN = 10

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
    
    def sample_pop_hook(self, plan, env, act_idx, acts, obs_hist_arr, task_param_hist_arr, sample_dict):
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
            vantage_reldist = plan.params['vantage'].value[:, 0] - plan.params['rob'].pose[:, t]
            return vantage_reldist
        elif act_name == 'navigate_to_target':
            target_reldist = plan.params['ml_targ'].value[:, 0] - plan.params['rob'].pose[:, t]
            return target_reldist
        elif act_name == 'navigate_to_other_room':
            room_pose = plan.actions[act_num].params[2].value[:,0]
            return room_pose - plan.params['rob'].pose[:, t]
    
    def env_step_rollout(self, env, plan, a_num):
        return NavEnv(env.state, belief_dict=env.belief_dict, trajectory=env.trajectory)
    
    def sample_pop_hook(self, plan, env, act_idx, acts, obs_hist_arr, task_hist_arr, task_param_hist_arr, actions_hist_arr, sample_dict):
        tmp_pos = plan.params['rob'].pose[:, 0]
        for i in range(len(task_hist_arr)):
            sample_dict['hl'].append((np.array(obs_hist_arr[:i+1]), task_hist_arr[i], i))
            
            if ADD_NOOP and task_hist_arr[i] == len(acts) - 1:
                continue
            
            rob_room = 0 if tmp_pos[0] < 8. else 1
            beliefs = env.belief_dict['rob']
            beliefs = beliefs[beliefs[:, 0] < 8. if rob_room == 0 else beliefs[:, 0] >= 8.]
            beliefs_rel = beliefs - tmp_pos
            
            # breakpoint()

            if acts[task_hist_arr[i]] == 'navigate_to_vantage_and_observe':
                sample_dict['hl_param_'+acts[task_hist_arr[i]]].append((np.array(obs_hist_arr[:i+1]), beliefs_rel[:100], i))
            else:
                sample_dict['hl_param_'+acts[task_hist_arr[i]]].append((np.array(obs_hist_arr[:i+1]), np.array([task_param_hist_arr[i]] * 100), i))

            # Process observation and add to action-specific sample dictionary, predicting the actual actions
            processed_obs = self.postproc_obs(
                obs_hist_arr[i],
                task_param_hist_arr[i], 
                acts[task_hist_arr[i]]
            )
            sample_dict[acts[task_hist_arr[i]]].append((np.array(processed_obs), np.array(actions_hist_arr[i]), i))
            tmp_pos += actions_hist_arr[i]

        # ts = plan.actions[act_idx].active_timesteps
        # for i, act in enumerate(acts):
        #     if act == plan.actions[act_idx].name:
        #         act_lst_idx = i
        #         break

        # if plan.actions[act_idx].name == 'navigate_to_vantage_and_observe':
        #     # Find high density points in robot belief
        #     rob_beliefs = env.belief_dict['rob']
            
        #     # Calculate density for each point (number of points within radius 1)
        #     densities = []
        #     for i, point in enumerate(rob_beliefs):
        #         distances = np.linalg.norm(rob_beliefs - point, axis=1)
        #         density = np.sum(distances <= 2.0)
        #         densities.append((density, i, point))
            
        #     # Take 100 densest points
        #     if len(densities) > 0:
        #         if env.trajectory is not None:
        #             rob_pos = plan.params['rob'].pose[:, ts[1]] # guide to robot pose at end of action
        #         else:
        #             rob_pos = plan.params['rob'].pose[:, ts[0]]  # guide to robot position at start of action
                
        #         # Sort by density first, then by distance to robot position
        #         sorted_densities = sorted(densities, key=lambda x: x[0], reverse=True)
                
        #         # Take top 1000 densest points, then find 100 closest to robot position
        #         top_1000_densest = sorted_densities[:2500] if len(sorted_densities) >= 2500 else sorted_densities
                
        #         # Among the densest points, find the 100 closest to robot position
        #         distances_to_rob = [(np.linalg.norm(point - rob_pos), density, idx, point) for density, idx, point in top_1000_densest]
        #         closest_100 = sorted(distances_to_rob, key=lambda x: x[0])[:100]
                
        #         sampled_high_density_points = [point for _, _, _, point in closest_100]
        #         targ_beliefs = np.array([point for point in sampled_high_density_points])
        #     else:
        #         # Fallback if no high density points found
        #         targ_beliefs = np.array([task_param_hist_arr[ts[0] + 2*act_idx]] * 100)
        # else:
        #     targ_beliefs = np.array([task_param_hist_arr[ts[0] + 2*act_idx]] * 100)
        

        # # add high_level samples for each timestep at transition points
        # for _ in range(5):
        #     obs_subset = obs_hist_arr[:ts[0]+2*act_idx+1]
        #     # if len(obs_subset) > 200:
        #     #     obs_subset = obs_subset[-200:]
        #     # elif len(obs_subset) < 200:
        #     #     # Pad with zeros to reach length 10
        #     #     padding_needed = 200 - len(obs_subset)
        #     #     zero_obs = np.zeros_like(obs_hist_arr[0])
        #     #     obs_subset = [zero_obs] * padding_needed + obs_subset

        #     full_hist_obs = np.array(obs_subset)
        #     # sample_dict['hl'].append((full_hist_obs, act_lst_idx))
        #     # sample_dict['hl_param_'+acts[act_lst_idx]].append((full_hist_obs, targ_beliefs))

        # for t in range(ts[0]+2*act_idx, ts[1]+2*act_idx+2):
        #     # Get the last 10 observations with step size 10, padding with zeros if needed
        #     obs_subset = obs_hist_arr[:t+1]
            
        #     full_hist_obs = np.array(obs_subset)

        #     # populate hl info after transition points, done in separate loop otherwise
        #     # if t > ts[0]+2*act_idx:
        #     sample_dict['hl'].append((full_hist_obs, act_lst_idx, t))
        #     if plan.actions[act_idx].name == 'navigate_to_vantage_and_observe':
        #         if t < ts[1] + 2*act_idx:
        #             targ_beliefs_rel = targ_beliefs - plan.params['rob'].pose[:, t - 2*act_idx]
        #         else:
        #             targ_beliefs_rel = targ_beliefs - plan.params['rob'].pose[:, ts[1]]
        #     else:
        #         targ_beliefs_rel = targ_beliefs
        #     sample_dict['hl_param_'+acts[act_lst_idx]].append((full_hist_obs, targ_beliefs_rel, t))

        #     # Process observation and add to action-specific sample dictionary, predicting the actual actions
        #     processed_obs = self.postproc_obs(
        #         obs_hist_arr[t],
        #         task_param_hist_arr[t], 
        #         acts[act_lst_idx]
        #     )
        #     sample_dict[acts[act_lst_idx]].append((processed_obs, actions_hist_arr[t], t))

    def postproc_obs(self, obs, task_param, task_name):
        return np.concatenate([obs, task_param]) # here, convert to relative pose, for LL policy


class SimpleNavCustomRolloutLogicOneRoom(FullobsNavCustomRolloutLogic):
    def compute_obs(self, targ_pose, rob_pose):
        if np.linalg.norm(targ_pose - rob_pose) < 2.0:
            return targ_pose
        else:
            return np.array([-10., -10.])

    def env_step_rollout(self, env, plan, a_num):
        # get state, roll out, then create new plan object and reset_to_state(x0)
        x0 = env.state.copy()

        sim_cls = env.config['sim_cls']()
        custom_rollout_logic = env.config['custom_rollout_logic_cls']()
        new_obs_hist = []
        obs = sim_cls.reset_to_state(x0)
        past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, plan.actions[a_num].active_timesteps[0]-1) if plan.actions[a_num].active_timesteps[0] > 0 else np.array([0.0, 0.0])
        past_action = np.array([0.0, 0.0])
        
        for t in range(plan.actions[a_num].active_timesteps[0], plan.actions[a_num].active_timesteps[1]):
            new_obs_hist.append(np.concatenate([obs, past_task_param, past_action]))
            act = custom_rollout_logic.get_action_from_plan_act_at_t(plan, a_num, t)
            obs, _, _, _, _ = sim_cls.step(act)
            past_action = act
            past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, t)

        for _ in range(2):
            new_obs_hist.append(np.concatenate([obs, past_task_param, past_action]))
            obs, _, _, _, _ = sim_cls.step(np.array([0.0, 0.0]))
            past_action = np.array([0.0, 0.0])

        x0[:2] = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]

        # update visitation grid
        for t in range(plan.actions[a_num].active_timesteps[0], plan.actions[a_num].active_timesteps[1]):
            for i in range(4):
                for j in range(4):
                    if np.linalg.norm(np.array([i, j]) * 2.0 + np.array([1., 1.]) - plan.params['rob'].pose[:, t], ord=np.inf) < 1.0:
                        x0[6 + i * 4 + j] = 1.

        obs = self.compute_obs(x0[2:4], x0[:2])
        belief_dict = env.filter_belief_dict_from_obs(plan, plan.actions[a_num].active_timesteps[1], obs)

        plan.params['ml_targ'].value[:, 0] = belief_dict['rob'][0,:] # take an arbitrary element of target belief
        
        new_env = NavEnv(x0, belief_dict=belief_dict, trajectory=env.trajectory, model_save_path=env.model_save_path, acts=env.acts, config=env.config, model_locks=env.model_locks, device=env.device, obs_hist=copy.deepcopy(env.obs_hist) + new_obs_hist)

        return new_env

class RandomFloorplanNavCustomRolloutLogic(SimpleNavCustomRolloutLogicOneRoom):
    def env_step_rollout(self, env, plan, a_num):
        # get state, roll out, then create new plan object and reset_to_state(x0)
        x0 = env.state.copy()

        sim_cls = env.config['sim_cls']()
        custom_rollout_logic = env.config['custom_rollout_logic_cls']()
        new_obs_hist = []
        obs = sim_cls.reset_to_state(x0)
        past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, plan.actions[a_num].active_timesteps[0]-1) if plan.actions[a_num].active_timesteps[0] > 0 else np.array([0.0, 0.0])
        past_action = np.array([0.0, 0.0])
        
        for t in range(plan.actions[a_num].active_timesteps[0], plan.actions[a_num].active_timesteps[1]):
            new_obs_hist.append(np.concatenate([obs, past_task_param, past_action]))
            act = custom_rollout_logic.get_action_from_plan_act_at_t(plan, a_num, t)
            obs, _, _, _, _ = sim_cls.step(act)
            past_action = act
            past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, t)

        for _ in range(2):
            new_obs_hist.append(np.concatenate([obs, past_task_param, past_action]))
            obs, _, _, _, _ = sim_cls.step(np.array([0.0, 0.0]))
            past_action = np.array([0.0, 0.0])

        x0[:2] = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]

        # update visitation grid
        for t in range(plan.actions[a_num].active_timesteps[0], plan.actions[a_num].active_timesteps[1]):
            for i in range(4):
                for j in range(4):
                    if np.linalg.norm(np.array([i, j]) * 2.0 + np.array([1., 1.]) - plan.params['rob'].pose[:, t], ord=np.inf) < 1.0:
                        x0[6 + i * 4 + j] = 1.

        obs = self.compute_obs(x0[2:4], x0[:2])
        belief_dict = env.filter_belief_dict_from_obs(plan, plan.actions[a_num].active_timesteps[1], obs)

        plan.params['ml_targ'].value[:, 0] = belief_dict['rob'][0,:] # take an arbitrary element of target belief
        
        new_env = NavEnvNineRoomRandomFloorplan(x0, belief_dict=belief_dict, trajectory=env.trajectory, model_save_path=env.model_save_path, acts=env.acts, config=env.config, model_locks=env.model_locks, device=env.device, obs_hist=copy.deepcopy(env.obs_hist) + new_obs_hist, active_rooms=env.active_rooms)

        return new_env        
    