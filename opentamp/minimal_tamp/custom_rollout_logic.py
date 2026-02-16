import numpy as np
import copy
from opentamp.minimal_tamp.env import NavEnv, NavEnvNineRoomRandomFloorplan, NavEnvTworoom
from opentamp.minimal_tamp.rollout import ADD_NOOP, retime_trajectory
from opentamp.minimal_tamp.core.env_registry import load_env_class, load_rollout_logic_class

MAX_SEQ_LEN = 10
# Task/condition tracking for earliest event capture
HL_PARAM_CHANGE_THRESH = 1.0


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
    @staticmethod
    def build_sample_entries(acts, obs_hist, task_idx, task_param, action, task_object_select, timesteps):
        """
        Build sample dict entries for one or more timesteps using provided histories.

        Args:
            acts: List of action names
            obs_hist: Sequence (list/array) of observations/HL inputs (length >= max(timesteps)+1)
            task_idx: Sequence of HL task indices aligned with timesteps (or scalar to broadcast)
            task_param: Sequence of task parameter vectors aligned with timesteps (or single vector to broadcast)
            action: Sequence of LL action vectors aligned with timesteps (or single vector to broadcast)
            timesteps: Iterable of integer timestep indices (or single int)

        Returns:
            dict mapping dataset name -> list of (state, action, t) tuples
        """
        out = {}
        # Normalize inputs
        if isinstance(timesteps, (int, np.integer)):
            ts_list = [int(timesteps)]
        else:
            ts_list = [int(x) for x in timesteps]

        for k, t in enumerate(ts_list):
            task_id = int(task_idx[k])
            task_name = acts[task_id]

            # HL entry uses sequence up to and including t
            if obs_hist is not None:
                hl_seq = np.array(obs_hist[:t+1])

                # HL_PARAM uses single element for certain tasks, else sequence up to t
                if task_name in ['navigate_to_found_target', 'navigate_to_unfound_target']:
                    hl_param_state = np.array(obs_hist[t])
                else:
                    hl_param_state = np.array(obs_hist[:t+1])

                # Check if task change occurred (task idx changed or task_param was discontinuous)
                task_change = np.array([0])

                if k == 0:
                    task_change = np.array([1])
                elif k > 0:
                    # Task index changed
                    prev_task_id = int(task_idx[k-1])
                    if task_id != prev_task_id:
                        task_change = np.array([1])

                out.setdefault('hl', []).append((hl_seq, np.concatenate([np.array([10 * task_id + int(task_object_select[k])]), task_change], dtype=np.int64), t))

                tp = np.array(task_param[k])
                out.setdefault('hl_param_' + task_name, []).append((hl_param_state, tp, t))

                # LL entry uses processed obs = concat(obs[t], task_param)
                ll_obs_t = np.array(obs_hist[t])
                proc_obs = np.concatenate([ll_obs_t, tp])
                act_t = np.array(action[k])
                out.setdefault(task_name, []).append((proc_obs.astype(np.float32), act_t, t))
        return out

    def get_action_from_plan_act_at_t(self, plan, act_num, t):
        base_action = plan.params['rob'].pose[:,t+1] - plan.params['rob'].pose[:,t]
        return np.concatenate([base_action * 10])
    
    def get_task_param_from_plan_act_at_t(self, plan, act_num, t):
        act_name = plan.actions[act_num].name
        if act_name == 'navigate_to_vantage_and_observe':
            vantage_reldist = plan.params['vantage'].value[:, 0] - plan.params['rob'].pose[:, t]
            return vantage_reldist
        elif act_name == 'navigate_to_found_target':
            target_reldist = plan.params['ml_targ'].value[:, 0] - plan.params['rob'].pose[:, t]
            return target_reldist
        elif act_name == 'navigate_to_unfound_target':
            target_reldist = plan.params['ml_targ'].value[:, 0] - plan.params['rob'].pose[:, t]
            return target_reldist
        elif act_name == 'navigate_to_other_room':
            room_pose = plan.actions[act_num].params[2].value[:,0]
            return room_pose - plan.params['rob'].pose[:, t]
        elif act_name == 'no-op':
            return np.array([0.0, 0.0])
    
    def env_step_rollout(self, env, plan, a_num):
        return NavEnv(env.state, belief_dict=env.belief_dict, trajectory=env.trajectory)
    
    def sample_pop_hook(self, plan, env, act_idx, acts, obs_hist_arr, task_hist_arr, task_object_select_hist_arr, task_param_hist_arr, actions_hist_arr, sample_dict):
        # Check if we have trajectory data with inputs for earliest fail event
        if env.trajectory and env.trajectory['inputs_for_earliest_fail_event']:
            # Prepend the obs_hist_arr with the appropriate "inputs for earliest fail event"
            print('Prepending obs_hist_arr with inputs for earliest fail event')
            prepended_obs_hist_arr = np.concatenate([env.trajectory['inputs_for_earliest_fail_event']['hl'], obs_hist_arr], axis=0)
        else:
            prepended_obs_hist_arr = obs_hist_arr
        
        if env.trajectory and env.trajectory['inputs_for_earliest_fail_event']:
            hl_inputs_history = env.trajectory['inputs_for_earliest_fail_event']['hl']
            prepend_tasks_arr = env.trajectory['inputs_for_earliest_fail_event']['hl_actions_history']
            prepend_task_param_arr = env.trajectory['inputs_for_earliest_fail_event']['hl_param_history']
            prepend_actions_arr = env.trajectory['inputs_for_earliest_fail_event']['ll_actions_history']
            prepend_task_object_select_arr = env.trajectory['inputs_for_earliest_fail_event']['hl_selected_objects_history']
            ts = list(range(env.trajectory['earliest_fail_idx'])) if env.trajectory['earliest_fail_idx'] is not None else list(range(len(prepend_tasks_arr)))
            built = FullobsNavCustomRolloutLogic.build_sample_entries(
                acts,
                hl_inputs_history,
                prepend_tasks_arr,
                prepend_task_param_arr,
                prepend_actions_arr,
                prepend_task_object_select_arr,
                ts
            )
            for k, vals in built.items():
                if k not in sample_dict:
                    sample_dict[k] = []
                sample_dict[k].extend(vals)

        if len(task_hist_arr) > 0:
            offset = len(prepended_obs_hist_arr) - len(obs_hist_arr)
            ts2 = [offset + i for i in range(len(task_hist_arr))]
            built2 = FullobsNavCustomRolloutLogic.build_sample_entries(
                acts,
                prepended_obs_hist_arr,
                task_hist_arr,
                task_param_hist_arr,
                actions_hist_arr,
                task_object_select_hist_arr,
                ts2
            )
            for k, vals in built2.items():
                if k not in sample_dict:
                    sample_dict[k] = []
                sample_dict[k].extend(vals)

    def postproc_obs(self, obs, task_param, task_name):
        return np.concatenate([obs, task_param]).astype(np.float32) # here, convert to relative pose, for LL policy


class SimpleNavCustomRolloutLogicOneRoom(FullobsNavCustomRolloutLogic):    
    def compute_obs(self, targ_pose, rob_pose):
        if np.linalg.norm(targ_pose - rob_pose) < 2.0:
            return targ_pose
        else:
            return np.array([-10., -10.])

    def env_step_rollout(self, env, plan, a_num):
        # get state, roll out, then create new plan object and reset_to_state(x0)
        x0 = env.state.copy()

        sim_cls = load_env_class(env.config.env.env_type)()
        custom_rollout_logic = load_rollout_logic_class(env.config.env.rollout_logic_type)()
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

        # for _ in range(2):
        #     new_obs_hist.append(np.concatenate([obs, past_task_param, past_action]))
        #     obs, _, _, _, _ = sim_cls.step(np.array([0.0, 0.0]))
        #     past_action = np.array([0.0, 0.0])

        for i in range(len(sim_cls.particles)):
            if x0[22 + i] == 0. and sim_cls.is_in_view(sim_cls.particles[i]):
                x0[22 + i] = 1. # update visitation mask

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
        
        new_env = NavEnvTworoom(x0, belief_dict=belief_dict, trajectory=env.trajectory, model_save_path=env.model_save_path, acts=env.acts, config=env.config, model_locks=env.model_locks, device=env.device, obs_hist=copy.deepcopy(env.obs_hist) + new_obs_hist)

        return new_env

class RandomFloorplanNavCustomRolloutLogic(SimpleNavCustomRolloutLogicOneRoom):
    def env_step_rollout(self, env, plan, a_num):
        # get state, roll out, then create new plan object and reset_to_state(x0)
        x0 = env.state.copy()

        sim_cls = load_env_class(env.config.env.env_type)()
        custom_rollout_logic = load_rollout_logic_class(env.config.env.rollout_logic_type)()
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



from opentamp.minimal_tamp.env import ProcthorEnv
from opentamp.envs.procthor_gym_env import ProcthorGymEnv
import numpy as np

class ProcthorCustomRolloutLogic(SimpleNavCustomRolloutLogicOneRoom):
    """
    ProcTHOR-specific rollout logic.
    NOW HANDLES 6D BELIEFS AND TARGET POSES.
    """

    def get_action_from_plan_act_at_t(self, plan, act_num, t):
        """
        Returns the low-level action vector (dx, dz) for a given timestep.
        """
        op_name = plan.actions[act_num].name

        # CASE 1: ATOMIC INTERACTION (No movement)
        if op_name == 'interact':
            return np.array([0.0, 0.0])

        # CASE 2: NAVIGATION (Grid Path)
        if hasattr(plan.params['rob'], 'grid_paths') and act_num in plan.params['rob'].grid_paths:
            grid_path = plan.params['rob'].grid_paths[act_num]
            ts = plan.actions[act_num].active_timesteps
            
            if t == ts[0] and len(grid_path) > 1:
                return (np.array(grid_path[1]) - np.array(grid_path[0])) * 10.0
            
            return np.array([0.0, 0.0])
            
        # Fallback to default logic
        return super().get_action_from_plan_act_at_t(plan, act_num, t)

    def env_step_rollout(self, env, plan, a_num):
        """
        Updates the Planner Context (Mental Model) after an action is executed.
        NOW CORRECTLY HANDLES 6D BELIEF UPDATES.
        """
        op_name = plan.actions[a_num].name
        ts_end = plan.actions[a_num].active_timesteps[1]
        
        # Capture wrapper reference
        wrapper_ref = getattr(env, 'wrapper', None)
        
        # 1. Update Robot Position (Mental State)
        planned_end_pose = plan.params['rob'].pose[:, ts_end]
        
        x0 = env.state.copy()
        x0[:2] = planned_end_pose
        
        # 2. Particle Filter / Belief Update
        # Generate observation from new mental state
        # Pass full 6D target pose to compute_obs
        obs = env.compute_obs(x0[2:8], x0[:2])  # Changed from x0[2:4] to x0[2:8]
        
        # Update belief based on observation (particle filter operates on 6D)
        belief_dict = env.filter_belief_dict_from_obs(plan, ts_end, obs)
        
        # Sync Plan Parameter 'ml_targ' with new belief mean (FULL 6D!)
        if 'rob' in belief_dict and len(belief_dict['rob']) > 0:
            # CRITICAL: belief_dict['rob'] is now (N, 6), not (N, 2)!
            belief_mean_6d = np.mean(belief_dict['rob'], axis=0)  # Shape: (6,)
            
            # Update ALL 6 components of target
            plan.params['ml_targ'].value[:, 0] = belief_mean_6d
            
            print(f"  [ENV_STEP] Updated target belief:")
            print(f"    Position: ({belief_mean_6d[0]:.2f}, {belief_mean_6d[1]:.2f}, {belief_mean_6d[2]:.2f})")
            print(f"    Rotation: ({belief_mean_6d[3]:.1f}°, {belief_mean_6d[4]:.1f}°, {belief_mean_6d[5]:.1f}°)")

        # 3. UPDATE the existing environment (in-place)
        env.state = x0
        env.belief_dict = belief_dict
        
        return env

    def postproc_obs(self, obs, task_param, task_name):
        """
        Convert observation to flattened format for learning agents.
        NOTE: obs may be 6D (if from compute_obs) or 4D (if from legacy code).
        Ensure compatibility.
        """
        obs_flat = np.array(obs).flatten()
        task_param_flat = np.array(task_param).flatten()
        return np.concatenate([obs_flat, task_param_flat]).astype(np.float32)