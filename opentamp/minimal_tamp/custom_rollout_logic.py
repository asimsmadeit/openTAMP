import numpy as np
import copy
from opentamp.minimal_tamp.env import NavEnv, NavEnvNineRoomRandomFloorplan, NavEnvTworoom
from opentamp.minimal_tamp.rollout import ADD_NOOP
from opentamp.minimal_tamp.core.env_registry import load_env_class, load_rollout_logic_class, get_env_kwargs

MAX_SEQ_LEN = 10
# Task/condition tracking for earliest event capture
HL_PARAM_CHANGE_THRESH = 1.0


class AbstractCustomRolloutLogic:
    def __init__(self):
        pass
    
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
    
    def get_task_param_dim(self):
        """Dimension of task parameter vector (default 2). Override for domains with different param size."""
        return 2

    def get_auxiliary_info(self, plan, act_idx, controls_actions):
        """
        Returns auxiliary information for rollout: (controls_task_params, task_object_select_arr).
        Default: zeros for task params, zeros for task object select.
        """
        n = len(controls_actions)
        dim = self.get_task_param_dim()
        controls_task_params = [np.zeros(dim, dtype=np.float32) for _ in range(n)]
        task_object_select_arr = [0] * n
        return controls_task_params, task_object_select_arr

    def get_task_object_onehot_size(self):
        """Size of task_object onehot vector (default 2). Override for domains with more objects (e.g. doors)."""
        return 2

    def get_task_change_dim(self):
        """Dimension of task_change indicator in obs_hist (default 1)."""
        return 1

    def preprocess_obs_hist_task_change_at_episode_starts(self, obs_hist, episode_start_indices=None):
        """
        Preprocessing: set task_change=1 for the first timestep of each episode (correction/replan boundary).
        obs_hist[t][-1] is past_task_change_idx (1 if step t-1 was a boundary). The target at t uses
        obs_hist[t+1][-1], so we set obs_hist[i+1][-1]=1 for episode start i to signal that step i was a boundary.
        Modifies obs_hist in place.
        episode_start_indices: list of indices where a new episode starts (default [0]).
        """
        if obs_hist is None or len(obs_hist) == 0:
            return
        indices = episode_start_indices if episode_start_indices is not None else [0]
        arr = np.asarray(obs_hist)
        for i in indices:
            # Set obs at i+1 so target at t=i gets task_change=1 (step i was episode boundary)
            j = i + 1
            if 0 <= j < len(obs_hist):
                if arr.ndim >= 2:
                    arr[j, -1] = 1.0
                elif arr.ndim == 1 and j == 0:
                    arr[-1] = 1.0

    def sample_pop_hook(self, plan, env, act_idx, acts, hist_arr_dict, sample_dict):
        """
        Populates sample and frame dictionaries with data collected during action execution.

        Args:
            plan: The plan object
            env: Environment (or pln_ctx) with trajectory etc.
            act_idx: Index of the action that was just executed
            acts: List of actions in the plan
            hist_arr_dict: Dict with keys obs_hist, task_hist, task_object_select_hist,
                task_param_hist, actions_hist (lists of collected data)
            sample_dict: Dictionary to store training samples, organized by action type
        """
        pass  # if not interested in training, this need not be implemented


class FullobsNavCustomRolloutLogic(AbstractCustomRolloutLogic):
    def build_sample_entries(self, acts, obs_hist, task_idx, task_param, action, task_object_select, timesteps):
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

        task_obj_size = self.get_task_object_onehot_size()
        task_param_dim = self.get_task_param_dim()
        acts_len = len(acts)
        raw_obs_len = None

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

                # task_change=1 whenever the action in the plan changes: task_id, object, or param
                obj_idx = int(task_object_select[k]) if k < len(task_object_select) else 0
                task_change = np.array([1]) if k == 0 else np.array([0])
                if k > 0:
                    prev_task_id = int(task_idx[k - 1])
                    prev_obj = int(task_object_select[k - 1]) if (k - 1) < len(task_object_select) else 0
                    prev_tp = np.asarray(task_param[k - 1], dtype=np.float64)
                    curr_tp = np.asarray(task_param[k], dtype=np.float64)
                    task_id_changed = task_id != prev_task_id
                    objects_changed = obj_idx != prev_obj
                    param_changed = (
                        prev_tp is not None and curr_tp is not None
                        and len(prev_tp) > 0 and len(curr_tp) > 0
                        and np.linalg.norm(curr_tp - prev_tp) > HL_PARAM_CHANGE_THRESH
                        and np.linalg.norm(prev_tp) < 0.5
                    )
                    if task_id_changed or objects_changed or param_changed:
                        task_change = np.array([1])

                # Encode as 100*task_id + 10*object + task_change for vararg [..., 2]
                encoded = 100 * task_id + 10 * obj_idx + int(task_change.item())
                out.setdefault('hl', []).append((hl_seq, np.array([encoded], dtype=np.int64), t))

                tp = np.array(task_param[k])
                out.setdefault('hl_param_' + task_name, []).append((hl_param_state, tp, t))

                # LL entry: raw observation + task_param only (no past_acts, past_task_param, past_task_object, task_change)
                obs_full = np.array(obs_hist[t])
                task_change_dim = self.get_task_change_dim()
                if raw_obs_len is None:
                    raw_obs_len = obs_full.shape[0] - acts_len - task_param_dim - task_obj_size - task_change_dim
                raw_obs = obs_full[:raw_obs_len]
                proc_obs = np.concatenate([raw_obs, tp])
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
            # Goal is vantage_other (param index 5), not room center
            vantage_pose = plan.actions[act_num].params[5].value[:, 0]
            return vantage_pose - plan.params['rob'].pose[:, t]
        elif act_name == 'no-op':
            return np.array([0.0, 0.0])
    
    def env_step_rollout(self, env, plan, a_num):
        return NavEnv(env.state, belief_dict=env.belief_dict, trajectory=env.trajectory)
    
    def sample_pop_hook(self, plan, env, act_idx, acts, hist_arr_dict, sample_dict):
        obs_hist_arr = hist_arr_dict['obs_hist']
        task_hist_arr = hist_arr_dict['task_hist']
        task_object_select_hist_arr = hist_arr_dict.get('task_object_select_hist', [0] * len(task_hist_arr))
        task_param_hist_arr = hist_arr_dict['task_param_hist']
        actions_hist_arr = hist_arr_dict['actions_hist']
        # Check if we have trajectory data with inputs for earliest fail event
        traj = getattr(env, 'trajectory', None)
        if traj and traj.get('inputs_for_earliest_fail_event'):
            # Prepend the obs_hist_arr with the appropriate "inputs for earliest fail event"
            print('Prepending obs_hist_arr with inputs for earliest fail event')
            prepended_obs_hist_arr = np.concatenate([traj['inputs_for_earliest_fail_event']['hl'], obs_hist_arr], axis=0)
        else:
            prepended_obs_hist_arr = obs_hist_arr

        if traj and traj.get('inputs_for_earliest_fail_event'):
            iff = traj['inputs_for_earliest_fail_event']
            hl_inputs_history = iff['hl']
            prepend_tasks_arr = iff['hl_actions_history']
            prepend_task_param_arr = iff['hl_param_history']
            prepend_actions_arr = iff['ll_actions_history']
            prepend_task_object_select_arr = iff['hl_selected_objects_history']
            ts = list(range(traj['earliest_fail_idx'])) if traj.get('earliest_fail_idx') is not None else list(range(len(prepend_tasks_arr)))
            built = self.build_sample_entries(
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
            built2 = self.build_sample_entries(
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

        sim_cls = load_env_class(env.config.env.env_type)(**get_env_kwargs(env.config.env))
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

        sim_cls = load_env_class(env.config.env.env_type)(**get_env_kwargs(env.config.env))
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



# from opentamp.minimal_tamp.env import ProcthorEnv
# from opentamp.envs.procthor_gym_env import ProcthorGymEnv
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