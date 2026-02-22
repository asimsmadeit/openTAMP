from opentamp.minimal_tamp.common_utils import gather_failure_state_at_anum, gather_custom_fail_state_at_anum
from opentamp.pma.custom_solvers.toy_solver import ToySolver
from opentamp.minimal_tamp.env import NavEnv, NavEnvNineRoomRandomFloorplan, NavEnvTworoom
from opentamp.minimal_tamp.servers import load_all_policy_normalizations
import numpy as np
import copy
import torch
import os
import threading
from opentamp.minimal_tamp.core.env_registry import load_env_class, load_rollout_logic_class

IS_OPEN_WORLD = True

class AbstractCustomPlanLogic:
    def __init__(self):
        pass

    def refine_op(self, plan, env, a_num):
        """
        Refines a symbolic action into a motion plan.
        
        This method is responsible for converting a high-level symbolic action
        into a low-level motion plan that can be executed in the environment.
        
        Args:
            plan: The Plan object containing the action to refine
            env: The planning context environment
            a_num: The index of the action to refine in the plan
            
        Returns:
            tuple: (success, failure_info)
                - success: Boolean indicating if refinement was successful
                - failure_info: If unsuccessful, information about the failure
        """
        raise NotImplementedError("Subclasses must implement this method")

    def get_plan_ctx(self, env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
        """
        Create planning context from environment state.
        
        Args:
            env: The simulation environment
            trajectory: Optional trajectory data
            model_save_path: Path for model weights
            acts: List of action names
            config: TAMP config
            model_locks: Optional model locks
            
        Returns:
            The planning context (pln_ctx)
        """
        raise NotImplementedError("Subclasses must implement this method")
    
    def env_step(self, pln_ctx, plan, a_num):
        """
        Updates the planning context after executing an action during refinement.
        Default: return pln_ctx unchanged.
        """
        return pln_ctx

    def env_step_rollout(self, pln_ctx, plan, act_idx):
        """
        Updates the planning context after executing an action during rollout.
        Default: return pln_ctx unchanged.
        """
        return pln_ctx

    def populate_problem_file(self, problem_file, pln_ctx):
        """
        Populate problem file with planning context attributes.
        Default: no-op.
        """
        pass

    def modify_preds_from_failure(self, fail_info, pln_ctx, plan, a_num):
        """
        Process failure info and return failure info for replanning.
        Default: return fail_info unchanged.
        """
        return fail_info

    def get_controls_from_action(self, plan, act_idx, custom_rollout_logic=None):
        """
        Returns list of low-level actions for executing the given plan action.
        Auxiliary info (task_params, task_object_select) comes from custom_rollout_logic.get_auxiliary_info.
        
        Args:
            plan: The Plan object
            act_idx: Index of the action in the plan
            custom_rollout_logic: Optional rollout logic for domains that need it
            
        Returns:
            list: Low-level actions to execute
        """
        raise NotImplementedError("Subclasses must implement this method")

class SimpleNavCustomPlanLogic(AbstractCustomPlanLogic):
    def __init__(self):
        super().__init__()
        self.i = 1

    def get_plan_ctx(self, env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
        from opentamp.minimal_tamp.configs.grid_env_config import get_plan_ctx as _get_plan_ctx
        return _get_plan_ctx(env, trajectory, model_save_path, acts, config, model_locks)

    def get_controls_from_action(self, plan, act_idx, custom_rollout_logic=None):
        return retime_trajectory(plan, custom_rollout_logic, act_idx)

    def refine_op(self, plan, env, a_num):
        op = plan.actions[a_num]
        ts = op.active_timesteps
        ll_solver = ToySolver()

        # ensure current context is loaded for env objects
        for pred in op.preds:
            pred['pred'].env = env

        # if not env.trajectory:
            # Sample 100 random particles
            # Determine current room based on robot position (4 rooms)
        robot_x, robot_y = plan.params['rob'].pose[0, ts[0]], plan.params['rob'].pose[1, ts[0]]
        if robot_x < 8 and robot_y < 8:
            current_room = 1
        elif robot_x >= 8 and robot_y < 8:
            current_room = 2
        elif robot_x >= 8 and robot_y >= 8:
            current_room = 3
        else:  # robot_x < 8 and robot_y >= 8
            current_room = 4

        if current_room == 1:
            room_particles = env.belief_dict['rob'][
                (env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] < 8) & (env.belief_dict['rob'][:, 0] >= -9.0) & (env.belief_dict['rob'][:, 1] >= -9.0)
            ]
        elif current_room == 2:
            room_particles = env.belief_dict['rob'][
                (env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] < 8)
            ]
        elif current_room == 3:
            room_particles = env.belief_dict['rob'][
                (env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] >= 8)
            ]
        else:  # current_room == 4
            room_particles = env.belief_dict['rob'][
                (env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] >= 8)
            ]

        # If initial step and trajectory context exists with earliest fail inputs, guide ml_targ
        did_set_ml_from_earliest = False
        if a_num == 0 and op.name == 'navigate_to_vantage_and_observe' and env.trajectory is not None and env.trajectory['earliest_event_observation']['hl_action_name'] == 'navigate_to_vantage_and_observe':
            ef = env.trajectory['earliest_event_observation']
            if isinstance(ef, dict) and ('hl_param_pred' in ef):
                pred_pose = np.array(ef['hl_param_pred']).reshape(-1)[:2] + plan.params['rob'].pose[:, ts[0]]
                particles = room_particles
                if particles is not None and len(particles) > 0:
                    dists = np.linalg.norm(particles - pred_pose, axis=1)
                    density_threshold = 0.5
                    min_density_count = int(0.45 * len(particles))  # half of all particles in same room
                    
                    # Find particles with at least 10% of particles within 0.1 radius
                    valid_particles = []
                    for i, p in enumerate(particles):
                        cnt = int(np.sum(np.linalg.norm(particles - p, axis=1) < density_threshold))
                        valid_particles.append((cnt, i, p))

                    valid_particles.sort(key=lambda x: x[0], reverse=True)
                    valid_particles = [i for _, i, _ in valid_particles]

                    # Among valid particles, find the nearest to pred_pose
                    if valid_particles:
                        valid_dists = dists[valid_particles]
                        nearest_valid_idx = valid_particles[np.argmin(valid_dists)]
                        plan.params['ml_targ'].value[:, 0] = particles[nearest_valid_idx] if not IS_OPEN_WORLD or op.name != 'navigate_to_unfound_target' else plan.params['start'].value[:, 0]
                        did_set_ml_from_earliest = True
                        print('Set ml_targ from earliest fail event')
        
        # if self.should_propose_same_room(current_room, env.belief_dict['rob']):
        # Filter particles in the same room (skip if already set from earliest fail)
        if not did_set_ml_from_earliest:
            robot_pos = env.state[:2]  # Current robot position
            
            # Find the nearest particle with more than 100 samples within radius 2
            # Calculate density for all particles
            particle_densities = []
            density_threshold = 0.5
            min_density_count = int(0.45 * len(room_particles)) # half of all particles in same room 

            for i, particle in enumerate(room_particles):
                # Calculate density by counting nearby particles within radius 2
                distances = np.linalg.norm(room_particles - particle, axis=1)
                nearby_count = np.sum(distances < density_threshold)
                particle_densities.append((nearby_count, i, particle))
            
            # Sort by density (descending) and take top 10
            particle_densities.sort(key=lambda x: x[0], reverse=True)
            top_densest = particle_densities[:100]
            
            # Set ml_targ to closest among top 10 densest particles to current robot pose, unless already set
            if not did_set_ml_from_earliest:
                if IS_OPEN_WORLD and op.name == 'navigate_to_unfound_target':
                    # if open world, and certain that target is not in any room, set ml_targ to fallback position
                    plan.params['ml_targ'].value[:, 0] = plan.params['start'].value[:, 0]
                elif len(top_densest) > 0:
                    closest_particle = None
                    min_distance = float('inf')
                    
                    for density, idx, particle in top_densest:
                        distance_to_robot = np.linalg.norm(particle - robot_pos)
                        if distance_to_robot < min_distance:
                            min_distance = distance_to_robot
                            closest_particle = particle
                    
                    plan.params['ml_targ'].value[:, 0] = closest_particle
                else:
                    plan.params['ml_targ'].value[:, 0] = robot_pos

            plan.state_inds = env.get_state_inds() # to populate the solver

        init_traj = []
        # if env.trajectory:
        #     # Load all normalization stats for all policies
        #     norm_means, norm_stds = load_all_policy_normalizations(env.model_save_path)
            
        #     loaded_models = {}

        #     # Load all required models
        #     if env.config.get('separate_hl_param', False):
        #         act_names = env.acts + ['hl'] + ['hl_param_' + act for act in env.acts]
        #     else:
        #         act_names = env.acts + ['hl', 'hl_param']

        #     for pol_name in act_names:
        #         lock = env.model_locks[pol_name] if env.model_locks else threading.Lock()
        #         with lock:
        #             loaded_models[pol_name] = copy.deepcopy(env.config['model_dict'][pol_name]) # copy the original model 
        #             loaded_models[pol_name].load_state_dict(torch.load(os.path.join(env.model_save_path, f"{pol_name}_model.pt"), map_location=env.device))
        #             loaded_models[pol_name].to(env.device)
        #             loaded_models[pol_name].eval()  # Set to evaluation mode

        #     curr_state = env.state.copy()
        #     tmp_sim = env.config['sim_cls']()
        #     tmp_sim.reset()
        #     custom_rollout_logic = env.config['custom_rollout_logic_cls']()

        #     init_traj.extend([np.zeros(tmp_sim.get_state().shape)]*ts[0]) # just fed to the solver for data, see below for history construction
        #     init_traj.append(curr_state)
        #     past_action = np.array([0.0, 0.0])
        #     past_task_param = np.array([0.0, 0.0])
            
        #     obs = tmp_sim.reset_to_state(env.trajectory[0])
        #     pol_observed_hist = [np.concatenate([obs, np.zeros(len(env.acts)), past_task_param])]
        #     past_acts_list_idx_onehot = np.zeros(len(env.acts))
        #     for a in range(a_num):
        #         retimed_actions, retimed_task_params = retime_trajectory(plan, custom_rollout_logic, a)
        #         past_action = np.array([0.0, 0.0])
        #         for idx, act in enumerate(retimed_actions):
        #             obs, _, _, _, _ = tmp_sim.step(act)
        #             init_traj.append(tmp_sim.get_state())
        #             past_action = act
        #             past_task_param = retimed_task_params[idx]
        #             past_acts_list_idx_onehot = np.zeros(len(env.acts))
        #             past_acts_list_idx_onehot[env.acts.index(plan.actions[a].name)] = 1
        #             pol_observed_hist.append(np.concatenate([obs, past_acts_list_idx_onehot, past_task_param]))

        #     # Create concatenated observation with proper normalization
        #     concat_vec = np.stack(pol_observed_hist).copy()
        #     hl_param_policy_name = 'hl_param_' + op.name
            
        #     # Apply normalization if available
        #     if hl_param_policy_name in norm_means and hl_param_policy_name in norm_stds:
        #         hl_param_input = (concat_vec - norm_means[hl_param_policy_name]) / (norm_stds[hl_param_policy_name])
        #     else:
        #         hl_param_input = concat_vec
                
        #     hl_param_tensor = torch.FloatTensor(hl_param_input).unsqueeze(0).to(env.device)

        #     initial_pose = init_traj[-1][:2]
            
        #     with torch.no_grad():
        #         hl_init_pred = loaded_models[hl_param_policy_name](hl_param_tensor).squeeze().detach().cpu().numpy()
        #     hl_pred = hl_init_pred

        #     for i in range(op.active_timesteps[0], op.active_timesteps[1]):
        #         with torch.no_grad():
        #             # Create low-level observation with proper normalization
        #             ll_obs = custom_rollout_logic.postproc_obs(np.concatenate([obs, past_acts_list_idx_onehot, past_task_param]), hl_pred, op.name)
                    
        #             # Apply normalization for low-level policy
        #             ll_policy_name = op.name
        #             if ll_policy_name in norm_means and ll_policy_name in norm_stds:
        #                 ll_obs_norm = (ll_obs - norm_means[ll_policy_name]) / (norm_stds[ll_policy_name])
        #             else:
        #                 ll_obs_norm = ll_obs
                    
        #             ll_obs_tensor = torch.FloatTensor(ll_obs_norm).unsqueeze(0).to(env.device)
        #             act = loaded_models[op.name](ll_obs_tensor).squeeze().detach().cpu().numpy()
                    
        #             obs, _, _, _, _ = tmp_sim.step(act)
        #             init_traj.append(tmp_sim.get_state())
        #             past_action = act
        #             past_acts_list_idx_onehot = np.zeros(len(env.acts))
        #             past_acts_list_idx_onehot[env.acts.index(op.name)] = 1

        #             # Add the latest observation to hl_param_tensor for next iteration
        #             pol_observed_hist.append(np.concatenate([obs, past_acts_list_idx_onehot, past_task_param]))
        #             concat_vec = np.stack(pol_observed_hist).copy()
                    
        #             # Apply normalization if available
        #             if hl_param_policy_name in norm_means and hl_param_policy_name in norm_stds:
        #                 hl_param_input = (concat_vec - norm_means[hl_param_policy_name]) / (norm_stds[hl_param_policy_name])
        #             else:
        #                 hl_param_input = concat_vec
                    
        #             past_task_param = hl_pred.copy()

        #             hl_param_tensor = torch.FloatTensor(hl_param_input).unsqueeze(0).to(env.device)
        #             hl_pred = loaded_models[hl_param_policy_name](hl_param_tensor).squeeze().detach().cpu().numpy()
            
            # print('Doing guidance!')

            # init_traj = np.array(init_traj)

            # # selects nearest particle with sufficient density as ml-targ
            # particles = env.belief_dict['rob']
            # robot_pos = hl_init_pred + initial_pose
            
            # # Find top 10 densest particles
            # densities = []
            # for i, particle in enumerate(particles):
            #     distances = np.linalg.norm(particles - particle, axis=1)
            #     nearby_count = np.sum(distances < 2.0)
            #     densities.append((nearby_count, i, particle))
            
            # # Sort by density and take top 10
            # top_1000_densest = sorted(densities, key=lambda x: x[0], reverse=True)[:1000]
            
            # if top_1000_densest:
            #     # Among top 10 densest particles, select the nearest to robot position
            #     min_distance = float('inf')
            #     closest_particle = None
                
            #     for density, idx, particle in top_1000_densest:
            #         distance_to_robot = np.linalg.norm(particle - robot_pos)
            #         if distance_to_robot < min_distance:
            #             min_distance = distance_to_robot
            #             closest_particle = particle
                
            #     plan.params['ml_targ'].value[:, 0] = closest_particle[:2]
            # else:
            #     # Fallback: select nearest particle regardless of density
            #     plan.params['ml_targ'].value[:, 0] = particles[np.argmin(np.linalg.norm(particles - robot_pos, axis=1)), :2]


        if op.name == 'navigate_to_vantage_and_observe':
            plan.params['vantage'].value[:, 0] = plan.params['ml_targ'].value[:, 0]

        success = ll_solver.solve(plan, callback=None, n_resamples=5, active_ts=(op.active_timesteps[0], op.active_timesteps[1]), verbose=False, force_init=False, init_traj=init_traj, debug=False)

        # enforce the language model predicates
        success = success and len(op.get_failed_preds(priority=4)) == 0 

        fail_info = 'successful refinement found'

        if not success:
            robot_x, robot_y = plan.params['rob'].pose[0, ts[0]], plan.params['rob'].pose[1, ts[0]]
            if robot_x < 8 and robot_y < 8:
                current_room = 1
            elif robot_x >= 8 and robot_y < 8:
                current_room = 2
            elif robot_x >= 8 and robot_y >= 8:
                current_room = 3
            else:  # robot_x < 8 and robot_y >= 8
                current_room = 4
            # logic to add failure information in current action --> can customize this
            fail_info = gather_failure_state_at_anum(plan, a_num)
            if IS_OPEN_WORLD:
                # Compute portion of beliefs within 0.3 of [-10, -10]
                unknown_beliefs = np.sum(np.linalg.norm(env.belief_dict['rob'] - np.array([-10., -10.]), axis=1) < 0.3)
                unknown_portion = unknown_beliefs / len(env.belief_dict['rob'])

                if unknown_portion > 0.95:
                    fail_info.extend(self.update_target_room_if_different(plan, env, current_room))
                elif not self.should_propose_same_room(current_room, env.belief_dict['rob']):
                    fail_info.extend(self.gen_additional_failure_preds(plan, a_num, env, current_room))
                
            elif not self.should_propose_same_room(current_room, env.belief_dict['rob']):
                fail_info.extend(self.gen_additional_failure_preds(plan, a_num, env, current_room))

        return success, fail_info
    
    def ml_obs(self, pose, belief_dict):
        nearest_particle = belief_dict['rob'][np.argmin(np.linalg.norm(belief_dict['rob'] - pose, axis=1)), :]
        if np.linalg.norm(nearest_particle - pose) < 2.0:
            return nearest_particle
        else:
            return np.array([-10., -10.])
        
    def should_propose_same_room(self, curr_room, beliefs):
        if curr_room == 1:
            # Check if 10% of belief samples are in room 1 (x < 8 and y < 8)
            samples_in_room1 = np.sum((beliefs[:, 0] < 8) & (beliefs[:, 1] < 8) & (beliefs[:, 0] >= -9.0) & (beliefs[:, 1] >= -9.0))
            return (samples_in_room1 / len(beliefs)) >= 0.05
        elif curr_room == 2:
            # Check if 10% of belief samples are in room 2 (x >= 8 and y < 8)
            samples_in_room2 = np.sum((beliefs[:, 0] >= 8) & (beliefs[:, 1] < 8))
            return (samples_in_room2 / len(beliefs)) >= 0.05
        elif curr_room == 3:
            # Check if 10% of belief samples are in room 3 (x >= 8 and y >= 8)
            samples_in_room3 = np.sum((beliefs[:, 0] >= 8) & (beliefs[:, 1] >= 8))
            return (samples_in_room3 / len(beliefs)) >= 0.05
        else:  # curr_room == 4
            # Check if 10% of belief samples are in room 4 (x < 8 and y >= 8)
            samples_in_room4 = np.sum((beliefs[:, 0] < 8) & (beliefs[:, 1] >= 8))
            return (samples_in_room4 / len(beliefs)) >= 0.05
    
    def env_step(self, env, plan, a_num):
        # get state, roll out, then create new plan object and reset_to_state(x0)
        x0 = env.state.copy()

        sim_cls = load_env_class(env.config.env.env_type)()
        custom_rollout_logic = load_rollout_logic_class(env.config.env.rollout_logic_type)()
        new_obs_hist = []
        obs = sim_cls.reset_to_state(x0)

        past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, plan.actions[a_num].active_timesteps[0]-1) if plan.actions[a_num].active_timesteps[0] > 0 else np.array([0.0, 0.0])
        past_action = np.array([0.0, 0.0])

        for t in range(plan.actions[a_num].active_timesteps[0], plan.actions[a_num].active_timesteps[1]):
            past_acts_list_idx_onehot = np.zeros(len(env.acts))
            past_acts_list_idx_onehot[env.acts.index(plan.actions[a_num].name)] = 1
            new_obs_hist.append(np.concatenate([obs, past_acts_list_idx_onehot, past_task_param]))
            act = custom_rollout_logic.get_action_from_plan_act_at_t(plan, a_num, t)
            obs, _, _, _, _ = sim_cls.step(act)
            past_action = act
            past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, t)

        # for _ in range(2):
        #     new_obs, _, _, _, _ = sim_cls.step(np.array([0.0, 0.0]))
        #     past_acts_list_idx_onehot = np.zeros(len(env.acts))
        #     past_acts_list_idx_onehot[env.acts.index(plan.actions[a_num].name)] = 1
        #     new_obs_hist.append(np.concatenate([new_obs, past_acts_list_idx_onehot, past_task_param]))
        #     past_action = np.array([0.0, 0.0])

        x0[:2] = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]

        # update visitation grid
        for t in range(plan.actions[a_num].active_timesteps[0], plan.actions[a_num].active_timesteps[1]):
            for i in range(4):
                for j in range(4):
                    if np.linalg.norm(np.array([i, j]) * 2.0 + np.array([1., 1.]) - plan.params['rob'].pose[:, t], ord=np.inf) < 1.0:
                        x0[6 + i * 4 + j] = 1.

        #response_hook_dict = response_hooks(plan, a_num)
        #for param in x0:
        #    if param in response_hook_dict:
        #        x0[param].append(response_hook_dict[param])
        #    else:
        #        x0[param].append(x0[param][-1]) # carry over prior value
        
        pose = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]
        obs = self.ml_obs(pose, env.belief_dict)
        belief_dict = env.filter_belief_dict_from_obs(plan, plan.actions[a_num].active_timesteps[1], obs)

        new_env = NavEnvTworoom(x0, belief_dict=belief_dict, trajectory=env.trajectory, model_save_path=env.model_save_path, acts=env.acts, config=env.config, model_locks=env.model_locks, device=env.device, obs_hist=copy.deepcopy(env.obs_hist) + new_obs_hist)
        
        return new_env

    def gen_additional_failure_preds(self, plan, act_num, env, current_room_num):
        # Set current room parameter
        current_room_param = plan.params[f'room{current_room_num}']
        
        # Find the room with more than 10% of particles whose center is closest to robot
        total_particles = len(env.belief_dict['rob'])
        min_particles = total_particles * 0.1
        robot_pos = env.state[:2]  # Current robot position
        
        # Check each of the 3 other rooms
        room_candidates = []
        room_centers = [np.array([4.0, 4.0]), np.array([12.0, 4.0]), np.array([12.0, 12.0]), np.array([4.0, 12.0])]
        for room_id in [1, 2, 3, 4]:
            if room_id == current_room_num:
                continue
            
            if room_id == 1:
                room_mask = (env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] < 8) & (env.belief_dict['rob'][:, 0] >= -9.0) & (env.belief_dict['rob'][:, 1] >= -9.0)
            elif room_id == 2:
                room_mask = (env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] < 8)
            elif room_id == 3:
                room_mask = (env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] >= 8)
            else:  # room_id == 4
                room_mask = (env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] >= 8)
            
            room_particles_candidate = env.belief_dict['rob'][room_mask]
            
            if len(room_particles_candidate) >= min_particles:
                room_center = room_centers[room_id - 1]
                distance_to_robot = np.linalg.norm(room_center - robot_pos)
                room_candidates.append((distance_to_robot, room_id))
        
        # Select the room with center closest to robot
        if room_candidates:
            room_candidates.sort(key=lambda x: x[0])
            other_room_id = room_candidates[0][1]
            other_room_param = plan.params[f'room{other_room_id}']
        else:
            # Fallback: use room2 if current is room1, else room1
            fallback_room_id = 2 if current_room_num == 1 else 1
            other_room_param = plan.params[f'room{fallback_room_id}']

        vantage_pred = plan.domain.pred_schemas['VantageInRoom'].pred_class(
                    name="vpred%d" % self.i,
                    params=[plan.params['vantage'], other_room_param],
                    expected_param_types=plan.domain.pred_schemas[
                        'VantageInRoom'
                    ].expected_params,
                    env=env,
                )
            
        negated_vantage_pred = plan.domain.pred_schemas['VantageInRoom'].pred_class(
                    name="nvpred%d" % self.i,
                    params=[plan.params['vantage'], current_room_param],
                    expected_param_types=plan.domain.pred_schemas[
                        'VantageInRoom'
                    ].expected_params,
                    env=env,
                )

        room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                    name="rpred%d" % self.i,
                    params=[plan.params['ml_targ'],other_room_param],
                    expected_param_types=plan.domain.pred_schemas[
                        'TargetInRoom'
                    ].expected_params,
                    env=env,
                )

        negated_room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                    name="nrpred%d" % self.i,
                    params=[plan.params['ml_targ'],current_room_param],
                    expected_param_types=plan.domain.pred_schemas[
                        'TargetInRoom'
                    ].expected_params,
                    env=env,
                )
            
        self.i += 1

        preds = [vantage_pred, room_pred]
        negated_preds = [negated_vantage_pred, negated_room_pred]
        dict_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': plan.actions[act_num].active_timesteps, 'negated': False} for pred in preds]
        dict_negated_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': plan.actions[act_num].active_timesteps, 'negated': True} for pred in negated_preds]
        all_dict_preds = dict_preds + dict_negated_preds

        return all_dict_preds

    def update_target_room_if_different(self, plan, env, current_room_num):
        # Determine which room the start position is in
        start_pos = plan.params['start'].value[:, 0]
        start_x, start_y = start_pos[0], start_pos[1]
        
        # Determine start room using same logic as current room determination
        if start_x < 8 and start_y < 8:
            start_room = 1
        elif start_x >= 8 and start_y < 8:
            start_room = 2
        elif start_x >= 8 and start_y >= 8:
            start_room = 3
        else:  # start_x < 8 and start_y >= 8
            start_room = 4

        # give predicates corresponding to the fact that (1) become certain that target is not at any spot
        
        certain_targ_pred = plan.domain.pred_schemas['CertainTargPosition'].pred_class(
                        name="ctpred%d" % self.i,
                        params=[plan.params['rob']],
                        expected_param_types=plan.domain.pred_schemas[
                            'CertainTargPosition'
                        ].expected_params,
                        env=env,
                    )

        certain_targ_not_in_rooms_pred = plan.domain.pred_schemas['CertainTargNotInRooms'].pred_class(
                        name="cntpred%d" % self.i,
                        params=[plan.params['rob']],
                        expected_param_types=plan.domain.pred_schemas[
                            'CertainTargNotInRooms'
                        ].expected_params,
                        env=env,
                    )

        preds = [certain_targ_pred, certain_targ_not_in_rooms_pred]
        negated_preds = []

        if current_room_num != start_room:
            start_room_param = plan.params[f'room{start_room}']
            current_room_param = plan.params[f'room{current_room_num}']

            room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                        name="srpred%d" % self.i,
                        params=[plan.params['ml_targ'], start_room_param],
                        expected_param_types=plan.domain.pred_schemas[
                            'TargetInRoom'
                        ].expected_params,
                        env=env,
                    )

            negated_room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                        name="nsrpred%d" % self.i,
                        params=[plan.params['ml_targ'], current_room_param],
                        expected_param_types=plan.domain.pred_schemas[
                            'TargetInRoom'
                        ].expected_params,
                        env=env,
                    )

            preds.extend([room_pred])
            negated_preds.extend([negated_room_pred])
        
        pred_timestep = plan.actions[-1].active_timesteps[0]
        dict_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': [pred_timestep, pred_timestep+1], 'negated': False} for pred in preds]
        dict_negated_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': [pred_timestep, pred_timestep+1], 'negated': True} for pred in negated_preds]
        all_dict_preds = dict_preds + dict_negated_preds

        self.i += 1
        
        return all_dict_preds
            
class SimpleNavCustomPlanLogicTwoRoom(SimpleNavCustomPlanLogic):
    def __init__(self):
        super().__init__()
        self.i = 1

    def should_propose_same_room(self, curr_room, beliefs):
        if curr_room == 1:
            # Check if belief samples are in room 1 (x < 8, y < 8)
            samples_in_room1 = np.sum((beliefs[:, 0] < 8) & (beliefs[:, 1] < 8))
            return (samples_in_room1 / len(beliefs)) >= 0.05
        elif curr_room == 2:
            # Check if belief samples are in room 2 (x >= 8, y < 8)
            samples_in_room2 = np.sum((beliefs[:, 0] >= 8) & (beliefs[:, 1] < 8))
            return (samples_in_room2 / len(beliefs)) >= 0.05
        elif curr_room == 3:
            # Check if belief samples are in room 3 (x >= 8, y >= 8)
            samples_in_room3 = np.sum((beliefs[:, 0] >= 8) & (beliefs[:, 1] >= 8))
            return (samples_in_room3 / len(beliefs)) >= 0.05
        else:  # curr_room == 4
            # Check if belief samples are in room 4 (x < 8, y >= 8)
            samples_in_room4 = np.sum((beliefs[:, 0] < 8) & (beliefs[:, 1] >= 8))
            return (samples_in_room4 / len(beliefs)) >= 0.05
        
    def gen_additional_failure_preds(self, plan, act_num, env, current_room_num):
        # Determine room parameters based on current room
        if current_room_num == 1:
            current_room_param = plan.params['room1']
            # For room 1, other rooms are 2, 3, 4
            other_room_params = [plan.params['room2'], plan.params['room3'], plan.params['room4']]
        elif current_room_num == 2:
            current_room_param = plan.params['room2']
            other_room_params = [plan.params['room1'], plan.params['room3'], plan.params['room4']]
        elif current_room_num == 3:
            current_room_param = plan.params['room3']
            other_room_params = [plan.params['room1'], plan.params['room2'], plan.params['room4']]
        else:  # current_room_num == 4
            current_room_param = plan.params['room4']
            other_room_params = [plan.params['room1'], plan.params['room2'], plan.params['room3']]

        # Generate predicates for all other rooms
        preds = []
        negated_preds = []
        
        for other_room_param in other_room_params:
            vantage_pred = plan.domain.pred_schemas['VantageInRoom'].pred_class(
                        name="vpred%d" % self.i,
                        params=[plan.params['vantage'], other_room_param],
                        expected_param_types=plan.domain.pred_schemas[
                            'VantageInRoom'
                        ].expected_params,
                        env=env,
                    )
                
            room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                        name="rpred%d" % self.i,
                        params=[plan.params['ml_targ'], other_room_param],
                        expected_param_types=plan.domain.pred_schemas[
                            'TargetInRoom'
                        ].expected_params,
                        env=env,
                    )
            
            preds.extend([vantage_pred, room_pred])
            self.i += 1

        # Generate negated predicates for current room
        negated_vantage_pred = plan.domain.pred_schemas['VantageInRoom'].pred_class(
                    name="nvpred%d" % self.i,
                    params=[plan.params['vantage'], current_room_param],
                    expected_param_types=plan.domain.pred_schemas[
                        'VantageInRoom'
                    ].expected_params,
                    env=env,
                )

        negated_room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                    name="nrpred%d" % self.i,
                    params=[plan.params['ml_targ'], current_room_param],
                    expected_param_types=plan.domain.pred_schemas[
                        'TargetInRoom'
                    ].expected_params,
                    env=env,
                )
            
        negated_preds = [negated_vantage_pred, negated_room_pred]
        self.i += 1

        dict_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': plan.actions[act_num].active_timesteps, 'negated': False} for pred in preds]
        dict_negated_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': plan.actions[act_num].active_timesteps, 'negated': True} for pred in negated_preds]
        all_dict_preds = dict_preds + dict_negated_preds

        return all_dict_preds

    def refine_op(self, plan, env, a_num):
        op = plan.actions[a_num]
        ts = op.active_timesteps
        ll_solver = ToySolver()

        # Determine current room based on robot position (4 rooms)
        rob_x = plan.params['rob'].pose[0, ts[0]]
        rob_y = plan.params['rob'].pose[1, ts[0]]
        
        if rob_x < 8 and rob_y < 8:
            current_room = 1
        elif rob_x >= 8 and rob_y < 8:
            current_room = 2
        elif rob_x >= 8 and rob_y >= 8:
            current_room = 3
        else:  # rob_x < 8 and rob_y >= 8
            current_room = 4

        # ensure current context is loaded for env objects
        for pred in op.preds:
            pred['pred'].env = env

        if False and len(env.trajectory) > ts[1]:
            plan.params['ml_targ'].value[:, 0] = env.belief_dict['rob'][np.argmin(np.linalg.norm(env.belief_dict['rob'] - env.trajectory[ts[1]][:2], axis=1)), :]
        else:
            # Sample 100 random particles
            random_indices = np.random.choice(len(env.belief_dict['rob']), size=100, replace=False)
            random_particles = env.belief_dict['rob'][random_indices]
            
            # Find the densest region among these particles
            densest_particle_idx = None
            max_density = -1
            density_threshold = 1.0

            if self.should_propose_same_room(current_room, env.belief_dict['rob']):
                # Filter particles for current room
                if current_room == 1:
                    room_particles = env.belief_dict['rob'][
                        (env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] < 8)
                    ]
                elif current_room == 2:
                    room_particles = env.belief_dict['rob'][
                        (env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] < 8)
                    ]
                elif current_room == 3:
                    room_particles = env.belief_dict['rob'][
                        (env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] >= 8)
                    ]
                else:  # current_room == 4
                    room_particles = env.belief_dict['rob'][
                        (env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] >= 8)
                    ]
            else:
                # Filter particles for other rooms (not current room)
                if current_room == 1:
                    room_particles = env.belief_dict['rob'][
                        ~((env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] < 8))
                    ]
                elif current_room == 2:
                    room_particles = env.belief_dict['rob'][
                        ~((env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] < 8))
                    ]
                elif current_room == 3:
                    room_particles = env.belief_dict['rob'][
                        ~((env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] >= 8))
                    ]
                else:  # current_room == 4
                    room_particles = env.belief_dict['rob'][
                        ~((env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] >= 8))
                    ]
            
            for i, particle in enumerate(room_particles):
                # Calculate density by counting nearby particles
                distances = np.linalg.norm(room_particles - particle, axis=1)
                nearby_count = np.sum(distances < density_threshold)  # Count particles within distance 1.0
                
                if nearby_count > max_density:
                    max_density = nearby_count
                    densest_particle_idx = i
            
            # Set ml_targ to the densest particle in the selected room
            plan.params['ml_targ'].value[:, 0] = room_particles[densest_particle_idx]


        if op.name == 'navigate_to_vantage_and_observe':
            plan.params['vantage'].value[:, 0] = plan.params['ml_targ'].value[:, 0]
        
        plan.state_inds = env.get_state_inds() # to populate the solver

        # if env.trajectory and len(env.trajectory) > ts[1]:
            # init_traj = np.array(env.trajectory)
        # else:
        init_traj = []

        success = ll_solver.solve(plan, callback=None, n_resamples=5, active_ts=(op.active_timesteps[0], op.active_timesteps[1]), verbose=False, force_init=False, init_traj=init_traj, debug=False)

        # enforce the language model predicates
        success = success and len(op.get_failed_preds(priority=4)) == 0 

        fail_info = 'successful refinement found'

        if not success:
            # logic to add failure information in current action --> can customize this
            fail_info = gather_failure_state_at_anum(plan, a_num)
            if not self.should_propose_same_room(current_room, env.belief_dict['rob']):
                fail_info.extend(self.gen_additional_failure_preds(plan, a_num, env, current_room))

        return success, fail_info

class RandomFloorplanNavCustomPlanLogic(SimpleNavCustomPlanLogic):
    def __init__(self):
        super().__init__()
        self.i = 1

    def update_target_room_if_different(self, plan, env, current_room_num):
        # Determine start room from start pose on a 3x3 grid
        start_pos = plan.params['start'].value[:, 0]
        sx, sy = float(start_pos[0]), float(start_pos[1])
        start_room = self._room_index_from_xy(sx, sy)

        # Base predicates indicating certainty updates
        certain_targ_pred = plan.domain.pred_schemas['CertainTargPosition'].pred_class(
                        name=f"ctpred{self.i}",
                        params=[plan.params['rob']],
                        expected_param_types=plan.domain.pred_schemas[
                            'CertainTargPosition'
                        ].expected_params,
                        env=env,
                    )

        certain_targ_not_in_rooms_pred = plan.domain.pred_schemas['CertainTargNotInRooms'].pred_class(
                        name=f"cntpred{self.i}",
                        params=[plan.params['rob']],
                        expected_param_types=plan.domain.pred_schemas[
                            'CertainTargNotInRooms'
                        ].expected_params,
                        env=env,
                    )

        preds = [certain_targ_pred, certain_targ_not_in_rooms_pred]
        negated_preds = []

        # If the current room differs from the start room, add room-specific assertions
        if current_room_num != start_room:
            start_room_param = plan.params[f'room{start_room}']
            current_room_param = plan.params[f'room{current_room_num}']

            room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                            name=f"srpred{self.i}",
                            params=[plan.params['ml_targ'], start_room_param],
                            expected_param_types=plan.domain.pred_schemas[
                                'TargetInRoom'
                            ].expected_params,
                            env=env,
                        )

            negated_room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
                            name=f"nsrpred{self.i}",
                            params=[plan.params['ml_targ'], current_room_param],
                            expected_param_types=plan.domain.pred_schemas[
                                'TargetInRoom'
                            ].expected_params,
                            env=env,
                        )

            preds.append(room_pred)
            negated_preds.append(negated_room_pred)

        pred_timestep = plan.actions[-1].active_timesteps[0]
        dict_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': [pred_timestep, pred_timestep+1], 'negated': False} for pred in preds]
        dict_negated_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': [pred_timestep, pred_timestep+1], 'negated': True} for pred in negated_preds]
        all_dict_preds = dict_preds + dict_negated_preds

        self.i += 1
        return all_dict_preds

    def _room_index_from_xy(self, x, y):
        cx = 0 if x < 8.0 else (1 if x < 16.0 else 2)
        cy = 0 if y < 8.0 else (1 if y < 16.0 else 2)
        return cy * 3 + cx + 1  # 1..9

    def should_propose_same_room(self, curr_room, beliefs):
        # Count fraction of samples in current room (3x3 grid)
        xs = beliefs[:, 0]
        ys = beliefs[:, 1]
        def mask_for_room(r):
            r -= 1
            cx = r % 3
            cy = r // 3
            x_low, x_high = (0.0, 8.0) if cx == 0 else ((8.0, 16.0) if cx == 1 else (16.0, np.inf))
            y_low, y_high = (0.0, 8.0) if cy == 0 else ((8.0, 16.0) if cy == 1 else (16.0, np.inf))
            return (xs >= x_low) & (xs < x_high) & (ys >= y_low) & (ys < y_high)
        frac = np.sum(mask_for_room(curr_room)) / float(len(beliefs))
        return frac >= 0.01

    def gen_additional_failure_preds(self, plan, act_num, env, current_room_num):
        curr_param = plan.params[f'room{current_room_num}']
        # Consider all other rooms that have at least 10% of particles; pick closest center
        xs = env.belief_dict['rob'][:, 0]
        ys = env.belief_dict['rob'][:, 1]
        centers = {
            1: np.array([4.0, 4.0]), 2: np.array([12.0, 4.0]), 3: np.array([20.0, 4.0]),
            4: np.array([4.0, 12.0]),5: np.array([12.0, 12.0]),6: np.array([20.0, 12.0]),
            7: np.array([4.0, 20.0]), 8: np.array([12.0, 20.0]), 9: np.array([20.0, 20.0])
        }
        def mask_for_room_idx(r):
            r -= 1
            cx = r % 3
            cy = r // 3
            x_low, x_high = (0.0, 8.0) if cx == 0 else ((8.0, 16.0) if cx == 1 else (16.0, np.inf))
            y_low, y_high = (0.0, 8.0) if cy == 0 else ((8.0, 16.0) if cy == 1 else (16.0, np.inf))
            return (xs >= x_low) & (xs < x_high) & (ys >= y_low) & (ys < y_high)
        total = float(len(env.belief_dict['rob']))
        robot_pos = env.state[:2]
        candidates = []
        for r in range(1, 10):
            if r == current_room_num:
                continue
            count = np.sum(mask_for_room_idx(r))
            if count > 0.01 * total:
                candidates.append((np.linalg.norm(centers[r] - robot_pos), r))
        if candidates:
            candidates.sort(key=lambda x: x[0])
            other_r = candidates[0][1]
        else:
            other_r = 5  # center room as fallback
        other_param = plan.params[f'room{other_r}']

        vantage_pred = plan.domain.pred_schemas['VantageInRoom'].pred_class(
            name=f"vpred{self.i}", params=[plan.params['vantage'], other_param],
            expected_param_types=plan.domain.pred_schemas['VantageInRoom'].expected_params, env=env)
        negated_vantage_pred = plan.domain.pred_schemas['VantageInRoom'].pred_class(
            name=f"nvpred{self.i}", params=[plan.params['vantage'], curr_param],
            expected_param_types=plan.domain.pred_schemas['VantageInRoom'].expected_params, env=env)
        room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
            name=f"rpred{self.i}", params=[plan.params['ml_targ'], other_param],
            expected_param_types=plan.domain.pred_schemas['TargetInRoom'].expected_params, env=env)
        negated_room_pred = plan.domain.pred_schemas['TargetInRoom'].pred_class(
            name=f"nrpred{self.i}", params=[plan.params['ml_targ'], curr_param],
            expected_param_types=plan.domain.pred_schemas['TargetInRoom'].expected_params, env=env)
        self.i += 1

        preds = [vantage_pred, room_pred]
        negated_preds = [negated_vantage_pred, negated_room_pred]
        dict_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': plan.actions[act_num].active_timesteps, 'negated': False} for pred in preds]
        dict_negated_preds = [{'pred': pred, 'hl_info': 'hl_info', 'active_timesteps': plan.actions[act_num].active_timesteps, 'negated': True} for pred in negated_preds]
        return dict_preds + dict_negated_preds

    def refine_op(self, plan, env, a_num):
        op = plan.actions[a_num]
        ts = op.active_timesteps
        ll_solver = ToySolver()
        rob_x = plan.params['rob'].pose[0, ts[0]]
        rob_y = plan.params['rob'].pose[1, ts[0]]
        current_room = self._room_index_from_xy(rob_x, rob_y)

        for pred in op.preds:
            pred['pred'].env = env

        # OPEN_WORLD override: if navigating to an unfound target, fall back to start position
        if IS_OPEN_WORLD and op.name == 'navigate_to_unfound_target':
            plan.params['ml_targ'].value[:, 0] = plan.params['start'].value[:, 0]
        else:
            # Choose densest particle cluster in same room if sufficient mass, else among other rooms
            xs = env.belief_dict['rob'][:, 0]
            ys = env.belief_dict['rob'][:, 1]
            def mask_for_room_idx(r):
                r -= 1
                cx = r % 3
                cy = r // 3
                x_low, x_high = (0.0, 8.0) if cx == 0 else ((8.0, 16.0) if cx == 1 else (16.0, np.inf))
                y_low, y_high = (0.0, 8.0) if cy == 0 else ((8.0, 16.0) if cy == 1 else (16.0, np.inf))
                return (xs >= x_low) & (xs < x_high) & (ys >= y_low) & (ys < y_high)
            if self.should_propose_same_room(current_room, env.belief_dict['rob']):
                room_mask = mask_for_room_idx(current_room)
            else:
                room_mask = ~mask_for_room_idx(current_room)
            room_particles = env.belief_dict['rob'][room_mask]
            density_threshold = 1.0
            densest_idx = None
            max_density = -1
            for i, p in enumerate(room_particles):
                d = np.linalg.norm(room_particles - p, axis=1)
                cnt = int(np.sum(d < density_threshold))
                if cnt > max_density:
                    max_density = cnt
                    densest_idx = i
            plan.params['ml_targ'].value[:, 0] = room_particles[densest_idx]

        if op.name == 'navigate_to_vantage_and_observe':
            plan.params['vantage'].value[:, 0] = plan.params['ml_targ'].value[:, 0]

        plan.state_inds = env.get_state_inds()
        init_traj = []
        success = ll_solver.solve(plan, callback=None, n_resamples=5, active_ts=(op.active_timesteps[0], op.active_timesteps[1]), verbose=False, force_init=False, init_traj=init_traj, debug=False)
        success = success and len(op.get_failed_preds(priority=4)) == 0
        fail_info = 'successful refinement found'
        if not success:
            rob_x = plan.params['rob'].pose[0, ts[0]]
            rob_y = plan.params['rob'].pose[1, ts[0]]
            current_room = self._room_index_from_xy(rob_x, rob_y)
            fail_info = gather_failure_state_at_anum(plan, a_num)
            if IS_OPEN_WORLD:
                unknown_beliefs = np.sum(np.linalg.norm(env.belief_dict['rob'] - np.array([-10., -10.]), axis=1) < 0.3)
                unknown_portion = unknown_beliefs / len(env.belief_dict['rob'])
                if unknown_portion > 0.95:
                    fail_info.extend(self.update_target_room_if_different(plan, env, current_room))
                elif not self.should_propose_same_room(current_room, env.belief_dict['rob']):
                    fail_info.extend(self.gen_additional_failure_preds(plan, a_num, env, current_room))
            else:
                if not self.should_propose_same_room(current_room, env.belief_dict['rob']):
                    fail_info.extend(self.gen_additional_failure_preds(plan, a_num, env, current_room))
        return success, fail_info

    def env_step(self, env, plan, a_num):
        # get state, roll out, then create new plan object and reset_to_state(x0)
        x0 = env.state.copy()

        sim_cls = load_env_class(env.config.env.env_type)()
        custom_rollout_logic = load_rollout_logic_class(env.config.env.rollout_logic_type)()
        new_obs_hist = []
        obs = sim_cls.reset_to_state(x0)

        past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, plan.actions[a_num].active_timesteps[0]-1) if plan.actions[a_num].active_timesteps[0] > 0 else np.array([0.0, 0.0])
        past_action = np.array([0.0, 0.0])

        for t in range(plan.actions[a_num].active_timesteps[0], plan.actions[a_num].active_timesteps[1]):
            past_acts_list_idx_onehot = np.zeros(len(env.acts))
            past_acts_list_idx_onehot[env.acts.index(plan.actions[a_num].name)] = 1
            new_obs_hist.append(np.concatenate([obs, past_acts_list_idx_onehot, past_task_param]))
            act = custom_rollout_logic.get_action_from_plan_act_at_t(plan, a_num, t)
            obs, _, _, _, _ = sim_cls.step(act)
            past_action = act
            past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, t)

        # for _ in range(2):
        #     new_obs, _, _, _, _ = sim_cls.step(np.array([0.0, 0.0]))
        #     past_acts_list_idx_onehot = np.zeros(len(env.acts))
        #     past_acts_list_idx_onehot[env.acts.index(plan.actions[a_num].name)] = 1
        #     new_obs_hist.append(np.concatenate([new_obs, past_acts_list_idx_onehot, past_task_param]))
        #     past_action = np.array([0.0, 0.0])

        x0[:2] = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]

        # update visitation grid
        for t in range(plan.actions[a_num].active_timesteps[0], plan.actions[a_num].active_timesteps[1]):
            for i in range(4):
                for j in range(4):
                    if np.linalg.norm(np.array([i, j]) * 2.0 + np.array([1., 1.]) - plan.params['rob'].pose[:, t], ord=np.inf) < 1.0:
                        x0[6 + i * 4 + j] = 1.

        #response_hook_dict = response_hooks(plan, a_num)
        #for param in x0:
        #    if param in response_hook_dict:
        #        x0[param].append(response_hook_dict[param])
        #    else:
        #        x0[param].append(x0[param][-1]) # carry over prior value
        
        pose = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]
        obs = self.ml_obs(pose, env.belief_dict)
        belief_dict = env.filter_belief_dict_from_obs(plan, plan.actions[a_num].active_timesteps[1], obs)

        new_env = NavEnvNineRoomRandomFloorplan(x0, belief_dict=belief_dict, trajectory=env.trajectory, model_save_path=env.model_save_path, acts=env.acts, config=env.config, model_locks=env.model_locks, device=env.device, obs_hist=copy.deepcopy(env.obs_hist) + new_obs_hist, active_rooms=env.active_rooms)
        
        return new_env
    
    
class ProcthorCustomPlanLogic(AbstractCustomPlanLogic):
    def __init__(self):
        super().__init__()

    def get_plan_ctx(self, env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
        from opentamp.minimal_tamp.configs.procthor_test_config import get_plan_ctx as _get_plan_ctx
        return _get_plan_ctx(env, trajectory, model_save_path, acts, config, model_locks)

    def get_controls_from_action(self, plan, act_idx, custom_rollout_logic=None):
        from opentamp.minimal_tamp.procthor_tamp.rollout_procthor import retime_trajectory
        return retime_trajectory(plan, custom_rollout_logic, act_idx)

    def refine_op(self, plan, env, a_num):
        """
        Refines a high-level action into a concrete low-level trajectory.
        NOW USES 6D TARGET POSES - no more guessing!
        """
        op = plan.actions[a_num]
        op_name = op.name
        ts_start = op.active_timesteps[0]
        ts_end = op.active_timesteps[1]

        print("\n" + "="*80)
        print(f" REFINING ACTION {a_num}: {op_name}")
        print("="*80)

        # Bind predicates to current env
        for pred in op.preds:
            pred['pred'].env = env

        # ===== MAP LAYOUT DEBUG =====
        print(f"\n[MAP LAYOUT] Listing all Rooms & Doors:")
        for p_name, p in plan.params.items():
            if p._type == "Room":
                center = (p.low_bound[:,0] + p.high_bound[:,0]) / 2.0
                print(f"  • {p.name:<15}: Bounds X[{p.low_bound[0,0]:.1f}, {p.high_bound[0,0]:.1f}] "
                    f"Y[{p.low_bound[1,0]:.1f}, {p.high_bound[1,0]:.1f}]  (Center: {center})")
            if p._type == "Door":
                center = (p.low_bound[:,0] + p.high_bound[:,0]) / 2.0
                print(f"  + {p.name:<15}: Bounds X[{p.low_bound[0,0]:.1f}, {p.high_bound[0,0]:.1f}] (Center: {center})")

        # CASE 1: ATOMIC INTERACTION
        if op_name == 'interact':
            return True, "Interaction Refined"

        # SETUP: GRID PATHFINDER
        from opentamp.minimal_tamp.procthor_tamp.grid_pathfinder import GridPathfinder
        from collections import deque

        if not hasattr(env, 'occupancy_grid') or env.occupancy_grid is None:
            print("[REFINE_OP] ❌ Error: No occupancy grid available.")
            return False, gather_failure_state_at_anum(plan, a_num)

        pathfinder = GridPathfinder(env.occupancy_grid, env.grid_origin, env.grid_size)
        
        def snap_to_grid(pos):
            x, z = pos[0], pos[1]
            sx = env.grid_origin[0] + round((x - env.grid_origin[0]) / env.grid_size) * env.grid_size
            sz = env.grid_origin[1] + round((z - env.grid_origin[1]) / env.grid_size) * env.grid_size
            return np.array([sx, sz])

        raw_start = plan.params['rob'].pose[:, ts_start]
        start_pos = snap_to_grid(raw_start)
        
        print(f"\n[STATE CHECK] Timestep {ts_start}")
        print(f"  • Physical Pose: {start_pos}")

        goal_pos = None 
        target_obj_loc = None
        target_door = None

        # CASE 2: NAVIGATE TO INTERACT (6D PROBE QUERY)
        if op_name == 'navigate_to_interact_pose':
            # 1. Get Target's 6D Pose from Plan Parameter
            target_6d = plan.params['ml_targ'].value[:, 0]  # Shape: (6,)
            
            guessed_x = float(target_6d[0])
            guessed_y = float(target_6d[1])
            guessed_z = float(target_6d[2])
            guessed_rotx = float(target_6d[3])
            guessed_roty = float(target_6d[4])
            guessed_rotz = float(target_6d[5])

            print(f"[REFINE_OP] Using Target 6D Pose from Plan:")
            print(f"  Position: ({guessed_x:.2f}, {guessed_y:.2f}, {guessed_z:.2f})")
            print(f"  Rotation: ({guessed_rotx:.1f}°, {guessed_roty:.1f}°, {guessed_rotz:.1f}°)")

            # [OPTIONAL] Override with Ground Truth if available
            if hasattr(env, 'wrapper') and hasattr(env.wrapper, 'real_target_id'):
                tid = env.wrapper.real_target_id
                controller = env.wrapper.controller
                for obj in controller.last_event.metadata['objects']:
                    if obj['objectId'] == tid:
                        guessed_x = float(obj['position']['x'])
                        guessed_y = float(obj['position']['y'])
                        guessed_z = float(obj['position']['z'])
                        guessed_rotx = float(obj['rotation']['x'])
                        guessed_roty = float(obj['rotation']['y'])
                        guessed_rotz = float(obj['rotation']['z'])
                        print(f"[REFINE_OP] 🎯 OVERRIDE: Using REAL target 6D pose from controller")
                        break

            target_obj_loc = np.array([guessed_x, guessed_z])
            
            # 2. Update Plan Parameter (keep in sync with full 6D)
            plan.params['ml_targ'].value[:, 0] = np.array([
                guessed_x, guessed_y, guessed_z, 
                guessed_rotx, guessed_roty, guessed_rotz
            ])
            
            # 3. Query Probe with FULL 6D Pose (NO MORE HACKS!)
            if hasattr(env, 'get_interactable_poses_from_position'):
                valid_poses = env.get_interactable_poses_from_position(
                    x=guessed_x, 
                    y=guessed_y, 
                    z=guessed_z,
                    rotx=guessed_rotx,
                    roty=guessed_roty,
                    rotz=guessed_rotz
                )
            else:
                return False, "Env missing 'get_interactable_poses_from_position'"
            
            if not valid_poses:
                print(f"  ❌ No valid interaction poses found for target at 6D pose")
                return False, gather_failure_state_at_anum(plan, a_num)
            
            print(f"\n[INTERACT POSE SELECTION] Found {len(valid_poses)} valid interaction poses")
            
            # 4. Select Best Pose: Closest REACHABLE pose to the TARGET OBJECT
            best_pose = None
            best_distance_to_object = float('inf')
            reachable_count = 0
            
            for pose in valid_poses:
                pose_loc = np.array([pose['x'], pose['z']])
                snapped_pose = snap_to_grid(pose_loc)
                
                test_path = pathfinder.find_path(
                    start_world=(float(start_pos[0]), float(start_pos[1])),
                    goal_world=(float(snapped_pose[0]), float(snapped_pose[1]))
                )
                
                if test_path is not None and len(test_path) > 0:
                    reachable_count += 1
                    dist_to_object = np.linalg.norm(pose_loc - target_obj_loc)
                    
                    if dist_to_object < best_distance_to_object:
                        best_distance_to_object = dist_to_object
                        best_pose = pose
            
            if best_pose is None:
                print(f"  ❌ No reachable interaction poses found (checked {len(valid_poses)} poses)")
                return False, gather_failure_state_at_anum(plan, a_num)
            
            print(f"  ✓ Selected pose: ({best_pose['x']:.2f}, {best_pose['z']:.2f}) "
                  f"[{reachable_count}/{len(valid_poses)} reachable, {best_distance_to_object:.2f}m from object]")
            print(f"  ✓ Pose details: rot={best_pose['rotation']}°, "
                  f"horizon={best_pose.get('horizon', 30.0)}°, "
                  f"standing={best_pose.get('standing', True)}")
            
            # 5. Set Goal & Robot Target State
            goal_pos = snap_to_grid(np.array([best_pose['x'], best_pose['z']]))
            
            if not hasattr(plan.params['rob'], 'target_rotations'):
                plan.params['rob'].target_rotations = {}
            plan.params['rob'].target_rotations[a_num] = best_pose['rotation']

            if not hasattr(plan.params['rob'], 'target_horizons'):
                plan.params['rob'].target_horizons = {}
            plan.params['rob'].target_horizons[a_num] = best_pose.get('horizon', 30.0)

            if not hasattr(plan.params['rob'], 'target_standing'):
                plan.params['rob'].target_standing = {}
            plan.params['rob'].target_standing[a_num] = best_pose.get('standing', True)

        # CASE 3: NAVIGATE TO ROOM
        elif op_name == 'navigate_to_other_room':
            if len(op.params) > 3 and op.params[3]._type == "Door":
                target_door = op.params[3]
            
            room_center = plan.actions[a_num].params[2].value[:, 0]
            snapped_center = snap_to_grid(room_center)
            
            gz = int((snapped_center[1] - env.grid_origin[1]) / env.grid_size)
            gx = int((snapped_center[0] - env.grid_origin[0]) / env.grid_size)
            
            if pathfinder.is_valid_grid_point(gz, gx):
                goal_pos = snapped_center
            else:
                # BFS for nearest free cell
                queue = deque([(gz, gx)])
                visited = {(gz, gx)}
                found_safe = False
                while queue:
                    curr_z, curr_x = queue.popleft()
                    if pathfinder.is_valid_grid_point(curr_z, curr_x):
                        safe_x = env.grid_origin[0] + curr_x * env.grid_size
                        safe_z = env.grid_origin[1] + curr_z * env.grid_size
                        goal_pos = np.array([safe_x, safe_z])
                        found_safe = True
                        break
                    
                    for dz, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                        nz, nx = curr_z + dz, curr_x + dx
                        if 0 <= nz < env.occupancy_grid.shape[0] and 0 <= nx < env.occupancy_grid.shape[1]:
                            if (nz, nx) not in visited:
                                visited.add((nz, nx))
                                queue.append((nz, nx))
                
                if not found_safe:
                    return False, "Could not find safe standing spot in target room"

        else:
            return False, gather_failure_state_at_anum(plan, a_num)

        # EXECUTE PATHFINDING
        print(f"\n[PATHFINDING] Planning path from {start_pos} to {goal_pos}")
        
        grid_path = pathfinder.find_path(
            start_world=(float(start_pos[0]), float(start_pos[1])),
            goal_world=(float(goal_pos[0]), float(goal_pos[1]))
        )
        
        if not grid_path:
            print("  ❌ Pathfinding Failed.")
            return False, gather_failure_state_at_anum(plan, a_num)
        
        total_distance = sum(
            np.linalg.norm(np.array(grid_path[i+1]) - np.array(grid_path[i]))
            for i in range(len(grid_path) - 1)
        )
        print(f"  ✓ Path found: {len(grid_path)} waypoints, {total_distance:.2f}m total distance")

        # VISUALIZATION WITH 6D BELIEF PARTICLES
        try:
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches
            import os

            fig, ax = plt.subplots(1, 1, figsize=(16, 12))
            
            Z, X = env.occupancy_grid.shape
            x_min, z_min = env.grid_origin
            x_max = x_min + X * env.grid_size
            z_max = z_min + Z * env.grid_size
            
            # LAYER 1: OCCUPANCY GRID
            ax.imshow(1 - env.occupancy_grid, origin='lower', cmap='gray',
                    extent=[x_min, x_max, z_min, z_max],
                    alpha=0.5, interpolation='nearest', aspect='equal')
            
            # LAYER 2: BELIEF PARTICLES (6D -> extract x,z for 2D plot)
            if hasattr(env, 'belief_dict') and 'rob' in env.belief_dict:
                belief_particles = env.belief_dict['rob']  # Shape: (N, 6)
                if len(belief_particles) > 0:
                    # Extract x and z (columns 0 and 2, skip y at column 1)
                    particles_x = belief_particles[:, 0]
                    particles_z = belief_particles[:, 2]
                    ax.scatter(particles_x, particles_z, c='purple', s=5, 
                             alpha=0.3, label='Belief Particles (6D)', zorder=5)
            
            # LAYER 3: ROOMS
            for p_name, p in plan.params.items():
                if p._type == "Room":
                    rm_min = p.low_bound[:, 0]
                    rm_max = p.high_bound[:, 0]
                    width = rm_max[0] - rm_min[0]
                    height = rm_max[1] - rm_min[1]
                    rect = patches.Rectangle((rm_min[0], rm_min[1]), width, height,
                                            linewidth=1.5, edgecolor='cyan', 
                                            facecolor='none', linestyle=':')
                    ax.add_patch(rect)
            
            # LAYER 4: DOORS
            for p_name, p in plan.params.items():
                if p._type == "Door":
                    d_min = p.low_bound[:, 0]
                    d_max = p.high_bound[:, 0]
                    d_center = (d_min + d_max) / 2.0
                    
                    if target_door and p.name == target_door.name:
                        ax.scatter(d_center[0], d_center[1], c='gold', s=300, 
                                marker='D', label='Target Door', 
                                edgecolors='black', linewidths=2, zorder=8)
                    else:
                        ax.scatter(d_center[0], d_center[1], c='orange', s=150, 
                                marker='D', alpha=0.7, zorder=7)
            
            # LAYER 5: PATH
            path_x = [wp[0] for wp in grid_path]
            path_z = [wp[1] for wp in grid_path]
            ax.plot(path_x, path_z, 'r-', linewidth=3, label='BFS Path', zorder=9, alpha=0.8)
            ax.scatter(path_x, path_z, c='red', s=50, zorder=10, alpha=0.6)
            
            # LAYER 6: KEY LOCATIONS
            ax.scatter(start_pos[0], start_pos[1], c='green', s=250, 
                    marker='o', label='Start', edgecolors='black', 
                    linewidths=2, zorder=11)
            ax.scatter(goal_pos[0], goal_pos[1], c='blue', s=300, 
                    marker='*', label='Goal', edgecolors='black', 
                    linewidths=2, zorder=11)
            
            # LAYER 7: TARGET OBJECT (if applicable)
            if target_obj_loc is not None:
                ax.scatter(target_obj_loc[0], target_obj_loc[1], c='red', s=200, 
                        marker='X', label='Target (Belief Mean)', 
                        edgecolors='black', linewidths=2, zorder=12)
                ax.plot([goal_pos[0], target_obj_loc[0]], 
                    [goal_pos[1], target_obj_loc[1]], 
                    'r:', linewidth=2, alpha=0.5, zorder=8)
            
            ax.set_xlabel('X (meters)', fontsize=13, fontweight='bold')
            ax.set_ylabel('Z (meters)', fontsize=13, fontweight='bold')
            ax.set_title(f'Action {a_num}: {op_name}\n'
                        f'Path: {len(grid_path)} waypoints, {total_distance:.2f}m\n'
                        f'Start: {start_pos} | Goal: {goal_pos}',
                        fontsize=14, fontweight='bold')
            ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3, linestyle=':', linewidth=0.5)
            
            plt.tight_layout()
            save_path = f'experiment_logs/detailed_viz_action_{a_num}.png'
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  [VIS] ✓ Saved visualization to {save_path}")

        except ImportError:
            print("  [VIS] Matplotlib not available, skipping visualization")
        except Exception as e:
            print(f"  [VIS] Warning: Visualization failed: {e}")

        # UPDATE PLAN & VALIDATE
        plan.params['rob'].pose[:, ts_start] = start_pos
        plan.params['rob'].pose[:, ts_end] = np.array(grid_path[-1])
        
        if not hasattr(plan.params['rob'], 'grid_paths'):
            plan.params['rob'].grid_paths = {}
        plan.params['rob'].grid_paths[a_num] = grid_path

        # Predicate Check
        failed_preds = op.get_failed_preds(active_ts=(ts_end, ts_end), priority=4)
        failed_preds = [p for p in failed_preds if p[1].get_type() != 'IsMP']
        
        if failed_preds:
            print(f"\n[VALIDATION] ❌ Predicate failures at end:")
            for neg, pred, t in failed_preds:
                print(f"  - {pred.get_type()} (negated={neg}, ts={t})")
            return False, gather_failure_state_at_anum(plan, a_num)

        print("="*80)
        print(f"[REFINE_OP] ✓ Refinement SUCCESSFUL")
        print("="*80 + "\n")
        return True, "Success"

    def env_step(self, env, plan, a_num):
        """
        Generates the NEXT state (ProcthorEnv) after applying action effects.
        NOW HANDLES 6D BELIEFS AND OBSERVATIONS.
        """
        x0 = env.state.copy()
        
        wrapper_ref = getattr(env, 'wrapper', None)
        if wrapper_ref is None:
            print("[ENV_STEP] ⚠️ Warning: Current env has no wrapper!")

        # 1. Create temporary sim_env
        from opentamp.minimal_tamp.env import ProcthorEnv
        sim_env = ProcthorEnv(
            metadata=env.metadata,
            x0=x0,
            belief_dict=env.belief_dict,
            trajectory=env.trajectory,
            model_save_path=env.model_save_path,
            acts=env.acts,
            config=env.config,
            model_locks=env.model_locks,
            occupancy_grid=env.occupancy_grid,
            grid_origin=env.grid_origin,
            grid_size=env.grid_size,
            controller=env.controller,
            rot_step_deg=env.rot_step_deg,
            fully_observed=env.fully_observed,
            wrapper=wrapper_ref
        )
        
        if env.config and 'custom_rollout_logic_cls' in env.config:
            custom_rollout_logic = env.config['custom_rollout_logic_cls']()
        else:
            from opentamp.minimal_tamp.custom_rollout_logic import ProcthorCustomRolloutLogic
            custom_rollout_logic = ProcthorCustomRolloutLogic()

        new_obs_hist = []
        obs = sim_env.reset_to_state(x0)
        
        ts_start = plan.actions[a_num].active_timesteps[0]
        ts_end = plan.actions[a_num].active_timesteps[1]

        past_task_param = (custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, ts_start-1) 
                        if ts_start > 0 else np.array([0.0, 0.0]))
        past_task_param = np.array(past_task_param, dtype=np.float32).flatten()
        if len(past_task_param) != 2: past_task_param = np.array([0.0, 0.0], dtype=np.float32)

        # 2. Simulate Action Execution
        for t in range(ts_start, ts_end):
            past_acts_list_idx_onehot = np.zeros(len(env.acts))
            if plan.actions[a_num].name in env.acts:
                past_acts_list_idx_onehot[env.acts.index(plan.actions[a_num].name)] = 1
            
            obs_flat = np.array(obs).flatten()
            past_task_param_flat = np.array(past_task_param).flatten()
            new_obs_hist.append(np.concatenate([obs_flat, past_acts_list_idx_onehot, past_task_param_flat]))
            
            act = custom_rollout_logic.get_action_from_plan_act_at_t(plan, a_num, t)
            obs, _, _, _, _ = sim_env.step(act)
            
            past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, t)
            past_task_param = np.array(past_task_param, dtype=np.float32).flatten()
            if len(past_task_param) != 2: past_task_param = np.array([0.0, 0.0], dtype=np.float32)
        
        # 3. Update State to Planned End Position
        x0[:2] = plan.params['rob'].pose[:, ts_end]
        
        # Sync controller
        if env.controller is not None:
            agent_meta = env.controller.last_event.metadata["agent"]
            env.controller.step(
                action="TeleportFull",
                position={"x": float(x0[0]), "y": agent_meta["position"]["y"], "z": float(x0[1])},
                rotation=agent_meta["rotation"],
                standing=agent_meta.get("standing", True),
                horizon=0
            )
        
        # 4. Update Visitation Grid
        if len(x0) >= 26:  # Updated from 22 to 26
            for t in range(ts_start, ts_end):
                rob_pose_t = plan.params['rob'].pose[:, t]
                for i in range(4):
                    for j in range(4):
                        cell_center = np.array([i, j]) * 2.0 + np.array([1., 1.])
                        if np.linalg.norm(cell_center - rob_pose_t, ord=np.inf) < 1.0:
                            x0[10 + i * 4 + j] = 1.0  # Updated from index 6 to 10
        
        # 5. Compute Observation & Update Belief (6D!)
        pose = plan.params['rob'].pose[:, ts_end]
        # Pass full 6D target pose to compute_obs
        obs = env.compute_obs(x0[2:8], pose)  # Changed from x0[2:4] to x0[2:8]
        belief_dict = env.filter_belief_dict_from_obs(plan, ts_end, obs)
        
        # Sync Plan Parameter 'ml_targ' to new belief mean (FULL 6D!)
        if 'rob' in belief_dict and len(belief_dict['rob']) > 0:
            # belief_dict['rob'] is now (N, 6) - compute mean of all 6 dimensions
            belief_mean_6d = np.mean(belief_dict['rob'], axis=0)  # Shape: (6,)
            plan.params['ml_targ'].value[:, 0] = belief_mean_6d  # Update all 6 components
        
        # 6. Create & Return New Planning Environment
        new_env = ProcthorEnv(
            metadata=env.metadata,
            x0=x0,
            belief_dict=belief_dict,
            trajectory=env.trajectory,
            model_save_path=env.model_save_path,
            acts=env.acts,
            config=env.config,
            model_locks=env.model_locks,
            occupancy_grid=env.occupancy_grid,
            grid_origin=env.grid_origin,
            grid_size=env.grid_size,
            controller=env.controller,
            rot_step_deg=env.rot_step_deg,
            fully_observed=env.fully_observed,
            wrapper=wrapper_ref
        )
        
        if hasattr(env, 'obs_hist'):
            new_env.obs_hist = copy.deepcopy(env.obs_hist) + new_obs_hist
        
        return new_env