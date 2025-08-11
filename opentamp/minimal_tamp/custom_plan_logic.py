from opentamp.minimal_tamp.common_utils import gather_failure_state_at_anum, gather_custom_fail_state_at_anum
from opentamp.pma.custom_solvers.toy_solver import ToySolver
from opentamp.minimal_tamp.env import NavEnv
from opentamp.minimal_tamp.main import load_all_policy_normalizations
import numpy as np
import copy
import torch
import os
import threading
from opentamp.minimal_tamp.rollout import retime_trajectory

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
    
    def env_step(self, env, plan, a_num):
        """
        Updates the environment after executing an action.
        
        This method simulates the execution of an action in the planning context
        and returns an updated environment reflecting the new state.
        
        Args:
            env: The planning context environment
            plan: The Plan object containing the executed action
            a_num: The index of the executed action in the plan
            
        Returns:
            The updated planning context environment
        """
        raise NotImplementedError("Subclasses must implement this method")

class SimpleNavCustomPlanLogic(AbstractCustomPlanLogic):
    def __init__(self):
        super().__init__()
        self.i = 1

    def refine_op(self, plan, env, a_num):
        op = plan.actions[a_num]
        ts = op.active_timesteps
        ll_solver = ToySolver()

        # ensure current context is loaded for env objects
        for pred in op.preds:
            pred['pred'].env = env

        if not env.trajectory:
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
            
            # if self.should_propose_same_room(current_room, env.belief_dict['rob']):
            # Filter particles in the same room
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

            # else:
            #     # Find the room with more than 10% of remaining particles whose center is closest to robot
            #     total_particles = len(env.belief_dict['rob'])
            #     min_particles = total_particles * 0.1
            #     robot_pos_2d = np.array([robot_x, robot_y])
                
            #     # Check each of the 3 other rooms
            #     room_candidates = []
            #     for room_id in [1, 2, 3, 4]:
            #         if room_id == current_room:
            #             continue
                    
            #         if room_id == 1:
            #             room_mask = (env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] < 8)
            #         elif room_id == 2:
            #             room_mask = (env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] < 8)
            #         elif room_id == 3:
            #             room_mask = (env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] >= 8)
            #         else:  # room_id == 4
            #             room_mask = (env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] >= 8)
                    
            #         room_particles_candidate = env.belief_dict['rob'][room_mask]
                    
            #         if len(room_particles_candidate) >= min_particles:
            #             room_center = np.mean(room_particles_candidate, axis=0)
            #             distance_to_robot = np.linalg.norm(room_center - robot_pos_2d)
            #             room_candidates.append((distance_to_robot, room_particles_candidate))
                
            #     # Select the room with center closest to robot
            #     if room_candidates:
            #         room_candidates.sort(key=lambda x: x[0])
            #         room_particles = room_candidates[0][1]
            #     else:
            #         # Fallback: use all particles not in current room
            #         if current_room == 1:
            #             room_particles = env.belief_dict['rob'][
            #                 ~((env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] < 8))
            #             ]
            #         elif current_room == 2:
            #             room_particles = env.belief_dict['rob'][
            #                 ~((env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] < 8))
            #             ]
            #         elif current_room == 3:
            #             room_particles = env.belief_dict['rob'][
            #                 ~((env.belief_dict['rob'][:, 0] >= 8) & (env.belief_dict['rob'][:, 1] >= 8))
            #             ]
            #         else:  # current_room == 4
            #             room_particles = env.belief_dict['rob'][
            #                 ~((env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] >= 8))
            #             ]
            
            robot_pos = env.state[:2]  # Current robot position
            
            # Find the nearest particle with more than 100 samples within radius 2
            # Calculate density for all particles
            particle_densities = []
            density_threshold = 1.0
            
            for i, particle in enumerate(room_particles):
                # Calculate density by counting nearby particles within radius 2
                distances = np.linalg.norm(room_particles - particle, axis=1)
                nearby_count = np.sum(distances < density_threshold)
                particle_densities.append((nearby_count, i, particle))
            
            # Sort by density (descending) and take top 10
            particle_densities.sort(key=lambda x: x[0], reverse=True)
            top_10_densest = particle_densities[:2500]
            
            # Set ml_targ to closest among top 10 densest particles to current robot pose
            if len(top_10_densest) > 0:
                closest_particle = None
                min_distance = float('inf')
                
                for density, idx, particle in top_10_densest:
                    distance_to_robot = np.linalg.norm(particle - robot_pos)
                    if distance_to_robot < min_distance:
                        min_distance = distance_to_robot
                        closest_particle = particle
                
                plan.params['ml_targ'].value[:, 0] = closest_particle
            else:
                plan.params['ml_targ'].value[:, 0] = robot_pos

        plan.state_inds = env.get_state_inds() # to populate the solver

        init_traj = []
        if env.trajectory:
            # Load all normalization stats for all policies
            norm_means, norm_stds = load_all_policy_normalizations(env.model_save_path)
            
            loaded_models = {}

            # Load all required models
            if env.config.get('separate_hl_param', False):
                act_names = env.acts + ['hl'] + ['hl_param_' + act for act in env.acts]
            else:
                act_names = env.acts + ['hl', 'hl_param']

            for pol_name in act_names:
                lock = env.model_locks[pol_name] if env.model_locks else threading.Lock()
                with lock:
                    loaded_models[pol_name] = copy.deepcopy(env.config['model_dict'][pol_name]) # copy the original model 
                    loaded_models[pol_name].load_state_dict(torch.load(os.path.join(env.model_save_path, f"{pol_name}_model.pt"), map_location=env.device))
                    loaded_models[pol_name].to(env.device)
                    loaded_models[pol_name].eval()  # Set to evaluation mode

            curr_state = env.state.copy()
            tmp_sim = env.config['sim_cls']()
            tmp_sim.reset()
            custom_rollout_logic = env.config['custom_rollout_logic_cls']()

            init_traj.extend([np.zeros(tmp_sim.get_state().shape)]*ts[0]) # just fed to the solver for data, see below for history construction
            init_traj.append(curr_state)
            past_action = np.array([0.0, 0.0])
            past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, plan.actions[a_num].active_timesteps[0]-1) if plan.actions[a_num].active_timesteps[0] > 0 else np.array([0.0, 0.0])
            
            obs = tmp_sim.reset_to_state(env.trajectory[0])
            pol_observed_hist = [np.concatenate([obs, np.array([0.0, 0.0, 0.0])])]
            for a in range(a_num):
                retimed_actions, retimed_task_params = retime_trajectory(plan, custom_rollout_logic, a)
                past_action = np.array([0.0, 0.0])
                past_task_param = np.array([0.0, 0.0])
                for idx, act in enumerate(retimed_actions):
                    obs, _, _, _, _ = tmp_sim.step(act)
                    init_traj.append(tmp_sim.get_state())
                    past_action = act
                    past_task_param = retimed_task_params[idx]
                    past_acts_list_idx_onehot = np.zeros(len(env.acts))
                    past_acts_list_idx_onehot[env.acts.index(plan.actions[a].name)] = 1
                    pol_observed_hist.append(np.concatenate([obs, past_acts_list_idx_onehot]))

            # Create concatenated observation with proper normalization
            concat_vec = np.stack(pol_observed_hist).copy()
            hl_param_policy_name = 'hl_param_' + op.name
            
            # Apply normalization if available
            if hl_param_policy_name in norm_means and hl_param_policy_name in norm_stds:
                hl_param_input = (concat_vec - norm_means[hl_param_policy_name]) / (norm_stds[hl_param_policy_name] + 1e-8)
            else:
                hl_param_input = concat_vec
                
            hl_param_tensor = torch.FloatTensor(hl_param_input).unsqueeze(0).to(env.device)

            initial_pose = init_traj[-1][:2]
            
            with torch.no_grad():
                hl_init_pred = loaded_models[hl_param_policy_name](hl_param_tensor).squeeze().detach().cpu().numpy()
            predicted_pose = hl_init_pred

            for i in range(op.active_timesteps[0], op.active_timesteps[1]):
                with torch.no_grad():
                    hl_pred = predicted_pose
                    
                    # Create low-level observation with proper normalization
                    ll_obs = custom_rollout_logic.postproc_obs(np.concatenate([obs, past_acts_list_idx_onehot]), hl_pred, op.name)
                    
                    # Apply normalization for low-level policy
                    ll_policy_name = op.name
                    if ll_policy_name in norm_means and ll_policy_name in norm_stds:
                        ll_obs_norm = (ll_obs - norm_means[ll_policy_name]) / (norm_stds[ll_policy_name] + 1e-8)
                    else:
                        ll_obs_norm = ll_obs
                    
                    ll_obs_tensor = torch.FloatTensor(ll_obs_norm).unsqueeze(0).to(env.device)
                    act = loaded_models[op.name](ll_obs_tensor).squeeze().detach().cpu().numpy()
                    
                    obs, _, _, _, _ = tmp_sim.step(act)
                    predicted_pose -= act
                    init_traj.append(tmp_sim.get_state())
                    past_action = act
                    past_acts_list_idx_onehot = np.zeros(len(env.acts))
                    past_acts_list_idx_onehot[env.acts.index(op.name)] = 1

                    # Add the latest observation to hl_param_tensor for next iteration
                    pol_observed_hist.append(np.concatenate([obs, past_acts_list_idx_onehot]))
                    concat_vec = np.stack(pol_observed_hist).copy()
                    
                    # Apply normalization if available
                    if hl_param_policy_name in norm_means and hl_param_policy_name in norm_stds:
                        hl_param_input = (concat_vec - norm_means[hl_param_policy_name]) / (norm_stds[hl_param_policy_name] + 1e-8)
                    else:
                        hl_param_input = concat_vec
                        
                    hl_param_tensor = torch.FloatTensor(hl_param_input).unsqueeze(0).to(env.device)
            print('Doing guidance!')

            init_traj = np.array(init_traj)

            # selects nearest particle with sufficient density as ml-targ
            particles = env.belief_dict['rob']
            robot_pos = hl_init_pred + initial_pose
            
            # Find top 10 densest particles
            densities = []
            for i, particle in enumerate(particles):
                distances = np.linalg.norm(particles - particle, axis=1)
                nearby_count = np.sum(distances < 2.0)
                densities.append((nearby_count, i, particle))
            
            # Sort by density and take top 10
            top_1000_densest = sorted(densities, key=lambda x: x[0], reverse=True)[:1000]
            
            if top_1000_densest:
                # Among top 10 densest particles, select the nearest to robot position
                min_distance = float('inf')
                closest_particle = None
                
                for density, idx, particle in top_1000_densest:
                    distance_to_robot = np.linalg.norm(particle - robot_pos)
                    if distance_to_robot < min_distance:
                        min_distance = distance_to_robot
                        closest_particle = particle
                
                plan.params['ml_targ'].value[:, 0] = closest_particle[:2]
            else:
                # Fallback: select nearest particle regardless of density
                plan.params['ml_targ'].value[:, 0] = particles[np.argmin(np.linalg.norm(particles - robot_pos, axis=1)), :2]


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
            if not self.should_propose_same_room(current_room, env.belief_dict['rob']):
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
            samples_in_room1 = np.sum((beliefs[:, 0] < 8) & (beliefs[:, 1] < 8))
            return (samples_in_room1 / len(beliefs)) >= 0.1
        elif curr_room == 2:
            # Check if 10% of belief samples are in room 2 (x >= 8 and y < 8)
            samples_in_room2 = np.sum((beliefs[:, 0] >= 8) & (beliefs[:, 1] < 8))
            return (samples_in_room2 / len(beliefs)) >= 0.1
        elif curr_room == 3:
            # Check if 10% of belief samples are in room 3 (x >= 8 and y >= 8)
            samples_in_room3 = np.sum((beliefs[:, 0] >= 8) & (beliefs[:, 1] >= 8))
            return (samples_in_room3 / len(beliefs)) >= 0.1
        else:  # curr_room == 4
            # Check if 10% of belief samples are in room 4 (x < 8 and y >= 8)
            samples_in_room4 = np.sum((beliefs[:, 0] < 8) & (beliefs[:, 1] >= 8))
            return (samples_in_room4 / len(beliefs)) >= 0.1
    
    def env_step(self, env, plan, a_num):
        # get state, roll out, then create new plan object and reset_to_state(x0)
        x0 = env.state.copy()

        sim_cls = env.config['sim_cls']()
        custom_rollout_logic = env.config['custom_rollout_logic_cls']()
        new_obs_hist = []
        obs = sim_cls.reset_to_state(x0)

        past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, plan.actions[a_num].active_timesteps[0]-1) if plan.actions[a_num].active_timesteps[0] > 0 else np.array([0.0, 0.0])
        past_action = np.array([0.0, 0.0])

        for t in range(plan.actions[a_num].active_timesteps[0], plan.actions[a_num].active_timesteps[1]):
            past_acts_list_idx_onehot = np.zeros(len(env.acts))
            past_acts_list_idx_onehot[env.acts.index(plan.actions[a_num].name)] = 1
            new_obs_hist.append(np.concatenate([obs, past_acts_list_idx_onehot]))
            act = custom_rollout_logic.get_action_from_plan_act_at_t(plan, a_num, t)
            obs, _, _, _, _ = sim_cls.step(act)
            past_action = act
            past_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, a_num, t)

        for _ in range(2):
            new_obs, _, _, _, _ = sim_cls.step(np.array([0.0, 0.0]))
            past_acts_list_idx_onehot = np.zeros(len(env.acts))
            past_acts_list_idx_onehot[env.acts.index(plan.actions[a_num].name)] = 1
            new_obs_hist.append(np.concatenate([new_obs, past_acts_list_idx_onehot]))
            past_action = np.array([0.0, 0.0])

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

        new_env = NavEnv(x0, belief_dict=belief_dict, trajectory=env.trajectory, model_save_path=env.model_save_path, acts=env.acts, config=env.config, model_locks=env.model_locks, device=env.device, obs_hist=copy.deepcopy(env.obs_hist) + new_obs_hist)
        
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
                room_mask = (env.belief_dict['rob'][:, 0] < 8) & (env.belief_dict['rob'][:, 1] < 8)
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
    
class SimpleNavCustomPlanLogicTwoRoom(SimpleNavCustomPlanLogic):
    def __init__(self):
        super().__init__()
        self.i = 1

    def should_propose_same_room(self, curr_room, beliefs):
        if curr_room == 1:
            # Check if belief samples are in room 1 (x < 8, y < 8)
            samples_in_room1 = np.sum((beliefs[:, 0] < 8) & (beliefs[:, 1] < 8))
            return (samples_in_room1 / len(beliefs)) >= 0.1
        elif curr_room == 2:
            # Check if belief samples are in room 2 (x >= 8, y < 8)
            samples_in_room2 = np.sum((beliefs[:, 0] >= 8) & (beliefs[:, 1] < 8))
            return (samples_in_room2 / len(beliefs)) >= 0.1
        elif curr_room == 3:
            # Check if belief samples are in room 3 (x >= 8, y >= 8)
            samples_in_room3 = np.sum((beliefs[:, 0] >= 8) & (beliefs[:, 1] >= 8))
            return (samples_in_room3 / len(beliefs)) >= 0.1
        else:  # curr_room == 4
            # Check if belief samples are in room 4 (x < 8, y >= 8)
            samples_in_room4 = np.sum((beliefs[:, 0] < 8) & (beliefs[:, 1] >= 8))
            return (samples_in_room4 / len(beliefs)) >= 0.1
        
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
            if a_num == 0:
                plan.params['vantage'].value[:, 0] = plan.params['rob'].pose[:,0]
            else:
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
