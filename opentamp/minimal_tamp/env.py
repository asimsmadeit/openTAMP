import numpy as np
from scipy.stats import multivariate_normal
from collections import OrderedDict

class PlanningEnv():
    def __init__(self, x0=None):
        self.state = x0
        self.plan_attrs = self.get_plan_attrs()

    def get_plan_attrs(self):
        return {}
    
    def get_state_inds(self):
        return {}

class LangEnv(PlanningEnv):
    def __init__(self, lang_vars):
        self.lang_vars = lang_vars
        super(LangEnv, self).__init__()

    def get_init_state(self):
        return {lang_var: [''] for lang_var in self.lang_vars}

class SampleLangEnv(LangEnv):
    def __init__(self):
        super(SampleLangEnv, self).__init__(['rob'])

class ParticleFilterEnv(PlanningEnv):
    def __init__(self, x0, belief_dict=None, batched=False):
        self.belief_dict = belief_dict # NOTE: must be OrderedDict of str -> np.ndarray (num_samples x state_dim)
        self.batched = batched
        super(ParticleFilterEnv, self).__init__(x0)

    def compute_per_particle_likelihood(self, abstract_particle, obs):
        raise NotImplementedError("Must be implemented in subclass")
    
    def compute_likelihood(self, abstract_particles, obs):
        raise NotImplementedError("Must be implemented in subclass")

    def assemble_abstract_particles(self):
        """
        Assembles all particle values from the belief dictionary into a single numpy array.
        
        Returns:
            numpy.ndarray: Concatenated array of all particles along the x-axis
        """
        if not self.belief_dict:
            return np.array([])
        
        # Get all values from the belief dictionary
        particle_arrays = list(self.belief_dict.values())
        
        # Check if there are any values to concatenate
        if not particle_arrays:
            return np.array([])
        
        # Concatenate all arrays along the x-axis (axis=1)
        return np.hstack(particle_arrays)

    def filter_belief_dict_from_obs(self, plan, plan_ts, obs):
        abstract_particles = self.assemble_abstract_particles()
        # Add i.i.d. Gaussian noise with variance 0.02
        if self.batched:
            weights = self.compute_likelihood(abstract_particles, plan, obs)
        else:
            weights = np.array([self.compute_per_particle_likelihood(abstract_particle, plan, plan_ts, obs) for abstract_particle in abstract_particles])

        # normalize the likelihoods into probabilities
        if weights.sum() > 0:
            weights /= weights.sum()

        # Sample indices based on weights
        try:
            indices = np.random.choice(len(abstract_particles), size=len(abstract_particles), p=weights)
        except:
            breakpoint()
        # Reconstruct particles array using sampled indices
        particles = abstract_particles[indices]
        noise = np.random.normal(0, np.sqrt(0.001), particles.shape)
        particles = particles + noise
 
        curr_idx = 0
        new_dict = {}
        for belief_var in self.belief_dict:
            new_dict[belief_var] = particles[curr_idx:curr_idx + self.belief_dict[belief_var].shape[0]]
            curr_idx += self.belief_dict[belief_var].shape[0]

        return new_dict
    
class SampleBeliefEnv(ParticleFilterEnv):
    def compute_per_particle_likelihood(self, abstract_particle, plan, plan_ts, obs):
        # if seen, return likelihood under Gaussian at observed location, otherwise, 
        curr_loc = plan.params['rob'].pose[:, plan_ts]
        if np.linalg.norm(np.array([-10., -10.]) - obs) < 0.1:
            # unseen
            if np.linalg.norm(abstract_particle - curr_loc) < 2.0:
                return 0.0 # unseen and close
            else:
                return 1.0 # unseen and far
        else:
            # seen
            v = 0.001  # variance
            # Using numpy's multivariate_normal.pdf function to compute likelihood
            cov_matrix = np.eye(2) * v  # 2x2 covariance matrix with v on diagonal
            likelihood = multivariate_normal.pdf(abstract_particle, mean=obs, cov=cov_matrix)
            return likelihood
    

class NavEnv(ParticleFilterEnv):
    def __init__(self, x0=None, belief_dict=None, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None, device=None, obs_hist=[]):
        self.trajectory = trajectory
        self.model_save_path = model_save_path
        self.acts = acts
        self.config = config
        self.model_locks = model_locks
        self.device = device
        self.obs_hist = obs_hist
        super(NavEnv, self).__init__(x0, belief_dict=belief_dict, batched=False)

    def get_plan_attrs(self):
        return {
            ('rob', 'pose'): self.state[:2],
            ('ml_targ', 'value'): self.state[2:4]
        }

    def get_state_inds(self):
        return {
            ('rob', 'pose'): np.arange(2),
            ('ml_targ', 'value'): np.arange(2,4)
        }
    
    def compute_per_particle_likelihood(self, abstract_particle, plan, plan_ts, obs):
        curr_loc = plan.params['rob'].pose[:, plan_ts]
        if np.linalg.norm(np.array([-10., -10.]) - obs) < 0.1:
            # unseen
            if np.linalg.norm(abstract_particle - curr_loc) < 2.0:
                return 0.0 # unseen and close
            else:
                return 1.0 # unseen and far
        else:
            # seen
            v = 0.001  # variance
            # Using numpy's multivariate_normal.pdf function to compute likelihood
            cov_matrix = np.eye(2) * v  # 2x2 covariance matrix with v on diagonal
            likelihood = multivariate_normal.pdf(abstract_particle, mean=obs, cov=cov_matrix)
            return likelihood
        
    def populate_problem_file(self, problem_file, env):
        for obj in problem_file['init_objs']:
            for attr, _ in obj.items():
                if (obj['name'], attr) in self.plan_attrs:
                    obj[attr] = self.plan_attrs[(obj['name'], attr)]

        # NOTE: this is modifying problem file init facts
        # room = ''
    # if env_plan_attrs[('rob', 'pose')][0] < 8.0:
    #     room = 'room1'
    # else:
    #     room = 'room2'

    # problem_file['init_preds'].extend(
    #     [
    #         {'type': 'RobotInRoom', 'args': ['rob', room]}, 
    #         {'type': 'TargetInRoom', 'args': ['ml_targ', room]}, 
    #         {'type': 'VantageInRoom', 'args': ['vantage', room]}
    #     ]


class NavEnvTworoom(ParticleFilterEnv):
    def __init__(self, x0=None, belief_dict=None, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None, device=None, obs_hist=[]):
        self.trajectory = trajectory
        self.model_save_path = model_save_path
        self.acts = acts
        self.config = config
        self.model_locks = model_locks
        self.device = device
        self.obs_hist = obs_hist
        super(NavEnvTworoom, self).__init__(x0, belief_dict=belief_dict, batched=False)

    def get_plan_attrs(self):
        return {
            ('rob', 'pose'): self.state[:2],
            ('ml_targ', 'value'): self.state[2:4],
            ('start', 'value'): self.state[4:6]
        }

    def get_state_inds(self):
        return {
            ('rob', 'pose'): np.arange(2),
            ('ml_targ', 'value'): np.arange(2,4),
            ('start', 'value'): np.arange(4,6)
        }
    
    def compute_per_particle_likelihood(self, abstract_particle, plan, plan_ts, obs):
        curr_loc = plan.params['rob'].pose[:, plan_ts]
        if np.linalg.norm(np.array([-10., -10.]) - obs) < 0.1:
            # unseen
            if np.linalg.norm(abstract_particle - curr_loc) < 2.0:
                return 0.0 # unseen and close
            else:
                return 1.0 # unseen and far
        else:
            # seen
            v = 0.001  # variance
            # Using numpy's multivariate_normal.pdf function to compute likelihood
            cov_matrix = np.eye(2) * v  # 2x2 covariance matrix with v on diagonal
            likelihood = multivariate_normal.pdf(abstract_particle, mean=obs, cov=cov_matrix)
            return likelihood
        
    # duplicate for rob + ml_targ
    def compute_if_certain(self, rob_belief):
        # Subsample 100 particles for density computation
        sample_size = min(100, len(rob_belief))
        sample_indices = np.random.choice(len(rob_belief), size=sample_size, replace=False)
        rob_belief_sample = rob_belief[sample_indices]
        
        # Find the highest density point within ball of radius 0.5 
        highest_density = 0
        highest_density_position = np.mean(rob_belief, axis=0)  # fallback to mean
        
        for particle in rob_belief_sample:
            # Count particles within radius 0.5 of this particle
            distances = np.linalg.norm(rob_belief - particle, axis=1)
            density = np.sum(distances <= 0.5)
            
            if density > highest_density:
                highest_density = density
                highest_density_position = particle

        # Calculate the absolute deviation from the highest density position for each particle
        deviations = np.abs(rob_belief - highest_density_position)
        
        # Count particles that deviate by more than 0.1 in either coordinate
        exceeds_threshold = np.logical_or(
            deviations[:, 0] > 0.3,
            deviations[:, 1] > 0.3
        )
        
        # Calculate the portion of particles that exceed the threshold
        portion_deviating = np.sum(exceeds_threshold) / len(rob_belief)
        return portion_deviating < 0.05

    def compute_if_in_rooms(self, rob_belief):
        # Count particles where both x and y coordinates are above 0.0
        particles_above_zero = np.sum((rob_belief[:, 0] >= 0.0) & (rob_belief[:, 1] >= 0.0))
        
        # Calculate the portion of particles above 0.0
        portion_above_zero = particles_above_zero / len(rob_belief)
        return portion_above_zero >= 0.95

    def populate_problem_file(self, problem_file, env):
        for obj in problem_file['init_objs']:
            for attr, _ in obj.items():
                if (obj['name'], attr) in self.plan_attrs:
                    obj[attr] = self.plan_attrs[(obj['name'], attr)]

        # NOTE: this is modifying problem file init facts
        # room = ''
        if self.plan_attrs[('rob', 'pose')][0] < 8.0:
            room = 'room1'
        else:
            room = 'room2'

        # Check if there are sufficient particles in the robot's room to make a confident guess
        # about the target location, otherwise guess the other room
        rob_particles = self.belief_dict.get('rob', np.array([]))
        if len(rob_particles) > 0:
            if room == 'room1':
                # Count particles in room1 (x < 8.0)
                particles_in_same_room = np.sum(rob_particles[:, 0] < 8.0)
            else:
                # Count particles in room2 (x >= 8.0)
                particles_in_same_room = np.sum(rob_particles[:, 0] >= 8.0)
            
            # If less than 10% of particles are in the same room as robot, guess target is in other room
            if particles_in_same_room < 0.1 * len(rob_particles):
                if room == 'room1':
                    target_room = 'room2'
                    vantage_room = 'room2'
                else:
                    target_room = 'room1'
                    vantage_room = 'room1'
            else:
                # Sufficient particles in same room, guess target is in same room
                target_room = room
                vantage_room = room
        else:
            # No particles, default to same room
            target_room = room
            vantage_room = room

        problem_file['init_preds'].extend(
            [
                {'type': 'RobotInRoom', 'args': ['rob', room]}, 
                {'type': 'TargetInRoom', 'args': ['ml_targ', target_room]}, 
                {'type': 'VantageInRoom', 'args': ['vantage', vantage_room]}
            ]
        )

        if self.compute_if_certain(self.belief_dict.get('rob', np.array([]))):
            if self.compute_if_in_rooms(self.belief_dict.get('rob', np.array([]))):
                problem_file['init_preds'].extend(
                    [
                        {'type': 'CertainTargPosition', 'args': ['rob']},
                        {'type': 'CertainTargInRooms', 'args': ['rob']},
                    ]
                )
            else:
                problem_file['init_preds'].extend(
                    [
                        {'type': 'CertainTargPosition', 'args': ['rob']},
                        {'type': 'CertainTargNotInRooms', 'args': ['rob']},
                    ]
                )

    # def get_task_object_select(self, task):
    #     if task.name == 'navigate_to_found_target':
    #         return 0
    #     elif task.name == 'navigate_to_unfound_target':
    #         return 0
    #     elif task.name == 'navigate_to_other_room':
    #         if task.params[2].name == 'room1':
    #             return 0
    #         else:
    #             return 1
    #     else:
    #         return 0

class NavEnvFourroom(NavEnvTworoom):
    def populate_problem_file(self, problem_file, env):
        for obj in problem_file['init_objs']:
            for attr, _ in obj.items():
                if (obj['name'], attr) in self.plan_attrs:
                    obj[attr] = self.plan_attrs[(obj['name'], attr)]

        # Determine robot's room based on its pose
        rob_x, rob_y = self.plan_attrs[('rob', 'pose')][0], self.plan_attrs[('rob', 'pose')][1]
        if rob_x < 8.0 and rob_y < 8.0:
            rob_room = 'room1'
        elif rob_x >= 8.0 and rob_y < 8.0:
            rob_room = 'room2'
        elif rob_x >= 8.0 and rob_y >= 8.0:
            rob_room = 'room3'
        else:  # rob_x < 8.0 and rob_y >= 8.0
            rob_room = 'room4'

        # Select target/vantage room: closest room to robot among rooms with >10% of particles
        target_room = rob_room
        vantage_room = rob_room
        rob_particles = self.belief_dict.get('rob', np.array([]))
        if len(rob_particles) > 0:
            xs = rob_particles[:, 0]
            ys = rob_particles[:, 1]
            counts = {
                'room1': np.sum((xs < 8.0) & (ys < 8.0)),
                'room2': np.sum((xs >= 8.0) & (ys < 8.0)),
                'room3': np.sum((xs >= 8.0) & (ys >= 8.0)),
                'room4': np.sum((xs < 8.0) & (ys >= 8.0)),
            }
            total = float(len(rob_particles))
            candidate_rooms = [r for r, c in counts.items() if c > 0.1 * total]
            if candidate_rooms:
                centers = {
                    'room1': np.array([4.0, 4.0]),
                    'room2': np.array([12.0, 4.0]),
                    'room3': np.array([12.0, 12.0]),
                    'room4': np.array([4.0, 12.0]),
                }
                rob_pos = np.array([rob_x, rob_y])
                closest = min(candidate_rooms, key=lambda r: np.linalg.norm(centers[r] - rob_pos))
                
                target_room = closest
                vantage_room = closest

        problem_file['init_preds'].extend(
            [
                {'type': 'RobotInRoom', 'args': ['rob', rob_room]},
                {'type': 'TargetInRoom', 'args': ['ml_targ', target_room]},
                {'type': 'VantageInRoom', 'args': ['vantage', vantage_room]},
            ]
        )

class MockPlan():
    pass

class MockParam():
    pass

# if __name__ == "__main__":
    # # Sample 5000 samples from 2D uniform distribution on [-5, 5]
    # samples = np.random.uniform(-5, 5, size=(10000, 2))
    # env = SampleBeliefEnv(OrderedDict([('rob', samples)]))
    # plan = MockPlan()
    # param = MockParam()
    # param.pose = np.array([[0., 0.]])
    # plan.params = {'rob_pos': param}
    # obs = np.array([-10., -10.])
    # new_belief = env.filter_belief_dict_from_obs(plan, 0, obs)
    # import matplotlib.pyplot as plt
    
    # # Create a scatter plot of the particles in new_belief['rob']
    # plt.figure(figsize=(8, 6))
    # plt.scatter(new_belief['rob'][:, 0], new_belief['rob'][:, 1], alpha=0.5)
    # plt.title('Particle Distribution after Filtering')
    # plt.xlabel('X Position')
    # plt.ylabel('Y Position')
    # plt.grid(True)
    # plt.axis('equal')
    # plt.savefig("particles.pdf")
    
class NavEnvNineRoom(NavEnvTworoom):
    def populate_problem_file(self, problem_file, env):
        for obj in problem_file['init_objs']:
            for attr, _ in obj.items():
                if (obj['name'], attr) in self.plan_attrs:
                    obj[attr] = self.plan_attrs[(obj['name'], attr)]

        # Determine robot's room based on its pose in 3x3 grid with splits at 8 and 16
        rob_x, rob_y = self.plan_attrs[('rob', 'pose')][0], self.plan_attrs[('rob', 'pose')][1]
        def room_name_from_xy(x, y):
            cx = 0 if x < 8.0 else (1 if x < 16.0 else 2)
            cy = 0 if y < 8.0 else (1 if y < 16.0 else 2)
            # room indices row-major: (0,0)->1, (1,0)->2, (2,0)->3, (0,1)->4, ...
            idx = cy * 3 + cx + 1
            return f'room{idx}'

        rob_room = room_name_from_xy(rob_x, rob_y)

        # Candidate rooms with >10% of particles, choose closest center
        target_room = rob_room
        vantage_room = rob_room
        rob_particles = self.belief_dict.get('rob', np.array([]))
        if len(rob_particles) > 0:
            xs = rob_particles[:, 0]
            ys = rob_particles[:, 1]
            counts = {
                'room1': np.sum((xs < 8.0) & (ys < 8.0)),
                'room2': np.sum((xs >= 8.0) & (xs < 16.0) & (ys < 8.0)),
                'room3': np.sum((xs >= 16.0) & (ys < 8.0)),
                'room4': np.sum((xs < 8.0) & (ys >= 8.0) & (ys < 16.0)),
                'room5': np.sum((xs >= 8.0) & (xs < 16.0) & (ys >= 8.0) & (ys < 16.0)),
                'room6': np.sum((xs >= 16.0) & (ys >= 8.0) & (ys < 16.0)),
                'room7': np.sum((xs < 8.0) & (ys >= 16.0)),
                'room8': np.sum((xs >= 8.0) & (xs < 16.0) & (ys >= 16.0)),
                'room9': np.sum((xs >= 16.0) & (ys >= 16.0)),
            }
            total = float(len(rob_particles))
            candidate_rooms = [r for r, c in counts.items() if c > 0.1 * total]
            if candidate_rooms:
                centers = {
                    'room1': np.array([4.0, 4.0]),
                    'room2': np.array([12.0, 4.0]),
                    'room3': np.array([20.0, 4.0]),
                    'room4': np.array([4.0, 12.0]),
                    'room5': np.array([12.0, 12.0]),
                    'room6': np.array([20.0, 12.0]),
                    'room7': np.array([4.0, 20.0]),
                    'room8': np.array([12.0, 20.0]),
                    'room9': np.array([20.0, 20.0]),
                }
                rob_pos = np.array([rob_x, rob_y])
                closest = min(candidate_rooms, key=lambda r: np.linalg.norm(centers[r] - rob_pos))
                target_room = closest
                vantage_room = closest

        problem_file['init_preds'].extend(
            [
                {'type': 'RobotInRoom', 'args': ['rob', rob_room]},
                {'type': 'TargetInRoom', 'args': ['ml_targ', target_room]},
                {'type': 'VantageInRoom', 'args': ['vantage', vantage_room]},
            ]
        ) 

# class NavEnvNineRoomFullObs(NavEnvNineRoom):
#     def populate_problem_file(self, problem_file, env):
#         for obj in problem_file['init_objs']:
#             for attr, _ in obj.items():
#                 if (obj['name'], attr) in self.plan_attrs:
#                     obj[attr] = self.plan_attrs[(obj['name'], attr)]

#         # Determine robot's room based on its pose in 3x3 grid with splits at 8 and 16
#         rob_x, rob_y = self.plan_attrs[('rob', 'pose')][0], self.plan_attrs[('rob', 'pose')][1]
#         def room_name_from_xy(x, y):
#             cx = 0 if x < 8.0 else (1 if x < 16.0 else 2)
#             cy = 0 if y < 8.0 else (1 if y < 16.0 else 2)
#             # room indices row-major: (0,0)->1, (1,0)->2, (2,0)->3, (0,1)->4, ...
#             idx = cy * 3 + cx + 1
#             return f'room{idx}'

#         rob_room = room_name_from_xy(rob_x, rob_y)
#         targ_pos = self.state[2:4]
#         target_room = room_name_from_xy(targ_pos[0], targ_pos[1])
#         vantage_room = target_room

#         problem_file['init_preds'].extend(
#             [
#                 {'type': 'RobotInRoom', 'args': ['rob', rob_room]},
#                 {'type': 'TargetInRoom', 'args': ['ml_targ', target_room]},
#                 {'type': 'VantageInRoom', 'args': ['vantage', vantage_room]},
#             ]
#         ) 

class NavEnvNineRoomRandomFloorplan(NavEnvNineRoom):
    def __init__(self, x0=None, belief_dict=None, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None, device=None, obs_hist=[], active_rooms=None):
        super(NavEnvNineRoomRandomFloorplan, self).__init__(x0, belief_dict=belief_dict, trajectory=trajectory, model_save_path=model_save_path, acts=acts, config=config, model_locks=model_locks, device=device, obs_hist=obs_hist)
        self.active_rooms = active_rooms

    def populate_problem_file(self, problem_file, env):
        # First run nine-room population (adds Robot/Target/VantageInRoom)
        super().populate_problem_file(problem_file, env)

        # Filter DoorConnectsRooms facts where either room is inactive
        preds_to_remove = []
        doors_to_remove = set()
        
        for pred in problem_file.get('init_preds', []):
            if pred.get('type') == 'DoorConnectsRooms':
                door_name, room_a, room_b = pred['args']
                if room_a not in self.active_rooms or room_b not in self.active_rooms:
                    doors_to_remove.add(door_name)
                    preds_to_remove.append(pred)
                    continue  # drop this fact
        
        problem_file['init_preds'] = [pred for pred in problem_file['init_preds'] if pred not in preds_to_remove]

        # Remove door init_objs corresponding to removed doors
        objs_to_remove = []
        for obj in problem_file.get('init_objs', []):
            if obj.get('type') == 'Door' and obj.get('name') in doors_to_remove:
                objs_to_remove.append(obj)
        problem_file['init_objs'] = [obj for obj in problem_file['init_objs'] if obj not in objs_to_remove]


# class NavEnvNineRoomRandomFloorplanFullObs(NavEnvNineRoomFullObs):
#     def __init__(self, x0=None, belief_dict=None, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None, device=None, obs_hist=[], active_rooms=None):
#         super(NavEnvNineRoomRandomFloorplan, self).__init__(x0, belief_dict=belief_dict, trajectory=trajectory, model_save_path=model_save_path, acts=acts, config=config, model_locks=model_locks, device=device, obs_hist=obs_hist)
#         self.active_rooms = active_rooms

#     def populate_problem_file(self, problem_file, env):
#         # First run nine-room population (adds Robot/Target/VantageInRoom)
#         super().populate_problem_file(problem_file, env)

#         # Filter DoorConnectsRooms facts where either room is inactive
#         preds_to_remove = []
#         doors_to_remove = set()
        
#         for pred in problem_file.get('init_preds', []):
#             if pred.get('type') == 'DoorConnectsRooms':
#                 door_name, room_a, room_b = pred['args']
#                 if room_a not in self.active_rooms or room_b not in self.active_rooms:
#                     doors_to_remove.add(door_name)
#                     preds_to_remove.append(pred)
#                     continue  # drop this fact
        
#         problem_file['init_preds'] = [pred for pred in problem_file['init_preds'] if pred not in preds_to_remove]

#         # Remove door init_objs corresponding to removed doors
#         objs_to_remove = []
#         for obj in problem_file.get('init_objs', []):
#             if obj.get('type') == 'Door' and obj.get('name') in doors_to_remove:
#                 objs_to_remove.append(obj)
#         problem_file['init_objs'] = [obj for obj in problem_file['init_objs'] if obj not in objs_to_remove]

class ProcthorEnv(ParticleFilterEnv):
    """
    Inner Environment / Mental Model with 6D Target Support.
    State vector: [rob_x, rob_z, targ_x, targ_y, targ_z, targ_rotx, targ_roty, targ_rotz, start_x, start_z, ...]
    Total: 26D (was 22D, added 4 dimensions for y, rotx, roty, rotz)
    """
    def __init__(self, metadata, x0=None, belief_dict=None, acts=None, config=None,
                 occupancy_grid=None, grid_origin=None, grid_size=0.125, controller=None,
                 belief_key_for_target='rob', rot_step_deg=90.0, trajectory=None, 
                 model_save_path=None, model_locks=None, device=None, obs_hist=[],
                 fully_observed=True, wrapper=None):
        
        self.metadata = metadata
        self.acts = acts
        self.config = config
        self.controller = controller
        self.trajectory = trajectory
        self.model_save_path = model_save_path
        self.model_locks = model_locks
        self.device = device
        self.obs_hist = obs_hist

        self.occupancy_grid = occupancy_grid
        self.grid_origin = tuple(grid_origin) if grid_origin is not None else None
        self.grid_size = float(grid_size)
        self.rot_step_deg = float(rot_step_deg)
        self.belief_key_for_target = belief_key_for_target
        self.fully_observed = fully_observed
        self.wrapper = wrapper

        # Geometry
        from shapely.geometry import Polygon
        from shapely.prepared import prep
        self.rooms = {r['name']: Polygon(r['floorPolygon']) for r in metadata['rooms']}
        self.prep_rooms = {k: prep(v) for k, v in self.rooms.items()}
        self.doors = metadata.get('doors', [])
        
        self.room_centers = {}
        for name, poly in self.rooms.items():
            if poly.is_empty: continue
            self.room_centers[name] = np.array(list(poly.centroid.coords)[0])

        # State default - NOW 26D: [rob_x, rob_z, targ_x, targ_y, targ_z, targ_rotx, targ_roty, targ_rotz, start_x, start_z, ...]
        if x0 is None and self.room_centers:
            c = list(self.room_centers.values())[0]
            # Default: [rob_x, rob_z, targ_x, targ_y, targ_z, targ_rotx, targ_roty, targ_rotz, start_x, start_z]
            x0 = np.array([
                c[0], c[1],  # robot
                c[0], 0.9, c[1], 0.0, 0.0, 0.0,  # target 6D
                c[0], c[1]   # start
            ], dtype=float)
        elif x0 is None:
            x0 = np.zeros(10)
        
        if len(x0) < 26:
            x0 = np.pad(x0, (0, 26 - len(x0)), mode='constant', constant_values=0.0)

        # Belief default - NOW 6D particles for target
        if belief_dict is None:
            targ_6d = x0[2:8]  # Extract full 6D target state [x, y, z, rotx, roty, rotz]
            belief_dict = OrderedDict([
                (self.belief_key_for_target, np.tile(targ_6d, (5000, 1)))  # Shape: (5000, 6)
            ])

        super().__init__(x0=x0, belief_dict=belief_dict, batched=False)

    def get_interactable_poses_from_position(self, x, y, z, rotx=0, roty=0, rotz=0):
        """
        Delegates the physics query back to the wrapper with full 6D pose.
        """
        if self.wrapper is None:
            print(f"[ProcthorEnv] ❌ ERROR: 'wrapper' is None! Cannot query probe.")
            return []
            
        if not hasattr(self.wrapper, 'get_interactable_poses_from_position'):
            print(f"[ProcthorEnv] ❌ ERROR: Wrapper missing probe method!")
            return []
        
        return self.wrapper.get_interactable_poses_from_position(x, y, z, rotx, roty, rotz)

    def _world_to_grid(self, xz):
        x_idx = int(np.floor((xz[0] - self.grid_origin[0]) / self.grid_size))
        z_idx = int(np.floor((xz[1] - self.grid_origin[1]) / self.grid_size))
        Z, X = self.occupancy_grid.shape
        x_idx = max(0, min(X - 1, x_idx))
        z_idx = max(0, min(Z - 1, z_idx))
        return (z_idx, x_idx)

    def has_line_of_sight(self, rob_pose, targ_pose):
        if self.occupancy_grid is None or self.grid_origin is None:
            return np.linalg.norm(targ_pose - rob_pose) < 10.0
        z0, x0 = self._world_to_grid(rob_pose)
        z1, x1 = self._world_to_grid(targ_pose)
        dx, dz = abs(x1 - x0), abs(z1 - z0)
        sx, sz = (1 if x0 < x1 else -1), (1 if z0 < z1 else -1)
        err = dx - dz
        x, z = x0, z0
        Z, X = self.occupancy_grid.shape
        while True:
            if self.occupancy_grid[z, x] == 0:
                return False
            if x == x1 and z == z1:
                break
            e2 = 2 * err
            if e2 > -dz:
                err -= dz; x += sx
            if e2 < dx:
                err += dx; z += sz
        return True
    
    def render_observation(self):
        """
        Render observation for particle filter.
        Returns full 6D target state [x, y, z, rotx, roty, rotz] for visibility checking.
        """
        return np.concatenate([self.state[:2], self.state[2:8]])  # [rob_x, rob_z, targ_6d]

    def compute_obs(self, targ_pose_6d, rob_pose):
        """
        Compute observation for particle filter - NOW 6D!
        targ_pose_6d: [x, y, z, rotx, roty, rotz] 
        Returns [x, y, z, rotx, roty, rotz] if target is visible, 
                [-10, -10, -10, 0, 0, 0] if occluded.
        """
        if self.fully_observed:
            return targ_pose_6d

        # Check line of sight using x,z position
        targ_xz = np.array([targ_pose_6d[0], targ_pose_6d[2]])
        
        if self.occupancy_grid is not None and self.grid_origin is not None:
            los_clear = self.has_line_of_sight(rob_pose, targ_xz)
        else:
            los_clear = np.linalg.norm(targ_xz - rob_pose) < 2.0
        
        if los_clear:
            # Target visible: return full 6D pose with sensor noise
            noise = np.random.normal(0, [0.1, 0.1, 0.1, 5.0, 5.0, 5.0])  # position & rotation noise
            return targ_pose_6d + noise
        else:
            # Target occluded: sentinel value
            return np.array([-10., -10., -10., 0., 0., 0.])

    def compute_observation(self):
        """
        Returns camera image for agent vision.
        """
        if self.controller is None:
            return None
        frame = self.controller.last_event.frame
        return frame.transpose(2, 0, 1).copy()

    def get_plan_attrs(self):
        """
        Returns planning attributes - TARGET IS NOW 6D!
        """
        return {
            ('rob', 'pose'): self.state[:2],
            ('ml_targ', 'value'): self.state[2:8],  # 6D: [x, y, z, rotx, roty, rotz]
            ('start', 'value'): self.state[8:10],
        }

    def get_state_inds(self):
        """
        Returns state indices for planning.
        """
        return {
            ('rob', 'pose'): np.arange(2),
            ('ml_targ', 'value'): np.arange(2, 8),  # 6D
            ('start', 'value'): np.arange(8, 10),
        }

    def compute_per_particle_likelihood(self, particle_6d, plan, plan_ts, obs):
        """
        Measurement model for particle filter - NOW 6D!
        particle_6d: [x, y, z, rotx, roty, rotz]
        obs: observed 6D pose or [-10, -10, -10, 0, 0, 0] if occluded
        """
        if self.fully_observed:
            return 1.0
        
        rob_xz = plan.params['rob'].pose[:2, plan_ts]
        particle_xz = np.array([particle_6d[0], particle_6d[2]])  # Extract x, z
        
        # Check if observation is "unseen" sentinel
        unseen = np.allclose(obs[:3], np.array([-10.0, -10.0, -10.0]), atol=0.1)

        if unseen:
            # Target not observed
            los_clear = self.has_line_of_sight(rob_xz, particle_xz)
            if los_clear and np.linalg.norm(particle_xz - rob_xz) < 5.0:
                return 1e-6  # Would have been visible but wasn't
            return 1.0  # Consistent with occlusion/far
        else:
            # Target observed
            if not self.has_line_of_sight(rob_xz, particle_xz):
                return 1e-6  # Shouldn't be visible if occluded
            
            # Gaussian likelihood over 6D pose
            # Different variances for position vs rotation
            cov_pos = np.eye(3) * (0.1 ** 2)  # 10cm position uncertainty
            cov_rot = np.eye(3) * (5.0 ** 2)  # 5 degree rotation uncertainty
            
            diff_pos = particle_6d[:3] - obs[:3]
            diff_rot = particle_6d[3:] - obs[3:]
            
            likelihood_pos = float(np.exp(-0.5 * diff_pos @ np.linalg.inv(cov_pos) @ diff_pos))
            likelihood_rot = float(np.exp(-0.5 * diff_rot @ np.linalg.inv(cov_rot) @ diff_rot))
            
            return likelihood_pos * likelihood_rot
    
    def filter_belief_dict_from_obs(self, plan, plan_ts, obs):
        """
        Filter belief based on observation - NOW 6D!
        """
        if self.fully_observed:
            # Fully observed: keep belief as a delta at the true 6D target pose
            target_6d = np.array(self.state[2:8])  # Full 6D target state
            self.belief_dict[self.belief_key_for_target] = np.tile(
                target_6d, 
                (self.belief_dict[self.belief_key_for_target].shape[0], 1)
            )
            return self.belief_dict
        else:
            # Partially observed: use parent class particle filtering
            return super().filter_belief_dict_from_obs(plan, plan_ts, obs)
    
    def populate_problem_file(self, problem_file, env=None):
        """
        Populate problem file with rooms, doors, and initial state.
        Target value is now 6D.
        """
        print("=" * 80)
        print("STARTING populate_problem_file (6D VERSION)")
        print("=" * 80)

        # 1) Update numeric attrs
        for obj in problem_file.get('init_objs', []):
            for attr in ('pose', 'value'):
                key = (obj['name'], attr)
                if key in self.get_plan_attrs():
                    val = self.get_plan_attrs()[key]
                    if hasattr(val, "tolist"):
                        val = val.tolist()
                    obj[attr] = val
        
        print(f"[1] Initial objects: {problem_file.get('init_objs', [])}")

        # 2) Create Room objects
        all_room_ids = set(self.rooms.keys())
        for d in self.doors:
            if d.get('room0'):
                all_room_ids.add(d.get('room0'))
            if d.get('room1'):
                all_room_ids.add(d.get('room1'))
        
        room_id_to_domain_name = {}
        init_objs = problem_file.setdefault('init_objs', [])
        
        # Cleanup old objects
        init_objs[:] = [obj for obj in init_objs if obj.get('type') != 'Room']
        init_objs[:] = [obj for obj in init_objs if obj.get('type') != 'Door']
        preds = problem_file.setdefault('init_preds', [])
        preds[:] = [p for p in preds if p.get('type') != 'DoorConnectsRooms']
        
        if self.fully_observed:
            init_objs[:] = [obj for obj in init_objs if not (obj.get('name') == 'vantage' and obj.get('type') == 'Vantage')]
            preds[:] = [p for p in preds if p.get('type') != 'VantageInRoom']
        
        sorted_room_ids = sorted(all_room_ids)
        room_idx = 1
        for proc_room_id in sorted_room_ids:
            domain_name = f'room{room_idx}'
            
            if proc_room_id in self.rooms:
                poly = self.rooms[proc_room_id]
                centroid = np.array(list(poly.centroid.coords)[0])
                bounds = poly.bounds
                
                room_obj = {
                    'name': domain_name,
                    'type': 'Room',
                    'value': [float(centroid[0]), float(centroid[1])],
                    'low_bound': [float(bounds[0]), float(bounds[1])],
                    'high_bound': [float(bounds[2]), float(bounds[3])]
                }
                init_objs.append(room_obj)
                room_id_to_domain_name[proc_room_id] = domain_name
                room_idx += 1
            else:
                room_id_to_domain_name[proc_room_id] = domain_name
                room_idx += 1

        # 3) Robust Room Detection
        from shapely.geometry import Point
        
        def get_room_robust(xz):
            p = Point(float(xz[0]), float(xz[1]))
            
            for proc_room_id, poly in self.prep_rooms.items():
                if poly.contains(p):
                    return room_id_to_domain_name.get(proc_room_id)
            
            best_room = None
            min_dist = float('inf')
            for proc_room_id, poly in self.rooms.items():
                if poly.is_empty: 
                    continue
                dist = poly.distance(p)
                if dist < min_dist:
                    min_dist = dist
                    best_room = room_id_to_domain_name.get(proc_room_id)
            
            return best_room

        # Resolve Robot Room
        rob_room = get_room_robust(self.state[:2])
        if rob_room:
            preds.append({'type': 'RobotInRoom', 'args': ['rob', rob_room]})

        # Resolve Target Room (using x,z from 6D state)
        targ_xz = np.array([self.state[2], self.state[4]])
        targ_room = get_room_robust(targ_xz)
        
        if targ_room is None and rob_room is not None:
            targ_room = rob_room

        if targ_room:
            preds.append({'type': 'TargetInRoom', 'args': ['ml_targ', targ_room]})

        # 4) Door Mapping
        door_count = 0
        for i, d in enumerate(self.doors):
            ra_proc = d.get('room0')
            rb_proc = d.get('room1')
            
            if ra_proc == rb_proc:
                continue
            
            ra = room_id_to_domain_name.get(ra_proc)
            rb = room_id_to_domain_name.get(rb_proc)
            
            if ra and rb:
                door_count += 1
                door_name = f"door_{ra}_{rb}"
                
                door_exists = any(obj.get('name') == door_name for obj in init_objs)
                if not door_exists:
                    ra_poly = self.rooms.get(ra_proc)
                    rb_poly = self.rooms.get(rb_proc)
                    
                    if ra_poly and rb_poly:
                        ra_center = np.array(list(ra_poly.centroid.coords)[0])
                        rb_center = np.array(list(rb_poly.centroid.coords)[0])
                        door_pos = [(ra_center[0] + rb_center[0]) / 2.0, 
                                    (ra_center[1] + rb_center[1]) / 2.0]
                    else:
                        door_pos = [0.0, 0.0]
                    
                    init_objs.append({
                        'name': door_name,
                        'type': 'Door',
                        'value': door_pos,
                        'low_bound': [door_pos[0] - 0.5, door_pos[1] - 0.5],
                        'high_bound': [door_pos[0] + 0.5, door_pos[1] + 0.5]
                    })
                
                preds.append({'type': 'DoorConnectsRooms', 'args': [door_name, ra, rb]})
                preds.append({'type': 'DoorConnectsRooms', 'args': [door_name, rb, ra]})

        print("=" * 80)
        print(f"FINAL STATE: {len(init_objs)} objects, {len(preds)} predicates")
        print("=" * 80)

        return problem_file
    
    # Execution methods
    def render(self):
        """Return top-down floorplan frame."""
        if self.controller is None:
            return np.zeros((300, 300, 3), dtype=np.uint8)
        
        try:
            import cv2
            import copy
            
            event = self.controller.step(action="GetMapViewCameraProperties", raise_for_failure=True)
            pose = copy.deepcopy(event.metadata["actionReturn"])
            bounds = event.metadata["sceneBounds"]["size"]
            max_bound = max(bounds["x"], bounds["z"])
            
            pose["fieldOfView"] = 50
            pose["position"]["y"] += 1.1 * max_bound
            pose["orthographic"] = False
            pose["farClippingPlane"] = 50
            if "orthographicSize" in pose:
                del pose["orthographicSize"]
            
            event = self.controller.step(
                action="AddThirdPartyCamera",
                **pose,
                skyboxColor="white",
                raise_for_failure=True,
            )
            
            if event.third_party_camera_frames and len(event.third_party_camera_frames) > 0:
                frame = event.third_party_camera_frames[-1].copy()
                
                if len(frame.shape) != 3 or frame.shape[2] != 3:
                    return np.zeros((300, 300, 3), dtype=np.uint8)
                
                if frame.dtype != np.uint8:
                    if frame.max() <= 1.0:
                        frame = (frame * 255).astype(np.uint8)
                    else:
                        frame = frame.astype(np.uint8)
                
                # Draw target position (green circle)
                target_x, target_z = self.state[2], self.state[4]  # From 6D state
                scene_bounds = event.metadata.get("sceneBounds", {})
                center = scene_bounds.get("center", {"x": 0, "z": 0})
                size = scene_bounds.get("size", {"x": 20, "z": 20})
                
                h, w = frame.shape[:2]
                scale = min(h, w) / max(size["x"], size["z"])
                
                target_u = int(w/2 + (target_x - center["x"]) * scale)
                target_v = int(h/2 - (target_z - center["z"]) * scale)
                
                if 0 <= target_u < w and 0 <= target_v < h:
                    cv2.circle(frame, (target_u, target_v), 8, (0, 255, 0), -1)
                    cv2.circle(frame, (target_u, target_v), 10, (255, 255, 255), 2)
                
                return frame
            else:
                return np.zeros((300, 300, 3), dtype=np.uint8)
        except Exception as e:
            print(f"Warning: render() failed: {e}")
            return np.zeros((300, 300, 3), dtype=np.uint8)
    
    def get_robot_pose(self):
        """Get robot pose from ProcTHOR controller."""
        if self.controller is None:
            return (0.0, 0.0, 0.0)
        meta = self.controller.last_event.metadata["agent"]
        x = float(meta["position"]["x"])
        z = float(meta["position"]["z"])
        yaw_deg = float(meta["rotation"]["y"])
        yaw_rad = np.deg2rad(yaw_deg)
        return x, z, yaw_rad
    
    def reset_to_state(self, new_state):
        """Reset to specific state and teleport controller to match."""
        self.state = new_state.copy()
        
        if self.controller is not None:
            agent_meta = self.controller.last_event.metadata["agent"]
            self.controller.step(
                action="TeleportFull",
                position={"x": float(new_state[0]), "y": agent_meta["position"]["y"], "z": float(new_state[1])},
                rotation=agent_meta["rotation"],
                standing=agent_meta.get("standing", True),
                horizon=0.0
            )
        
        # Return observation in 1D vector format [rob_x, rob_z, targ_x, targ_z]
        obs = np.concatenate([self.state[:2], self.state[2:4:2]])  # Skip y
        return obs
    
    def step_primitive(self, name: str):
        """Execute a discrete ProcTHOR primitive action."""
        if self.controller is None:
            return np.concatenate([self.state[:2], self.state[2:4:2]]), 0.0, False, False, {}
        
        agent_meta = self.controller.last_event.metadata["agent"]
        desired_horizon = 0.0
        
        if name == "MoveAhead":
            ev = self.controller.step(action="MoveAhead", moveMagnitude=self.grid_size, renderImage=True)
        elif name == "RotateLeft":
            ev = self.controller.step(action="RotateLeft", degrees=self.rot_step_deg, renderImage=True)
        elif name == "RotateRight":
            ev = self.controller.step(action="RotateRight", degrees=self.rot_step_deg, renderImage=True)
        else:
            raise ValueError(f"Unknown primitive: {name}")
        
        action_succeeded = ev.metadata.get("lastActionSuccess", True)
        
        # Update state from controller
        agent_meta = ev.metadata["agent"]
        self.state[0] = float(agent_meta["position"]["x"])
        self.state[1] = float(agent_meta["position"]["z"])
        
        obs = np.concatenate([self.state[:2], self.state[2:4:2]])
        reward = -np.linalg.norm(self.state[:2] - self.state[2:4:2])
        done = np.linalg.norm(self.state[:2] - self.state[2:4:2]) < 0.5
        truncated = not action_succeeded
        info = {"event": ev, "action_succeeded": action_succeeded}
        return obs, reward, done, truncated, info
    
    def step(self, action):
        """
        Execute continuous action [dx, dz].
        """
        from opentamp.minimal_tamp.procthor_tamp.rollout_procthor import GridActionAdapter
        
        if not hasattr(self, '_grid_adapter'):
            self._grid_adapter = GridActionAdapter(
                grid_step_m=self.grid_size,
                rot_step_deg=self.rot_step_deg
            )
        
        result = self._grid_adapter.apply_delta(self, action)
        obs, rew, done, trunc, info = result[:5]
        
        distance_to_target = np.linalg.norm(self.state[:2] - self.state[2:4:2])
        if distance_to_target < 0.5:
            done = True
        
        if obs is None or len(obs.shape) > 1:
            obs = np.concatenate([self.state[:2], self.state[2:4:2]])
        
        return obs, rew, done, trunc, info