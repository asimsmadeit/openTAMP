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

    def get_task_object_select(self, task):
        if task.name == 'navigate_to_found_target':
            return 0
        elif task.name == 'navigate_to_unfound_target':
            return 0
        elif task.name == 'navigate_to_other_room':
            if task.params[2].name == 'room1':
                return 0
            else:
                return 1
        else:
            return 0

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

    