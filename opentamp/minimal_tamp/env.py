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
            ('start', 'value'): self.state[2:4],
            ('ml_targ', 'value'): self.state[4:6]
        }

    def get_state_inds(self):
        return {
            ('rob', 'pose'): np.arange(2),
            ('start', 'value'): np.arange(2,4),
            ('ml_targ', 'value'): np.arange(4,6)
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
    