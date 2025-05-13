from opentamp.minimal_tamp.common_utils import gather_failure_state_at_anum
from opentamp.pma.custom_solvers.toy_solver import ToySolver
from opentamp.minimal_tamp.env import NavEnv
import numpy as np
import copy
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
    def refine_op(self, plan, env, a_num):
        op = plan.actions[a_num]
        ts = op.active_timesteps
        ll_solver = ToySolver()

        ## for pred in op.preds:
        ##     optimize_prompt_for_pred(pred)

        # ensure current context is loaded for env objects
        for pred in op.preds:
            pred['pred'].env = env

        if False and len(env.trajectory) > ts[1]:
            plan.params['ml_targ'].value[:, 0] = env.belief_dict['rob'][np.argmin(np.linalg.norm(env.belief_dict['rob'] - env.trajectory[ts[1]][:2], axis=1)), :]
        else:
            # Sample 10 random particles
            random_indices = np.random.choice(len(env.belief_dict['rob']), size=100, replace=False)
            random_particles = env.belief_dict['rob'][random_indices]
            
            # Find the densest region among these particles
            densest_particle_idx = None
            max_density = -1
            density_threshold = 1.0
            
            for i, particle in enumerate(random_particles):
                # Calculate density by counting nearby particles
                distances = np.linalg.norm(env.belief_dict['rob'] - particle, axis=1)
                nearby_count = np.sum(distances < density_threshold)  # Count particles within distance 1.0
                
                if nearby_count > max_density:
                    max_density = nearby_count
                    densest_particle_idx = i
            
            # Set ml_targ to the densest particle
            plan.params['ml_targ'].value[:, 0] = random_particles[densest_particle_idx]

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

        return success, fail_info
    
    def ml_obs(self, pose, belief_dict):
        nearest_particle = belief_dict['rob'][np.argmin(np.linalg.norm(belief_dict['rob'] - pose, axis=1)), :]
        if np.linalg.norm(nearest_particle - pose) < 2.0:
            return nearest_particle
        else:
            return np.array([-10., -10.])
    
    def env_step(self, env, plan, a_num):
        # get state, roll out, then create new plan object and reset_to_state(x0)
        x0 = env.state.copy()
        x0[:2] = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]
        #response_hook_dict = response_hooks(plan, a_num)
        #for param in x0:
        #    if param in response_hook_dict:
        #        x0[param].append(response_hook_dict[param])
        #    else:
        #        x0[param].append(x0[param][-1]) # carry over prior value
        
        pose = plan.params['rob'].pose[:, plan.actions[a_num].active_timesteps[1]]
        obs = self.ml_obs(pose, env.belief_dict)
        belief_dict = env.filter_belief_dict_from_obs(plan, plan.actions[a_num].active_timesteps[1], obs)

        new_env = NavEnv(x0, belief_dict=copy.deepcopy(belief_dict), trajectory=env.trajectory)
        
        return new_env