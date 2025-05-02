import numpy as np
import copy
from opentamp.minimal_tamp.env import NavEnv

class AbstractCustomRolloutLogic:
    def __init__(self):
        pass

    def get_action_from_plan_act_at_t(self, plan, act_num, t):
        raise NotImplementedError("Subclasses must implement this method")
    
    def get_task_param_from_plan_act_at_t(self, plan, act_num, t):
        return np.array([0.0])
    
    def env_step_rollout(self, env, plan, a_num, new_samples): # need new_samples as eventually will need dependence on the simulator output (add state to samples?)
        raise NotImplementedError("Subclasses must implement this method")
    
    def postproc_obs(self, obs, task_param):
        return obs
    

class SimpleNavCustomRolloutLogic(AbstractCustomRolloutLogic):
    def get_action_from_plan_act_at_t(self, plan, act_num, t):
        base_action = plan.params['rob'].pose[:,t+1] - plan.params['rob'].pose[:,t]
        return np.concatenate([base_action * 100, np.zeros(2,)])
    
    def get_task_param_from_plan_act_at_t(self, plan, act_num, t):
        return plan.params['rob'].pose[:, plan.actions[act_num].active_timesteps[1]]  # return the pose robot is navigating to 
    
    def postproc_obs(self, obs, task_param):
        return np.concatenate([obs, task_param - obs[2:]])
    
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
    