import gym

class AbstractOTWrapper(gym.Env):
    def __init__(self):
        raise NotImplementedError("AbstractOTWrapper should not be instantiated directly, \
                                   need to instantiate curr_state, observation space, action space")

    def reset(self):
        raise NotImplementedError("reset method not implemented")

    def reset_to_state(self, state, render=False):
        raise NotImplementedError("reset_to_state method not implemented")
    
    def get_random_init_state(self):
        raise NotImplementedError("get_random_init_state method not implemented")

    def step(self, action):
        raise NotImplementedError("step method not implemented")
        
    def render(self, mode='human'):
        raise NotImplementedError("render method not implemented")
    
    def get_vector(self):
        raise NotImplementedError("get_vector method not implemented")

    def get_prim_choices(self, task_list=None):
        raise NotImplementedError("get_prim_choices method not implemented")

    def postproc_im(self, base_im, s, t, path, cam_id):
        return base_im

    def get_im(self):
        return self.render()
    
    def populate_sim_with_facts(self, problem):
        pass

    def return_dict_with_facts(self):
        pass
    
    # TODO: unify plan statistics into one formalism, e.g. a 'get_statistics' method
    # needed if want accurate success rate statistics
    def assess_goal(self, condition, state, targets=None, cont=None):
        return 0.0
    
    # needed if want accurate constraint viol statistics
    def assess_constraint_viol(self):
        return 0.0
    
    
