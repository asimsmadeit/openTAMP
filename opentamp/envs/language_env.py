from opentamp.envs.abstract_ot_wrapper import AbstractOTWrapper
import numpy as np
from collections import OrderedDict
import opentamp.policy_hooks.utils.policy_solver_utils as utils
from gymnasium import spaces

class LanguageEnvWrapper(AbstractOTWrapper):
    def __init__(self):
        self.curr_state = np.array([0.])
        self.observation_space = spaces.Box(low=np.array([-10.0]), high=np.array([10.0]), shape=(1,), dtype='float32')
        self.action_space = spaces.Box(low=np.array([-10.0]), high=np.array([10.0]), shape=(1,), dtype='float32')
        
    def reset(self):
        return np.array([0.])

    def reset_to_state(self, state, render=False):
        return np.array([0.])
    
    def get_random_init_state(self):
        return np.array([0.])

    def step(self, action):
        return np.array([0.]), 0.0, False, False, {'is_success': True}
        
    def render(self, mode='human'):
        return np.zeros((256,256,3), dtype=np.uint8)

    def get_vector(self):
        state_vector_include = {
            'paragraph': ['value']
        }

        action_vector_include = {
            'paragraph': ['value']
        }

        target_vector_include = {
        }

        return state_vector_include, action_vector_include, target_vector_include

    def get_prim_choices(self, task_list=None):
        out = OrderedDict({})
        out[utils.TASK_ENUM] = sorted(['write_example_paragraph', 'decide_thesis'])
        return out