import opentamp.policy_hooks.utils.policy_solver_utils as utils
from opentamp.policy_hooks.custom_agents.rnn_gym_agent import RnnGymAgent
from opentamp.core.util_classes.floorplan_predicates import *
from opentamp.core.util_classes.matrix import Vector2d
from opentamp.core.internal_repr.parameter import *

import numpy as np
import json
import random 

class RnnGymMJSpotDomainAgent(RnnGymAgent):
    def get_hl_info(self, state=None, targets=None, problem=None, domain=None, goal=None, cond=0, plan=None, act=0, eval_spawn=False):
        new_obj_arr = []
        

        # random initial gripper pose
        init_noise = 0.05
        pose_init = np.concatenate([np.array([0., 0., 0.]), np.random.rand(6)*init_noise, np.array([-1.0])])
        # pose_init = np.array([0., 0., 0., 0., 0., 0., 0.,0.,0.,-1.0])
        new_obj_arr.append({
            'name': 'rob',
            'pose': pose_init,
            'type': 'Robot'
        })

        interval = 0.3
        rand_offset = np.random.rand(2,) * interval - np.array([interval/2, interval/2])
        targ_loc = np.concatenate([rand_offset + np.array([1.0, 0.0]), np.array([.5])])
        # targ_loc = np.array([1.0, 0.0, 0.5])

        new_obj_arr.append({
            'name': 'loc',
            'value': targ_loc,
            'type': 'Loc'
        })

        # new_obj_dict = {'r1': room1, 'r2': room2, 'r3': room3, 'door1': door1, 'door2': door2, 'l0': l0, 'l1': l1, 'l2': l2, 'l3': l3, 'l4': l4, 'l5': l5, 'l6': l6, 'o1': o1}

        # add initial objects programmatically
        # problem.init_state.params.update(new_obj_dict)

        # new_obj_arr = [room1, room2, room3, door1, door2, l0, l1, l2, l3, l4, l5, l6, w1, w2, w3, w4, domain_settings, o1]

        targ_nav = np.random.rand(2,) * 10 - np.array([5., 5.])

        # return ['(RobotInRoom rob r0 )', '(RobotAtLocation rob l0 )'] + init_facts, '(RobotAtLocation rob targ )', new_obj_arr, np.concatenate([locations[0][0], np.array([0.0])])
        return [], '(GripperNearLocation rob loc ) (GripperClosed rob )', new_obj_arr, np.concatenate([pose_init, targ_loc])


    def populate_sim_with_facts(self, problem):
        pass
        # self.gym_env.populate_sim_with_facts(problem)
        # self.curr_obs = self.gym_env.compute_observation()
        # self.curr_state = self.gym_env.curr_state

