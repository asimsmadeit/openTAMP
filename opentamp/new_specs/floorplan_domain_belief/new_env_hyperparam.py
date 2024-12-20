NUM_OBJS = 1
NUM_TARGS = 1

from datetime import datetime
import os
import os.path

import numpy as np

from collections import OrderedDict

import opentamp
import opentamp.policy_hooks.utils.policy_solver_utils as utils
from opentamp.core.util_classes.namo_grip_predicates import ATTRMAP
# from opentamp.pma.namo_grip_solver import NAMOSolverOSQP as NAMOSolver
from opentamp.pma.custom_solvers.toy_solver import ToySolver
from opentamp.policy_hooks.custom_agents.rnn_gym_floorplan_agent import RnnGymFloorplanAgent
# import opentamp.new_specs.floorplan_domain_belief.gym_prob as prob
from opentamp.policy_hooks.utils.file_utils import LOG_DIR
from opentamp.policy_hooks.observation_models import *

from opentamp.envs.floorplan_env import FloorplanEnvWrapper

import torch.nn.functional as F
from opentamp.policy_hooks.core_agents.tamp_agent import ACTION_SCALE
from opentamp.policy_hooks.utils.policy_solver_utils import *

BASE_DIR = opentamp.__path__._path[0] +  '/policy_hooks/'
EXP_DIR = BASE_DIR + 'experiments/'

# prob.NUM_OBJS = NUM_OBJS
# prob.NUM_TARGS = NUM_TARGS

NUM_CONDS = 1 # Per rollout server
NUM_PRETRAIN_STEPS = 20
NUM_PRETRAIN_TRAJ_OPT_STEPS = 1
NUM_TRAJ_OPT_STEPS = 1
N_SAMPLES = 10
N_TRAJ_CENTERS = 1
HL_TIMEOUT = 600
OPT_WT_MULT = 5e2
N_ROLLOUT_SERVERS = 34 # 58
N_ALG_SERVERS = 0
N_OPTIMIZERS = 0
N_DIRS = 16
N_GRASPS = 4
TIME_LIMIT = 14400
OBS_DIM = 5
ROLLOUT_LEN = 40

## gets the task nums for the plan, repeating the last action if necessary
def get_task_nums(plan, agent):
    active_anums = []
    i=0
    tasks = agent.encode_plan(plan)
    for a_num in range(len(plan.actions)):
        active_anums.append(tasks[a_num])
        i+=1
        if i > ROLLOUT_LEN - 1:
            break
    while i < ROLLOUT_LEN:
        active_anums.append(active_anums[-1])
        i+=1
    return active_anums

def build_hist_info(path):
    if len(path) > ROLLOUT_LEN - 1:
        path = path[:ROLLOUT_LEN - 1]

    mjc_obs_array = []
    if not path:
        mjc_obs_array = torch.tensor([[0.]*(2*OBS_DIM)] )
    else:
        mjc_obs_array = torch.tensor([[0.]*(OBS_DIM)] + [list(np.concatenate([s.get(MJC_SENSOR_ENUM)[0,:]]))  for i, s in enumerate(path)] + [list(np.concatenate([s.get(MJC_SENSOR_ENUM)[-1,:]]))  for i, s in enumerate(path[-1:])])
    mjc_obs_array = torch.flatten(mjc_obs_array)
    mjc_obs_array = [x.item() for x in list(mjc_obs_array)]
    
    return [len(path),
        np.array([0.]), 
        sum([1.0 if s.task[0] == 1 else 0.0 for s in path]),
        sum([1.0 if s.task[0] == 0 else 0.0 for s in path]),
        (path[-1].task)[0],
        [-1, -1.] + [s.task[0] for s in path],
        mjc_obs_array,
        path[-1].get_cont_out()[-1,:2]] if path \
    else [len(path), np.array([0.]), 0, 0, -1.0, [-1., -1.], mjc_obs_array, np.array([-1.,-1.])]

def build_aux_info(plan, conditioned_targ, a_num_idx):
    if a_num_idx <= len(conditioned_targ)-1:
        start_ts = plan.actions[a_num_idx].active_timesteps[0]
        angle = -plan.params['rob'].theta[:,start_ts][0]
        rot_mat = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        targ_pred = conditioned_targ[a_num_idx]
    else:
        start_ts = plan.actions[-1].active_timesteps[0]
        angle = -plan.params['rob'].theta[:,start_ts][0]
        rot_mat = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        targ_pred = plan.params['vantage'].value[:,0]
    # if len(conditioned_targ) > 0:
    #     targ_pred = conditioned_targ[0] ## repeat relative pose of target
    # else:
    
    # targ_pred = plan.params['targ'].value[:,0] - plan.params['rob'].pose[:,0] ## relative pose of target from the initial robot pose
    
    return targ_pred

## populate the planning with custom skolem values
def skolem_populate_fcn(plan, a_num_idx, repln=False):
    # vantage_points = np.array([np.array([2.5, 1.25]), np.array([2.5, 1.25]), np.array([3.75, 2.5]), np.array([3.75, 2.5]), np.array([2.5, 3.75]), np.array([2.5, 3.75]), np.array([1.25, 2.5]), np.array([1.25, 2.5])])
    # vantage_points_theta = np.array([np.array([-np.pi/4]), np.array([+np.pi/4]), np.array([np.pi/4]), np.array([3*np.pi/4]), np.array([3*np.pi/4]), np.array([5*np.pi/4]), np.array([5*np.pi/4]), np.array([7*np.pi/4])])
    
    ## initial check to see if there are many particles in the ray
    def is_in_ray(a_pose, target):
        ray_width = np.pi / 4  ## has 45-degree field of view on either side
        adjust_a_pose = (a_pose+np.pi/2)%(2*np.pi) -np.pi/2
        if target[0] > 0:
            return np.abs(np.arctan(target[1]/target[0]) - (adjust_a_pose)) <= ray_width
        else:
            return np.abs(np.arctan(target[1]/target[0]) - (adjust_a_pose - np.pi)) <= ray_width

    num_particles_in_ray = 0
    for j in range(len(plan.params['targ'].belief.samples[:, :, -1])):
        if is_in_ray(plan.params['rob'].theta[:,plan.actions[a_num_idx].active_timesteps[0]], plan.params['targ'].belief.samples[j, :, plan.actions[a_num_idx].active_timesteps[0]] - plan.params['rob'].pose[:,plan.actions[a_num_idx].active_timesteps[0]]):
            num_particles_in_ray += 1
    if num_particles_in_ray >= 900:
        return ## do not advance to the next vantage point

    vantage_points = np.array([np.array([1., 1.]), np.array([2.5, 1.]), np.array([4., 1.]), np.array([4., 2.5]), np.array([4., 4.]), np.array([2.5, 4.]), np.array([1., 4.]), np.array([1., 2.5])])
    vantage_points_theta = np.array([np.array([0]), np.array([0]), np.array([np.pi/2]), np.array([np.pi/2]), np.array([np.pi]), np.array([np.pi]), np.array([3*np.pi/2]), np.array([3*np.pi/2])])
    
    rob_angle = plan.params['rob'].theta[:,plan.actions[a_num_idx].active_timesteps[0]]
    theta_offset = rob_angle - (rob_angle % (2 * np.pi))

    closest_idx = np.argmin(np.linalg.norm(plan.params['rob'].pose[:,plan.actions[a_num_idx].active_timesteps[0]] - vantage_points, axis=1))
    rand_noise = np.random.rand(2,) * 2. - 1

    plan.params['vantage'].value = np.concatenate([vantage_points[(closest_idx + 1) % len(vantage_points)] + rand_noise, vantage_points_theta[(closest_idx + 1) % len(vantage_points_theta)] - theta_offset]).reshape((3,1))
    # breakpoint()

    # if not repln:
    #     # closest vantage point
    #     closest_idx = np.argmin(np.linalg.norm(plan.params['rob'].pose[:,0] - vantage_points, axis=1))
    #     closest_vantage_point = vantage_points[closest_idx]
    #     closest_vantage_point_theta = vantage_points_theta[closest_idx]
    #     plan.params['vantage'].value = np.concatenate([closest_vantage_point, closest_vantage_point_theta]).reshape((3,1))
    # else:
    #     # closest vantage point

    #     ## initial check to see if there are many particles in the ray
    #     def is_in_ray(a_pose, target):
    #         ray_width = np.pi / 4  ## has 45-degree field of view on either side
    #         adjust_a_pose = (a_pose+np.pi/2)%(2*np.pi) -np.pi/2
    #         if target[0] > 0:
    #             return np.abs(np.arctan(target[1]/target[0]) - (adjust_a_pose)) <= ray_width
    #         else:
    #             return np.abs(np.arctan(target[1]/target[0]) - (adjust_a_pose - np.pi)) <= ray_width

    #     num_particles_in_ray = 0
    #     for j in range(len(plan.params['targ'].belief.samples[:, :, -1])):
    #         if is_in_ray(plan.params['rob'].theta[:,plan.actions[a_num_idx].active_timesteps[0]], plan.params['targ'].belief.samples[j, :, plan.actions[a_num_idx].active_timesteps[0]] - plan.params['rob'].pose[:,plan.actions[a_num_idx].active_timesteps[0]]):
    #             num_particles_in_ray += 1
    #     if num_particles_in_ray >= 900:
    #         return ## do not advance to the next vantage point

    #     # breakpoint()
        
    #     ## otherwise, advance to the next vantage point
    #     for vantage_idx, vantage_point in enumerate(vantage_points):
    #         if np.linalg.norm(plan.params['rob'].pose[:,plan.actions[a_num_idx].active_timesteps[0]] - vantage_point) < 0.5 and np.linalg.norm(plan.params['rob'].theta[:,plan.actions[a_num_idx].active_timesteps[0]] - vantage_points_theta[vantage_idx]) < 0.1:
    #             print('Advancing to the next vantage point, index: ', vantage_idx)
    #             plan.params['vantage'].value = np.concatenate([vantage_points[(vantage_idx + 1) % len(vantage_points)], vantage_points_theta[(vantage_idx + 1) % len(vantage_points_theta)]]).reshape((3,1))
    #             return
        
    #     # if not found, 0=1
    #     assert False ## should not be reached

     
    # if not repln:
    #     plan.params['vantage'].value = plan.params['rob'].pose[:,0].copy().reshape((2, 1))
    # else:
    #     plan.params['vantage'].value = plan.params['targ'].value.copy()

def refresh_config(no=NUM_OBJS, nt=NUM_TARGS):

    config = {
        'robot_name': 'pr2', ## used to identify parameter in problem descr (changed to rob -- is deprecated?)
        'attr_map': ATTRMAP, ## used to get object dims??? why is this necessary? deprecated?
        'agent_type': RnnGymFloorplanAgent,
        'gym_env_type': FloorplanEnvWrapper,
        'mp_solver_type': ToySolver, #? todo document 
        'll_solver_type': ToySolver, #? todo document
        'meta_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_meta.json',
        'acts_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_acts.json',
        'prob_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_prob.json',
        'observation_model': ParticleFilterTargetObservationModel,

        'state_include': [utils.STATE_ENUM],

        'obs_include': [#utils.LIDAR_ENUM,
                        utils.MJC_SENSOR_ENUM,
                        utils.PAST_MJCOBS_ENUM,
                        # utils.MJC_SENSOR_ENUM,
                        # utils.PAST_ANG_ENUM,
                        # utils.TASK_ENUM,
                        utils.DEST_PRED
                        # utils.IM_ENUM,
                        # utils.PAST_COUNT_ENUM,
                        # utils.PAST_TASK_ENUM,
                        # utils.ANG_ENUM,
                        # utils.PAST_TASK_ARR_ENUM,
                        # utils.ONEHOT_GOAL_ENUM
                        # utils.TASK_ENUM,
                        # utils.END_POSE_ENUM,
                        # #utils.EE_ENUM,
                        # #utils.VEL_ENUM,
                        # utils.THETA_VEC_ENUM,
                        ],

        # 'recur_obs_include': [
        #      utils.PAST_TASK_ARR_ENUM,
        #      utils.PAST_MJCOBS_ARR_ENUM
        # ],

        'cont_obs_include': [#utils.LIDAR_ENUM,
                        utils.MJC_SENSOR_ENUM,
                        # utils.PAST_MJCOBS_ENUM,
                        # utils.PAST_TARG_ENUM,
                        utils.TASK_ENUM,
                        # utils.PAST_RECUR_ENUM,
                        # utils.PAST_TASK_ENUM
                        # utils.PAST_TASK_ARR_ENUM,
                        # utils.PAST_MJCOBS_ARR_ENUM
                        # utils.PAST_TASK_ENUM,
                        # utils.PAST_POINT_ENUM,
                        # utils.ONEHOT_GOAL_ENUM
                        # utils.TASK_ENUM,
                        # utils.END_POSE_ENUM,
                        # #utils.EE_ENUM,
                        # #utils.VEL_ENUM,
                        # utils.THETA_VEC_ENUM,
                        ],

        # 'cont_recur_obs_include': [
        #     utils.PAST_RECUR_ENUM,
        # ],

        'prim_obs_include': [
                            #  utils.THETA_VEC_ENUM,
                            utils.MJC_SENSOR_ENUM,
                            # utils.PAST_TARG_ENUM,
                            # utils.PAST_RECUR_ENUM,
                            utils.PAST_TASK_ENUM
                            # utils.PAST_TASK_ENUM,
                            # utils.PAST_TASK_ARR_ENUM,
                            # utils.PAST_MJCOBS_ARR_ENUM,
                            # utils.PAST_VAL_ENUM,
                            # utils.PAST_TARG_ENUM,
                            # utils.ONEHOT_GOAL_ENUM
                             ],

        'cont_out_include': [utils.DEST_PRED],

        # 'prim_recur_obs_include': [
        #     utils.PAST_RECUR_ENUM,
        # ],

        'prim_out_include': list(FloorplanEnvWrapper().get_prim_choices().keys()),

        'sensor_dims': {
                # utils.OBJ_POSE_ENUM: 2,
                utils.DEST_PRED: 3,
                utils.PAST_ANG_ENUM: 1,
                utils.TARG_ENUM: 2,
                utils.PAST_TARG_ENUM: 2,
                utils.PAST_COUNT_ENUM: 1,
                utils.PAST_POINT_ENUM: 1,
                utils.PAST_VAL_ENUM: 1,
                utils.PAST_TASK_ENUM: 1,
                utils.PAST_TASK_ARR_ENUM: ROLLOUT_LEN + 1,
                utils.PAST_MJCOBS_ARR_ENUM: (ROLLOUT_LEN+1) * FloorplanEnvWrapper().observation_space.shape[0],
                utils.PAST_RECUR_ENUM: (ROLLOUT_LEN+1) + (ROLLOUT_LEN+1) * (FloorplanEnvWrapper().observation_space.shape[0]),
                # utils.LIDAR_ENUM: N_DIRS,
                utils.MJC_SENSOR_ENUM: FloorplanEnvWrapper().observation_space.shape[0],
                utils.IM_ENUM: 256 * 256 * 3,
                utils.PAST_MJCOBS_ENUM: FloorplanEnvWrapper().observation_space.shape[0],
                # utils.EE_ENUM: 2,
                # utils.END_POSE_ENUM: 2,
                # utils.GRIPPER_ENUM: 1,
                # utils.VEL_ENUM: 2,
                # utils.THETA_ENUM: 1,
                # utils.THETA_VEC_ENUM: 2,
                # utils.GRASP_ENUM: N_GRASPS,
                # utils.GOAL_ENUM: 2*no,
                # utils.ONEHOT_GOAL_ENUM: no*NUM_TARGS,
                # utils.INGRASP_ENUM: no,
                # utils.TRUETASK_ENUM: 2,
                # utils.TRUEOBJ_ENUM: no,
                # utils.TRUETARG_ENUM: len(prob.END_TARGETS),
                # utils.ATGOAL_ENUM: no,
                # utils.FACTOREDTASK_ENUM: len(list(prob.get_prim_choices().keys())),
                # utils.INIT_OBJ_POSE_ENUM: 2,
            },

        'hist_len': 2, ## see if this survives TAMPAGENT refactor
        ## document what these overriding methods need to do...
        'build_hist_info': build_hist_info,
        'build_aux_info': build_aux_info,
        'get_task_nums': get_task_nums,
        'skolem_populate_fcn': skolem_populate_fcn,
        'permute_hl': 1, ## see if this survives TAMPAGENT refactor
        # 'll_loss_fn': 'GaussianNLLLoss',
        # 'cont_loss_fn': F.l1_loss,
    }

    return config

config = refresh_config()
