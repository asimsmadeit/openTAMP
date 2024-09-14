NUM_OBJS = 1
NUM_TARGS = 1

from datetime import datetime
import os
import os.path

import numpy as np

import opentamp
import opentamp.policy_hooks.utils.policy_solver_utils as utils
from opentamp.core.util_classes.namo_grip_predicates import ATTRMAP
# from opentamp.pma.namo_grip_solver import NAMOSolverOSQP as NAMOSolver
from opentamp.pma.toy_solver import ToySolver
from opentamp.policy_hooks.rnn_gym_floorplan_agent import RnnGymFloorplanAgent
import opentamp.new_specs.floorplan_domain_belief.gym_prob as prob
from opentamp.policy_hooks.utils.file_utils import LOG_DIR
from opentamp.policy_hooks.observation_models import *

from opentamp.envs.floorplan_env import FloorplanEnvWrapper

import torch.nn.functional as F
from opentamp.policy_hooks.tamp_agent import ACTION_SCALE
from opentamp.policy_hooks.utils.policy_solver_utils import *

BASE_DIR = opentamp.__path__._path[0] +  '/policy_hooks/'
EXP_DIR = BASE_DIR + 'experiments/'

prob.NUM_OBJS = NUM_OBJS
prob.NUM_TARGS = NUM_TARGS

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

OBS_DIM = 7

## populating samples from plan to 
def sample_fill_method(path, plan, agent, x0, conditioned_targ):
    if len(path) > 19:
        path = path[:19]

    # Remove observation actions for easier imitation          
    active_anums = []
    for a_num in range(len(plan.actions)):
        active_anums.append(a_num)

    ## populate the sample with the entire plan
    # a_num = 0
    # plan.params['rob'].actions

    st = plan.actions[active_anums[0]].active_timesteps[0]
    tasks = agent.encode_plan(plan)

    for i in range(20):
        a_num_idx = min(i, len(plan.actions)-1)
        if a_num_idx > 0:
            # prior_st = plan.actions[active_anums[a_num_idx-1]].active_timesteps[0]
            # past_targ = plan.params['target1'].pose[:, prior_st]
            past_targ = np.array([3.0, 3.0])
            past_ang = np.arctan(np.array([past_targ[1]])/np.array([past_targ[0]])) \
                if not np.any(np.isnan(np.arctan(np.array([past_targ[1]])/np.array([past_targ[0]])))) \
                    else np.pi/2
            past_ang *= ACTION_SCALE
        else:
            past_targ = np.array([0., 0.])
            past_ang = np.array([0.])

        if a_num_idx <= len(conditioned_targ)-1:
            targ_pred = conditioned_targ[a_num_idx]
        else:
            targ_pred = plan.params['targ'].value[:,0]
        
        # targ_pred += np.array([np.cos(plan_angle), np.sin(plan_angle)])   ## target is 1 unit ahead of the current pose
        # targ_pred = np.array([3.0, 3.0])
        # targ_pred = np.concatenate([targ_pred, plan.params['rob'].theta[:, plan.actions[active_anums[a_num_idx]].active_timesteps[1]-1] % (2 * np.pi)])

        mjc_obs_array = []
        mjc_obs_array = torch.tensor([[0.]*OBS_DIM] + [list(s.get(MJC_SENSOR_ENUM)[-1,:]) for s in path])
        mjc_obs_array = torch.flatten(mjc_obs_array.T)
        mjc_obs_array = [x.item() for x in list(mjc_obs_array)]

        print('Targ pred: ', targ_pred)
        
        new_path, x0 = agent.run_action(plan, 
                    active_anums[a_num_idx], 
                    x0,
                    [np.array([0.0, 0.0,])], 
                    tasks[active_anums[a_num_idx]], 
                    st,
                    reset=True,
                    save=True, 
                    record=True,
                    hist_info=[len(path), 
                                past_ang, 
                                sum([1 if (s.task)[0] == 1 else 0 for s in path]),
                                sum([1 if (s.task)[0] == 0 else 0 for s in path]),
                                (path[-1].task)[0] if len(path) > 0 else -1.0,
                                [0.] + [s.task[0] for s in path],
                                mjc_obs_array],
                    aux_info=targ_pred)
        
        path.extend(new_path)

def rollout_fill_method(path, agent):
    if len(path) > 19:
        path = path[:19]

    mjc_obs_array = []
    mjc_obs_array = torch.tensor([[0.]*OBS_DIM] + [list(s.get(MJC_SENSOR_ENUM)[-1,:]) for s in path])
    mjc_obs_array = torch.flatten(mjc_obs_array.T)
    mjc_obs_array = [x.item() for x in list(mjc_obs_array)]
    
    agent.store_hist_info([len(path), 
                            np.array([0.]), 
                            sum([1.0 if s.task[0] == 1 else 0.0 for s in path]),
                            sum([1.0 if s.task[0] == 0 else 0.0 for s in path]),
                            (path[-1].task)[0],
                            [0.] + [s.task[0] for s in path],
                            mjc_obs_array]) if path \
    else agent.store_hist_info([len(path), np.array([0.]), 0, 0, -1.0, [0.], mjc_obs_array])

def skolem_populate_fcn(plan, repln=False):
    if not repln:
        plan.params['vantage'].value = plan.params['rob'].pose[:,0].copy().reshape((2, 1))
    else:
        plan.params['vantage'].value = plan.params['targ'].value.copy()
    
    # location skolem is the target


    # idx = None
    # for a_idx in range(len(plan.actions)):
    #     if plan.actions[a_idx] == 'move_avoid_to_end':
    #         idx = a_idx

    # belief_ts = plan.actions[plan.start].active_timesteps[0]

    # # if idx is None:
    # #     ## advance to nearest straight-line point that
    # #     diff_vec_obs = plan.params['obs1'].belief.samples[:,:,belief_ts].detach().numpy()

    # #     diff_vec_targ = plan.params['target1'].value[:,0]
    # #     min_norm_inner = None

    # #     for samp_idx in range(plan.params['obs1'].belief.samples.shape[0]):
    # #         normalized_inner_prod = np.dot(diff_vec_obs[samp_idx, :], diff_vec_targ) / (np.linalg.norm(diff_vec_targ)**2)
    # #         if normalized_inner_prod < 0:
    # #             dist = np.linalg.norm(diff_vec_obs[samp_idx, :])
    # #         elif normalized_inner_prod > 1:
    # #             dist = np.linalg.norm(plan.params['obs1'].belief.samples[:,:,-1].detach().numpy() - plan.params['target1'].value[:,0])
    # #         else:
    # #             dist = np.linalg.norm(diff_vec_obs[samp_idx, :] - normalized_inner_prod * diff_vec_targ)  ## residual norm! 

    # #         if not min_norm_inner or (normalized_inner_prod < min_norm_inner and dist < 1.0):
    # #             min_norm_inner = normalized_inner_prod

    # #     plan.params['softtarget1'].value = (np.array(min_norm_inner * diff_vec_targ - np.array([2.0, 0.0]))).reshape(-1, 1) ## stop short of the nearest point


    # # else:
    # for i in range(plan.actions[plan.start].active_timesteps[0], plan.horizon):
    #     if np.isnan(plan.params['pr2'].pose[:, i]).any():
    #         break
    #     else:
    #         is_collide = False
    #         for samp_idx in range(plan.params['obs1'].belief.samples.shape[0]):
    #             dist = np.linalg.norm(plan.params['obs1'].belief.samples[samp_idx,:,belief_ts] - plan.params['pr2'].pose[:, i])
    #             if dist < 2.0 and -1.5 < plan.params['pr2'].pose[1, i] < 1.5:
    #                 is_collide = True
    #                 break
    #         if is_collide:
    #             break
    # if i > 0:
    #     plan.params['softtarget1'].value = (plan.params['pr2'].pose[:,i-1]).reshape(-1, 1)
    # else:
    #     plan.params['softtarget1'].value = np.array([0.0, 0.0]).reshape(-1, 1)
    
    # # breakpoint()

    # print('Skolem Replan:', plan.params['softtarget1'].value)
    # print('Plan Start: ', plan.start)

def rollout_terminate_cond(task_idx):
    return task_idx == 0

def postproc_assumed_goal(new_goal):
    # new_goal['obs1'] = np.sign(new_goal['obs1']) * (np.abs(new_goal['obs1']) + np.array([3.0, 0.0]))
    # new_goal['target1'] = np.sign(new_goal['target1']) * (np.abs(new_goal['target1']) + np.array([8.0, 0.0]))
    pass

def refresh_config(no=NUM_OBJS, nt=NUM_TARGS):
    # cost_wp_mult = np.ones((3 + 2 * NUM_OBJS))
    prob.NUM_OBJS = no
    prob.NUM_TARGS = nt
    prob.N_GRASPS = N_GRASPS
    prob.FIX_TARGETS = True

    # print(opentamp.__path__._path[1])

    config = {
        'num_conds': NUM_CONDS,
        'solver_type': 'adam', #'rmsprop',
        'base_weight_dir': 'namo_',
        'max_sample_queue': 5e2,
        'max_opt_sample_queue': 10,
        'task_map_file': "policy_hooks/floorplan_task_mapping_belief",
        'prob': prob,
        'get_vector': prob.get_vector,
        'robot_name': 'pr2',
        'obj_type': 'can',
        'num_objs': no,
        'num_targs': nt,
        'attr_map': ATTRMAP,
        'agent_type': RnnGymFloorplanAgent,
        'gym_env_type': FloorplanEnvWrapper,
        'mp_solver_type': ToySolver,
        'll_solver_type': ToySolver,
        'meta_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_meta.json',
        'acts_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_acts.json',
        'prob_file': opentamp.__path__._path[0] + '/new_specs/floorplan_domain_belief/floorplan_prob.json',
        'observation_model': ParticleFilterTargetObservationModel,
        'n_dirs': N_DIRS,

        'state_include': [utils.STATE_ENUM],

        'obs_include': [#utils.LIDAR_ENUM,
                        utils.MJC_SENSOR_ENUM,
                        # utils.MJC_SENSOR_ENUM,
                        # utils.PAST_ANG_ENUM,
                        utils.TASK_ENUM,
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
                        # utils.PAST_ANG_ENUM,
                        utils.TASK_ENUM,
                        utils.PAST_RECUR_ENUM,
                        utils.PAST_TASK_ENUM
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

        'cont_recur_obs_include': [
            utils.PAST_RECUR_ENUM,
        ],

        'prim_obs_include': [
                            #  utils.THETA_VEC_ENUM,
                            utils.MJC_SENSOR_ENUM,
                            utils.PAST_RECUR_ENUM,
                            utils.PAST_TASK_ENUM
                            # utils.PAST_TASK_ENUM,
                            # utils.PAST_TASK_ARR_ENUM,
                            # utils.PAST_MJCOBS_ARR_ENUM,
                            # utils.PAST_VAL_ENUM,
                            # utils.PAST_TARG_ENUM,
                            # utils.ONEHOT_GOAL_ENUM
                             ],

        'cont_out_include': [utils.DEST_PRED],

        'prim_recur_obs_include': [
            utils.PAST_RECUR_ENUM,
        ],

        'prim_out_include': list(prob.get_prim_choices().keys()),

        'sensor_dims': {
                # utils.OBJ_POSE_ENUM: 2,
                utils.DEST_PRED: 2,
                utils.PAST_ANG_ENUM: 1,
                utils.TARG_ENUM: 2,
                utils.PAST_TARG_ENUM: 2,
                utils.PAST_COUNT_ENUM: 1,
                utils.PAST_POINT_ENUM: 1,
                utils.PAST_VAL_ENUM: 1,
                utils.PAST_TASK_ENUM: 1,
                utils.PAST_TASK_ARR_ENUM: 20,
                utils.PAST_MJCOBS_ARR_ENUM: 20 * FloorplanEnvWrapper().observation_space.shape[0],
                utils.PAST_RECUR_ENUM: 20 + 20 * FloorplanEnvWrapper().observation_space.shape[0],
                # utils.LIDAR_ENUM: N_DIRS,
                utils.MJC_SENSOR_ENUM: FloorplanEnvWrapper().observation_space.shape[0],
                utils.IM_ENUM: 256 * 256 * 3,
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

        'visual': False,
        'time_limit': TIME_LIMIT,
        'success_to_replace': 1,
        'steps_to_replace': no * 50,
        'curric_thresh': -1,
        'n_thresh': -1,
        'expand_process': False,
        # 'num_filters': [8, 8],
        # 'filter_sizes': [8, 8],
        'descr': '',
        'her': False,
        'prim_decay': 0.95,
        'prim_first_wt': 1e1,
        'sample_fill_method': sample_fill_method,
        'rollout_fill_method': rollout_fill_method,
        'rollout_terminate_cond': rollout_terminate_cond,
        'postproc_assumed_goal': postproc_assumed_goal,
        'skolem_populate_fcn': skolem_populate_fcn,
        # 'll_loss_fn': 'GaussianNLLLoss',
        # 'cont_loss_fn': F.l1_loss,
    }

    #config['prim_obs_include'].append(utils.EE_ENUM)
    # for o in range(no):
    #     config['sensor_dims'][utils.OBJ_DELTA_ENUMS[o]] = 2
    #     config['sensor_dims'][utils.OBJ_ENUMS[o]] = 2
    #     config['sensor_dims'][utils.TARG_ENUMS[o]] = 2
    #     config['sensor_dims'][utils.TARG_DELTA_ENUMS[o]] = 2
    #     config['prim_obs_include'].append(utils.OBJ_DELTA_ENUMS[o])
    #     #config['prim_obs_include'].append(utils.OBJ_ENUMS[o])
    #     #config['prim_obs_include'].append(utils.TARG_ENUMS[o])
    #     config['prim_obs_include'].append(utils.TARG_DELTA_ENUMS[o])
    return config

config = refresh_config()
