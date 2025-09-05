from opentamp.envs.floorplan_env_oneroom import FloorplanEnvOneroom
from opentamp.envs.floorplan_env_tworoom_new import FloorplanEnvTworoom
from opentamp.envs.floorplan_env_fourroom_new import FloorplanEnvFourroom, FloorplanEnvFourroomSixMode
from opentamp.envs.floorplan_env_nineroom_new import FloorplanEnvNineRoom, FloorplanEnvNineRoomRandomizeFloorplan
from opentamp.minimal_tamp.env import NavEnv, NavEnvTworoom, NavEnvFourroom, NavEnvNineRoom, NavEnvNineRoomRandomFloorplan
from opentamp.minimal_tamp.custom_plan_logic import SimpleNavCustomPlanLogic, RandomFloorplanNavCustomPlanLogic
from opentamp.minimal_tamp.custom_rollout_logic import SimpleNavCustomRolloutLogicOneRoom, RandomFloorplanNavCustomRolloutLogic
import torch.nn as nn
import torch
import math
import numpy as np
from collections import OrderedDict
from opentamp.minimal_tamp.model_utils import CrossEntropyLSTMNet, MSELSTMNet, MSELSTMNetMinLoss, SimpleNetMSE, ImageVecLSTMNetCrossEntropy, ImageVecLSTMNetMinLoss, ImageVecMLPNetMSE, ImageVecMaxPoolNetCrossEntropy, ImageVecMaxPoolNetMinLoss

def get_plan_ctx(env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
    belief_dict = OrderedDict()
    x0_particles = env.get_state()[-10000:].reshape(5000, 2)
    belief_dict["rob"] = x0_particles
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    active_rooms = ['room' + str(room) for room in env.active_rooms]
    return NavEnvNineRoomRandomFloorplan(x0=env.get_state(), belief_dict=belief_dict, trajectory=trajectory, model_save_path=model_save_path, acts=acts, config=config, model_locks=model_locks, device=device, active_rooms=active_rooms)
    # if IS_TWOROOM:
    #     return NavEnvTworoom(x0=env.get_state(), belief_dict=belief_dict, trajectory=trajectory, model_save_path=model_save_path, acts=acts, config=config, model_locks=model_locks, device=device)
    # else:
    #     return NavEnv(x0=env.get_state(), belief_dict=belief_dict, trajectory=trajectory, model_save_path=model_save_path, acts=acts, config=config, model_locks=model_locks, device=device)

config = {
    'trial_name': 'sample_grid_belief_synthetic_nineroom',
    'domain_file': 'minimal_tamp/sample_belief_domain_tworoom/sample_belief_meta.json',
    'acts_file': 'minimal_tamp/sample_belief_domain_tworoom/sample_belief_acts.json',
    'problem_file': 'minimal_tamp/sample_belief_domain_tworoom/sample_belief_prob_nineroom.json',
    # Reroute simulator to FourRoom gym env
    'sim_cls': FloorplanEnvNineRoomRandomizeFloorplan,
    'pln_ctx_method': get_plan_ctx,
    'custom_plan_logic_cls': RandomFloorplanNavCustomPlanLogic,
    'custom_rollout_logic_cls': RandomFloorplanNavCustomRolloutLogic,
    'model_dict': {
        'hl': ImageVecLSTMNetCrossEntropy((3, 64, 64), 3, 3),
        'hl_param_navigate_to_vantage_and_observe': ImageVecLSTMNetMinLoss((3, 64, 64), 3, 2),
        'hl_param_navigate_to_target': ImageVecLSTMNetMinLoss((3, 64, 64), 3, 2),
        'hl_param_navigate_to_other_room': ImageVecLSTMNetMinLoss((3, 64, 64), 3, 2),
        'navigate_to_vantage_and_observe': ImageVecMLPNetMSE((3, 64, 64), 5, 2),
        'navigate_to_target': ImageVecMLPNetMSE((3, 64, 64), 5, 2),
        'navigate_to_other_room': ImageVecMLPNetMSE((3, 64, 64), 5, 2),
    },
    # Experiment control parameters
    'num_plan_servers': 16,
    'num_rollout_servers': 8,
    'time_before_train': 30 * 60,      # seconds
    'time_before_rollout': 35 * 60,    # seconds
    'total_run_time': 60 * 60,         # seconds
    'recur_hl': True,
    'use_cuda_if_avail': True,        # Whether to use CUDA if available
    'num_gpu': 2,
    # Training parameters
    'batch_size': 16,                 # Batch size for training
    'learning_rate': 0.00001,
    'separate_hl_param': True,
    'img_prefix': 3 * 64 * 64
}

def get_config():
    return config 