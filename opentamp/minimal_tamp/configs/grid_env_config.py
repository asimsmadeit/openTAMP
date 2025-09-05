from opentamp.envs.floorplan_env_oneroom import FloorplanEnvOneroom
from opentamp.envs.floorplan_env_tworoom_new import FloorplanEnvTworoom, FloorplanEnvTworoomSixMode
from opentamp.envs.floorplan_env_fourroom_new import FloorplanEnvFourroom
from opentamp.minimal_tamp.env import NavEnv, NavEnvTworoom
from opentamp.minimal_tamp.custom_plan_logic import SimpleNavCustomPlanLogic
from opentamp.minimal_tamp.custom_rollout_logic import SimpleNavCustomRolloutLogicOneRoom
import torch.nn as nn
import torch
import math
import numpy as np
from collections import OrderedDict
from opentamp.minimal_tamp.model_utils import (
    CrossEntropyLSTMNet,
    MSELSTMNet,
    MSELSTMNetMinLoss,
    SimpleNetMSE,
    ImageVecLSTMNetCrossEntropy,
    ImageVecLSTMNetMSE,
    ImageVecMLPNetMSE,
    ImageVecMaxPoolNetCrossEntropy,
    ImageVecMaxPoolNetMinLoss,
    ImagePairVecLSTMNetCrossEntropy,
    ImagePairVecLSTMNetMSE,
    ImagePairVecMLPNetMSE
)

IS_TWOROOM = True

def get_plan_ctx(env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
    belief_dict = OrderedDict()
    x0_particles = env.get_state()[-10000:].reshape(5000, 2)
    belief_dict["rob"] = x0_particles
    device = "cpu"

    if IS_TWOROOM:
        return NavEnvTworoom(x0=env.get_state(), belief_dict=belief_dict, trajectory=trajectory, model_save_path=model_save_path, acts=acts, config=config, model_locks=model_locks, device=device)
    else:
        return NavEnv(x0=env.get_state(), belief_dict=belief_dict, trajectory=trajectory, model_save_path=model_save_path, acts=acts, config=config, model_locks=model_locks, device=device)

config = {
    'trial_name': 'sample_grid_belief_maxpool_longrun',
    'domain_file': 'minimal_tamp/sample_belief_domain_tworoom/sample_belief_meta.json' if IS_TWOROOM else 'minimal_tamp/sample_belief_domain/sample_belief_meta.json',
    'acts_file': 'minimal_tamp/sample_belief_domain_tworoom/sample_belief_acts.json' if IS_TWOROOM else 'minimal_tamp/sample_belief_domain/sample_belief_acts.json',
    'problem_file': 'minimal_tamp/sample_belief_domain_tworoom/sample_belief_prob.json' if IS_TWOROOM else 'minimal_tamp/sample_belief_domain/sample_belief_prob.json',
    'sim_cls': FloorplanEnvTworoom if IS_TWOROOM else FloorplanEnvOneroom,
    'pln_ctx_method': get_plan_ctx,
    'custom_plan_logic_cls': SimpleNavCustomPlanLogic,
    'custom_rollout_logic_cls': SimpleNavCustomRolloutLogicOneRoom,
    'model_dict': {
        'hl': ImagePairVecLSTMNetCrossEntropy((3, 64, 64), 5, 5),
        'hl_param_navigate_to_vantage_and_observe': ImagePairVecLSTMNetMSE((3, 64, 64), 5, 2),
        'hl_param_navigate_to_found_target': ImagePairVecLSTMNetMSE((3, 64, 64), 5, 2),
        'hl_param_navigate_to_unfound_target': ImagePairVecLSTMNetMSE((3, 64, 64), 5, 2),
        'hl_param_navigate_to_other_room': ImagePairVecLSTMNetMSE((3, 64, 64), 5, 2),
        'hl_param_no-op': ImagePairVecLSTMNetMSE((3, 64, 64), 5, 2),
        'navigate_to_vantage_and_observe': ImagePairVecMLPNetMSE((3, 64, 64), 7, 2),
        'navigate_to_found_target': ImagePairVecMLPNetMSE((3, 64, 64), 7, 2),
        'navigate_to_unfound_target': ImagePairVecMLPNetMSE((3, 64, 64), 7, 2),
        'navigate_to_other_room': ImagePairVecMLPNetMSE((3, 64, 64), 7, 2),
        'no-op': ImagePairVecMLPNetMSE((3, 64, 64), 7, 2),
    } if IS_TWOROOM else {
        'hl': ImageVecLSTMNetCrossEntropy((3, 64, 64), 3, 2),
        'hl_param_navigate_to_vantage_and_observe': ImageVecLSTMNetMSE((3, 64, 64), 3, 2),
        'hl_param_navigate_to_target': ImageVecLSTMNetMSE((3, 64, 64), 3, 2),
        'navigate_to_vantage_and_observe': ImageVecMLPNetMSE((3, 64, 64), 5, 2),
        'navigate_to_target': ImageVecMLPNetMSE((3, 64, 64), 5, 2),
    },
    # Experiment control parameters
    'num_plan_servers': 64,
    'num_rollout_servers': 8,
    'time_before_train': 10 * 60,      # seconds
    'time_before_rollout': 15 * 60,    # seconds
    'time_before_feedback': 60 * 60,  # seconds
    'total_run_time': 120 * 60,         # seconds
    'recur_hl': True,
    'use_cuda_if_avail': True,        # Whether to use CUDA if available
    'num_gpu': 2,
    # Training parameters
    'batch_size': 16,                 # Batch size for training
    'learning_rate': 0.00001, 
    'separate_hl_param': True,
    'img_prefix': 3 * 64 * 64 * 2,
    'num_rollouts': 20
}

def get_config():
    return config