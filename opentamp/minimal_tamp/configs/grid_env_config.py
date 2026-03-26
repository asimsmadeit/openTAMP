from opentamp.envs.floorplan_env_oneroom import FloorplanEnvOneroom
from opentamp.envs.floorplan_env_tworoom_new import FloorplanEnvTworoom, FloorplanEnvTworoomSixMode, FloorplanEnvTworoomIcon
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
    ImagePairVecMLPNetMSE,
    ImagePairVecFusionLSTMNetCrossEntropy,
    ImagePairVecFusionLSTMNetMSE,
    ImagePairVecFusionMLPNetMSE
)

IS_TWOROOM = True

def get_plan_ctx(env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
    belief_dict = OrderedDict()
    state = env.get_state()
    # Extract particles (last 10000 entries -> 5000 x 2)
    x0_particles_all = state[-10000:].reshape(5000, 2)
    # Extract has_seen mask from the 5000 entries immediately before particles
    seen_mask = state[-(10000 + 5000):-10000]
    # Keep only particles whose corresponding mask value == 0 (i.e., unseen)
    seen_target = False
    for i in range(5000):
        if np.linalg.norm(x0_particles_all[i] - env.target) < 0.1 and seen_mask[i] == 1:
            seen_target = True
            x0_particles = np.array([env.target.copy()] * 5000) # become certain of target location, at the true location
            break
    if not seen_target:
        if seen_mask.shape[0] == 5000:
            unseen_mask = (seen_mask == 0)
            if np.any(unseen_mask):
                unseen_particles = x0_particles_all[unseen_mask]
                n = unseen_particles.shape[0]
                if n == 0:
                    x0_particles = x0_particles_all
                elif n < 5000:
                    idx = np.random.randint(0, n, size=5000)
                    x0_particles = unseen_particles[idx]
                elif n > 5000:
                    idx = np.random.choice(n, size=5000, replace=False)
                    x0_particles = unseen_particles[idx]
                else:
                    x0_particles = unseen_particles
            else:
                x0_particles = x0_particles_all
        else:
            x0_particles = x0_particles_all
    belief_dict["rob"] = x0_particles
    device = "cpu"

    if IS_TWOROOM:
        ctx = NavEnvTworoom(x0=env.get_state(), belief_dict=belief_dict, trajectory=trajectory, model_save_path=model_save_path, acts=acts, config=config, model_locks=model_locks, device=device)
    else:
        ctx = NavEnv(x0=env.get_state(), belief_dict=belief_dict, trajectory=trajectory, model_save_path=model_save_path, acts=acts, config=config, model_locks=model_locks, device=device)
    try:
        if trajectory is not None and isinstance(trajectory, dict):
            setattr(ctx, 'inputs_for_earliest_fail_event', trajectory.get('inputs_for_earliest_fail_event', None))
    except Exception:
        pass
    return ctx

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
        'hl': ImagePairVecFusionLSTMNetCrossEntropy((3, 64, 64), 8, 6, action_count=4, param_count=2, task_change_dim=0),
        'hl_param_navigate_to_vantage_and_observe': ImagePairVecFusionLSTMNetMSE((3, 64, 64), 8, 2, task_change_dim=0),
        'hl_param_navigate_to_found_target': ImagePairVecFusionMLPNetMSE((3, 64, 64), 8, 2),
        'hl_param_navigate_to_unfound_target': ImagePairVecFusionMLPNetMSE((3, 64, 64), 8, 2),
        'hl_param_navigate_to_other_room': ImagePairVecFusionLSTMNetMSE((3, 64, 64), 8, 2, task_change_dim=0),
        'navigate_to_vantage_and_observe': ImagePairVecFusionMLPNetMSE((3, 64, 64), 10, 2),
        'navigate_to_found_target': ImagePairVecFusionMLPNetMSE((3, 64, 64), 10, 2),
        'navigate_to_unfound_target': ImagePairVecFusionMLPNetMSE((3, 64, 64), 10, 2),
        'navigate_to_other_room': ImagePairVecFusionMLPNetMSE((3, 64, 64), 10, 2),
    } if IS_TWOROOM else {
        'hl': ImageVecLSTMNetCrossEntropy((3, 64, 64), 3, 2),
        'hl_param_navigate_to_vantage_and_observe': ImageVecLSTMNetMSE((3, 64, 64), 3, 2),
        'hl_param_navigate_to_target': ImageVecLSTMNetMSE((3, 64, 64), 3, 2),
        'navigate_to_vantage_and_observe': ImageVecMLPNetMSE((3, 64, 64), 5, 2),
        'navigate_to_target': ImageVecMLPNetMSE((3, 64, 64), 5, 2),
    },
    # Experiment control parameters
    'num_plan_servers': 16,
    'num_rollout_servers': 8,
    'time_before_train': 25 * 60,      # seconds
    'time_before_rollout': 30 * 60,    # seconds
    'time_before_feedback': 35 * 60,  # seconds
    'total_run_time': 180 * 60,         # seconds
    'recur_hl': True,
    'vararg_config': [4,2],
    'use_cuda_if_avail': True,        # Whether to use CUDA if available
    'num_gpu': 2,
    # Training parameters
    'batch_size': 64,                 # Batch size for training
    'batch_size_recur': 8,
    'learning_rate': 0.00001, 
    'separate_hl_param': True,
    'img_prefix': 3 * 64 * 64 * 2,
    'num_rollouts': 20
}

def get_config():
    return config
