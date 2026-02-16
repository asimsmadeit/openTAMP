"""
ProcTHOR test configuration for running a simple plan and generating a GIF.
"""
from ai2thor.controller import Controller
import prior
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (no GUI)
import numpy as np
from collections import OrderedDict
from opentamp.minimal_tamp.env import ProcthorEnv
from opentamp.minimal_tamp.custom_plan_logic import SimpleNavCustomPlanLogic, ProcthorCustomPlanLogic, FullyObservedNavCustomPlanLogic
from opentamp.minimal_tamp.custom_rollout_logic import ProcthorCustomRolloutLogic
from opentamp.envs.procthor_gym_env import ProcthorGymEnv 
from shapely.geometry import Polygon, Point as ShapelyPoint

# Patch produce_plan to use ProcTHOR version
import sys
from opentamp.minimal_tamp.procthor_tamp import rollout_procthor
# Monkey-patch the produce_plan in the rollout module
sys.modules['opentamp.minimal_tamp.rollout'].produce_plan = rollout_procthor.produce_plan

def get_plan_ctx(env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
    """Create planning context - reuse existing ProcthorEnv and set attributes."""
    pln_ctx = env.procthor_env
    pln_ctx.config = config
    pln_ctx.acts = acts
    pln_ctx.trajectory = trajectory
    pln_ctx.model_save_path = model_save_path
    pln_ctx.model_locks = model_locks
    pln_ctx.device = "cpu"  # ProcTHOR doesn't need GPU
    if not hasattr(pln_ctx, 'obs_hist') or pln_ctx.obs_hist is None:
        pln_ctx.obs_hist = []
    
    # Validate grid_origin - if it contains NaN, set to None
    if pln_ctx.grid_origin is not None:
        try:
            grid_origin_arr = np.array(pln_ctx.grid_origin)
            if np.any(np.isnan(grid_origin_arr)):
                print(f"[GET_PLAN_CTX] WARNING: grid_origin contains NaN, setting to None")
                pln_ctx.grid_origin = None
        except (TypeError, ValueError):
            print(f"[GET_PLAN_CTX] WARNING: grid_origin is invalid, setting to None")
            pln_ctx.grid_origin = None
    
    return pln_ctx


config = {
    'trial_name': 'procthor_test',
    'domain_file': 'minimal_tamp/procthor_sample_domain/procthor_fully_observed_meta.json',
    'acts_file': 'minimal_tamp/procthor_sample_domain/procthor_fully_observed_acts.json',
    'problem_file': 'minimal_tamp/procthor_sample_domain/procthor_fully_observed_prob.json',
    'sim_cls': ProcthorGymEnv,  # Gym wrapper for ProcthorEnv
    'pln_ctx_method': get_plan_ctx,
    'custom_plan_logic_cls': ProcthorCustomPlanLogic,
    'custom_rollout_logic_cls': ProcthorCustomRolloutLogic,
    'model_dict': {},  # Empty for plan-only mode
    # Experiment control parameters
    'num_plan_servers': 1,
    'num_rollout_servers': 0,
    'time_before_train': 1 * 60,
    'time_before_rollout': 2 * 60,
    'time_before_feedback': 3 * 60,
    'total_run_time': 5 * 60,
    'recur_hl': False,
    'use_cuda_if_avail': False,
    'num_gpu': 0,
    'batch_size': 16,
    'learning_rate': 0.00001,
    'separate_hl_param': True,
    'img_prefix': None,
    'num_rollouts': 1
}

def get_config():
    return config

