import torch
import sys
from torch.utils.data import Dataset, DataLoader
import numpy as np
import threading
import queue
import os
import time
import random
import copy
import matplotlib.pyplot as plt
from collections import OrderedDict, deque
import torch.nn as nn
from opentamp.minimal_tamp.rollout import produce_plan, produce_symbolic_plan, BACKWARD_SAMPLE, BUFFER_SIZE
from opentamp.minimal_tamp.custom_rollout_logic import HL_PARAM_CHANGE_THRESH
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
import pickle
import glob
import json
import importlib
import multiprocessing as mp
from multiprocessing import shared_memory as _mp_shm
import gc
gc.set_threshold(120, 5, 5) # eager garbage collection
from multiprocessing.managers import SyncManager
mp.set_start_method('spawn', force=True)

MAX_POLICY_HORIZON = 20
MAX_POLICY_TIMESTEP = 200
GLOBAL_MEMORY_FRACTION_TRAINING_HL = 1.0
GLOBAL_MEMORY_FRACTION_TRAINING_LL = 0.1
GLOBAL_MEMORY_FRACTION_ROLLOUT_HL = 0.1
GLOBAL_MEMORY_FRACTION_ROLLOUT_LL = 0.05
CLASS_REBALANCE = True
NORMALIZE_ACTIONS = True
DEBUG = False
CYCLE_MIN_LENGTH = 10
TIME_TO_WARMUP = 30 * 60
FINAL_PROB_USE_TRAJECTORY = 0.8
PROB_FAILURE_FEEDBACK = 1.0
NO_NORM_VEC = False

# min vs max value for training
MIN_TRAIN_UPDATES_PER_MIN = 25
MAX_WRITE_UPDATES_PER_MIN = 75

ADD_NOOP = False

print('BACKWARD_SAMPLE', BACKWARD_SAMPLE)

def load_all_policy_normalizations(model_save_path):
    norm_means = {}
    norm_stds = {}
    mean_files = glob.glob(os.path.join(model_save_path, 'state_mean_*.npy'))
    for mean_file in mean_files:
        policy_name = os.path.basename(mean_file)[len('state_mean_'):-4]
        std_file = os.path.join(model_save_path, f'state_std_{policy_name}.npy')
        if os.path.exists(std_file):
            norm_means[policy_name] = np.load(mean_file)
            norm_stds[policy_name] = np.load(std_file)
    return norm_means, norm_stds

def load_all_action_normalizations(model_save_path):
    """Load per-policy action normalization stats (means/stds) saved by datasets."""
    act_means = {}
    act_stds = {}
    mean_files = glob.glob(os.path.join(model_save_path, 'action_mean_*.npy'))
    for mean_file in mean_files:
        policy_name = os.path.basename(mean_file)[len('action_mean_'):-4]
        std_file = os.path.join(model_save_path, f'action_std_{policy_name}.npy')
        if os.path.exists(std_file):
            act_means[policy_name] = np.load(mean_file)
            act_stds[policy_name] = np.load(std_file)
    return act_means, act_stds

def is_recurrent_model(model):
    """Return True if the model contains recurrent/sequence modules we handle."""
    try:
        for module in model.modules():
            if isinstance(module, (nn.LSTM, nn.Transformer, nn.TransformerEncoder, nn.TransformerDecoder)):
                return True
    except Exception:
        pass
    return False

def rollout_policy_hlrepredict(config, model_save_path, acts, env, idx=0, animate_path=None, recur_hl=False, return_frames=False, model_locks=None, separate_hl_param=False, device_id=None):
    """
    Executes a learned policy in the environment, but while repredicting the high-level action at every timestep
    
    This function:
    1. Loads trained models
    2. Executes the hierarchical policy
    3. Renders and saves frames
    4. Computes success statistics
    
    Args:
        config: Configuration dictionary
        model_save_path: Path to saved model weights
        acts: List of available action types
        idx: Rollout index (default: 0)
        animate_path: Path to save animation (default: None)
        recur_hl: Whether to use recurrent high-level policy (default: False)
        return_frames: Whether to return rendered frames (default: False)
        model_locks: Dictionary of locks for each model
        separate_hl_param: Whether to use separate hl_param policies per action
        device_id: Optional CUDA device index to use
        
    Returns:
        tuple: (observations, actions, states, is_success, stats_dict, frames)
            - observations: List of observations
            - actions: List of actions
            - states: List of environment states
            - is_success: Whether the rollout was successful
            - stats_dict: Dictionary of statistics
            - frames: List of rendered frames (if return_frames is True)
    """
    custom_rollout_logic = config['custom_rollout_logic_cls']()
    observation, _ = env.reset()

    use_cuda = config.get('use_cuda_if_avail', True)
    if use_cuda and torch.cuda.is_available():
        if device_id is not None:
            device = torch.device(f"cuda:{device_id}")
            try:
                if is_recurrent_model(loaded_models['hl']):
                    torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_ROLLOUT_HL, device=device_id)
                else:
                    torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_ROLLOUT_LL, device=device_id)
            except Exception:
                pass
        else:
            device = torch.device("cuda")
            try:
                if is_recurrent_model(loaded_models['hl']):
                    torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_ROLLOUT_HL, device=0)
                else:
                    torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_ROLLOUT_LL, device=0)
            except Exception:
                pass
    else:
        device = torch.device("cpu")
    
    # Initialize variables for rollout
    save_frames = bool(animate_path) or return_frames
    frames = [env.render()] if save_frames else None
    frame_count = 1
    states = [env.get_state()]
    observations = []
    actions = []
    act_hor = 20
    # HL input ring buffer to avoid per-step vstack churn
    acts_len = len(acts)
    try:
        obs_len = int(len(observation))
    except Exception:
        obs_len = int(np.asarray(observation).shape[0])
    feat_dim = obs_len + acts_len + 2 + 2
    state_buffer = np.empty((BUFFER_SIZE, feat_dim), dtype=np.float32)
    buf_len = 0  # number of valid rows in buffer (<= BUFFER_SIZE)
    buf_next = 0  # next write index (ring)
    hl_param_per_ts = [np.array([0.0, 0.0])]
    past_task_param = np.array([0.0, 0.0])
    past_action = np.array([0.0, 0.0])
    act_per_ts = ["Initial State"]
    hl_actions_per_ts = []
    hl_selected_objects_per_ts = []
    past_acts_list_idx_onehot = np.zeros(len(acts), dtype=np.float32)
    hl_hidden_cell_tuple = None
    hl_param_hidden_cell_tuple = None
    prev_hl_action_idx = None
    last_hl_action_change = False
    # Buffer to store history of HL attention pre-softmax context logits (per-step rows)
    hl_context_logits_history = []
    # Track timesteps where incorrect task is detected
    incorrect_task_timesteps = []
    
    norm_means, norm_stds = load_all_policy_normalizations(model_save_path)
    act_means, act_stds = load_all_action_normalizations(model_save_path)

    loaded_models = {}

    if separate_hl_param:
        act_names = acts + ['hl'] + ['hl_param_' + act for act in acts]
    else:
        act_names = acts + ['hl', 'hl_param']

    for pol_name in act_names:
        lock = model_locks[pol_name] if model_locks else threading.Lock()
        with lock:
            loaded_models[pol_name] = copy.deepcopy(config['model_dict'][pol_name]) # copy the original model 
            loaded_models[pol_name].load_state_dict(torch.load(os.path.join(model_save_path, f"{pol_name}_model.pt"), map_location=device))
            loaded_models[pol_name].to(device)
            loaded_models[pol_name].eval()  # Set to evaluation mode

    # Track final-step policy observation inputs
    last_hl_input = None
    last_hl_param_input = None
    last_ll_obs = None
    last_ll_policy_name = None
    last_hl_selected_objects = None

    try:
        cond_dict = env.get_cond_dict()
    except Exception:
        cond_dict = None
    prev_action_name = None
    prev_hl_param = None
    post_true_count_since_action_change = 0
    earliest_fail_idx = None
    earliest_event_idx = None
    earliest_event_state = None
    earliest_event_observation = None
    earliest_event_reason = None
    # Track raw policy inputs per step and for earliest event
    curr_hl_input_raw = None
    curr_hl_param_input_raw = None
    curr_ll_input_raw = None
    earliest_hl_input = None
    earliest_hl_param_input = None
    earliest_ll_input = None
    earliest_ll_policy_name = None
    earliest_pending_ll = False
    earliest_hl_param_pred = None
    earliest_hl_action_name = None
    earliest_hl_selected_objects = None
    action_change_history = []
    # Track precondition failures for current action
    current_action_start_pre_failed = False
    current_action_start_timestep = None

    # Rollout using the learned model
    episode_start_time = time.time()
    earliest_success_time = None
    earliest_success_idx = None
    for t in range(MAX_POLICY_TIMESTEP):
        # HL normalization
        hl_policy_name = 'hl'
        past_task_object_onehot = np.zeros(2, dtype=np.float32)
        if last_hl_selected_objects is not None:
            past_task_object_onehot[int(last_hl_selected_objects[0])] = 1.0
        concat_vec = np.concatenate([observation, past_acts_list_idx_onehot, past_task_param, past_task_object_onehot])
        # if hl_policy_name in norm_means and hl_policy_name in norm_stds:
        #     concat_vec_norm = (concat_vec - norm_means[hl_policy_name]) / (norm_stds[hl_policy_name])
        # else:
        #     concat_vec_norm = concat_vec
        hl_obs_tensor = torch.FloatTensor(concat_vec).unsqueeze(0).to(device)
        last_hl_input = concat_vec.copy()
        # Write HL input to ring buffer (avoid list growth + vstack)
        try:
            state_buffer[buf_next, :feat_dim] = concat_vec
        except Exception:
            # Fallback cast on rare dtype mismatch
            state_buffer[buf_next, :feat_dim] = np.asarray(concat_vec, dtype=np.float32)
        buf_next = (buf_next + 1) % BUFFER_SIZE
        buf_len = BUFFER_SIZE if buf_len + 1 > BUFFER_SIZE else buf_len + 1

        # Get action from model # TODO make hierarchical
        with torch.no_grad():
            # Build sequence from ring buffer (at most two slices; no per-step vstack over Python list)
            eff_len = buf_len
            if eff_len > 0:
                start = (buf_next - eff_len) % BUFFER_SIZE
                if start + eff_len <= BUFFER_SIZE:
                    stacked_view = state_buffer[start:start+eff_len]
                else:
                    part1 = state_buffer[start:]
                    part2 = state_buffer[:(start + eff_len) % BUFFER_SIZE]
                    stacked_view = np.concatenate((part1, part2), axis=0)
                # Take independent snapshot for logging/stability
                if stacked_view.base is state_buffer:
                    stacked_states = stacked_view.copy()
                else:
                    stacked_states = stacked_view
                if BACKWARD_SAMPLE:
                    stacked_states = stacked_states[::-1]
            else:
                stacked_states = np.empty((0, feat_dim), dtype=np.float32)

            # Normalized sequence and last-step tensors for HL
            if hl_policy_name in norm_means and hl_policy_name in norm_stds:
                hl_seq = (stacked_states - norm_means[hl_policy_name]) / (norm_stds[hl_policy_name])
                hl_last = (concat_vec - norm_means[hl_policy_name]) / (norm_stds[hl_policy_name])
            else:
                hl_seq = stacked_states
                hl_last = concat_vec

            hl_seq_tensor = torch.FloatTensor(hl_seq).unsqueeze(0).to(device)  # [1, T, D]
            hl_last_tensor = torch.FloatTensor(hl_last).unsqueeze(0).to(device)  # [1, D]

            # Raw HL input (unnormalized) for logging (already an independent snapshot)
            curr_hl_input_raw = stacked_states

            # Choose recurrent vs non-recurrent invocation
            hl_pass = torch.FloatTensor(concat_vec).unsqueeze(0).to(device) if last_hl_action_change else None
            if is_recurrent_model(loaded_models['hl']):
                hl_action, hl_hidden_cell_tuple = loaded_models['hl'].predict_as_discrete(
                    hl_seq_tensor[-1:], hidden_cell_tuple=hl_hidden_cell_tuple, return_tuple=True, should_pass_hidden_up=hl_pass
                )
            else:
                # Non-recurrent: pass only the final element of the sequence
                hl_action = loaded_models['hl'].predict_as_discrete(hl_last_tensor)
            # Handle possible list output: [action_idx, selected_obj_1, selected_obj_2, ...]
            hl_selected_objects = []
            if isinstance(hl_action, (list, tuple)):
                flat = list(hl_action)
            else:
                arr = np.asarray(hl_action)
                if arr.ndim == 0:
                    flat = [arr.item()]
                else:
                    flat = arr.flatten().tolist()
            selected_action = flat[0]
            hl_selected_objects_raw = flat[1:] if len(flat) > 1 else []
            action_change_from_prev = (prev_hl_action_idx is not None and int(selected_action) != int(prev_hl_action_idx))
            prev_hl_action_idx = int(selected_action)
            
            # Convert selected_action to int
            try:
                hl_action = selected_action.squeeze().detach().cpu().numpy()
            except Exception:
                hl_action = int(selected_action.item())
            
            for obj in hl_selected_objects_raw:
                try:
                    obj = obj.squeeze().detach().cpu().numpy()
                except Exception:
                    obj = int(obj.item())
                hl_selected_objects.append(obj)
            
            # Remember this step's HL-selected objects
            try:
                last_hl_selected_objects = list(hl_selected_objects)
            except Exception:
                last_hl_selected_objects = hl_selected_objects
            
            if separate_hl_param: # proceed with hl_param
                hl_param_policy_name = 'hl_param_' + acts[hl_action]
                if hl_action < len(acts):
                    # Capture unnormalized input for logging
                    try:
                        last_hl_param_input = stacked_states
                    except Exception:
                        last_hl_param_input = None
                    # Raw HL_PARAM input (unnormalized)
                    curr_hl_param_input_raw = stacked_states
                    if hl_param_policy_name in norm_means and hl_param_policy_name in norm_stds:
                        hl_param_seq = (stacked_states - norm_means[hl_param_policy_name]) / (norm_stds[hl_param_policy_name])
                        hl_param_last = (stacked_states[-1] - norm_means[hl_param_policy_name]) / (norm_stds[hl_param_policy_name])
                    else:
                        hl_param_seq = stacked_states
                        hl_param_last = stacked_states[-1]
                    
                    action_name = acts[hl_action]
                    task_changed = (prev_action_name is not None and action_name != prev_action_name)

                    # Recurrent vs non-recurrent hl_param policy
                    hlp_pass = torch.FloatTensor(stacked_states[-1]).unsqueeze(0).to(device) if last_hl_action_change else None
                    if is_recurrent_model(loaded_models[hl_param_policy_name]):
                        if task_changed:
                            hl_param, hl_param_hidden_cell_tuple = loaded_models[hl_param_policy_name](torch.FloatTensor(hl_param_seq).unsqueeze(0).to(device), hidden_cell_tuple=None, return_tuple=True, should_pass_hidden_up=hlp_pass)
                        else:
                            # Use last step with a time dimension and hidden state
                            hl_param, hl_param_hidden_cell_tuple = loaded_models[hl_param_policy_name](torch.FloatTensor(hl_param_seq[-1:]).unsqueeze(0).to(device), hidden_cell_tuple=hl_param_hidden_cell_tuple, return_tuple=True, should_pass_hidden_up=hlp_pass)
                        hl_param = hl_param.squeeze().detach().cpu().numpy()
                    else:
                        # Non-recurrent: just use the last element
                        hl_param = loaded_models[hl_param_policy_name](torch.FloatTensor(hl_param_last).unsqueeze(0).to(device)).squeeze().detach().cpu().numpy()
                    # De-normalize hl_param if action norms are available
                    if hl_param_policy_name in act_means and hl_param_policy_name in act_stds:
                        try:
                            hl_param = hl_param * act_stds[hl_param_policy_name] + act_means[hl_param_policy_name]
                        except Exception:
                            pass
            else:
                hl_param_policy_name = 'hl_param'
                # Capture unnormalized input for logging
                try:
                    last_hl_param_input = stacked_states
                except Exception:
                    last_hl_param_input = None
                # Raw HL_PARAM input (unnormalized)
                curr_hl_param_input_raw = stacked_states
                if hl_param_policy_name in norm_means and hl_param_policy_name in norm_stds:
                    hl_param_seq = (stacked_states - norm_means[hl_param_policy_name]) / (norm_stds[hl_param_policy_name])
                    hl_param_last = (stacked_states[-1] - norm_means[hl_param_policy_name]) / (norm_stds[hl_param_policy_name])
                else:
                    hl_param_seq = stacked_states
                    hl_param_last = stacked_states[-1]
                hlp_pass = torch.FloatTensor(stacked_states[-1]).unsqueeze(0).to(device) if last_hl_action_change else None
                if is_recurrent_model(loaded_models['hl_param']):
                    # Recurrent: use last step with a time dimension and maintain hidden
                    hl_param, hl_param_hidden_cell_tuple = loaded_models['hl_param'](torch.FloatTensor(hl_param_last).unsqueeze(0).unsqueeze(1).to(device), hidden_cell_tuple=hl_param_hidden_cell_tuple, return_tuple=True, should_pass_hidden_up=hlp_pass)
                    hl_param = hl_param.squeeze().detach().cpu().numpy()
                else:
                    hl_param = loaded_models['hl_param'](torch.FloatTensor(hl_param_last).unsqueeze(0).to(device)).squeeze().detach().cpu().numpy()
                # De-normalize low-level action if norms available
                if hl_param_policy_name in act_means and hl_param_policy_name in act_stds:
                    try:
                        hl_param = hl_param * act_stds[hl_param_policy_name] + act_means[hl_param_policy_name]
                    except Exception:
                        pass
    
        ll_policy_name = acts[hl_action]

        # Evaluate pre/post conditions and detect earliest event BEFORE stepping env
        incorrect_task_detected = False
        try:
            state_pre = env.get_state()
            action_name = ll_policy_name
            # Determine if action changed and/or hl_param changed drastically this step
            task_changed = (prev_action_name is not None and action_name != prev_action_name)
            param_changed = (past_task_param is not None and isinstance(past_task_param, np.ndarray) and isinstance(hl_param, np.ndarray) and (np.linalg.norm(hl_param - past_task_param) > HL_PARAM_CHANGE_THRESH and np.linalg.norm(past_task_param) < 0.5))
            action_changed = task_changed or param_changed or t == 0

            prev_post_ok = None
            new_pre_ok = None
            curr_post_ok = None
            if isinstance(cond_dict, dict):
                if prev_action_name is not None and prev_action_name in cond_dict and callable(cond_dict[prev_action_name].get('post', None)) and past_task_param is not None and len(action_change_history) > 0:
                    try:
                        prev_post_ok = bool(cond_dict[prev_action_name]['post'](action_change_history[-1]['hl_param'], action_change_history[-1]['state'], past_task_param))
                    except Exception:
                        prev_post_ok = None
                if action_name in cond_dict and callable(cond_dict[action_name].get('pre', None)):
                    try:
                        new_pre_ok = bool(cond_dict[action_name]['pre'](hl_param))
                    except Exception:
                        new_pre_ok = None
                if action_name in cond_dict and callable(cond_dict[action_name].get('post', None)):
                    try:
                        curr_post_ok = bool(cond_dict[action_name]['post'](action_change_history[-1]['hl_param'], action_change_history[-1]['state'], past_task_param))
                    except Exception:
                        curr_post_ok = None

            # Track precondition status for current action
            if action_changed:
                # Reset tracking for new action
                current_action_start_pre_failed = (new_pre_ok is not None and not new_pre_ok)
                current_action_start_timestep = t
            
            # (2) Action changed while previous postcond is False
            if action_changed and prev_post_ok is not None and (not prev_post_ok):
                incorrect_task_detected = True
                if earliest_event_idx is None:
                    if random.random() < PROB_FAILURE_FEEDBACK:
                        # Prefer last action-change snapshot; else fallback to current step
                        if len(action_change_history) > 0:
                            last_snap = action_change_history[-1]
                            earliest_event_idx = int(last_snap.get('t', t))
                            if earliest_fail_idx is None or (earliest_event_idx is not None and earliest_event_idx < earliest_fail_idx):
                                earliest_fail_idx = earliest_event_idx
                            earliest_event_state = last_snap.get('state', env.get_state())
                            earliest_hl_input = last_snap.get('hl')
                            earliest_hl_param_input = last_snap.get('hl_param')
                            earliest_ll_input = last_snap.get('ll')
                            earliest_ll_policy_name = last_snap.get('ll_policy_name') or last_snap.get('action_name')
                            earliest_hl_param_pred = last_snap.get('hl_param_pred')
                            earliest_hl_action_name = last_snap.get('action_name')
                            earliest_hl_selected_objects = last_snap.get('hl_selected_objects')
                            earliest_event_observation = {
                                'hl': earliest_hl_input,
                                'hl_param': earliest_hl_param_input,
                                'll': earliest_ll_input,
                                'll_policy_name': earliest_ll_policy_name,
                                'hl_param_pred': earliest_hl_param_pred,
                                'hl_action_name': earliest_hl_action_name,
                                'hl_selected_objects': earliest_hl_selected_objects
                            }
                            earliest_pending_ll = False
                        else:
                            earliest_event_idx = t
                            if earliest_fail_idx is None or (earliest_event_idx is not None and earliest_event_idx < earliest_fail_idx):
                                earliest_fail_idx = earliest_event_idx
                            earliest_event_state = env.get_state()
                            earliest_hl_input = curr_hl_input_raw
                            earliest_hl_param_input = curr_hl_param_input_raw
                            earliest_ll_policy_name = action_name
                            earliest_pending_ll = True
                            earliest_hl_param_pred = hl_param
                            earliest_hl_action_name = action_name
                            earliest_hl_selected_objects = hl_selected_objects
                        earliest_event_reason = 'action_changed_prev_post_false'

            # (3) Action changed and new precond is False or precond failed at start and is still failing
            if action_changed and new_pre_ok is not None and (not new_pre_ok):
                incorrect_task_detected = True
                if earliest_event_idx is None:
                    if earliest_fail_idx is None:
                        earliest_fail_idx = t
                    if random.random() < PROB_FAILURE_FEEDBACK:
                        earliest_event_idx = t
                        earliest_event_state = env.get_state()
                        try:
                            earliest_event_observation = observation.copy() if isinstance(observation, np.ndarray) else np.array(observation)
                        except Exception:
                            earliest_event_observation = observation
                        earliest_event_reason = 'action_changed_new_pre_false'
                        earliest_hl_input = curr_hl_input_raw
                        earliest_hl_param_input = curr_hl_param_input_raw
                        earliest_ll_policy_name = action_name
                        earliest_pending_ll = True
                        earliest_hl_param_pred = hl_param
                        earliest_hl_action_name = action_name
                        earliest_hl_selected_objects = hl_selected_objects
            elif current_action_start_pre_failed and new_pre_ok is not None and (new_pre_ok):
                current_action_start_pre_failed = False
                current_action_start_timestep = None

            # (1) Count postcond truths since last action change
            if action_changed:
                post_true_count_since_action_change = 0
            else:
                if curr_post_ok is True:
                    post_true_count_since_action_change += 1
                if post_true_count_since_action_change >= 4 and not env.is_success():
                    incorrect_task_detected = True
                    if earliest_event_idx is None:
                        if earliest_fail_idx is None:
                            earliest_fail_idx = t
                        if random.random() < PROB_FAILURE_FEEDBACK:
                            earliest_event_idx = t
                            earliest_event_state = env.get_state()
                            try:
                                earliest_event_observation = observation.copy() if isinstance(observation, np.ndarray) else np.array(observation)
                            except Exception:
                                earliest_event_observation = observation
                            earliest_event_reason = 'post_true_three_since_last_action_change'
                            # Capture earliest raw inputs available now
                            earliest_hl_input = curr_hl_input_raw
                            earliest_hl_param_input = curr_hl_param_input_raw
                            earliest_ll_policy_name = action_name
                            earliest_pending_ll = True
                            earliest_hl_param_pred = hl_param
                            earliest_hl_action_name = action_name
                            earliest_hl_selected_objects = hl_selected_objects

            # Update trackers (note: we only reset count on action change per spec)
            prev_action_name = action_name
            last_hl_action_change = action_change_from_prev
            try:
                prev_hl_param = np.array(hl_param, dtype=float)
            except Exception:
                prev_hl_param = hl_param
        except Exception:
            pass
        
        # Track timesteps where incorrect task is detected
        if incorrect_task_detected:
            incorrect_task_timesteps.append(t)
        
        ll_obs = custom_rollout_logic.postproc_obs(np.concatenate([observation, past_acts_list_idx_onehot, past_task_param, past_task_object_onehot]), hl_param, acts[hl_action])
        curr_ll_input_raw = ll_obs
        try:
            last_ll_obs = ll_obs
        except Exception:
            last_ll_obs = None
        last_ll_policy_name = ll_policy_name
        # If earliest event was flagged on this timestep, capture LL input now and build observation dict
        if earliest_pending_ll and earliest_ll_input is None and earliest_event_idx == t:
            earliest_ll_input = curr_ll_input_raw
            # Build combined earliest observation dict (unnormalized inputs)
            try:
                earliest_event_observation = {
                    'hl': earliest_hl_input,
                    'hl_param': earliest_hl_param_input,
                    'll': earliest_ll_input,
                    'll_policy_name': earliest_ll_policy_name,
                    'hl_param_pred': earliest_hl_param_pred,
                    'hl_action_name': earliest_hl_action_name,
                    'hl_selected_objects': earliest_hl_selected_objects
                }
            except Exception:
                pass
            earliest_pending_ll = False
        if ll_policy_name in norm_means and ll_policy_name in norm_stds:
            ll_obs_norm = (ll_obs - norm_means[ll_policy_name]) / (norm_stds[ll_policy_name])
        else:
            ll_obs_norm = ll_obs
        ll_obs_tensor = torch.FloatTensor(ll_obs_norm).unsqueeze(0).to(device)
        
        with torch.no_grad():
            ll_model = loaded_models[acts[hl_action]]
            ll_hidden = None
            if not hasattr(rollout_policy_hlrepredict, "_ll_hidden_states"):
                rollout_policy_hlrepredict._ll_hidden_states = {}
            ll_hidden = rollout_policy_hlrepredict._ll_hidden_states.get(ll_policy_name, None)
            if ll_hidden is not None:
                try:
                    ll_hidden = tuple(t.to(ll_obs_tensor.device) for t in ll_hidden)
                except Exception:
                    ll_hidden = None
            should_pass_hidden_up = None
            task_changed = (prev_action_name is not None and action_name != prev_action_name)
            param_changed = (past_task_param is not None and isinstance(past_task_param, np.ndarray) and isinstance(hl_param, np.ndarray) and (np.linalg.norm(hl_param - past_task_param) > HL_PARAM_CHANGE_THRESH and np.linalg.norm(past_task_param) < 0.5))
            action_changed = task_changed or param_changed or t == 0
            should_pass_hidden_up = torch.FloatTensor(ll_obs_norm).unsqueeze(0).to(device) if action_changed else None

            try:
                if is_recurrent_model(ll_model):
                    action, ll_hidden = ll_model(ll_obs_tensor, hidden_cell_tuple=ll_hidden, return_tuple=True, should_pass_hidden_up=should_pass_hidden_up)
                else:
                    action = ll_model(ll_obs_tensor)
            except TypeError:
                action = ll_model(ll_obs_tensor)
            rollout_policy_hlrepredict._ll_hidden_states[ll_policy_name] = ll_hidden
            action = action.squeeze().detach().cpu().numpy()
            if ll_policy_name in act_means and ll_policy_name in act_stds:
                try:
                    action = action * act_stds[ll_policy_name] + act_means[ll_policy_name]
                except Exception:
                    pass
        
        # Store snapshot for initial step or any action change (successful or not)
        try:
            if t == 0 or (prev_action_name is not None and (ll_policy_name != prev_action_name or (prev_hl_param is not None and np.linalg.norm(hl_param - prev_hl_param) > HL_PARAM_CHANGE_THRESH and np.linalg.norm(prev_hl_param) < 0.5))):
                action_change_history.append({
                    't': t,
                    'state': state_pre,
                    'hl': curr_hl_input_raw,
                    'hl_param': curr_hl_param_input_raw,
                    'll': curr_ll_input_raw,
                    'll_action': action,
                    'action_name': ll_policy_name,
                    'll_policy_name': ll_policy_name,
                    'hl_param_pred': hl_param,
                    'hl_selected_objects': hl_selected_objects
                })
        except Exception:
            pass

        # Take step in environment
        next_observation, reward, done, truncated, info = env.step(action)
        
        # Render and save frame only if saving a GIF or returning frames
        if save_frames:
            frame = env.render()
            # Add red square in bottom right corner if incorrect task detected
            if incorrect_task_detected and (return_frames or animate_path):
                try:
                    import cv2
                    # Add red square in bottom right corner (10x10 pixels)
                    h, w = frame.shape[:2]
                    frame[h-15:h-5, w-15:w-5] = [255, 0, 0]  # Red color in BGR format
                except Exception:
                    # Fallback if cv2 not available or frame format issues
                    try:
                        # Try numpy-based approach
                        h, w = frame.shape[:2]
                        frame[h-15:h-5, w-15:w-5] = [255, 0, 0]
                    except Exception:
                        pass
            frames.append(frame)
        frame_count += 1
        observations.append(ll_obs)
        # Store state and action
        states.append(env.get_state())
        actions.append(action)
        act_per_ts.append(acts[hl_action])
        hl_param_per_ts.append(hl_param)
        hl_actions_per_ts.append(int(hl_action))
        hl_selected_objects_per_ts.append(int(hl_selected_objects[0]))
        past_acts_list_idx_onehot.fill(0.0)
        try:
            past_acts_list_idx_onehot[int(hl_action)] = 1.0
        except Exception:
            # Fallback to prior behavior if unexpected type
            past_acts_list_idx_onehot[acts.index(acts[hl_action])] = 1.0
        past_task_param = hl_param
        past_action = action
        past_task_object_onehot = np.zeros(2, dtype=np.float32)
        if last_hl_selected_objects is not None:
            past_task_object_onehot[int(last_hl_selected_objects[0])] = 1.0

        if env.is_success() and earliest_success_time is None:
            earliest_success_time = time.time() - episode_start_time
            earliest_success_idx = t

        # Update observation
        observation = next_observation

    # if earliest_success_time is None:
    #     # defaults to end of episode if not success
    #     earliest_success_time = time.time() - episode_start_time

    stats_dict = env.compute_stats_dict()
    # Attach earliest-event policy observation inputs (unnormalized); fallback to last if none

    if earliest_event_idx is None and not env.is_success():
        # Got caught on last, valid action -- add guidance on final action since change
        if len(action_change_history) > 0:
            last_snap = action_change_history[-1]
            earliest_event_idx = int(last_snap.get('t', t))
            if earliest_fail_idx is None or (earliest_event_idx is not None and earliest_event_idx < earliest_fail_idx):
                earliest_fail_idx = earliest_event_idx
            earliest_event_state = last_snap.get('state', env.get_state())
            earliest_hl_input = last_snap.get('hl')
            earliest_hl_param_input = last_snap.get('hl_param')
            earliest_ll_input = last_snap.get('ll')
            earliest_ll_policy_name = last_snap.get('ll_policy_name') or last_snap.get('action_name')
            earliest_hl_param_pred = last_snap.get('hl_param_pred')
            earliest_hl_action_name = last_snap.get('action_name')
            earliest_hl_selected_objects = last_snap.get('hl_selected_objects')
            earliest_event_observation = {
                'hl': earliest_hl_input,
                'hl_param': earliest_hl_param_input,
                'll': earliest_ll_input,
                'll_policy_name': earliest_ll_policy_name,
                'hl_param_pred': earliest_hl_param_pred,
                'hl_action_name': earliest_hl_action_name,
                'hl_selected_objects': earliest_hl_selected_objects
            }
            earliest_pending_ll = False
        else:
            earliest_event_idx = t
            if earliest_fail_idx is None or (earliest_event_idx is not None and earliest_event_idx < earliest_fail_idx):
                earliest_fail_idx = earliest_event_idx
            earliest_event_state = env.get_state()
            earliest_hl_input = curr_hl_input_raw
            earliest_hl_param_input = curr_hl_param_input_raw
            earliest_ll_policy_name = action_name
            earliest_pending_ll = True
            earliest_hl_param_pred = hl_param
            earliest_hl_action_name = action_name
            earliest_hl_selected_objects = hl_selected_objects
        earliest_event_reason = 'action_final_not_term'

    try:
        stats_dict['inputs_for_earliest_fail_event'] = {
            'hl': earliest_hl_input if earliest_hl_input is not None else last_hl_input,
            'hl_param': earliest_hl_param_input if earliest_hl_param_input is not None else last_hl_param_input,
            'll': earliest_ll_input if earliest_ll_input is not None else last_ll_obs,
            'll_policy_name': earliest_ll_policy_name if earliest_ll_policy_name is not None else last_ll_policy_name,
            'hl_actions_history': hl_actions_per_ts[:earliest_event_idx+1],
            'hl_param_history': hl_param_per_ts[1:earliest_event_idx+2],
            'll_actions_history': actions[:earliest_event_idx+1],
            'hl_selected_objects_history': hl_selected_objects_per_ts[:earliest_event_idx+1],
        }
    except Exception:
        pass

    # Attach earliest-event tracking info for downstream consumers
    try:
        stats_dict['earliest_event_idx'] = earliest_event_idx
        stats_dict['earliest_fail_idx'] = earliest_fail_idx
        stats_dict['earliest_event_state'] = earliest_event_state
        stats_dict['earliest_event_observation'] = earliest_event_observation
        stats_dict['earliest_event_reason'] = earliest_event_reason
        stats_dict['earliest_failed_action_name'] = earliest_hl_action_name
        stats_dict['earliest_failure_reason'] = earliest_event_reason
    except Exception:
        pass

    if animate_path:
        save_gif(frames, animate_path, idx, act_per_ts=act_per_ts, hl_param_per_ts=hl_param_per_ts, states=states)

    is_success = env.is_success()
    no_task_failure = earliest_fail_idx is None
    stats_dict['no_task_failure'] = no_task_failure
    stats_dict['is_success'] = is_success
    stats_dict['num_steps'] = int(frame_count)
    try:
        stats_dict['earliest_success_time'] = float(earliest_success_time)
        print(f"Earliest success time: {earliest_success_time}")
    except Exception:
        pass
    try:
        stats_dict['earliest_success_idx'] = int(earliest_success_idx) if earliest_success_idx is not None else None
    except Exception:
        pass
    try:
        # Attach full HL histories for downstream consumers (align HL params to LL steps)
        stats_dict['hl_inputs_history'] = list(curr_hl_input_raw)
        stats_dict['hl_actions_history'] = list(hl_actions_per_ts)
        stats_dict['hl_param_history'] = list(hl_param_per_ts[1:])
        stats_dict['hl_selected_objects_history'] = list(hl_selected_objects_per_ts)
    except Exception:
        pass
    
    if return_frames:
        return observations, actions, states, is_success, no_task_failure, stats_dict, (frames if save_frames else None)
    else:
        return observations, actions, states, is_success, no_task_failure, stats_dict
def rollout_policy(config, model_save_path, acts, idx=0, animate_path=None, recur_hl=False, return_frames=False, model_locks=None, separate_hl_param=False, device_id=None):
    """
    Executes a learned policy in the environment.
    
    This function:
    1. Loads trained models
    2. Executes the hierarchical policy
    3. Renders and saves frames
    4. Computes success statistics
    
    Args:
        config: Configuration dictionary
        model_save_path: Path to saved model weights
        acts: List of available action types
        idx: Rollout index (default: 0)
        animate_path: Path to save animation (default: None)
        recur_hl: Whether to use recurrent high-level policy (default: False)
        return_frames: Whether to return rendered frames (default: False)
        model_locks: Dictionary of locks for each model
        separate_hl_param: Use separate hl_param policies per action
        device_id: Optional CUDA device index to use
        
    Returns:
        tuple: (observations, actions, states, is_success, stats_dict, frames)
            - observations: List of observations
            - actions: List of actions
            - states: List of environment states
            - is_success: Whether the rollout was successful
            - stats_dict: Dictionary of statistics
            - frames: List of rendered frames (if return_frames is True)
    """
    custom_rollout_logic = config['custom_rollout_logic_cls']()
    env = config['sim_cls']()
    observation, _ = env.reset()

    use_cuda = config.get('use_cuda_if_avail', True)
    if use_cuda and torch.cuda.is_available():
        if device_id is not None:
            device = torch.device(f"cuda:{device_id}")
            try:
                torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_ROLLOUT, device=device_id)
            except Exception:
                pass
        else:
            device = torch.device("cuda")
            try:
                torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_ROLLOUT, device=0)
            except Exception:
                pass
    else:
        device = torch.device("cpu")
    
    # Initialize variables for oollout
    save_frames = bool(animate_path)
    frames = [env.render()] if save_frames else None
    frame_count = 1
    states = [env.get_state()]
    observations = []
    actions = []
    act_hor = 20
    init_states = []
    hl_param_per_ts = [np.array([0.0, 0.0])]
    act_per_ts = ["Initial State"]
    
    # Load all normalization stats for all policies
    norm_means, norm_stds = load_all_policy_normalizations(model_save_path)
    # Load action normalization stats for de-normalizing predictions
    act_means, act_stds = load_all_action_normalizations(model_save_path)

    # Load the trained model
    loaded_models = {}
    if separate_hl_param:
        act_names = acts + ['hl'] + ['hl_param_' + act for act in acts]
    else:
        act_names = acts + ['hl', 'hl_param']
    for pol_name in act_names:
        lock = model_locks[pol_name] if model_locks else threading.Lock()
        with lock:
            loaded_models[pol_name] = copy.deepcopy(config['model_dict'][pol_name]) # copy the original model 
            loaded_models[pol_name].load_state_dict(torch.load(os.path.join(model_save_path, f"{pol_name}_model.pt"), map_location=device))
            loaded_models[pol_name].to(device)
            loaded_models[pol_name].eval()  # Set to evaluation mode
    
    # Rollout using the learned model
    for _ in range(MAX_POLICY_HORIZON):
        hl_policy_name = 'hl'
        concat_vec = observation.copy()
        if hl_policy_name in norm_means and hl_policy_name in norm_stds:
            concat_vec_norm = (concat_vec - norm_means[hl_policy_name]) / (norm_stds[hl_policy_name] + 1e-8)
        else:
            concat_vec_norm = concat_vec
        hl_obs_tensor = torch.FloatTensor(concat_vec_norm).unsqueeze(0).to(device)
        # For recurrent HL, store normalized concat_vec in init_states
        if BACKWARD_SAMPLE:
            init_states.insert(0, concat_vec_norm.copy())
        else:
            init_states.append(concat_vec_norm.copy())

        # Get action from model # TODO make hierarchical
        with torch.no_grad():
            # Stack all initial states into a single tensor for hierarchical decision making
            if recur_hl:
                if BACKWARD_SAMPLE:
                    stacked_states = np.vstack(init_states[:BUFFER_SIZE])
                else:
                    stacked_states = np.vstack(init_states[-BUFFER_SIZE:])
                hl_obs_tensor = torch.FloatTensor(stacked_states).unsqueeze(0).to(device)
            else:
                hl_obs_tensor = torch.FloatTensor(concat_vec_norm).unsqueeze(0).to(device)

            hl_action = loaded_models['hl'].predict_as_discrete(hl_obs_tensor).squeeze().detach().cpu().numpy()
            if separate_hl_param:
                hl_param_policy_name = 'hl_param_' + acts[hl_action]
                if hl_action < len(acts):
                    if hl_param_policy_name in norm_means and hl_param_policy_name in norm_stds:
                        hl_param_input = concat_vec
                        hl_param_input = (hl_param_input - norm_means[hl_param_policy_name]) / (norm_stds[hl_param_policy_name] + 1e-8)
                    else:
                        hl_param_input = concat_vec
                    # with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=(torch.cuda.is_available() and device.type=='cuda')):
                    hl_param = loaded_models[hl_param_policy_name](torch.FloatTensor(hl_param_input).unsqueeze(0).to(device)).squeeze().detach().cpu().numpy()
            else:
                hl_param_policy_name = 'hl_param'
                if hl_param_policy_name in norm_means and hl_param_policy_name in norm_stds:
                    hl_param_input = concat_vec_norm
                    hl_param_input = (hl_param_input - norm_means[hl_param_policy_name]) / (norm_stds[hl_param_policy_name] + 1e-8)
                else:
                    hl_param_input = concat_vec_norm
                # with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=(torch.cuda.is_available() and device.type=='cuda')):
                hl_param = loaded_models['hl_param'](torch.FloatTensor(hl_param_input).unsqueeze(0).to(device)).squeeze().detach().cpu().numpy()
        
        if hl_action == len(acts):
            print("Predicted Termination Action")
            break

        # De-normalize hl_param if norms available
        if hl_param_policy_name in act_means and hl_param_policy_name in act_stds:
            try:
                hl_param = hl_param * act_stds[hl_param_policy_name] + act_means[hl_param_policy_name]
            except Exception:
                pass

        for _ in range(act_hor):
            ll_policy_name = acts[hl_action]
            ll_obs = custom_rollout_logic.postproc_obs(observation, hl_param, acts[hl_action])
            if ll_policy_name in norm_means and ll_policy_name in norm_stds:
                ll_obs_norm = (ll_obs - norm_means[ll_policy_name]) / (norm_stds[ll_policy_name] + 1e-8)
            else:
                ll_obs_norm = ll_obs
            ll_obs_tensor = torch.FloatTensor(ll_obs_norm).unsqueeze(0).to(device)
            
            with torch.no_grad():
                action = loaded_models[acts[hl_action]](ll_obs_tensor).squeeze().detach().cpu().numpy()
        
            # Take step in environment
            next_observation, reward, done, truncated, info = env.step(action)
            
            # Render and save frame only if saving a GIF
            if save_frames:
                frames.append(env.render())
            frame_count += 1
            observations.append(ll_obs)
            # Store state and action
            states.append(env.get_state())
            actions.append(int(action))
            act_per_ts.append(acts[hl_action])
            hl_param_per_ts.append(hl_param)

            # Update observation
            observation = next_observation

    stats_dict = env.compute_stats_dict()

    if animate_path:
        save_gif(frames, animate_path, idx, act_per_ts=act_per_ts, hl_param_per_ts=hl_param_per_ts, states=states)

    is_success = env.is_success()
    stats_dict['is_success'] = is_success
    stats_dict['num_steps'] = int(frame_count)
    
    if return_frames:
        return observations, actions, states, is_success, stats_dict, (frames if save_frames else None)
    else:
        return observations, actions, states, is_success, stats_dict

def save_gif(frames, animate_path, idx, act_per_ts=[], hl_param_per_ts=[], states=[]):
    # Save the rollout as a GIF
    print("Saving rollout animation...")
    from matplotlib.animation import FuncAnimation
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    def update(frame_idx):
        ax.clear()
        ax.imshow(frames[frame_idx])
        if len(act_per_ts) > 0:
            ax.set_title(f"Step {frame_idx}, Action {act_per_ts[frame_idx]}, HL Param {hl_param_per_ts[frame_idx]}")
        else:
            ax.set_title(f"Step {frame_idx}")
        ax.axis('off')
        return [ax]
    
    ani = FuncAnimation(fig, update, frames=len(frames), interval=50)
    ani.save(os.path.join(animate_path, f'model_rollout_{idx}.gif'), writer='pillow', dpi=100)
    print(f"Rollout saved as 'model_rollout_{idx}.gif'")

class ThreadSafeDataset(Dataset):
    def __init__(self, manager, max_size=20000, device=None, batch_size=64, validation_split=0.2, model_save_path=None, policy_name=None, img_prefix=None, log_frequency=100, model=None, vararg_config=None):
        # Multiprocessing-safe lists
        self.data_lock = manager.Lock()
        # ts stays as a manager list for masks/indices; states/actions are moved to shared memory buffers
        self.ts = manager.list([None] * max_size)
        self.max_size = max_size
        self.is_sequence = manager.Value('b', False)
        self.device = device or torch.device("cpu")
        self.batch_size = batch_size
        self.validation_split = validation_split
        # validation ts stays list; validation states/actions to shared memory buffers
        self.validation_ts = manager.list([None] * (max_size//4))
        self.log_frequency = log_frequency
        self.img_prefix = img_prefix
        # Feature normalization
        self.feature_mean = None
        self.feature_std = None
        self.n_samples = 0
        self.model_save_path = model_save_path  # Directory to save normalization stats
        self.policy_name = policy_name  # Unique name for this dataset
        # Class counts for classification tasks (e.g., 'hl')
        self.class_counts = manager.dict()  # key: int class id, value: count
        self.total_class_count = manager.Value('i', 0)
        # Ring buffer pointers (train/val)
        self._w_train = manager.Value('i', 0)
        self._filled_train = manager.Value('i', 0)
        self._w_val = manager.Value('i', 0)
        self._filled_val = manager.Value('i', 0)
        self.vararg_config = vararg_config
        # Action normalization (for continuous policies)
        self.action_mean = None
        self.action_std = None
        # Normalization versioning and local caches for faster updates/saves
        self.norm_version = manager.Value('i', 0)
        self.action_norm_version = manager.Value('i', 0)
        self._last_norm_update_time = 0.0
        self._last_save_time = 0.0
        self._cached_feature_mean = None
        self._cached_feature_std = None
        self._cached_action_mean = None
        self._cached_action_std = None
        self._last_saved_norm_version = -1
        self._last_saved_action_version = -1
        # Freeze flag to stop normalization updates once training begins
        self.freeze_normalization = manager.Value('b', False)
        # Cached torch tensors and versions (CPU, moved on demand)
        self._cached_feature_mean_t = None
        self._cached_feature_std_t = None
        self._cached_action_mean_t = None
        self._cached_action_std_t = None
        self._cached_feature_version = -1
        self._cached_action_version = -1
        self.sample_count = 0
        self.update_normalization_interval = 10
        self._manager_ref = None
        try:
            addr = manager.address
            auth = bytes(getattr(manager, '_authkey', b'')) if hasattr(manager, '_authkey') else manager._authkey
            self._manager_ref = PicklableManagerRef(addr, auth)
        except Exception:
            self._manager_ref = None
        # Streaming normalization accumulators (Welford)
        self._feat_start = int(self.img_prefix) if self.img_prefix is not None else 0
        self._state_total_dim = None
        self._n = 0
        self._mean_tail = None
        self._M2_tail = None
        # Running stats for image prefix (per-channel across 64x64 contiguous blocks)
        self._img_block_pixels = 64 * 64
        self._img_channels = None
        self._img_sum = None
        self._img_sumsq = None
        self._img_count = 0  # total pixels accumulated per channel (rows * 64*64)
        self._act_total_dim = None
        self._act_n = 0
        self._act_mean = None
        self._act_M2 = None

        # Shared trainer update rate (updates per minute), updated by TrainServer
        self.train_update_rate = manager.Value('d', 0.0)
        # Shared flag: becomes True when TrainServer starts training for this dataset
        self.trainer_started = manager.Value('b', False)

        # Throughput counters: cumulative samples written to train/val buffers
        self.samples_written_train = manager.Value('i', 0)
        self.samples_written_val = manager.Value('i', 0)

        # Shared memory buffers metadata (training)
        self._state_shm_name = None
        self._state_shape = None  # tuple
        self._state_dtype = None  # np.dtype.str
        self._state_shm = None
        self._state_arr = None

        self._action_shm_name = None
        self._action_shape = None
        self._action_dtype = None
        self._action_shm = None
        self._action_arr = None

        # Shared memory buffers metadata (validation)
        self._v_state_shm_name = None
        self._v_state_shape = None
        self._v_state_dtype = None
        self._v_state_shm = None
        self._v_state_arr = None

        self._v_action_shm_name = None
        self._v_action_shape = None
        self._v_action_dtype = None
        self._v_action_shm = None
        self._v_action_arr = None

        # Constants for shared memory sizing
        self._max_seq_len = MAX_POLICY_TIMESTEP

        # Shared registry to prevent per-process reallocation
        # Stores entries like {'name': str, 'shape': tuple, 'dtype': str}
        self._shm_meta = manager.dict()

        # If a model is provided, allocate buffers immediately using model-declared shapes
        if model is not None:
            self._init_buffers_from_model(model)

        print(self._state_shm_name, self._state_shape, self._state_dtype)
        print(self._action_shm_name, self._action_shape, self._action_dtype)
        print(self._v_state_shm_name, self._v_state_shape, self._v_state_dtype)
        print(self._v_action_shm_name, self._v_action_shape, self._v_action_dtype)

    # ---- Shared memory helpers ----
    def _bytes_per_item(self, shape, dtype):
        item_elems = 1
        for d in shape:
            item_elems *= int(d)
        return item_elems * np.dtype(dtype).itemsize

    def _cap_from_bytes(self, desired_cap, per_item_shape, dtype):
        # Allocate exactly for desired_cap items; caller chooses per-item shape
        return int(desired_cap)

    def _alloc_shm(self, name_hint, shape, dtype):
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        shm = _mp_shm.SharedMemory(create=True, size=nbytes)
        arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        # Initialize to zeros/padding defaults
        if np.issubdtype(arr.dtype, np.floating):
            # float buffers: use NaN for sequence padding by default
            arr.fill(np.nan)
        elif arr.dtype == np.uint8:
            arr.fill(0)
        else:
            arr.fill(-1)
        return shm, arr

    def _attach_arrays_if_needed(self):
        # Train buffers
        if self._state_arr is None and self._state_shm_name is not None and self._state_shape is not None and self._state_dtype is not None:
            shm = _mp_shm.SharedMemory(name=self._state_shm_name)
            self._state_shm = shm
            self._state_arr = np.ndarray(tuple(self._state_shape), dtype=np.dtype(self._state_dtype), buffer=shm.buf)
        if self._action_arr is None and self._action_shm_name is not None and self._action_shape is not None and self._action_dtype is not None:
            shm = _mp_shm.SharedMemory(name=self._action_shm_name)
            self._action_shm = shm
            self._action_arr = np.ndarray(tuple(self._action_shape), dtype=np.dtype(self._action_dtype), buffer=shm.buf)
        # Validation buffers
        if self._v_state_arr is None and self._v_state_shm_name is not None and self._v_state_shape is not None and self._v_state_dtype is not None:
            shm = _mp_shm.SharedMemory(name=self._v_state_shm_name)
            self._v_state_shm = shm
            self._v_state_arr = np.ndarray(tuple(self._v_state_shape), dtype=np.dtype(self._v_state_dtype), buffer=shm.buf)
        if self._v_action_arr is None and self._v_action_shm_name is not None and self._v_action_shape is not None and self._v_action_dtype is not None:
            shm = _mp_shm.SharedMemory(name=self._v_action_shm_name)
            self._v_action_shm = shm
            self._v_action_arr = np.ndarray(tuple(self._v_action_shape), dtype=np.dtype(self._v_action_dtype), buffer=shm.buf)

    def free_shared_memory(self):
        # Close and unlink any SharedMemory segments allocated for this dataset (train/val, state/action)
        def _close_and_unlink(name):
            if not name:
                return
            try:
                shm = _mp_shm.SharedMemory(name=name)
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
                except Exception:
                    pass
            except FileNotFoundError:
                pass
            except Exception:
                pass

        # Prefer metadata registry to get the authoritative names
        for key in ['train_state', 'train_action', 'val_state', 'val_action']:
            try:
                meta = self._shm_meta.get(key, None)
                if meta is not None:
                    _close_and_unlink(meta.get('name', None))
                    try:
                        # Remove from registry so other processes won't try to attach
                        del self._shm_meta[key]
                    except Exception:
                        pass
            except Exception:
                pass

        # Also attempt via locally cached names in case registry unavailable
        _close_and_unlink(self._state_shm_name)
        _close_and_unlink(self._action_shm_name)
        _close_and_unlink(self._v_state_shm_name)
        _close_and_unlink(self._v_action_shm_name)

        # Drop local references
        self._state_arr = None
        self._action_arr = None
        self._v_state_arr = None
        self._v_action_arr = None
        self._state_shm = None
        self._action_shm = None
        self._v_state_shm = None
        self._v_action_shm = None

    def __getstate__(self):
        state = self.__dict__.copy()
        # Remove non-picklable objects
        for k in ['_state_shm', '_action_shm', '_v_state_shm', '_v_action_shm', '_state_arr', '_action_arr', '_v_state_arr', '_v_action_arr']:
            state[k] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Reattach arrays lazily when first used
        self._attach_arrays_if_needed()

    def _should_accept_samples(self):
        return True
        # Allow until trainer starts;then warmup; then gate by trainer speed
        # if not self.trainer_started.value:
        #     return True
        # # Allow warmup until we have a modest buffer; otherwise gate by trainer speed
        # rate = float(self.train_update_rate.value)
        
        # # adaptively accept or reject samples based on how much data is currently being trained
        # if rate < MIN_TRAIN_UPDATES_PER_MIN:
        #     return False
        # elif rate > MAX_WRITE_UPDATES_PER_MIN:
        #     return True
        # else:
        #     p_should_accept = (rate - MIN_TRAIN_UPDATES_PER_MIN) / (MAX_WRITE_UPDATES_PER_MIN - MIN_TRAIN_UPDATES_PER_MIN)
        #     r = random.random()
        #     return r < p_should_accept

    def _ensure_buffers(self, is_validation, example_state, example_action, is_sequence):
        # Determine per-item shapes and dtypes
        if is_sequence:
            # State shape: (max_seq_len, feat_dim)
            if example_state.ndim == 1:
                feat_dim = int(example_state.shape[0])
            else:
                feat_dim = int(example_state.shape[-1])
            state_item_shape = (self._max_seq_len, feat_dim)
        else:
            state_item_shape = (int(example_state.shape[-1]),)
        state_dtype = np.float32

        if self.policy_name == 'hl':
            # Discrete class ids
            if is_sequence:
                action_item_shape = (self._max_seq_len, 2)
            else:
                action_item_shape = (2,)
            action_dtype = np.int64
        else:
            if np.asarray(example_action).ndim == 0:
                a_dim = 1
            else:
                a_dim = int(np.asarray(example_action).shape[-1])
            if is_sequence:
                action_item_shape = (self._max_seq_len, a_dim)
            else:
                action_item_shape = (a_dim,)
            action_dtype = np.float32

        # Keys for registry
        train_state_key = 'train_state'
        train_action_key = 'train_action'
        val_state_key = 'val_state'
        val_action_key = 'val_action'

        if not is_validation:
            # Training buffers: try to attach via registry; else allocate and register
            if self._state_arr is None:
                meta = self._shm_meta.get(train_state_key, None)
                if meta is not None:
                    self._state_shm_name = meta.get('name')
                    self._state_shape = tuple(meta.get('shape'))
                    self._state_dtype = meta.get('dtype')
                    self._attach_arrays_if_needed()
                else:
                    cap = self._cap_from_bytes(self.max_size, state_item_shape, state_dtype)
                    shm, arr = self._alloc_shm('state_train', (cap,) + state_item_shape, state_dtype)
                    self._state_shm = shm
                    self._state_arr = arr
                    self._state_shm_name = shm.name
                    self._state_shape = arr.shape
                    self._state_dtype = np.dtype(state_dtype).str
                    self._shm_meta[train_state_key] = {'name': self._state_shm_name, 'shape': list(self._state_shape), 'dtype': self._state_dtype}
            if self._action_arr is None:
                meta = self._shm_meta.get(train_action_key, None)
                if meta is not None:
                    self._action_shm_name = meta.get('name')
                    self._action_shape = tuple(meta.get('shape'))
                    self._action_dtype = meta.get('dtype')
                    self._attach_arrays_if_needed()
                else:
                    cap = self._cap_from_bytes(self.max_size, action_item_shape, action_dtype)
                    shm, arr = self._alloc_shm('action_train', (cap,) + action_item_shape, action_dtype)
                    self._action_shm = shm
                    self._action_arr = arr
                    self._action_shm_name = shm.name
                    self._action_shape = arr.shape
                    self._action_dtype = np.dtype(action_dtype).str
                    self._shm_meta[train_action_key] = {'name': self._action_shm_name, 'shape': list(self._action_shape), 'dtype': self._action_dtype}
        else:
            # Validation buffers (size max_size//4)
            vcap_base = max(1, self.max_size // 4)
            if self._v_state_arr is None:
                meta = self._shm_meta.get(val_state_key, None)
                if meta is not None:
                    self._v_state_shm_name = meta.get('name')
                    self._v_state_shape = tuple(meta.get('shape'))
                    self._v_state_dtype = meta.get('dtype')
                    self._attach_arrays_if_needed()
                else:
                    cap = self._cap_from_bytes(vcap_base, state_item_shape, state_dtype)
                    shm, arr = self._alloc_shm('state_val', (cap,) + state_item_shape, state_dtype)
                    self._v_state_shm = shm
                    self._v_state_arr = arr
                    self._v_state_shm_name = shm.name
                    self._v_state_shape = arr.shape
                    self._v_state_dtype = np.dtype(state_dtype).str
                    self._shm_meta[val_state_key] = {'name': self._v_state_shm_name, 'shape': list(self._v_state_shape), 'dtype': self._v_state_dtype}
            if self._v_action_arr is None:
                meta = self._shm_meta.get(val_action_key, None)
                if meta is not None:
                    self._v_action_shm_name = meta.get('name')
                    self._v_action_shape = tuple(meta.get('shape'))
                    self._v_action_dtype = meta.get('dtype')
                    self._attach_arrays_if_needed()
                else:
                    cap = self._cap_from_bytes(vcap_base, action_item_shape, action_dtype)
                    shm, arr = self._alloc_shm('action_val', (cap,) + action_item_shape, action_dtype)
                    self._v_action_shm = shm
                    self._v_action_arr = arr
                    self._v_action_shm_name = shm.name
                    self._v_action_shape = arr.shape
                    self._v_action_dtype = np.dtype(action_dtype).str
                    self._shm_meta[val_action_key] = {'name': self._v_action_shm_name, 'shape': list(self._v_action_shape), 'dtype': self._v_action_dtype}

    def _init_buffers_from_model(self, model):
        # Derive feature dims from model (image + vector)
        img_dim = 0
        vec_dim = 0
        if hasattr(model, 'img_shape') and model.img_shape is not None:
            try:
                img_dim = int(np.prod(tuple(model.img_shape))) * 2
            except Exception:
                img_dim = 0
        if hasattr(model, 'vec_dim') and model.vec_dim is not None:
            try:
                vec_dim = int(model.vec_dim)
            except Exception:
                vec_dim = 0
        feat_dim = img_dim + vec_dim if (img_dim + vec_dim) > 0 else (self._feat_start if self._feat_start > 0 else 1)

        # Sequence detection and length
        if any(isinstance(module, (torch.nn.LSTM, torch.nn.Transformer)) for module in model.modules()):
            self.is_sequence.value = True
            self._max_seq_len = MAX_POLICY_TIMESTEP

        # State dtype policy: hl/hl_param -> uint8, others -> float32
        is_hl = (self.policy_name == 'hl')
        is_hl_param = (self.policy_name is not None and self.policy_name.startswith('hl_param'))
        state_dtype = np.uint8 if (is_hl or is_hl_param) else np.float32

        # Action dims/dtypes
        # Discrete for 'hl' (store single class id); continuous otherwise
        if is_hl:
            action_dtype = np.int64
            action_dim = 2
        else:
            # continuous: infer from projection layer if present, else fallback to 1
            action_dtype = np.float32
            try:
                if hasattr(model, 'output_dim'):
                    action_dim = model.output_dim
                else:
                    action_dim = 1
            except Exception:
                action_dim = 1

        # Build per-item shapes
        if self.is_sequence.value:
            state_item_shape = (self._max_seq_len, feat_dim)
            action_item_shape = (self._max_seq_len, 2) if is_hl else (self._max_seq_len, action_dim)
        else:
            state_item_shape = (feat_dim,)
            action_item_shape = (2,) if is_hl else (action_dim,)

        # Allocate all four buffers now using registry
        self._ensure_buffers(False, np.zeros(state_item_shape[-1], dtype=np.float32) if not self.is_sequence.value else np.zeros((1, state_item_shape[-1]), dtype=np.float32), np.zeros(action_item_shape[-1], dtype=np.float32) if not self.is_sequence.value else np.zeros((1, action_item_shape[-1]), dtype=np.float32) if not is_hl else np.array([0], dtype=np.int64), self.is_sequence.value)
        self._ensure_buffers(True, np.zeros(state_item_shape[-1], dtype=np.float32) if not self.is_sequence.value else np.zeros((1, state_item_shape[-1]), dtype=np.float32), np.zeros(action_item_shape[-1], dtype=np.float32) if not self.is_sequence.value else np.zeros((1, action_item_shape[-1]), dtype=np.float32) if not is_hl else np.array([0], dtype=np.int64), self.is_sequence.value)

    def _update_state_running(self, arr: np.ndarray):
        if arr is None:
            return
        x = np.asarray(arr, dtype=np.float32)
        if self._state_total_dim is None:
            self._state_total_dim = int(x.shape[-1]) if x.ndim >= 1 else 1
        if x.ndim == 1:
            rows = x.reshape(1, -1)
        else:
            rows = x
        start = self._feat_start
        tail_dim = max(0, rows.shape[-1] - start)
        if tail_dim <= 0:
            # Still update image prefix stats if configured
            pass
        # Image prefix stats (per-channel common mean/std over 64x64 contiguous blocks)
        if start > 0 and (start % self._img_block_pixels == 0):
            num_channels = start // self._img_block_pixels
            if self._img_channels is None:
                self._img_channels = int(num_channels)
                self._img_sum = np.zeros((self._img_channels,), dtype=np.float64)
                self._img_sumsq = np.zeros((self._img_channels,), dtype=np.float64)
                self._img_count = 0
            # Accumulate per-channel sums and sumsq over all rows
            # rows[:, :start] shape -> (R, start) -> reshape to (R, C, 4096)
            head = rows[:, :start].reshape(rows.shape[0], self._img_channels, self._img_block_pixels)
            # Sum across pixels, then across rows
            sum_per_row = head.sum(axis=2)  # (R, C)
            sumsq_per_row = (head * head).sum(axis=2)  # (R, C)
            self._img_sum += sum_per_row.sum(axis=0)
            self._img_sumsq += sumsq_per_row.sum(axis=0)
            self._img_count += int(rows.shape[0] * self._img_block_pixels)
        # Tail stats (non-image part) via Welford
        if tail_dim <= 0:
            return
        if self._mean_tail is None:
            self._mean_tail = np.zeros((tail_dim,), dtype=np.float32)
            self._M2_tail = np.zeros((tail_dim,), dtype=np.float32)
        for row in rows:
            tail = row[start:]
            self._n += 1
            delta = tail - self._mean_tail
            self._mean_tail += delta / float(self._n)
            self._M2_tail += delta * (tail - self._mean_tail)

    def _update_action_running(self, arr: np.ndarray):
        if arr is None:
            return
        a = np.asarray(arr)
        if a.dtype.kind != 'f':
            return
        if a.ndim == 1:
            rows = a.reshape(1, -1)
        else:
            rows = a
        if self._act_total_dim is None:
            self._act_total_dim = int(rows.shape[-1])
        if self._act_mean is None:
            self._act_mean = np.zeros((rows.shape[-1],), dtype=np.float32)
            self._act_M2 = np.zeros((rows.shape[-1],), dtype=np.float32)
        for row in rows:
            self._act_n += 1
            d = row.astype(np.float32) - self._act_mean
            self._act_mean += d / float(self._act_n)
            self._act_M2 += d * (row.astype(np.float32) - self._act_mean)

    def update_normalization(self):
        if getattr(self, 'freeze_normalization', None) is not None and self.freeze_normalization.value:
            return
        # Compute from running stats only (no full scans)
        if self._state_total_dim is not None:
            # Start with defaults for entire vector
            fm = np.ones((self._state_total_dim,), dtype=np.float32) * 128.0
            fs = np.ones((self._state_total_dim,), dtype=np.float32) * 128.0
            # Image prefix per-channel common mean/std over 64x64 blocks, if available
            if self._feat_start > 0 and (self._feat_start % self._img_block_pixels == 0) and self._img_sum is not None and self._img_count > 0:
                C = self._feat_start // self._img_block_pixels
                mean_c = (self._img_sum / float(self._img_count)).astype(np.float32)  # (C,)
                var_c = (self._img_sumsq / float(self._img_count)) - (mean_c.astype(np.float64) ** 2)
                var_c = np.maximum(var_c.astype(np.float64), 1e-8)
                std_c = np.sqrt(var_c).astype(np.float32)  # (C,)
                for c in range(C):
                    start_idx = c * self._img_block_pixels
                    end_idx = (c + 1) * self._img_block_pixels
                    fm[start_idx:end_idx] = mean_c[c]
                    fs[start_idx:end_idx] = std_c[c]
            # Tail stats from running Welford
            if self._n > 1 and self._mean_tail is not None and self._M2_tail is not None:
                var_tail = self._M2_tail / float(self._n - 1)
                fm[self._feat_start:] = self._mean_tail.astype(np.float32) if not NO_NORM_VEC else np.zeros_like(self._mean_tail)
                fs[self._feat_start:] = np.sqrt(var_tail + 1e-8).astype(np.float32) if not NO_NORM_VEC else np.ones_like(self._mean_tail)
            self.feature_mean = fm
            self.feature_std = fs
        if NORMALIZE_ACTIONS and self._act_n > 1 and self._act_mean is not None and self._act_M2 is not None and self._act_total_dim is not None:
            avar = self._act_M2 / float(self._act_n - 1)
            self.action_mean = self._act_mean.astype(np.float32).copy()
            self.action_std = np.sqrt(avar + 1e-8).astype(np.float32)
        # Persist to disk
        if self.model_save_path is not None and self.policy_name is not None and self.feature_mean is not None and self.feature_std is not None:
            mean_path = os.path.join(self.model_save_path, f'state_mean_{self.policy_name}.npy')
            std_path = os.path.join(self.model_save_path, f'state_std_{self.policy_name}.npy')
            try:
                np.save(mean_path, self.feature_mean)
                np.save(std_path, self.feature_std)
            except Exception:
                pass
        if NORMALIZE_ACTIONS and self.model_save_path is not None and self.policy_name is not None and self.action_mean is not None and self.action_std is not None:
            act_mean_path = os.path.join(self.model_save_path, f'action_mean_{self.policy_name}.npy')
            act_std_path = os.path.join(self.model_save_path, f'action_std_{self.policy_name}.npy')
            try:
                np.save(act_mean_path, self.action_mean)
                np.save(act_std_path, self.action_std)
            except Exception:
                pass
        self._last_norm_update_time = time.time()

    def save_normalization(self, mean_path=None, std_path=None):
        if self.feature_mean is not None and self.feature_std is not None:
            if mean_path is None or std_path is None:
                if self.model_save_path is not None and self.policy_name is not None:
                    mean_path = os.path.join(self.model_save_path, f'state_mean_{self.policy_name}.npy')
                    std_path = os.path.join(self.model_save_path, f'state_std_{self.policy_name}.npy')
            if mean_path is not None and std_path is not None:
                np.save(mean_path, self.feature_mean)
                np.save(std_path, self.feature_std)
        
        # Also save action normalization for continuous policies if available
        if self.action_mean is not None and self.action_std is not None and self.model_save_path is not None and self.policy_name is not None:
            act_mean_path = os.path.join(self.model_save_path, f'action_mean_{self.policy_name}.npy')
            act_std_path = os.path.join(self.model_save_path, f'action_std_{self.policy_name}.npy')
            np.save(act_mean_path, self.action_mean)
            np.save(act_std_path, self.action_std)
        self._last_save_time = time.time()

    def load_normalization(self, mean_path=None, std_path=None):
        if mean_path is None or std_path is None:
            if self.model_save_path is not None and self.policy_name is not None:
                mean_path = os.path.join(self.model_save_path, f'state_mean_{self.policy_name}.npy')
                std_path = os.path.join(self.model_save_path, f'state_std_{self.policy_name}.npy')
        if mean_path is not None and std_path is not None and os.path.exists(mean_path) and os.path.exists(std_path):
            self.feature_mean = np.load(mean_path)
            self.feature_std = np.load(std_path)
        # Try to load action normalization if present
        if self.model_save_path is not None and self.policy_name is not None:
            act_mean_path = os.path.join(self.model_save_path, f'action_mean_{self.policy_name}.npy')
            act_std_path = os.path.join(self.model_save_path, f'action_std_{self.policy_name}.npy')
            if os.path.exists(act_mean_path) and os.path.exists(act_std_path):
                self.action_mean = np.load(act_mean_path)
                self.action_std = np.load(act_std_path)

    def normalize_state(self, state_tensor):
        # Always load means/stds from disk for consistency across processes
        if self.model_save_path is None or self.policy_name is None:
            return state_tensor
        mean_path = os.path.join(self.model_save_path, f'state_mean_{self.policy_name}.npy')
        std_path = os.path.join(self.model_save_path, f'state_std_{self.policy_name}.npy')
        if not (os.path.exists(mean_path) and os.path.exists(std_path)):
            return state_tensor
        try:
            fm = np.load(mean_path)
            fs = np.load(std_path)
        except Exception:
            return state_tensor
        is_torch = isinstance(state_tensor, torch.Tensor)
        dev = state_tensor.device if is_torch else self.device
        t = state_tensor if is_torch else torch.as_tensor(state_tensor, dtype=torch.float32, device=dev)
        mean = torch.as_tensor(fm, dtype=torch.float32, device=dev)
        std = torch.as_tensor(fs, dtype=torch.float32, device=dev)
        while mean.dim() < t.dim():
            mean = mean.unsqueeze(0)
            std = std.unsqueeze(0)
        out = (t - mean) / (std + 1e-8)
        return out if is_torch else out.detach().cpu().numpy()
    
    def normalize_action(self, action_tensor):
        # For discrete HL, do nothing
        if self.policy_name == 'hl':
            return action_tensor
        if self.model_save_path is None or self.policy_name is None:
            return action_tensor
        act_mean_path = os.path.join(self.model_save_path, f'action_mean_{self.policy_name}.npy')
        act_std_path = os.path.join(self.model_save_path, f'action_std_{self.policy_name}.npy')
        if not (os.path.exists(act_mean_path) and os.path.exists(act_std_path)):
            return action_tensor
        try:
            am = np.load(act_mean_path)
            ast = np.load(act_std_path)
        except Exception:
            return action_tensor
        is_torch = isinstance(action_tensor, torch.Tensor)
        dev = action_tensor.device if is_torch else self.device
        t = action_tensor if is_torch else torch.as_tensor(action_tensor, dtype=torch.float32, device=dev)
        mean = torch.as_tensor(am, dtype=torch.float32, device=dev)
        std = torch.as_tensor(ast, dtype=torch.float32, device=dev)
        while mean.dim() < t.dim():
            mean = mean.unsqueeze(0)
            std = std.unsqueeze(0)
        out = (t - mean) / (std + 1e-8)
        return out if is_torch else out.detach().cpu().numpy()

    def __len__(self):
        # Report training capacity for compatibility
        if self._state_shape is not None:
            return int(self._state_shape[0])
        return int(self.max_size)
    
    def __getitem__(self, idx):
        self._attach_arrays_if_needed()
        with self.data_lock:
            if self._state_arr is None or self._action_arr is None:
                return None, None
            if idx >= self._state_arr.shape[0]:
                return None, None
            state = self._state_arr[idx]
            action = self._action_arr[idx]
        state = self.normalize_state(state)
        action = self.normalize_action(action)
        return state, action
    
    def add_samples(self, samples):
        is_validation = random.random() < self.validation_split # decide whether or not whole sample set is validation or training, prevent leakage
        state_tensors = []
        action_tensors = []
        t_tensors = []
        # Local class count accumulator
        local_counts = {}

        # Check if state is a sequence (has more than 1 dimension)
        if len(samples[-1][0].shape) > 1 and samples[-1][0].shape[0] > 1:
            self.is_sequence.value = True
        
        for state, action, t in samples:
            # Convert to numpy arrays
            if isinstance(state, np.ndarray):
                state_tensor = state.copy()
            else:
                state_tensor = np.array(state, dtype=np.float32, copy=True)
            # Convert to float32 for training regardless of buffer dtype
            state_tensor = state_tensor.astype(np.float32, copy=False)

            if isinstance(action, np.ndarray):
                if action.dtype in [np.int32, np.int64] or np.issubdtype(action.dtype, np.integer):
                    action_tensor = action.astype(np.int64, copy=True)
                else:
                    action_tensor = action.astype(np.float32, copy=True)
            elif not np.isnan(action):
                if isinstance(action, int):
                    action_tensor = np.array([action], dtype=np.int64)
                else:
                    action_tensor = np.array(action, dtype=np.float32)
            else:
                action_tensor = None

            # Update streaming stats from this sample (sequence-aware)
            self._update_state_running(state_tensor)
            if action_tensor is not None:
                self._update_action_running(action_tensor)

            state_tensors.append(state_tensor)
            if action_tensor is not None:
                action_tensors.append(action_tensor)
            if t < MAX_POLICY_TIMESTEP:
                t_tensors.append(t)
            # Update local class counts for HL dataset only
            if self.policy_name == 'hl' and action_tensor is not None:
                # Try to extract a scalar class id
                if isinstance(action, (int, np.integer)):
                    cid = (int(action) // (10 ** (len(self.vararg_config) - 1))) % 10
                    local_counts[cid] = local_counts.get(cid, 0) + 1
                else:
                    arr = np.array(action)
                    if arr.ndim == 0:
                        cid = (int(arr) // (10 ** (len(self.vararg_config) - 1))) % 10
                        local_counts[cid] = local_counts.get(cid, 0) + 1
                    elif arr.ndim == 1 and arr.size == 1:
                        cid = (int(arr.item()) // (10 ** (len(self.vararg_config) - 1))) % 10
                        local_counts[cid] = local_counts.get(cid, 0) + 1
                    elif arr.ndim == 1 and arr.shape[0] == 2:
                        cid = (int(arr[0]) // (10 ** (len(self.vararg_config) - 1))) % 10
                        local_counts[cid] = local_counts.get(cid, 0) + 1
                    else:
                        raise Exception("Invalid action tensor shape: " + str(arr.shape))

        # Ensure shared memory buffers exist
        example_state = state_tensors[-1] if len(state_tensors) > 0 else None
        example_action = action_tensors[-1] if len(action_tensors) > 0 else None
        if example_state is not None and example_action is not None:
            self._ensure_buffers(is_validation, np.asarray(example_state), np.asarray(example_action), self.is_sequence.value)
        self._attach_arrays_if_needed()

        if self.is_sequence.value:
            if is_validation:
                if self._should_accept_samples():
                    with self.data_lock:
                        cap = self._v_state_arr.shape[0]
                        pos = self._w_val.value % cap
                        s_seq = state_tensors[-1]
                        # write state (pad/truncate)
                        if s_seq.ndim == 1:
                            s_seq = s_seq.reshape(1, -1)
                        T = int(min(self._max_seq_len, s_seq.shape[0]))
                        self._v_state_arr[pos, :, :].fill(np.nan)
                        self._v_state_arr[pos, :T, :] = s_seq[:T]
                        # write actions
                        if self.policy_name == 'hl':
                            self._v_action_arr[pos, :, :].fill(-1)
                            # place actions at their exact timesteps if ts provided
                            if t_tensors and isinstance(t_tensors, list) and len(t_tensors) > 0:
                                ts_list = t_tensors
                            else:
                                ts_list = list(range(T))
                            a_seq = np.asarray(action_tensors, dtype=np.int64)
                            for k, ts in enumerate(ts_list[:len(a_seq)]):
                                if 0 <= int(ts) < self._max_seq_len:
                                    self._v_action_arr[pos, int(ts), :] = a_seq[k]
                        else:
                            a_seq = np.asarray(action_tensors, dtype=np.float32)
                            if a_seq.ndim == 1:
                                a_seq = a_seq.reshape(-1, 1)
                            self._v_action_arr[pos, :, :].fill(np.nan)
                            if t_tensors and isinstance(t_tensors, list) and len(t_tensors) > 0:
                                ts_list = t_tensors
                            else:
                                ts_list = list(range(T))
                            for k, ts in enumerate(ts_list[:a_seq.shape[0]]):
                                if 0 <= int(ts) < self._max_seq_len:
                                    self._v_action_arr[pos, int(ts), :a_seq.shape[1]] = a_seq[k]
                        # write ts
                        self.validation_ts[pos] = t_tensors
                        self._w_val.value = (self._w_val.value + 1) % (cap * 2)
                        self._filled_val.value = min(self._filled_val.value + 1, cap)
                        self.samples_written_val.value = int(self.samples_written_val.value) + 1
            else:
                if self._should_accept_samples():
                    with self.data_lock:
                        cap = self._state_arr.shape[0]
                        pos = self._w_train.value % cap
                        s_seq = state_tensors[-1]
                        if s_seq.ndim == 1:
                            s_seq = s_seq.reshape(1, -1)
                        T = int(min(self._max_seq_len, s_seq.shape[0]))
                        should_write = random.random() < 0.5 or self._filled_train.value < cap
                        if should_write:
                            self._state_arr[pos, :, :].fill(np.nan)
                            self._state_arr[pos, :T, :] = s_seq[:T]
                        if self.policy_name == 'hl':
                            if should_write:
                                self._action_arr[pos, :, :].fill(-1)
                                if t_tensors and isinstance(t_tensors, list) and len(t_tensors) > 0:
                                    ts_list = t_tensors
                                else:
                                    ts_list = list(range(T))
                                a_seq = np.asarray(action_tensors, dtype=np.int64)
                                for k, ts in enumerate(ts_list[:len(a_seq)]):
                                    if 0 <= int(ts) < self._max_seq_len:
                                        self._action_arr[pos, int(ts), :] = a_seq[k]
                        else:
                            if should_write:
                                a_seq = np.asarray(action_tensors, dtype=np.float32)
                                if a_seq.ndim == 1:
                                    a_seq = a_seq.reshape(-1, 1)
                                self._action_arr[pos, :, :].fill(np.nan)
                                if t_tensors and isinstance(t_tensors, list) and len(t_tensors) > 0:
                                    ts_list = t_tensors
                                else:
                                    ts_list = list(range(T))
                                for k, ts in enumerate(ts_list[:a_seq.shape[0]]):
                                    if 0 <= int(ts) < self._max_seq_len:
                                        self._action_arr[pos, int(ts), :a_seq.shape[1]] = a_seq[k]
                        if should_write:
                            self.ts[pos] = t_tensors
                        self._w_train.value = (self._w_train.value + 1) % (cap * 2)
                        self._filled_train.value = min(self._filled_train.value + 1, cap)
                        # Count one training sample row written
                        self.samples_written_train.value = int(self.samples_written_train.value) + 1
        else:
            if is_validation:
                for s, a, tt in zip(state_tensors, action_tensors, t_tensors):
                    if self._should_accept_samples():
                        with self.data_lock:
                            cap = self._v_state_arr.shape[0]
                            pos = self._w_val.value % cap
                            self._v_state_arr[pos, ...] = np.asarray(s, dtype=np.float32)
                            if self.policy_name == 'hl':
                                self._v_action_arr[pos, ...] = np.asarray([a], dtype=np.int64)
                            else:
                                self._v_action_arr[pos, ...] = np.asarray(a, dtype=np.float32)
                            self.validation_ts[pos] = tt
                            self._w_val.value = (self._w_val.value + 1) % (cap * 2)
                            self._filled_val.value = min(self._filled_val.value + 1, cap)
                            # Count per-row validation write
                            self.samples_written_val.value = int(self.samples_written_val.value) + 1
            else:
                for s, a, tt in zip(state_tensors, action_tensors, t_tensors):
                    if self._should_accept_samples():
                        with self.data_lock:
                            cap = self._state_arr.shape[0]
                            pos = self._w_train.value % cap
                            should_write = random.random() < 0.5 or self._filled_train.value < cap
                            if should_write:
                                self._state_arr[pos, ...] = np.asarray(s, dtype=np.float32)
                                if self.policy_name == 'hl':
                                    self._action_arr[pos, ...] = np.asarray([a], dtype=np.int64)
                                else:
                                    self._action_arr[pos, ...] = np.asarray(a, dtype=np.float32)
                                self.ts[pos] = tt
                            self._w_train.value = (self._w_train.value + 1) % (cap * 2)
                            self._filled_train.value = min(self._filled_train.value + 1, cap)
                            # Count per-row training write
                            self.samples_written_train.value = int(self.samples_written_train.value) + 1

        # Trigger garbage collection in the manager process after large mutations
        try:
            if self._manager_ref is not None:
                self._manager_ref.gc_collect()
        except Exception:
            pass

        # Merge local class counts into shared counts
        if self.policy_name == 'hl' and local_counts:
            for cid, cnt in local_counts.items():
                prev = int(self.class_counts.get(cid, 0))
                self.class_counts[cid] = prev + cnt
                self.total_class_count.value += cnt

        if self.log_frequency > 0 and self.sample_count % self.log_frequency == 0:
            print(f'Server: {self.policy_name} -- Utilization: states {self._filled_train.value}/{self.max_size} ({self._filled_train.value/self.max_size*100:.1f}%), val_states {self._filled_val.value}/{self.max_size//4} ({(self._filled_val.value/(self.max_size//4))*100:.1f}%)')

        # Update normalization after adding samples
        if (not self.freeze_normalization.value) and self.update_normalization_interval > 0 and self.sample_count % self.update_normalization_interval == 0:   
            self.update_normalization()
            self.save_normalization()
        self.sample_count += 1

    def get_all_data(self):
        self.load_normalization()
        self._attach_arrays_if_needed()
        with self.data_lock:
            if self._state_arr is None or self._action_arr is None:
                return [], []
            cap = self._state_arr.shape[0]
            filled = int(self._filled_train.value)
            if filled == 0:
                return [], []
            start = (int(self._w_train.value) - filled) % (cap * 2)
            out_s, out_a = [], []
            for i in range(filled):
                idx = (start + i) % cap
                s = self._state_arr[idx]
                a = self._action_arr[idx]
                out_s.append(self.normalize_state(s))
                out_a.append(self.normalize_action(a))
            return out_s, out_a
    
    def get_validation_data(self):
        self.load_normalization()
        self._attach_arrays_if_needed()
        with self.data_lock:
            if self._v_state_arr is None or self._v_action_arr is None:
                return [], []
            cap = self._v_state_arr.shape[0]
            filled = int(self._filled_val.value)
            if filled == 0:
                return [], []
            start = (int(self._w_val.value) - filled) % (cap * 2)
            out_s, out_a = [], []
            for i in range(filled):
                idx = (start + i) % cap
                s = self._v_state_arr[idx]
                a = self._v_action_arr[idx]
                out_s.append(self.normalize_state(s))
                out_a.append(self.normalize_action(a))
            return out_s, out_a
    
    def get_validation_subset(self):
        self.load_normalization()
        self._attach_arrays_if_needed()
        if self._v_state_arr is None or self._v_action_arr is None:
            return None, None
        cap = self._v_state_arr.shape[0]
        filled = int(self._filled_val.value)
        if filled == 0:
            return None, None
        # map to ring
        selected_states = []
        selected_actions = []
        selected_ts = []
        batch_size = min(self.batch_size, filled)
        for _ in range(batch_size):
            i = np.random.randint(0, filled)
            write_pos = self._w_val.value % cap
            exclusion_size = max(1, filled // 10)  # At least 1 sample to exclude
            exclusion_start = write_pos
            exclusion_end = (write_pos + exclusion_size) % cap
            if exclusion_start <= exclusion_end:
                in_exclusion = exclusion_start <= i < exclusion_end
            else:
                in_exclusion = i >= exclusion_start or i < exclusion_end

            while in_exclusion:
                i = np.random.randint(0, filled)
                if exclusion_start <= exclusion_end:
                    in_exclusion = exclusion_start <= i < exclusion_end
                else:
                    in_exclusion = i >= exclusion_start or i < exclusion_end

            s = self._v_state_arr[i].copy()
            a = self._v_action_arr[i].copy()
            t = self.validation_ts[i]
            selected_states.append(self.normalize_state(torch.tensor(s)))
            selected_actions.append(self.normalize_action(torch.tensor(a)))
            selected_ts.append(t)

        if self.is_sequence.value:
            random_indices = [len(ts) - 1 for ts in selected_ts]
            selected_states = [s[:selected_ts[i][random_indices[i]]+1] for i, s in enumerate(selected_states)]
            selected_actions = [a[:selected_ts[i][random_indices[i]]+1] for i, a in enumerate(selected_actions)]
            selected_ts = [ts[:random_indices[i]+1] for i, ts in enumerate(selected_ts)]

            sequence_lengths = []
            noisy_states = []

            for s in selected_states:
                if len(s.shape) > 1:
                    augmented_s = s.clone()
                    sequence_lengths.append(s.shape[0])
                else:
                    augmented_s = s.clone()
                    augmented_s = augmented_s.unsqueeze(0)
                    sequence_lengths.append(1)

                noisy_states.append(augmented_s)

            padded_sequences = pad_sequence(noisy_states, batch_first=True, padding_value=0.0)

            packed_sequences = pack_padded_sequence(
                padded_sequences, 
                sequence_lengths, 
                batch_first=True, 
                enforce_sorted=False
            )

            if self.policy_name == 'hl':
                padded_actions = []
                max_action_len = max(len(a) for a in selected_actions)
                for a in selected_actions:
                    if len(a) < max_action_len:
                        padding = torch.full((max_action_len - len(a), 2), -1, dtype=a.dtype)
                        padded_a = torch.cat([a, padding])
                    else:
                        padded_a = a
                    padded_actions.append(padded_a)
                selected_actions = padded_actions
            else:
                padded_actions = []
                max_action_len = max(len(a) for a in selected_actions)
                for a in selected_actions:
                    if len(a) < max_action_len:
                        if len(a.shape) > 1:
                            padding_shape = (max_action_len - len(a), a.shape[1])
                        else:
                            padding_shape = (max_action_len - len(a),)
                        padding = torch.zeros(padding_shape, dtype=a.dtype)
                        padded_a = torch.cat([a, padding])
                    else:
                        padded_a = a
                    padded_actions.append(padded_a)
                selected_actions = padded_actions

            if selected_actions and selected_actions[0].dtype in [torch.LongTensor, torch.IntTensor]:
                return packed_sequences.to(self.device), torch.stack(selected_actions).to(self.device), selected_ts
            else:
                return packed_sequences.to(self.device), torch.stack(selected_actions).to(self.device), selected_ts
        else:
            noisy_states = []
            for s in selected_states:
                noisy_states.append(s)
            return torch.stack(noisy_states).to(self.device), torch.stack(selected_actions).to(self.device)
    
    def get_dataloader(self, shuffle=True):
        self.load_normalization()

        # If no buffers yet, nothing to load
        self._attach_arrays_if_needed()
        with self.data_lock:
            if self._state_arr is None or self._action_arr is None:
                return None
        
        # Custom collate function to handle variable-sized sequences
        def collate_fn(batch):
            states, actions = zip(*batch)
            
            # If states are sequences, pad them to the same length
            if self.is_sequence:
                # Find max sequence length
                max_seq_len = max(s.shape[0] if len(s.shape) > 1 else 1 for s in states)
                
                # Pad sequences
                padded_states = []
                for s in states:
                    if len(s.shape) > 1:
                        # Pad sequence to max_seq_len
                        pad_size = max_seq_len - s.shape[0]
                        if pad_size > 0:
                            padding = torch.zeros((pad_size, s.shape[1]), device=self.device)
                            padded_s = torch.cat([s, padding], dim=0)
                        else:
                            padded_s = s
                    else:
                        # Convert single state to sequence of length 1
                        padded_s = torch.cat([s.unsqueeze(0), torch.zeros((max_seq_len-1, len(s)), device=self.device)], dim=0)
                    padded_states.append(padded_s)
                
                states_tensor = torch.stack(padded_states)
            else:
                states_tensor = torch.stack(states)
            
            actions_tensor = torch.stack(actions)
            return states_tensor, actions_tensor
        
        self._attach_arrays_if_needed()
        if self._state_arr is None or self._action_arr is None:
            return None
        num_items = int(min(self._filled_train.value, self._state_arr.shape[0]))
        indices = torch.arange(num_items)
        dataset = torch.utils.data.TensorDataset(indices)
        
        def _collate_fn(batch):
            idxs = [i.item() for (i,) in batch]
            pairs = [(self._state_arr[i], self._action_arr[i]) for i in idxs]
            return collate_fn(pairs)
        
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            collate_fn=_collate_fn,
            num_workers=0
        )

    def get_random_subset(self):
        self.load_normalization()
        self._attach_arrays_if_needed()
        if self._state_arr is None or self._action_arr is None:
            return None, None
        cap = self._state_arr.shape[0]
        filled = int(self._filled_train.value)
        if filled == 0:
            return None, None
        selected_states = []
        selected_actions = []
        selected_ts = []
        batch_size = min(self.batch_size, filled)
        for _ in range(batch_size):
            i = np.random.randint(0, filled)
            # Calculate write position in the ring buffer
            write_pos = self._w_train.value % cap
            
            # Avoid selecting from the next 10% of the dataset ahead of write position
            exclusion_size = max(1, filled // 10)  # At least 1 sample to exclude
            
            # Calculate exclusion range accounting for ring buffer wraparound
            exclusion_start = write_pos
            exclusion_end = (write_pos + exclusion_size) % cap
            
            # Check if i falls in exclusion zone
            if exclusion_start <= exclusion_end:
                # No wraparound case
                in_exclusion = exclusion_start <= i < exclusion_end
            else:
                # Wraparound case
                in_exclusion = i >= exclusion_start or i < exclusion_end
            
            while in_exclusion:
                i = np.random.randint(0, filled)
                if exclusion_start <= exclusion_end:
                    in_exclusion = exclusion_start <= i < exclusion_end
                else:
                    in_exclusion = i >= exclusion_start or i < exclusion_end

            s = self._state_arr[i].copy()
            a = self._action_arr[i].copy()
            t = self.ts[i]
            selected_states.append(self.normalize_state(torch.tensor(s)))
            selected_actions.append(self.normalize_action(torch.tensor(a)))
            selected_ts.append(t)

        if self.is_sequence.value:
            random_indices = [len(ts) - 1 for ts in selected_ts]
            selected_states = [s[:selected_ts[i][random_indices[i]]+1] for i, s in enumerate(selected_states)]
            selected_actions = [a[:selected_ts[i][random_indices[i]]+1] for i, a in enumerate(selected_actions)]
            selected_ts =  [ts[:random_indices[i]+1] for i, ts in enumerate(selected_ts)]

        # if self.policy_name == 'hl':
        #    selected_actions = [a.long() for a in selected_actions]
        
        # If states are sequences, handle them appropriately
        if self.is_sequence.value:
            sequence_lengths = []
            noisy_states = []
            
            for s in selected_states:
                if len(s.shape) > 1:
                    # More sophisticated data augmentation for sequences
                    augmented_s = s.clone()
                    # Add Gaussian noise with sigma=0.1
                    # noise = torch.normal(0, 0.0a, size=augmented_s.shape)
                    # augmented_s = augmented_s + noise
                    
                    sequence_lengths.append(s.shape[0])
                else:
                    # More sophisticated data augmentation for single states
                    augmented_s = s.clone()
                    # Add Gaussian noise with sigma=0.1
                    # noise = torch.normal(0, 0.0, size=augmented_s.shape)
                    # augmented_s = augmented_s + noise
                    
                    # Convert to sequence of length 1
                    augmented_s = augmented_s.unsqueeze(0)
                    sequence_lengths.append(1)
                
                noisy_states.append(augmented_s)
            
            # Pad sequences to same length
            padded_sequences = pad_sequence(noisy_states, batch_first=True, padding_value=0.0)
            
            # Pack padded sequences
            packed_sequences = pack_padded_sequence(
                padded_sequences, 
                sequence_lengths, 
                batch_first=True, 
                enforce_sorted=False
            )

            # Pad actions to same length as well
            if self.policy_name == 'hl':
                # For HL (discrete actions), pad with -1
                padded_actions = []
                max_action_len = max(len(a) for a in selected_actions)
                for a in selected_actions:
                    if len(a) < max_action_len:
                        padding = torch.full((max_action_len - len(a), 2), -1, dtype=a.dtype)
                        padded_a = torch.cat([a, padding])
                    else:
                        padded_a = a
                    padded_actions.append(padded_a)
                selected_actions = padded_actions
            else:
                # For continuous actions, pad with zeros
                padded_actions = []
                max_action_len = max(len(a) for a in selected_actions)
                for a in selected_actions:
                    if len(a) < max_action_len:
                        if len(a.shape) > 1:
                            padding_shape = (max_action_len - len(a), a.shape[1])
                        else:
                            padding_shape = (max_action_len - len(a),)
                        padding = torch.zeros(padding_shape, dtype=a.dtype)
                        padded_a = torch.cat([a, padding])
                    else:
                        padded_a = a
                    padded_actions.append(padded_a)
                selected_actions = padded_actions
            
            if selected_actions[0].dtype in [torch.LongTensor, torch.IntTensor]:
                return packed_sequences.to(self.device), torch.stack(selected_actions).to(self.device), selected_ts
            else:
                return packed_sequences.to(self.device), torch.stack(selected_actions).to(self.device), selected_ts
        else:
            # Add noise to non-sequential states
            noisy_states = []
            for s in selected_states:
                # Add Gaussian noise with sigma=0.1
                # noise = torch.normal(0, 0.0, size=s.shape)
                noisy_s = s
                noisy_states.append(noisy_s)
            return torch.stack(noisy_states).to(self.device), torch.stack(selected_actions).to(self.device)

class ThreadSafeTrajectoryDataset:
    def __init__(self, manager, max_trajectories=500):
        self.data_lock = manager.Lock()
        self.trajectories = manager.list()  # List of state trajectories
        self.max_trajectories = max_trajectories
        # Successful rollout trajectories with arrays needed for sample building
        self.success_trajectories = manager.list()
        self.max_success_trajectories = max_trajectories
        
        # Manager-side GC hook (mirrors ThreadSafeDataset)
        self._manager_ref = None
        try:
            addr = manager.address
            auth = bytes(getattr(manager, '_authkey', b'')) if hasattr(manager, '_authkey') else manager._authkey
            self._manager_ref = PicklableManagerRef(addr, auth)
        except Exception:
            self._manager_ref = None
    
    def _gc(self):
        try:
            gc.collect()
        except Exception:
            pass
        try:
            if self._manager_ref is not None:
                self._manager_ref.gc_collect()
        except Exception:
            pass
        
    def __len__(self):
        with self.data_lock:
            n = len(self.trajectories)
        self._gc()
        return n
    
    def add_trajectory(self, trajectory):
        with self.data_lock:
            self.trajectories.append(trajectory)
            
            # If we exceed the maximum size, remove oldest trajectories (FIFO)
            while len(self.trajectories) > self.max_trajectories:
                self.trajectories.pop(0)
        self._gc()
    
    def add_success_trajectory(self, trajectory):
        with self.data_lock:
            self.success_trajectories.append(trajectory)
            while len(self.success_trajectories) > self.max_success_trajectories:
                self.success_trajectories.pop(0)
        self._gc()

    def get_trajectory(self, idx=None):
        with self.data_lock:
            if not self.trajectories:
                result = None
            else:
                if idx is None:
                    # Return a random trajectory by default
                    result = random.choice(self.trajectories)
                elif idx >= len(self.trajectories):
                    result = None
                else:
                    result = self.trajectories[idx]
        self._gc()
        return result
    
    def get_success_trajectory(self, idx=None):
        with self.data_lock:
            if not self.success_trajectories:
                result = None
            else:
                if idx is None:
                    result = random.choice(self.success_trajectories)
                elif idx >= len(self.success_trajectories):
                    result = None
                else:
                    result = self.success_trajectories[idx]
        self._gc()
        return result

    def get_all_trajectories(self):
        with self.data_lock:
            result = self.trajectories.copy()
        self._gc()
        return result
class PlanServer():
    """
    Server for generating plans and collecting training data.
    
    This class:
    1. Generates plans using the symbolic planner
    2. Executes plans to collect training data
    3. Shares collected data with the TrainServer
    """
    
    def __init__(self, config, acts, shared_datasets, trajectory_dataset=None, recur_hl=False, idx=0, separate_hl_param=False, plan_lock=None, model_locks=None, model_save_path=None, running_flag=None, time_before_train=60, time_before_rollout=120, time_before_feedback=180, total_run_time=300, start_time=None):
        """
        Initializes the PlanServer.
        
        Args:
            config: Configuration dictionary
            acts: List of available action types
            shared_datasets: Dictionary of thread-safe datasets for each policy
            trajectory_dataset: Thread-safe dataset for trajectories (default: None)
            idx: Server index (default: 0)
            time_before_train: Time before training starts (seconds)
            time_before_rollout: Time before rollout starts (seconds)
            time_before_feedback: Time before feedback starts (seconds)
            total_run_time: Total run time (seconds)
        """
        self.config = config
        self.acts = acts
        self.shared_datasets = shared_datasets
        self.trajectory_dataset = trajectory_dataset
        self.recur_hl = recur_hl
        self.idx = idx
        self.separate_hl_param = separate_hl_param
        self.plan_lock = plan_lock
        self.model_locks = model_locks
        self.env = config['sim_cls']()
        self.model_save_path = model_save_path
        self.running_flag = running_flag if running_flag is not None else mp.Value('b', True)
        
        # Store timing parameters
        self.time_before_train = time_before_train
        self.time_before_rollout = time_before_rollout
        self.time_before_feedback = time_before_feedback
        self.total_run_time = total_run_time
        self.start_time = start_time

        # Success-rate tracking (populated after feedback begins)
        self._last_success_read_ts = 0.0
        self._current_success_rate = None
        self._current_success_samples = 0
        # Planning time tracking (moving window)
        self._plan_durations = deque(maxlen=20)
        self._last_plan_time_print_ts = 0.0

    def run(self):
        """
        Runs the planning loop.
        
        This method:
        1. Continuously generates and executes plans
        2. Collects training data from successful plans
        3. Shares collected data with the TrainServer
        """
        start_time = self.start_time if self.start_time is not None else time.time()
        while self.running_flag.value and time.time() - start_time < self.total_run_time:
            # Once feedback starts, periodically read current success rate from rollout stats
            if time.time() - start_time > self.time_before_feedback:
                now_ts = time.time()
                if now_ts - self._last_success_read_ts > 60.0:
                    rate, n = self.read_policy_success_rate(window=100)
                    self._current_success_rate = rate
                    self._current_success_samples = n
                    self._last_success_read_ts = now_ts
                    if rate is not None:
                        print(f"[PlanServer:{self.idx}] Current policy success rate: {rate:.3f} over {n} rollouts")
            if time.time() - start_time < self.time_before_train or (time.time() - start_time > self.time_before_feedback):
                # Check if there's a trajectory to use
                trajectory = None
                r = random.random()
                # Calculate probability based on time since feedback started
                prob_use_trajectory = 0.0
                if self.trajectory_dataset is not None:
                    feedback_start_time = start_time + self.time_before_feedback
                    current_time = time.time()
                    if current_time >= feedback_start_time:
                        time_since_feedback = current_time - feedback_start_time
                        if time_since_feedback <= TIME_TO_WARMUP:
                            # Scale from 0 to FINAL_PROB_USE_TRAJECTORY over TIME_TO_WARMUP seconds
                            prob_use_trajectory = (time_since_feedback / TIME_TO_WARMUP) * FINAL_PROB_USE_TRAJECTORY
                        else:
                            # After warmup, use full probability
                            prob_use_trajectory = FINAL_PROB_USE_TRAJECTORY
                
                if self.trajectory_dataset is not None and r < prob_use_trajectory:
                    # Mixture: with probability equal to current success rate, draw a successful run
                    draw_success = False
                    if self._current_success_rate is not None:
                        draw_success = (random.random() < float(self._current_success_rate))
                    if draw_success:
                        trajectory = self.trajectory_dataset.get_success_trajectory()
                    else:
                        trajectory = self.trajectory_dataset.get_trajectory()

                if trajectory is not None:
                    print("loading from trajectory")
                    # For now, retrieve but don't use beyond init resetting
                    try:
                        init_state = trajectory.get('earliest_event_state', None)
                        init_obs = self.env.reset_to_state(np.array(init_state).copy()) if init_state is not None else self.env.reset()[0]
                    except Exception:
                        init_obs = self.env.reset()[0]

                    # If we drew a successful run payload, push samples directly
                    if draw_success:
                        from opentamp.minimal_tamp.custom_rollout_logic import FullobsNavCustomRolloutLogic
                        built = FullobsNavCustomRolloutLogic.build_sample_entries(
                            self.acts,
                            trajectory['obs_hist'],
                            trajectory['task_idx'],
                            trajectory['task_param'],
                            trajectory['action'],
                            trajectory['hl_selected_objects'],
                            trajectory['timesteps']
                        )
                        for pol_name, pol_samples in built.items():
                            if pol_name in self.shared_datasets and pol_samples and self.shared_datasets[pol_name]._should_accept_samples():
                                self.shared_datasets[pol_name].add_samples(pol_samples)
                        # Sleep for the current average planner time to simulate solve pacing
                        avg_dt, _n = self.get_average_plan_time()
                        if avg_dt is not None and avg_dt > 0:
                            time.sleep(avg_dt)
                        # Continue to next loop iteration after injecting samples
                        continue
                else:
                    init_obs = self.env.reset()[0]

                pln_ctx = self.config['pln_ctx_method'](self.env, trajectory=trajectory, model_save_path=self.model_save_path, acts=self.acts, config=self.config, model_locks=self.model_locks)

                _t0 = time.time()
                plan, pln_ctx, samples, frames = produce_plan(
                    self.config['domain_file'], 
                    self.config['acts_file'], 
                    self.config['problem_file'], 
                    self.acts, 
                    self.config['custom_plan_logic_cls'](), 
                    self.config['custom_rollout_logic_cls'](), 
                    self.env,
                    pln_ctx,
                    init_obs,
                    label='plan_server_'+str(self.idx),
                    recur_hl=self.recur_hl,
                    separate_hl_param=self.separate_hl_param, 
                    plan_lock=self.plan_lock,
                )
                # Record planning time
                _dt = time.time() - _t0
                self._plan_durations.append(_dt)
                # Periodically print moving average (every 60s)
                _now = time.time()
                if _now - self._last_plan_time_print_ts > 60.0:
                    avg, n = self.get_average_plan_time()
                    if avg is not None:
                        print(f"[PlanServer:{self.idx}] Avg produce_plan time (last {n}): {avg:.3f}s")
                    self._last_plan_time_print_ts = _now

                if plan is None:
                    print("PLAN UNSOLVABLE -- SKIPPING SOLVE")
                    continue

                if DEBUG:
                    print('Plan Done!')

                # populate each training job
                for pol_name, pol_samples in samples.items():
                    if pol_samples and pol_samples[0][2] < MAX_POLICY_TIMESTEP and self.shared_datasets[pol_name]._should_accept_samples(): # check that a sample doesn't start after the max policy horizon
                        self.shared_datasets[pol_name].add_samples(pol_samples)

                if DEBUG:
                    print('Samples added!')
                
                del pol_samples
                del plan
                del pln_ctx
                del samples
                del frames
                gc.collect()
            else:
                time.sleep(1)

    def stop(self):
        """
        Stops the planning loop.
        
        This method sets the running flag to False.
        """
        self.running_flag.value = False

    def get_average_plan_time(self, window=20):
        """
        Compute the average time to execute produce_plan over the last N calls.
        
        Args:
            window: Number of most recent recorded calls to consider (default 20).
        Returns:
            (avg_seconds, count): Tuple where avg_seconds is a float or None if no data,
            and count is the number of samples used.
        """
        if not self._plan_durations:
            return None, 0
        if window <= 0:
            window = 20
        durs = list(self._plan_durations)[-window:]
        n = len(durs)
        if n == 0:
            return None, 0
        return float(sum(durs)) / float(n), n
        
    def read_policy_success_rate(self, window=100):
        stats_dir = os.path.join(os.path.dirname(self.model_save_path), "stats")
        if not os.path.isdir(stats_dir):
            return None, 0
        files = glob.glob(os.path.join(stats_dir, "rollout_stats_server*.json"))
        if not files:
            return None, 0

        entries = []
        for fp in files:
            with open(fp, 'r') as f:
                data = json.load(f)
            if isinstance(data, list):
                for d in data[-window:]:  # local trim before global sort
                    if isinstance(d, dict):
                        ts = d.get('timestamp', None)
                        succ = d.get('no_task_failure', None)
                        if ts is not None and isinstance(succ, (bool, int)):
                            entries.append((float(ts), 1 if bool(succ) else 0))
        if not entries:
            return None, 0
        entries.sort(key=lambda x: x[0])
        recent = entries[-window:]
        count = len(recent)
        if count == 0:
            return None, 0
        rate = float(sum(s for _, s in recent)) / float(count)
        return rate, count


class RolloutServer():
    """
    Server for executing learned policies.
    
    This class:
    1. Periodically executes learned policies
    2. Collects statistics on policy performance
    3. Saves rollout animations
    """
    
    def __init__(self, config, model_save_path, acts, shared_datasets=None, rollout_interval=5, trajectory_dataset=None, recur_hl=False, idx=0, model_locks=None, separate_hl_param=False, running_flag=None, time_before_train=60, time_before_rollout=120, time_before_feedback=180, total_run_time=300, device_id=None, start_time=None):
        """
        Initializes the RolloutServer.
        
        Args:
            config: Configuration dictionary
            model_save_path: Path to saved model weights
            acts: List of available action types
            rollout_interval: Time between rollouts in seconds (default: 5)
            trajectory_dataset: Thread-safe dataset for trajectories (default: None)
            idx: Server index (default: 0)
            model_locks: Dictionary of locks for each model
            time_before_train: Time before training starts (seconds)
            time_before_rollout: Time before rollout starts (seconds)
            time_before_feedback: Time before feedback starts (seconds)
            total_run_time: Total run time (seconds)
            device_id: Optional CUDA device index to use
        """
        self.config = config
        self.model_save_path = model_save_path
        self.acts = acts
        self.shared_datasets = shared_datasets
        self.rollout_interval = rollout_interval  # Time between rollouts in seconds
        self.running_flag = running_flag if running_flag is not None else mp.Value('b', True)
        self.rollout_count = 0
        self.save_iter = 0
        self.trajectory_dataset = trajectory_dataset
        self.stats_dicts = []
        self.recur_hl = recur_hl
        self.server_idx = idx  # Store the server index for naming GIFs + storing stats? 
        self.separate_hl_param = separate_hl_param
        self.device_id = device_id
        self.env = config['sim_cls']()
        
        # Store timing parameters
        self.time_before_train = time_before_train
        self.time_before_rollout = time_before_rollout
        self.time_before_feedback = time_before_feedback
        self.total_run_time = total_run_time
        
        # Create stats directory if it doesn't exist
        self.stats_dir = os.path.join(os.path.dirname(self.model_save_path), "stats")
        os.makedirs(self.stats_dir, exist_ok=True)
        
        # Create GIFs directory if it doesn't exist
        self.gifs_dir = os.path.join(os.path.dirname(self.model_save_path), "GIFs")
        os.makedirs(self.gifs_dir, exist_ok=True)

        self.model_locks = model_locks
        self.start_time = start_time
        # Previous counters for rate calculations
        self._prev_sample_counts = {}
        self._prev_aggregate = None

    def run(self):
        """
        Runs the rollout loop.
        
        This method:
        1. Periodically executes learned policies
        2. Collects statistics on policy performance
        3. Saves rollout animations
        """
        start_time = self.start_time if self.start_time is not None else time.time()
        while self.running_flag.value and time.time() - start_time < self.total_run_time:
            try:
                # Run a rollout with the current model
                print(f"Server {self.server_idx} running rollout #{self.rollout_count}")
                
                # Determine if we should save a GIF for this rollout
                save_gif = False
                animate_path = self.gifs_dir if save_gif else None
                
                # Load normalization stats if available
                norm_means, norm_stds = load_all_policy_normalizations(self.model_save_path)
                # Load action normalization stats for de-normalizing predictions
                act_means, act_stds = load_all_action_normalizations(self.model_save_path)

                # Run the rollout
                observations, actions, states, is_success, no_task_failure, stats_dict, frames = rollout_policy_hlrepredict(
                    self.config, 
                    self.model_save_path, 
                    self.acts, 
                    self.env,
                    self.rollout_count,
                    animate_path=animate_path,
                    recur_hl=self.recur_hl,
                    return_frames=True,
                    model_locks=self.model_locks,
                    separate_hl_param=self.separate_hl_param,
                    device_id=self.device_id
                )
                
                # Store the earliest failure snapshot if rollout unsuccessful and it's feedback time
                if (self.trajectory_dataset is not None and states is not None) and (not no_task_failure and stats_dict.get('earliest_event_idx', None) is not None) and time.time() - start_time > self.time_before_feedback:
                    earliest_state = stats_dict.get('earliest_event_state', None)
                    earliest_obs = stats_dict.get('earliest_event_observation', None)
                    traj_record = {
                        'earliest_event_state': earliest_state if earliest_state is not None else (states[0] if states else None),
                        'inputs_for_earliest_fail_event': stats_dict.get('inputs_for_earliest_fail_event', None),
                        'earliest_event_observation': earliest_obs,
                        'earliest_event_reason': stats_dict.get('earliest_event_reason', None),
                        'earliest_event_idx': stats_dict.get('earliest_event_idx', None),
                        'earliest_fail_idx': stats_dict.get('earliest_fail_idx', None),
                        'earliest_failed_action_name': stats_dict.get('earliest_failed_action_name', None),
                        'earliest_failure_reason': stats_dict.get('earliest_failure_reason', None)
                    }
                    self.trajectory_dataset.add_trajectory(traj_record)
                # Store successful trajectory payload for supervised sampling once feedback begins
                if (self.trajectory_dataset is not None and states is not None) and no_task_failure and time.time() - start_time > self.time_before_feedback:
                    # Truncate to first success index if available
                    cut = len(actions)
                    succ_payload = {
                        'obs_hist': stats_dict.get('hl_inputs_history', [])[:cut],
                        'task_idx': stats_dict.get('hl_actions_history', [])[:cut],
                        'task_param': stats_dict.get('hl_param_history', [])[:cut],
                        'earliest_fail_idx': stats_dict.get('earliest_fail_idx', None),
                        'action': actions[:cut],
                        'hl_selected_objects': stats_dict.get('hl_selected_objects_history', [])[:cut],
                        'timesteps': list(range(cut))
                    }
                    self.trajectory_dataset.add_success_trajectory(succ_payload)
                
                # Add metadata to stats
                stats_dict['rollout_id'] = self.rollout_count
                stats_dict['server_id'] = self.server_idx
                stats_dict['timestamp'] = time.time()
                stats_dict['is_success'] = is_success
                stats_dict['no_task_failure'] = no_task_failure
                # --- Inject throughput metrics into stats ---
                try:
                    now_ts = time.time()
                    if isinstance(self.shared_datasets, dict):
                        agg_updates_sum = 0.0
                        have_updates = False
                        agg_train_total = 0
                        agg_val_total = 0
                        prev_agg = self._prev_aggregate
                        for pname, ds in self.shared_datasets.items():
                            upd = None
                            tr = None
                            va = None
                            try:
                                upd = float(ds.train_update_rate.value)
                                agg_updates_sum += upd
                                have_updates = True
                            except Exception:
                                pass
                            try:
                                tr = int(ds.samples_written_train.value)
                                va = int(ds.samples_written_val.value)
                                agg_train_total += tr
                                agg_val_total += va
                            except Exception:
                                pass
                            if upd is not None:
                                stats_dict[f'updates_per_min_{pname}'] = float(upd)
                            if tr is not None:
                                stats_dict[f'samples_written_train_total_{pname}'] = float(tr)
                            if va is not None:
                                stats_dict[f'samples_written_val_total_{pname}'] = float(va)
                            prev = self._prev_sample_counts.get(pname, None)
                            if prev is not None and tr is not None and va is not None:
                                dt = max(1e-6, now_ts - float(prev['ts']))
                                train_per_min = (tr - int(prev['train'])) / (dt / 60.0)
                                val_per_min = (va - int(prev['val'])) / (dt / 60.0)
                                stats_dict[f'samples_written_train_per_min_{pname}'] = float(max(0.0, train_per_min))
                                stats_dict[f'samples_written_val_per_min_{pname}'] = float(max(0.0, val_per_min))
                            if tr is not None and va is not None:
                                self._prev_sample_counts[pname] = {'train': tr, 'val': va, 'ts': now_ts}

                        # Aggregates across all datasets
                        stats_dict['samples_written_train_total_all'] = float(agg_train_total)
                        stats_dict['samples_written_val_total_all'] = float(agg_val_total)
                        if have_updates:
                            stats_dict['updates_per_min_sum_all'] = float(agg_updates_sum)
                        if prev_agg is not None:
                            dt = max(1e-6, now_ts - float(prev_agg['ts']))
                            train_per_min_all = (agg_train_total - int(prev_agg['train'])) / (dt / 60.0)
                            val_per_min_all = (agg_val_total - int(prev_agg['val'])) / (dt / 60.0)
                            stats_dict['samples_written_train_per_min_all'] = float(max(0.0, train_per_min_all))
                            stats_dict['samples_written_val_per_min_all'] = float(max(0.0, val_per_min_all))
                        self._prev_aggregate = {'train': agg_train_total, 'val': agg_val_total, 'ts': now_ts}
                except Exception as _e:
                    pass
                
                # Filter out earliest_event and inputs_for_earliest_fail_event keys before appending, to make serializable
                filtered_stats = {k: v for k, v in stats_dict.items() 
                                if not k.startswith('earliest_event') and k != 'inputs_for_earliest_fail_event' and k != 'earliest_success_idx' and k != 'hl_actions_history' and k != 'hl_param_history' and k != 'hl_inputs_history' and k != 'hl_selected_objects_history'}
                self.stats_dicts.append(filtered_stats)
                
                # Save GIF if needed
                if save_gif and frames:
                    gif_path = os.path.join(self.gifs_dir, f"server{self.server_idx}_rollout{self.rollout_count}.gif")
                    # save_gif_frames(frames, gif_path)
                    print(f"Saved GIF for rollout #{self.rollout_count} to {gif_path}")
                
                # Dump stats every 5 rollouts
                if self.rollout_count % 5 == 0:
                    self.dump_stats()
                
                self.rollout_count += 1

                # Wait for the specified interval before the next rollout
                time.sleep(self.rollout_interval)
                gc.collect()
            except Exception as e:
                print(f"Error during rollout: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(1)  # Brief pause before retrying

    def stop(self):
        """
        Stops the rollout loop.
        
        This method sets the running flag to False.
        """
        self.running_flag.value = False
        self.dump_stats()  # Final dump of stats

    def dump_stats(self):
        if self.stats_dicts:
            import json
            import gc
            
            # Save the stats dictionaries to a JSON file
            stats_path = os.path.join(self.stats_dir, f"rollout_stats_server{self.server_idx}.json")
            
            # Use a temporary file to avoid partial writes
            temp_stats_path = os.path.join(self.stats_dir, f"rollout_stats_server{self.server_idx}_temp.json")
            
            try:
                # Load existing entries to append to, falling back to empty list on error/missing file
                try:
                    with open(stats_path, 'r') as f:
                        existing = json.load(f)
                    if not isinstance(existing, list):
                        existing = []
                except FileNotFoundError:
                    existing = []
                except Exception:
                    existing = []

                # Append new stats and write atomically
                existing.extend(self.stats_dicts)

                with open(temp_stats_path, 'w') as f:
                    json.dump(existing, f, indent=4)
                
                # Then rename (atomic operation on most file systems)
                os.replace(temp_stats_path, stats_path)
                
                print(f"Saved rollout statistics to {stats_path}")
                
                # Clear in-memory buffer after a successful flush to keep memory bounded
                try:
                    self.stats_dicts.clear()
                    # Explicit garbage collection after clearing stats
                    gc.collect()
                except Exception:
                    self.stats_dicts = []
                    # Explicit garbage collection after reassigning stats
                    gc.collect()
            except Exception as e:
                print(f"Error saving rollout statistics: {e}")


# Helper function to save GIF frames
def save_gif_frames(frames, path, duration=100):
    """
    Save a list of frames as a GIF.
    
    Args:
        frames: List of frames (numpy arrays or PIL Images)
        path: Path to save the GIF
        duration: Duration between frames in milliseconds
    """
    try:
        from PIL import Image
        import numpy as np
        
        # Convert numpy arrays to PIL Images if needed
        pil_frames = []
        for frame in frames:
            if isinstance(frame, np.ndarray):
                # Convert numpy array to PIL Image
                if frame.dtype == np.float32 or frame.dtype == np.float64:
                    # Normalize float arrays to 0-255
                    frame = (frame * 255).astype(np.uint8)
                pil_frame = Image.fromarray(frame)
                pil_frames.append(pil_frame)
            else:
                # Assume it's already a PIL Image
                pil_frames.append(frame)
        
        # Save as GIF
        if pil_frames:
            pil_frames[0].save(
                path,
                save_all=True,
                append_images=pil_frames[1:],
                duration=duration,
                loop=0,
                optimize=False
            )
            return True
        else:
            print("No frames to save")
            return False
    except Exception as e:
        print(f"Error saving GIF: {e}")
        import traceback
        traceback.print_exc()
        return False

class TrainServer():
    """
    Server for training neural network policies.
    
    This class:
    1. Trains models on collected data
    2. Periodically saves model weights
    3. Logs training metrics
    4. Saves sample datapoints for analysis
    5. Tracks validation loss
    """
    
    def __init__(self, model, shared_dataset, policy_name, model_save_path, num_gpus=0, project_name="", model_lock=None, running_flag=None, manager=None, time_before_train=60, time_before_rollout=120, time_before_feedback=180, total_run_time=300, device_id=None, start_time=None, num_acts=None):
        """
        Initializes the TrainServer.
        
        Args:
            model: The neural network model to train
            shared_dataset: Thread-safe dataset for training
            policy_name: Name of the policy ('hl', 'hl_param', or action name)
            model_save_path: Path to save model weights
            project_name: Name for logging (default: "")
            model_lock: Lock for the model
            running_flag: Shared flag for controlling the server
            manager: Multiprocessing manager for shared objects
            time_before_train: Time before training starts (seconds)
            time_before_rollout: Time before rollout starts (seconds)
            time_before_feedback: Time before feedback starts (seconds)
            total_run_time: Total run time (seconds)
            device_id: Optional CUDA device index to use
        """
        self.model = model
        self.shared_dataset = shared_dataset
        self.policy_name = policy_name
        self.model_save_path = model_save_path
        # Use shared lists for losses if manager is provided
        if manager is not None:
            self.losses = manager.list()
            self.validation_losses = manager.list()
        else:
            self.losses = []
            self.validation_losses = []
        self.project_name = project_name
        self.use_wandb = False
        self.learning_rate = model.lr
        self.max_num_iter = 20000
        self.num_acts = num_acts
        
        # Create directory for saving losses if it doesn't exist
        os.makedirs(self.model_save_path, exist_ok=True)
        
        # Create directory for saving sample datapoints
        self.samples_dir = os.path.join(self.model_save_path, "samples")
        os.makedirs(self.samples_dir, exist_ok=True)

        self.model_lock = model_lock
        self.running_flag = running_flag if running_flag is not None else mp.Value('b', True)
        
        # Store timing parameters
        self.time_before_train = time_before_train
        self.time_before_rollout = time_before_rollout
        self.time_before_feedback = time_before_feedback
        self.total_run_time = total_run_time
        self.device_id = device_id
        self.start_time = start_time
        # Track update timestamps for rate calculation (per minute)
        self._update_times = deque(maxlen=6000)
        self._last_rate_update_time = 0.0

    def compute_validation_loss(self):
        """
        Compute validation loss on a subset of validation data.
        
        Returns:
            float: Average validation loss, or None if no validation data available
        """
        if is_recurrent_model(self.model):
            val_states, val_actions, val_ts = self.shared_dataset.get_validation_subset()
        else:
            val_states, val_actions = self.shared_dataset.get_validation_subset()
        val_states = val_states.to(self.device)
        val_actions = val_actions.to(self.device)
        if self.policy_name == 'hl':
            val_actions = val_actions.long().squeeze()

        if val_states is None or val_actions is None or (is_recurrent_model(self.model) and val_ts is None):
            return None
        
        with torch.no_grad():
            self.model.eval()
            use_amp = (self.device.type == 'cuda') if hasattr(self, 'device') else torch.cuda.is_available()
            # with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
            if is_recurrent_model(self.model):
                val_loss = torch.tensor(0.0, device=self.device)
            else:
                val_loss = self.model.loss_function(val_states, val_actions)
            self.model.train()
        
        return val_loss.item()

    def run(self):
        """
        Runs the training loop.
        
        This method:
        1. Continuously trains the model on new data
        2. Periodically saves model weights and losses
        3. Logs training metrics
        4. Computes and tracks validation loss
        """

        # Initial training with existing data
        iter_num = 0
        iter_num_total = 0
        start_time = self.start_time if self.start_time is not None else time.time()
        
        # Move model to GPU if available
        try:
            if torch.cuda.is_available():
                if self.device_id is not None:
                    if is_recurrent_model(self.model):
                        torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_TRAINING_HL, device=self.device_id)
                    else:
                        torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_TRAINING_LL, device=self.device_id)
                else:
                    if is_recurrent_model(self.model):
                        torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_TRAINING_HL, device=0)
                    else:
                        torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_TRAINING_LL, device=0)
        except Exception:
            pass
        cuda_is_available = torch.cuda.is_available()
        if cuda_is_available:
            if self.device_id is not None:
                self.device = torch.device(f"cuda:{self.device_id}")
            else:
                self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        print(f"Model {self.policy_name} using device: {self.device}")
        self.model.to(self.device)
        # Signal dataset that the trainer has started so datasets can enable backpressure
        self.shared_dataset.trainer_started.value = True
        
        # Create optimizer outside the loop to maintain persistent state
        if is_recurrent_model(self.model):
            # LSTM policies use initial learning rate, will be updated in loop
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, betas=(0.9, 0.98), eps=1e-5)
        else:
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, betas=(0.9, 0.98), eps=1e-5, weight_decay=1e-5)
        # GradScaler (enabled only for fp16; bfloat16 doesn't need scaling)
        amp_dtype = torch.bfloat16
        use_scaler = False
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
        
        while self.running_flag.value and iter_num_total < self.max_num_iter and time.time() - start_time < self.total_run_time:
            if time.time() - start_time < self.time_before_feedback or (time.time() - start_time > self.time_before_feedback):
                # Check if there's a trajectory to use
                trajectory = None
                r = random.random()

                try:
                    # Get new samples with timeout to allow checking if we should stop
                    # Try to get new samples from queue first
                    # If queue is empty, get random subset from shared dataset
                    states, actions = None, None
                    if len(self.shared_dataset) > 100:  # Only if we have enough samples
                        if is_recurrent_model(self.model):
                            states, actions, ts = self.shared_dataset.get_random_subset()
                        else:
                            states, actions = self.shared_dataset.get_random_subset()
                        states = states.to(self.device)
                        actions = actions.to(self.device)
                        if self.policy_name == 'hl':
                            actions = actions.long().squeeze()
                
                    if states is not None and actions is not None:
                        # Train incrementally on new batch
                        # Train the model on this batch

                        # Use warmup and cosine scheduling for learning rate if policy name starts with 'hl' (i.e. is recurrent)
                        if is_recurrent_model(self.model):
                            # LSTM-specific learning rate schedule with reduced weight decay
                            import math
                            cycle_length = 6000
                            warmup_prop = 0.1
                            warmup_steps = int(warmup_prop * cycle_length)
                            min_lr = self.learning_rate * 0.1  # Lower minimum for better convergence
                            
                            if iter_num_total < warmup_steps:
                                # Linear warmup from 5% to 100% of base LR
                                warmup_lr = 1e-6 # start legit microscopic
                                current_lr = warmup_lr + (self.learning_rate - warmup_lr) * (iter_num_total / warmup_steps)
                            elif iter_num_total < warmup_steps + cycle_length:
                                # Single cosine annealing cycle from warmup to minimum
                                steps_since_warmup = iter_num_total - warmup_steps
                                linear_factor = 1.0 - (steps_since_warmup / cycle_length)
                                current_lr = min_lr + (self.learning_rate - min_lr) * linear_factor
                            else:
                                # Stay at minimum learning rate after the cycle completes
                                current_lr = min_lr
                            
                            # Update learning rate for LSTM policies
                            for param_group in optimizer.param_groups:
                                param_group['lr'] = current_lr

                            # Update class weights for HL model from dataset class counts
                            try:
                                if self.policy_name == 'hl' and CLASS_REBALANCE:
                                    # Snapshot counts
                                    with self.shared_dataset.data_lock:
                                        counts_dict = {int(k): int(v) for k, v in self.shared_dataset.class_counts.items()}
                                    if counts_dict:
                                        weights = np.zeros(self.num_acts, dtype=np.float32)
                                        total = float(sum(counts_dict.values()))
                                        eps = 1e-8
                                        for cls_idx in range(self.num_acts):
                                            c = float(counts_dict.get(cls_idx, 0))
                                            freq = c / (total + eps)
                                            # Inverse frequency weighting (normalized later)
                                            w = 1.0 / max(freq, eps)
                                            weights[cls_idx] = w
                                        # Normalize weights to mean 1 for stability
                                        mean_w = float(np.mean(weights)) if np.any(weights > 0) else 1.0
                                        if mean_w > 0:
                                            weights = weights / mean_w
                                        self.model.use_class_weights = True
                                        self.model.class_weights = torch.tensor(weights, dtype=torch.float32)
                            except Exception as e:
                                print(f"Warning: failed to update HL class weights: {e}")
                        
                        use_amp = (self.device.type == 'cuda')
                        # with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
                        if is_recurrent_model(self.model):
                            loss = self.model.loss_function(states, actions, timesteps=ts, sequence_predict=True)
                        else:
                            loss = self.model.loss_function(states, actions)

                        accumulation_steps = 1 if is_recurrent_model(self.model) else 1
                        do_zero = (iter_num_total % accumulation_steps) == 0
                        if do_zero:
                            optimizer.zero_grad(set_to_none=True)

                        # Scale loss when accumulating to keep effective batch size constant
                        loss_to_backprop = loss / accumulation_steps if accumulation_steps > 1 else loss
                        if use_scaler:
                            scaler.scale(loss_to_backprop).backward()
                        else:
                            loss_to_backprop.backward()

                        # Step optimizer only at the end of an accumulation cycle
                        do_step = ((iter_num_total + 1) % accumulation_steps) == 0
                        if do_step:
                            if is_recurrent_model(self.model):
                                if use_scaler:
                                    scaler.unscale_(optimizer)
                                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                            if use_scaler:
                                scaler.step(optimizer)
                                scaler.update()
                            else:
                                optimizer.step()

                        # --- Update trainer throughput metric (updates per minute) ---
                        # now_ts = time.time()
                        # self._update_times.append(now_ts)
                        # # Drop entries older than 60s
                        # cutoff = now_ts - 60.0
                        # while self._update_times and self._update_times[0] < cutoff:
                        #     self._update_times.popleft()
                        # if now_ts - self._last_rate_update_time > 0.5:
                        #     try:
                        #         # Number of updates in the last 60 seconds
                        #         self.shared_dataset.train_update_rate.value = float(len(self._update_times))
                        #     except Exception:
                        #         pass
                        #     self._last_rate_update_time = now_ts
                        
                        self.losses.append(loss.item())
                        
                        # Compute validation loss periodically (every 10 iterations)
                        if iter_num % 10 == 0:
                            val_loss = self.compute_validation_loss()
                            if val_loss is not None:
                                self.validation_losses.append(val_loss)
                            
                            # Debug print for hl policies to monitor LR schedule
                            if is_recurrent_model(self.model) and iter_num_total % 100 == 0:
                                # Calculate gradient norm for monitoring
                                total_norm = 0
                                for p in self.model.parameters():
                                    if p.grad is not None:
                                        param_norm = p.grad.data.norm(2)
                                        total_norm += param_norm.item() ** 2
                                total_norm = total_norm ** (1. / 2)
                                
                                print(f"[{self.policy_name}] Step {iter_num_total}: LR = {current_lr:.2e}, Loss = {loss.item():.6f}, Grad Norm = {total_norm:.4f}")
                        
                        # Log metrics to wandb
                        if self.use_wandb:
                            try:
                                log_data = {
                                    "loss": loss.item(),
                                    "dataset_size": len(self.shared_dataset),
                                    "iteration": iter_num
                                }
                                # Add validation loss if available
                                if len(self.validation_losses) > 0:
                                    log_data["validation_loss"] = list(self.validation_losses)[-1]
                                # Also log the learning rate if using cosine scheduling
                                if is_recurrent_model(self.model):
                                    log_data["learning_rate"] = current_lr
                                wandb.log(log_data)
                            except Exception as e:
                                print(f"Error logging to wandb: {e}")

                        # Save losses periodically (every 10 iterations)
                        if iter_num % 10 == 0:
                            try:
                                # Save training and validation losses to file
                                losses_data = {
                                    'training_losses': list(self.losses),
                                    'validation_losses': list(self.validation_losses)
                                }
                                losses_path = os.path.join(self.model_save_path, f"{self.policy_name}_training_losses.pkl")
                                
                                # Use a temporary file to avoid partial writes
                                temp_losses_path = os.path.join(self.model_save_path, f"{self.policy_name}_training_losses_temp.pkl")
                                
                                import pickle
                                with open(temp_losses_path, 'wb') as f:
                                    pickle.dump(losses_data, f)
                                
                                # Then rename (atomic operation on most file systems)
                                os.replace(temp_losses_path, losses_path)
                                
                                if iter_num % 100 == 0:  # Print less frequently
                                    val_loss_str = f", val_loss: {list(self.validation_losses)[-1]:.6f}" if len(self.validation_losses) > 0 else ""
                                    print(f"Training losses saved to {losses_path}, current loss: {loss.item():.6f}{val_loss_str}")
                                    
                            except Exception as e:
                                print(f"Error saving training losses: {e}")
                                import traceback
                                traceback.print_exc(file=sys.stdout)

                    gc.collect()                
                
                except queue.Empty:
                    # No new samples, continue waiting
                    pass

                except Exception as e:
                    print(f"Error during training: {e}")
                    import traceback
                    traceback.print_exc(file=sys.stdout)
                    print(f'Error in model: {self.policy_name}')
                    
                    # clear gradients and cache, if failed
                    for p in self.model.parameters(): 
                        p.grad = None
                        optimizer.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                    
                    continue
            
                # Save model weights and sample datapoints periodically in a thread-safe way
                if iter_num % 100 == 0 and len(self.shared_dataset) > 100:
                    try:
                        with self.model_lock:
                            temp_path = os.path.join(self.model_save_path, f"{self.policy_name}_model_temp.pt")
                            final_path = os.path.join(self.model_save_path, f"{self.policy_name}_model.pt")
                            torch.save(self.model.state_dict(), temp_path)
                            os.replace(temp_path, final_path)
                            print(f"Model weights saved successfully to {final_path}")

                    # # # # --- Write iteration count to a separate file ---
                    # iter_count_path = os.path.join(self.model_save_path, f"iteration_count_{self.policy_name}.txt")
                    # with open(iter_count_path, 'w') as f:
                    #     f.write(str(iter_num_total))

                    # # --- Synchronize every 1000 steps ---
                    # if iter_num_total % 1000 == 0:
                    #     self.synchronize_with_other_models(iter_num_total)

                    # # Save sample datapoints
                    # if len(self.shared_dataset) > 0:
                    #     # Get 20 random samples from the dataset
                    #     sample_states, sample_actions = self.shared_dataset.get_random_subset()
                    #     
                    #     # Create a dictionary with the samples
                    #     samples_data = {
                    #         'states': sample_states.cpu().numpy() if isinstance(sample_states, torch.Tensor) else sample_states,
                    #         'actions': sample_actions.cpu().numpy() if isinstance(sample_actions, torch.Tensor) else sample_actions,
                    #         'timestamp': time.time(),
                    #         'iteration': iter_num
                    #     }
                    #     
                    #     # Save to a pickle file
                    #     samples_path = os.path.join(self.samples_dir, f"{self.policy_name}_samples_{write_num}.pkl")
                    #     write_num += 1
                    #     
                    #     import pickle
                    #     with open(samples_path, 'wb') as f:
                    #         pickle.dump(samples_data, f)
                    #     
                    #     print(f"Sample datapoints saved to {samples_path}")
                    
                    # # Log model to wandb
                    # if self.use_wandb:
                    #     try:
                    #         wandb.save(final_path)
                    #         if len(self.losses) > 0:
                    #             log_data = {
                    #                 "avg_loss_last_100": sum(self.losses[-100:]) / min(100, len(self.losses)),
                    #                 "checkpoint": iter_num
                    #             }
                    #             if len(self.validation_losses) > 0:
                    #                 log_data["avg_val_loss_last_100"] = sum(self.validation_losses[-100:]) / min(100, len(self.validation_losses))
                    #             wandb.log(log_data)
                    #     except Exception as e:
                    #         print(f"Error saving model to wandb: {e}")

                    except Exception as e:
                        print(f"Error saving model weights or samples: {e}")
                    
                    except queue.Empty:
                        # No new samplestacks, continue waiting
                        pass

            

                iter_num = (iter_num + 1) % 100
                iter_num_total += 1

            else:
                time.sleep(1)

    def stop(self):
        """
        Stops the training loop and saves final model weights.
        
        This method:
        1. Sets the running flag to False
        2. Saves the final model weights
        3. Saves the training losses
        4. Logs final metrics
        """
        self.running_flag.value = False
        
        # Save final model weights NOTE IS BUGGY SINCE IT SAVES A DIFFERENT MODEL THAN THE ONE TRAINED
        # try:
        #     final_path = os.path.join(self.model_save_path, f"{self.policy_name}_model.pt")
        #     torch.save(self.model.state_dict(), final_path)
        #     print(f"Final model weights saved successfully to {final_path}")
        # except Exception as e:
        #     print(f"Error saving final model weights: {e}")
        
        # Save training losses
        try:
            losses_data = {
                'training_losses': list(self.losses),
                'validation_losses': list(self.validation_losses)
            }
            losses_path = os.path.join(self.model_save_path, f"{self.policy_name}_training_losses.pkl")
            
            import pickle
            with open(losses_path, 'wb') as f:
                pickle.dump(losses_data, f)
            
            print(f"Training and validation losses saved successfully to {losses_path}")
            
            # Save final sample datapoints
            if len(self.shared_dataset) > 0:
                # Get 20 random samples from the dataset
                sample_states, sample_actions = self.shared_dataset.get_random_subset()
                
                # Create a dictionary with the samples
                samples_data = {
                    'states': sample_states.detach().cpu().numpy() if isinstance(sample_states, torch.Tensor) else sample_states,
                    'actions': sample_actions.detach().cpu().numpy() if isinstance(sample_actions, torch.Tensor) else sample_actions,
                    'timestamp': time.time(),
                    'iteration': 'final'
                }
                
                # Save to a pickle file
                samples_path = os.path.join(self.samples_dir, f"{self.policy_name}_samples_final.pkl")
                
                with open(samples_path, 'wb') as f:
                    pickle.dump(samples_data, f)
                
                print(f"Final sample datapoints saved to {samples_path}")
            
            # Final wandb logging
            if self.use_wandb:
                try:
                    losses_list = list(self.losses)
                    val_losses_list = list(self.validation_losses)
                    log_data = {
                        "final_avg_loss": sum(losses_list[-100:]) / min(100, len(losses_list)),
                        "total_iterations": len(losses_list)
                    }
                    if len(val_losses_list) > 0:
                        log_data["final_avg_val_loss"] = sum(val_losses_list[-100:]) / min(100, len(val_losses_list))
                    wandb.log(log_data)
                    wandb.save(losses_path)
                    wandb.finish()
                except Exception as e:
                    print(f"Error in final wandb logging: {e}")
        
        except Exception as e:
            print(f"Error saving training losses or samples: {e}")

    # --- Helper function: Synchronize with other models every 1000 steps ---
    def synchronize_with_other_models(self, my_iter_count):
        import glob
        import time
        # Find all iteration_count_*.txt files in the model_save_path
        pattern = os.path.join(self.model_save_path, "iteration_count_*.txt")
        my_file = f"iteration_count_{self.policy_name}.txt"
        print(f"[TrainServer:{self.policy_name}] Synchronizing at step {my_iter_count}...")
        while True:
            if not self.running_flag.value:
                print(f"[TrainServer:{self.policy_name}] Synchronization aborted due to stop request.")
                break
            files = glob.glob(pattern)
            # Exclude self
            other_files = [f for f in files if not f.endswith(my_file)]
            if not other_files:
                print(f"[TrainServer:{self.policy_name}] No other models to sync with. Proceeding.")
                break
            all_synced = True
            for fpath in other_files:
                try:
                    with open(fpath, 'r') as f:
                        other_count = int(f.read().strip())
                    if my_iter_count - other_count > 200: # want to stop if you're too far ahead of other model
                        all_synced = False
                        print(f"[TrainServer:{self.policy_name}] Wae is absolutely gliting for {os.path.basename(fpath)} (at {other_count}) to catch up (my count: {my_iter_count})...")
                        break
                except Exception as e:
                    print(f"[TrainServer:{self.policy_name}] Error reading {fpath}: {e}")
                    all_synced = False
                    break
            if all_synced:
                print(f"[TrainServer:{self.policy_name}] All models synchronized (within 200 steps). Proceeding.")
                break
            time.sleep(60)  # Wait before checking again

def plot_training_curves(losses_path, save_path=None):
    """
    Plot training and validation loss curves from saved loss data with smoothed trendlines.
    
    Args:
        losses_path: Path to the pickle file containing loss data
        save_path: Path to save the plot (optional)
    """
    try:
        import pickle
        import matplotlib.pyplot as plt
        import numpy as np
        from scipy.ndimage import gaussian_filter1d
        
        with open(losses_path, 'rb') as f:
            losses_data = pickle.load(f)
        
        training_losses = losses_data.get('training_losses', [])
        validation_losses = losses_data.get('validation_losses', [])
        
        if not training_losses:
            print("No training losses found in the file")
            return
        
        plt.figure(figsize=(12, 8))
        
        # Convert to numpy arrays for easier manipulation
        training_losses = np.array(training_losses)
        training_x = np.arange(len(training_losses))
        
        # Plot raw training loss with transparency
        plt.plot(training_x, training_losses, label='Training Loss (Raw)', alpha=0.3, linewidth=1, color='blue')
        
        # Create smoothed trendline for training loss
        if len(training_losses) > 10:
            # Use Gaussian smoothing for the trendline
            window_size = min(50, len(training_losses) // 4)  # Adaptive window size
            sigma = max(1, window_size // 10)  # Adaptive sigma
            smoothed_training = gaussian_filter1d(training_losses, sigma=sigma)
            plt.plot(training_x, smoothed_training, label='Training Loss (Smoothed)', 
                    color='blue', linewidth=2.5, alpha=0.9)
        
        # Plot validation loss if available
        if validation_losses:
            validation_losses = np.array(validation_losses)
            # Since validation is computed every 10 iterations, we need to adjust the x-axis
            validation_x = np.arange(len(validation_losses)) * 10
            
            # Plot raw validation loss with transparency
            plt.plot(validation_x, validation_losses, label='Validation Loss (Raw)', 
                    color='orange', alpha=0.3, linewidth=1, marker='o', markersize=3)
            
            # Create smoothed trendline for validation loss
            if len(validation_losses) > 5:
                # Use Gaussian smoothing for the trendline
                window_size = min(20, len(validation_losses) // 2)  # Adaptive window size
                sigma = max(1, window_size // 5)  # Adaptive sigma
                smoothed_validation = gaussian_filter1d(validation_losses, sigma=sigma)
                plt.plot(validation_x, smoothed_validation, label='Validation Loss (Smoothed)', 
                        color='orange', linewidth=2.5, alpha=0.9)
        
        plt.title('Training and Validation Loss Over Time (with Smoothed Trendlines)', fontsize=14, fontweight='bold')
        plt.xlabel('Training Iteration', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        
        # Restrict y-axis to maximum of 2
        plt.ylim(bottom=0, top=2)
        
        # Add some styling
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training curves with smoothed trendlines saved to {save_path}")
        else:
            plt.show()
            
    except Exception as e:
        print(f"Error plotting training curves: {e}")
        import traceback
        traceback.print_exc()

# def save_dataset_normalization(shared_datasets, model_save_path):
#     # Save normalization stats for the 'hl' dataset (or any main dataset)
#     if 'hl' in shared_datasets:
#         mean_path = os.path.join(model_save_path, 'state_mean.npy')
#         std_path = os.path.join(model_save_path, 'state_std.npy')
#         shared_datasets['hl'].save_normalization(mean_path, std_path)

class _OTManager(SyncManager):
    pass

# Expose a GC trigger callable via the manager
_OTManager.register('gc_collect', callable=gc.collect)

class PicklableManagerRef:
    def __init__(self, address, authkey):
        self.address = address
        self.authkey = authkey
        self._mgr = None  # lazy, not pickled
    def _ensure(self):
        if self._mgr is None:
            # Register the callable name in the connecting client
            class _ClientManager(SyncManager):
                pass
            _ClientManager.register('gc_collect')
            m = _ClientManager(address=self.address, authkey=self.authkey)
            m.connect()
            self._mgr = m
        return self._mgr
    def gc_collect(self):
        try:
            m = self._ensure()
            m.gc_collect()
        except Exception:
            pass
    def __getstate__(self):
        return {'address': self.address, 'authkey': self.authkey}
    def __setstate__(self, state):
        self.address = state['address']
        self.authkey = state['authkey']
        self._mgr = None

def run_tamp(config_path=None, plan_only=False, symbolic_plan_only=False, load_checkpoint=None, plot_training_path=None):
    """
    Main function to run the imitated TAMP system.
    
    This function:
    1. Loads the configuration
    2. Creates server instances
    3. Runs the planning, training, and rollout phases
    4. Handles cleanup on completion or interruption
    
    Args:
        config_path: Path to configuration module (default: None)
        plan_only: Whether to only run planning (default: False)
        load_checkpoint: Path to a checkpoint directory to load policy from (default: None)
    """
    import importlib
    config_module = importlib.import_module(config_path)
    config = config_module.get_config()
    num_rollouts = config.get('num_rollouts', 20)
    num_plan_servers = config.get('num_plan_servers', 8)
    num_rollout_servers = config.get('num_rollout_servers', 8)
    time_before_train = config.get('time_before_train', 1 * 60)  # seconds
    time_before_rollout = config.get('time_before_rollout', 2 * 60)  # seconds
    time_before_feedback = config.get('time_before_feedback', 3 * 60)  # seconds
    total_run_time = config.get('total_run_time', 5 * 60)  # seconds
    recur_hl = config.get('recur_hl', False)
    use_cuda = config.get('use_cuda_if_avail', True)
    device = torch.device("cuda" if use_cuda else "cpu")
    batch_size = config.get('batch_size', 64)
    batch_size_recur = config.get('batch_size_recur', 8)
    learning_rate = config.get('learning_rate', 0.001)
    separate_hl_param = config.get('separate_hl_param', False)
    img_prefix = config.get('img_prefix', None)
    num_gpus = config.get('num_gpu', 1)

    env = config['sim_cls']()

    # Read the domain file and extract action keys
    import json
    
    try:
        with open(config['acts_file'], 'r') as f:
            acts_data = json.load(f)
            if ADD_NOOP:
                acts = list(acts_data.keys()) + ['no-op']
            else:
                acts = list(acts_data.keys())
        print(f"Successfully loaded {len(acts)} actions from domain file")
    except Exception as e:
        print(f"Error loading domain file: {e}")
        acts = []

    # If loading from checkpoint, just run rollouts and exit
    if load_checkpoint:
        print(f"Loading checkpoint from: {load_checkpoint}")
        checkpoint_path = os.path.join('experiment_logs', load_checkpoint.replace('.', '_'))
        
        if not os.path.exists(checkpoint_path):
            print(f"Error: Checkpoint directory {checkpoint_path} does not exist.")
            return
            
        weights_path = os.path.join(checkpoint_path, "weights")
        if not os.path.exists(weights_path):
            print(f"Error: Weights directory {weights_path} does not exist.")
            return
            
        # Create a directory for the rollout GIFs
        rollout_gif_path = os.path.join(checkpoint_path, "rollout_GIFs")
        os.makedirs(rollout_gif_path, exist_ok=True)
        
        print(f"Running {num_rollouts} rollouts using loaded policy...")
        stats_dicts = []
        for i in range(num_rollouts):
            print(f"Rollout {i+1}/{num_rollouts}")
            _, _, _, _, _, stats_dict = rollout_policy_hlrepredict(config, weights_path, acts, env, i, animate_path=rollout_gif_path, recur_hl=recur_hl, separate_hl_param=separate_hl_param)

            filtered_stats = {k: v for k, v in stats_dict.items() 
                                if not k.startswith('earliest_event') and k != 'inputs_for_earliest_fail_event'}
            stats_dicts.append(filtered_stats)

        # Save stats_dicts to a JSON file
        with open(os.path.join(checkpoint_path, 'stats_dicts.json'), 'w') as f:
            json.dump(stats_dicts, f)

        print('Wrote stats_dicts to ', os.path.join(checkpoint_path, 'stats_dicts.json'))

        print("Rollouts complete.")
        return
    
    if plot_training_path:
        # Find all training loss files in the weights subdirectory
        experiment_path = os.path.join('experiment_logs', plot_training_path.replace('.', '_'))
        weights_dir = os.path.join(experiment_path, "weights")
        import glob
        loss_files = glob.glob(os.path.join(weights_dir, "*_training_losses.pkl"))
        
        if not loss_files:
            print("No training loss files found in weights directory")
            return
        
        print(f"Found {len(loss_files)} training loss files")
        
        # Create plots directory
        plots_dir = os.path.join(experiment_path, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        
        # Create plots for each policy
        for loss_file in loss_files:
            policy_name = os.path.basename(loss_file).replace("_training_losses.pkl", "")
            plot_save_path = os.path.join(plots_dir, f"{policy_name}_training_curves.png")
            plot_training_curves(loss_file, plot_save_path)
            print(f"Created plot for {policy_name}: {plot_save_path}")
        
        return

    # Create a unique trial directory path
    trial_name = config.get('trial_name', 'experiment')
    base_path = os.path.join('experiment_logs', trial_name)
    
    # Check if directory exists and increment number if needed
    trial_num = 0
    trial_path = f"{base_path}_{trial_num}"
    
    while os.path.exists(trial_path):
        trial_num += 1
        trial_path = f"{base_path}_{trial_num}"
    
    # Create main trial directory and subdirectories
    os.makedirs(trial_path, exist_ok=True)
    os.makedirs(os.path.join(trial_path, 'weights'), exist_ok=True)
    os.makedirs(os.path.join(trial_path, 'GIFs'), exist_ok=True)
    
    print(f"Created trial directory at: {trial_path}")

    if plan_only:
        env = config['sim_cls']()
        init_obs = env.reset()[0]
        pln_ctx = config['pln_ctx_method'](env, trajectory=None, model_save_path=trial_path + "/weights", acts=acts, config=config, model_locks=None)
        plan, plan_ctx, samples, frames = produce_plan(
            config['domain_file'], 
            config['acts_file'], 
            config['problem_file'], 
            acts, 
            config['custom_plan_logic_cls'](), 
            config['custom_rollout_logic_cls'](), 
            env,
            pln_ctx,
            init_obs,
            recur_hl=recur_hl,
            separate_hl_param=separate_hl_param,
            save_frames=True
        )

        if plan is None:
            print("PLAN UNSOLVABLE")
            return

        if frames:
            save_gif(frames, trial_path + "/GIFs", 0)
            
        breakpoint()
        return 
    
    elif symbolic_plan_only:
        env = config['sim_cls']()
        init_obs = env.reset()[0]
        pln_ctx = config['pln_ctx_method'](env, trajectory=None, model_save_path=trial_path + "/weights", acts=acts, config=config, model_locks=None)
        plan = produce_symbolic_plan(config['domain_file'], config['acts_file'], config['problem_file'], pln_ctx, env)
        breakpoint()
        return

    # set the hl policy varargs
    if config.get('vararg_config', None) is not None:
        config['model_dict']['hl'].vararg_config = config['vararg_config']

    # --- Multiprocessing Manager for shared objects ---
    manager = _OTManager()
    manager.start()

    # Create shared datasets using manager.dict (for inter-process sharing)
    validation_split = config.get('validation_split', 0.2)
    shared_datasets = {}
    if is_recurrent_model(config['model_dict']['hl']):
        shared_datasets['hl'] = ThreadSafeDataset(manager, max_size=2000, device="cpu", batch_size=batch_size_recur, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl', img_prefix=img_prefix, model=config['model_dict']['hl'], vararg_config=config['vararg_config'])
    else:
        shared_datasets['hl'] = ThreadSafeDataset(manager, max_size=40000, device="cpu", batch_size=batch_size, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl', img_prefix=img_prefix, model=config['model_dict']['hl'], vararg_config=config['vararg_config'])
    if separate_hl_param:
        for act in acts:
            if is_recurrent_model(config['model_dict']['hl_param_' + act]):
                shared_datasets['hl_param_' + act] = ThreadSafeDataset(manager, max_size=2000, device="cpu", batch_size=batch_size_recur, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl_param_' + act, img_prefix=img_prefix, model=config['model_dict']['hl_param_' + act], vararg_config=config['vararg_config'])
            else:
                shared_datasets['hl_param_' + act] = ThreadSafeDataset(manager, max_size=40000, device="cpu", batch_size=batch_size, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl_param_' + act, img_prefix=img_prefix, model=config['model_dict']['hl_param_' + act], vararg_config=config['vararg_config'])
    else:
        if is_recurrent_model(config['model_dict']['hl_param']):
            shared_datasets['hl_param'] = ThreadSafeDataset(manager, max_size=2000, device="cpu", batch_size=batch_size_recur, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl_param', img_prefix=img_prefix, model=config['model_dict']['hl_param'], vararg_config=config['vararg_config'])
        else:
            shared_datasets['hl_param'] = ThreadSafeDataset(manager, max_size=40000, device="cpu", batch_size=batch_size, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name='hl_param', img_prefix=img_prefix, model=config['model_dict']['hl_param'], vararg_config=config['vararg_config'])
    
    for act in acts:
        shared_datasets[act] = ThreadSafeDataset(manager, max_size=40000, device="cpu", batch_size=batch_size, validation_split=validation_split, model_save_path=trial_path + "/weights", policy_name=act, img_prefix=img_prefix, model=config['model_dict'][act], vararg_config=config['vararg_config'])
    # Create shared trajectory dataset using manager
    trajectory_dataset = ThreadSafeTrajectoryDataset(manager)

    # Replace queue.Queue with multiprocessing.Queue
    sample_queues = {}
    for policy in shared_datasets:
        sample_queues[policy] = mp.Queue()

    # Replace threading.Lock with multiprocessing.Lock
    plan_lock = mp.Lock()
    model_locks = {k: mp.Lock() for k in config['model_dict']}

    plan_server_flags = [manager.Value('b', True) for _ in range(num_plan_servers)]
    train_server_flags = [manager.Value('b', True) for _ in range(len(shared_datasets))]
    rollout_server_flags = [manager.Value('b', True) for _ in range(num_rollout_servers)]

    # Establish a common start time for all servers and the parent
    import time
    common_start_time = time.time()

    plan_servers = []
    for i in range(num_plan_servers):
        plan_servers.append(PlanServer(
            config,
            acts,
            shared_datasets,
            trajectory_dataset,
            recur_hl=recur_hl,
            idx=i,
            separate_hl_param=separate_hl_param,
            plan_lock=plan_lock,
            model_locks=model_locks,
            model_save_path=trial_path + "/weights",
            running_flag=plan_server_flags[i],
            time_before_train=time_before_train,
            time_before_rollout=time_before_rollout,
            time_before_feedback=time_before_feedback,
            total_run_time=total_run_time,
            start_time=common_start_time
        ))

    # Move models to GPU if available and enabled in config
    # use_cuda = config.get('use_cuda_if_avail', True)
    # device = torch.device("cuda" if use_cuda else "cpu")
    # print(f"Using device: {device}")
    # for policy, model in config['model_dict'].items():
    #     print(f"Moving model for policy {policy} to device {device}")
    #     model.to(device)

    # Create model training servers
    model_training_servers = []
    for i, policy in enumerate(shared_datasets):
        device_id = 0 if is_recurrent_model(config['model_dict'][policy]) else ((i % (num_gpus-1)) + 1 if (isinstance(num_gpus, int) and num_gpus >= 2) else None)
        print("Initializing model training server for policy: ", policy, " on device: ", device_id)
        model_training_server = TrainServer(
            config['model_dict'][policy],
            shared_datasets[policy],
            policy,
            model_save_path=trial_path + "/weights",
            project_name=trial_name,
            model_lock=model_locks[policy],
            running_flag=train_server_flags[i],
            manager=manager,
            num_gpus=num_gpus,
            time_before_train=time_before_train,
            time_before_rollout=time_before_rollout,
            time_before_feedback=time_before_feedback,
            total_run_time=total_run_time,
            device_id=device_id,
            start_time=common_start_time,
            num_acts=len(acts)
        )
        model_training_servers.append(model_training_server)

    rollout_servers = []
    for i in range(num_rollout_servers):
        device_id = (i % num_gpus) if (isinstance(num_gpus, int) and num_gpus >= 2) else None
        print("Initializing rollout server for index: ", i, " on device: ", device_id)
        rollout_servers.append(RolloutServer(
            config,
            model_save_path=trial_path + "/weights",
            acts=acts,
            shared_datasets=shared_datasets,
            rollout_interval=5,
            trajectory_dataset=trajectory_dataset,
            recur_hl=recur_hl,
            idx=i,
            model_locks=model_locks,
            separate_hl_param=separate_hl_param,
            running_flag=rollout_server_flags[i],
            time_before_train=time_before_train,
            time_before_rollout=time_before_rollout,
            time_before_feedback=time_before_feedback,
            total_run_time=total_run_time,
            device_id=device_id,
            start_time=common_start_time
        ))

    # --- Use multiprocessing.Process instead of threading.Thread ---
    data_processes = []
    for plan_server in plan_servers:
        data_process = mp.Process(target=plan_server.run)
        data_processes.append(data_process)
        data_process.start()

    # Create but don't start training processes yet
    training_processes = []
    for model_training_server in model_training_servers:
        training_process = mp.Process(target=model_training_server.run)
        training_processes.append(training_process)

    # Create but don't start rollout processes yet
    rollout_processes = []
    for rollout_server in rollout_servers:
        rollout_process = mp.Process(target=rollout_server.run)
        rollout_processes.append(rollout_process)

    # Run for the specified time
    start_time = common_start_time

    try:
        # First phase: Only planning (no training or rollouts)
        print(f"Starting planning phase for {time_before_train/60} minutes...")
        while time.time() - start_time < min(time_before_train, total_run_time):
            remaining = min(time_before_train, total_run_time) - (time.time() - start_time)
            if remaining > 0:
                print(f"Planning phase: {remaining/60:.1f} minutes remaining before training starts")
                time.sleep(min(60, remaining))  # Update every minute or at the end
        if time.time() - start_time < total_run_time:
            print("Starting training phase...")
            # Freeze normalization updates across all datasets at train start
            try:
                for _ds in shared_datasets.values():
                    if hasattr(_ds, 'freeze_normalization') and _ds.freeze_normalization is not None:
                        _ds.freeze_normalization.value = True
            except Exception:
                pass
            for training_process in training_processes:
                training_process.start()
            while time.time() - start_time < min(time_before_rollout, total_run_time):
                remaining = min(time_before_rollout, total_run_time) - (time.time() - start_time)
                # Crash detection: if any training process has crashed, log and continue
                for idx, p in enumerate(training_processes):
                    if p.exitcode is not None and p.exitcode != 0:
                        print(f"Warning: TrainServer[{idx}] crashed with exit code {p.exitcode}")
                if remaining > 0:
                    print(f"Training phase: {remaining/60:.1f} minutes remaining before rollouts start")
                    time.sleep(min(60, remaining))  # Update every minute or at the end
        if time.time() - start_time < total_run_time:
            print("Starting rollout phase...")
            for rollout_process in rollout_processes:
                rollout_process.start()
            while time.time() - start_time < total_run_time:
                remaining = total_run_time - (time.time() - start_time)
                # Crash detection: if any rollout process has crashed, log and continue
                for idx, p in enumerate(rollout_processes):
                    if p.exitcode is not None and p.exitcode != 0:
                        print(f"Warning: RolloutServer[{idx}] crashed with exit code {p.exitcode}")
                # Also monitor plan servers during this phase
                for idx, p in enumerate(data_processes):
                    if p.exitcode is not None and p.exitcode != 0:
                        print(f"Warning: PlanServer[{idx}] crashed with exit code {p.exitcode}")
                if remaining > 0:
                    print(f"Rollout phase: {remaining/60:.1f} minutes remaining")
                    time.sleep(min(60, remaining))  # Update every minute or at the end
    except KeyboardInterrupt:
        print("\nExecution interrupted by user")
    finally:
        print("\nTime limit reached. Stopping servers...")
        for flag in plan_server_flags:
            flag.value = False
        for flag in train_server_flags:
            flag.value = False
        for flag in rollout_server_flags:
            flag.value = False
        for plan_server in plan_servers:
            plan_server.stop()
        for model_training_server in model_training_servers:
            model_training_server.stop()
        for rollout_server in rollout_servers:
            rollout_server.stop()
    # Wait for processes to finish with timeouts and forced termination
    def _join_with_timeout(proc, label, timeout=60):
        try:
            proc.join(timeout)
            if proc.is_alive():
                print(f"{label} (pid={proc.pid}) did not exit within {timeout}s; terminating...")
                try:
                    proc.terminate()
                except Exception as e:
                    print(f"Error terminating {label}: {e}")
                proc.join(10)
                if proc.is_alive():
                    print(f"{label} (pid={proc.pid}) still alive; killing...")
                    try:
                        if hasattr(proc, 'kill'):
                            proc.kill()
                        else:
                            import os, signal
                            os.kill(proc.pid, signal.SIGKILL)
                    except Exception as e:
                        print(f"Error killing {label}: {e}")
                    proc.join(5)
        except Exception as e:
            print(f"Error joining {label}: {e}")

    for idx, p in enumerate(data_processes):
        _join_with_timeout(p, f"PlanServer[{idx}]")
        if p.exitcode is not None and p.exitcode != 0:
            print(f"PlanServer[{idx}] exited with code {p.exitcode}")
    for idx, p in enumerate(training_processes):
        _join_with_timeout(p, f"TrainServer[{idx}]")
        if p.exitcode is not None and p.exitcode != 0:
            print(f"TrainServer[{idx}] exited with code {p.exitcode}")
    for idx, p in enumerate(rollout_processes):
        _join_with_timeout(p, f"RolloutServer[{idx}]")
        if p.exitcode is not None and p.exitcode != 0:
            print(f"RolloutServer[{idx}] exited with code {p.exitcode}")
    # Free shared memory buffers allocated for datasets now that all processes are done
    try:
        for ds in shared_datasets.values():
            try:
                ds.free_shared_memory()
            except Exception:
                pass
    except Exception:
        pass
    try:
        manager.shutdown()
    except Exception:
        pass

    # Run final rollouts with the trained model
    stats_dicts = []
    for i in range(num_rollouts):
        _, _, _, _, _, stats_dict = rollout_policy_hlrepredict(config, trial_path + "/weights", acts, env, i, animate_path=trial_path + "/GIFs", recur_hl=recur_hl, separate_hl_param=separate_hl_param)
        stats_dicts.append(stats_dict)

    # Save stats_dicts to a JSON file
    with open(os.path.join(trial_path, 'stats_dicts.json'), 'w') as f:
        stats_dicts = [{k: v for k, v in stats_dict.items() 
                                if not k.startswith('earliest_event') and k != 'inputs_for_earliest_fail_event' and k != 'earliest_success_idx' and k != 'hl_actions_history' and k != 'hl_param_history' and k != 'hl_inputs_history' and k != 'hl_selected_objects_history'} for stats_dict in stats_dicts]
        json.dump(stats_dicts, f)

    print('Wrote stats_dicts to ', os.path.join(trial_path, 'stats_dicts.json'))

    # Create training analysis plots
    print("Creating training analysis plots...")
    weights_dir = os.path.join(trial_path, "weights")
    plots_dir = os.path.join(trial_path, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Plot training curves for each policy
    for policy_name in shared_datasets.keys():
        losses_path = os.path.join(weights_dir, f"{policy_name}_training_losses.pkl")
        if os.path.exists(losses_path):
            plot_save_path = os.path.join(plots_dir, f"{policy_name}_training_curves.png")
            plot_training_curves(losses_path, plot_save_path)
    
    print("Training analysis complete.")

def analyze_training_results(trial_path):
    """
    Analyze training results from a completed trial.
    
    Args:
        trial_path: Path to the trial directory
    """
    weights_dir = os.path.join(trial_path, "weights")
    plots_dir = os.path.join(trial_path, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Find all loss files
    import glob
    loss_files = glob.glob(os.path.join(weights_dir, "*_training_losses.pkl"))
    
    if not loss_files:
        print("No training loss files found")
        return
    
    print(f"Found {len(loss_files)} training loss files")
    
    # Create plots for each policy
    for loss_file in loss_files:
        policy_name = os.path.basename(loss_file).replace("_training_losses.pkl", "")
        plot_save_path = os.path.join(plots_dir, f"{policy_name}_training_curves.png")
        plot_training_curves(loss_file, plot_save_path)
    
    # Create summary statistics
    print("\nTraining Summary:")
    for loss_file in loss_files:
        policy_name = os.path.basename(loss_file).replace("_training_losses.pkl", "")
        try:
            import pickle
            with open(loss_file, 'rb') as f:
                losses_data = pickle.load(f)
            
            training_losses = losses_data.get('training_losses', [])
            validation_losses = losses_data.get('validation_losses', [])
            
            if training_losses:
                final_train_loss = training_losses[-1] if training_losses else "N/A"
                avg_train_loss = sum(training_losses[-100:]) / min(100, len(training_losses)) if training_losses else "N/A"
                final_val_loss = validation_losses[-1] if validation_losses else "N/A"
                avg_val_loss = sum(validation_losses[-100:]) / min(100, len(validation_losses)) if validation_losses else "N/A"
                
                print(f"{policy_name}:")
                print(f"  Final training loss: {final_train_loss:.6f}")
                print(f"  Avg training loss (last 100): {avg_train_loss:.6f}")
                if validation_losses:
                    print(f"  Final validation loss: {final_val_loss:.6f}")
                    print(f"  Avg validation loss (last 100): {avg_val_loss:.6f}")
                print(f"  Total iterations: {len(training_losses)}")
                print()
        except Exception as e:
            print(f"Error analyzing {policy_name}: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run TAMP with optional configuration file')
    parser.add_argument('--config', type=str, help='Path to configuration file', default='opentamp.minimal_tamp.configs.grid_env_config')
    parser.add_argument('--plan_only', action='store_true', help='Only plan, no rollouts')
    parser.add_argument('--symbolic_plan_only', action='store_true', help='Only plan symbolically, no rollouts')
    parser.add_argument('--load_checkpoint', type=str, help='Path to a checkpoint directory to load policy from', default=None)
    parser.add_argument('--analyze', type=str, help='Analyze training results from a trial directory', default=None)
    parser.add_argument('--plot_training_path', type=str, help='Plot training curves from a trial directory', default=None)
    args = parser.parse_args()
    
    if args.analyze:
        analyze_training_results(args.analyze)
    else:
        run_tamp(config_path=args.config, plan_only=args.plan_only, symbolic_plan_only=args.symbolic_plan_only, load_checkpoint=args.load_checkpoint, plot_training_path=args.plot_training_path)
