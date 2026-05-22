import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import time
import random
import os
import copy
import itertools
from collections import deque
import glob
import json
import sys
import gc
import multiprocessing as mp
import threading
import queue
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from opentamp.minimal_tamp.core.config import TAMPConfig
from opentamp.minimal_tamp.core.env_registry import load_env_class, load_rollout_logic_class, load_plan_logic_class, load_plan_context_method, get_env_kwargs
from opentamp.minimal_tamp.core.planner_strategy import load_planner_strategy_from_config
from opentamp.minimal_tamp.core.task_loader import load_task_loader_from_config
from opentamp.minimal_tamp.rollout import produce_plan, produce_symbolic_plan, BACKWARD_SAMPLE, BUFFER_SIZE
from opentamp.minimal_tamp.custom_rollout_logic import HL_PARAM_CHANGE_THRESH
from opentamp.minimal_tamp.constants import (
    MAX_POLICY_TIMESTEP,
    GLOBAL_MEMORY_FRACTION_ROLLOUT_HL,
    GLOBAL_MEMORY_FRACTION_ROLLOUT_LL,
    GLOBAL_MEMORY_FRACTION_TRAINING_HL,
    GLOBAL_MEMORY_FRACTION_TRAINING_HL_PARAM,
    GLOBAL_MEMORY_FRACTION_TRAINING_LL,
    GLOBAL_MEMORY_FRACTION_ROLLOUT_HL as GLOBAL_MEMORY_FRACTION_ROLLOUT, # Fallback if just ROLLOUT is used
    DEBUG,
    PROB_FAILURE_FEEDBACK,
    TIME_TO_WARMUP,
    FINAL_PROB_USE_TRAJECTORY,
    CLASS_REBALANCE,
    MAX_ACTION_TIMESTEPS_BEFORE_FAILURE,
)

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


def training_memory_fraction(policy_name, model):
    """Per-process GPU memory cap for TrainServer: HL vs hl_param* vs low-level."""
    if not is_recurrent_model(model):
        return GLOBAL_MEMORY_FRACTION_TRAINING_LL
    if policy_name == "hl":
        return GLOBAL_MEMORY_FRACTION_TRAINING_HL
    if policy_name.startswith("hl_param"):
        return GLOBAL_MEMORY_FRACTION_TRAINING_HL_PARAM
    return GLOBAL_MEMORY_FRACTION_TRAINING_HL_PARAM


def _sample_snap_idx_geometric_back(n, p):
    """
    Pick an index in [0, n-1] over chronological action-change snapshots by drawing a
    backward offset d ~ Geometric(p) - 1 (failures before first success) from the last
    snapshot: index = (n - 1) - d. Rejection-resample until d < n.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if n == 1:
        return 0
    while True:
        d = int(np.random.geometric(p)) - 1
        if d < n:
            return d


def rollout_policy_hlrepredict(config, model_save_path, acts, env, idx=0, animate_path=None, recur_hl=False, return_frames=False, model_locks=None, separate_hl_param=False, device_id=None, break_early=True):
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
        break_early: If True, break on success/failure/done; if False, run full rollout (default: True)
        
    Returns:
        tuple: (observations, actions, states, is_success, stats_dict, frames)
            - observations: List of observations
            - actions: List of actions
            - states: List of environment states
            - is_success: Whether the rollout was successful
            - stats_dict: Dictionary of statistics
            - frames: List of rendered frames (if return_frames is True)
    """
    custom_rollout_logic = load_rollout_logic_class(config.env.rollout_logic_type)()
    observation, _ = env.reset()

    # Clear LL hidden states from previous rollout to avoid memory accumulation
    if hasattr(rollout_policy_hlrepredict, "_ll_hidden_states"):
        rollout_policy_hlrepredict._ll_hidden_states.clear()
    gc.collect()

    use_cuda = config.use_cuda
    loaded_models = {} # Initialize loaded_models dictionary
    
    # We need to load models first to determine if they are recurrent for memory settings
    # But memory setting usually happens once. We'll do a quick load or assume based on config if possible.
    # For now, let's load them first as in original code logic flow, but original code set memory fraction BEFORE loading.
    # It accessed loaded_models['hl'] which wasn't loaded yet? No, in original code loaded_models was populated later.
    # Wait, in original code:
    # 125: if is_recurrent_model(loaded_models['hl']):
    # But loaded_models is populated at line 180+. This implies a bug in original code or I misread.
    # Ah, the original code had `loaded_models` populated inside the loop? No.
    # Let's look at the original code provided.
    # Line 125: `if is_recurrent_model(loaded_models['hl']):`
    # Line 180: `loaded_models = {}`
    # Yes, the original code seems to reference `loaded_models` before assignment if use_cuda is True. 
    # However, `loaded_models` is not available yet. This might be a bug in the source `main.py` provided.
    # But I must preserve behavior. If it crashes, it crashes. But wait, `run_tamp` calls this.
    # If `loaded_models` is not defined, it will raise NameError.
    # I will assume `loaded_models` usage at line 125 was intended to be after loading or checks config.
    # Actually, in `run_tamp`, `config.model_dict` has the models. Maybe it meant that?
    # I will modify it to use `config.model_dict['hl']` which is available.
    
    if use_cuda and torch.cuda.is_available():
        if device_id is not None:
            device = torch.device(f"cuda:{device_id}")
            try:
                if is_recurrent_model(config.model_dict['hl']):
                    torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_ROLLOUT_HL, device=device_id)
                else:
                    torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_ROLLOUT_LL, device=device_id)
            except Exception:
                pass
        else:
            device = torch.device("cuda")
            try:
                if is_recurrent_model(config.model_dict['hl']):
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
    task_obj_size = custom_rollout_logic.get_task_object_onehot_size()
    task_param_dim = custom_rollout_logic.get_task_param_dim()
    task_change_dim = custom_rollout_logic.get_task_change_dim()
    try:
        obs_len = int(len(observation))
    except Exception:
        obs_len = int(np.asarray(observation).shape[0])
    feat_dim = obs_len + acts_len + task_param_dim + task_obj_size + task_change_dim
    state_buffer = np.empty((BUFFER_SIZE, feat_dim), dtype=np.float32)
    buf_len = 0  # number of valid rows in buffer (<= BUFFER_SIZE)
    buf_next = 0  # next write index (ring)
    hl_param_per_ts = [np.zeros(task_param_dim, dtype=np.float32)]
    past_task_param = np.zeros(task_param_dim, dtype=np.float32)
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
            loaded_models[pol_name] = copy.deepcopy(config.model_dict[pol_name]) # copy the original model 
            loaded_models[pol_name].load_state_dict(torch.load(os.path.join(model_save_path, f"{pol_name}_model.pt"), map_location=device))
            loaded_models[pol_name].to(device)
            loaded_models[pol_name].eval()  # Set to evaluation mode

    # Track final-step policy observation inputs
    last_hl_input = None
    last_hl_param_input = None
    last_ll_obs = None
    last_ll_policy_name = None
    last_hl_selected_objects = None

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
    failure_feedback_deferred_list = []
    timeout_reservoir_done_for_action = False

    def _try_apply_failure_feedback_candidate(cand):
        """Set earliest-event feedback fields with probability PROB_FAILURE_FEEDBACK (once per rollout)."""
        nonlocal earliest_event_idx, earliest_event_state, earliest_hl_input, earliest_hl_param_input
        nonlocal earliest_ll_input, earliest_ll_policy_name, earliest_pending_ll, earliest_hl_param_pred
        nonlocal earliest_hl_action_name, earliest_hl_selected_objects, earliest_event_observation
        nonlocal earliest_event_reason
        if earliest_event_idx is not None:
            return
        if random.random() >= PROB_FAILURE_FEEDBACK:
            return
        earliest_event_idx = cand["earliest_event_idx"]
        earliest_event_state = cand["earliest_event_state"]
        earliest_hl_input = cand["earliest_hl_input"]
        earliest_hl_param_input = cand["earliest_hl_param_input"]
        earliest_ll_input = cand["earliest_ll_input"]
        earliest_ll_policy_name = cand["earliest_ll_policy_name"]
        earliest_pending_ll = cand["earliest_pending_ll"]
        earliest_hl_param_pred = cand["earliest_hl_param_pred"]
        earliest_hl_action_name = cand["earliest_hl_action_name"]
        earliest_hl_selected_objects = cand["earliest_hl_selected_objects"]
        earliest_event_observation = cand["earliest_event_observation"]
        earliest_event_reason = cand["earliest_event_reason"]

    # Rollout using the learned model
    episode_start_time = time.time()
    earliest_success_time = None
    earliest_success_idx = None
    for t in range(MAX_POLICY_TIMESTEP):
        # HL normalization
        hl_policy_name = 'hl'
        past_task_object_onehot = np.zeros(task_obj_size, dtype=np.float32)
        if last_hl_selected_objects is not None:
            idx_val = min(int(last_hl_selected_objects[0]), task_obj_size - 1)
            past_task_object_onehot[idx_val] = 1.0
        # task_change=1 when we changed action at previous step; initial timesteps (t==0) have no task changes
        task_change_idx = np.array([1.0 if (t != 0 and last_hl_action_change) else 0.0], dtype=np.float32)
        concat_vec = np.concatenate([observation, past_acts_list_idx_onehot, past_task_param, past_task_object_onehot, task_change_idx])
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
            if is_recurrent_model(loaded_models['hl']):
                hl_action, hl_hidden_cell_tuple = loaded_models['hl'].predict_as_discrete(
                    hl_seq_tensor[-1:, -1:], hidden_cell_tuple=hl_hidden_cell_tuple, return_tuple=True
                )
            else:
                # Non-recurrent: pass only the final element of the sequence
                hl_action = loaded_models['hl'].predict_as_discrete(hl_last_tensor)
            # Handle possible list output: [action_idx, selected_obj_1, ..., task_change?]
            # With vararg [3, 5, 2] or [3, 8, 2]: flat = [task_id, object, task_change]
            hl_selected_objects = []
            hl_task_change_pred = None
            if isinstance(hl_action, (list, tuple)):
                flat = list(hl_action)
            else:
                arr = np.asarray(hl_action)
                if arr.ndim == 0:
                    flat = [arr.item()]
                else:
                    flat = arr.flatten().tolist()
            selected_action = flat[0]
            hl_selected_objects_raw = flat[1:-1] if len(flat) >= 3 else (flat[1:] if len(flat) > 1 else [])
            if len(flat) >= 3:
                hl_task_change_pred = flat[2]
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
            
            prev_hl_selected_objects = last_hl_selected_objects
            # Remember this step's HL-selected objects
            try:
                last_hl_selected_objects = list(hl_selected_objects)
            except Exception:
                last_hl_selected_objects = hl_selected_objects
            
            if separate_hl_param: # proceed with hl_param
                hl_param_policy_name = 'hl_param_' + acts[hl_action]
                if hl_action < len(acts):
                    # Capture unnormalized input for logging: copy stacked_states, shift acts/object/task_change by +1, populate last row with newly predicted hl info
                    try:
                        last_hl_param_input = stacked_states.copy()
                        base_obs_dim = obs_len
                        past_acts_slice = slice(base_obs_dim, base_obs_dim + acts_len)
                        past_task_object_slice = slice(base_obs_dim + acts_len + task_param_dim, base_obs_dim + acts_len + task_param_dim + task_obj_size)
                        task_change_slice = slice(base_obs_dim + acts_len + task_param_dim + task_obj_size, feat_dim)
                        last_hl_param_input[:-1, past_acts_slice] = stacked_states[1:, past_acts_slice]
                        last_hl_param_input[:-1, past_task_object_slice] = stacked_states[1:, past_task_object_slice]
                        last_hl_param_input[:-1, task_change_slice] = stacked_states[1:, task_change_slice]
                        past_acts_current = np.zeros(acts_len, dtype=np.float32)
                        past_acts_current[min(int(hl_action), acts_len - 1)] = 1.0
                        past_task_object_current = np.zeros(task_obj_size, dtype=np.float32)
                        if hl_selected_objects:
                            idx_val = min(int(hl_selected_objects[0]), task_obj_size - 1)
                            past_task_object_current[idx_val] = 1.0
                        last_hl_param_input[-1, past_acts_slice] = past_acts_current
                        last_hl_param_input[-1, past_task_object_slice] = past_task_object_current
                        last_hl_param_input[-1, task_change_slice] = 1.0 if int(hl_task_change_pred.item()) == 1 else 0.0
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
                    action_name_changed = prev_action_name is not None and action_name != prev_action_name
                    objects_changed = prev_hl_selected_objects is not None and hl_selected_objects != prev_hl_selected_objects
                    task_changed = action_name_changed or objects_changed

                    # Recurrent vs non-recurrent hl_param policy
                    if is_recurrent_model(loaded_models[hl_param_policy_name]):
                        if task_changed:
                            hl_param, hl_param_hidden_cell_tuple = loaded_models[hl_param_policy_name](torch.FloatTensor(hl_param_seq).unsqueeze(0).to(device), hidden_cell_tuple=None, return_tuple=True)
                        else:
                            # Use last step with a time dimension and hidden state
                            hl_param, hl_param_hidden_cell_tuple = loaded_models[hl_param_policy_name](torch.FloatTensor(hl_param_seq[-1:]).unsqueeze(0).to(device), hidden_cell_tuple=hl_param_hidden_cell_tuple, return_tuple=True)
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
                if is_recurrent_model(loaded_models['hl_param']):
                    # Recurrent: use last step with a time dimension and maintain hidden
                    hl_param, hl_param_hidden_cell_tuple = loaded_models['hl_param'](torch.FloatTensor(hl_param_last).unsqueeze(0).unsqueeze(1).to(device), hidden_cell_tuple=hl_param_hidden_cell_tuple, return_tuple=True)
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
        state_pre = env.get_state()
        action_name = ll_policy_name
        # Determine if action changed and/or hl_param changed drastically this step
        action_name_changed = prev_action_name is not None and action_name != prev_action_name
        objects_changed = prev_hl_selected_objects is not None and hl_selected_objects != prev_hl_selected_objects
        task_changed = action_name_changed or objects_changed
        param_changed = (past_task_param is not None and isinstance(past_task_param, np.ndarray) and isinstance(hl_param, np.ndarray) and (np.linalg.norm(hl_param - past_task_param) > HL_PARAM_CHANGE_THRESH and np.linalg.norm(past_task_param) < 0.5))
        # Use HL network's task_change prediction when available (vararg [3,5,2] or [3,8,2]); else heuristic
        if hl_task_change_pred is not None:
            try:
                tc_val = int(hl_task_change_pred.item()) if hasattr(hl_task_change_pred, 'item') else int(hl_task_change_pred)
                action_changed = (tc_val == 1) or t == 0
            except (ValueError, TypeError):
                action_changed = task_changed or param_changed or t == 0
        else:
            action_changed = task_changed or param_changed or t == 0
        snapshot_on_action_change = action_changed  # save before prev_* updates for append logic

        prev_post_ok = None
        new_pre_ok = None
        curr_post_ok = None
        if isinstance(cond_dict, dict):
            if prev_action_name is not None and prev_action_name in cond_dict and callable(cond_dict[prev_action_name].get('post', None)) and past_task_param is not None and len(action_change_history) > 0:
                try:
                    proposed_hl_param = action_change_history[-1].get('hl_param_pred', action_change_history[-1]['hl_param'])
                    prev_post_ok = bool(cond_dict[prev_action_name]['post'](proposed_hl_param, action_change_history[-1]['state'], past_task_param, prev_hl_selected_objects))
                except Exception:
                    prev_post_ok = None
        if action_changed:
            try:
                cond_dict = env.get_cond_dict()
            except Exception:
                cond_dict = None
        if isinstance(cond_dict, dict):
            if action_name in cond_dict and callable(cond_dict[action_name].get('pre', None)):
                try:
                    new_pre_ok = bool(cond_dict[action_name]['pre'](hl_param, hl_selected_objects))
                except Exception:
                    new_pre_ok = None
            if action_name in cond_dict and callable(cond_dict[action_name].get('post', None)):
                try:
                    proposed_hl_param = action_change_history[-1].get('hl_param_pred', action_change_history[-1]['hl_param'])
                    curr_post_ok = bool(cond_dict[action_name]['post'](proposed_hl_param, action_change_history[-1]['state'], past_task_param, hl_selected_objects))
                except Exception:
                    curr_post_ok = None

        # Track precondition status for current action
        if action_changed:
            # Reset tracking for new action
            current_action_start_pre_failed = (new_pre_ok is not None and not new_pre_ok)
            current_action_start_timestep = t
            timeout_reservoir_done_for_action = False
        
        # (2) Action changed while previous postcond is False
        if action_changed and prev_post_ok is not None and (not prev_post_ok):
            incorrect_task_detected = True
            if len(action_change_history) > 0:
                last_snap = action_change_history[-1]
                ev_t = int(last_snap.get('t', t))
                if earliest_fail_idx is None or ev_t < earliest_fail_idx:
                    earliest_fail_idx = ev_t
                new_cand = {
                    'earliest_event_idx': ev_t,
                    'earliest_event_state': last_snap.get('state', env.get_state()),
                    'earliest_hl_input': last_snap.get('hl'),
                    'earliest_hl_param_input': last_snap.get('hl_param'),
                    'earliest_ll_input': last_snap.get('ll'),
                    'earliest_ll_policy_name': last_snap.get('ll_policy_name') or last_snap.get('action_name'),
                    'earliest_hl_param_pred': last_snap.get('hl_param_pred'),
                    'earliest_hl_action_name': last_snap.get('action_name'),
                    'earliest_hl_selected_objects': last_snap.get('hl_selected_objects'),
                    'earliest_event_observation': {
                        'hl': last_snap.get('hl'),
                        'hl_param': last_snap.get('hl_param'),
                        'll': last_snap.get('ll'),
                        'll_policy_name': last_snap.get('ll_policy_name') or last_snap.get('action_name'),
                        'hl_param_pred': last_snap.get('hl_param_pred'),
                        'hl_action_name': last_snap.get('action_name'),
                        'hl_selected_objects': last_snap.get('hl_selected_objects'),
                    },
                    'earliest_event_reason': 'action_changed_prev_post_false',
                    'earliest_pending_ll': False,
                }
                _try_apply_failure_feedback_candidate(new_cand)
            else:
                if earliest_fail_idx is None or t < earliest_fail_idx:
                    earliest_fail_idx = t
                failure_feedback_deferred_list.append({
                    'reason': 'action_changed_prev_post_false',
                    't': t,
                    'hl_input': curr_hl_input_raw,
                    'hl_param_input': curr_hl_param_input_raw,
                    'action_name': action_name,
                    'hl_param': hl_param,
                    'hl_sel': hl_selected_objects,
                })

        # (3) Action changed and new precond is False or precond failed at start and is still failing
        if action_changed and new_pre_ok is not None and (not new_pre_ok):
            incorrect_task_detected = True
            if earliest_fail_idx is None:
                earliest_fail_idx = t
            failure_feedback_deferred_list.append({
                'reason': 'action_changed_new_pre_false',
                't': t,
                'hl_input': curr_hl_input_raw,
                'hl_param_input': curr_hl_param_input_raw,
                'action_name': action_name,
                'hl_param': hl_param,
                'hl_sel': hl_selected_objects,
            })
        elif current_action_start_pre_failed and new_pre_ok is not None and (new_pre_ok):
            current_action_start_pre_failed = False

        # (1) Count postcond truths since last action change
        if action_changed:
            post_true_count_since_action_change = 0
        else:
            if curr_post_ok is True:
                post_true_count_since_action_change += 1
            if post_true_count_since_action_change >= 4 and not env.is_success():
                incorrect_task_detected = True
                if earliest_fail_idx is None:
                    earliest_fail_idx = t
                failure_feedback_deferred_list.append({
                    'reason': 'post_true_three_since_last_action_change',
                    't': t,
                    'hl_input': curr_hl_input_raw,
                    'hl_param_input': curr_hl_param_input_raw,
                    'action_name': action_name,
                    'hl_param': hl_param,
                    'hl_sel': hl_selected_objects,
                })

        # (4) Current action exceeded max timesteps (accounting for repeated actions with different hyperparameters)
        # Only trigger if env has not succeeded at any point prior (earliest_success_idx is None)
        timesteps_in_current_action = (t - current_action_start_timestep + 1) if current_action_start_timestep is not None else 0
        if earliest_success_idx is None and timesteps_in_current_action > MAX_ACTION_TIMESTEPS_BEFORE_FAILURE:
            incorrect_task_detected = True
            fail_t = random.randint(current_action_start_timestep, t)
            if earliest_fail_idx is None:
                earliest_fail_idx = fail_t
            if not timeout_reservoir_done_for_action:
                timeout_reservoir_done_for_action = True
                if len(action_change_history) > 0:
                    last_snap = action_change_history[-1]
                    new_cand = {
                        'earliest_event_idx': fail_t,
                        'earliest_event_state': states[fail_t] if fail_t < t else state_pre,
                        'earliest_hl_input': last_snap.get('hl'),
                        'earliest_hl_param_input': last_snap.get('hl_param'),
                        'earliest_ll_input': last_snap.get('ll'),
                        'earliest_ll_policy_name': last_snap.get('ll_policy_name') or last_snap.get('action_name'),
                        'earliest_hl_param_pred': last_snap.get('hl_param_pred'),
                        'earliest_hl_action_name': last_snap.get('action_name'),
                        'earliest_hl_selected_objects': last_snap.get('hl_selected_objects'),
                        'earliest_event_observation': {
                            'hl': last_snap.get('hl'),
                            'hl_param': last_snap.get('hl_param'),
                            'll': last_snap.get('ll'),
                            'll_policy_name': last_snap.get('ll_policy_name') or last_snap.get('action_name'),
                            'hl_param_pred': last_snap.get('hl_param_pred'),
                            'hl_action_name': last_snap.get('action_name'),
                            'hl_selected_objects': last_snap.get('hl_selected_objects'),
                        },
                        'earliest_event_reason': 'action_exceeded_timestep_limit',
                        'earliest_pending_ll': False,
                    }
                    _try_apply_failure_feedback_candidate(new_cand)
                else:
                    failure_feedback_deferred_list.append({
                        'reason': 'action_exceeded_timestep_limit',
                        'fail_t': fail_t,
                        't_loop': t,
                        'state_pre': state_pre,
                        'hl_input': curr_hl_input_raw,
                        'hl_param_input': curr_hl_param_input_raw,
                        'action_name': action_name,
                        'hl_param': hl_param,
                        'hl_sel': hl_selected_objects,
                    })

        # Update trackers (note: we only reset count on action change per spec)
        prev_action_name = action_name
        last_hl_action_change = snapshot_on_action_change and t != 0
        try:
            prev_hl_param = np.array(hl_param, dtype=float)
        except Exception:
            prev_hl_param = hl_param
        
        # Track timesteps where incorrect task is detected
        if incorrect_task_detected:
            incorrect_task_timesteps.append(t)
        
        ll_obs = custom_rollout_logic.postproc_obs(observation, hl_param, acts[hl_action])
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
        # Turn deferred failure detections (need postproc_obs LL) into reservoir candidates
        if failure_feedback_deferred_list:
            ll_in = curr_ll_input_raw
            for fd in failure_feedback_deferred_list:
                r = fd['reason']
                if r == 'action_exceeded_timestep_limit':
                    fail_t = int(fd['fail_t'])
                    t_det = int(fd['t_loop'])
                    ev_st = states[fail_t] if fail_t < t_det else fd['state_pre']
                    new_cand = {
                        'earliest_event_idx': fail_t,
                        'earliest_event_state': ev_st,
                        'earliest_hl_input': fd['hl_input'],
                        'earliest_hl_param_input': fd['hl_param_input'],
                        'earliest_ll_input': ll_in,
                        'earliest_ll_policy_name': fd['action_name'],
                        'earliest_hl_param_pred': fd['hl_param'],
                        'earliest_hl_action_name': fd['action_name'],
                        'earliest_hl_selected_objects': fd['hl_sel'],
                        'earliest_event_observation': {
                            'hl': fd['hl_input'],
                            'hl_param': fd['hl_param_input'],
                            'll': ll_in,
                            'll_policy_name': fd['action_name'],
                            'hl_param_pred': fd['hl_param'],
                            'hl_action_name': fd['action_name'],
                            'hl_selected_objects': fd['hl_sel'],
                        },
                        'earliest_event_reason': 'action_exceeded_timestep_limit',
                        'earliest_pending_ll': False,
                    }
                else:
                    new_cand = {
                        'earliest_event_idx': int(fd['t']),
                        'earliest_event_state': env.get_state(),
                        'earliest_hl_input': fd['hl_input'],
                        'earliest_hl_param_input': fd['hl_param_input'],
                        'earliest_ll_input': ll_in,
                        'earliest_ll_policy_name': fd['action_name'],
                        'earliest_hl_param_pred': fd['hl_param'],
                        'earliest_hl_action_name': fd['action_name'],
                        'earliest_hl_selected_objects': fd['hl_sel'],
                        'earliest_event_observation': {
                            'hl': fd['hl_input'],
                            'hl_param': fd['hl_param_input'],
                            'll': ll_in,
                            'll_policy_name': fd['action_name'],
                            'hl_param_pred': fd['hl_param'],
                            'hl_action_name': fd['action_name'],
                            'hl_selected_objects': fd['hl_sel'],
                        },
                        'earliest_event_reason': r,
                        'earliest_pending_ll': False,
                    }
                _try_apply_failure_feedback_candidate(new_cand)
            failure_feedback_deferred_list.clear()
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
            # Hierarchical FixedReset: align single-step rollout with training — obs-only high advance at
            # global timesteps t % low_reset_interval == 0 (t > 0). Matches _low_segment_end stride over
            # the full trajectory. Do not pass should_pass_hidden_up to FixedReset.
            ll_cls_name = type(ll_model).__name__
            is_fixed_reset = "FixedReset" in ll_cls_name
            low_reset_interval = int(getattr(ll_model, "low_reset_interval", 10) or 10)

            should_pass_hidden_up = None
            advance_high_obs_only = None
            if snapshot_on_action_change and not is_fixed_reset:
                should_pass_hidden_up = torch.FloatTensor(ll_obs_norm).unsqueeze(0).to(device)
            elif is_fixed_reset and low_reset_interval > 0 and t > 0 and t % low_reset_interval == 0:
                advance_high_obs_only = torch.FloatTensor(ll_obs_norm).unsqueeze(0).to(device)

            # Only hierarchical (non-Flat) ImagePairVecFusion LSTM nets implement rollout kwargs.
            ll_forward_kw = {}
            if (
                "ImagePairVecFusionLSTMNet" in ll_cls_name
                and "Flat" not in ll_cls_name
            ):
                if should_pass_hidden_up is not None:
                    ll_forward_kw["should_pass_hidden_up"] = should_pass_hidden_up
                if advance_high_obs_only is not None:
                    ll_forward_kw["advance_high_obs_only"] = advance_high_obs_only

            if is_recurrent_model(ll_model):
                action, ll_hidden = ll_model(
                    ll_obs_tensor,
                    hidden_cell_tuple=ll_hidden,
                    return_tuple=True,
                    **ll_forward_kw,
                )
            else:
                action = ll_model(ll_obs_tensor)
            rollout_policy_hlrepredict._ll_hidden_states[ll_policy_name] = ll_hidden
            action = action.squeeze().detach().cpu().numpy()
            if ll_policy_name in act_means and ll_policy_name in act_stds:
                try:
                    action = action * act_stds[ll_policy_name] + act_means[ll_policy_name]
                except Exception:
                    pass
        
        # Store snapshot for initial step or any action change (successful or not)
        # Use snapshot_on_action_change from top of loop (includes task_changed=action/objects, param_changed)
        try:
            if t == 0 or snapshot_on_action_change:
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
        past_task_object_onehot = np.zeros(task_obj_size, dtype=np.float32)
        if last_hl_selected_objects is not None:
            idx_val = min(int(last_hl_selected_objects[0]), task_obj_size - 1)
            past_task_object_onehot[idx_val] = 1.0

        if env.is_success() and earliest_success_time is None:
            earliest_success_time = time.time() - episode_start_time
            earliest_success_idx = t
            if break_early:
                break  # Success found; no need to continue rollout

        # Break if task failure already declared (wrong action, precond failed, etc.)
        if break_early and earliest_event_idx is not None:
            break

        # Break if episode ended (done/truncated)
        if break_early and (done or truncated):
            break

        # Update observation
        observation = next_observation

    # if earliest_success_time is None:
    #     # defaults to end of episode if not success
    #     earliest_success_time = time.time() - episode_start_time

    stats_dict = env.compute_stats_dict()

    if earliest_event_idx is None and not env.is_success():
        # Got caught on last, valid action -- add guidance on final action since change
        if len(action_change_history) > 0:
            n_hist = len(action_change_history)
            snap_idx = _sample_snap_idx_geometric_back(n_hist, PROB_FAILURE_FEEDBACK)
            last_snap = action_change_history[snap_idx]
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


def rollout_policy_hlrepredict_uniform_cut(config, model_save_path, acts, env, idx=0, animate_path=None, recur_hl=False, return_frames=False, model_locks=None, separate_hl_param=False, device_id=None, break_early=True):
    """
    Same as rollout_policy_hlrepredict, but instead of task-specific failure detection, maintains a uniform
    feedback timestep via reservoir sampling: start at step 0, then at each step t replace the stored cut
    with t with probability 1/(t+1) (uniform over {0,...,T} after T steps). After the rollout, earliest-event
    fields are always taken from that cut (always replan / trajectory feedback from this sample).
    ``no_task_failure`` is always False for this variant.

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
        break_early: If True, break on success/failure/done; if False, run full rollout (default: True)
        
    Returns:
        tuple: (observations, actions, states, is_success, stats_dict, frames)
            - observations: List of observations
            - actions: List of actions
            - states: List of environment states
            - is_success: Whether the rollout was successful
            - stats_dict: Dictionary of statistics
            - frames: List of rendered frames (if return_frames is True)
    """
    custom_rollout_logic = load_rollout_logic_class(config.env.rollout_logic_type)()
    observation, _ = env.reset()

    # Clear LL hidden states from previous rollout to avoid memory accumulation
    if hasattr(rollout_policy_hlrepredict_uniform_cut, "_ll_hidden_states"):
        rollout_policy_hlrepredict_uniform_cut._ll_hidden_states.clear()
    gc.collect()

    use_cuda = config.use_cuda
    loaded_models = {} # Initialize loaded_models dictionary
    
    # We need to load models first to determine if they are recurrent for memory settings
    # But memory setting usually happens once. We'll do a quick load or assume based on config if possible.
    # For now, let's load them first as in original code logic flow, but original code set memory fraction BEFORE loading.
    # It accessed loaded_models['hl'] which wasn't loaded yet? No, in original code loaded_models was populated later.
    # Wait, in original code:
    # 125: if is_recurrent_model(loaded_models['hl']):
    # But loaded_models is populated at line 180+. This implies a bug in original code or I misread.
    # Ah, the original code had `loaded_models` populated inside the loop? No.
    # Let's look at the original code provided.
    # Line 125: `if is_recurrent_model(loaded_models['hl']):`
    # Line 180: `loaded_models = {}`
    # Yes, the original code seems to reference `loaded_models` before assignment if use_cuda is True. 
    # However, `loaded_models` is not available yet. This might be a bug in the source `main.py` provided.
    # But I must preserve behavior. If it crashes, it crashes. But wait, `run_tamp` calls this.
    # If `loaded_models` is not defined, it will raise NameError.
    # I will assume `loaded_models` usage at line 125 was intended to be after loading or checks config.
    # Actually, in `run_tamp`, `config.model_dict` has the models. Maybe it meant that?
    # I will modify it to use `config.model_dict['hl']` which is available.
    
    if use_cuda and torch.cuda.is_available():
        if device_id is not None:
            device = torch.device(f"cuda:{device_id}")
            try:
                if is_recurrent_model(config.model_dict['hl']):
                    torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_ROLLOUT_HL, device=device_id)
                else:
                    torch.cuda.set_per_process_memory_fraction(GLOBAL_MEMORY_FRACTION_ROLLOUT_LL, device=device_id)
            except Exception:
                pass
        else:
            device = torch.device("cuda")
            try:
                if is_recurrent_model(config.model_dict['hl']):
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
    task_obj_size = custom_rollout_logic.get_task_object_onehot_size()
    task_param_dim = custom_rollout_logic.get_task_param_dim()
    task_change_dim = custom_rollout_logic.get_task_change_dim()
    try:
        obs_len = int(len(observation))
    except Exception:
        obs_len = int(np.asarray(observation).shape[0])
    feat_dim = obs_len + acts_len + task_param_dim + task_obj_size + task_change_dim
    state_buffer = np.empty((BUFFER_SIZE, feat_dim), dtype=np.float32)
    buf_len = 0  # number of valid rows in buffer (<= BUFFER_SIZE)
    buf_next = 0  # next write index (ring)
    hl_param_per_ts = [np.zeros(task_param_dim, dtype=np.float32)]
    past_task_param = np.zeros(task_param_dim, dtype=np.float32)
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
            loaded_models[pol_name] = copy.deepcopy(config.model_dict[pol_name]) # copy the original model 
            loaded_models[pol_name].load_state_dict(torch.load(os.path.join(model_save_path, f"{pol_name}_model.pt"), map_location=device))
            loaded_models[pol_name].to(device)
            loaded_models[pol_name].eval()  # Set to evaluation mode

    # Track final-step policy observation inputs
    last_hl_input = None
    last_hl_param_input = None
    last_ll_obs = None
    last_ll_policy_name = None
    last_hl_selected_objects = None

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
    # Uniform feedback timestep over {0,...,t} seen so far (reservoir); initial cut is step 0
    uniform_cut_timestep = 0
    for t in range(MAX_POLICY_TIMESTEP):
        # Reservoir update: uniform over {0,...,t} after including timestep t
        if random.random() < 1.0 / (t+1):
            uniform_cut_timestep = t
        # HL normalization
        hl_policy_name = 'hl'
        past_task_object_onehot = np.zeros(task_obj_size, dtype=np.float32)
        if last_hl_selected_objects is not None:
            idx_val = min(int(last_hl_selected_objects[0]), task_obj_size - 1)
            past_task_object_onehot[idx_val] = 1.0
        # task_change=1 when we changed action at previous step; initial timesteps (t==0) have no task changes
        task_change_idx = np.array([1.0 if (t != 0 and last_hl_action_change) else 0.0], dtype=np.float32)
        concat_vec = np.concatenate([observation, past_acts_list_idx_onehot, past_task_param, past_task_object_onehot, task_change_idx])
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
            if is_recurrent_model(loaded_models['hl']):
                hl_action, hl_hidden_cell_tuple = loaded_models['hl'].predict_as_discrete(
                    hl_seq_tensor[-1:, -1:], hidden_cell_tuple=hl_hidden_cell_tuple, return_tuple=True
                )
            else:
                # Non-recurrent: pass only the final element of the sequence
                hl_action = loaded_models['hl'].predict_as_discrete(hl_last_tensor)
            # Handle possible list output: [action_idx, selected_obj_1, ..., task_change?]
            # With vararg [3, 5, 2] or [3, 8, 2]: flat = [task_id, object, task_change]
            hl_selected_objects = []
            hl_task_change_pred = None
            if isinstance(hl_action, (list, tuple)):
                flat = list(hl_action)
            else:
                arr = np.asarray(hl_action)
                if arr.ndim == 0:
                    flat = [arr.item()]
                else:
                    flat = arr.flatten().tolist()
            selected_action = flat[0]
            hl_selected_objects_raw = flat[1:-1] if len(flat) >= 3 else (flat[1:] if len(flat) > 1 else [])
            if len(flat) >= 3:
                hl_task_change_pred = flat[2]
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
            
            prev_hl_selected_objects = last_hl_selected_objects
            # Remember this step's HL-selected objects
            try:
                last_hl_selected_objects = list(hl_selected_objects)
            except Exception:
                last_hl_selected_objects = hl_selected_objects
            
            if separate_hl_param: # proceed with hl_param
                hl_param_policy_name = 'hl_param_' + acts[hl_action]
                if hl_action < len(acts):
                    # Capture unnormalized input for logging: copy stacked_states, shift acts/object/task_change by +1, populate last row with newly predicted hl info
                    try:
                        last_hl_param_input = stacked_states.copy()
                        base_obs_dim = obs_len
                        past_acts_slice = slice(base_obs_dim, base_obs_dim + acts_len)
                        past_task_object_slice = slice(base_obs_dim + acts_len + task_param_dim, base_obs_dim + acts_len + task_param_dim + task_obj_size)
                        task_change_slice = slice(base_obs_dim + acts_len + task_param_dim + task_obj_size, feat_dim)
                        last_hl_param_input[:-1, past_acts_slice] = stacked_states[1:, past_acts_slice]
                        last_hl_param_input[:-1, past_task_object_slice] = stacked_states[1:, past_task_object_slice]
                        last_hl_param_input[:-1, task_change_slice] = stacked_states[1:, task_change_slice]
                        past_acts_current = np.zeros(acts_len, dtype=np.float32)
                        past_acts_current[min(int(hl_action), acts_len - 1)] = 1.0
                        past_task_object_current = np.zeros(task_obj_size, dtype=np.float32)
                        if hl_selected_objects:
                            idx_val = min(int(hl_selected_objects[0]), task_obj_size - 1)
                            past_task_object_current[idx_val] = 1.0
                        last_hl_param_input[-1, past_acts_slice] = past_acts_current
                        last_hl_param_input[-1, past_task_object_slice] = past_task_object_current
                        last_hl_param_input[-1, task_change_slice] = 1.0 if int(hl_task_change_pred.item()) == 1 else 0.0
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
                    action_name_changed = prev_action_name is not None and action_name != prev_action_name
                    objects_changed = prev_hl_selected_objects is not None and hl_selected_objects != prev_hl_selected_objects
                    task_changed = action_name_changed or objects_changed

                    # Recurrent vs non-recurrent hl_param policy
                    if is_recurrent_model(loaded_models[hl_param_policy_name]):
                        if task_changed:
                            hl_param, hl_param_hidden_cell_tuple = loaded_models[hl_param_policy_name](torch.FloatTensor(hl_param_seq).unsqueeze(0).to(device), hidden_cell_tuple=None, return_tuple=True)
                        else:
                            # Use last step with a time dimension and hidden state
                            hl_param, hl_param_hidden_cell_tuple = loaded_models[hl_param_policy_name](torch.FloatTensor(hl_param_seq[-1:]).unsqueeze(0).to(device), hidden_cell_tuple=hl_param_hidden_cell_tuple, return_tuple=True)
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
                if is_recurrent_model(loaded_models['hl_param']):
                    # Recurrent: use last step with a time dimension and maintain hidden
                    hl_param, hl_param_hidden_cell_tuple = loaded_models['hl_param'](torch.FloatTensor(hl_param_last).unsqueeze(0).unsqueeze(1).to(device), hidden_cell_tuple=hl_param_hidden_cell_tuple, return_tuple=True)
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

        # Uniform-cut variant: no task-specific failure detection; only action-change tracking for logging
        incorrect_task_detected = False
        state_pre = env.get_state()
        action_name = ll_policy_name
        action_name_changed = prev_action_name is not None and action_name != prev_action_name
        objects_changed = prev_hl_selected_objects is not None and hl_selected_objects != prev_hl_selected_objects
        task_changed = action_name_changed or objects_changed
        param_changed = (past_task_param is not None and isinstance(past_task_param, np.ndarray) and isinstance(hl_param, np.ndarray) and (np.linalg.norm(hl_param - past_task_param) > HL_PARAM_CHANGE_THRESH and np.linalg.norm(past_task_param) < 0.5))
        if hl_task_change_pred is not None:
            try:
                tc_val = int(hl_task_change_pred.item()) if hasattr(hl_task_change_pred, 'item') else int(hl_task_change_pred)
                action_changed = (tc_val == 1) or t == 0
            except (ValueError, TypeError):
                action_changed = task_changed or param_changed or t == 0
        else:
            action_changed = task_changed or param_changed or t == 0
        snapshot_on_action_change = action_changed

        # Update trackers (same ordering as rollout_policy_hlrepredict; must run before postproc_obs)
        prev_action_name = action_name
        last_hl_action_change = snapshot_on_action_change and t != 0
        try:
            prev_hl_param = np.array(hl_param, dtype=float)
        except Exception:
            prev_hl_param = hl_param

        if incorrect_task_detected:
            incorrect_task_timesteps.append(t)

        ll_obs = custom_rollout_logic.postproc_obs(observation, hl_param, acts[hl_action])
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
            if not hasattr(rollout_policy_hlrepredict_uniform_cut, "_ll_hidden_states"):
                rollout_policy_hlrepredict_uniform_cut._ll_hidden_states = {}
            ll_hidden = rollout_policy_hlrepredict_uniform_cut._ll_hidden_states.get(ll_policy_name, None)
            if ll_hidden is not None:
                try:
                    ll_hidden = tuple(t.to(ll_obs_tensor.device) for t in ll_hidden)
                except Exception:
                    ll_hidden = None
            # Hierarchical FixedReset: align single-step rollout with training — obs-only high advance at
            # global timesteps t % low_reset_interval == 0 (t > 0). Matches _low_segment_end stride over
            # the full trajectory. Do not pass should_pass_hidden_up to FixedReset.
            ll_cls_name = type(ll_model).__name__
            is_fixed_reset = "FixedReset" in ll_cls_name
            low_reset_interval = int(getattr(ll_model, "low_reset_interval", 10) or 10)

            should_pass_hidden_up = None
            advance_high_obs_only = None
            if snapshot_on_action_change and not is_fixed_reset:
                should_pass_hidden_up = torch.FloatTensor(ll_obs_norm).unsqueeze(0).to(device)
            elif is_fixed_reset and low_reset_interval > 0 and t > 0 and t % low_reset_interval == 0:
                advance_high_obs_only = torch.FloatTensor(ll_obs_norm).unsqueeze(0).to(device)

            # Only hierarchical (non-Flat) ImagePairVecFusion LSTM nets implement rollout kwargs.
            ll_forward_kw = {}
            if (
                "ImagePairVecFusionLSTMNet" in ll_cls_name
                and "Flat" not in ll_cls_name
            ):
                if should_pass_hidden_up is not None:
                    ll_forward_kw["should_pass_hidden_up"] = should_pass_hidden_up
                if advance_high_obs_only is not None:
                    ll_forward_kw["advance_high_obs_only"] = advance_high_obs_only

            if is_recurrent_model(ll_model):
                action, ll_hidden = ll_model(
                    ll_obs_tensor,
                    hidden_cell_tuple=ll_hidden,
                    return_tuple=True,
                    **ll_forward_kw,
                )
            else:
                action = ll_model(ll_obs_tensor)
            rollout_policy_hlrepredict_uniform_cut._ll_hidden_states[ll_policy_name] = ll_hidden
            action = action.squeeze().detach().cpu().numpy()
            if ll_policy_name in act_means and ll_policy_name in act_stds:
                try:
                    action = action * act_stds[ll_policy_name] + act_means[ll_policy_name]
                except Exception:
                    pass
        
        # Store snapshot for initial step or any action change (successful or not)
        # Use snapshot_on_action_change from top of loop (includes task_changed=action/objects, param_changed)
        try:
            if t == 0 or snapshot_on_action_change:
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
        past_task_object_onehot = np.zeros(task_obj_size, dtype=np.float32)
        if last_hl_selected_objects is not None:
            idx_val = min(int(last_hl_selected_objects[0]), task_obj_size - 1)
            past_task_object_onehot[idx_val] = 1.0

        if env.is_success() and earliest_success_time is None:
            earliest_success_time = time.time() - episode_start_time
            earliest_success_idx = t
            if break_early:
                break  # Success found; no need to continue rollout

        # Uniform horizon: if still unsuccessful after step_budget steps, record earliest event and stop
        if uniform_cut_timestep == t:
            incorrect_task_detected = True
            fail_t = t
            if earliest_fail_idx is None:
                earliest_fail_idx = fail_t
            earliest_event_idx = fail_t
            earliest_event_state = env.get_state()
            earliest_event_reason = 'uniform_horizon_cut'
            earliest_hl_input = curr_hl_input_raw
            earliest_hl_param_input = curr_hl_param_input_raw
            earliest_ll_input = curr_ll_input_raw
            earliest_ll_policy_name = action_name
            earliest_pending_ll = False
            earliest_hl_param_pred = hl_param
            earliest_hl_action_name = action_name
            earliest_hl_selected_objects = hl_selected_objects
            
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

        # Break if episode ended (done/truncated)
        if break_early and env.is_success():
            break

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
            n_hist = len(action_change_history)
            snap_idx = _sample_snap_idx_geometric_back(n_hist, PROB_FAILURE_FEEDBACK)
            last_snap = action_change_history[snap_idx]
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
    no_task_failure = False
    stats_dict['no_task_failure'] = no_task_failure
    stats_dict['is_success'] = is_success
    stats_dict['num_steps'] = int(frame_count)
    try:
        stats_dict['earliest_success_time'] = float(earliest_success_time)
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

def save_gif(frames, animate_path, idx, act_per_ts=[], hl_param_per_ts=[], states=[]):
    # Save the rollout as a GIF
    print("Saving rollout animation...")
    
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

class PlanServer():
    """
    Server for generating plans and collecting training data.
    
    This class:
    1. Generates plans using the symbolic planner
    2. Executes plans to collect training data
    3. Shares collected data with the TrainServer
    """
    
    def __init__(self, config: TAMPConfig, acts, shared_datasets, trajectory_dataset=None, recur_hl=False, idx=0, separate_hl_param=False, plan_lock=None, model_locks=None, model_save_path=None, running_flag=None, time_before_train=60, time_before_rollout=120, time_before_feedback=180, total_run_time=300, start_time=None):
        """
        Initializes the PlanServer.
        
        Args:
            config: TAMPConfig object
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
        self.env = load_env_class(config.env.env_type)(**get_env_kwargs(config.env))
        self.get_plan_ctx = load_plan_context_method(config.env.plan_context_type)
        self.task_loader = load_task_loader_from_config(config)
        self.planner_strategy = load_planner_strategy_from_config(config)
        self._task_cycle = None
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

    def _next_task(self):
        if self._task_cycle is None:
            limit = getattr(self.config.env, "dataset_limit", None)
            tasks = list(self.task_loader.iter_tasks(limit=limit))
            if not tasks:
                tasks = [None]
            self._task_cycle = itertools.cycle(tasks)
        return next(self._task_cycle)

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
                        init_obs = self.env.reset_to_state(np.array(init_state).copy())[0] if init_state is not None else self.env.reset()[0]
                    except Exception:
                        init_obs = self.env.reset()[0]

                    # If we drew a successful run payload, push samples directly
                    if draw_success:
                        custom_rollout_logic = load_rollout_logic_class(self.config.env.rollout_logic_type)()
                        built = custom_rollout_logic.build_sample_entries(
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
                        del trajectory
                        gc.collect()
                        # Continue to next loop iteration after injecting samples
                        continue
                else:
                    task = self._next_task()
                    init_obs = self.task_loader.reset_env_for_task(self.env, task)[0]

                pln_ctx = self.task_loader.build_plan_context(
                    self.env,
                    task if trajectory is None else None,
                    self.get_plan_ctx,
                    trajectory=trajectory,
                    model_save_path=self.model_save_path,
                    acts=self.acts,
                    config=self.config,
                    model_locks=self.model_locks,
                )

                _t0 = time.time()
                plan, pln_ctx, samples, frames = produce_plan(
                    self.config.env.domain_file,
                    self.config.env.acts_file,
                    self.config.env.problem_file,
                    self.acts,
                    load_plan_logic_class(self.config.env.plan_logic_type)(),
                    self.env,
                    pln_ctx,
                    init_obs,
                    custom_rollout_logic=load_rollout_logic_class(self.config.env.rollout_logic_type)(),
                    label='plan_server_'+str(self.idx),
                    recur_hl=self.recur_hl,
                    separate_hl_param=self.separate_hl_param,
                    plan_lock=self.plan_lock,
                    planner_strategy=self.planner_strategy,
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
                    del plan
                    del pln_ctx
                    del samples
                    del frames
                    gc.collect()
                    continue

                if DEBUG:
                    print('Plan Done!')

                # Only populate dataset if plan execution ended in success (env stores success state)
                is_success = self.env.is_success() if hasattr(self.env, 'is_success') else True
                if not is_success:
                    print("Plan completed but is_success=False -- skipping dataset population")
                    del plan
                    del pln_ctx
                    del samples
                    del frames
                    gc.collect()
                    continue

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
    
    def __init__(self, config: TAMPConfig, model_save_path, acts, shared_datasets=None, rollout_interval=5, trajectory_dataset=None, recur_hl=False, idx=0, model_locks=None, separate_hl_param=False, running_flag=None, time_before_train=60, time_before_rollout=120, time_before_feedback=180, total_run_time=300, device_id=None, start_time=None, break_early_for_trajectory=False):
        """
        Initializes the RolloutServer.
        
        Args:
            config: TAMPConfig object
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
            break_early_for_trajectory: If True, break rollout at success/failure; only these push to trajectory_dataset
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
        self.env = load_env_class(config.env.env_type)(**get_env_kwargs(config.env))
        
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
        self.break_early_for_trajectory = break_early_for_trajectory
        # Previous counters for rate calculations
        self._prev_sample_counts = {}
        self._prev_aggregate = None
        # TensorBoard for rollout metrics (only used when not break_early)
        self._tb_log_dir = os.path.join(os.path.dirname(self.model_save_path), "tensorboard", "rollout")
        self._tb_writer = None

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

                # Run the rollout (break_early for trajectory-pushing servers; full rollout for metrics)
                observations, actions, states, is_success, no_task_failure, stats_dict = rollout_policy_hlrepredict_uniform_cut(
                    self.config, 
                    self.model_save_path, 
                    self.acts, 
                    self.env,
                    self.rollout_count,
                    animate_path=animate_path,
                    recur_hl=self.recur_hl,
                    return_frames=False,
                    model_locks=self.model_locks,
                    separate_hl_param=self.separate_hl_param,
                    device_id=self.device_id,
                    break_early=self.break_early_for_trajectory
                )
                
                # Store the earliest failure snapshot if rollout unsuccessful and it's feedback time
                # Only push to trajectory_dataset when break_early_for_trajectory (trajectory servers)
                if self.break_early_for_trajectory and (self.trajectory_dataset is not None and states is not None) and (not no_task_failure and stats_dict.get('earliest_event_idx', None) is not None) and time.time() - start_time > self.time_before_feedback:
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
                if self.break_early_for_trajectory and (self.trajectory_dataset is not None and states is not None) and no_task_failure and time.time() - start_time > self.time_before_feedback:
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
                
                # Only full-rollout servers (not break_early) write stats for metrics collection
                if not self.break_early_for_trajectory:
                    filtered_stats = {k: v for k, v in stats_dict.items() 
                                    if not k.startswith('earliest_event') and k != 'inputs_for_earliest_fail_event' and k != 'earliest_success_idx' and k != 'hl_actions_history' and k != 'hl_param_history' and k != 'hl_inputs_history' and k != 'hl_selected_objects_history'}
                    self.stats_dicts.append(filtered_stats)

                    # Log rollout metrics to TensorBoard
                    try:
                        if self._tb_writer is None:
                            os.makedirs(self._tb_log_dir, exist_ok=True)
                            self._tb_writer = SummaryWriter(log_dir=self._tb_log_dir)
                        step = self.server_idx * 100000 + self.rollout_count
                        tag_prefix = f"rollout/server{self.server_idx}"
                        for k, v in filtered_stats.items():
                            if isinstance(v, (int, float, np.integer, np.floating)):
                                self._tb_writer.add_scalar(f"{tag_prefix}/{k}", float(v), step)
                            elif isinstance(v, bool):
                                self._tb_writer.add_scalar(f"{tag_prefix}/{k}", 1.0 if v else 0.0, step)
                    except Exception:
                        pass
                
                # Save GIF if needed
                if save_gif and frames:
                    gif_path = os.path.join(self.gifs_dir, f"server{self.server_idx}_rollout{self.rollout_count}.gif")
                    # save_gif_frames(frames, gif_path)
                    print(f"Saved GIF for rollout #{self.rollout_count} to {gif_path}")
                
                # Dump stats every 5 rollouts
                if self.rollout_count % 5 == 0:
                    self.dump_stats()
                
                self.rollout_count += 1

                # Explicitly drop large references before sleep to aid GC
                try:
                    del observations
                    del actions
                    del states
                    del stats_dict
                except NameError:
                    pass
                gc.collect()

                # Wait for the specified interval before the next rollout
                time.sleep(self.rollout_interval)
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
        if self._tb_writer is not None:
            try:
                self._tb_writer.close()
            except Exception:
                pass
            self._tb_writer = None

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

        # TensorBoard log dir (lazy init of writer in run())
        self._tensorboard_log_dir = os.path.join(os.path.dirname(self.model_save_path), "tensorboard", "train", self.policy_name)
        self._tb_writer = None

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
                _frac = training_memory_fraction(self.policy_name, self.model)
                if self.device_id is not None:
                    torch.cuda.set_per_process_memory_fraction(_frac, device=self.device_id)
                else:
                    torch.cuda.set_per_process_memory_fraction(_frac, device=0)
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

        # TensorBoard writer for loss logging
        try:
            os.makedirs(self._tensorboard_log_dir, exist_ok=True)
            self._tb_writer = SummaryWriter(log_dir=self._tensorboard_log_dir)
        except Exception as e:
            print(f"TensorBoard writer init failed for {self.policy_name}: {e}")
            self._tb_writer = None
        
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
                                            # Square root inverse frequency weighting (normalized later)
                                            w = 1.0 / np.sqrt(max(freq, eps))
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

                        accumulation_steps = 4 if self.policy_name == 'hl' else 1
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
                                # Clip overall gradient norm (foreach=False ensures global norm, not per-parameter)
                                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, foreach=False)
                            if use_scaler:
                                scaler.step(optimizer)
                                scaler.update()
                            else:
                                optimizer.step()
                            # Log grad norm and loss at step time (post-clip) for later printing
                            total_norm = 0.0
                            for p in self.model.parameters():
                                if p.grad is not None:
                                    param_norm = p.grad.data.norm(2)
                                    total_norm += param_norm.item() ** 2
                            total_norm = total_norm ** (1. / 2)
                            self._last_grad_norm = total_norm
                            self._last_step_loss = loss_to_backprop.item()

                        self.losses.append(loss_to_backprop.item())
                        
                        # Compute validation loss periodically (every 10 iterations)
                        if iter_num % 10 == 0:
                            val_loss = self.compute_validation_loss()
                            if val_loss is not None:
                                self.validation_losses.append(val_loss)
                            
                            # Debug print: last grad norm + loss (from most recent step) at log frequency
                            if iter_num_total % 100 == 0 and hasattr(self, '_last_grad_norm') and self._last_grad_norm is not None:
                                lr_str = f", LR = {current_lr:.2e}" if is_recurrent_model(self.model) else ""
                                print(f"[{self.policy_name}] Step {iter_num_total}: Loss = {self._last_step_loss:.6f}, Grad Norm = {self._last_grad_norm:.4f}{lr_str}")
                        
                        # Log metrics to TensorBoard
                        if self._tb_writer is not None:
                            try:
                                self._tb_writer.add_scalar("train/loss", loss_to_backprop.item(), iter_num_total)
                                self._tb_writer.add_scalar("train/dataset_size", len(self.shared_dataset), iter_num_total)
                                if len(self.validation_losses) > 0:
                                    self._tb_writer.add_scalar("train/validation_loss", list(self.validation_losses)[-1], iter_num_total)
                                if is_recurrent_model(self.model):
                                    self._tb_writer.add_scalar("train/learning_rate", current_lr, iter_num_total)
                            except Exception as e:
                                pass  # Don't spam on TB errors

                        # Log metrics to wandb
                        if self.use_wandb:
                            try:
                                log_data = {
                                    "loss": loss_to_backprop.item(),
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
                                    print(f"Training losses saved to {losses_path}, current loss: {loss_to_backprop.item():.6f}{val_loss_str}")
                                    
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
            
            # Close TensorBoard writer
            if self._tb_writer is not None:
                try:
                    self._tb_writer.close()
                except Exception:
                    pass
                self._tb_writer = None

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
