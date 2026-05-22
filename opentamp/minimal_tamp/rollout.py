from opentamp.minimal_tamp.backtrack_plan_recursive import read_plan_from_files, run_planner, update_ot_objs_from_execution_failure, FDPlanner
from opentamp.minimal_tamp.common_utils import gather_failure_state_at_anum
import numpy as np
import copy
import os
import tempfile

BACKWARD_SAMPLE = False  ## todo make this a config arg, determines order that frames are populated in
BUFFER_SIZE = 150  # max rollout rows per episode (mmap cap; extra appends are dropped silently)
ADD_NOOP = False
DEBUG = False
MAX_REPLAN_ATTEMPTS = 10


class _MmapSeqBuffer:
    """
    Append-only 2D sequence stored on a memory-mapped file (one row per timestep).
    List-like: append, __len__, __getitem__ (int and slice), truthiness when non-empty.
    np.asarray(buf) / np.array(buf) use __array__ and materialize the written prefix.

    Once ``max_rows`` rows are stored, further ``append`` calls are ignored (silent cap);
    callers that append every stream each timestep (as rollout does) keep buffers aligned
    and retain the earliest ``max_rows`` rows only.
    """

    def __init__(self, max_rows, dtype, name="buf"):
        self.max_rows = int(max_rows)
        self.dtype = np.dtype(dtype)
        self.name = name
        self._n_cols = None
        self._w = 0
        self._path = None
        self._mm = None

    def _ensure_alloc(self, n_cols):
        if self._mm is not None:
            return
        self._n_cols = int(n_cols)
        fd, self._path = tempfile.mkstemp(prefix="roll_hist_%s_" % (self.name,), suffix=".mmap")
        os.close(fd)
        shape = (self.max_rows, self._n_cols)
        nbytes = int(np.prod(shape)) * int(self.dtype.itemsize)
        with open(self._path, "wb") as f:
            f.seek(nbytes - 1)
            f.write(b"\x00")
        self._mm = np.memmap(self._path, dtype=self.dtype, mode="r+", shape=shape)

    def append(self, row):
        row = np.asarray(row, dtype=self.dtype).reshape(-1)
        if self._mm is None:
            self._ensure_alloc(row.size)
        elif row.size != self._n_cols:
            raise ValueError(
                "%s: row width %s != expected %s" % (self.name, row.size, self._n_cols)
            )
        if self._w >= self.max_rows:
            return
        self._mm[self._w] = row
        self._w += 1
        self._mm.flush()

    def __len__(self):
        return self._w

    def __bool__(self):
        return self._w > 0

    def __getitem__(self, key):
        if self._w == 0:
            raise IndexError("empty mmap buffer (%s)" % self.name)
        prefix = self._mm[: self._w]
        if isinstance(key, slice):
            return np.asarray(prefix[key], dtype=self.dtype)
        i = int(key)
        if i < 0:
            i += self._w
        if i < 0 or i >= self._w:
            raise IndexError(i)
        row = np.asarray(prefix[i], dtype=self.dtype)
        # task_hist rows are scalar indices; int(task_idx[k]) requires a 0-d array, not shape (1,)
        if self.dtype.kind in "iu" and row.size == 1:
            return row.reshape(())
        return row

    def __array__(self, dtype=None):
        dt = dtype or self.dtype
        if self._mm is None:
            return np.empty((0, 0), dtype=dt)
        if self._w == 0:
            return np.empty((0, self._n_cols), dtype=dt)
        return np.asarray(self._mm[: self._w], dtype=dt)

    def close(self):
        mm = self._mm
        self._mm = None
        if mm is not None:
            try:
                mm.flush()
            except Exception:
                pass
            del mm
        if self._path and os.path.isfile(self._path):
            try:
                os.remove(self._path)
            except OSError:
                pass
        self._path = None
        self._n_cols = None
        self._w = 0


def _create_mmap_hist_dict(max_rows=None):
    mr = BUFFER_SIZE if max_rows is None else int(max_rows)
    return {
        "obs_hist": _MmapSeqBuffer(mr, np.float32, "obs"),
        "task_hist": _MmapSeqBuffer(mr, np.int32, "task"),
        "task_object_select_hist": _MmapSeqBuffer(mr, np.float32, "tobj"),
        "task_param_hist": _MmapSeqBuffer(mr, np.float32, "tpar"),
        "actions_hist": _MmapSeqBuffer(mr, np.float32, "act"),
    }


def _close_mmap_hist_dict(hist_arr_dict):
    if hist_arr_dict is None:
        return
    for v in hist_arr_dict.values():
        if isinstance(v, _MmapSeqBuffer):
            v.close()


## TODO move retiming as part of the "generate trajectory" signature TODO 
# def retime_trajectory(plan, custom_rollout_logic, act_idx):
#     retimed_actions = []
#     retimed_task_params = []
#     ts = plan.actions[act_idx].active_timesteps
#     t = ts[0]
#     curr_action = np.array([0.0, 0.0])
#     curr_task_param = custom_rollout_logic.get_task_param_from_plan_act_at_t(plan, act_idx, ts[0])
#     curr_considered_action = custom_rollout_logic.get_action_from_plan_act_at_t(plan, act_idx, ts[0]) / 10
#     desired_len = .1
#     while t < ts[1]:
#         dist_travelled = np.linalg.norm(curr_action)
#         act_norm = np.linalg.norm(curr_considered_action)
#         if act_norm + dist_travelled < desired_len:
#             curr_action += curr_considered_action
#             t += 1
#             if t < ts[1]:
#                 curr_considered_action = custom_rollout_logic.get_action_from_plan_act_at_t(plan, act_idx, t) / 10
#         else:
#             remainder = dist_travelled + act_norm - desired_len
#             curr_action += curr_considered_action * (desired_len - dist_travelled) / act_norm
#             retimed_actions.append(curr_action.copy() * 10)
#             retimed_task_params.append(curr_task_param.copy())
#             curr_task_param -= curr_action.copy()
#             curr_action = np.array([0.0, 0.0])
#             curr_considered_action = curr_considered_action.copy() * remainder / act_norm
#             if len(retimed_actions) > 1:
#                 desired_len = .3

#     # add remainder action
#     retimed_actions.append(curr_action.copy() * 10)
#     retimed_task_params.append(curr_task_param.copy())

#     return retimed_actions, retimed_task_params


def rollout_action(plan, env, pln_ctx, custom_plan_logic, custom_rollout_logic, acts, act_idx, init_observation, hist_arr_dict, frames, record_data=False, separate_hl_param=False, save_frames=False):
    """
    Executes a single action from the plan.

    When record_data=True, hist_arr_dict must be non-None and custom_rollout_logic must be non-None.
    When record_data=False, no data is recorded and hist_arr_dict can be None.
    """
    if record_data:
        assert custom_rollout_logic is not None, "record_data=True requires custom_rollout_logic"
        assert hist_arr_dict is not None, "record_data=True requires hist_arr_dict"

    ts = plan.actions[act_idx].active_timesteps
    observation = init_observation
    acts_list_idx = acts.index(plan.actions[act_idx].name)

    controls_actions = custom_plan_logic.get_controls_from_action(plan, act_idx, custom_rollout_logic)

    # Always collect states attained via env.get_state (for custom_rollout_logic), regardless of record_data
    states_attained = [np.array(env.get_state())]

    if record_data:
        task_param_dim = getattr(custom_rollout_logic, 'get_task_param_dim', lambda: 2)()
        past_task_param = hist_arr_dict['task_param_hist'][-1] if hist_arr_dict['task_param_hist'] else np.zeros(task_param_dim, dtype=np.float32)
        past_acts_list_idx_onehot = np.zeros(len(acts))
        if act_idx > 0:
            past_acts_list_idx_onehot[acts.index(plan.actions[act_idx - 1].name)] = 1
        task_obj_size = getattr(custom_rollout_logic, 'get_task_object_onehot_size', lambda: 2)()
        past_task_object_onehot = np.zeros(task_obj_size, dtype=np.float32)
        if hist_arr_dict['task_object_select_hist']:
            last = hist_arr_dict['task_object_select_hist'][-1]
            arr = np.asarray(last)
            if arr.ndim >= 1 and arr.size == task_obj_size:
                past_task_object_onehot = np.asarray(arr, dtype=np.float32).flatten()[:task_obj_size]
            else:
                idx_val = min(int(arr.item() if arr.size == 1 else arr), task_obj_size - 1)
                past_task_object_onehot[idx_val] = 1.0
        controls_task_params, task_object_select_arr = custom_rollout_logic.get_auxiliary_info(
            plan, act_idx, controls_actions, pln_ctx, custom_plan_logic
        )
        prev_step_was_task_boundary = False  # at first step of action, prev step was from prev action

    for idx in range(len(controls_actions)):
        action = controls_actions[idx]
        new_observation, reward, done, truncated, info = env.step(action)

        if record_data:
            task_param = controls_task_params[idx]
            hist_arr_dict['task_param_hist'].append(task_param)
            action_for_hist = controls_actions[idx]
            if hasattr(custom_rollout_logic, "encode_control_action"):
                action_for_hist = custom_rollout_logic.encode_control_action(action_for_hist)
            hist_arr_dict['actions_hist'].append(action_for_hist)
            # past_task_change_idx=1 when previous step was a task boundary; initial timesteps (first action) have no task changes
            if act_idx == 0:
                past_task_change_idx = np.array([0.0], dtype=np.float32)
            else:
                past_task_change_idx = np.array([1.0 if prev_step_was_task_boundary else 0.0], dtype=np.float32)
            hist_arr_dict['obs_hist'].append(np.concatenate([
                observation, past_acts_list_idx_onehot, past_task_param, past_task_object_onehot, past_task_change_idx
            ]))
            hist_arr_dict['task_hist'].append(acts_list_idx)
            hist_arr_dict['task_object_select_hist'].append(task_object_select_arr[idx])
            past_task_param = task_param
            past_acts_list_idx_onehot = np.zeros(len(acts)).astype(np.uint8)
            past_acts_list_idx_onehot[acts.index(plan.actions[act_idx].name)] = 1
            past_task_object_onehot = _task_object_onehot(
                task_object_select_arr[idx], task_obj_size
            )
            # Don't set prev_step_was_task_boundary for first action (initial timesteps have no task changes)
            prev_step_was_task_boundary = (idx == 0) if act_idx > 0 else False
        if save_frames and frames is not None:
            frames.append(env.render())
        observation = new_observation
        states_attained.append(np.array(env.get_state()))

    if ADD_NOOP and record_data:
        num_no_ops = 2
        last_task_object = hist_arr_dict['task_object_select_hist'][-1] if hist_arr_dict['task_object_select_hist'] else np.zeros(task_obj_size, dtype=np.float32)
        for _ in range(num_no_ops):
            past_task_change_idx = np.array([0.0], dtype=np.float32)  # no-op: prev step was not a task boundary
            hist_arr_dict['obs_hist'].append(np.concatenate([
                observation, past_acts_list_idx_onehot, past_task_param, past_task_object_onehot, past_task_change_idx
            ]))
            hist_arr_dict['actions_hist'].append(np.array([0.0, 0.0]))
            hist_arr_dict['task_param_hist'].append(np.zeros(task_param_dim, dtype=np.float32))
            hist_arr_dict['task_hist'].append(hist_arr_dict['task_hist'][-1])
            hist_arr_dict['task_object_select_hist'].append(last_task_object)
            if save_frames and frames is not None:
                frames.append(env.render())
            past_task_param = np.zeros(task_param_dim, dtype=np.float32)
        observation = observation  # no-op doesn't change env state, obs unchanged

    return observation, states_attained


def _task_object_onehot(value, size):
    arr = np.asarray(value)
    if arr.ndim >= 1 and arr.size == size:
        return np.asarray(arr, dtype=np.float32).flatten()[:size]
    idx = int(arr.item() if arr.size == 1 else arr)
    idx = min(max(idx, 0), size - 1)
    onehot = np.zeros(size, dtype=np.float32)
    onehot[idx] = 1.0
    return onehot


def rollout_and_monitor_plan(ot_objs, env, pln_ctx, acts, init_obs, custom_plan_logic, custom_rollout_logic=None, recur_hl=False, label='temp_plan', separate_hl_param=False, plan_lock=None, save_frames=False, record_data=False, planner_strategy=None):
    """
    Executes a plan and handles failures through replanning.

    When record_data=True, custom_rollout_logic must be non-None (asserted).
    When record_data=False, no samples or hist arrays are populated.
    """
    if record_data:
        assert custom_rollout_logic is not None, "record_data=True requires custom_rollout_logic"

    start_act = 0
    replan_attempts = 0
    current_obs = init_obs

    import time as _time
    _plan_start = _time.time()
    plan, planned_ctx = run_planner(
        ot_objs,
        copy.deepcopy(pln_ctx),
        copy.deepcopy(custom_plan_logic),
        start_act=start_act,
        label=label,
        plan_lock=plan_lock,
        planner_strategy=planner_strategy,
    )
    _plan_elapsed = _time.time() - _plan_start
    if plan is None:
        return None, env, {}, []
    if planned_ctx is not None:
        pln_ctx = planned_ctx
    plan._pln_ctx = pln_ctx

    if record_data:
        sample_dict = (
            {act: [] for act in acts + ['hl'] + ['hl_param_' + a for a in acts]}
            if separate_hl_param else {act: [] for act in acts + ['hl', 'hl_param']}
        )
        hist_arr_dict = _create_mmap_hist_dict()
    else:
        sample_dict = {}
        hist_arr_dict = None

    frame_hist_arr = [] if save_frames else None

    try:
        while True:
            plan_success = False
            for act_idx in range(start_act, len(plan.actions)):
                act = plan.actions[act_idx]
                for pred in act.preds:
                    pred['pred'].env = pln_ctx
                if len(act.get_failed_preds(priority=4)) > 0:
                    if DEBUG:
                        print('Rollout failure at action: ', act.name, 'with preds: ', act.get_failed_preds(priority=4))
                    break

                current_obs, states_attained = rollout_action(
                    plan, env, pln_ctx, custom_plan_logic, custom_rollout_logic, acts, act_idx,
                    current_obs, hist_arr_dict, frame_hist_arr,
                    record_data=record_data, separate_hl_param=separate_hl_param, save_frames=save_frames
                )
                pln_ctx = custom_plan_logic.env_step_rollout(
                    copy.deepcopy(pln_ctx), plan, act_idx, states_attained, env=env
                )
                if act_idx == len(plan.actions) - 1:
                    plan_success = True

            if plan_success:
                print('Execution monitoring rolled out successfully! (plan time: %.3fs)' % (_plan_elapsed,))
                if record_data:
                    print(len(hist_arr_dict['obs_hist']), len(hist_arr_dict['task_hist']), len(hist_arr_dict['task_param_hist']), len(hist_arr_dict['actions_hist']), len(hist_arr_dict['task_object_select_hist']))
                    custom_rollout_logic.sample_pop_hook(plan, env, act_idx, acts, hist_arr_dict, sample_dict)
                return plan, env, sample_dict, frame_hist_arr

            if replan_attempts >= MAX_REPLAN_ATTEMPTS:
                return None, env, sample_dict, frame_hist_arr

            fail_info = gather_failure_state_at_anum(plan, act_idx)
            fail_info = custom_plan_logic.modify_preds_from_failure(
                fail_info, pln_ctx, plan, act_idx, env=env
            )
            new_abstract_state = update_ot_objs_from_execution_failure(ot_objs, plan, act_idx, fail_info=fail_info)
            start_act = act_idx
            if DEBUG:
                print('Replanning from failure point in execution monitoring: ', new_abstract_state)
            plan, _ = run_planner(
                ot_objs,
                pln_ctx,
                custom_plan_logic,
                start_act=start_act,
                init_plan=plan,
                label=label,
                plan_lock=plan_lock,
                planner_strategy=planner_strategy,
            )
            if plan is None:
                return None, env, sample_dict, frame_hist_arr
            replan_attempts += 1
    finally:
        _close_mmap_hist_dict(hist_arr_dict)

def produce_plan(domain_file, acts_file, problem_file, acts, custom_plan_logic, env, pln_ctx, init_obs, custom_rollout_logic=None, recur_hl=False, label='temp_plan', separate_hl_param=False, plan_lock=None, save_frames=False, record_data=None, planner_strategy=None):
    """
    Produces and executes a plan for the given problem.

    record_data: If None, inferred from custom_rollout_logic (True when provided).
    When record_data=True, custom_rollout_logic must be non-None.
    """
    if record_data is None:
        record_data = custom_rollout_logic is not None
    ot_objs = read_plan_from_files(domain_file, acts_file, problem_file, custom_plan_logic, pln_ctx)
    return rollout_and_monitor_plan(
        ot_objs, env, pln_ctx, acts, init_obs, custom_plan_logic, custom_rollout_logic,
        recur_hl=recur_hl, label=label, separate_hl_param=separate_hl_param,
        plan_lock=plan_lock, save_frames=save_frames, record_data=record_data,
        planner_strategy=planner_strategy
    )


def produce_symbolic_plan(domain_file, acts_file, problem_file, custom_plan_logic, env):
    """    
    Produces a symbolic plan for the given problem. Defaults to the initial symbolic plan, without any failure information from refinement or execution monitoring.
    
    This function:
    1. Loads the domain and problem files
    2. Creates OpenTAMP objects
    3. Calls rollout_and_monitor_plan to execute the plan
    
    Args:
        domain_file: Path to the domain file
        acts_file: Path to the actions file
        problem_file: Path to the problem file
        pln_ctx: The planning context

    Returns:
        The symbolic plan
    """
    ot_objs = read_plan_from_files(domain_file, acts_file, problem_file, custom_plan_logic, env)
    symbolic_planner = FDPlanner()
    plan = symbolic_planner.plan(ot_objs)
    return plan
