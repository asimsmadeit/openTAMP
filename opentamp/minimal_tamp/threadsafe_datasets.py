import torch
import numpy as np
import random
import os
import time
import gc
import uuid
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

from opentamp.minimal_tamp.multithreading import PicklableManagerRef
from opentamp.minimal_tamp.constants import (
    MAX_POLICY_TIMESTEP,
    NORMALIZE_ACTIONS,
    NO_NORM_VEC,
    MIN_TRAIN_UPDATES_PER_MIN,
    MAX_WRITE_UPDATES_PER_MIN
)

class ThreadSafeDataset(Dataset):
    def __init__(self, manager, max_size=20000, device=None, batch_size=64, validation_split=0.2, model_save_path=None, policy_name=None, img_prefix=None, log_frequency=100, model=None, vararg_config=None, memmap_dir=None):
        # Multiprocessing-safe lists
        self.data_lock = manager.Lock()
        # ts stays as a manager list for masks/indices; states/actions are moved to file-backed memmaps
        self.ts = manager.list([None] * max_size)
        self.max_size = max_size
        self.is_sequence = manager.Value('b', False)
        self.device = device or torch.device("cpu")
        self.batch_size = batch_size
        self.validation_split = validation_split
        # validation ts stays list; validation states/actions live in file-backed memmaps
        self.validation_ts = manager.list([None] * (max_size//4))
        self.log_frequency = log_frequency
        self.img_prefix = img_prefix
        # Feature normalization
        self.feature_mean = None
        self.feature_std = None
        self.n_samples = 0
        self.model_save_path = model_save_path  # Directory to save normalization stats
        self.policy_name = policy_name  # Unique name for this dataset
        storage_root = memmap_dir
        if storage_root is None:
            if self.model_save_path is not None:
                storage_root = os.path.join(os.path.dirname(os.path.abspath(self.model_save_path)), "dataset_memmaps")
            else:
                storage_root = os.path.join(os.getcwd(), "dataset_memmaps")
        self.memmap_dir = os.path.abspath(os.path.expanduser(storage_root))
        os.makedirs(self.memmap_dir, exist_ok=True)
        policy_token = self.policy_name or "dataset"
        policy_token = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in policy_token)
        self._dataset_memmap_prefix = os.path.join(self.memmap_dir, f"{policy_token}_{uuid.uuid4().hex}")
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
        # Streaming normalization accumulators (Welford) - SHARED across processes for consistency
        self._norm_lock = manager.Lock()
        self._feat_start = int(self.img_prefix) if self.img_prefix is not None else 0
        self._norm_state_total_dim = manager.Value('i', -1)  # -1 = not initialized
        self._norm_n = manager.Value('i', 0)
        self._norm_mean_tail = manager.list()
        self._norm_M2_tail = manager.list()
        # Running stats for image prefix (per-channel contiguous blocks). Derive from img_prefix:
        # img_prefix = 3*H*W*2 (two images, 3 channels) -> block = H*W = img_prefix//6
        if self.img_prefix is not None and self.img_prefix % 6 == 0:
            self._img_block_pixels = self.img_prefix // 6
        else:
            self._img_block_pixels = 64 * 64  # default for 64x64
        self._norm_img_channels = manager.Value('i', -1)
        self._norm_img_sum = manager.list()
        self._norm_img_sumsq = manager.list()
        self._norm_img_count = manager.Value('i', 0)
        self._norm_act_total_dim = manager.Value('i', -1)
        self._norm_act_n = manager.Value('i', 0)
        self._norm_act_mean = manager.list()
        self._norm_act_M2 = manager.list()

        # Shared trainer update rate (updates per minute), updated by TrainServer
        self.train_update_rate = manager.Value('d', 0.0)
        # Shared flag: becomes True when TrainServer starts training for this dataset
        self.trainer_started = manager.Value('b', False)

        # Throughput counters: cumulative samples written to train/val buffers
        self.samples_written_train = manager.Value('i', 0)
        self.samples_written_val = manager.Value('i', 0)

        # Memmap buffers metadata (training)
        self._state_memmap_path = None
        self._state_shape = None  # tuple
        self._state_dtype = None  # np.dtype.str
        self._state_memmap = None
        self._state_arr = None

        self._action_memmap_path = None
        self._action_shape = None
        self._action_dtype = None
        self._action_memmap = None
        self._action_arr = None

        # Memmap buffers metadata (validation)
        self._v_state_memmap_path = None
        self._v_state_shape = None
        self._v_state_dtype = None
        self._v_state_memmap = None
        self._v_state_arr = None

        self._v_action_memmap_path = None
        self._v_action_shape = None
        self._v_action_dtype = None
        self._v_action_memmap = None
        self._v_action_arr = None

        # Constants for buffer sizing
        self._max_seq_len = MAX_POLICY_TIMESTEP

        # Shared registry to prevent per-process reallocation.
        # Stores entries like {'path': str, 'shape': tuple, 'dtype': str}
        self._buffer_meta = manager.dict()
        self._buffer_init_lock = manager.Lock()

        # Preserve model-derived sequence hints, but defer memmap allocation until first write.
        if model is not None:
            self._init_buffers_from_model(model, eager=False)

    # ---- Memmap helpers ----
    def _bytes_per_item(self, shape, dtype):
        item_elems = 1
        for d in shape:
            item_elems *= int(d)
        return item_elems * np.dtype(dtype).itemsize

    def _cap_from_bytes(self, desired_cap, per_item_shape, dtype):
        # Allocate exactly for desired_cap items; caller chooses per-item shape
        return int(desired_cap)

    def _memmap_path(self, name_hint):
        return f"{self._dataset_memmap_prefix}_{name_hint}.mmap"

    def _close_memmap(self, arr):
        if arr is None:
            return
        try:
            arr.flush()
        except Exception:
            pass
        mmap_obj = getattr(arr, "_mmap", None)
        if mmap_obj is not None:
            try:
                mmap_obj.close()
            except Exception:
                pass

    def _alloc_memmap(self, name_hint, shape, dtype):
        path = self._memmap_path(name_hint)
        try:
            if os.path.exists(path):
                os.remove(path)
        except FileNotFoundError:
            pass
        arr = np.memmap(path, dtype=np.dtype(dtype), mode='w+', shape=tuple(shape))
        # Initialize to zeros/padding defaults
        if np.issubdtype(arr.dtype, np.floating):
            # float buffers: use NaN for sequence padding by default
            arr.fill(np.nan)
        elif arr.dtype == np.uint8:
            arr.fill(0)
        else:
            arr.fill(-1)
        arr.flush()
        return arr, path

    def _attach_arrays_if_needed(self):
        # Train buffers
        if self._state_arr is None and self._state_memmap_path is not None and self._state_shape is not None and self._state_dtype is not None and os.path.exists(self._state_memmap_path):
            self._state_arr = np.memmap(self._state_memmap_path, dtype=np.dtype(self._state_dtype), mode='r+', shape=tuple(self._state_shape))
            self._state_memmap = self._state_arr
        if self._action_arr is None and self._action_memmap_path is not None and self._action_shape is not None and self._action_dtype is not None and os.path.exists(self._action_memmap_path):
            self._action_arr = np.memmap(self._action_memmap_path, dtype=np.dtype(self._action_dtype), mode='r+', shape=tuple(self._action_shape))
            self._action_memmap = self._action_arr
        # Validation buffers
        if self._v_state_arr is None and self._v_state_memmap_path is not None and self._v_state_shape is not None and self._v_state_dtype is not None and os.path.exists(self._v_state_memmap_path):
            self._v_state_arr = np.memmap(self._v_state_memmap_path, dtype=np.dtype(self._v_state_dtype), mode='r+', shape=tuple(self._v_state_shape))
            self._v_state_memmap = self._v_state_arr
        if self._v_action_arr is None and self._v_action_memmap_path is not None and self._v_action_shape is not None and self._v_action_dtype is not None and os.path.exists(self._v_action_memmap_path):
            self._v_action_arr = np.memmap(self._v_action_memmap_path, dtype=np.dtype(self._v_action_dtype), mode='r+', shape=tuple(self._v_action_shape))
            self._v_action_memmap = self._v_action_arr

    def free_shared_memory(self):
        # Compatibility method name: free any memmap files allocated for this dataset.
        def _close_and_remove(path):
            if not path:
                return
            try:
                if os.path.exists(path):
                    os.remove(path)
            except FileNotFoundError:
                pass
            except Exception:
                pass

        for arr in [self._state_arr, self._action_arr, self._v_state_arr, self._v_action_arr]:
            self._close_memmap(arr)

        # Prefer metadata registry to get the authoritative paths
        for key in ['train_state', 'train_action', 'val_state', 'val_action']:
            try:
                meta = self._buffer_meta.get(key, None)
                if meta is not None:
                    _close_and_remove(meta.get('path', None))
                    try:
                        # Remove from registry so other processes won't try to attach
                        del self._buffer_meta[key]
                    except Exception:
                        pass
            except Exception:
                pass

        # Also attempt via locally cached paths in case registry unavailable
        _close_and_remove(self._state_memmap_path)
        _close_and_remove(self._action_memmap_path)
        _close_and_remove(self._v_state_memmap_path)
        _close_and_remove(self._v_action_memmap_path)

        # Drop local references
        self._state_arr = None
        self._action_arr = None
        self._v_state_arr = None
        self._v_action_arr = None
        self._state_memmap = None
        self._action_memmap = None
        self._v_state_memmap = None
        self._v_action_memmap = None
        self._state_memmap_path = None
        self._action_memmap_path = None
        self._v_state_memmap_path = None
        self._v_action_memmap_path = None

    def __getstate__(self):
        state = self.__dict__.copy()
        # Remove non-picklable objects
        for k in ['_state_memmap', '_action_memmap', '_v_state_memmap', '_v_action_memmap', '_state_arr', '_action_arr', '_v_state_arr', '_v_action_arr']:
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

        self._attach_arrays_if_needed()
        if not is_validation and self._state_arr is not None and self._action_arr is not None:
            return
        if is_validation and self._v_state_arr is not None and self._v_action_arr is not None:
            return

        with self._buffer_init_lock:
            self._attach_arrays_if_needed()
            if not is_validation:
                # Training buffers: try to attach via registry; else allocate and register
                if self._state_arr is None:
                    meta = self._buffer_meta.get(train_state_key, None)
                    if meta is not None:
                        self._state_memmap_path = meta.get('path')
                        self._state_shape = tuple(meta.get('shape'))
                        self._state_dtype = meta.get('dtype')
                        self._attach_arrays_if_needed()
                    else:
                        cap = self._cap_from_bytes(self.max_size, state_item_shape, state_dtype)
                        arr, path = self._alloc_memmap('state_train', (cap,) + state_item_shape, state_dtype)
                        self._state_memmap = arr
                        self._state_arr = arr
                        self._state_memmap_path = path
                        self._state_shape = arr.shape
                        self._state_dtype = np.dtype(state_dtype).str
                        self._buffer_meta[train_state_key] = {'path': self._state_memmap_path, 'shape': list(self._state_shape), 'dtype': self._state_dtype}
                if self._action_arr is None:
                    meta = self._buffer_meta.get(train_action_key, None)
                    if meta is not None:
                        self._action_memmap_path = meta.get('path')
                        self._action_shape = tuple(meta.get('shape'))
                        self._action_dtype = meta.get('dtype')
                        self._attach_arrays_if_needed()
                    else:
                        cap = self._cap_from_bytes(self.max_size, action_item_shape, action_dtype)
                        arr, path = self._alloc_memmap('action_train', (cap,) + action_item_shape, action_dtype)
                        self._action_memmap = arr
                        self._action_arr = arr
                        self._action_memmap_path = path
                        self._action_shape = arr.shape
                        self._action_dtype = np.dtype(action_dtype).str
                        self._buffer_meta[train_action_key] = {'path': self._action_memmap_path, 'shape': list(self._action_shape), 'dtype': self._action_dtype}
            else:
                # Validation buffers (size max_size//4)
                vcap_base = max(1, self.max_size // 4)
                if self._v_state_arr is None:
                    meta = self._buffer_meta.get(val_state_key, None)
                    if meta is not None:
                        self._v_state_memmap_path = meta.get('path')
                        self._v_state_shape = tuple(meta.get('shape'))
                        self._v_state_dtype = meta.get('dtype')
                        self._attach_arrays_if_needed()
                    else:
                        cap = self._cap_from_bytes(vcap_base, state_item_shape, state_dtype)
                        arr, path = self._alloc_memmap('state_val', (cap,) + state_item_shape, state_dtype)
                        self._v_state_memmap = arr
                        self._v_state_arr = arr
                        self._v_state_memmap_path = path
                        self._v_state_shape = arr.shape
                        self._v_state_dtype = np.dtype(state_dtype).str
                        self._buffer_meta[val_state_key] = {'path': self._v_state_memmap_path, 'shape': list(self._v_state_shape), 'dtype': self._v_state_dtype}
                if self._v_action_arr is None:
                    meta = self._buffer_meta.get(val_action_key, None)
                    if meta is not None:
                        self._v_action_memmap_path = meta.get('path')
                        self._v_action_shape = tuple(meta.get('shape'))
                        self._v_action_dtype = meta.get('dtype')
                        self._attach_arrays_if_needed()
                    else:
                        cap = self._cap_from_bytes(vcap_base, action_item_shape, action_dtype)
                        arr, path = self._alloc_memmap('action_val', (cap,) + action_item_shape, action_dtype)
                        self._v_action_memmap = arr
                        self._v_action_arr = arr
                        self._v_action_memmap_path = path
                        self._v_action_shape = arr.shape
                        self._v_action_dtype = np.dtype(action_dtype).str
                        self._buffer_meta[val_action_key] = {'path': self._v_action_memmap_path, 'shape': list(self._v_action_shape), 'dtype': self._v_action_dtype}

    def _init_buffers_from_model(self, model, eager=True):
        # Derive sequence metadata from model up front, but allocate backing buffers lazily.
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

        if not eager:
            return

        # State dtype policy: hl/hl_param -> uint8, others -> float32
        is_hl = (self.policy_name == 'hl')
        is_hl_param = (self.policy_name is not None and self.policy_name.startswith('hl_param'))
        state_dtype = np.uint8 if (is_hl or is_hl_param) else np.float32

        # Action dims/dtypes
        # Discrete for 'hl' (store single class id); continuous otherwise
        if is_hl:
            action_dtype = np.int64
            # With vararg [3, 5, 2] or [3, 8, 2], target is single encoded int (100*task_id+10*obj+task_change)
            if self.vararg_config is not None and len(self.vararg_config) == 3:
                action_dim = 1
            else:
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
            action_item_shape = (self._max_seq_len, action_dim)
        else:
            state_item_shape = (feat_dim,)
            action_item_shape = (action_dim,)

        # Allocate all four buffers now using registry
        self._ensure_buffers(False, np.zeros(state_item_shape[-1], dtype=np.float32) if not self.is_sequence.value else np.zeros((1, state_item_shape[-1]), dtype=np.float32), np.zeros(action_item_shape[-1], dtype=np.float32) if not self.is_sequence.value else np.zeros((1, action_item_shape[-1]), dtype=np.float32) if not is_hl else np.array([0], dtype=np.int64), self.is_sequence.value)
        self._ensure_buffers(True, np.zeros(state_item_shape[-1], dtype=np.float32) if not self.is_sequence.value else np.zeros((1, state_item_shape[-1]), dtype=np.float32), np.zeros(action_item_shape[-1], dtype=np.float32) if not self.is_sequence.value else np.zeros((1, action_item_shape[-1]), dtype=np.float32) if not is_hl else np.array([0], dtype=np.int64), self.is_sequence.value)

    def _update_state_running(self, arr: np.ndarray):
        if arr is None:
            return
        x = np.asarray(arr, dtype=np.float32)
        if x.ndim == 1:
            rows = x.reshape(1, -1)
        else:
            rows = x
        start = self._feat_start
        tail_dim = max(0, rows.shape[-1] - start)
        with self._norm_lock:
            state_dim = int(x.shape[-1]) if x.ndim >= 1 else 1
            if self._norm_state_total_dim.value < 0:
                self._norm_state_total_dim.value = state_dim
            # Image prefix stats (per-channel common mean/std over 64x64 contiguous blocks)
            if start > 0 and (start % self._img_block_pixels == 0):
                num_channels = start // self._img_block_pixels
                if self._norm_img_channels.value < 0:
                    self._norm_img_channels.value = num_channels
                    for _ in range(num_channels):
                        self._norm_img_sum.append(0.0)
                        self._norm_img_sumsq.append(0.0)
                if len(self._norm_img_sum) > 0:
                    head = rows[:, :start].reshape(rows.shape[0], self._norm_img_channels.value, self._img_block_pixels)
                    sum_per_row = head.sum(axis=2)
                    sumsq_per_row = (head * head).sum(axis=2)
                    for c in range(self._norm_img_channels.value):
                        self._norm_img_sum[c] = self._norm_img_sum[c] + float(sum_per_row[:, c].sum())
                        self._norm_img_sumsq[c] = self._norm_img_sumsq[c] + float(sumsq_per_row[:, c].sum())
                    self._norm_img_count.value += int(rows.shape[0] * self._img_block_pixels)
            # Tail stats (non-image part) via Welford
            if tail_dim > 0:
                if len(self._norm_mean_tail) == 0:
                    for _ in range(tail_dim):
                        self._norm_mean_tail.append(0.0)
                        self._norm_M2_tail.append(0.0)
                mean_tail = np.array(list(self._norm_mean_tail), dtype=np.float32)
                M2_tail = np.array(list(self._norm_M2_tail), dtype=np.float32)
                n = int(self._norm_n.value)
                for row in rows:
                    tail = row[start:]
                    n += 1
                    delta = tail - mean_tail
                    mean_tail += delta / float(n)
                    M2_tail += delta * (tail - mean_tail)
                self._norm_n.value = n
                for i in range(tail_dim):
                    self._norm_mean_tail[i] = float(mean_tail[i])
                    self._norm_M2_tail[i] = float(M2_tail[i])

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
        act_dim = int(rows.shape[-1])
        with self._norm_lock:
            if self._norm_act_total_dim.value < 0:
                self._norm_act_total_dim.value = act_dim
                for _ in range(act_dim):
                    self._norm_act_mean.append(0.0)
                    self._norm_act_M2.append(0.0)
            if len(self._norm_act_mean) > 0:
                act_mean = np.array(list(self._norm_act_mean), dtype=np.float32)
                act_M2 = np.array(list(self._norm_act_M2), dtype=np.float32)
                act_n = int(self._norm_act_n.value)
                for row in rows:
                    r = row.astype(np.float32)
                    act_n += 1
                    d = r - act_mean
                    act_mean += d / float(act_n)
                    act_M2 += d * (r - act_mean)
                self._norm_act_n.value = act_n
                for i in range(act_dim):
                    self._norm_act_mean[i] = float(act_mean[i])
                    self._norm_act_M2[i] = float(act_M2[i])

    def update_normalization(self):
        if getattr(self, 'freeze_normalization', None) is not None and self.freeze_normalization.value:
            return
        with self._norm_lock:
            state_dim = int(self._norm_state_total_dim.value)
        if state_dim > 0:
            # Start with defaults for entire vector
            fm = np.ones((state_dim,), dtype=np.float32) * 128.0
            fs = np.ones((state_dim,), dtype=np.float32) * 128.0
            # Image prefix per-channel common mean/std over 64x64 blocks, if available
            with self._norm_lock:
                img_count = int(self._norm_img_count.value)
                img_channels = int(self._norm_img_channels.value)
            if self._feat_start > 0 and (self._feat_start % self._img_block_pixels == 0) and img_channels > 0 and img_count > 0 and len(self._norm_img_sum) == img_channels:
                with self._norm_lock:
                    img_sum = np.array([self._norm_img_sum[i] for i in range(img_channels)], dtype=np.float64)
                    img_sumsq = np.array([self._norm_img_sumsq[i] for i in range(img_channels)], dtype=np.float64)
                mean_c = (img_sum / float(img_count)).astype(np.float32)
                var_c = (img_sumsq / float(img_count)) - (mean_c.astype(np.float64) ** 2)
                var_c = np.maximum(var_c.astype(np.float64), 1e-8)
                std_c = np.sqrt(var_c).astype(np.float32)
                for c in range(img_channels):
                    start_idx = c * self._img_block_pixels
                    end_idx = (c + 1) * self._img_block_pixels
                    fm[start_idx:end_idx] = mean_c[c]
                    fs[start_idx:end_idx] = std_c[c]
            # Tail stats from running Welford
            with self._norm_lock:
                n = int(self._norm_n.value)
                mean_tail = np.array(list(self._norm_mean_tail), dtype=np.float32) if len(self._norm_mean_tail) > 0 else None
                M2_tail = np.array(list(self._norm_M2_tail), dtype=np.float32) if len(self._norm_M2_tail) > 0 else None
            if n > 1 and mean_tail is not None and M2_tail is not None and len(mean_tail) > 0:
                var_tail = M2_tail / float(n - 1)
                fm[self._feat_start:] = mean_tail if not NO_NORM_VEC else np.zeros_like(mean_tail)
                fs[self._feat_start:] = np.sqrt(var_tail + 1e-8) if not NO_NORM_VEC else np.ones_like(mean_tail)
            self.feature_mean = fm
            self.feature_std = fs
        with self._norm_lock:
            act_n = int(self._norm_act_n.value)
            act_dim = int(self._norm_act_total_dim.value)
            act_mean = np.array(list(self._norm_act_mean), dtype=np.float32) if len(self._norm_act_mean) > 0 else None
            act_M2 = np.array(list(self._norm_act_M2), dtype=np.float32) if len(self._norm_act_M2) > 0 else None
        if NORMALIZE_ACTIONS and act_n > 1 and act_mean is not None and act_M2 is not None and act_dim > 0:
            avar = act_M2 / float(act_n - 1)
            self.action_mean = act_mean.astype(np.float32).copy()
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
                    elif arr.ndim == 1 and (arr.shape[0] == 1 or arr.shape[0] == 2):
                        cid = (int(arr[0]) // (10 ** (len(self.vararg_config) - 1))) % 10
                        local_counts[cid] = local_counts.get(cid, 0) + 1
                    else:
                        raise Exception("Invalid action tensor shape: " + str(arr.shape))

        # Ensure backing memmap buffers exist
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

            if selected_actions[0].dtype in [torch.LongTensor, torch.IntTensor]:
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

        # If states are sequences, handle them appropriately
        if self.is_sequence.value:
            sequence_lengths = []
            noisy_states = []
            
            for s in selected_states:
                if len(s.shape) > 1:
                    # More sophisticated data augmentation for sequences
                    augmented_s = s.clone()
                    sequence_lengths.append(s.shape[0])
                else:
                    # More sophisticated data augmentation for single states
                    augmented_s = s.clone()
                    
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
