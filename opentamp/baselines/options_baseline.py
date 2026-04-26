"""
Logical Options Framework baseline for Nav2D.
Single env (Nav2DRoomsEnv8RoomProcUnseen), different reward functions per option.
Phase 1: Train each option policy (CNN+MLP, no LSTM) with option-specific reward.
Phase 2: Freeze options, train high-level LSTM policy that selects (option_id, param).

Options (low-level, CNN+MLP):
  - Option 0 (explore_current_room): nav to random collision-free point in current room.
      No HL param — self-samples goal on activation. Goal vec in obs.
  - Option 1 (navigate_through_door): nav to point just past a door.
      HL provides (x,y) near a door; env finds nearest door & shifts goal ε past it.
  - Option 2 (nav_to_certain_targ): nav to true task target visible in egocentric image.
      No params, blank goal vec. Reactive (no LSTM needed — target in pixels).

High-level policy (LSTM, hierarchical head):
  Single network with two heads sharing LSTM backbone:
    - Categorical(3) for option selection
    - Normal(2) for continuous params (x,y — only used for option 1)
  Action stored as 3-dim: [option_id, param_x, param_y]
  Episode budget: 300 total low-level steps across all option calls.

All three options share the same obs space via OptionGoalAugmentationWrapper:
  - Options 0 & 1 receive a meaningful goal vec appended to the image obs.
  - Option 2 receives a blank (zero) goal vec so obs dims are identical.
"""

import os
import sys
import datetime
import glob

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("XDG_RUNTIME_DIR", "/tmp")
if "DISPLAY" not in os.environ:
    os.environ["DISPLAY"] = ""

import argparse
import numpy as np
import torch
from gymnasium import Wrapper, spaces
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from sb3_contrib import RecurrentPPO

from opentamp.envs.nav_2d_rooms_env import Nav2DRoomsEnv8RoomProcUnseen
from opentamp.baselines.custom_models import (
    PairImageVecCNNFeatureExtractor,
    HierarchicalOptionPolicy,
)

GOAL_VEC_DIM = 13  # All options use PairImageVecCNN; blank vec for option 2
DEFAULT_WALL_PENALTY = 0.5
HL_EPISODE_BUDGET = 300  # total LL steps across all option calls


def _room_center(room):
    """Return (x, y) center of room ((x_lo,y_lo),(x_hi,y_hi))."""
    (x_lo, y_lo), (x_hi, y_hi) = room
    return ((x_lo + x_hi) / 2, (y_lo + y_hi) / 2)


def _get_connected_rooms(env, room_idx):
    """Return list of room indices connected to room_idx via doors."""
    conn = set()
    for (r_a, r_b) in env.door_connections:
        if r_a == room_idx:
            conn.add(r_b)
        if r_b == room_idx:
            conn.add(r_a)
    return list(conn)


def _door_center(door):
    """Return (x, y) center of a door ((x0,y0),(x1,y1))."""
    return np.array([(door[0][0] + door[1][0]) / 2,
                     (door[0][1] + door[1][1]) / 2], dtype=np.float64)


def _find_nearest_door(base, xy):
    """Find the door closest to xy. Returns (door_center, door_idx) or (None, None)."""
    if not base.doors:
        return None, None
    xy = np.asarray(xy, dtype=np.float64)
    best_dist = float('inf')
    best_center, best_idx = None, None
    for di, door in enumerate(base.doors):
        center = _door_center(door)
        dist = np.linalg.norm(xy - center)
        if dist < best_dist:
            best_dist = dist
            best_center = center
            best_idx = di
    return best_center, best_idx


def _door_goal(base, door_idx):
    """
    Given a door index, return (door_center, goal_room_idx).
    Goal is the door center; β termination is a room check (agent crossed into goal room).
    """
    robot_room = base._room_index_of_point(base._state)
    ra, rb = base.door_connections[door_idx]
    goal_room = rb if ra == robot_room else ra
    door_c = _door_center(base.doors[door_idx])
    return door_c, goal_room


def _find_door_goal(base, param_xy):
    """
    Given HL param xy (world coords), find nearest door and return
    (door_center, goal_room_idx). Falls back to param_xy if no doors.
    """
    door_center, door_idx = _find_nearest_door(base, param_xy)
    if door_center is None:
        return np.asarray(param_xy, dtype=np.float64), None
    return _door_goal(base, door_idx)


def _get_door_between_rooms(base, room_a, room_b):
    """Return door index connecting room_a and room_b, or None."""
    for di, (ra, rb) in enumerate(base.door_connections):
        if (ra == room_a and rb == room_b) or (ra == room_b and rb == room_a):
            return di
    return None


def _sample_position_in_room(base, room_idx):
    """Sample a random collision-free position inside a specific room."""
    room = base.rooms[room_idx]
    (x_lo, y_lo), (x_hi, y_hi) = room
    margin = base.robot_radius + 0.1
    for _ in range(100):
        x = base.np_random.uniform(x_lo + margin, x_hi - margin)
        y = base.np_random.uniform(y_lo + margin, y_hi - margin)
        pos = np.array([x, y], dtype=np.float64)
        if base._point_in_some_room(pos):
            return pos
    # Fallback: room center
    return np.array(_room_center(room), dtype=np.float64)


def _find_most_recent_option_dir(save_dir, trial_name, option_id):
    """
    Find the most recently created directory for a given option id.
    Directories are named: <trial_name>_option<N>_<timestamp>
    Returns the path, or None if not found.
    """
    pattern = os.path.join(save_dir, f"{trial_name}_option{option_id}_*")
    matches = glob.glob(pattern)
    if not matches:
        return None
    # Timestamp suffix makes lexicographic sort == chronological sort
    return sorted(matches)[-1]


class OptionRewardWrapper(Wrapper):
    """
    Wraps Nav2DRoomsEnv8RoomProcUnseen with option-specific rewards and goal setting.

    - Option 0 (explore_current_room): goal = random point in current room.
        Reward = base env reward + wall penalty. β = dist < threshold.
    - Option 1 (navigate_through_door): goal = point ε past a door.
        Reward = base env reward + wall penalty. β = agent in goal room.
    - Option 2 (nav_to_certain_targ): goal = base._target (visible in egocentric image).
        Reward = base env reward + wall penalty. β = dist < threshold.

    Action rescaling: LL actions in [-1,1]² are scaled to room-sized displacement.
    """

    def __init__(self, env, option_id: int, goal_room_idx=None, goal_xy=None,
                 use_heuristic=True, wall_penalty=DEFAULT_WALL_PENALTY, **kwargs):
        super().__init__(env, **kwargs)
        self.option_id = option_id
        self.goal_room_idx = goal_room_idx
        self._goal_xy = goal_xy
        self._option_goal = None
        self.use_heuristic = use_heuristic
        self.wall_penalty = wall_penalty
        self._prev_heuristic = None

    def set_option(self, option_id: int, goal_room_idx=None, goal_xy=None):
        """Called by OptionExecutionEnv to configure option before execution."""
        self.option_id = option_id
        self.goal_room_idx = goal_room_idx
        self._goal_xy = goal_xy
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env

        if option_id == 0:
            # Explore current room: HL gives (x,y), clamp to current room bounds
            current_room = base._room_index_of_point(base._state)
            if goal_xy is not None:
                (x_lo, y_lo), (x_hi, y_hi) = base.rooms[current_room]
                margin = base.robot_radius + 0.1
                self._option_goal = np.clip(
                    np.asarray(goal_xy, dtype=np.float64),
                    [x_lo + margin, y_lo + margin],
                    [x_hi - margin, y_hi - margin],
                )
            else:
                # Phase 1 training fallback: random point in room
                self._option_goal = _sample_position_in_room(base, current_room)
            base._target = self._option_goal.copy()
        elif option_id == 1 and goal_xy is not None:
            # Navigate through door: HL gives (x,y), we find nearest door and shift past
            past_door, goal_room = _find_door_goal(base, goal_xy)
            self._option_goal = past_door
            self.goal_room_idx = goal_room
            base._target = self._option_goal.copy()
        elif option_id == 2:
            self._option_goal = np.array(base._target, dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env

        if self.option_id == 0:
            # Phase 1 training: sample random point in current room
            current_room = base._room_index_of_point(base._state)
            self._option_goal = _sample_position_in_room(base, current_room)
            base._target = self._option_goal.copy()
            self.goal_room_idx = None

        elif self.option_id == 1:
            # Phase 1 training: pick random connected room, find door, set past-door goal
            current_room = base._room_index_of_point(base._state)
            connected = _get_connected_rooms(base, current_room)
            if connected:
                other = connected[np.random.randint(len(connected))]
                door_idx = _get_door_between_rooms(base, current_room, other)
                if door_idx is not None:
                    self._option_goal, self.goal_room_idx = _door_goal(base, door_idx)
                else:
                    # No door found — fallback to room center
                    self._option_goal = np.array(_room_center(base.rooms[other]), dtype=np.float64)
                    self.goal_room_idx = other
                base._target = self._option_goal.copy()
            else:
                self._option_goal = base._target.copy()
                self.goal_room_idx = base._room_index_of_point(base._state)

        elif self.option_id == 2:
            self._option_goal = np.array(base._target, dtype=np.float64)

        self._prev_heuristic = base._heuristic_dist_to_target(base._state, self._option_goal)
        return obs, info

    def _rescale_action(self, action):
        """Rescale LL action from [-1,1]² to room-sized displacement."""
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        room = base._room_containing_point(base._state)
        if room is None:
            return action  # outside any room, pass through
        (x_lo, y_lo), (x_hi, y_hi) = room
        action = np.asarray(action, dtype=np.float32).copy()
        # Scale step size to fraction of room dimensions
        step_scale = 0.15  # ~15% of room per max action
        action[0] *= (x_hi - x_lo) * step_scale
        action[1] *= (y_hi - y_lo) * step_scale
        return action

    def step(self, action):
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        prev_state = base._state.copy()

        # Rescale action to room-sized displacement
        action = self._rescale_action(action)

        obs, base_reward, terminated, truncated, info = self.env.step(action)

        # Wall penalty
        action_mag = float(np.linalg.norm(np.asarray(action)[:2]))
        blocked = action_mag > 0.05 and np.allclose(base._state, prev_state)
        wall_pen = -self.wall_penalty / base.max_steps if blocked else 0.0

        # Goal-conditioned reward for LL: heuristic distance improvement to option goal
        curr_heuristic = base._heuristic_dist_to_target(base._state, self._option_goal)
        ll_reward = (self._prev_heuristic - curr_heuristic) + wall_pen
        ll_reward -= 2.0 / base.max_steps  # time pressure

        # Early termination when option subgoal reached
        option_done = self.is_option_done()
        if option_done:
            ll_reward += 10.0
            terminated = True

        self._prev_heuristic = curr_heuristic
        # Pass base_reward through to HL via info (HL accumulates these)
        info["base_reward"] = float(base_reward)
        info["option_reward"] = ll_reward
        info["option_done"] = option_done
        info["wall_hit"] = blocked
        return obs, ll_reward, terminated, truncated, info

    def is_option_done(self):
        """β termination."""
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        if self.option_id == 1:
            # Option 1: crossed into goal room (goal is door center, β is room check)
            return (self.goal_room_idx is not None
                    and base._room_index_of_point(base._state) == self.goal_room_idx)
        # Options 0, 2: distance to goal point
        return float(np.linalg.norm(base._state - self._option_goal)) < base.success_threshold


class OptionGoalAugmentationWrapper(Wrapper):
    """
    Appends a goal vec of size GOAL_VEC_DIM to the obs for all three options:
    - Options 0 & 1: normalized (goal_x, goal_y) in first two dims.
    - Option 2: all zeros (blank) — the policy must rely on LSTM history.

    All options share the same obs space so PairImageVecCNNFeatureExtractor works uniformly.
    """

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        lo, hi = base.low_bound, base.high_bound
        self._scale = np.maximum(hi - lo, 1e-6)
        self._offset = lo
        orig = self.observation_space
        new_high = np.concatenate([orig.high, np.ones(GOAL_VEC_DIM, dtype=np.float32)])
        new_low = np.concatenate([orig.low, np.zeros(GOAL_VEC_DIM, dtype=np.float32)])
        self.observation_space = spaces.Box(
            low=new_low, high=new_high,
            shape=(orig.shape[0] + GOAL_VEC_DIM,), dtype=np.float32,
        )

    def _goal_vec(self):
        # Get the OptionRewardWrapper in the chain
        env = self.env
        while env is not None:
            if isinstance(env, OptionRewardWrapper):
                break
            env = getattr(env, "env", None)

        if env is None or env.option_id == 2:
            # Option 2: blank goal vec
            return np.zeros(GOAL_VEC_DIM, dtype=np.float32)

        goal = getattr(env, "_option_goal", None)
        if goal is None:
            return np.zeros(GOAL_VEC_DIM, dtype=np.float32)

        norm = (np.asarray(goal) - self._offset) / self._scale  # [0,1]
        vec = np.zeros(GOAL_VEC_DIM, dtype=np.float32)
        vec[:2] = norm.astype(np.float32)
        return vec

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return np.concatenate([np.asarray(obs, dtype=np.float32), self._goal_vec()]), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        aug = np.concatenate([np.asarray(obs, dtype=np.float32), self._goal_vec()])
        return aug, reward, terminated, truncated, info


def make_option_env(option_id: int, goal_room_idx=None, goal_xy=None,
                    obs_size=64, use_heuristic=True, wall_penalty=DEFAULT_WALL_PENALTY, **kwargs):
    """
    Factory for option training envs. All three options use OptionGoalAugmentationWrapper
    so obs spaces are identical (PairImageVecCNNFeatureExtractor for all).
    Option 2 receives a blank goal vec.
    """

    def _init():
        base = Nav2DRoomsEnv8RoomProcUnseen(obs_size=obs_size, **kwargs)
        env = OptionRewardWrapper(
            base, option_id=option_id, goal_room_idx=goal_room_idx,
            goal_xy=goal_xy, use_heuristic=use_heuristic, wall_penalty=wall_penalty,
        )
        env = OptionGoalAugmentationWrapper(env)
        env = Monitor(env)
        return env

    return _init


def warmup_linear_schedule(initial_value, warmup_fraction=0.1):
    def func(progress_remaining):
        progress = 1.0 - progress_remaining
        if progress < warmup_fraction:
            return initial_value * (progress / max(warmup_fraction, 1e-8))
        remaining_portion = max(1.0 - warmup_fraction, 1e-8)
        lr = initial_value * (1.0 - (progress - warmup_fraction) / remaining_portion)
        return max(0.0, lr)

    return func


def train_option(option_id, trial_dir, num_envs, num_timesteps, hyperparams,
                 use_heuristic=True, wall_penalty=DEFAULT_WALL_PENALTY):
    """
    Phase 1: Train a single option policy (CNN+MLP, no LSTM) with option-specific reward.
    All options share PairImageVecCNNFeatureExtractor since obs spaces are uniform.
    """
    env = SubprocVecEnv([
        make_option_env(option_id, obs_size=64, use_heuristic=use_heuristic, wall_penalty=wall_penalty)
        for _ in range(num_envs)
    ])
    env = VecNormalize(env, norm_obs=False, norm_reward=True)
    tb_phase1 = os.path.join(trial_dir, "tensorboard_logs", f"phase1_option_{option_id}")

    policy_kwargs = {
        "net_arch": [128, 128],
        "optimizer_class": torch.optim.AdamW,
        "features_extractor_class": PairImageVecCNNFeatureExtractor,
        "features_extractor_kwargs": {"features_dim": 128},
    }

    model = PPO(
        policy="MlpPolicy",
        env=env,
        gamma=0.99,
        verbose=hyperparams.get("verbose", 2),
        batch_size=hyperparams.get("batch_size", 2048),
        learning_rate=warmup_linear_schedule(hyperparams.get("lr", 3e-4), warmup_fraction=0.10),
        ent_coef=hyperparams.get("ent_coef", 0.05),
        policy_kwargs=policy_kwargs,
        n_epochs=hyperparams.get("n_epochs", 4),
        n_steps=hyperparams.get("n_steps", 128),
        device="cuda" if torch.cuda.is_available() else "cpu",
        tensorboard_log=tb_phase1,
    )

    print(f"Phase 1: Training option {option_id} for {num_timesteps} steps (tensorboard: {tb_phase1})")
    model.set_logger(configure(tb_phase1, ["stdout", "tensorboard"]))
    model.learn(total_timesteps=num_timesteps, log_interval=hyperparams.get("log_interval", 1))
    save_path = os.path.join(trial_dir, f"option_{option_id}.pt")
    model.save(save_path)
    env.save(os.path.join(trial_dir, f"option_{option_id}_env.pkl"))
    env.close()
    return save_path

def _augment_obs_for_option(obs, option_id, goal_xy, low_bound, high_bound):
    """
    Append goal vec to obs matching OptionGoalAugmentationWrapper behavior.
    - Options 0 & 1: normalized (goal_x, goal_y) in first two dims (goal_xy must be set).
    - Option 2: all zeros (blank goal vec).
    """
    vec = np.zeros(GOAL_VEC_DIM, dtype=np.float32)
    if option_id != 2 and goal_xy is not None:
        scale = np.maximum(high_bound - low_bound, 1e-6)
        norm = (np.asarray(goal_xy, dtype=np.float64) - low_bound) / scale
        vec[:2] = norm.astype(np.float32)
    return np.concatenate([np.asarray(obs, dtype=np.float32), vec])


class OptionExecutionEnv(Wrapper):
    """
    High-level env: action = 3-dim [option_id, param_x, param_y].
    Produced by HierarchicalOptionPolicy (Categorical + Normal).

    Execution:
      - option_id = round(action[0]) → 0, 1, or 2
      - Option 0: params ignored (self-samples goal in current room)
      - Option 1: (param_x, param_y) scaled to world coords → find nearest door → past-door goal
      - Option 2: params ignored (navigates to visible target)

    Runs the selected frozen option policy (PPO, no LSTM) until β or max_option_steps.
    Episode truncates when total LL steps across all calls reaches HL_EPISODE_BUDGET.
    """

    def __init__(self, env, option_paths, max_option_steps=50, obs_size=64,
                 step_penalty=0.01, **kwargs):
        super().__init__(env, **kwargs)
        # self.option_models = {
        #     0: PPO.load(option_paths[0], device="cuda"),
        #     1: PPO.load(option_paths[1], device="cuda"),
        #     2: PPO.load(option_paths[2], device="cuda"),
        # }

        def _load_frozen_policy(path, device):
            model = PPO.load(path, device=device)
            policy = model.policy
            policy.set_training_mode(False)
            policy.to(device)
            for p in policy.parameters():
                p.requires_grad_(False)
            return policy

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.option_policies = {
            i: _load_frozen_policy(option_paths[i], self.device)
            for i in range(3)
        }

        self.option_paths = option_paths
        self.max_option_steps = max_option_steps
        self.obs_size = obs_size
        self.step_penalty = step_penalty
        self._task_target = None
        self._last_obs = None
        self._total_ll_steps = 0

        # 3-dim action: [option_id(0-2), param_x(-1..1), param_y(-1..1)]
        # params are relative offset from agent position
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([2.0, 1.0, 1.0], dtype=np.float32),
            shape=(3,), dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        self._task_target = np.array(base._target, dtype=np.float64)
        self._last_obs = obs
        self._total_ll_steps = 0
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).flatten()
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env

        # --- Decode high-level action ---
        option_id = int(np.clip(np.round(action[0]), 0, 2))

        if option_id in (0, 1):
            # Params are relative offset from agent position, scaled by map size
            # [-1,1] → displacement of ±(map_extent), then added to agent pos
            param_xy = np.clip(action[1:3], -1.0, 1.0)
            map_extent = (base.high_bound - base.low_bound) / 2.0
            goal_xy = base._state + param_xy * map_extent
            goal_xy = np.clip(goal_xy, base.low_bound, base.high_bound).astype(np.float64)
        else:
            goal_xy = None

        # --- Set up the option in the wrapped env ---
        opt_env = self.env
        while opt_env is not None:
            if isinstance(opt_env, OptionRewardWrapper):
                break
            opt_env = getattr(opt_env, "env", None)

        if opt_env is not None:
            opt_env.set_option(option_id, goal_xy=goal_xy)

        # Restore true task target before option 2 runs
        if option_id == 2:
            base._target = self._task_target.copy()
            if opt_env is not None:
                opt_env._option_goal = self._task_target.copy()
        elif opt_env is not None and getattr(opt_env, "_option_goal", None) is not None:
            base._target = np.asarray(opt_env._option_goal, dtype=np.float64).copy()

        # Goal for obs augmentation
        aug_goal = None
        if option_id in (0, 1) and opt_env is not None:
            aug_goal = np.asarray(getattr(opt_env, "_option_goal", None), dtype=np.float64)

        # --- Execute option policy (PPO, no LSTM) for up to max_option_steps ---
        # model = self.option_models[option_id]

        policy = self.option_policies[option_id]

        obs = _augment_obs_for_option(
            self._last_obs[:-GOAL_VEC_DIM], option_id, aug_goal, base.low_bound, base.high_bound
        )
        term, trunc = False, False
        info = {}
        option_steps = 0
        accumulated_base_reward = 0.0

        steps_remaining = HL_EPISODE_BUDGET - self._total_ll_steps
        max_steps = min(self.max_option_steps, steps_remaining)

        for _ in range(max_steps):
            # act, _ = model.predict(obs, deterministic=False)

            obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.device)
            with torch.no_grad():
                actions, _, _ = policy(obs_tensor, deterministic=False)
            act = actions.squeeze(0).cpu().numpy()
            
            obs_raw, _ll_reward, term, trunc, info = self.env.step(act)
            option_steps += 1
            self._last_obs = obs_raw
            accumulated_base_reward += info.get("base_reward", 0.0)

            obs = _augment_obs_for_option(
                obs_raw[:-GOAL_VEC_DIM], option_id, aug_goal, base.low_bound, base.high_bound
            )

            if term or trunc:
                break
            if opt_env is not None and opt_env.is_option_done():
                break

        self._total_ll_steps += option_steps

        # Restore true task target after option finishes
        base._target = self._task_target.copy()

        # Truncate episode when budget exhausted
        if self._total_ll_steps >= HL_EPISODE_BUDGET and not term:
            trunc = True

        curr_dist = float(np.linalg.norm(base._state - self._task_target))
        success = curr_dist < base.success_threshold
        # HL reward = accumulated base env reward (exploration + distance + success)
        hl_reward = accumulated_base_reward
        hl_reward -= self.step_penalty * option_steps
        info["is_success"] = success

        # print(f"option={option_id} steps={option_steps} term={term} trunc={trunc} total_ll={self._total_ll_steps} budget={HL_EPISODE_BUDGET}", flush=True)

        return self._last_obs, hl_reward, success, trunc, info


def train_high_level(trial_dir, option_paths, num_envs, num_timesteps, hyperparams,
                     max_option_steps=50, step_penalty=0.01):
    """
    Phase 2: Train high-level LSTM policy with frozen option policies.
    HL uses HierarchicalOptionPolicy: Categorical(3) + Normal(2) action head.
    Action = [option_id, param_x, param_y]. Episode budget = HL_EPISODE_BUDGET LL steps.
    """

    def _init():
        base = Nav2DRoomsEnv8RoomProcUnseen(obs_size=64)
        wrapped = OptionRewardWrapper(base, option_id=0)
        wrapped = OptionGoalAugmentationWrapper(wrapped)
        wrapped = OptionExecutionEnv(
            wrapped, option_paths=option_paths,
            max_option_steps=max_option_steps, step_penalty=step_penalty,
        )
        return Monitor(wrapped)

    env = SubprocVecEnv([_init for _ in range(num_envs)])
    env = VecNormalize(env, norm_obs=False, norm_reward=True)
    tb_phase2 = os.path.join(trial_dir, "tensorboard_logs", "phase2_high_level")

    policy_kwargs = {
        "net_arch": dict(pi=[128], vf=[128], lstm_hidden_size=256),
        "optimizer_class": torch.optim.AdamW,
        "features_extractor_class": PairImageVecCNNFeatureExtractor,
        "features_extractor_kwargs": {"features_dim": 128},
    }

    model = RecurrentPPO(
        policy=HierarchicalOptionPolicy,
        env=env,
        gamma=0.99,
        verbose=hyperparams.get("verbose", 2),
        batch_size=hyperparams.get("batch_size", 2048),
        learning_rate=hyperparams.get("lr", 3e-4),
        ent_coef=hyperparams.get("ent_coef", 0.05),
        policy_kwargs=policy_kwargs,
        n_epochs=hyperparams.get("n_epochs", 4),
        n_steps=hyperparams.get("n_steps", 128),
        device="cuda" if torch.cuda.is_available() else "cpu",
        tensorboard_log=tb_phase2,
    )

    print(f"Phase 2: Training high-level policy for {num_timesteps} steps (tensorboard: {tb_phase2})")
    model.set_logger(configure(tb_phase2, ["stdout", "tensorboard"]))
    model.learn(total_timesteps=num_timesteps, log_interval=hyperparams.get("log_interval", 1))
    model.save(os.path.join(trial_dir, "high_level.pt"))
    env.save(os.path.join(trial_dir, "high_level_env.pkl"))
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--option_id", type=int, choices=[0, 1, 2], default=None,
                        help="Which option to train in Phase 1 (0, 1, or 2). If None, trains all.")
    parser.add_argument("--trial_name", default="lof_baseline", type=str)
    parser.add_argument("--save_dir", default="saved_baselines", type=str)
    parser.add_argument("--phase", type=int, choices=[1, 2, 0], default=0,
                        help="1=options only, 2=high-level only (requires Phase 1), 0=both")
    parser.add_argument("--num_envs", default=32, type=int)
    parser.add_argument("--num_timesteps", default=500_000, type=int,
                        help="Per phase (or per option in Phase 1)")
    parser.add_argument("--max_option_steps", default=100, type=int)
    parser.add_argument("--hl_step_penalty", default=0.01, type=float,
                        help="Small negative per HL option execution for efficiency")
    parser.add_argument("--lr", default=3e-4, type=float)
    parser.add_argument("--batch_size", default=2048, type=int)
    parser.add_argument("--n_steps", default=128, type=int)
    parser.add_argument("--n_epochs", default=4, type=int)
    parser.add_argument("--ent_coef", default=0.05, type=float)
    parser.add_argument("--verbose", default=2, type=int)
    parser.add_argument("--no_heuristic", action="store_true",
                        help="Use Euclidean distance instead of geometry-aware heuristic")
    parser.add_argument("--wall_penalty", default=0.5, type=float,
                        help="Penalty when move blocked by wall/boundary (0=off)")
    args = parser.parse_args()
 
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    hyperparams = {
        "lr": args.lr,
        "batch_size": args.batch_size,
        "n_steps": args.n_steps,
        "n_epochs": args.n_epochs,
        "ent_coef": args.ent_coef,
        "verbose": args.verbose,
    }
 
    if args.phase in (0, 1):
        opt_ids = [args.option_id] if args.option_id is not None else [0, 1, 2]
        for opt_id in opt_ids:
            # Each option run gets its own timestamped directory — no collisions
            trial_dir = os.path.join(
                args.save_dir, f"{args.trial_name}_option{opt_id}_{timestamp}"
            )
            os.makedirs(trial_dir, exist_ok=True)
            print(f"Option {opt_id} trial dir: {trial_dir}")
            train_option(
                opt_id, trial_dir, args.num_envs, args.num_timesteps, hyperparams,
                use_heuristic=not args.no_heuristic, wall_penalty=args.wall_penalty,
            )
 
    if args.phase in (0, 2):
        # Auto-discover the most recent run dir for each option
        opt_paths = []
        missing = []
        for opt_id in range(3):
            opt_dir = _find_most_recent_option_dir(args.save_dir, args.trial_name, opt_id)
            if opt_dir is None:
                missing.append(opt_id)
                continue
            pt = os.path.join(opt_dir, f"option_{opt_id}.pt")
            if not os.path.exists(pt):
                missing.append(opt_id)
            else:
                opt_paths.append(pt)
                print(f"Option {opt_id}: using {opt_dir}")
 
        if missing:
            print(f"Phase 2 requires option models for ids {missing}. Run Phase 1 first.")
            sys.exit(1)
 
        # High-level gets its own timestamped directory
        hl_trial_dir = os.path.join(
            args.save_dir, f"{args.trial_name}_highlevel_{timestamp}"
        )
        os.makedirs(hl_trial_dir, exist_ok=True)
        print(f"High-level trial dir: {hl_trial_dir}")
        train_high_level(
            hl_trial_dir, opt_paths, args.num_envs, args.num_timesteps, hyperparams,
            max_option_steps=args.max_option_steps, step_penalty=args.hl_step_penalty,
        )
 
    print("Done.")
 
 
if __name__ == "__main__":
    main()