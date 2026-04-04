"""
Logical Options Framework baseline for Nav2D.
Single env (Nav2DRoomsEnv8RoomProcUnseen), different reward functions per option.
Phase 1: Train each option policy with option-specific reward.
Phase 2: Freeze options, train high-level RPPO that selects (option_id, param).

Options:
  - Option 0 (navigate_to_point): goal-conditioned nav to any (x,y) coordinate.
      Reward = heuristic dist improvement to goal_xy. Used by HL for exploring prior locations.
  - Option 1 (navigate_to_other_room): nav to connected room center, param = room index.
      Reward = heuristic dist improvement to room center, +1 when in room.
  - Option 2 (nav_to_certain_targ): nav to true task target, no parameter.
      Relies on LSTM history to recall where target was seen. Only useful after target seen.
      Reward = heuristic dist improvement to base._target + SUCCESS_BONUS.

High-level policy outputs a flat 6-dim continuous vector:
  [option_logit_0, option_logit_1, option_logit_2, param_x, param_y, param_room]
  - option_id   = argmax(output[:3])
  - For option 0: goal_xy    = output[3:5] scaled to world coords
  - For option 1: room_idx   = clamp(round(output[5] * max_rooms), 0, n_rooms-1)
  - For option 2: all params ignored

All three options share the same obs space via OptionGoalAugmentationWrapper:
  - Options 0 & 1 receive a meaningful goal vec appended to the image obs.
  - Option 2 receives a blank (zero) goal vec so obs dims are identical.
"""

import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("XDG_RUNTIME_DIR", "/tmp")
if "DISPLAY" not in os.environ:
    os.environ["DISPLAY"] = ""

import argparse
import numpy as np
import torch
from gymnasium import Wrapper, spaces
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from sb3_contrib import RecurrentPPO

from opentamp.envs.nav_2d_rooms_env import Nav2DRoomsEnv8RoomProcUnseen
from opentamp.baselines.custom_models import (
    PairImageVecCNNFeatureExtractor,
    FeedforwardMlpLSTMPolicy,
)

GOAL_VEC_DIM = 13  # All options use PairImageVecCNN; blank vec for option 2
MAX_ROOMS = 12
# Single default so Phase-1 factories and train_option stay aligned
DEFAULT_WALL_PENALTY = 0.5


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


class OptionRewardWrapper(Wrapper):
    """
    Wraps Nav2DRoomsEnv8RoomProcUnseen with option-specific rewards and goal setting.

    - Option 0 (navigate_to_point): goal = any (x,y) coordinate supplied as goal_xy.
        Reward = heuristic dist improvement. β = dist < threshold.
    - Option 1 (navigate_to_other_room): goal = center of a connected room.
        Reward = heuristic dist improvement, +1 when in room. β = robot in target room.
    - Option 2 (nav_to_certain_targ): goal = base._target (true task target, implicit in history).
        Reward = heuristic dist improvement + SUCCESS_BONUS. β = dist < threshold.
        Blank goal vec in obs — policy must rely on LSTM history to recall target location.

    Geometry & safety:
    - use_heuristic: use _heuristic_dist_to_target (Dijkstra via doors) instead of Euclidean.
    - wall_penalty: penalty when a move is blocked. Encourages safe navigation.
    """

    def __init__(self, env, option_id: int, target_room_idx=None, goal_xy=None,
                 use_heuristic=True, wall_penalty=DEFAULT_WALL_PENALTY, **kwargs):
        super().__init__(env, **kwargs)
        self.option_id = option_id
        self.target_room_idx = target_room_idx  # for option 1
        self._goal_xy = goal_xy                 # for option 0 (external param)
        self._option_goal = None                # current goal position
        self.use_heuristic = use_heuristic
        self.wall_penalty = wall_penalty
        self._prev_heuristic = None

    def set_option(self, option_id: int, target_room_idx=None, goal_xy=None):
        self.option_id = option_id
        self.target_room_idx = target_room_idx
        self._goal_xy = goal_xy
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        if option_id == 0:
            if goal_xy is not None:
                self._option_goal = np.array(goal_xy, dtype=np.float64)
            else:
                # Fallback: sample a random valid position as goal during training
                self._option_goal = base._sample_valid_position()
        elif option_id == 1 and target_room_idx is not None:
            if target_room_idx < len(base.rooms):
                room = base.rooms[target_room_idx]
                cx, cy = _room_center(room)
                self._option_goal = np.array([cx, cy], dtype=np.float64)
        elif option_id == 2:
            # Goal is the true task target; do not expose it as a goal vec
            self._option_goal = np.array(base._target, dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env

        if self.option_id == 0:
            # During Phase 1 training: sample a random valid position as the goal
            # so the policy learns to navigate to arbitrary coordinates.
            if self._goal_xy is not None:
                self._option_goal = np.array(self._goal_xy, dtype=np.float64)
            else:
                self._option_goal = base._sample_valid_position()
            # Set base._target so heuristic dist computation works correctly
            base._target = self._option_goal.copy()
            self.target_room_idx = None

        elif self.option_id == 1:
            current_room = base._room_index_of_point(base._state)
            connected = _get_connected_rooms(base, current_room)
            # print(f"[opt1 reset] n_rooms={len(base.rooms)}, robot_room={current_room}, connected={connected}")
            if connected:
                if self.target_room_idx is not None and self.target_room_idx < len(base.rooms):
                    other = self.target_room_idx
                else:
                    other = connected[np.random.randint(len(connected))]
                    self.target_room_idx = other
                room = base.rooms[other]
                cx, cy = _room_center(room)
                self._option_goal = np.array([cx, cy], dtype=np.float64)
                base._target = self._option_goal.copy()
                # print(f"[opt1 reset] target_room={other}, goal={self._option_goal}")
            else:
                # print(f"[opt1 reset] BUG: no connected rooms, falling back to current room {current_room}")
                self._option_goal = base._target.copy()
                self.target_room_idx = base._room_index_of_point(base._state)

        elif self.option_id == 2:
            # True task target; do not override base._target
            self._option_goal = np.array(base._target, dtype=np.float64)

        self._prev_heuristic = base._heuristic_dist_to_target(base._state, self._option_goal)
        return obs, info

    def step(self, action):
        # base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        # prev_state = base._state.copy()

        # obs, reward, terminated, truncated, info = self.env.step(action)

        # # Wall/safety penalty: move was blocked (wall or boundary)
        # action_mag = float(np.linalg.norm(np.asarray(action)[:2]))
        # blocked = action_mag > 0.05 and np.allclose(base._state, prev_state)
        # wall_pen = -self.wall_penalty if blocked else 0.0

        # curr_heuristic = base._heuristic_dist_to_target(base._state, self._option_goal)
        # curr_eucl = float(np.linalg.norm(base._state - self._option_goal))

        # option_done = self.is_option_done()

        # if self.option_id == 0:
        #     if self.use_heuristic:
        #         reward = (self._prev_heuristic - curr_heuristic) + wall_pen
        #     else:
        #         reward = -curr_eucl + wall_pen
        #     if option_done:
        #         reward += 10.0
        #         terminated = True

        # elif self.option_id == 1:
        #     if self.target_room_idx is not None:
        #         in_target = base._room_index_of_point(base._state) == self.target_room_idx
        #     else:
        #         targ_room = base._room_containing_point(self._option_goal)
        #         in_target = targ_room is not None and base._room_containing_point(base._state) == targ_room
        #     if self.use_heuristic:
        #         reward = (self._prev_heuristic - curr_heuristic) + wall_pen
        #     else:
        #         reward = -curr_eucl + wall_pen
        #     if option_done:
        #         reward += 10.0
        #         terminated = True

        # elif self.option_id == 2:
        #     if self.use_heuristic:
        #         reward = (self._prev_heuristic - curr_heuristic) + wall_pen
        #     else:
        #         reward = -curr_eucl + wall_pen
        #     if option_done:
        #         reward += 10.0
        #         terminated = True

        # reward -= 2.0 / base.max_steps  # time pressure, ~-0.003/step = -2.0 total if never done

        # self._prev_heuristic = curr_heuristic
        # info["option_reward"] = reward
        # info["option_done"] = option_done
        # info["wall_hit"] = blocked
        # return obs, reward, terminated, truncated, info
        
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        prev_state = base._state.copy()

        obs, reward, terminated, truncated, info = self.env.step(action)

        # Wall penalty: not in base env
        action_mag = float(np.linalg.norm(np.asarray(action)[:2]))
        blocked = action_mag > 0.05 and np.allclose(base._state, prev_state)
        wall_pen = -self.wall_penalty/base.max_steps if blocked else 0.0
        reward += wall_pen
        # Extra 

        # Time pressure (same formula as base env, but base env's is already included
        # via reward +=; remove this if you want to avoid double-counting)
        # reward -= 2.0 / base.max_steps  # already in base env reward

        # Early termination when option subgoal reached
        option_done = self.is_option_done()
        if option_done:
            terminated = True
            # SUCCESS_BONUS (+10) already fires in base env when dist < threshold
            # so no need to add it here again

        self._prev_heuristic = base._heuristic_dist_to_target(base._state, self._option_goal)
        info["option_reward"] = reward
        info["option_done"] = option_done
        info["wall_hit"] = blocked
        return obs, reward, terminated, truncated, info

        

    def is_option_done(self):
        """β termination: true when option subgoal achieved."""
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        if self.option_id == 0:
             # Euclidean distance to goal is less than threshold 
            return float(np.linalg.norm(base._state - self._option_goal)) < base.success_threshold
        # elif self.option_id == 1:
        #     if self.target_room_idx is not None:
        #         return base._room_index_of_point(base._state) == self.target_room_idx
        #     targ_room = base._room_containing_point(self._option_goal)
        #     return targ_room is not None and base._room_containing_point(base._state) == targ_room
        elif self.option_id == 1:
            in_target_room = base._room_index_of_point(base._state) == self.target_room_idx
            at_center = float(np.linalg.norm(base._state - self._option_goal)) < base.success_threshold
            return in_target_room and at_center
        elif self.option_id == 2:
            return float(np.linalg.norm(base._state - self._option_goal)) < base.success_threshold
        return False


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


def make_option_env(option_id: int, target_room_idx=None, goal_xy=None,
                    obs_size=64, use_heuristic=True, wall_penalty=DEFAULT_WALL_PENALTY, **kwargs):
    """
    Factory for option training envs. All three options use OptionGoalAugmentationWrapper
    so obs spaces are identical (PairImageVecCNNFeatureExtractor for all).
    Option 2 receives a blank goal vec.
    """

    def _init():
        base = Nav2DRoomsEnv8RoomProcUnseen(obs_size=obs_size, **kwargs)
        env = OptionRewardWrapper(
            base, option_id=option_id, target_room_idx=target_room_idx,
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
    Phase 1: Train a single option policy with option-specific reward.
    All options share PairImageVecCNNFeatureExtractor since obs spaces are uniform.
    """
    env = SubprocVecEnv([
        make_option_env(option_id, obs_size=64, use_heuristic=use_heuristic, wall_penalty=wall_penalty)
        for _ in range(num_envs)
    ])
    env = VecNormalize(env, norm_obs=False, norm_reward=True)
    tb_phase1 = os.path.join(trial_dir, "tensorboard_logs", f"phase1_option_{option_id}")

    # All options share the same policy architecture since obs spaces are now identical
    policy_kwargs = {
        "net_arch": dict(pi=[128], vf=[128], lstm_hidden_size=256),
        "optimizer_class": torch.optim.AdamW,
        "features_extractor_class": PairImageVecCNNFeatureExtractor,
        "features_extractor_kwargs": {"features_dim": 128},
    }

    model = RecurrentPPO(
        policy=FeedforwardMlpLSTMPolicy,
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
    High-level env: action = flat 6-dim continuous vector
      [option_logit_0, option_logit_1, option_logit_2, param_x, param_y, param_room]

    Execution:
      - option_id   = argmax(action[:3])
      - Option 0:  goal_xy   = action[3:5] scaled to world coords
      - Option 1:  room_idx  = clamp(round(action[5] * n_rooms), 0, n_rooms-1)
      - Option 2:  all params ignored; policy uses LSTM history

    Runs the selected frozen option policy until β termination or max_option_steps.
    """

    def __init__(self, env, option_paths, max_option_steps=100, obs_size=64,
                 step_penalty=0.01, **kwargs):
        super().__init__(env, **kwargs)
        self.option_models = {
            0: RecurrentPPO.load(option_paths[0], device="cpu"),
            1: RecurrentPPO.load(option_paths[1], device="cpu"),
            2: RecurrentPPO.load(option_paths[2], device="cpu"),
        }
        self.option_paths = option_paths
        self.max_option_steps = max_option_steps
        self.obs_size = obs_size
        self.step_penalty = step_penalty
        self._task_target = None
        self._last_obs = None

        # Flat 6-dim continuous action space for the HL policy
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0,  1.0,  1.0,  1.0, 1.0, 1.0], dtype=np.float32),
            shape=(6,), dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        self._task_target = np.array(base._target, dtype=np.float64)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).flatten()
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env

        # --- Decode high-level action ---
        option_id = int(np.argmax(action[:3]))
        n_rooms = len(base.rooms)

        if option_id == 0:
            # Scale param_x, param_y from [0,1] to world coords
            param_xy_norm = np.clip(action[3:5], 0.0, 1.0)
            goal_xy = base.low_bound + param_xy_norm * (base.high_bound - base.low_bound)
            goal_xy = goal_xy.astype(np.float64)
            room_idx = None
        elif option_id == 1:
            goal_xy = None
            room_idx = int(np.clip(round(float(action[5]) * n_rooms), 0, n_rooms - 1))
        else:  # option 2
            goal_xy = None
            room_idx = None

        # --- Set up the option in the wrapped env ---
        opt_env = self.env
        while opt_env is not None:
            if isinstance(opt_env, OptionRewardWrapper):
                break
            opt_env = getattr(opt_env, "env", None)

        if opt_env is not None:
            opt_env.set_option(option_id, target_room_idx=room_idx, goal_xy=goal_xy)

        # Restore true task target before option 2 runs
        if option_id == 2:
            base._target = self._task_target.copy()
            if opt_env is not None:
                opt_env._option_goal = self._task_target.copy()
        elif opt_env is not None and getattr(opt_env, "_option_goal", None) is not None:
            # Options 0/1: base env reward/heuristics use _target — keep aligned with option goal
            base._target = np.asarray(opt_env._option_goal, dtype=np.float64).copy()

        # Goal for vec augmentation: must match training (opt1 needs room center, not None)
        aug_goal = None
        if option_id == 0:
            aug_goal = goal_xy
        elif option_id == 1 and opt_env is not None and getattr(opt_env, "_option_goal", None) is not None:
            aug_goal = np.asarray(opt_env._option_goal, dtype=np.float64)

        # --- Execute option policy for up to max_option_steps ---
        model = self.option_models[option_id]
        obs = _augment_obs_for_option(
            self._last_obs[:-GOAL_VEC_DIM], option_id, aug_goal, base.low_bound, base.high_bound
        )
        lstm_states = None
        episode_starts = np.ones(1, dtype=bool)
        term, trunc = False, False
        info = {}
        prev_dist_to_task = float(np.linalg.norm(base._state - self._task_target))
        curr_dist = prev_dist_to_task
        option_steps = 0

        for _ in range(self.max_option_steps):
            act, lstm_states = model.predict(
                obs, state=lstm_states, episode_start=episode_starts, deterministic=False
            )
            obs_raw, _reward, term, trunc, info = self.env.step(act)
            option_steps += 1
            self._last_obs = obs_raw
            curr_dist = float(np.linalg.norm(base._state - self._task_target))

            obs = _augment_obs_for_option(
                obs_raw[:-GOAL_VEC_DIM], option_id, aug_goal, base.low_bound, base.high_bound
            )
            episode_starts = np.array([term or trunc], dtype=bool)

            if term or trunc:
                break
            if opt_env is not None and opt_env.is_option_done():
                break

        # Restore true task target after option finishes
        base._target = self._task_target.copy()

        success = curr_dist < base.success_threshold
        # HL reward: sparse success + distance progress + small negative per step
        hl_reward = 1.0 if success else 0.0
        hl_reward += (prev_dist_to_task - curr_dist) * 0.1
        hl_reward -= self.step_penalty * option_steps
        info["is_success"] = success
        return obs_raw, hl_reward, term, trunc, info


def train_high_level(trial_dir, option_paths, num_envs, num_timesteps, hyperparams,
                     max_option_steps=100, step_penalty=0.01):
    """
    Phase 2: Train high-level policy with frozen options.
    HL policy receives raw image obs (same as options) and outputs 6-dim continuous action.
    Uses PairImageVecCNNFeatureExtractor with a blank goal vec appended to obs
    (HL policy does not condition on a specific goal — it learns to pick options).
    """

    def _init():
        base = Nav2DRoomsEnv8RoomProcUnseen(obs_size=64)
        # OptionRewardWrapper needed so OptionExecutionEnv can call set_option/is_option_done
        wrapped = OptionRewardWrapper(base, option_id=0)
        # Augment obs so HL obs space matches option obs spaces (image + GOAL_VEC_DIM)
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
        policy=FeedforwardMlpLSTMPolicy,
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
                    help="Which option to train in Phase 1 (0, 1, or 2). If None, trains all sequentially.")
    parser.add_argument("--trial_name", default="options_baseline", type=str)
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

    trial_dir = os.path.join(args.save_dir, args.trial_name)
    os.makedirs(trial_dir, exist_ok=True)
    hyperparams = {
        "lr": args.lr,
        "batch_size": args.batch_size,
        "n_steps": args.n_steps,
        "n_epochs": args.n_epochs,
        "ent_coef": args.ent_coef,
        "verbose": args.verbose,
    }

    # if args.phase in (0, 1):
    #     opt_ids = [args.option_id] if args.option_id is not None else [0, 1, 2]
    #     for opt_id in opt_ids:
    #         train_option(
    #             opt_id, trial_dir, args.num_envs, args.num_timesteps, hyperparams,
    #             use_heuristic=not args.no_heuristic, wall_penalty=args.wall_penalty,
    #         )

    # if args.phase in (0, 1):
    #     opt_ids = [args.option_id] if args.option_id is not None else [0, 1, 2]
    #     for opt_id in opt_ids:
    #         if args.debug:
    #             train_option_debug(opt_id, trial_dir, hyperparams,
    #                 use_heuristic=not args.no_heuristic,
    #                 wall_penalty=args.wall_penalty)
    #         else:
    #             train_option(
    #                 opt_id, trial_dir, args.num_envs, args.num_timesteps, hyperparams,
    #                 use_heuristic=not args.no_heuristic, wall_penalty=args.wall_penalty,
    #             )

    if args.phase in (0, 1):
        opt_ids = [args.option_id] if args.option_id is not None else [0, 1, 2]
        for opt_id in opt_ids:
            train_option(
                opt_id, trial_dir, args.num_envs, args.num_timesteps, hyperparams,
                use_heuristic=not args.no_heuristic, wall_penalty=args.wall_penalty,
            )

    if args.phase in (0, 2):
        opt_paths = [
            os.path.join(trial_dir, "option_0.pt"),
            os.path.join(trial_dir, "option_1.pt"),
            os.path.join(trial_dir, "option_2.pt"),
        ]
        if not all(os.path.exists(p) for p in opt_paths):
            print("Phase 2 requires option_0.pt, option_1.pt, option_2.pt. Run Phase 1 first.")
            sys.exit(1)
        train_high_level(
            trial_dir, opt_paths, args.num_envs, args.num_timesteps, hyperparams,
            max_option_steps=args.max_option_steps, step_penalty=args.hl_step_penalty,
        )

    print("Done.")


if __name__ == "__main__":
    main()