"""
Logical Options Framework baseline for Nav2D.
Single env (Nav2DRoomsEnv8RoomProcUnseen), different reward functions per option.
Phase 1: Train each option policy with option-specific reward.
Phase 2: Freeze options, train high-level RPPO that selects (option_id, param).

Options (from nav_2d_acts.json):
  - Option 0 (navigate_to_target): RobotAtTarget - reward = -dist(robot, target)
  - Option 1 (navigate_to_other_room): RobotInRoom + RobotAtVantage - reward = -dist to room center, sparse when in room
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
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from sb3_contrib import RecurrentPPO

from opentamp.envs.nav_2d_rooms_env import Nav2DRoomsEnv8RoomProcUnseen
from opentamp.baselines.custom_models import (
    PairImageFusionCNNFeatureExtractor,
    PairImageVecCNNFeatureExtractor,
    FeedforwardMlpLSTMPolicy,
)

GOAL_VEC_DIM = 13  # Option 1 augments obs with [goal_x, goal_y, 0...]; PairImageVecCNN expects this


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
    - Option 0: goal = target position. Reward = -dist(robot, target). β = dist < threshold.
    - Option 1: goal = center of another (connected) room. Reward = -dist to center, +1 when in room. β = robot in target room.

    Geometry & safety:
    - use_heuristic: use _heuristic_dist_to_target (Dijkstra via doors) instead of Euclidean.
      Accounts for room geometry—rewards progress along feasible paths, not "through walls."
    - wall_penalty: penalty when a move is blocked (wall/room boundary). Encourages safe navigation.
    """

    def __init__(self, env, option_id: int, target_room_idx=None, use_heuristic=True, wall_penalty=0.5, **kwargs):
        super().__init__(env, **kwargs)
        self.option_id = option_id
        self.target_room_idx = target_room_idx  # for option 1
        self._option_goal = None  # current goal (target pos or room center)
        self.use_heuristic = use_heuristic
        self.wall_penalty = wall_penalty
        self._prev_heuristic = None  # for shaping: prev - curr

    def set_option(self, option_id: int, target_room_idx=None):
        self.option_id = option_id
        self.target_room_idx = target_room_idx
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        if option_id == 0:
            self._option_goal = np.array(base._target, dtype=np.float64)
        elif option_id == 1 and target_room_idx is not None:
            if target_room_idx < len(base.rooms):
                room = base.rooms[target_room_idx]
                cx, cy = _room_center(room)
                self._option_goal = np.array([cx, cy], dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env

        if self.option_id == 0:
            self._option_goal = np.array(base._target, dtype=np.float64)
            self.target_room_idx = None
        elif self.option_id == 1:
            current_room = base._room_index_of_point(base._state)
            connected = _get_connected_rooms(base, current_room)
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
            else:
                self._option_goal = base._target.copy()
                self.target_room_idx = base._room_index_of_point(base._state)
        self._prev_heuristic = base._heuristic_dist_to_target(base._state, self._option_goal)
        return obs, info

    def step(self, action):
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        prev_state = base._state.copy()

        obs, reward, terminated, truncated, info = self.env.step(action)

        # Wall/safety penalty: move was blocked (wall or boundary)
        action_mag = float(np.linalg.norm(np.asarray(action)[:2]))
        blocked = action_mag > 0.05 and np.allclose(base._state, prev_state)
        wall_pen = -self.wall_penalty if blocked else 0.0

        curr_heuristic = base._heuristic_dist_to_target(base._state, self._option_goal)
        curr_eucl = float(np.linalg.norm(base._state - self._option_goal))

        if self.option_id == 0:
            if self.use_heuristic:
                reward = (self._prev_heuristic - curr_heuristic) + wall_pen
            else:
                reward = -curr_eucl + wall_pen
            if curr_eucl < base.success_threshold:
                reward += 1.0
        elif self.option_id == 1:
            if self.target_room_idx is not None:
                in_target = base._room_index_of_point(base._state) == self.target_room_idx
            else:
                targ_room = base._room_containing_point(self._option_goal)
                in_target = targ_room is not None and base._room_containing_point(base._state) == targ_room
            if self.use_heuristic:
                reward = (self._prev_heuristic - curr_heuristic) + wall_pen
            else:
                reward = -curr_eucl + wall_pen
            if in_target:
                reward += 1.0

        self._prev_heuristic = curr_heuristic
        info["option_reward"] = reward
        info["wall_hit"] = blocked
        return obs, reward, terminated, truncated, info

    def is_option_done(self):
        """β termination: true when option subgoal achieved."""
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        if self.option_id == 0:
            return float(np.linalg.norm(base._state - self._option_goal)) < base.success_threshold
        elif self.option_id == 1:
            if self.target_room_idx is not None:
                return base._room_index_of_point(base._state) == self.target_room_idx
            targ_room = base._room_containing_point(self._option_goal)
            return targ_room is not None and base._room_containing_point(base._state) == targ_room
        return False


class OptionGoalAugmentationWrapper(Wrapper):
    """
    For option 1 only: appends target room center (goal_x, goal_y) to obs so the policy
    knows which room to navigate to. Pads to GOAL_VEC_DIM for PairImageVecCNNFeatureExtractor.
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
        self.observation_space = spaces.Box(low=new_low, high=new_high, shape=(orig.shape[0] + GOAL_VEC_DIM,), dtype=np.float32)

    def _goal_vec(self):
        goal = getattr(self.env, "_option_goal", None)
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


def make_option_env(option_id: int, target_room_idx=None, obs_size=64, use_heuristic=True, wall_penalty=0.5, **kwargs):
    """Factory for OptionRewardWrapper around Nav2DRoomsEnv8RoomProcUnseen. Option 1 adds goal augmentation."""

    def _init():
        base = Nav2DRoomsEnv8RoomProcUnseen(obs_size=obs_size, img_size=obs_size, **kwargs)
        env = OptionRewardWrapper(
            base, option_id=option_id, target_room_idx=target_room_idx,
            use_heuristic=use_heuristic, wall_penalty=wall_penalty,
        )
        if option_id == 1:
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


def train_option(option_id, trial_dir, num_envs, num_timesteps, hyperparams, use_heuristic=True, wall_penalty=0.5):
    """Phase 1: Train option policy with option-specific reward. Option 1 uses goal-augmented obs."""
    env = SubprocVecEnv([
        make_option_env(option_id, obs_size=64, use_heuristic=use_heuristic, wall_penalty=wall_penalty)
        for _ in range(num_envs)
    ])
    env = VecNormalize(env, norm_obs=False, norm_reward=True)

    if option_id == 0:
        policy_kwargs = {
            "net_arch": dict(pi=[128], vf=[128], lstm_hidden_size=256),
            "optimizer_class": torch.optim.AdamW,
            "features_extractor_class": PairImageFusionCNNFeatureExtractor,
            "features_extractor_kwargs": {"features_dim": 128, "img_dim": 64},
        }
    else:
        policy_kwargs = {
            "net_arch": dict(pi=[128], vf=[128], lstm_hidden_size=256),
            "optimizer_class": torch.optim.AdamW,
            "features_extractor_class": PairImageVecCNNFeatureExtractor,
            "features_extractor_kwargs": {"features_dim": 128},
        }

    model = RecurrentPPO(
        policy=FeedforwardMlpLSTMPolicy,
        env=env,
        gamma=0.99,  # options terminate in ~50–100 steps; no need for 1000-step horizon
        verbose=hyperparams.get("verbose", 2),
        batch_size=hyperparams.get("batch_size", 2048),
        learning_rate=warmup_linear_schedule(hyperparams.get("lr", 3e-4), warmup_fraction=0.10),
        ent_coef=hyperparams.get("ent_coef", 0.05),
        policy_kwargs=policy_kwargs,
        n_epochs=hyperparams.get("n_epochs", 4),
        n_steps=hyperparams.get("n_steps", 128),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    print(f"Phase 1: Training option {option_id} for {num_timesteps} steps")
    model.learn(total_timesteps=num_timesteps)
    save_path = os.path.join(trial_dir, f"option_{option_id}.pt")
    model.save(save_path)
    env.save(os.path.join(trial_dir, f"option_{option_id}_env.pkl"))
    env.close()
    return save_path


def _augment_obs_for_option1(obs, goal_xy, low_bound, high_bound):
    """Append goal vec to obs for option 1 policy (expects PairImageVecCNN format)."""
    scale = np.maximum(high_bound - low_bound, 1e-6)
    norm = (np.asarray(goal_xy) - low_bound) / scale
    vec = np.zeros(GOAL_VEC_DIM, dtype=np.float32)
    vec[:2] = norm.astype(np.float32)
    return np.concatenate([np.asarray(obs, dtype=np.float32), vec])


class OptionExecutionEnv(Wrapper):
    """
    High-level env: action = (option_id, param). Runs frozen option policy until β or max steps.
    Loads option models from paths inside __init__ so SubprocVecEnv fork works (no GPU tensors across processes).
    """

    MAX_ROOMS = 12

    def __init__(self, env, option_paths, max_option_steps=100, obs_size=64, step_penalty=0.01, **kwargs):
        super().__init__(env, **kwargs)
        self.option_models = {
            0: RecurrentPPO.load(option_paths[0], device="cpu"),
            1: RecurrentPPO.load(option_paths[1], device="cpu"),
        }
        self.option_paths = option_paths
        self.max_option_steps = max_option_steps
        self.obs_size = obs_size
        self.step_penalty = step_penalty
        self._task_target = None
        self._last_obs = None
        self.action_space = spaces.MultiDiscrete([2, self.MAX_ROOMS])

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        self._task_target = np.array(base._target, dtype=np.float64)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        action = np.asarray(action).flatten()
        option_id = int(action[0]) % 2
        param = int(action[1]) if len(action) > 1 else 0
        base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        opt_env = self.env

        if hasattr(opt_env, "set_option"):
            opt_env.set_option(option_id, param if option_id == 1 else None)
        if option_id == 0:
            base._target = self._task_target.copy()
        elif option_id == 1:
            room_idx = min(param, len(base.rooms) - 1) if base.rooms else 0
            if room_idx >= 0:
                room = base.rooms[room_idx]
                cx, cy = _room_center(room)
                base._target = np.array([cx, cy], dtype=np.float64)
                if hasattr(opt_env, "target_room_idx"):
                    opt_env.target_room_idx = room_idx

        model = self.option_models[option_id]
        obs = self._last_obs
        if option_id == 1:
            obs = _augment_obs_for_option1(obs, base._target, base.low_bound, base.high_bound)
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
            obs_raw, reward, term, trunc, info = self.env.step(act)
            option_steps += 1
            self._last_obs = obs_raw
            curr_dist = float(np.linalg.norm(base._state - self._task_target))
            obs = obs_raw
            if option_id == 1:
                obs = _augment_obs_for_option1(obs, base._target, base.low_bound, base.high_bound)
            episode_starts = np.array([term or trunc], dtype=bool)

            if term or trunc:
                break
            if hasattr(opt_env, "is_option_done") and opt_env.is_option_done():
                break

        base._target = self._task_target.copy()
        success = curr_dist < base.success_threshold
        # Shaped HL reward: sparse success + distance progress + small negative per step
        hl_reward = 1.0 if success else 0.0
        hl_reward += (prev_dist_to_task - curr_dist) * 0.1  # distance shaping
        hl_reward -= self.step_penalty * option_steps  # efficiency
        info["is_success"] = success
        return obs_raw, hl_reward, term, trunc, info


def train_high_level(trial_dir, option_paths, num_envs, num_timesteps, hyperparams, max_option_steps=100, step_penalty=0.01):
    """Phase 2: Train high-level policy with frozen options. Load options inside each subprocess."""

    def _init():
        base = Nav2DRoomsEnv8RoomProcUnseen(obs_size=64, img_size=64)
        wrapped = OptionRewardWrapper(base, option_id=0)
        wrapped = OptionExecutionEnv(
            wrapped, option_paths=option_paths, max_option_steps=max_option_steps, step_penalty=step_penalty
        )
        return Monitor(wrapped)

    env = SubprocVecEnv([_init for _ in range(num_envs)])
    env = VecNormalize(env, norm_obs=False, norm_reward=True)  # Fresh normalizer; HL reward scale differs from Phase 1

    policy_kwargs = {
        "net_arch": dict(pi=[128], vf=[128], lstm_hidden_size=256),
        "optimizer_class": torch.optim.AdamW,
        "features_extractor_class": PairImageFusionCNNFeatureExtractor,
        "features_extractor_kwargs": {"features_dim": 128, "img_dim": 64},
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
    )

    print(f"Phase 2: Training high-level policy for {num_timesteps} steps")
    model.learn(total_timesteps=num_timesteps)
    model.save(os.path.join(trial_dir, "high_level.pt"))
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial_name", default="options_baseline", type=str)
    parser.add_argument("--save_dir", default="saved_baselines", type=str)
    parser.add_argument("--phase", type=int, choices=[1, 2, 0], default=0,
                        help="1=options only, 2=high-level only (requires Phase 1), 0=both")
    parser.add_argument("--num_envs", default=32, type=int)
    parser.add_argument("--num_timesteps", default=500_000, type=int, help="Per phase (or per option in Phase 1)")
    parser.add_argument("--max_option_steps", default=100, type=int)
    parser.add_argument("--hl_step_penalty", default=0.01, type=float, help="Small negative per HL step for efficiency")
    parser.add_argument("--lr", default=3e-4, type=float)
    parser.add_argument("--batch_size", default=2048, type=int)
    parser.add_argument("--n_steps", default=128, type=int)
    parser.add_argument("--n_epochs", default=4, type=int)
    parser.add_argument("--ent_coef", default=0.05, type=float)
    parser.add_argument("--verbose", default=2, type=int)
    parser.add_argument("--no_heuristic", action="store_true", help="Use Euclidean distance instead of geometry-aware heuristic")
    parser.add_argument("--wall_penalty", default=0.5, type=float, help="Penalty when move blocked by wall/boundary (0=off)")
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

    if args.phase in (0, 1):
        for opt_id in [0, 1]:
            train_option(
                opt_id, trial_dir, args.num_envs, args.num_timesteps, hyperparams,
                use_heuristic=not args.no_heuristic, wall_penalty=args.wall_penalty,
            )

    if args.phase in (0, 2):
        opt_paths = [
            os.path.join(trial_dir, "option_0.pt"),
            os.path.join(trial_dir, "option_1.pt"),
        ]
        if not all(os.path.exists(p) for p in opt_paths):
            print("Phase 2 requires option_0.pt and option_1.pt. Run Phase 1 first.")
            sys.exit(1)
        train_high_level(
            trial_dir, opt_paths, args.num_envs, args.num_timesteps, hyperparams,
            max_option_steps=args.max_option_steps, step_penalty=args.hl_step_penalty,
        )

    print("Done.")


if __name__ == "__main__":
    main()
