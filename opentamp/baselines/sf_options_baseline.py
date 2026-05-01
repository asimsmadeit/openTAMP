"""
Options Framework baseline for Nav2D — Sample Factory version.

Phase 1: Train each LL option policy (CNN+MLP, no LSTM) with SF PPO.
Phase 2: Freeze LL options, train HL LSTM policy with SF recurrent PPO.

New mechanics vs. SB3 options_baseline.py:
  - 3D action space: [dx, dy, guess_flag]
  - Guess flag > 0.5 = commit to current position as target
  - Correct guess (+10): within success_threshold of true target + guess
  - Wrong guess (-10): guess but not near target
  - Wall hit (-5): episode terminates immediately
  - Options 0 & 1: guess is clamped to 0 (penalized if attempted)
  - Option 2: agent must reach target AND guess to succeed

Options (LL, CNN+MLP, no LSTM):
  - Option 0: go to HL-specified point in current room. No guessing.
  - Option 1: go through nearest door. No guessing.
  - Option 2: go to visible true target and guess. Spawn in target's room.
"""

from __future__ import annotations

import importlib
import math
import os
import sys
from typing import Any, Optional

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("XDG_RUNTIME_DIR", "/tmp")
if "DISPLAY" not in os.environ:
    os.environ["DISPLAY"] = ""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from gymnasium import Wrapper, spaces

# Geometry helpers from existing options baseline
from opentamp.baselines.options_baseline import (
    GOAL_VEC_DIM,
    _door_center,
    _door_goal,
    _find_door_goal,
    _find_nearest_door,
    _get_connected_rooms,
    _get_door_between_rooms,
    _room_center,
    _sample_position_in_room,
)

# Sample Factory components
from sample_factory.algo.utils.context import global_model_factory
from sample_factory.algo.utils.misc import ExperimentStatus
from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.model.actor_critic import ActorCritic, create_actor_critic
from sample_factory.train import run_rl
from sample_factory.utils.typing import Config
from sample_factory.utils.utils import str2bool

# Reuse encoder + actor-critic from samplefactory_utils
from opentamp.baselines.samplefactory_utils import (
    Nav2DSampleFactoryWrapper,
    PairImageNav2DEncoder,
    Nav2DSkipActorCriticSharedWeights,
    make_pair_image_nav2d_encoder,
    make_nav2d_skip_actor_critic_func,
    make_nav2d_core_func,
    _infer_img_side_from_obs_space,
)

# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

DEFAULT_WALL_PENALTY = 5.0
CORRECT_GUESS_BONUS = 10.0
WRONG_GUESS_PENALTY = -10.0
WALL_HIT_PENALTY = -5.0
GUESS_THRESHOLD = 0.5
HL_EPISODE_BUDGET = 300

SF_OPTION_ENV_NAME = "nav2d_option_sf_v1"
SF_HL_ENV_NAME = "nav2d_hl_sf_v1"


# ---------------------------------------------------------------------------
#  HintGuessWrapper — adds guess flag to action space
# ---------------------------------------------------------------------------

class HintGuessWrapper(Wrapper):
    """
    Adds a guess flag (3rd action dim) to a Nav2D env.

    Action: [dx, dy, guess_flag]
      - guess_flag > 0.5 = agent commits to current position as target
      - On correct guess (within success_threshold): +CORRECT_GUESS_BONUS, terminate
      - On wrong guess: +WRONG_GUESS_PENALTY, terminate
      - On wall hit: +WALL_HIT_PENALTY, terminate

    The base env reward flows through unchanged (particle exploration, distance
    shaping, etc.). Guess/wall bonuses are additive.
    """

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        orig = self.action_space
        self.action_space = spaces.Box(
            low=np.append(orig.low, 0.0).astype(np.float32),
            high=np.append(orig.high, 1.0).astype(np.float32),
            dtype=np.float32,
        )

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        move_action = action[:2]
        guess = bool(action[2] > GUESS_THRESHOLD)

        base = self.unwrapped
        prev_state = base._state.copy()

        obs, reward, terminated, truncated, info = self.env.step(move_action)

        # Wall hit detection
        action_mag = float(np.linalg.norm(move_action))
        wall_hit = action_mag > 0.05 and np.allclose(base._state, prev_state)

        if wall_hit and not terminated:
            reward += WALL_HIT_PENALTY
            terminated = True
            info["wall_hit_termination"] = True

        # Guess logic
        if guess and not terminated:
            dist = float(np.linalg.norm(base._state - base._target))
            correct = dist < base.success_threshold
            if correct:
                reward += CORRECT_GUESS_BONUS
                info["is_success"] = True
            else:
                reward += WRONG_GUESS_PENALTY
                info["is_success"] = False
            info["guess_correct"] = correct
            terminated = True

        info["guess"] = guess
        info["wall_hit"] = wall_hit
        return obs, reward, terminated, truncated, info


# ---------------------------------------------------------------------------
#  OptionRewardWrapper — per-option reward shaping + guess handling
# ---------------------------------------------------------------------------

class OptionRewardWrapper(Wrapper):
    """
    Per-option reward wrapper for 3D action space [dx, dy, guess].

    Option 0 (explore room): HL gives (x,y) in current room.
      - Goal-conditioned reward (heuristic dist improvement).
      - Guess flag clamped to 0. If agent guesses → fail.
      - Wall hit → fail.

    Option 1 (cross door): HL gives (x,y) near door.
      - Goal-conditioned reward toward door center.
      - Guess flag clamped to 0. If agent guesses → fail.
      - Wall hit → fail.

    Option 2 (go to target + guess): No HL params.
      - Base env reward flows through (distance to target, particles, etc.).
      - Success = within threshold + guess flag on.
      - Premature guess (not near target) → fail.
      - Wall hit → fail.
    """

    def __init__(self, env, option_id: int, goal_room_idx=None, goal_xy=None,
                 use_heuristic=True, **kwargs):
        super().__init__(env, **kwargs)
        self.option_id = option_id
        self.goal_room_idx = goal_room_idx
        self._goal_xy = goal_xy
        self._option_goal = None
        self.use_heuristic = use_heuristic
        self._prev_heuristic = None

    def set_option(self, option_id: int, goal_room_idx=None, goal_xy=None):
        """Called by HL execution env to configure option before running."""
        self.option_id = option_id
        self.goal_room_idx = goal_room_idx
        self._goal_xy = goal_xy
        base = self.env.unwrapped

        if option_id == 0:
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
                self._option_goal = _sample_position_in_room(base, current_room)
            base._target = self._option_goal.copy()
        elif option_id == 1 and goal_xy is not None:
            door_pt, goal_room = _find_door_goal(base, goal_xy)
            self._option_goal = door_pt
            self.goal_room_idx = goal_room
            base._target = self._option_goal.copy()
        elif option_id == 2:
            self._option_goal = np.array(base._target, dtype=np.float64)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped

        if self.option_id == 0:
            current_room = base._room_index_of_point(base._state)
            self._option_goal = _sample_position_in_room(base, current_room)
            base._target = self._option_goal.copy()
            self.goal_room_idx = None

        elif self.option_id == 1:
            current_room = base._room_index_of_point(base._state)
            connected = _get_connected_rooms(base, current_room)
            if connected:
                other = connected[np.random.randint(len(connected))]
                door_idx = _get_door_between_rooms(base, current_room, other)
                if door_idx is not None:
                    self._option_goal, self.goal_room_idx = _door_goal(base, door_idx)
                else:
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
        """Rescale LL movement from [-1,1]² to room-sized displacement."""
        base = self.env.unwrapped
        room = base._room_containing_point(base._state)
        if room is None:
            return action
        (x_lo, y_lo), (x_hi, y_hi) = room
        action = np.asarray(action, dtype=np.float32).copy()
        step_scale = 0.15
        action[0] *= (x_hi - x_lo) * step_scale
        action[1] *= (y_hi - y_lo) * step_scale
        return action

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).copy()
        base = self.env.unwrapped

        if self.option_id in (0, 1):
            # Options 0 & 1: clamp guess to 0 — these are navigation-only
            action[2] = 0.0

        # Rescale movement dims
        action[:2] = self._rescale_action(action[:2])

        obs, base_reward, terminated, truncated, info = self.env.step(action)

        if self.option_id == 2:
            # Option 2: use base env reward (includes distance to target, particles, guess bonus)
            ll_reward = base_reward
        else:
            # Options 0 & 1: goal-conditioned reward
            curr_heuristic = base._heuristic_dist_to_target(base._state, self._option_goal)
            ll_reward = (self._prev_heuristic - curr_heuristic)
            ll_reward -= 2.0 / base.max_steps  # time pressure
            self._prev_heuristic = curr_heuristic

        # β termination for options 0 & 1
        if not terminated:
            option_done = self.is_option_done()
            if option_done:
                ll_reward += 10.0
                terminated = True

        info["base_reward"] = float(base_reward)
        info["option_reward"] = float(ll_reward)
        return obs, ll_reward, terminated, truncated, info

    def is_option_done(self):
        """β termination (options 0 & 1 only — option 2 terminates via guess)."""
        base = self.env.unwrapped
        if self.option_id == 1:
            return (self.goal_room_idx is not None
                    and base._room_index_of_point(base._state) == self.goal_room_idx)
        if self.option_id == 0:
            return float(np.linalg.norm(base._state - self._option_goal)) < base.success_threshold
        # Option 2: no β — terminates via guess or episode timeout
        return False


# ---------------------------------------------------------------------------
#  OptionGoalAugmentationWrapper
# ---------------------------------------------------------------------------

class OptionGoalAugmentationWrapper(Wrapper):
    """
    Appends goal vec (GOAL_VEC_DIM) to obs. Options 0 & 1 get normalized goal;
    option 2 gets zeros (relies on visual target in pixels).
    """

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        base = self.env.unwrapped
        lo, hi = base.low_bound, base.high_bound
        self._scale = np.maximum(hi - lo, 1e-6)
        self._offset = lo
        orig = self.observation_space
        self.observation_space = spaces.Box(
            low=np.concatenate([orig.low, np.zeros(GOAL_VEC_DIM, dtype=np.float32)]),
            high=np.concatenate([orig.high, np.ones(GOAL_VEC_DIM, dtype=np.float32)]),
            dtype=np.float32,
        )

    def _goal_vec(self):
        env = self.env
        while env is not None:
            if isinstance(env, OptionRewardWrapper):
                break
            env = getattr(env, "env", None)
        if env is None or env.option_id == 2:
            return np.zeros(GOAL_VEC_DIM, dtype=np.float32)
        goal = getattr(env, "_option_goal", None)
        if goal is None:
            return np.zeros(GOAL_VEC_DIM, dtype=np.float32)
        norm = (np.asarray(goal) - self._offset) / self._scale
        vec = np.zeros(GOAL_VEC_DIM, dtype=np.float32)
        vec[:2] = norm.astype(np.float32)
        return vec

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return np.concatenate([np.asarray(obs, dtype=np.float32), self._goal_vec()]), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return np.concatenate([np.asarray(obs, dtype=np.float32), self._goal_vec()]), reward, terminated, truncated, info


# ---------------------------------------------------------------------------
#  SF env factories
# ---------------------------------------------------------------------------

def _make_base_env(cfg):
    """Create the base Nav2D env from cfg.nav2d_env_class."""
    cls_path = str(getattr(cfg, "nav2d_env_class",
                           "opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6RoomProcUnseenWallAvoid"))
    mod_name, class_name = cls_path.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    env_cls = getattr(mod, class_name)
    obs_size = int(getattr(cfg, "nav2d_obs_size", 128))
    return env_cls(obs_size=obs_size)


def make_option_sf_env(full_env_name, cfg=None, env_config=None, render_mode=None):
    """SF env factory for Phase 1 LL option training."""
    del full_env_name, render_mode
    option_id = int(getattr(cfg, "option_id", 0))
    base = _make_base_env(cfg)
    env = HintGuessWrapper(base)
    env = OptionRewardWrapper(env, option_id=option_id)
    env = OptionGoalAugmentationWrapper(env)
    return Nav2DSampleFactoryWrapper(env, cfg=cfg, env_config=env_config)


# ---------------------------------------------------------------------------
#  HL execution env — runs frozen LL option policies
# ---------------------------------------------------------------------------

class OptionExecutionEnv(Wrapper):
    """
    HL env for Phase 2. Action = [option_logit, param_x, param_y] (3D continuous).

    Each HL step:
      1. Decode option_id + params
      2. Run frozen LL option policy for up to max_option_steps
      3. Return accumulated base_reward to HL

    Episode terminates when: guess happens, wall hit, or LL budget exhausted.
    """

    def __init__(self, env, option_model_dirs, max_option_steps=100,
                 step_penalty=0.01, cfg=None, **kwargs):
        super().__init__(env, **kwargs)
        self.option_models = {}
        self.max_option_steps = max_option_steps
        self.step_penalty = step_penalty
        self._task_target = None
        self._last_obs = None
        self._total_ll_steps = 0
        self._cfg = cfg

        # Per-option obs normalization params (populated by _load_frozen_model)
        self._obs_scale = {}
        self._obs_subtract_mean = {}
        self._normalize_input = {}
        self._obs_normalizer = {}

        # Load frozen LL models from SF checkpoints
        for opt_id, model_dir in option_model_dirs.items():
            if model_dir is not None:
                self.option_models[opt_id] = self._load_frozen_model(model_dir, opt_id)

        # HL action space: [option_id(0-2), param_x(-1..1), param_y(-1..1)]
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([2.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _load_frozen_model(self, model_dir, opt_id):
        """Load SF checkpoint as a frozen nn.Module for inference.

        Also loads obs normalization params (obs_scale, obs_subtract_mean, and
        running stats if normalize_input was True) so inference matches training.
        """
        from sample_factory.utils.attr_dict import AttrDict
        import glob as _glob
        import json

        # Find the latest checkpoint
        ckpts = sorted(_glob.glob(os.path.join(model_dir, "checkpoint_p*.pth")))
        if not ckpts:
            raise FileNotFoundError(f"No SF checkpoint found in {model_dir}")
        ckpt_path = ckpts[-1]

        # Load config
        cfg_path = os.path.join(model_dir, "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                saved_cfg = AttrDict(json.load(f))
        else:
            saved_cfg = self._cfg

        # Create model and load weights
        obs_space = self.env.observation_space
        act_space = self.env.action_space
        model = create_actor_critic(saved_cfg, obs_space, act_space)
        state_dict = torch.load(ckpt_path, map_location="cpu")
        if "model" in state_dict:
            state_dict = state_dict["model"]
        model.load_state_dict(state_dict)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        # Store normalization params from training config
        self._obs_scale[opt_id] = float(getattr(saved_cfg, "obs_scale", 1.0))
        self._obs_subtract_mean[opt_id] = float(getattr(saved_cfg, "obs_subtract_mean", 0.0))
        self._normalize_input[opt_id] = bool(getattr(saved_cfg, "normalize_input", False))

        if self._normalize_input[opt_id]:
            # Load running obs normalizer state if it exists in checkpoint
            norm_path = os.path.join(model_dir, "obs_normalizer.pth")
            if os.path.exists(norm_path):
                self._obs_normalizer[opt_id] = torch.load(norm_path, map_location="cpu")
            else:
                print(f"WARNING: option {opt_id} trained with normalize_input=True "
                      f"but no obs_normalizer.pth found in {model_dir}. "
                      f"Obs normalization will be approximate.")

        return model

    def _normalize_obs(self, obs_t, option_id):
        """Apply the same obs normalization that SF used during LL training."""
        mean = self._obs_subtract_mean.get(option_id, 0.0)
        scale = self._obs_scale.get(option_id, 1.0)
        obs_t = (obs_t - mean) / max(scale, 1e-8)

        if self._normalize_input.get(option_id, False):
            normalizer = self._obs_normalizer.get(option_id)
            if normalizer is not None:
                # Apply running mean/std from training
                running_mean = normalizer["running_mean"].to(obs_t.device)
                running_var = normalizer["running_var"].to(obs_t.device)
                obs_t = (obs_t - running_mean) / torch.sqrt(running_var + 1e-8)

        return obs_t

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped
        self._task_target = np.array(base._target, dtype=np.float64)
        self._last_obs = obs
        self._total_ll_steps = 0
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).flatten()
        base = self.env.unwrapped

        # Decode HL action
        option_id = int(np.clip(np.round(action[0]), 0, 2))

        if option_id in (0, 1):
            param_xy = np.clip(action[1:3], -1.0, 1.0)
            map_extent = (base.high_bound - base.low_bound) / 2.0
            goal_xy = base._state + param_xy * map_extent
            goal_xy = np.clip(goal_xy, base.low_bound, base.high_bound).astype(np.float64)
        else:
            goal_xy = None

        # Configure the option wrapper
        opt_env = self.env
        while opt_env is not None:
            if isinstance(opt_env, OptionRewardWrapper):
                break
            opt_env = getattr(opt_env, "env", None)

        if opt_env is not None:
            opt_env.set_option(option_id, goal_xy=goal_xy)

        # Restore true task target for option 2
        if option_id == 2:
            base._target = self._task_target.copy()
            if opt_env is not None:
                opt_env._option_goal = self._task_target.copy()
        elif opt_env is not None and getattr(opt_env, "_option_goal", None) is not None:
            base._target = np.asarray(opt_env._option_goal, dtype=np.float64).copy()

        # Execute frozen LL policy
        model = self.option_models.get(option_id)
        obs = self._last_obs
        term, trunc = False, False
        info = {}
        option_steps = 0
        accumulated_base_reward = 0.0

        steps_remaining = HL_EPISODE_BUDGET - self._total_ll_steps
        max_steps = min(self.max_option_steps, steps_remaining)

        rnn_states = torch.zeros(1, 1, model.core.get_out_size() * 2) if model is not None else None

        for _ in range(max_steps):
            if model is None:
                break

            with torch.no_grad():
                obs_t = torch.from_numpy(obs).float().unsqueeze(0)
                # Apply same normalization that was used during LL training
                obs_t = self._normalize_obs(obs_t, option_id)
                obs_dict = {"obs": obs_t}
                result = model(obs_dict, rnn_states, values_only=False)
                act = result["actions"].squeeze(0).cpu().numpy()

            obs_raw, _ll_reward, term, trunc, info = self.env.step(act)
            option_steps += 1
            self._last_obs = obs_raw
            obs = obs_raw
            accumulated_base_reward += info.get("base_reward", 0.0)

            if term or trunc:
                break
            if opt_env is not None and opt_env.is_option_done():
                break

        self._total_ll_steps += option_steps

        # Restore true task target
        base._target = self._task_target.copy()

        if self._total_ll_steps >= HL_EPISODE_BUDGET and not term:
            trunc = True

        hl_reward = accumulated_base_reward
        hl_reward -= self.step_penalty * option_steps
        info["is_success"] = info.get("is_success", False)
        return self._last_obs, hl_reward, term, trunc, info


def make_hl_sf_env(full_env_name, cfg=None, env_config=None, render_mode=None):
    """SF env factory for Phase 2 HL training."""
    del full_env_name, render_mode
    base = _make_base_env(cfg)
    env = HintGuessWrapper(base)
    env = OptionRewardWrapper(env, option_id=0)
    env = OptionGoalAugmentationWrapper(env)

    option_model_dirs = {}
    for opt_id in range(3):
        key = f"option_{opt_id}_model_dir"
        d = getattr(cfg, key, None)
        if d:
            option_model_dirs[opt_id] = d

    env = OptionExecutionEnv(
        env, option_model_dirs,
        max_option_steps=int(getattr(cfg, "max_option_steps", 100)),
        step_penalty=float(getattr(cfg, "hl_step_penalty", 0.01)),
        cfg=cfg,
    )
    return Nav2DSampleFactoryWrapper(env, cfg=cfg, env_config=env_config)


# ---------------------------------------------------------------------------
#  SF registration + arg parsing
# ---------------------------------------------------------------------------

def register_sf_option_components():
    register_env(SF_OPTION_ENV_NAME, make_option_sf_env)
    register_env(SF_HL_ENV_NAME, make_hl_sf_env)
    mf = global_model_factory()
    mf.register_encoder_factory(make_pair_image_nav2d_encoder)
    mf.register_model_core_factory(make_nav2d_core_func)
    mf.register_actor_critic_factory(make_nav2d_skip_actor_critic_func)


def add_sf_option_args(_env, parser, evaluation=False):
    del evaluation
    p = parser
    p.add_argument("--nav2d_env_class", type=str,
                   default="opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6RoomProcUnseenWallAvoid")
    p.add_argument("--nav2d_obs_size", type=int, default=128)
    p.add_argument("--nav2d_cnn_latent_dim", type=int, default=256)
    p.add_argument("--nav2d_use_spatial_softmax", default=False, type=str2bool)
    p.add_argument("--nav2d_lstm_tl_dropout_p", type=float, default=0.0)
    p.add_argument("--nav2d_tail_vec_dim", type=int, default=GOAL_VEC_DIM,
                   help="Tail vec dims after images (goal vec for options).")
    p.add_argument("--nav2d_post_lstm_hidden_dim", type=int, default=-1)
    p.add_argument("--nav2d_post_lstm_out_dim", type=int, default=-1)
    # Option-specific
    p.add_argument("--option_id", type=int, default=0, choices=[0, 1, 2],
                   help="Which LL option to train (Phase 1).")
    p.add_argument("--max_option_steps", type=int, default=100)
    p.add_argument("--hl_step_penalty", type=float, default=0.01)
    # Frozen LL model dirs for HL training
    p.add_argument("--option_0_model_dir", type=str, default=None)
    p.add_argument("--option_1_model_dir", type=str, default=None)
    p.add_argument("--option_2_model_dir", type=str, default=None)


def override_option_defaults(_env, parser):
    del _env
    parser.set_defaults(
        algo="PPO",
        use_rnn=False,  # LL options are feedforward
        async_rl=False,
        batched_sampling=False,
        num_workers=32,
        num_envs_per_worker=2,
        worker_num_splits=2,
        rollout=128,
        batch_size=256,
        num_batches_per_epoch=32,
        num_epochs=1,
        gamma=0.99,
        ppo_clip_ratio=0.2,
        learning_rate=3e-4,
        exploration_loss_coeff=0.05,
        max_grad_norm=0.5,
        normalize_input=False,
        obs_scale=255.0,
        obs_subtract_mean=0.0,
        train_for_env_steps=5_000_000,
        save_every_sec=120,
        restart_behavior="overwrite",
    )


def parse_sf_option_args(argv=None, evaluation=False):
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)

    # Determine which env to register based on --phase
    # Default to option env
    phase = 1
    for i, a in enumerate(argv):
        if a == "--phase" and i + 1 < len(argv):
            phase = int(argv[i + 1])
        elif a.startswith("--phase="):
            phase = int(a.split("=", 1)[1])

    env_name = SF_HL_ENV_NAME if phase == 2 else SF_OPTION_ENV_NAME
    if not any(a == "--env" or a.startswith("--env=") for a in argv):
        argv = ["--env", env_name, *argv]

    parser, partial_cfg = parse_sf_args(argv=argv, evaluation=evaluation)
    add_sf_option_args(partial_cfg.env, parser, evaluation=evaluation)
    override_option_defaults(partial_cfg.env, parser)

    # Phase 2: HL needs LSTM
    if phase == 2:
        parser.set_defaults(
            use_rnn=True,
            rnn_size=512,
            rnn_num_layers=1,
            recurrence=128,
        )

    parser.add_argument("--phase", type=int, default=1, choices=[1, 2],
                        help="1=LL option training, 2=HL training")
    return parse_full_cfg(parser, argv)


# ---------------------------------------------------------------------------
#  Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    register_sf_option_components()
    cfg = parse_sf_option_args()
    status = run_rl(cfg)
    return 0 if status == ExperimentStatus.SUCCESS else 1


if __name__ == "__main__":
    sys.exit(main())
