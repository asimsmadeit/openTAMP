"""
Logical Options Framework baseline for Nav2D — Sample Factory version.

Phase 1: Train each LL option policy (CNN+MLP, no LSTM) with SF PPO.
Phase 2: Freeze LL options, train HL LSTM policy with SF recurrent PPO.

Key design decisions:
  - The base env (Nav2DRoomsEnv*) already has a 3D action space [dx, dy, commit]
    and handles the hint / colored-goal / commit semantics. No HintGuessWrapper.
  - Option wrappers do NOT mutate base._target or base._true_visible_target.
    Rewards are computed locally from self._option_goal.
  - Option 0: navigate to HL-given (x,y) in current room. Fail on commit.
  - Option 1: navigate to nearest adjacent-room door given HL-given (x,y).
    Only doors connected to the agent's current room are eligible.
    Fail on commit. β = any room change.
  - Option 2: navigate to _true_visible_target and commit. No HL params.
    Trained against Nav2DRoomsEnv3To6RoomProcUnseenWallAvoidNoSearch.
    Phase 1 only: agent teleported to same room as visible target at reset.
  - HL action: Discrete(3) option index + Box(2) continuous params.
    Implemented as a flat 3-dim Box for SF compatibility; the HL policy
    internally uses a categorical head for dim 0.

Frozen LL loading (SF-specific):
  - SF saves checkpoints as checkpoint_p*.pth containing model state dict.
  - We reconstruct the actor-critic with create_actor_critic using the saved
    cfg, load state dict, set eval + no_grad.
  - LL options use use_rnn=False so the core is feedforward. We pass a zeros
    RNN state of the right shape (SF still expects it in the call signature).
  - Obs normalization: SF's running normalizer is part of the actor-critic
    module and is included in the state dict — no separate file needed.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import glob
from typing import Optional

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

from sample_factory.algo.utils.context import global_model_factory
from sample_factory.algo.utils.misc import ExperimentStatus
from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
from sample_factory.envs.env_utils import register_env
from sample_factory.model.actor_critic import ActorCritic, create_actor_critic
from sample_factory.train import run_rl
from sample_factory.utils.typing import Config
from sample_factory.utils.utils import str2bool

from opentamp.baselines.samplefactory_utils import (
    Nav2DSampleFactoryWrapper,
    PairImageNav2DEncoder,
    Nav2DSkipActorCriticSharedWeights,
    make_pair_image_nav2d_encoder,
    make_nav2d_skip_actor_critic_func,
    make_nav2d_core_func,
    _infer_img_side_from_obs_space,
)

from opentamp.envs.nav_2d_rooms_env import (
    Nav2DRoomsEnv3To6RoomProcUnseenWallAvoid,
    Nav2DRoomsEnv3To6RoomProcUnseenWallAvoidNoSearch,
    _rect_contains_point,
)


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

GOAL_VEC_DIM = 13
HL_EPISODE_BUDGET = 300
COMMIT_FAIL_PENALTY = -10.0
OPTION_SUCCESS_BONUS = 10.0
TIME_PRESSURE_COEF = 2.0

SF_OPTION_ENV_NAME = "nav2d_option_sf_v1"
SF_HL_ENV_NAME = "nav2d_hl_sf_v1"


# ---------------------------------------------------------------------------
#  Geometry helpers
# ---------------------------------------------------------------------------

def _room_index_of_point_safe(base, p):
    """Room index containing p, or None."""
    p = np.asarray(p, dtype=np.float64).flatten()[:2]
    for ri, room in enumerate(base.rooms):
        if _rect_contains_point(room, p):
            return ri
    return None


def _sample_position_in_room(base, room_idx):
    """Random position inside room_idx (uses env RNG for reproducibility)."""
    (x_lo, y_lo), (x_hi, y_hi) = base.rooms[room_idx]
    margin = base.robot_radius + 0.1
    rng = base.np_random
    x = float(rng.uniform(x_lo + margin, x_hi - margin))
    y = float(rng.uniform(y_lo + margin, y_hi - margin))
    return np.array([x, y], dtype=np.float64)


def _sample_other_room_point(base, current_room_idx):
    """Random point in some room other than current_room_idx."""
    if len(base.rooms) <= 1:
        return None
    other_idxs = [i for i in range(len(base.rooms)) if i != current_room_idx]
    rng = base.np_random
    other = int(other_idxs[rng.integers(0, len(other_idxs))])
    return _sample_position_in_room(base, other)


def _door_center(door):
    return np.array(
        [(door[0][0] + door[1][0]) / 2.0, (door[0][1] + door[1][1]) / 2.0],
        dtype=np.float64,
    )


def _option1_passage_point(base, target_xy):
    """
    Door center closest to target_xy, restricted to doors adjacent to the
    agent's current room. Only reachable doors are eligible — the HL just
    needs to point roughly in the right direction.
    Returns None if no adjacent doors exist.
    """
    if not base.doors:
        return None
    target_xy = np.asarray(target_xy, dtype=np.float64).flatten()[:2]
    current_room = _room_index_of_point_safe(base, base._state)

    if current_room is None:
        # Agent in a doorway — consider all doors.
        eligible = list(range(len(base.doors)))
    else:
        eligible = [
            di for di, (ra, rb) in enumerate(base.door_connections)
            if ra == current_room or rb == current_room
        ]

    if not eligible:
        return None

    best_dist = float("inf")
    best_center = None
    for di in eligible:
        c = _door_center(base.doors[di])
        d = float(np.linalg.norm(target_xy - c))
        if d < best_dist:
            best_dist = d
            best_center = c
    return best_center


# ---------------------------------------------------------------------------
#  OptionRewardWrapper
# ---------------------------------------------------------------------------

class OptionRewardWrapper(Wrapper):
    """
    Per-option reward shaping on top of the base env.

    Does NOT mutate base._target or base._true_visible_target.
    All option-local state lives on the wrapper.

    Option 0: distance progress to in-room goal. Commit → fail.
    Option 1: distance progress to nearest adjacent door. Commit → fail.
              β = any room change from start room.
    Option 2: pass base_reward through. Commit handled by env.
              At Phase 1 reset: teleport agent to visible target's room.
    """

    def __init__(self, env, option_id: int, **kwargs):
        super().__init__(env, **kwargs)
        self.option_id = option_id
        self._option_goal: Optional[np.ndarray] = None
        self._start_room_idx: Optional[int] = None
        self._prev_heuristic: float = 0.0
        self._option_done_internal: bool = False

    # ------------------------------------------------------------------
    #  Option configuration (called at reset and by HL between options)
    # ------------------------------------------------------------------

    def set_option(self, option_id: int, goal_xy=None):
        """Configure the option without resetting the env."""
        base = self.env.unwrapped
        self.option_id = option_id
        self._option_done_internal = False

        if option_id == 0:
            current_room = _room_index_of_point_safe(base, base._state) or 0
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
            self._start_room_idx = current_room

        elif option_id == 1:
            # HL gives (x,y) anywhere; redirect to nearest adjacent door.
            current_room = _room_index_of_point_safe(base, base._state) or 0
            if goal_xy is None:
                target_xy = _sample_other_room_point(base, current_room)
                if target_xy is None:
                    target_xy = base._state.copy()
            else:
                target_xy = np.asarray(goal_xy, dtype=np.float64)

            passage = _option1_passage_point(base, target_xy)
            if passage is None:
                # No adjacent doors — mark immediately done.
                self._option_goal = base._state.copy()
                self._option_done_internal = True
            else:
                self._option_goal = np.asarray(passage, dtype=np.float64)
            self._start_room_idx = current_room

        elif option_id == 2:
            # Goal is the colored visible target — NOT the hidden hint.
            tgt = getattr(base, "_true_visible_target", None)
            if tgt is None:
                tgt = base._target  # graceful degradation only
            self._option_goal = np.asarray(tgt, dtype=np.float64).copy()
            self._start_room_idx = _room_index_of_point_safe(base, base._state)

        self._prev_heuristic = base._heuristic_dist_to_target(
            base._state, self._option_goal
        )

    # ------------------------------------------------------------------
    #  Gym API
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped

        if self.option_id == 2:
            # Phase 1 preconditions for Option 2:
            # (a) Mark hint as already seen so env reward targets visible goal.
            if hasattr(base, "_target_seen_this_episode"):
                base._target_seen_this_episode = True
            if getattr(base, "_prior_is_visited", None) is not None:
                base._prior_is_visited = [True] * len(base._prior_is_visited)

            # (b) Teleport agent into same room as _true_visible_target.
            #     This only fires during Phase 1 (reset path).
            tvt = getattr(base, "_true_visible_target", None)
            if tvt is not None:
                target_room = _room_index_of_point_safe(base, tvt)
                if target_room is not None:
                    spawn = _sample_position_in_room(base, target_room)
                    base._state = np.asarray(spawn, dtype=np.float64).copy()
                    base._prev_state = base._state.copy()
                    base._episode_start_state = base._state.copy()
                    # Re-render obs after teleport.
                    obs = base._get_observation().astype(np.float32)

        self.set_option(self.option_id, goal_xy=None)
        return obs, info

    def step(self, action):
        base = self.env.unwrapped
        action = np.asarray(action, dtype=np.float32).flatten()

        # Ensure action matches env's 3D space; don't rescale movement.
        env_dim = self.env.action_space.shape[0]
        if action.shape[0] < env_dim:
            padded = np.zeros(env_dim, dtype=np.float32)
            padded[: action.shape[0]] = action
            action = padded
        else:
            action = action[:env_dim].copy()

        # Options 0/1: detect and fail on commit before stepping env.
        commit_attempted = env_dim >= 3 and bool(action[2] > 0.5)
        if self.option_id in (0, 1) and commit_attempted:
            action[2] = 0.0
            obs, base_reward, term, trunc, info = self.env.step(action)
            # HL accumulates base_reward — report the commit penalty so the HL
            # learns that triggering a commit during Options 0/1 is bad.
            info["base_reward"] = float(COMMIT_FAIL_PENALTY)
            info["commit_fail"] = True
            info["option_done"] = True
            return obs, COMMIT_FAIL_PENALTY, True, trunc, info

        obs, base_reward, terminated, truncated, info = self.env.step(action)
        info["wall_hit"] = bool(getattr(base, "_ever_hit_wall", False))

        if self.option_id == 2:
            # Option 2: pass env reward through unchanged. The env's distance
            # reward already targets _true_visible_target (no_search_reward=True),
            # and the HL should see the +10 success and -10 wrong-commit signals.
            info["base_reward"] = float(base_reward)
            info["option_done"] = bool(terminated)
            if terminated or truncated:
                success = bool(getattr(base, "_ever_succeeded", False))
                base._last_episode_success = success
                info["episode_extra_stats"] = {
                    "episode/success": float(success),
                    "episode/wall_hit": float(getattr(base, "_ever_hit_wall", False)),
                    "episode/proportion_is_seen": float(
                        base._proportion_prior_particles_visited()
                        if hasattr(base, "_proportion_prior_particles_visited")
                        else 0.0
                    ),
                    "episode/final_dist_to_target": float(
                        np.linalg.norm(base._state - self._option_goal)
                        if self._option_goal is not None else 0.0
                    ),
                }
            return obs, float(base_reward), terminated, truncated, info

        # Options 0/1: local distance-shaping reward.
        curr_heuristic = base._heuristic_dist_to_target(
            base._state, self._option_goal
        )
        ll_reward = float(self._prev_heuristic - curr_heuristic)
        ll_reward -= TIME_PRESSURE_COEF / max(1, base.max_steps)
        self._prev_heuristic = curr_heuristic

        option_done = self._is_option_done()
        if option_done:
            ll_reward += OPTION_SUCCESS_BONUS
            terminated = True

        # Wall hit: env terminates the episode. Add the wall penalty to ll_reward
        # so the HL sees a negative signal for options that caused wall contact.
        if info["wall_hit"]:
            ll_reward -= 5.0

        # Report ll_reward as base_reward so the HL accumulates meaningful signal:
        # distance progress toward the option goal + success bonus + wall penalty.
        # base_reward from the env would be distance toward the hidden hint, which
        # is unrelated to what Options 0/1 are doing.
        info["base_reward"] = float(ll_reward)

        info["option_done"] = bool(option_done)

        if terminated or truncated:
            wall_hit = bool(getattr(base, "_ever_hit_wall", False))
            option_success = bool(option_done) and not wall_hit
            # Set _last_episode_success on the base env so Nav2DSampleFactoryWrapper's
            # call to get_episode_metrics() returns the option-level success,
            # not the base env's own success condition (which is never True for
            # Options 0/1 since they don't commit at colored goals).
            base._last_episode_success = option_success
            base._last_episode_final_dist = float(
                np.linalg.norm(base._state - self._option_goal)
                if self._option_goal is not None else 0.0
            )

        return obs, ll_reward, terminated, truncated, info

    def _is_option_done(self) -> bool:
        if self._option_done_internal:
            return True
        base = self.env.unwrapped
        if self.option_id == 0:
            return (
                float(np.linalg.norm(base._state - self._option_goal))
                < base.success_threshold
            )
        if self.option_id == 1:
            curr_room = _room_index_of_point_safe(base, base._state)
            return (
                curr_room is not None
                and self._start_room_idx is not None
                and curr_room != self._start_room_idx
            )
        return False

    def is_option_done(self) -> bool:
        return self._is_option_done()


# ---------------------------------------------------------------------------
#  OptionGoalAugmentationWrapper
# ---------------------------------------------------------------------------

class OptionGoalAugmentationWrapper(Wrapper):
    """Append GOAL_VEC_DIM floats to obs. Options 0/1 get normalized (x,y);
    option 2 gets zeros."""

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        base = self.env.unwrapped
        self._scale = np.maximum(base.high_bound - base.low_bound, 1e-6)
        self._offset = base.low_bound
        orig = self.observation_space
        self.observation_space = spaces.Box(
            low=np.concatenate([orig.low, np.zeros(GOAL_VEC_DIM, dtype=np.float32)]),
            high=np.concatenate([orig.high, np.ones(GOAL_VEC_DIM, dtype=np.float32)]),
            dtype=np.float32,
        )

    def _find_option_wrapper(self):
        env = self.env
        while env is not None:
            if isinstance(env, OptionRewardWrapper):
                return env
            env = getattr(env, "env", None)
        return None

    def _goal_vec(self) -> np.ndarray:
        opt = self._find_option_wrapper()
        if opt is None or opt.option_id == 2 or opt._option_goal is None:
            return np.zeros(GOAL_VEC_DIM, dtype=np.float32)
        norm = (np.asarray(opt._option_goal, dtype=np.float64) - self._offset) / self._scale
        vec = np.zeros(GOAL_VEC_DIM, dtype=np.float32)
        vec[:2] = np.clip(norm, 0.0, 1.0).astype(np.float32)
        return vec

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return np.concatenate([np.asarray(obs, dtype=np.float32), self._goal_vec()]), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return (
            np.concatenate([np.asarray(obs, dtype=np.float32), self._goal_vec()]),
            reward, terminated, truncated, info,
        )


# ---------------------------------------------------------------------------
#  SF env factories (Phase 1)
# ---------------------------------------------------------------------------

def _make_base_env(cfg, option_id: Optional[int] = None):
    """Instantiate the base nav env. Option 2 uses the no-search variant."""
    if option_id == 2:
        cls_path = "opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6RoomProcUnseenWallAvoidNoSearch"
    else:
        cls_path = str(getattr(
            cfg, "nav2d_env_class",
            "opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6RoomProcUnseenWallAvoid",
        ))
    mod_name, class_name = cls_path.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    env_cls = getattr(mod, class_name)
    obs_size = int(getattr(cfg, "nav2d_obs_size", 128))
    return env_cls(obs_size=obs_size)


def make_option_sf_env(full_env_name, cfg=None, env_config=None, render_mode=None):
    """SF env factory for Phase 1 LL option training."""
    del full_env_name, render_mode
    option_id = int(getattr(cfg, "option_id", 0))
    base = _make_base_env(cfg, option_id=option_id)
    env = OptionRewardWrapper(base, option_id=option_id)
    env = OptionGoalAugmentationWrapper(env)
    return Nav2DSampleFactoryWrapper(env, cfg=cfg, env_config=env_config)


# ---------------------------------------------------------------------------
#  Frozen LL model loading (SF-specific)
# ---------------------------------------------------------------------------

def _load_frozen_sf_model(model_dir: str, cfg_override=None):
    """
    Load a frozen SF actor-critic from a checkpoint directory.

    Steps:
      1. Find the latest checkpoint_p*.pth in model_dir.
      2. Load the saved config from config.json.
      3. Reconstruct obs_space as Dict{"obs": Box} — SF wraps the flat Box
         into this format internally before building the model. PairImageNav2DEncoder
         and _infer_img_side_from_obs_space both expect the Dict form.
      4. Reconstruct the actor-critic with create_actor_critic.
      5. Load the state dict (strict=True catches architecture mismatches).
      6. Set eval mode + freeze all parameters.

    Returns (model, saved_cfg).
    """
    from sample_factory.utils.attr_dict import AttrDict

    # --- find checkpoint ---
    ckpts = sorted(glob.glob(os.path.join(model_dir, "checkpoint_p*.pth")))
    if not ckpts:
        raise FileNotFoundError(f"No SF checkpoint found in {model_dir}")
    ckpt_path = ckpts[-1]

    # --- load saved config ---
    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            saved_cfg = AttrDict(json.load(f))
    elif cfg_override is not None:
        saved_cfg = cfg_override
    else:
        raise FileNotFoundError(
            f"No config.json in {model_dir} and no cfg_override provided."
        )

    # --- reconstruct spaces ---
    # The LL was trained with OptionGoalAugmentationWrapper on top of the base env,
    # so obs_space has GOAL_VEC_DIM floats appended to the two-image flat vector.
    # We build a throwaway env stack to get the flat Box, then wrap it as
    # Dict{"obs": Box} because that is what SF passes to create_actor_critic and
    # what _infer_img_side_from_obs_space / PairImageNav2DEncoder expect.
    option_id = int(getattr(saved_cfg, "option_id", 0))
    tmp_base = _make_base_env(saved_cfg, option_id=option_id)
    tmp_env = OptionRewardWrapper(tmp_base, option_id=option_id)
    tmp_env = OptionGoalAugmentationWrapper(tmp_env)
    flat_obs_space = tmp_env.observation_space  # flat Box
    act_space = tmp_env.action_space

    # SF wraps the flat Box into {"obs": Box} before constructing the model.
    dict_obs_space = spaces.Dict({"obs": flat_obs_space})

    model = create_actor_critic(saved_cfg, dict_obs_space, act_space)

    # --- load weights ---
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("model", ckpt)
    model.load_state_dict(state_dict, strict=True)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Store obs_scale from the saved config so _sf_policy_forward can apply
    # the same normalization SF applied during training.
    model._obs_scale = float(getattr(saved_cfg, "obs_scale", 255.0))
    model._obs_subtract_mean = float(getattr(saved_cfg, "obs_subtract_mean", 0.0))

    return model, saved_cfg


def _build_rnn_states(model, saved_cfg, device):
    """
    Build the dummy RNN states tensor SF expects even for feedforward models.

    SF's actor-critic forward always takes rnn_states. For feedforward cores
    (use_rnn=False), the core ignores them but the signature still requires
    the argument. We pass a zeros tensor of shape (1, 1, 1) — small enough
    not to allocate meaningfully, correct enough not to crash.

    For LSTM cores (use_rnn=True), Nav2DSkipActorCriticSharedWeights.forward()
    calls forward_core which calls self.core(head_output, rnn_states). SF packs
    hidden and cell states into one tensor with last dim = rnn_size * 2.
    """
    use_rnn = bool(getattr(saved_cfg, "use_rnn", False))
    if not use_rnn:
        return torch.zeros(1, 1, 1, device=device)

    rnn_size = int(getattr(saved_cfg, "rnn_size", 512))
    num_layers = int(getattr(saved_cfg, "rnn_num_layers", 1))
    # SF packs h and c for LSTM → last dim = rnn_size * 2
    return torch.zeros(1, num_layers, rnn_size * 2, device=device)


def _sf_policy_forward(model, obs_np, rnn_states, device):
    """
    Single-step inference with a frozen SF actor-critic.

    Applies the same obs normalization SF applied during training:
      normalized = (obs - obs_subtract_mean) / obs_scale
    SF applies this to the ENTIRE flat obs vector before calling forward_head,
    including the goal vec tail. During training the goal vec (already in [0,1])
    gets divided by 255 too, so we must do the same here.

    Returns (action_np, rnn_states_next).
    """
    obs_scale = getattr(model, "_obs_scale", 255.0)
    obs_mean = getattr(model, "_obs_subtract_mean", 0.0)

    obs_normalized = (obs_np.astype(np.float32) - obs_mean) / max(obs_scale, 1e-8)
    obs_t = torch.from_numpy(obs_normalized).float().unsqueeze(0).to(device)
    obs_dict = {"obs": obs_t}

    with torch.no_grad():
        result = model(obs_dict, rnn_states, values_only=False)

    actions = result["actions"].squeeze(0).cpu().numpy()
    rnn_states_next = result.get("new_rnn_states", rnn_states)
    return actions, rnn_states_next


# ---------------------------------------------------------------------------
#  HL execution env (Phase 2)
# ---------------------------------------------------------------------------

class OptionExecutionEnv(Wrapper):
    """
    HL env for Phase 2. Wraps the base env stack and runs frozen LL SF policies.

    HL action: flat 3-dim Box [option_id(0-2), param_x(-1..1), param_y(-1..1)].
    The HL policy (SF LSTM) uses a categorical head for dim 0 internally.

    Each HL step:
      1. Decode option_id + params.
      2. Configure OptionRewardWrapper via set_option (no env reset).
      3. Run the frozen LL policy for up to max_option_steps.
      4. Return accumulated base_reward to HL.

    Episode ends on: correct commit (+10), wrong commit (-10), wall hit,
    or HL_EPISODE_BUDGET total LL steps exhausted.
    """

    def __init__(self, env, option_model_dirs: dict, max_option_steps: int = 100,
                 step_penalty: float = 0.01, cfg=None, **kwargs):
        super().__init__(env, **kwargs)
        self.max_option_steps = max_option_steps
        self.step_penalty = step_penalty
        self._cfg = cfg
        self._last_obs: Optional[np.ndarray] = None
        self._total_ll_steps: int = 0

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load frozen LL models. Keyed by option_id (int).
        self.option_models = {}
        self.option_cfgs = {}
        self.option_rnn_states_template = {}

        for opt_id, model_dir in option_model_dirs.items():
            if model_dir is None:
                continue
            model, saved_cfg = _load_frozen_sf_model(model_dir, cfg_override=cfg)
            model.to(self.device)
            self.option_models[opt_id] = model
            self.option_cfgs[opt_id] = saved_cfg
            self.option_rnn_states_template[opt_id] = _build_rnn_states(
                model, saved_cfg, self.device
            )

        # HL action space: flat 3-dim.
        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([2.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def _find_option_wrapper(self) -> Optional[OptionRewardWrapper]:
        env = self.env
        while env is not None:
            if isinstance(env, OptionRewardWrapper):
                return env
            env = getattr(env, "env", None)
        return None

    def _find_goal_aug_wrapper(self) -> Optional[OptionGoalAugmentationWrapper]:
        env = self.env
        while env is not None:
            if isinstance(env, OptionGoalAugmentationWrapper):
                return env
            env = getattr(env, "env", None)
        return None

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._last_obs = np.asarray(obs, dtype=np.float32)
        self._total_ll_steps = 0
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).flatten()
        base = self.env.unwrapped
        opt_env = self._find_option_wrapper()
        aug_env = self._find_goal_aug_wrapper()

        option_id = int(np.clip(np.round(action[0]), 0, 2))

        # Decode HL parameter.
        if option_id in (0, 1):
            param_xy = np.clip(action[1:3], -1.0, 1.0)
            map_extent = (base.high_bound - base.low_bound) / 2.0
            world_goal = base._state + param_xy * map_extent
            world_goal = np.clip(
                world_goal, base.low_bound, base.high_bound
            ).astype(np.float64)
        else:
            world_goal = None

        # Configure the option (no env reset — agent position unchanged).
        if opt_env is not None:
            opt_env.set_option(option_id, goal_xy=world_goal)

        # Build the goal vec that goes with this option call for obs augmentation.
        aug_goal = None
        if option_id in (0, 1) and opt_env is not None:
            aug_goal = opt_env._option_goal

        # Augment the current obs for this option.
        obs_no_goal = self._last_obs[:-GOAL_VEC_DIM]
        obs = self._augment_obs(obs_no_goal, option_id, aug_goal, base)

        # Run frozen LL policy.
        model = self.option_models.get(option_id)
        rnn_states = (
            self.option_rnn_states_template[option_id].clone()
            if option_id in self.option_rnn_states_template
            else None
        )

        accumulated_base_reward = 0.0
        option_steps = 0
        term, trunc, info = False, False, {}

        steps_remaining = HL_EPISODE_BUDGET - self._total_ll_steps
        max_steps = min(self.max_option_steps, max(0, steps_remaining))

        for _ in range(max_steps):
            if model is None:
                break

            act, rnn_states = _sf_policy_forward(model, obs, rnn_states, self.device)

            obs_raw, _ll_reward, term, trunc, info = self.env.step(act)
            option_steps += 1
            self._last_obs = np.asarray(obs_raw, dtype=np.float32)
            accumulated_base_reward += float(info.get("base_reward", 0.0))

            obs_no_goal = self._last_obs[:-GOAL_VEC_DIM]
            obs = self._augment_obs(obs_no_goal, option_id, aug_goal, base)

            if term or trunc:
                break
            if opt_env is not None and opt_env.is_option_done():
                break

        self._total_ll_steps += option_steps

        if self._total_ll_steps >= HL_EPISODE_BUDGET and not term:
            trunc = True

        # Success = env's own flag (correct commit at correct visible goal).
        success = bool(getattr(base, "_ever_succeeded", False))

        # Ensure _last_episode_success is set on the base env so get_episode_metrics
        # returns the right value when Nav2DSampleFactoryWrapper reads it.
        if term or trunc:
            base._last_episode_success = success
            base._last_episode_final_dist = float(
                np.linalg.norm(base._state - base._target)
            )
            base._last_episode_proportion_is_seen = (
                base._proportion_prior_particles_visited()
                if hasattr(base, "_proportion_prior_particles_visited")
                else 0.0
            )

        hl_reward = accumulated_base_reward - self.step_penalty * option_steps
        info["is_success"] = success
        info["option_id"] = option_id
        info["option_steps"] = option_steps
        info["total_ll_steps"] = self._total_ll_steps

        # Attach episode_extra_stats directly so Nav2DSampleFactoryWrapper
        # picks them up and SF logs them to TensorBoard.
        if term or trunc:
            info["episode_extra_stats"] = {
                "episode/success": float(success),
                "episode/total_ll_steps": float(self._total_ll_steps),
                "episode/proportion_is_seen": float(base._last_episode_proportion_is_seen),
                "episode/final_dist_to_target": float(base._last_episode_final_dist),
            }

        return self._last_obs, hl_reward, term, trunc, info

    def _augment_obs(self, obs_no_goal, option_id, aug_goal, base):
        """Mirror OptionGoalAugmentationWrapper for LL inference inside HL loop."""
        vec = np.zeros(GOAL_VEC_DIM, dtype=np.float32)
        if option_id != 2 and aug_goal is not None:
            scale = np.maximum(base.high_bound - base.low_bound, 1e-6)
            norm = (np.asarray(aug_goal, dtype=np.float64) - base.low_bound) / scale
            vec[:2] = np.clip(norm, 0.0, 1.0).astype(np.float32)
        return np.concatenate([np.asarray(obs_no_goal, dtype=np.float32), vec])


# ---------------------------------------------------------------------------
#  SF HL env factory (Phase 2)
# ---------------------------------------------------------------------------

def make_hl_sf_env(full_env_name, cfg=None, env_config=None, render_mode=None):
    """SF env factory for Phase 2 HL training."""
    del full_env_name, render_mode
    base = _make_base_env(cfg, option_id=None)
    env = OptionRewardWrapper(base, option_id=0)  # default; HL overrides via set_option
    env = OptionGoalAugmentationWrapper(env)

    option_model_dirs = {}
    for opt_id in range(3):
        key = f"option_{opt_id}_model_dir"
        d = getattr(cfg, key, None)
        if d:
            option_model_dirs[opt_id] = d

    env = OptionExecutionEnv(
        env,
        option_model_dirs=option_model_dirs,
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
    p.add_argument("--nav2d_tail_vec_dim", type=int, default=GOAL_VEC_DIM)
    p.add_argument("--nav2d_post_lstm_hidden_dim", type=int, default=-1)
    p.add_argument("--nav2d_post_lstm_out_dim", type=int, default=-1)
    p.add_argument("--option_id", type=int, default=0, choices=[0, 1, 2])
    p.add_argument("--max_option_steps", type=int, default=100)
    p.add_argument("--hl_step_penalty", type=float, default=0.01)
    p.add_argument("--option_0_model_dir", type=str, default=None)
    p.add_argument("--option_1_model_dir", type=str, default=None)
    p.add_argument("--option_2_model_dir", type=str, default=None)


def override_ll_defaults(_env, parser):
    """Defaults for Phase 1 LL option training."""
    parser.set_defaults(
        algo="PPO",
        use_rnn=False,          # LL options are feedforward
        async_rl=False,
        batched_sampling=False,
        num_workers=16,
        num_envs_per_worker=2,
        worker_num_splits=2,
        rollout=128,
        batch_size=1024,
        num_batches_per_epoch=4,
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
        save_every_sec=300,
        restart_behavior="overwrite",
    )


def override_hl_defaults(_env, parser):
    """Defaults for Phase 2 HL training."""
    parser.set_defaults(
        algo="PPO",
        use_rnn=True,
        rnn_size=512,
        rnn_num_layers=1,
        recurrence=32,
        async_rl=False,
        batched_sampling=False,
        num_workers=8,
        num_envs_per_worker=2,
        worker_num_splits=2,
        rollout=32,
        batch_size=512,
        num_batches_per_epoch=4,
        num_epochs=1,
        gamma=0.99,
        ppo_clip_ratio=0.2,
        learning_rate=1e-4,
        exploration_loss_coeff=0.01,
        max_grad_norm=0.5,
        normalize_input=False,
        obs_scale=255.0,
        obs_subtract_mean=0.0,
        train_for_env_steps=10_000_000,
        save_every_sec=300,
        restart_behavior="overwrite",
    )


def parse_sf_option_args(argv=None, evaluation=False):
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)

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

    if phase == 2:
        override_hl_defaults(partial_cfg.env, parser)
    else:
        override_ll_defaults(partial_cfg.env, parser)

    parser.add_argument("--phase", type=int, default=1, choices=[1, 2])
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