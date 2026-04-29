"""
Sample Factory integration for Nav2D rooms + the pair-image CNN backbone from ``model_utils``.

- **PairImageBackbone**: alias for ``PairCNNBackboneDualPool`` (same module used by SB3
  ``ImagePairVecFusionLSTMNetFlatPreLSTMFeatureExtractor`` in ``custom_models.py``).
- **Nav2DSampleFactoryWrapper**: Gymnasium wrapper for seeding / ``env_config`` (``env_id``) and
    ``info[\"episode_extra_stats\"]`` on episode end (mirrors ``get_episode_metrics`` logging in
    ``rppo_baseline.TrainingCallback``).
- **PairImageNav2DEncoder**: Sample Factory ``Encoder`` that runs the backbone + fusion MLP
  on the flattened dual-image observation from ``nav_2d_rooms_env``.
- **Nav2DSkipActorCriticSharedWeights**: after the SF LSTM core, matches
    ``ImagePairVecFusionLSTMNetFlat*`` in ``model_utils``: ``LayerNorm`` on the recurrent
    hidden state, then ``concat(lstm_norm, fused_features, vec_tail)``, then the same
    three-layer SiLU MLP as ``output_head`` (width ``nav2d_post_lstm_hidden_dim``). Optional
    SF ``decoder_mlp_layers`` stack is applied on top when non-empty.

Train (recurrent policy, SF ``PPO`` + ``use_rnn``)::

    python -m opentamp.baselines.samplefactory_utils \\
        --algo=PPO --env=nav2d_rooms_sf_v1 --experiment=demo \\
        --train_dir=./train_dir_sf
"""

from __future__ import annotations

import argparse
import importlib
import math
import os
import sys
from typing import Any, Dict, Optional

import numpy as np

# Headless pygame for workers (matches rppo_baseline.py)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("XDG_RUNTIME_DIR", "/tmp")
if "DISPLAY" not in os.environ:
    os.environ["DISPLAY"] = ""

import gymnasium as gym
import torch
import torch.nn as nn

from gymnasium import spaces
from torch import Tensor
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence, pack_padded_sequence

try:
    from sample_factory.algo.utils.context import global_model_factory
    from sample_factory.algo.utils.misc import ExperimentStatus
    from sample_factory.cfg.arguments import parse_full_cfg, parse_sf_args
    from sample_factory.envs.env_utils import register_env
    from sample_factory.model.actor_critic import ActorCritic, default_make_actor_critic_func
    from sample_factory.model.encoder import Encoder
    from sample_factory.train import run_rl
    from sample_factory.algo.utils.tensor_dict import TensorDict
    from sample_factory.utils.typing import ActionSpace, Config, ObsSpace
    from sample_factory.utils.utils import str2bool
    from sample_factory.model.core import ModelCore, default_make_core_func
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "sample-factory is required for opentamp.baselines.samplefactory_utils. "
        "Install with: pip install sample-factory"
    ) from e

from opentamp.minimal_tamp.model_utils import PairCNNBackboneDualPool, TimeLockedDropout

# User-facing name (there is no separate ``PairImageBackbone`` class in model_utils).
PairImageBackbone = PairCNNBackboneDualPool

NAV2D_SF_ENV_NAME = "nav2d_rooms_sf_v1"


def _scalar_env_done(terminated: Any, truncated: Any) -> bool:
    """True if this step ends an episode (handles numpy / Python scalars)."""
    t = bool(np.asarray(terminated, dtype=np.bool_).reshape(-1)[0])
    u = bool(np.asarray(truncated, dtype=np.bool_).reshape(-1)[0])
    return t or u


class Nav2DSampleFactoryWrapper(gym.Wrapper):
    """
    Thin wrapper around ``Nav2DRoomsEnv`` (or subclasses) for Sample Factory workers.

    - Offsets ``reset(seed=...)`` by ``env_config.env_id`` so vectorized envs differ.
    - Keeps the underlying env's flattened CHW observation layout unchanged.
    - On each finished episode, attaches ``info[\"episode_extra_stats\"]`` so Sample Factory
      logs the same metrics as ``TrainingCallback`` / ``get_episode_metrics`` in
      ``rppo_baseline.py`` (TensorBoard tags ``episode/...``).
    """

    def __init__(self, env: gym.Env, cfg: Optional[Config] = None, env_config: Optional[Any] = None):
        super().__init__(env)
        self._cfg = cfg
        self._env_config = env_config if env_config is not None else {}

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        env_id = int(self._env_config.get("env_id", 0))
        if seed is not None:
            seed = int(seed) + env_id
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if _scalar_env_done(terminated, truncated):
            base = self.unwrapped
            if hasattr(base, "get_episode_metrics"):
                metrics = base.get_episode_metrics()
                if not isinstance(info, dict):
                    info = {}
                else:
                    info = dict(info)
                # Keys with ``/`` → TensorBoard section (same as SB3 ``episode/...`` in rppo_baseline).
                info["episode_extra_stats"] = {f"episode/{k}": float(v) for k, v in metrics.items()}
        return obs, reward, terminated, truncated, info

class HierarchicalNav2DWrapper(Nav2DSampleFactoryWrapper):
    def __init__(self, env, cfg=None, env_config=None):
        super().__init__(env, cfg=cfg, env_config=env_config)

        # Inherit the underlying env's nav action space and append send_flag in [0, 1].
        base_act = env.action_space
        if not isinstance(base_act, spaces.Box) or base_act.shape is None or len(base_act.shape) != 1:
            raise ValueError(
                f"HierarchicalNav2DWrapper expects a 1D Box action space from the base env, "
                f"got {base_act}"
            )
        self._nav_action_dim = int(base_act.shape[0])

        low = np.concatenate([np.asarray(base_act.low, dtype=np.float32),
                              np.array([0.0], dtype=np.float32)])
        high = np.concatenate([np.asarray(base_act.high, dtype=np.float32),
                               np.array([1.0], dtype=np.float32)])
        self.action_space = spaces.Box(
            low=low, high=high, shape=(self._nav_action_dim + 1,), dtype=np.float32
        )

        orig_obs_size = env.observation_space.shape[0]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(orig_obs_size + 1,),
            dtype=np.float32,
        )

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        return np.append(obs, 0.0).astype(np.float32), info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        nav_action = action[: self._nav_action_dim]
        send_flag = float(action[self._nav_action_dim])
        obs, reward, terminated, truncated, info = super().step(nav_action)
        return np.append(obs, send_flag).astype(np.float32), reward, terminated, truncated, info

def _infer_img_side_from_obs_space(obs_space: ObsSpace, extra_tail: int = 0) -> int:
    """Infer square image side H from flat ``obs`` length ``2 * 3 * H * H + extra_tail``."""
    if not isinstance(obs_space, spaces.Dict) or "obs" not in obs_space.spaces:
        raise ValueError(f"Expected Dict obs space with key 'obs', got {obs_space}")
    box = obs_space.spaces["obs"]
    if not isinstance(box, spaces.Box) or len(box.shape) != 1:
        raise ValueError(f"Expected 1D Box for 'obs', got {box}")
    flat = int(box.shape[0]) - int(extra_tail)
    if flat <= 0:
        raise ValueError(f"obs flat dim {int(box.shape[0])} too small for extra_tail={extra_tail}")
    if flat % 6 != 0:
        raise ValueError(
            f"obs flat dim minus tail ({flat}) not divisible by 6 (two CHW stacks); "
            f"check nav2d_tail_vec_dim vs image size"
        )
    per_image = flat // 2
    if per_image % 3 != 0:
        raise ValueError(f"per-image flat {per_image} not divisible by 3 channels")
    hw = per_image // 3
    side = int(round(math.sqrt(hw)))
    if side * side != hw:
        raise ValueError(f"Nav2D images must be square CHW; got total pixels {hw}")
    return side


class PairImageNav2DEncoder(Encoder):
    """
    Encoder matching the **image** trunk of ``ImagePairVecFusionLSTMNetFlatPreLSTMFeatureExtractor``:
    ``PairCNNBackboneDualPool`` → fusion MLP → ``TimeLockedDropout`` (single-step = no-op when p=0).

    ``obs_dict['obs']`` is a flat vector: ``[full_map | ego_map]`` in CHW raster order per image
    (same as ``Nav2DRoomsEnv._get_observation``), optionally followed by ``nav2d_tail_vec_dim``
    extra floats (``ImagePairVecFusionLSTMNetFlat*``-style ``vec``) that are not fed to the CNN.
    """

    def __init__(self, cfg: Config, obs_space: ObsSpace):
        super().__init__(cfg)
        tail = int(getattr(cfg, "nav2d_tail_vec_dim", 0))
        side = _infer_img_side_from_obs_space(obs_space, extra_tail=tail)
        self._img_shape = (3, side, side)
        self._img_flat = 3 * side * side
        self._bytes_pair = 2 * self._img_flat

        self.cnn_latent_dim = int(getattr(cfg, "nav2d_cnn_latent_dim", 256))
        self.use_spatial_softmax = bool(getattr(cfg, "nav2d_use_spatial_softmax", False))
        self.lstm_tl_dropout_p = float(getattr(cfg, "nav2d_lstm_tl_dropout_p", 0.0))

        self.backbone = PairImageBackbone(
            self._img_shape, self.cnn_latent_dim, use_spatial_softmax=self.use_spatial_softmax
        )
        d = self.cnn_latent_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * d, 2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, 2 * d),
            nn.SiLU(),
            nn.LayerNorm(2 * d, elementwise_affine=True),
        )
        self.lstm_input_dropout = TimeLockedDropout(self.lstm_tl_dropout_p)
        self._out_size = 2 * d
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="relu")
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def get_out_size(self) -> int:
        return self._out_size

    def forward(self, obs_dict: Dict[str, Tensor]) -> Tensor:
        x = obs_dict["obs"]
        if x.dim() == 1:
            x = x.unsqueeze(0)
        b = x.shape[0]
        img = x[:, : self._bytes_pair].contiguous()
        img = img.view(b, 6, self._img_shape[1], self._img_shape[2])
        obs1 = img[:, :3, :, :]
        obs2 = img[:, 3:, :, :]
        lat1, lat2 = self.backbone(obs1, obs2)
        fused = self.fusion_mlp(torch.cat([lat1, lat2], dim=-1))
        return self.lstm_input_dropout(fused.unsqueeze(1)).squeeze(1)


def make_pair_image_nav2d_encoder(cfg: Config, obs_space: ObsSpace) -> Encoder:
    return PairImageNav2DEncoder(cfg, obs_space)


class HierarchicalLSTMCore(ModelCore):
    def __init__(self, cfg, input_size, bottom_hidden, top_hidden):
        super().__init__(cfg)
        self.cfg = cfg
        self.bottom_hidden = bottom_hidden
        self.top_hidden = top_hidden
        self.core_output_size = bottom_hidden + top_hidden
        self.num_layers = 1
        # input_size now includes the appended send_flag (input_size - 1 is real features)
        self._real_input_size = input_size - 1
        self.bottom_lstm = nn.LSTM(self._real_input_size, bottom_hidden, batch_first=False)
        self.top_lstm = nn.LSTM(self._real_input_size, top_hidden, batch_first=False)

        expected_rnn_size = 2 * (bottom_hidden + top_hidden)
        if int(cfg.rnn_size) != expected_rnn_size:
            raise ValueError(
                f"HierarchicalLSTMCore requires --rnn_size={expected_rnn_size} "
                f"(== 2 * (hierarchical_bottom_hidden + hierarchical_top_hidden)), "
                f"got --rnn_size={cfg.rnn_size}"
            )

    def get_out_size(self):
        return self.core_output_size

    def forward(self, head_output, rnn_states):
        is_seq = not torch.is_tensor(head_output)

        if is_seq:
            head_output_tensor, seq_lens = pad_packed_sequence(head_output, batch_first=False)
        else:
            head_output_tensor = head_output.unsqueeze(0)

        T, B, _ = head_output_tensor.shape
        # Split features and send_flag (last dim)
        feats = head_output_tensor[..., :-1]
        send_flag = head_output_tensor[..., -1:]  # (T, B, 1)

        rnn_states = rnn_states.unsqueeze(0)
        # half = self.cfg.rnn_size // 2
        total_hidden = self.bottom_hidden + self.top_hidden

        h, c = torch.split(rnn_states, total_hidden, dim=2)

        h_bot = h[:, :, :self.bottom_hidden].contiguous()
        c_bot = c[:, :, :self.bottom_hidden].contiguous()
        h_top = h[:, :, self.bottom_hidden:].contiguous()
        c_top = c[:, :, self.bottom_hidden:].contiguous()

        h_bot_outs = []
        h_top_outs = []

        for t in range(T):
            _, (h_bot, c_bot) = self.bottom_lstm(feats[t:t+1], (h_bot, c_bot))

            flag = send_flag[t].view(1, B, 1)  # (1, B, 1)
            _, (h_top_new, c_top_new) = self.top_lstm(feats[t:t+1], (h_top, c_top))
            h_top = h_top_new * flag + h_top * (1 - flag)
            c_top = c_top_new * flag + c_top * (1 - flag)

            h_bot_outs.append(h_bot.squeeze(0))
            h_top_outs.append(h_top.squeeze(0))

        output = torch.cat(
            [torch.stack(h_bot_outs, dim=0), torch.stack(h_top_outs, dim=0)], dim=-1
        )

        if is_seq:
            output = pack_padded_sequence(output, seq_lens, batch_first=False, enforce_sorted=False)
        else:
            output = output.squeeze(0)

        h_out = torch.cat([h_bot.squeeze(0), h_top.squeeze(0)], dim=-1)
        c_out = torch.cat([c_bot.squeeze(0), c_top.squeeze(0)], dim=-1)
        new_rnn_states = torch.cat([h_out, c_out], dim=-1)

        return output, new_rnn_states

def make_nav2d_core_func(cfg, input_size):
    if getattr(cfg, "hierarchical_lstm", False):
        bottom_h = int(getattr(cfg, "hierarchical_bottom_hidden", 256))
        top_h = int(getattr(cfg, "hierarchical_top_hidden", 256))
        return HierarchicalLSTMCore(cfg, input_size + 1, bottom_h, top_h)  # +1 for send_flag
    return default_make_core_func(cfg, input_size)


class Nav2DSkipActorCriticSharedWeights(ActorCritic):
    """
    Same high-level layout as Sample Factory ``ActorCriticSharedWeights``, but after the
    recurrent core the trunk matches ``ImagePairVecFusionLSTMNetFlatCrossEntropy`` /
    ``ImagePairVecFusionLSTMNetFlatMSE`` (``model_utils``): ``lstm_hidden_norm(core)``,
    ``torch.cat([lstm_norm, fused_features, vec], dim=-1)``, then ``output_head``-style
    ``Linear → SiLU → Linear → SiLU → Linear``.

    Fused features are the encoder output (same tensor the LSTM saw). ``vec`` is a tail
    slice of ``obs['obs']`` after the two images (length ``nav2d_tail_vec_dim``; default 0
    for image-only Nav2D).

    The learner calls ``forward_head`` → ``forward_core`` → ``forward_tail`` separately,
    so encoder output and vec tail are stashed on ``forward_head``.
    """

    def __init__(
        self,
        model_factory,
        obs_space: ObsSpace,
        action_space: ActionSpace,
        cfg: Config,
    ):
        super().__init__(obs_space, action_space, cfg)
        self.encoder = model_factory.make_model_encoder_func(cfg, obs_space)
        self.encoders = [self.encoder]
        self.core = model_factory.make_model_core_func(cfg, self.encoder.get_out_size())
        rnn_h = self.core.get_out_size()  # use actual core output, not cfg.rnn_size
        # rnn_h = int(cfg.rnn_size)
        fused_dim = int(self.encoder.get_out_size())
        tail_vec = int(getattr(cfg, "nav2d_tail_vec_dim", 0))
        self._tail_vec_dim = tail_vec
        side = _infer_img_side_from_obs_space(obs_space, extra_tail=tail_vec)
        self._bytes_pair = 2 * 3 * side * side

        ph_raw = int(getattr(cfg, "nav2d_post_lstm_hidden_dim", -1))
        post_hidden = rnn_h if ph_raw < 0 else ph_raw
        po_raw = int(getattr(cfg, "nav2d_post_lstm_out_dim", -1))
        post_out = post_hidden if po_raw < 0 else po_raw
        wide_in = rnn_h + fused_dim + self._tail_vec_dim

        self.lstm_hidden_norm = nn.LayerNorm(rnn_h)
        self.post_lstm_head = nn.Sequential(
            nn.Linear(wide_in, post_hidden),
            nn.SiLU(),
            nn.Linear(post_hidden, post_hidden),
            nn.SiLU(),
            nn.Linear(post_hidden, post_out),
        )

        self.decoder = model_factory.make_model_decoder_func(cfg, post_out)
        decoder_out_size: int = self.decoder.get_out_size()
        self.critic_linear = nn.Linear(decoder_out_size, 1)
        self.action_parameterization = self.get_action_parameterization(decoder_out_size)
        self._encoder_out_for_skip: Optional[Tensor] = None
        self._vec_for_tail: Optional[Tensor] = None
        self.apply(self.initialize_weights)

    def forward_head(self, normalized_obs_dict: Dict[str, Tensor]) -> Tensor:
        obs = normalized_obs_dict["obs"]
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        x = self.encoder(normalized_obs_dict)
        self._encoder_out_for_skip = x
        if self._tail_vec_dim > 0:
            end = self._bytes_pair + self._tail_vec_dim
            self._vec_for_tail = obs[:, self._bytes_pair : end].to(dtype=torch.float32)
        else:
            self._vec_for_tail = obs.new_zeros(obs.shape[0], 0, dtype=torch.float32)
        return x

    def forward_core(self, head_output: Tensor, rnn_states):
        return self.core(head_output, rnn_states)

    def forward_tail(self, core_output: Tensor, values_only: bool, sample_actions: bool) -> TensorDict:
        if self._encoder_out_for_skip is None or self._vec_for_tail is None:
            raise RuntimeError(
                "Nav2DSkipActorCriticSharedWeights: forward_tail called without forward_head "
                "(missing encoder / vec tail cache)."
            )
        enc = self._encoder_out_for_skip
        vec = self._vec_for_tail
        self._encoder_out_for_skip = None
        self._vec_for_tail = None
        if core_output.shape[:-1] != enc.shape[:-1] or core_output.shape[:-1] != vec.shape[:-1]:
            raise RuntimeError(
                f"Post-LSTM concat batch mismatch: core {tuple(core_output.shape)} "
                f"enc {tuple(enc.shape)} vec {tuple(vec.shape)}"
            )
        lstm_norm = self.lstm_hidden_norm(core_output)
        head_in = torch.cat([lstm_norm, enc, vec], dim=-1)
        decoder_output = self.post_lstm_head(head_in)
        decoder_output = self.decoder(decoder_output)
        values = self.critic_linear(decoder_output).squeeze()

        result = TensorDict(values=values)
        if values_only:
            return result

        action_distribution_params, self.last_action_distribution = self.action_parameterization(decoder_output)
        result["action_logits"] = action_distribution_params
        self._maybe_sample_actions(sample_actions, result)
        return result

    def forward(self, normalized_obs_dict, rnn_states, values_only: bool = False) -> TensorDict:
        x = self.forward_head(normalized_obs_dict)
        x, new_rnn_states = self.forward_core(x, rnn_states)
        result = self.forward_tail(x, values_only, sample_actions=True)
        result["new_rnn_states"] = new_rnn_states
        return result

class HierarchicalSkipActorCriticSharedWeights(Nav2DSkipActorCriticSharedWeights):
    def __init__(self, model_factory, obs_space, action_space, cfg):
        super().__init__(model_factory, obs_space, action_space, cfg)
        # Replace core with hierarchical dual LSTM
        # Expand wide_in to account for both hidden states
        rnn_h = self.core.get_out_size()  # bottom_hidden + top_hidden
        fused_dim = self.encoder.get_out_size()
        wide_in = rnn_h + fused_dim + self._tail_vec_dim
        post_hidden = int(getattr(cfg, "nav2d_post_lstm_hidden_dim", -1))
        post_hidden = rnn_h if post_hidden < 0 else post_hidden
        post_out = int(getattr(cfg, "nav2d_post_lstm_out_dim", -1))
        post_out = post_hidden if post_out < 0 else post_out
        self.lstm_hidden_norm = nn.LayerNorm(rnn_h)
        self.post_lstm_head = nn.Sequential(
            nn.Linear(wide_in, post_hidden),
            nn.SiLU(),
            nn.Linear(post_hidden, post_hidden),
            nn.SiLU(),
            nn.Linear(post_hidden, post_out),
        )
        # self.decoder = model_factory.make_model_decoder_func(cfg, post_out)
        # decoder_out_size = self.decoder.get_out_size()
        # self.critic_linear = nn.Linear(decoder_out_size, 1)
        # self.action_parameterization = self.get_action_parameterization(decoder_out_size)

    def forward_head(self, normalized_obs_dict):
        obs = normalized_obs_dict["obs"]
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        x = self.encoder(normalized_obs_dict)
        self._encoder_out_for_skip = x  # keep clean encoder out for skip connection

        if self._tail_vec_dim > 0:
            end = self._bytes_pair + self._tail_vec_dim
            self._vec_for_tail = obs[:, self._bytes_pair:end].float()
        else:
            self._vec_for_tail = obs.new_zeros(obs.shape[0], 0)

        # Append send_flag to head output so it flows through SF's packing
        send_flag = obs[:, -1:].float()  # (B, 1)
        return torch.cat([x, send_flag], dim=-1)

    # def forward_core(self, head_output, rnn_states):
    #     # Pass send_flag into the hierarchical core before calling forward
    #     if isinstance(self.core, HierarchicalLSTMCore):
    #         self.core._send_flag = self._send_flag.unsqueeze(0)  # (1, B)
    #     return self.core(head_output, rnn_states)

def make_nav2d_skip_actor_critic_func(cfg: Config, obs_space: ObsSpace, action_space: ActionSpace) -> ActorCritic:
    """Nav2D shared actor–critic with ImagePairVecFusionLSTMNetFlat*-style post-core head; else SF default."""
    mf = global_model_factory()
    if cfg.actor_critic_share_weights:
        if getattr(cfg, "hierarchical_lstm", False):
            return HierarchicalSkipActorCriticSharedWeights(mf, obs_space, action_space, cfg)
        return Nav2DSkipActorCriticSharedWeights(mf, obs_space, action_space, cfg)
    return default_make_actor_critic_func(cfg, obs_space, action_space)


def make_nav2d_sf_env(
    full_env_name: str,
    cfg: Optional[Config] = None,
    env_config: Optional[Any] = None,
    render_mode: Optional[str] = None,
) -> gym.Env:
    del full_env_name, render_mode  # API compatibility; env class comes from cfg
    if cfg is None:
        raise ValueError("cfg is required to construct Nav2D Sample Factory envs")

    cls_path = str(
        getattr(cfg, "nav2d_env_class", "opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6RoomProcUnseenWallAvoid")
    )
    mod_name, class_name = cls_path.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    env_cls = getattr(mod, class_name)

    obs_size = int(getattr(cfg, "nav2d_obs_size", 128))
    img_size = int(getattr(cfg, "nav2d_img_size", 128))
    env = env_cls(obs_size=obs_size)
    if getattr(cfg, "hierarchical_lstm", False):
        return HierarchicalNav2DWrapper(env, cfg=cfg, env_config=env_config)
    return Nav2DSampleFactoryWrapper(env, cfg=cfg, env_config=env_config)


def register_nav2d_sf_components() -> None:
    register_env(NAV2D_SF_ENV_NAME, make_nav2d_sf_env)
    mf = global_model_factory()
    mf.register_encoder_factory(make_pair_image_nav2d_encoder)
    mf.register_model_core_factory(make_nav2d_core_func)
    mf.register_actor_critic_factory(make_nav2d_skip_actor_critic_func)


def add_nav2d_sf_args(_env: Optional[str], parser: argparse.ArgumentParser, evaluation: bool = False) -> None:
    del evaluation
    p = parser
    p.add_argument(
        "--nav2d_env_class",
        type=str,
        default="opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6Room4ObsWallAvoid",
        help="Dotted path to Nav2D Gymnasium env class.",
    )
    p.add_argument("--nav2d_obs_size", type=int, default=128, help="Square render size for observations (CHW flatten).")
    p.add_argument("--nav2d_img_size", type=int, default=128, help="Square render size for full-resolution / debug.")
    p.add_argument("--nav2d_cnn_latent_dim", type=int, default=256, help="CNN latent dim per image (PairImageBackbone).")
    p.add_argument(
        "--nav2d_use_spatial_softmax",
        default=False,
        type=str2bool,
        help="Enable SpatialSoftmax branches in PairImageBackbone (see model_utils).",
    )
    p.add_argument("--hierarchical_lstm", default=False, type=str2bool,
        help="Use hierarchical dual-LSTM with send flag gating.")
    p.add_argument("--hierarchical_bottom_hidden", type=int, default=256,
        help="Hidden size of the bottom (fast) LSTM in hierarchical mode.")
    p.add_argument("--hierarchical_top_hidden", type=int, default=256,
        help="Hidden size of the top (slow) LSTM in hierarchical mode.")
    p.add_argument("--nav2d_lstm_tl_dropout_p", type=float, default=0.0, help="TimeLockedDropout on fused features.")
    p.add_argument(
        "--nav2d_tail_vec_dim",
        type=int,
        default=0,
        help="Bytes after the two CHW images in flat 'obs' concatenated into the post-LSTM head "
        "(ImagePairVecFusionLSTMNetFlat* 'vec'); 0 for image-only obs.",
    )
    p.add_argument(
        "--nav2d_post_lstm_hidden_dim",
        type=int,
        default=-1,
        help="Hidden width inside the post-LSTM MLP (default: --rnn_size). Matches model_utils output_head.",
    )
    p.add_argument(
        "--nav2d_post_lstm_out_dim",
        type=int,
        default=-1,
        help="Output dim of the post-LSTM MLP before SF decoder (default: same as post_lstm_hidden_dim).",
    )


def nav2d_sf_override_defaults(_env: Optional[str], parser: argparse.ArgumentParser) -> None:
    del _env
    parser.set_defaults(
        env=NAV2D_SF_ENV_NAME,
        algo="PPO",
        # Recurrent policy (SF core RNN ≈ RPPO-style memory)
        use_rnn=True,
        recurrence=128,
        rnn_size=512,
        rnn_num_layers=1,
        # Synchronous PPO-style regime (less policy lag than async; closer to SB3 RecurrentPPO)
        async_rl=False,
        batched_sampling=False,
        num_workers=64,
        num_envs_per_worker=2,
        worker_num_splits=2,
        rollout=128,
        batch_size=256,
        num_batches_per_epoch=64,
        num_epochs=1,
        num_batches_to_accumulate=2,
        gpu_observations=False,
        gamma=0.999,
        ppo_clip_ratio=0.2,
        learning_rate=1e-4,
        exploration_loss_coeff=0.05,
        kl_loss_coeff=0.0,
        adaptive_stddev=False,
        initial_stddev=1.0,
        max_grad_norm=0.5,
        restart_behavior='overwrite',
        normalize_input=False,
        obs_scale=255.0,
        obs_subtract_mean=0.0,
        reward_scale=1.0,
        train_for_env_steps=100_000_000,
        save_every_sec=60,
        experiment_summaries_interval=60,
    )


def parse_nav2d_sf_args(argv: Optional[list] = None, evaluation: bool = False):
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)
    # ``parse_sf_args`` uses ``parse_known_args``; ``--env`` is required=True on the base parser.
    if not any(a == "--env" or a.startswith("--env=") for a in argv):
        argv = ["--env", NAV2D_SF_ENV_NAME, *argv]

    parser, partial_cfg = parse_sf_args(argv=argv, evaluation=evaluation)
    add_nav2d_sf_args(partial_cfg.env, parser, evaluation=evaluation)
    nav2d_sf_override_defaults(partial_cfg.env, parser)
    return parse_full_cfg(parser, argv)


def main() -> int:
    register_nav2d_sf_components()
    cfg = parse_nav2d_sf_args()
    status = run_rl(cfg)
    return 0 if status == ExperimentStatus.SUCCESS else 1


if __name__ == "__main__":
    sys.exit(main())
