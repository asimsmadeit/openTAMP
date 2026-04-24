"""
Sample Factory integration for Nav2D rooms + the pair-image CNN backbone from ``model_utils``.

- **PairImageBackbone**: alias for ``PairCNNBackboneDualPool`` (same module used by SB3
  ``ImagePairVecFusionLSTMNetFlatPreLSTMFeatureExtractor`` in ``custom_models.py``).
- **Nav2DSampleFactoryWrapper**: Gymnasium wrapper for seeding / ``env_config`` (``env_id``).
- **PairImageNav2DEncoder**: Sample Factory ``Encoder`` that runs the backbone + fusion MLP
  on the flattened dual-image observation from ``nav_2d_rooms_env``.
- **Nav2DSkipActorCriticSharedWeights**: shared actor–critic with an SB3-style skip:
  decoder input is ``concat(LSTM output, encoder output)`` (+ ``LayerNorm``), not LSTM alone.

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
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "sample-factory is required for opentamp.baselines.samplefactory_utils. "
        "Install with: pip install sample-factory"
    ) from e

from opentamp.minimal_tamp.model_utils import PairCNNBackboneDualPool, TimeLockedDropout

# User-facing name (there is no separate ``PairImageBackbone`` class in model_utils).
PairImageBackbone = PairCNNBackboneDualPool

NAV2D_SF_ENV_NAME = "nav2d_rooms_sf_v1"


class Nav2DSampleFactoryWrapper(gym.Wrapper):
    """
    Thin wrapper around ``Nav2DRoomsEnv`` (or subclasses) for Sample Factory workers.

    - Offsets ``reset(seed=...)`` by ``env_config.env_id`` so vectorized envs differ.
    - Keeps the underlying env's flattened CHW observation layout unchanged.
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


def _infer_img_side_from_obs_space(obs_space: ObsSpace) -> int:
    """Nav2D flat obs length == 2 * 3 * H * H."""
    if not isinstance(obs_space, spaces.Dict) or "obs" not in obs_space.spaces:
        raise ValueError(f"Expected Dict obs space with key 'obs', got {obs_space}")
    box = obs_space.spaces["obs"]
    if not isinstance(box, spaces.Box) or len(box.shape) != 1:
        raise ValueError(f"Expected 1D Box for 'obs', got {box}")
    flat = int(box.shape[0])
    if flat % 6 != 0:
        raise ValueError(f"obs flat dim {flat} not divisible by 6 (two CHW stacks)")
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
    (same as ``Nav2DRoomsEnv._get_observation``).
    """

    def __init__(self, cfg: Config, obs_space: ObsSpace):
        super().__init__(cfg)
        side = _infer_img_side_from_obs_space(obs_space)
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


class Nav2DSkipActorCriticSharedWeights(ActorCritic):
    """
    Same graph as Sample Factory ``ActorCriticSharedWeights``, but the MLP decoder sees
    ``LayerNorm(concat(RNN_out, encoder_out))`` — mirroring the SB3 RPPO skip in
    ``FeedforwardMlpLSTMPolicy`` / ``ImagePairVecFusionLSTMNetFlatPreLSTMFeatureExtractor``.

    The learner calls ``forward_head`` → ``forward_core`` → ``forward_tail`` separately
    (not ``forward``), so we stash encoder activations on ``forward_head`` and consume them
    in ``forward_tail`` after the RNN output is unpacked to the same (N * T, …) layout.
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
        skip_dim = self.core.get_out_size() + self.encoder.get_out_size()
        self.decoder = model_factory.make_model_decoder_func(cfg, skip_dim)
        decoder_out_size: int = self.decoder.get_out_size()
        self.critic_linear = nn.Linear(decoder_out_size, 1)
        self.action_parameterization = self.get_action_parameterization(decoder_out_size)
        self.concat_norm = nn.LayerNorm(skip_dim)
        self._encoder_out_for_skip: Optional[Tensor] = None
        self.apply(self.initialize_weights)

    def forward_head(self, normalized_obs_dict: Dict[str, Tensor]) -> Tensor:
        x = self.encoder(normalized_obs_dict)
        self._encoder_out_for_skip = x
        return x

    def forward_core(self, head_output: Tensor, rnn_states):
        return self.core(head_output, rnn_states)

    def forward_tail(self, core_output: Tensor, values_only: bool, sample_actions: bool) -> TensorDict:
        if self._encoder_out_for_skip is None:
            raise RuntimeError(
                "Nav2DSkipActorCriticSharedWeights: forward_tail called without forward_head "
                "(missing encoder skip cache)."
            )
        enc = self._encoder_out_for_skip
        self._encoder_out_for_skip = None
        if core_output.shape[:-1] != enc.shape[:-1]:
            raise RuntimeError(
                f"Skip concat batch mismatch: core_output {tuple(core_output.shape)} vs encoder {tuple(enc.shape)}"
            )
        dec_in = self.concat_norm(torch.cat([core_output, enc], dim=-1))
        decoder_output = self.decoder(dec_in)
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


def make_nav2d_skip_actor_critic_func(cfg: Config, obs_space: ObsSpace, action_space: ActionSpace) -> ActorCritic:
    """Use skip connection when weights are shared; otherwise keep Sample Factory default."""
    mf = global_model_factory()
    if cfg.actor_critic_share_weights:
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
    return Nav2DSampleFactoryWrapper(env, cfg=cfg, env_config=env_config)


def register_nav2d_sf_components() -> None:
    register_env(NAV2D_SF_ENV_NAME, make_nav2d_sf_env)
    mf = global_model_factory()
    mf.register_encoder_factory(make_pair_image_nav2d_encoder)
    mf.register_actor_critic_factory(make_nav2d_skip_actor_critic_func)


def add_nav2d_sf_args(_env: Optional[str], parser: argparse.ArgumentParser, evaluation: bool = False) -> None:
    del evaluation
    p = parser
    p.add_argument(
        "--nav2d_env_class",
        type=str,
        default="opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6RoomProcUnseenWallAvoid",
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
    p.add_argument("--nav2d_lstm_tl_dropout_p", type=float, default=0.0, help="TimeLockedDropout on fused features.")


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
        num_envs_per_worker=4,
        worker_num_splits=2,
        rollout=128,
        batch_size=512,
        num_batches_per_epoch=64,
        num_epochs=1,
        gamma=0.999,
        ppo_clip_ratio=0.2,
        learning_rate=1e-3,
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
        train_for_env_steps=5_000_000,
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
