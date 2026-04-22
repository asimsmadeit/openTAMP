import torch as th
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, MlpExtractor
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy, ActorCriticPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.distributions import Distribution

from typing import Any, Optional, Union

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    CombinedExtractor,
    FlattenExtractor,
    MlpExtractor,
    NatureCNN,
)
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.utils import zip_strict
from torch import nn

from sb3_contrib.common.recurrent.type_aliases import RNNStates
from opentamp.minimal_tamp.model_utils import (
    AntiAliasDownsample2D,
    PairCNNBackboneDualPool,
    TimeLockedDropout,
)

class ImageCNNFeatureExtractor(BaseFeaturesExtractor):
    """
    CNN feature extractor matching the CNN used in ImageVecLSTM models from minimal_tamp.model_utils:
      - Conv2d(img_channels, 32, kernel_size=3, stride=2, padding=1), ReLU
      - Conv2d(32, 64, kernel_size=3, stride=2, padding=1), ReLU
      - Conv2d(64, 128, kernel_size=3, stride=2, padding=1), ReLU
      - Flatten
      - Linear(n_flat -> features_dim), ReLU

    Assumes observations are images with shape (C, H, W). If your env emits HWC,
    use VecTransposeImage to convert to CHW.
    """

    def __init__(self, observation_space, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        
        channels, height, width = 3, 64, 64

        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )

        with th.no_grad():
            n_flat = self.cnn(th.zeros(1, channels, height, width)).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flat, features_dim),
            nn.ReLU(),
        )

        self._features_dim = features_dim

    def forward(self, observations: th.Tensor) -> th.Tensor:
        # Reshape input to (batch_size, 3, 64, 64) if needed
        if observations.dim() == 2:
            # Assuming flattened input: (batch_size, 3*64*64)
            observations = observations.view(-1, 3, 64, 64)
        elif observations.dim() == 4 and observations.shape[-1] == 3:
            # Input is (batch_size, H, W, C) - transpose to (batch_size, C, H, W)
            observations = observations.permute(0, 3, 1, 2)
        x = self.cnn(observations)
        x = self.linear(x)
        return x 
    
class PairImageCNNFeatureExtractor(BaseFeaturesExtractor):
    """
    CNN feature extractor matching the CNN used in ImageVecLSTM models from minimal_tamp.model_utils:
      - Conv2d(img_channels, 32, kernel_size=3, stride=2, padding=1), ReLU
      - Conv2d(32, 64, kernel_size=3, stride=2, padding=1), ReLU
      - Conv2d(64, 128, kernel_size=3, stride=2, padding=1), ReLU
      - Flatten
      - Linear(n_flat -> features_dim), ReLU

    Assumes observations are images with shape (C, H, W). If your env emits HWC,
    use VecTransposeImage to convert to CHW.
    """

    def __init__(self, observation_space, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        
        channels, height, width = 3, 64, 64

        self.cnn1 = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((16, 16)),
            nn.Flatten(),
        )
        self.cnn2 = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((16, 16)),
            nn.Flatten(),
        )
        with th.no_grad():
            n_flat = self.cnn1(th.zeros(1, channels, height, width)).shape[1]
            n_flat2 = self.cnn2(th.zeros(1, channels, height, width)).shape[1]

        self.linear1 = nn.Sequential(
            nn.Linear(n_flat, features_dim),
            nn.LayerNorm(features_dim, elementwise_affine=True),
            nn.ReLU(inplace=True),
        )

        self.linear2 = nn.Sequential(
            nn.Linear(n_flat2, features_dim),
            nn.LayerNorm(features_dim, elementwise_affine=True),
            nn.ReLU(inplace=True),
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * features_dim, features_dim),
            nn.ReLU(inplace=True),
            nn.Linear(features_dim, features_dim),
            nn.ReLU(inplace=True),
            nn.Linear(features_dim, features_dim),
            nn.LayerNorm(features_dim, elementwise_affine=False),
        )

        self._features_dim = features_dim

    def forward(self, observations: th.Tensor) -> th.Tensor:
        # Reshape input to (batch_size, 3, 64, 64) if needed
        if observations.dim() == 2:
            # Assuming flattened input: (batch_size, 3*64*64)
            observations = observations.view(-1, 6, 64, 64)
            observations1 = observations[:, :3, :, :]
            observations2 = observations[:, 3:, :, :]
        elif observations.dim() == 4 and observations.shape[-1] == 3:
            # Input is (batch_size, H, W, C) - transpose to (batch_size, C, H, W)
            observations = observations.permute(0, 3, 1, 2)
            observations1 = observations
            observations2 = observations
        x1 = self.cnn1(observations1)
        x2 = self.cnn2(observations2)
        x1 = self.linear1(x1)
        x2 = self.linear2(x2)
        fused = th.cat([x1, x2], dim=-1)
        fused = self.fusion_mlp(fused)
        return fused 


class PairImageVecCNNFeatureExtractor(BaseFeaturesExtractor):
    """
    CNN feature extractor with additional vector input that processes two images and concatenates
    a 13-dimensional vector to the final embedding.
    
    Vision backend (copied from ImagePairVecFusion in model_utils):
      - Conv2d(3, 32, kernel_size=3, stride=1, padding=1), ReLU
      - Conv2d(32, 64, kernel_size=3, stride=2, padding=1), ReLU
      - Conv2d(64, 64, kernel_size=3, stride=1, padding=1), ReLU
      - Conv2d(64, 96, kernel_size=3, stride=2, padding=1), ReLU
      - Conv2d(96, 96, kernel_size=3, stride=1, padding=1), ReLU
      - AdaptiveAvgPool2d((8, 8)), Flatten
      - Linear(n_flat -> features_dim), LayerNorm(features_dim), ReLU
    
    Expects observations to be a flattened vector containing:
    - Two images (2 * 3 * 64 * 64 elements)
    - Vector features (13 elements)
    """

    def __init__(self, observation_space, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        
        channels, height, width = 3, 64, 64
        self.vec_dim = 13

        self.cnn1 = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((16, 16)),
            nn.Flatten(),
        )
        self.cnn2 = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((16, 16)),
            nn.Flatten(),
        )
        
        with th.no_grad():
            n_flat = self.cnn1(th.zeros(1, channels, height, width)).shape[1]
            n_flat2 = self.cnn2(th.zeros(1, channels, height, width)).shape[1]

        self.linear1 = nn.Sequential(
            nn.Linear(n_flat, features_dim),
            nn.LayerNorm(features_dim, elementwise_affine=True),
            nn.ReLU(inplace=True),
        )

        self.linear2 = nn.Sequential(
            nn.Linear(n_flat2, features_dim),
            nn.LayerNorm(features_dim, elementwise_affine=True),
            nn.ReLU(inplace=True),
        )

        self.fusion_linear = nn.Sequential(
            nn.Linear(features_dim * 2 + self.vec_dim, features_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(features_dim * 2, features_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(features_dim * 2, features_dim * 2),
            nn.LayerNorm(features_dim * 2, elementwise_affine=False),
        )

        # Final features dimension includes both CNN outputs and vector
        self._features_dim = features_dim * 2

    def forward(self, observations: th.Tensor) -> th.Tensor:
        batch_size = observations.shape[0]
        
        # Split the observation into image and vector parts
        img_size = 2 * 3 * 64 * 64  # Two 3-channel 64x64 images
        
        # Extract images and vector
        img_obs = observations[:, :img_size]
        vec_obs = observations[:, img_size:img_size + self.vec_dim]
        
        # Reshape images to (batch_size, 6, 64, 64) then split into two 3-channel images
        img_obs = img_obs.view(batch_size, 6, 64, 64)
        observations1 = img_obs[:, :3, :, :]
        observations2 = img_obs[:, 3:, :, :]
        
        # Process through CNNsL
        x1 = self.cnn1(observations1)
        x2 = self.cnn2(observations2)
        x1 = self.linear1(x1)
        x2 = self.linear2(x2)
        
        # Concatenate CNN features and vector
        x = th.cat([x1, x2, vec_obs], dim=-1)
        x = self.fusion_linear(x)
        return x


class ImagePairVecFusionLSTMNetFlatPreLSTMFeatureExtractor(BaseFeaturesExtractor):
    """
    SB3 feature extractor aligned with the vision + fusion stack of
    ``ImagePairVecFusionLSTMNetFlat*`` in ``minimal_tamp.model_utils``, **images only**
    (no vector channel). Same pipeline through the tensor that those nets feed to the
    LSTM after fusion: ``PairCNNBackboneDualPool`` -> ``fusion_mlp`` -> ``TimeLockedDropout``.

    **Observation layout:** flattened ``[img1 | img2]`` only, each image ``C * H * W`` in
    channel-first raster order; reshaped to ``(B, 6, H, W)`` and split into two ``(B, C, H, W)``.

    **Output** shape: ``(batch, 2 * cnn_latent_dim)`` (registered as ``features_dim``).

    Defaults follow ``ImagePairVecFusionLSTMNetFlatCrossEntropy`` (``cnn_latent_dim=256``).
    Use ``cnn_latent_dim=128`` for the MSE variant width.

    ``features_dim`` in policy kwargs is an alias for ``cnn_latent_dim``; ``img_dim`` sets
    ``img_shape`` to ``(3, img_dim, img_dim)``.
    """

    def __init__(
        self,
        observation_space,
        cnn_latent_dim: int = 256,
        img_shape: tuple = (3, 64, 64),
        use_spatial_softmax: bool = False,
        lstm_tl_dropout_p: float = 0.0,
        features_dim: Optional[int] = None,
        img_dim: Optional[int] = None,
    ) -> None:
        if img_dim is not None:
            d = int(img_dim)
            img_shape = (3, d, d)
        if features_dim is not None:
            cnn_latent_dim = int(features_dim)
        out_dim = 2 * cnn_latent_dim
        super().__init__(observation_space, out_dim)
        self.cnn_latent_dim = cnn_latent_dim
        self.img_shape = img_shape
        c, h, w = img_shape
        self._img_c, self._img_h, self._img_w = int(c), int(h), int(w)
        self._img_flat = int(c * h * w)

        self.backbone = PairCNNBackboneDualPool(
            img_shape, cnn_latent_dim, use_spatial_softmax=use_spatial_softmax
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.Linear(2 * cnn_latent_dim, 2 * cnn_latent_dim),
            nn.SiLU(),
            nn.LayerNorm(2 * cnn_latent_dim, elementwise_affine=True),
        )
        self.lstm_input_dropout = TimeLockedDropout(lstm_tl_dropout_p)
        self.apply(self._init_weights_flat)

    def _init_weights_flat(self, module: nn.Module) -> None:
        """Same rules as ``ImagePairVecFusionLSTMNetFlatCrossEntropy.init_weights``."""
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if "weight_ih" in name:
                    nn.init.orthogonal_(param)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(param)
                elif "bias" in name:
                    nn.init.constant_(param, 0)
                    if "bias_ih" in name:
                        hidden_size = param.size(0) // 4
                        param.data[hidden_size : 2 * hidden_size].fill_(1.0)
        elif isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="relu")
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        batch_size = observations.shape[0]
        img_bytes = 2 * self._img_flat
        img_obs = observations[:, :img_bytes]

        img_obs = img_obs.view(batch_size, 2 * self._img_c, self._img_h, self._img_w)
        obs1 = img_obs[:, : self._img_c, :, :]
        obs2 = img_obs[:, self._img_c :, :, :]

        lat1, lat2 = self.backbone(obs1, obs2)
        fusion_input = th.cat([lat1, lat2], dim=-1)
        fused_features = self.fusion_mlp(fusion_input)
        # Match TimeLockedDropout on (batch, seq, feat): single-step -> seq=1
        lstm_input = self.lstm_input_dropout(fused_features.unsqueeze(1)).squeeze(1)
        return lstm_input


class PairImageFusionCNNFeatureExtractor(BaseFeaturesExtractor):
    """
    CNN feature extractor that processes two images using the same vision + fusion
    feature pipeline as ImagePairVecFusionLSTMNetCrossEntropy in minimal_tamp.model_utils:
      - Two deeper CNN encoders (no pooling inside the CNN stacks)
      - AdaptiveAvgPool2d and AdaptiveMaxPool2d applied to each stream output
      - Per-pool linear heads with LayerNorm to produce per-image latents
      - Fusion MLP over [avg1, max1, avg2, max2] -> fused features

    Output equals the "fused_features" used by that network (shape: 2 * features_dim).
    Expects observations as a flattened vector containing two img_dim x img_dim RGB images.
    """

    def __init__(self, observation_space, features_dim: int = 128, img_dim: int = 64):
        super().__init__(observation_space, features_dim)
        self._img_dim = img_dim

        channels, height, width = 3, img_dim, img_dim
        # CNN encoders (no pooling inside, mirrors model_utils ImagePairVecFusionLSTMNetCrossEntropy)
        self.cnn_conv1 = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.cnn_conv2 = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )

        # Separate adaptive pooling heads (avg and max), matching model_utils
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.adaptive_max_pool = nn.AdaptiveMaxPool2d((8, 8))

        # Compute flattened size after pooling
        with th.no_grad():
            dummy = th.zeros(1, channels, height, width)
            conv_out = self.cnn_conv1(dummy)
            n_flat = self.adaptive_avg_pool(conv_out).reshape(1, -1).shape[1]

        # Per-pool linear heads with LayerNorm (one set per stream)
        self.cnn_avg_linear1 = nn.Sequential(
            nn.LayerNorm(n_flat, elementwise_affine=True),
            nn.Linear(n_flat, features_dim),
            nn.ReLU(inplace=True),
        )
        self.cnn_max_linear1 = nn.Sequential(
            nn.LayerNorm(n_flat, elementwise_affine=True),
            nn.Linear(n_flat, features_dim),
            nn.ReLU(inplace=True),
        )
        self.cnn_avg_linear2 = nn.Sequential(
            nn.LayerNorm(n_flat, elementwise_affine=True),
            nn.Linear(n_flat, features_dim),
            nn.ReLU(inplace=True),
        )
        self.cnn_max_linear2 = nn.Sequential(
            nn.LayerNorm(n_flat, elementwise_affine=True),
            nn.Linear(n_flat, features_dim),
            nn.ReLU(inplace=True),
        )

        # Fusion MLP: [avg1, max1, avg2, max2] -> fused_features
        self.fusion_mlp = nn.Sequential(
            nn.Linear(4 * features_dim, 2 * features_dim),
            nn.ReLU(inplace=True),
            nn.Linear(2 * features_dim, 2 * features_dim),
            nn.ReLU(inplace=True),
            nn.Linear(2 * features_dim, 2 * features_dim),
            nn.LayerNorm(2 * features_dim, elementwise_affine=True),
        )

        self._features_dim = features_dim * 2

    def forward(self, observations: th.Tensor) -> th.Tensor:
        batch_size = observations.shape[0]
        hw = getattr(self, '_img_dim', 64)  # backward compat for older checkpoints

        # Split flattened observation into images
        img_size = 2 * 3 * hw * hw
        img_obs = observations[:, :img_size]

        # Reshape images to (B, 6, hw, hw) then split into two 3-channel images
        img_obs = img_obs.view(batch_size, 6, hw, hw)
        observations1 = img_obs[:, :3, :, :]
        observations2 = img_obs[:, 3:, :, :]

        # CNN encoders
        feats1 = self.cnn_conv1(observations1)
        feats2 = self.cnn_conv2(observations2)

        # Apply adaptive pooling heads
        avg1 = self.adaptive_avg_pool(feats1).flatten(1)
        max1 = self.adaptive_max_pool(feats1).flatten(1)
        avg2 = self.adaptive_avg_pool(feats2).flatten(1)
        max2 = self.adaptive_max_pool(feats2).flatten(1)

        # Per-pool linear heads
        lat_avg1 = self.cnn_avg_linear1(avg1)
        lat_max1 = self.cnn_max_linear1(max1)
        lat_avg2 = self.cnn_avg_linear2(avg2)
        lat_max2 = self.cnn_max_linear2(max2)

        # Fusion (matches fused_features in model_utils network)
        fusion_input = th.cat([lat_avg1, lat_max1, lat_avg2, lat_max2], dim=-1)
        fused = self.fusion_mlp(fusion_input)
        return fused


class FeedforwardMlpLSTMPolicy(RecurrentActorCriticPolicy):
    def _build_mlp_extractor(self) -> None:
        """
        Create the policy and value networks.
        Part of the layers can be shared.
        """
        # Add learned layer norm for concatenated features
        self.concat_layer_norm = nn.LayerNorm(self.lstm_output_dim + self.features_dim)
        
        self.mlp_extractor = MlpExtractor(
            self.lstm_output_dim + self.features_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )
    
    def forward(
        self,
        obs: th.Tensor,
        lstm_states: RNNStates,
        episode_starts: th.Tensor,
        deterministic: bool = False,
    ) -> tuple:
        """
        Forward pass in all the networks (actor and critic)

        :param obs: Observation. Observation
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :param deterministic: Whether to sample or use deterministic actions
        :return: action, value and log probability of the action
        """
        # Preprocess the observation if needed
        features = self.extract_features(obs)
        if self.share_features_extractor:
            pi_features = vf_features = features  # alis
        else:
            pi_features, vf_features = features
        # latent_pi, latent_vf = self.mlp_extractor(features)
        latent_pi, lstm_states_pi = self._process_sequence(pi_features, lstm_states.pi, episode_starts, self.lstm_actor)
        if self.lstm_critic is not None:
            latent_vf, lstm_states_vf = self._process_sequence(vf_features, lstm_states.vf, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            # Re-use LSTM features but do not backpropagate
            latent_vf = latent_pi.detach()
            lstm_states_vf = (lstm_states_pi[0].detach(), lstm_states_pi[1].detach())
        else:
            # Critic only has a feedforward network
            latent_vf = self.critic(vf_features)
            lstm_states_vf = lstm_states_pi

        # Get the final timestep features for concatenation
        if len(pi_features.shape) == 3:  # [batch, seq, features]
            final_pi_features = pi_features[:, -1, :]  # [batch, features]
            final_vf_features = vf_features[:, -1, :]  # [batch, features]
        else:  # [batch, features] - single timestep
            final_pi_features = pi_features
            final_vf_features = vf_features

        # Concatenate LSTM output with final features
        latent_pi = th.cat([latent_pi, final_pi_features], dim=-1)
        latent_vf = th.cat([latent_vf, final_vf_features], dim=-1)

        # Apply learned layer norm to concatenated features
        latent_pi = self.concat_layer_norm(latent_pi)
        latent_vf = self.concat_layer_norm(latent_vf)

        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)

        # Evaluate the values for the given observations
        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions, values, log_prob, RNNStates(lstm_states_pi, lstm_states_vf)


    def get_distribution(
        self,
        obs: th.Tensor,
        lstm_states: tuple,
        episode_starts: th.Tensor,
    ) -> tuple:
        """
        Get the current policy distribution given the observations.

        :param obs: Observation.
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :return: the action distribution and new hidden states.
        """
        # Call the method from the parent of the parent class
        features = super(ActorCriticPolicy, self).extract_features(obs, self.pi_features_extractor)
        latent_pi, lstm_states = self._process_sequence(features, lstm_states, episode_starts, self.lstm_actor)
        latent_pi = th.cat([latent_pi, features], dim=-1)
        latent_pi = self.concat_layer_norm(latent_pi)
        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        return self._get_action_dist_from_latent(latent_pi), lstm_states



    def predict_values(
        self,
        obs: th.Tensor,
        lstm_states: tuple,
        episode_starts: th.Tensor,
    ) -> th.Tensor:
        """
        Get the estimated values according to the current policy given the observations.

        :param obs: Observation.
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :return: the estimated values.
        """
        # Call the method from the parent of the parent class
        features = super(ActorCriticPolicy, self).extract_features(obs, self.vf_features_extractor)
    
        if self.lstm_critic is not None:
            latent_vf, lstm_states_vf = self._process_sequence(features, lstm_states, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            # Use LSTM from the actor
            latent_pi, _ = self._process_sequence(features, lstm_states, episode_starts, self.lstm_actor)
            latent_vf = latent_pi.detach()
        else:
            latent_vf = self.critic(features)

        latent_vf = th.cat([latent_vf, features], dim=-1)
        latent_vf = self.concat_layer_norm(latent_vf)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)
        return self.value_net(latent_vf)




    def evaluate_actions(
        self, obs: th.Tensor, actions: th.Tensor, lstm_states: RNNStates, episode_starts: th.Tensor
    ) -> tuple:
        """
        Evaluate actions according to the current policy,
        given the observations.

        :param obs: Observation.
        :param actions:
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :return: estimated value, log likelihood of taking those actions
            and entropy of the action distribution.
        """
        # Preprocess the observation if needed
        features = self.extract_features(obs)
        if self.share_features_extractor:
            pi_features = vf_features = features  # alias
        else:
            pi_features, vf_features = features
        latent_pi, _ = self._process_sequence(pi_features, lstm_states.pi, episode_starts, self.lstm_actor)
        if self.lstm_critic is not None:
            latent_vf, _ = self._process_sequence(vf_features, lstm_states.vf, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            latent_vf = latent_pi.detach()
        else:
            latent_vf = self.critic(vf_features)

        latent_pi = th.cat([latent_pi, pi_features], dim=-1)
        latent_vf = th.cat([latent_vf, vf_features], dim=-1)

        latent_pi = self.concat_layer_norm(latent_pi)
        latent_vf = self.concat_layer_norm(latent_vf)

        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)

        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        return values, log_prob, distribution.entropy()



    def _predict(
        self,
        observation: th.Tensor,
        lstm_states: tuple,
        episode_starts: th.Tensor,
        deterministic: bool = False,
    ) -> tuple:
        """
        Get the action according to the policy for a given observation.

        :param observation:
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :param deterministic: Whether to use stochastic or deterministic actions
        :return: Taken action according to the policy and hidden states of the RNN
        """
        distribution, lstm_states = self.get_distribution(observation, lstm_states, episode_starts)
        return distribution.get_actions(deterministic=deterministic), lstm_states


    def predict(
        self,
        observation: Union,
        state: Optional = None,
        episode_start: Optional = None,
        deterministic: bool = False,
    ) -> tuple:
        """
        Get the policy action from an observation (and optional hidden state).
        Includes sugar-coating to handle different observations (e.g. normalizing images).

        :param observation: the input observation
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :param deterministic: Whether or not to return deterministic actions.
        :return: the model's action and the next hidden state
            (used in recurrent policies)
        """
        # Switch to eval mode (this affects batch norm / dropout)
        self.set_training_mode(False)

        observation, vectorized_env = self.obs_to_tensor(observation)

        if isinstance(observation, dict):
            n_envs = observation[next(iter(observation.keys()))].shape[0]
        else:
            n_envs = observation.shape[0]
        # state : (n_layers, n_envs, dim)
        if state is None:
            # Initialize hidden states to zeros
            state = np.concatenate([np.zeros(self.lstm_hidden_state_shape) for _ in range(n_envs)], axis=1)
            state = (state, state)

        if episode_start is None:
            episode_start = np.array([False for _ in range(n_envs)])

        with th.no_grad():
            # Convert to PyTorch tensors
            states = th.tensor(state[0], dtype=th.float32, device=self.device), th.tensor(
                state[1], dtype=th.float32, device=self.device
            )
            episode_starts = th.tensor(episode_start, dtype=th.float32, device=self.device)
            actions, states = self._predict(
                observation, lstm_states=states, episode_starts=episode_starts, deterministic=deterministic
            )
            states = (states[0].cpu().numpy(), states[1].cpu().numpy())

        # Convert to numpy
        actions = actions.cpu().numpy()

        if isinstance(self.action_space, spaces.Box):
            if self.squash_output:
                # Rescale to proper domain when using squashing
                actions = self.unscale_action(actions)
            else:
                # Actions could be on arbitrary scale, so clip the actions to avoid
                # out of bound error (e.g. if sampling from a Gaussian distribution)
                actions = np.clip(actions, self.action_space.low, self.action_space.high)

        # Remove batch dimension if needed
        if not vectorized_env:
            actions = actions.squeeze(axis=0)

        return actions, states


class AuxiliaryFeedforwardMlpLSTMPolicy(FeedforwardMlpLSTMPolicy):
    """
    Policy with auxiliary prediction heads for categorical domain facts (should_switch_room, has_seen_target).
    One head per aux target in aux_target_dims; each head is placed after features + LSTM, before actor/critic.
    aux_target_dims: dict e.g. {'should_switch_room': 2, 'has_seen_target': 2} — dim is number of classes.
    """
    def __init__(self, *args, aux_target_dims=None, **kwargs):
        self.aux_target_dims = aux_target_dims or {}
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        super()._build_mlp_extractor()
        latent_dim = self.lstm_output_dim + self.features_dim
        if len(self.aux_target_dims) > 0:
            self.aux_heads = nn.ModuleDict()
            for key, dim in self.aux_target_dims.items():
                self.aux_heads[key] = nn.Sequential(
                    nn.Linear(latent_dim, 256),
                    nn.ReLU(inplace=True),
                    nn.Linear(256, dim),
                )
        else:
            self.aux_heads = None

    def _get_actor_latent(self, obs, lstm_states, episode_starts):
        """Extract latent used for actor (before action distribution)."""
        features = self.extract_features(obs)
        if self.share_features_extractor:
            pi_features = features
        else:
            pi_features = features[0]
        latent_pi, _ = self._process_sequence(pi_features, lstm_states.pi, episode_starts, self.lstm_actor)
        if len(pi_features.shape) == 3:
            final_pi_features = pi_features[:, -1, :]
        else:
            final_pi_features = pi_features
        latent = th.cat([latent_pi, final_pi_features], dim=-1)
        latent = self.concat_layer_norm(latent)
        return latent

    def get_auxiliary_prediction(self, obs, lstm_states, episode_starts):
        """Predict auxiliary targets from latent. Returns concatenated tensor (batch, sum(dims)) in aux_target_dims order."""
        if self.aux_heads is None:
            return None
        latent = self._get_actor_latent(obs, lstm_states, episode_starts)
        preds = [self.aux_heads[key](latent) for key in self.aux_target_dims]
        return th.cat(preds, dim=-1)
    
    def forward(
        self,
        obs: th.Tensor,
        lstm_states: RNNStates,
        episode_starts: th.Tensor,
        deterministic: bool = False,
    ) -> tuple:
        """
        Forward pass in all the networks (actor and critic)

        :param obs: Observation. Observation
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :param deterministic: Whether to sample or use deterministic actions
        :return: action, value and log probability of the action
        """
        # Preprocess the observation if needed
        features = self.extract_features(obs)
        if self.share_features_extractor:
            pi_features = vf_features = features  # alis
        else:
            pi_features, vf_features = features
        # latent_pi, latent_vf = self.mlp_extractor(features)
        latent_pi, lstm_states_pi = self._process_sequence(pi_features, lstm_states.pi, episode_starts, self.lstm_actor)
        if self.lstm_critic is not None:
            latent_vf, lstm_states_vf = self._process_sequence(vf_features, lstm_states.vf, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            # Re-use LSTM features but do not backpropagate
            latent_vf = latent_pi.detach()
            lstm_states_vf = (lstm_states_pi[0].detach(), lstm_states_pi[1].detach())
        else:
            # Critic only has a feedforward network
            latent_vf = self.critic(vf_features)
            lstm_states_vf = lstm_states_pi

        # Get the final timestep features for concatenation
        if len(pi_features.shape) == 3:  # [batch, seq, features]
            final_pi_features = pi_features[:, -1, :]  # [batch, features]
            final_vf_features = vf_features[:, -1, :]  # [batch, features]
        else:  # [batch, features] - single timestep
            final_pi_features = pi_features
            final_vf_features = vf_features

        # Concatenate LSTM output with final features
        latent_pi = th.cat([latent_pi, final_pi_features], dim=-1)
        latent_vf = th.cat([latent_vf, final_vf_features], dim=-1)

        # Apply learned layer norm to concatenated features
        latent_pi = self.concat_layer_norm(latent_pi)
        latent_vf = self.concat_layer_norm(latent_vf)

        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)

        # Evaluate the values for the given observations
        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions, values, log_prob, RNNStates(lstm_states_pi, lstm_states_vf)


    def get_distribution(
        self,
        obs: th.Tensor,
        lstm_states: tuple,
        episode_starts: th.Tensor,
    ) -> tuple:
        """
        Get the current policy distribution given the observations.

        :param obs: Observation.
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :return: the action distribution and new hidden states.
        """
        # Call the method from the parent of the parent class
        features = super(ActorCriticPolicy, self).extract_features(obs, self.pi_features_extractor)
        latent_pi, lstm_states = self._process_sequence(features, lstm_states, episode_starts, self.lstm_actor)
        latent_pi = th.cat([latent_pi, features], dim=-1)
        latent_pi = self.concat_layer_norm(latent_pi)
        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        return self._get_action_dist_from_latent(latent_pi), lstm_states



    def predict_values(
        self,
        obs: th.Tensor,
        lstm_states: tuple,
        episode_starts: th.Tensor,
    ) -> th.Tensor:
        """
        Get the estimated values according to the current policy given the observations.

        :param obs: Observation.
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :return: the estimated values.
        """
        # Call the method from the parent of the parent class
        features = super(ActorCriticPolicy, self).extract_features(obs, self.vf_features_extractor)
    
        if self.lstm_critic is not None:
            latent_vf, lstm_states_vf = self._process_sequence(features, lstm_states, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            # Use LSTM from the actor
            latent_pi, _ = self._process_sequence(features, lstm_states, episode_starts, self.lstm_actor)
            latent_vf = latent_pi.detach()
        else:
            latent_vf = self.critic(features)

        latent_vf = th.cat([latent_vf, features], dim=-1)
        latent_vf = self.concat_layer_norm(latent_vf)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)
        return self.value_net(latent_vf)




    def evaluate_actions(
        self, obs: th.Tensor, actions: th.Tensor, lstm_states: RNNStates, episode_starts: th.Tensor
    ) -> tuple:
        """
        Evaluate actions according to the current policy,
        given the observations.

        :param obs: Observation.
        :param actions:
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :return: estimated value, log likelihood of taking those actions
            and entropy of the action distribution.
        """
        # Preprocess the observation if needed
        features = self.extract_features(obs)
        if self.share_features_extractor:
            pi_features = vf_features = features  # alias
        else:
            pi_features, vf_features = features
        latent_pi, _ = self._process_sequence(pi_features, lstm_states.pi, episode_starts, self.lstm_actor)
        if self.lstm_critic is not None:
            latent_vf, _ = self._process_sequence(vf_features, lstm_states.vf, episode_starts, self.lstm_critic)
        elif self.shared_lstm:
            latent_vf = latent_pi.detach()
        else:
            latent_vf = self.critic(vf_features)

        latent_pi = th.cat([latent_pi, pi_features], dim=-1)
        latent_vf = th.cat([latent_vf, vf_features], dim=-1)

        latent_pi = self.concat_layer_norm(latent_pi)
        latent_vf = self.concat_layer_norm(latent_vf)

        latent_pi = self.mlp_extractor.forward_actor(latent_pi)
        latent_vf = self.mlp_extractor.forward_critic(latent_vf)

        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        return values, log_prob, distribution.entropy()



    def _predict(
        self,
        observation: th.Tensor,
        lstm_states: tuple,
        episode_starts: th.Tensor,
        deterministic: bool = False,
    ) -> tuple:
        """
        Get the action according to the policy for a given observation.

        :param observation:
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :param deterministic: Whether to use stochastic or deterministic actions
        :return: Taken action according to the policy and hidden states of the RNN
        """
        distribution, lstm_states = self.get_distribution(observation, lstm_states, episode_starts)
        return distribution.get_actions(deterministic=deterministic), lstm_states


    def predict(
        self,
        observation: Union,
        state: Optional = None,
        episode_start: Optional = None,
        deterministic: bool = False,
    ) -> tuple:
        """
        Get the policy action from an observation (and optional hidden state).
        Includes sugar-coating to handle different observations (e.g. normalizing images).

        :param observation: the input observation
        :param lstm_states: The last hidden and memory states for the LSTM.
        :param episode_starts: Whether the observations correspond to new episodes
            or not (we reset the lstm states in that case).
        :param deterministic: Whether or not to return deterministic actions.
        :return: the model's action and the next hidden state
            (used in recurrent policies)
        """
        # Switch to eval mode (this affects batch norm / dropout)
        self.set_training_mode(False)

        observation, vectorized_env = self.obs_to_tensor(observation)

        if isinstance(observation, dict):
            n_envs = observation[next(iter(observation.keys()))].shape[0]
        else:
            n_envs = observation.shape[0]
        # state : (n_layers, n_envs, dim)
        if state is None:
            # Initialize hidden states to zeros
            state = np.concatenate([np.zeros(self.lstm_hidden_state_shape) for _ in range(n_envs)], axis=1)
            state = (state, state)

        if episode_start is None:
            episode_start = np.array([False for _ in range(n_envs)])

        with th.no_grad():
            # Convert to PyTorch tensors
            states = th.tensor(state[0], dtype=th.float32, device=self.device), th.tensor(
                state[1], dtype=th.float32, device=self.device
            )
            episode_starts = th.tensor(episode_start, dtype=th.float32, device=self.device)
            actions, states = self._predict(
                observation, lstm_states=states, episode_starts=episode_starts, deterministic=deterministic
            )
            states = (states[0].cpu().numpy(), states[1].cpu().numpy())

        # Convert to numpy
        actions = actions.cpu().numpy()

        if isinstance(self.action_space, spaces.Box):
            if self.squash_output:
                # Rescale to proper domain when using squashing
                actions = self.unscale_action(actions)
            else:
                # Actions could be on arbitrary scale, so clip the actions to avoid
                # out of bound error (e.g. if sampling from a Gaussian distribution)
                actions = np.clip(actions, self.action_space.low, self.action_space.high)

        # Remove batch dimension if needed
        if not vectorized_env:
            actions = actions.squeeze(axis=0)

        return actions, states


class DualRateLSTM(nn.Module):
    """
    Dual-rate LSTM: fast stream at every timestep, slow stream every `stride` steps.
    Slow hidden is held constant between updates and concatenated with fast hidden.

    Output dim = fast_hidden_size + slow_hidden_size.
    State is packed as (h, c) where each = concat(fast, slow) along the hidden dim,
    making it buffer-compatible with a single LSTM of size fast+slow.
    """

    def __init__(self, input_size, fast_hidden_size=256, slow_hidden_size=256, stride=10):
        super().__init__()
        self.input_size = input_size
        self.fast_hidden_size = fast_hidden_size
        self.slow_hidden_size = slow_hidden_size
        self.hidden_size = fast_hidden_size + slow_hidden_size
        self.stride = stride
        self.num_layers = 1
        self.fast_lstm = nn.LSTM(input_size, fast_hidden_size, num_layers=1, batch_first=False)
        self.slow_lstm = nn.LSTM(input_size, slow_hidden_size, num_layers=1, batch_first=False)
        # For testing: which (t, b) positions fired a slow update
        self._last_slow_fire_mask = None

    def forward(self, x, state, episode_starts, step_counters):
        """
        Args:
            x: (T, B, D) feature sequence
            state: (h, c) each (1, B, fast_hidden + slow_hidden)
            episode_starts: (T, B) float (1.0 = new episode)
            step_counters: (T, B) long — env step within episode

        Returns:
            output: (T, B, fast_hidden + slow_hidden)
            new_state: (h, c) packed
        """
        T, B, _ = x.shape

        # Unpack combined state into fast and slow
        h, c = state
        h_fast = h[:, :, :self.fast_hidden_size].contiguous()
        c_fast = c[:, :, :self.fast_hidden_size].contiguous()
        h_slow = h[:, :, self.fast_hidden_size:].contiguous()
        c_slow = c[:, :, self.fast_hidden_size:].contiguous()

        h_fast_out = []
        h_slow_out = []
        slow_fire_mask = []

        for t in range(T):
            # Reset both streams on episode start
            reset = (1.0 - episode_starts[t]).view(1, B, 1)
            h_fast = h_fast * reset
            c_fast = c_fast * reset
            h_slow = h_slow * reset
            c_slow = c_slow * reset

            # Fast stream: every step
            _, (h_fast, c_fast) = self.fast_lstm(x[t : t + 1], (h_fast, c_fast))
            h_fast_out.append(h_fast.squeeze(0))

            # Slow stream: fire when step_counter % stride == 0
            fires = (step_counters[t].long() % self.stride == 0)  # (B,)
            slow_fire_mask.append(fires)

            if fires.any():
                _, (h_slow_new, c_slow_new) = self.slow_lstm(x[t : t + 1], (h_slow, c_slow))
                f = fires.float().view(1, B, 1)
                h_slow = h_slow_new * f + h_slow * (1.0 - f)
                c_slow = c_slow_new * f + c_slow * (1.0 - f)

            h_slow_out.append(h_slow.squeeze(0))

        self._last_slow_fire_mask = th.stack(slow_fire_mask, dim=0)  # (T, B)

        output = th.cat(
            [th.stack(h_fast_out, dim=0), th.stack(h_slow_out, dim=0)], dim=-1
        )  # (T, B, fast+slow)

        h_out = th.cat([h_fast, h_slow], dim=-1)
        c_out = th.cat([c_fast, c_slow], dim=-1)
        return output, (h_out, c_out)


class DualRateLstmPolicy(FeedforwardMlpLSTMPolicy):
    """
    Dual-rate LSTM policy for RecurrentPPO.

    Replaces the single actor LSTM with a DualRateLSTM: a fast stream that
    processes every timestep and a slow stream that fires every `stride` steps.
    The two hidden states are concatenated before the actor/critic MLP heads.

    Plug-and-play: pass ``policy='DualRateLstmPolicy'`` to rppo_baseline.py.
    No env changes needed — step counters are derived from ``episode_starts``.

    Extra policy_kwargs (all optional):
        fast_hidden_size (int): default 256
        slow_hidden_size (int): default 256
        stride (int): slow-stream update interval, default 10
    """

    def __init__(self, *args, fast_hidden_size=256, slow_hidden_size=256, stride=10, **kwargs):
        self._fast_hs = fast_hidden_size
        self._slow_hs = slow_hidden_size
        self._stride = stride

        # Parent sees combined hidden size so buffer allocation is correct
        combined = fast_hidden_size + slow_hidden_size
        if "net_arch" in kwargs and isinstance(kwargs["net_arch"], dict):
            kwargs["net_arch"]["lstm_hidden_size"] = combined
        kwargs["lstm_hidden_size"] = combined

        super().__init__(*args, **kwargs)

        # Replace the standard LSTM with dual-rate
        self.lstm_actor = DualRateLSTM(
            self.features_dim, fast_hidden_size, slow_hidden_size, stride
        )
        if self.lstm_critic is not None:
            self.lstm_critic = DualRateLSTM(
                self.features_dim, fast_hidden_size, slow_hidden_size, stride
            )

        # Internal step counter per env, persists across forward() calls during rollout
        self._rollout_step_counter = None

    # ------------------------------------------------------------------
    # Step-counter computation (no env changes required)
    # ------------------------------------------------------------------

    def _compute_step_counters(self, episode_starts, n_seq):
        """
        Derive per-timestep step counters from episode_starts.
        Counts 0, 1, 2, … within each episode, resetting on episode_starts.

        Args:
            episode_starts: (T, B) float tensor (1.0 = new episode)
            n_seq: batch size

        Returns:
            step_counters: (T, B) long tensor
        """
        T = episode_starts.shape[0]
        device = episode_starts.device
        counters = th.zeros(T, n_seq, dtype=th.long, device=device)
        c = th.zeros(n_seq, dtype=th.long, device=device)
        for t in range(T):
            c = c * (1 - episode_starts[t].long())  # reset on episode start
            counters[t] = c
            c = c + 1
        return counters

    # ------------------------------------------------------------------
    # Override _process_sequence (parent is @staticmethod; instance wins)
    # ------------------------------------------------------------------

    def _process_sequence(self, features, lstm_states, episode_starts, lstm):
        """Route through DualRateLSTM with computed step counters."""
        if not isinstance(lstm, DualRateLSTM):
            # Fallback for regular nn.LSTM (e.g. separate critic LSTM)
            return RecurrentActorCriticPolicy._process_sequence(
                features, lstm_states, episode_starts, lstm
            )

        n_seq = lstm_states[0].shape[1]
        total = features.shape[0]

        # Reshape flat (padded_batch, D) → (T, B, D)
        feat_3d = features.reshape(n_seq, -1, lstm.input_size).swapaxes(0, 1)
        ep_3d = episode_starts.reshape(n_seq, -1).swapaxes(0, 1)
        T = feat_3d.shape[0]

        # Compute step counters from episode_starts
        if T == 1:
            # Rollout: maintain persistent counter across calls
            if self._rollout_step_counter is None or self._rollout_step_counter.shape[0] != n_seq:
                self._rollout_step_counter = th.zeros(n_seq, dtype=th.long, device=features.device)
            self._rollout_step_counter = self._rollout_step_counter * (1 - ep_3d[0].long())
            step_counters = self._rollout_step_counter.unsqueeze(0)  # (1, B)
            self._rollout_step_counter = self._rollout_step_counter + 1
        else:
            # Training BPTT: reconstruct counters for whole sequence
            step_counters = self._compute_step_counters(ep_3d, n_seq)

        output, new_states = lstm(feat_3d, lstm_states, ep_3d, step_counters)

        # Flatten back to (padded_batch, hidden)
        output = th.flatten(output.transpose(0, 1), start_dim=0, end_dim=1)
        return output, new_states


class HierarchicalOptionDistribution:
    """
    Hierarchical action distribution for options framework.
    Categorical(3) for option selection + Normal(2) for continuous params.
    Actions are stored as [option_id, param_x, param_y].
    Continuous log-prob is only counted for option 1 (the only option with params).
    """

    def __init__(self, categorical, normal):
        self.categorical = categorical  # Categorical(logits=(batch, 3))
        self.normal = normal            # Normal(mu=(batch, 2), std=(batch, 2))

    def sample(self):
        option = self.categorical.sample()       # (batch,)
        params = self.normal.rsample()            # (batch, 2)
        return th.cat([option.unsqueeze(-1).float(), params], dim=-1)

    def mode(self):
        option = self.categorical.probs.argmax(dim=-1)  # (batch,)
        params = self.normal.mean                        # (batch, 2)
        return th.cat([option.unsqueeze(-1).float(), params], dim=-1)

    def get_actions(self, deterministic=False):
        if deterministic:
            return self.mode()
        return self.sample()

    def log_prob(self, actions):
        option = actions[:, 0].long()
        params = actions[:, 1:3]
        log_cat = self.categorical.log_prob(option)
        log_cont = self.normal.log_prob(params).sum(dim=-1)
        # Options 0 and 1 use continuous params; option 2 does not
        mask = (option != 2).float()
        return log_cat + mask * log_cont

    def entropy(self):
        # Always include categorical entropy; include continuous for training stability
        return self.categorical.entropy() + self.normal.entropy().sum(dim=-1)


class HierarchicalOptionPolicy(FeedforwardMlpLSTMPolicy):
    """
    LSTM policy with hierarchical action head for the options framework.
    Shares the LSTM+MLP backbone from FeedforwardMlpLSTMPolicy, but replaces
    the Gaussian action distribution with Categorical(3) + Normal(2).

    Action space must be Box(3): [option_id, param_x, param_y].
    Only override needed: _get_action_dist_from_latent — the parent's forward,
    evaluate_actions, and get_distribution all call it.
    """

    def _build_mlp_extractor(self) -> None:
        super()._build_mlp_extractor()
        latent_dim = self.mlp_extractor.latent_dim_pi
        self.option_head = nn.Linear(latent_dim, 3)
        self.param_mean_head = nn.Linear(latent_dim, 2)
        self.param_log_std = nn.Parameter(th.zeros(2))

    def _get_action_dist_from_latent(self, latent_pi):
        logits = self.option_head(latent_pi)
        mu = self.param_mean_head(latent_pi)
        std = self.param_log_std.clamp(-5, 2).exp().expand_as(mu)
        return HierarchicalOptionDistribution(
            th.distributions.Categorical(logits=logits),
            th.distributions.Normal(mu, std),
        )


"""
custom_models_additions.py
==========================
Paste the contents of this file at the BOTTOM of custom_models.py.

Adds MetaPolicyFusionExtractor — the feature extractor for the LOF
meta-policy. Extends PairImageFusionCNNFeatureExtractor to append a
fsa_dim-dimensional FSA state one-hot to the CNN embedding, making the
current FSA state visible to the LSTM without touching the CNN weights.

Also documents the correct way to call PairImageFusionCNNFeatureExtractor
from lof_baseline.py (it already accepts features_dim and img_dim as kwargs,
so no changes to that class are needed).

Usage in lof_baseline.py
------------------------
# Option policies — same extractor as RPPO but scaled up
policy_kwargs = {
    'features_extractor_class': PairImageFusionCNNFeatureExtractor,
    'features_extractor_kwargs': {
        'features_dim': 384,   # scaled to meet LOF >= OpenPLAN param count
        'img_dim': 128,        # env default obs_size
    },
}

# Meta-policy — same CNN + FSA one-hot appended
meta_policy_kwargs = {
    'features_extractor_class': MetaPolicyFusionExtractor,
    'features_extractor_kwargs': {
        'features_dim': 384,
        'img_dim': 128,
        'fsa_dim': 3,          # |FSA states| = 3 for Nav2D
    },
}

Usage in rppo_baseline.py (unchanged — existing call still works)
-----------------------------------------------------------------
policy_kwargs = {
    'features_extractor_class': PairImageFusionCNNFeatureExtractor,
    'features_extractor_kwargs': {
        'features_dim': 128,
        'img_dim': 64,
    },
}
"""

import torch
import torch.nn as nn


class MetaPolicyFusionExtractor(PairImageFusionCNNFeatureExtractor):
    """
    Feature extractor for the LOF meta-policy.

    Extends PairImageFusionCNNFeatureExtractor by appending a one-hot
    encoding of the current FSA state to the CNN embedding. This gives
    the meta-policy's LSTM direct access to the FSA state without the
    CNN needing to infer it from pixels.

    The FSA one-hot is the last fsa_dim elements of the observation
    vector. The CNN only processes the image prefix (first
    2 * img_channels * img_dim * img_dim elements), matching exactly
    what PairImageFusionCNNFeatureExtractor expects.

    Parameters
    ----------
    observation_space : gymnasium.spaces.Space
        Passed automatically by SB3. Must have shape
        (2 * img_channels * img_dim**2 + fsa_dim,).
    features_dim : int
        CNN embedding width. Output of PairImageFusionCNN is 2*features_dim,
        so total output of this extractor is 2*features_dim + fsa_dim.
        Default 384 (matches LOF option policies).
    img_dim : int
        Square image side length. Default 128 (Nav2DRoomsEnv obs_size).
    fsa_dim : int
        Number of FSA states. Default 3 (q0, q1, q2 for Nav2D).

    Output shape
    ------------
    (B, 2 * features_dim + fsa_dim)
    e.g. features_dim=384, fsa_dim=3 → (B, 771)

    Note on _features_dim
    ----------------------
    SB3 reads self._features_dim to wire the LSTM input size. We override
    it here to reflect the true output width including the FSA one-hot.
    """

    def __init__(
        self,
        observation_space,
        features_dim: int = 384,
        img_dim: int = 128,
        fsa_dim: int = 3,
        img_channels: int = 3,
    ):
        # Initialise parent with the image-only observation space.
        # We pass the full observation_space so SB3 infers the correct
        # input shape; the parent's forward() is overridden below to
        # only read the image prefix.
        super().__init__(
            observation_space,
            features_dim=features_dim,
            img_dim=img_dim,
        )
        self.fsa_dim  = fsa_dim
        self._img_pixels = img_channels * img_dim * img_dim  # per image

        # Override _features_dim so SB3 wires LSTM input correctly:
        # parent outputs 2*features_dim; we add fsa_dim on top.
        self._features_dim = 2 * features_dim + fsa_dim

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        observations : torch.Tensor
            Shape (B, 2 * img_channels * img_dim**2 + fsa_dim).
            Layout: [map_CHW_flat | ego_CHW_flat | fsa_one_hot].

        Returns
        -------
        torch.Tensor shape (B, 2 * features_dim + fsa_dim)
        """
        # Split image prefix and FSA one-hot
        img_prefix = observations[:, : 2 * self._img_pixels]   # (B, 2*C*H*W)
        fsa_hot    = observations[:, -self.fsa_dim:].float()    # (B, fsa_dim)

        # Run parent CNN on image prefix only
        cnn_emb = super().forward(img_prefix)   # (B, 2*features_dim)

        # Concatenate and return
        return torch.cat([cnn_emb, fsa_hot], dim=-1)  # (B, 2*fd + fsa_dim)