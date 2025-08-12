import torch as th
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ImageCNNFeatureExtractor(BaseFeaturesExtractor):
    """
    CNN feature extractor matching the CNN used in ImageVecLSTM models from minimal_tamp.model_utils:
      - Conv2d(img_channels, 32, kernel_size=3, stride=1, padding=1), ReLU
      - Conv2d(32, 64, kernel_size=3, stride=2, padding=1), ReLU
      - Flatten
      - Linear(64 * (H//2) * (W//2) -> features_dim), ReLU

    Assumes observations are images with shape (C, H, W). If your env emits HWC,
    use VecTransposeImage to convert to CHW.
    """

    def __init__(self, observation_space, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        
        channels, height, width = 3, 64, 64

        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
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