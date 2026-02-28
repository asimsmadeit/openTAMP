"""
Integration test for auxiliary loss pipeline.
Uses a thin dummy env that injects aux_targets (same obs/action space as FloorplanEnv).
Creates AuxiliaryRecurrentPPO, runs a minimal learn(), asserts aux_loss appears and is nonzero.
"""

import os
import tempfile

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from opentamp.baselines.auxiliary_ppo import AuxiliaryRecurrentPPO, DEFAULT_AUX_TARGET_DIMS
from opentamp.baselines.custom_models import AuxiliaryFeedforwardMlpLSTMPolicy

# Match FloorplanEnv obs/action space (OBS_DIM = 2*3*64*64)
OBS_DIM = 2 * 3 * 64 * 64


class DummyAuxEnv(gym.Env):
    """Minimal env with aux_targets in info. Same obs/action shape as FloorplanEnv."""

    def __init__(self):
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-10.0, high=10.0, shape=(2,), dtype=np.float32
        )
        self._rng = np.random.default_rng(42)
        self._step_count = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_count = 0
        obs = self._rng.standard_normal(OBS_DIM).astype(np.float32) * 0.1
        return obs, {"aux_targets": {"pct_explored_current_room": 0.0, "pct_explored_total": 0.0}}

    def step(self, action):
        self._step_count += 1
        obs = self._rng.standard_normal(OBS_DIM).astype(np.float32) * 0.1
        # Vary aux targets over time (continuous 0-1) so there's signal to learn
        pct_current = min(1.0, self._step_count / 15.0)
        pct_total = min(1.0, self._step_count / 20.0)
        info = {"aux_targets": {"pct_explored_current_room": pct_current, "pct_explored_total": pct_total}}
        reward = float(self._rng.standard_normal()) * 0.01
        terminated = self._step_count >= 20
        truncated = False
        return obs, reward, terminated, truncated, info


def make_env():
    def _init():
        env = DummyAuxEnv()
        env = Monitor(env)
        return env

    return _init


class AuxLossCaptureCallback(BaseCallback):
    """Captures train/aux_loss from logger after each rollout (when available)."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.aux_losses = []

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        val = self.logger.name_to_value.get("train/aux_loss", None)
        if val is not None:
            self.aux_losses.append(float(val))
        return True


def test_auxiliary_ppo_integration():
    """Aux loss pipeline: env provides aux_targets, model trains, aux_loss is logged and nonzero."""
    with tempfile.TemporaryDirectory() as tmpdir:
        env = DummyVecEnv([make_env() for _ in range(2)])
        env = VecNormalize(env, norm_obs=True, norm_reward=True)

        policy_kwargs = {
            "net_arch": [dict(pi=[128], vf=[128], lstm_hidden_size=256)],
            "aux_target_dims": DEFAULT_AUX_TARGET_DIMS,
        }

        model = AuxiliaryRecurrentPPO(
            policy=AuxiliaryFeedforwardMlpLSTMPolicy,
            env=env,
            verbose=0,
            policy_kwargs=policy_kwargs,
            aux_target_dims=DEFAULT_AUX_TARGET_DIMS,
            aux_coef=0.1,
            n_steps=128,
            batch_size=64,
            n_epochs=2,
            learning_rate=3e-4,
            device="cpu",
            tensorboard_log=os.path.join(tmpdir, "tb"),
        )

        capture = AuxLossCaptureCallback()
        model.learn(total_timesteps=512, callback=capture, log_interval=1)
        env.close()

    assert len(capture.aux_losses) > 0, "aux_loss should appear in logs after at least one train step"
    assert any(
        v > 0 for v in capture.aux_losses
    ), f"aux_loss should be nonzero (got {capture.aux_losses})"


if __name__ == "__main__":
    test_auxiliary_ppo_integration()
    print("test_auxiliary_ppo_integration passed")
