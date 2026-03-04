"""
Auxiliary prediction loss for RecurrentPPO.
Adds an auxiliary head that predicts domain facts (pct_explored_current_room, pct_explored_total, etc.)
from the policy representation, with loss added to the PPO training objective.
"""

from copy import deepcopy
from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback
from stable_baselines3.common.utils import FloatSchedule, explained_variance, obs_as_tensor
from stable_baselines3.common.vec_env import VecEnv

from sb3_contrib.common.recurrent.buffers import RecurrentDictRolloutBuffer, RecurrentRolloutBuffer
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from sb3_contrib.ppo_recurrent import RecurrentPPO


# Default aux_target_dims for FloorplanEnvWrapper / Nav2DAuxEnvWrapper (sparse reward):
#   pct_explored_current_room (0-1), pct_explored_total (0-1)
DEFAULT_AUX_TARGET_DIMS = {"pct_explored_current_room": 1, "pct_explored_total": 1}

# Dense aux_target_dims for Nav2DAuxEnvWrapperWaypoint (waypoint reward):
#   rel_pos_to_waypoint_x/y, rel_pos_to_door_x/y (normalized to [-1, 1])
DENSE_AUX_TARGET_DIMS = {
    "rel_pos_to_waypoint_x": 1,
    "rel_pos_to_waypoint_y": 1,
    "rel_pos_to_door_x": 1,
    "rel_pos_to_door_y": 1,
}


def _extract_aux_targets(infos, aux_target_dims):
    """
    Extract aux_targets from env step infos into a numpy array.
    infos: list of dicts (one per env)
    aux_target_dims: {'pct_explored_current_room': 1, 'pct_explored_total': 1}
    Returns: (n_envs, num_aux) array
    """
    n_envs = len(infos)
    num_aux = sum(aux_target_dims.values())
    out = np.zeros((n_envs, num_aux), dtype=np.float32)
    for i, info in enumerate(infos):
        aux = info.get("aux_targets", {})
        idx = 0
        for key, dim in aux_target_dims.items():
            val = aux.get(key, 0)
            if dim == 1:
                out[i, idx] = float(val)
            else:
                out[i, idx : idx + dim] = 0.0
                out[i, idx + int(val)] = 1.0
            idx += dim
    return out


class AuxiliaryRecurrentRolloutBuffer(RecurrentRolloutBuffer):
    """RecurrentRolloutBuffer that stores aux_targets from env info."""

    def __init__(self, *args, aux_target_dims=None, **kwargs):
        self.aux_target_dims = aux_target_dims or {}
        self.num_aux = sum(self.aux_target_dims.values())
        self.aux_targets = None
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        if self.num_aux > 0:
            self.aux_targets = np.zeros(
                (self.buffer_size, self.n_envs, self.num_aux), dtype=np.float32
            )

    def add(self, *args, aux_targets=None, **kwargs):
        # Store aux_targets at current position BEFORE super().add() increments self.pos
        if self.num_aux > 0 and aux_targets is not None:
            self.aux_targets[self.pos] = aux_targets
        super().add(*args, **kwargs)

    def get(self, batch_size=None):
        """Override to swap_and_flatten aux_targets and include in samples."""
        assert self.full, "Rollout buffer must be full before sampling from it"
        if not self.generator_ready:
            for tensor in [
                "hidden_states_pi", "cell_states_pi", "hidden_states_vf", "cell_states_vf",
            ]:
                self.__dict__[tensor] = self.__dict__[tensor].swapaxes(1, 2)
            for tensor in [
                "observations", "actions", "values", "log_probs",
                "advantages", "returns",
                "hidden_states_pi", "cell_states_pi", "hidden_states_vf", "cell_states_vf",
                "episode_starts",
            ]:
                self.__dict__[tensor] = self.swap_and_flatten(self.__dict__[tensor])
            if self.num_aux > 0 and self.aux_targets is not None:
                self.aux_targets = self.swap_and_flatten(self.aux_targets)
            self.generator_ready = True
        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs
        split_index = np.random.randint(self.buffer_size * self.n_envs)
        indices = np.concatenate((
            np.arange(split_index, self.buffer_size * self.n_envs),
            np.arange(0, split_index),
        ))
        env_change = np.zeros(self.buffer_size * self.n_envs).reshape(
            self.buffer_size, self.n_envs
        )
        env_change[0, :] = 1.0
        env_change = self.swap_and_flatten(env_change)
        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            batch_inds = indices[start_idx : start_idx + batch_size]
            yield self._get_samples(batch_inds, env_change)
            start_idx += batch_size

    def _get_samples(self, batch_inds, env_change):
        from sb3_contrib.common.recurrent.buffers import create_sequencers

        self.seq_start_indices, self.pad, self.pad_and_flatten = create_sequencers(
            self.episode_starts[batch_inds], env_change[batch_inds], self.device
        )
        n_seq = len(self.seq_start_indices)
        max_length = self.pad(self.actions[batch_inds]).shape[1]
        padded_batch_size = n_seq * max_length
        lstm_states_pi = (
            self.hidden_states_pi[batch_inds][self.seq_start_indices].swapaxes(0, 1),
            self.cell_states_pi[batch_inds][self.seq_start_indices].swapaxes(0, 1),
        )
        lstm_states_vf = (
            self.hidden_states_vf[batch_inds][self.seq_start_indices].swapaxes(0, 1),
            self.cell_states_vf[batch_inds][self.seq_start_indices].swapaxes(0, 1),
        )
        lstm_states_pi = (
            self.to_torch(lstm_states_pi[0]).contiguous(),
            self.to_torch(lstm_states_pi[1]).contiguous(),
        )
        lstm_states_vf = (
            self.to_torch(lstm_states_vf[0]).contiguous(),
            self.to_torch(lstm_states_vf[1]).contiguous(),
        )
        from sb3_contrib.common.recurrent.type_aliases import RNNStates

        base = type('RolloutData', (), {
            "observations": self.pad(self.observations[batch_inds]).reshape(
                (padded_batch_size, *self.obs_shape)
            ),
            "actions": self.pad(self.actions[batch_inds]).reshape(
                (padded_batch_size, *self.actions.shape[1:])
            ),
            "old_values": self.pad_and_flatten(self.values[batch_inds]),
            "old_log_prob": self.pad_and_flatten(self.log_probs[batch_inds]),
            "advantages": self.pad_and_flatten(self.advantages[batch_inds]),
            "returns": self.pad_and_flatten(self.returns[batch_inds]),
            "lstm_states": RNNStates(lstm_states_pi, lstm_states_vf),
            "episode_starts": self.pad_and_flatten(self.episode_starts[batch_inds]),
            "mask": self.pad_and_flatten(np.ones_like(self.returns[batch_inds])),
        })()
        if self.num_aux > 0 and self.aux_targets is not None:
            aux_padded = self.pad(self.aux_targets[batch_inds]).reshape(
                (padded_batch_size, self.num_aux)
            )
            base.aux_targets = self.to_torch(aux_padded)
        else:
            base.aux_targets = None
        return base


class AuxiliaryRecurrentPPO(RecurrentPPO):
    """
    RecurrentPPO with auxiliary prediction loss.
    Env must provide info['aux_targets'] dict (e.g. pct_explored_current_room, pct_explored_total).
    """

    def __init__(
        self,
        *args,
        aux_target_dims=None,
        aux_coef=0.1,
        **kwargs,
    ):
        self.aux_target_dims = aux_target_dims or {}
        self.aux_coef = aux_coef
        super().__init__(*args, **kwargs)

    def _setup_model(self) -> None:
        super()._setup_model()
        old = self.rollout_buffer
        buffer_cls = (
            AuxiliaryRecurrentDictRolloutBuffer
            if isinstance(self.observation_space, spaces.Dict)
            else AuxiliaryRecurrentRolloutBuffer
        )
        self.rollout_buffer = buffer_cls(
            old.buffer_size,
            old.observation_space,
            old.action_space,
            old.hidden_state_shape,
            old.device,
            gamma=old.gamma,
            gae_lambda=old.gae_lambda,
            n_envs=old.n_envs,
            aux_target_dims=self.aux_target_dims,
        )
        self.rollout_buffer.reset()

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        """Override to pass aux_targets from info to buffer."""
        from sb3_contrib.common.recurrent.buffers import (
            RecurrentDictRolloutBuffer,
            RecurrentRolloutBuffer,
        )

        assert isinstance(
            rollout_buffer, (RecurrentRolloutBuffer, RecurrentDictRolloutBuffer)
        )
        assert self._last_obs is not None
        self.policy.set_training_mode(False)

        n_steps = 0
        rollout_buffer.reset()
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()
        lstm_states = deepcopy(self._last_lstm_states)

        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                self.policy.reset_noise(env.num_envs)

            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                episode_starts = th.tensor(
                    self._last_episode_starts, dtype=th.float32, device=self.device
                )
                actions, values, log_probs, lstm_states = self.policy(
                    obs_tensor, lstm_states, episode_starts
                )
                actions = actions.cpu().numpy()

            clipped_actions = actions
            if isinstance(self.action_space, spaces.Box):
                clipped_actions = np.clip(
                    actions, self.action_space.low, self.action_space.high
                )

            new_obs, rewards, dones, infos = env.step(clipped_actions)
            self.num_timesteps += env.num_envs
            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._update_info_buffer(infos, dones)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)

            for idx, done_ in enumerate(dones):
                if (
                    done_
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(
                        infos[idx]["terminal_observation"]
                    )[0]
                    with th.no_grad():
                        terminal_lstm_state = (
                            lstm_states.vf[0][:, idx : idx + 1, :].contiguous(),
                            lstm_states.vf[1][:, idx : idx + 1, :].contiguous(),
                        )
                        episode_starts = th.tensor(
                            [False], dtype=th.float32, device=self.device
                        )
                        terminal_value = self.policy.predict_values(
                            terminal_obs, terminal_lstm_state, episode_starts
                        )[0]
                        rewards[idx] += self.gamma * terminal_value

            aux_targets = None
            if self.aux_target_dims and hasattr(rollout_buffer, "aux_targets"):
                aux_targets = _extract_aux_targets(infos, self.aux_target_dims)

            rollout_buffer.add(
                self._last_obs,
                actions,
                rewards,
                self._last_episode_starts,
                values,
                log_probs,
                lstm_states=self._last_lstm_states,
                aux_targets=aux_targets,
            )

            self._last_obs = new_obs
            self._last_episode_starts = dones
            self._last_lstm_states = lstm_states

        with th.no_grad():
            episode_starts = th.tensor(dones, dtype=th.float32, device=self.device)
            values = self.policy.predict_values(
                obs_as_tensor(new_obs, self.device), lstm_states.vf, episode_starts
            )
        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        callback.on_rollout_end()
        return True

    def train(self) -> None:
        """Override to add auxiliary prediction loss."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        aux_losses = []
        continue_training = True

        has_aux = (
            getattr(self.policy, "aux_heads", None) is not None
            and getattr(self.rollout_buffer, "aux_targets", None) is not None
        )

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()
                mask = rollout_data.mask > 1e-8

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations,
                    actions,
                    rollout_data.lstm_states,
                    rollout_data.episode_starts,
                )
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage:
                    advantages = (advantages - advantages[mask].mean()) / (
                        advantages[mask].std() + 1e-8
                    )
                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(
                    ratio, 1 - clip_range, 1 + clip_range
                )
                policy_loss = -th.mean(th.min(policy_loss_1, policy_loss_2)[mask])
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean(
                    (th.abs(ratio - 1) > clip_range).float()[mask]
                ).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values,
                        -clip_range_vf,
                        clip_range_vf,
                    )
                value_loss = th.mean(
                    ((rollout_data.returns - values_pred) ** 2)[mask]
                )
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob[mask])
                else:
                    entropy_loss = -th.mean(entropy[mask])
                entropy_losses.append(entropy_loss.item())

                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                )

                if has_aux and self.aux_coef > 0:
                    aux_pred = self.policy.get_auxiliary_prediction(
                        rollout_data.observations,
                        rollout_data.lstm_states,
                        rollout_data.episode_starts,
                    )
                    aux_targets = getattr(rollout_data, "aux_targets", None)
                    if aux_targets is not None:
                        # aux_targets is already a tensor from _get_samples()
                        # Compute loss per auxiliary task type
                        aux_loss = th.tensor(0.0, device=self.device)
                        idx = 0
                        for key, dim in self.aux_target_dims.items():
                            pred_slice = aux_pred[:, idx:idx + dim]
                            target_slice = aux_targets[:, idx:idx + dim]
                            if dim > 1:
                                # Classification target (one-hot) -> cross-entropy
                                # Convert one-hot targets to class indices
                                target_classes = target_slice.argmax(dim=-1)
                                aux_loss = aux_loss + th.nn.functional.cross_entropy(
                                    pred_slice, target_classes
                                )
                            else:
                                # Continuous target [0,1] -> MSE
                                aux_loss = aux_loss + th.nn.functional.mse_loss(
                                    pred_slice.squeeze(-1), target_slice.squeeze(-1)
                                )
                            idx += dim
                        loss = loss + self.aux_coef * aux_loss
                        aux_losses.append(aux_loss.item())

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean(
                        ((th.exp(log_ratio) - 1) - log_ratio)[mask]
                    ).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(
                            f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}"
                        )
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm
                )
                self.policy.optimizer.step()

            if not continue_training:
                break

        self._n_updates += self.n_epochs
        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(),
            self.rollout_buffer.returns.flatten(),
        )
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if aux_losses:
            self.logger.record("train/aux_loss", np.mean(aux_losses))
        if hasattr(self.policy, "log_std"):
            self.logger.record(
                "train/std", th.exp(self.policy.log_std).mean().item()
            )
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)


class AuxiliaryRecurrentDictRolloutBuffer(RecurrentDictRolloutBuffer):
    """RecurrentDictRolloutBuffer that stores aux_targets."""

    def __init__(self, *args, aux_target_dims=None, **kwargs):
        self.aux_target_dims = aux_target_dims or {}
        self.num_aux = sum(self.aux_target_dims.values())
        self.aux_targets = None
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        if self.num_aux > 0:
            self.aux_targets = np.zeros(
                (self.buffer_size, self.n_envs, self.num_aux), dtype=np.float32
            )

    def add(self, *args, aux_targets=None, **kwargs):
        # Store aux_targets at current position BEFORE super().add() increments self.pos
        if self.num_aux > 0 and aux_targets is not None:
            self.aux_targets[self.pos] = aux_targets
        super().add(*args, **kwargs)

    def get(self, batch_size=None):
        """Override to swap_and_flatten aux_targets and include in samples."""
        assert self.full, "Rollout buffer must be full before sampling from it"
        if not self.generator_ready:
            for tensor in [
                "hidden_states_pi", "cell_states_pi", "hidden_states_vf", "cell_states_vf",
            ]:
                self.__dict__[tensor] = self.__dict__[tensor].swapaxes(1, 2)
            for key, obs in self.observations.items():
                self.observations[key] = self.swap_and_flatten(obs)
            for tensor in [
                "actions", "values", "log_probs",
                "advantages", "returns",
                "hidden_states_pi", "cell_states_pi", "hidden_states_vf", "cell_states_vf",
                "episode_starts",
            ]:
                self.__dict__[tensor] = self.swap_and_flatten(self.__dict__[tensor])
            if self.num_aux > 0 and self.aux_targets is not None:
                self.aux_targets = self.swap_and_flatten(self.aux_targets)
            self.generator_ready = True
        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs
        split_index = np.random.randint(self.buffer_size * self.n_envs)
        indices = np.concatenate((
            np.arange(split_index, self.buffer_size * self.n_envs),
            np.arange(0, split_index),
        ))
        env_change = np.zeros(self.buffer_size * self.n_envs).reshape(
            self.buffer_size, self.n_envs
        )
        env_change[0, :] = 1.0
        env_change = self.swap_and_flatten(env_change)
        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            batch_inds = indices[start_idx : start_idx + batch_size]
            yield self._get_samples(batch_inds, env_change)
            start_idx += batch_size

    def _get_samples(self, batch_inds, env_change):
        from sb3_contrib.common.recurrent.buffers import create_sequencers

        self.seq_start_indices, self.pad, self.pad_and_flatten = create_sequencers(
            self.episode_starts[batch_inds], env_change[batch_inds], self.device
        )
        n_seq = len(self.seq_start_indices)
        max_length = self.pad(self.actions[batch_inds]).shape[1]
        padded_batch_size = n_seq * max_length
        lstm_states_pi = (
            self.hidden_states_pi[batch_inds][self.seq_start_indices].swapaxes(0, 1),
            self.cell_states_pi[batch_inds][self.seq_start_indices].swapaxes(0, 1),
        )
        lstm_states_vf = (
            self.hidden_states_vf[batch_inds][self.seq_start_indices].swapaxes(0, 1),
            self.cell_states_vf[batch_inds][self.seq_start_indices].swapaxes(0, 1),
        )
        lstm_states_pi = (
            self.to_torch(lstm_states_pi[0]).contiguous(),
            self.to_torch(lstm_states_pi[1]).contiguous(),
        )
        lstm_states_vf = (
            self.to_torch(lstm_states_vf[0]).contiguous(),
            self.to_torch(lstm_states_vf[1]).contiguous(),
        )
        from sb3_contrib.common.recurrent.type_aliases import RNNStates

        # Handle dict observations
        observations = {
            key: self.pad(obs[batch_inds]).reshape((padded_batch_size, *obs.shape[1:]))
            for key, obs in self.observations.items()
        }

        base = type('RolloutData', (), {
            "observations": observations,
            "actions": self.pad(self.actions[batch_inds]).reshape(
                (padded_batch_size, *self.actions.shape[1:])
            ),
            "old_values": self.pad_and_flatten(self.values[batch_inds]),
            "old_log_prob": self.pad_and_flatten(self.log_probs[batch_inds]),
            "advantages": self.pad_and_flatten(self.advantages[batch_inds]),
            "returns": self.pad_and_flatten(self.returns[batch_inds]),
            "lstm_states": RNNStates(lstm_states_pi, lstm_states_vf),
            "episode_starts": self.pad_and_flatten(self.episode_starts[batch_inds]),
            "mask": self.pad_and_flatten(np.ones_like(self.returns[batch_inds])),
        })()
        if self.num_aux > 0 and self.aux_targets is not None:
            aux_padded = self.pad(self.aux_targets[batch_inds]).reshape(
                (padded_batch_size, self.num_aux)
            )
            base.aux_targets = self.to_torch(aux_padded)
        else:
            base.aux_targets = None
        return base
