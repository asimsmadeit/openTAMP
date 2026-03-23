"""
baseline_utils.py
=================
Shared utilities for LOF and RPPO baselines.

Note: rppo_baseline.py is not modified — it contains its own copies of
these functions. This file exists so that lof_baseline.py and any future
baselines can import shared logic without duplicating it.

Contents
--------
warmup_linear_schedule   Learning rate schedule: linear warmup then linear decay.
save_gif                 Save a list of frames as an animated GIF.
import_env               Dynamically import an env class from a dotted path.
make_env                 Factory: return a callable that constructs one env instance.
TrainingCallback         SB3 callback: interval checkpointing + best-success saving.
eval_rollout             Roll out a RecurrentPPO model and save GIFs + CSV stats.
"""

from __future__ import annotations

import os
import traceback
from typing import Optional

import numpy as np
import pandas as pd
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

DETERMINISTIC_ROLLOUT = False


# ===========================================================================
# Learning rate schedule
# ===========================================================================

def warmup_linear_schedule(initial_value: float, warmup_fraction: float = 0.1):
    """
    Piecewise LR schedule:
      - Linear warmup 0 → initial_value over the first warmup_fraction of training.
      - Linear decay initial_value → 0 over the remaining steps.

    SB3 passes progress_remaining in [1.0 → 0.0] across training.

    Parameters
    ----------
    initial_value   : peak learning rate
    warmup_fraction : fraction of total steps used for warmup (default 0.1)
    """
    if not (0.0 <= warmup_fraction < 1.0):
        raise ValueError("warmup_fraction must be in [0.0, 1.0).")

    def func(progress_remaining: float) -> float:
        progress = 1.0 - progress_remaining          # 0 at start, 1 at end
        if progress < warmup_fraction:
            return initial_value * (progress / max(warmup_fraction, 1e-8))
        remaining = max(1.0 - warmup_fraction, 1e-8)
        return max(0.0, initial_value * (
            1.0 - (progress - warmup_fraction) / remaining))

    return func


# ===========================================================================
# GIF saving
# ===========================================================================

def save_gif(frames: list, filename: str = 'rollout.gif', duration: int = 50):
    """
    Save a list of RGB numpy frames as an animated GIF using matplotlib.

    Parameters
    ----------
    frames   : list of (H, W, 3) uint8 arrays
    filename : output path (directories created automatically)
    duration : ms per frame
    """
    try:
        from matplotlib.animation import FuncAnimation
        import matplotlib.pyplot as plt

        out_dir = os.path.dirname(filename)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.axis('off')

        def update(i):
            ax.clear()
            ax.imshow(frames[i], interpolation='nearest')
            ax.axis('off')
            return [ax]

        ani = FuncAnimation(fig, update, frames=len(frames), interval=duration)
        ani.save(filename, writer='pillow', dpi=100)
        plt.close(fig)
        print(f'{filename} saved.')
    except Exception as e:
        print(f'Error saving {filename}: {e}')


# ===========================================================================
# Environment helpers
# ===========================================================================

def import_env(path: str):
    """
    Dynamically import an environment class from a dotted module path.

    Example
    -------
    EnvClass = import_env('opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv8RoomProcUnseen')
    """
    import importlib
    import sys
    try:
        module_path, class_name = path.rsplit('.', 1)
        module = importlib.import_module(module_path)
        return getattr(module, class_name)
    except (ImportError, AttributeError, ValueError) as e:
        print(f'Error: Could not import environment {path}: {e}')
        sys.exit(1)


def make_env(env_class, wrapper_class=None):
    """
    Return a zero-argument callable that constructs one env instance.
    Suitable for use with SubprocVecEnv / DummyVecEnv.

    Parameters
    ----------
    env_class     : base environment class
    wrapper_class : optional Monitor subclass to wrap with (default: Monitor)
    """
    def _init():
        env = env_class()
        return wrapper_class(env) if wrapper_class is not None else Monitor(env)
    return _init


# ===========================================================================
# Training callback
# ===========================================================================

class TrainingCallback(BaseCallback):
    """
    SB3 training callback that provides:
      - Interval-based model checkpointing (every checkpoint_interval steps).
      - Best-success-rate checkpointing when success_rate >= success_checkpoint.
      - Optional logging of custom step/episode metrics from the environment
        (env must implement get_step_metrics() / get_episode_metrics()).

    Parameters
    ----------
    model                : the SB3 model being trained
    save_path            : directory to save checkpoints
    success_checkpoint   : minimum success rate to trigger a best-model save
    checkpoint_interval  : env steps between interval saves (>=10M disables)
    verbose              : SB3 verbosity level
    """

    def __init__(self, model, save_path: str = '',
                 success_checkpoint: float = 1.0,
                 checkpoint_interval: int = 500_000,
                 verbose: int = 2):
        super().__init__(verbose)
        self.model                = model
        self.save_path            = save_path
        self.success_checkpoint   = success_checkpoint
        self.checkpoint_interval  = checkpoint_interval

        self.record_step_metrics    = False
        self.record_episode_metrics = False
        self.best_success_rate      = -float('inf')
        self.current_interval_step  = 0

    def _on_training_start(self):
        try:
            self.training_env.get_attr('get_step_metrics')
            self.record_step_metrics = True
        except (AttributeError, NotImplementedError):
            self.record_step_metrics = False

        try:
            self.training_env.get_attr('get_episode_metrics')
            self.record_episode_metrics = True
        except (AttributeError, NotImplementedError) as e:
            print(f"No episode metrics callback: {e}")
            self.record_episode_metrics = False

        print(f"Env has step metrics:    {self.record_step_metrics}")
        print(f"Env has episode metrics: {self.record_episode_metrics}")

    def _on_step(self) -> bool:
        self.current_interval_step += 1

        if self.record_step_metrics:
            try:
                fns = self.training_env.get_attr('get_step_metrics')
                metrics = fns[0]()
                for k, v in metrics.items():
                    self.logger.record(f'step/{k}', v)
            except Exception as e:
                print(f'Error getting step metrics: {e}')
                traceback.print_exc()
                self.record_step_metrics = False

        if (self.checkpoint_interval and
                self.checkpoint_interval < 10_000_000 and
                self.current_interval_step >= self.checkpoint_interval):
            self._save_checkpoint(reason='interval')
            self.current_interval_step = 0

        return True

    def _on_rollout_end(self):
        if self.record_episode_metrics:
            try:
                fns = self.training_env.get_attr('get_episode_metrics')
                metrics = fns[0]()
                for k, v in metrics.items():
                    self.logger.record(f'episode/{k}', v)
            except Exception as e:
                print(f'Error getting episode metrics: {e}')
                traceback.print_exc()
                self.record_episode_metrics = False

        success_rate = self.logger.name_to_value.get('rollout/success_rate', None)
        if success_rate is not None:
            if (success_rate > self.best_success_rate and
                    success_rate >= self.success_checkpoint):
                print(f'New best success rate {success_rate:.3f} '
                      f'(prev {self.best_success_rate:.3f})')
                self.best_success_rate = success_rate
                self._save_checkpoint(
                    reason=f'best_success_rate_{success_rate:.3f}')

    def _save_checkpoint(self, reason: str = ''):
        if not self.save_path:
            print('No save_path set; skipping checkpoint.')
            return
        os.makedirs(self.save_path, exist_ok=True)
        name = f'checkpoint_{self.num_timesteps}_steps'
        if reason:
            name += f'_{reason.replace(" ", "_")}'
        path = os.path.join(self.save_path, name)
        print(f'Saving checkpoint → {path}  (reason: {reason})')
        self.model.save(path)


# ===========================================================================
# Evaluation rollout
# ===========================================================================

def eval_rollout(model: RecurrentPPO,
                 env_class,
                 trial_dir: str,
                 n_eval_episodes: int,
                 pixel_feat: bool = False,
                 env_state_path: Optional[str] = None) -> dict:
    """
    Roll out a trained RecurrentPPO model for n_eval_episodes, save per-episode
    GIFs to trial_dir/episodes/, and write a rollout_stats.csv summary.

    Parameters
    ----------
    model           : trained RecurrentPPO
    env_class       : base environment class (no wrapper)
    trial_dir       : directory to save GIFs and CSV
    n_eval_episodes : number of episodes to evaluate
    pixel_feat      : if True, skip VecNormalize obs normalisation
    env_state_path  : path to saved VecNormalize state (.pkl); auto-detected
                      from trial_dir if None

    Returns
    -------
    dict with keys episode_mean_rewards, episode_total_rewards, episode_successes
    """
    print(f'\nRolling out on {n_eval_episodes} episodes.')

    env = DummyVecEnv([make_env(env_class)])

    # Attempt to load VecNormalize stats
    if env_state_path is None:
        env_state_path = os.path.join(trial_dir, 'saved_env_state.pkl')
    try:
        env = VecNormalize.load(env_state_path, env)
        env.training = False
        env.norm_reward = False
    except Exception:
        pass

    has_episode_metrics = hasattr(env.envs[0], 'get_episode_metrics')

    rollout_stats = {
        'episode_mean_rewards':  [],
        'episode_total_rewards': [],
        'episode_successes':     [],
    }
    records       = []
    custom_metrics = {}
    is_recurrent  = isinstance(model, RecurrentPPO)

    for episode in range(n_eval_episodes):
        obs            = env.reset()
        lstm_states    = None
        episode_starts = np.ones((env.num_envs,), dtype=bool)
        done           = False
        frames         = []
        step           = 0
        total_reward   = 0.0
        is_success     = False
        ep_custom      = {}

        while not done:
            if is_recurrent:
                action, lstm_states = model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=DETERMINISTIC_ROLLOUT,
                )
            else:
                action, _ = model.predict(obs, deterministic=DETERMINISTIC_ROLLOUT)

            obs, rewards, terminateds, info = env.step(action)

            if has_episode_metrics and not terminateds[0]:
                try:
                    ep_custom = env.get_attr('get_episode_metrics')[0]()
                    for k, v in ep_custom.items():
                        custom_metrics.setdefault(k, []).append(v)
                except Exception:
                    has_episode_metrics = False

            done          = terminateds[0]
            total_reward += rewards[0]
            if done and info[0].get('is_success', False):
                is_success = True

            episode_starts = terminateds
            frames.append(env.envs[0].render())
            step += 1

        rollout_stats['episode_successes'].append(is_success)
        rollout_stats['episode_mean_rewards'].append(total_reward / max(step, 1))
        rollout_stats['episode_total_rewards'].append(total_reward)

        record = {
            'episode':      episode,
            'total_reward': total_reward,
            'mean_reward':  total_reward / max(step, 1),
            'success':      is_success,
        }
        record.update(ep_custom)
        records.append(record)

        if frames:
            ep_dir = os.path.join(trial_dir, 'episodes')
            os.makedirs(ep_dir, exist_ok=True)
            save_gif(frames,
                     filename=os.path.join(ep_dir, f'episode_{episode}.gif'))

    if n_eval_episodes > 0:
        summary = {
            'episode':      'summary',
            'total_reward': sum(rollout_stats['episode_total_rewards']) / n_eval_episodes,
            'mean_reward':  sum(rollout_stats['episode_mean_rewards'])  / n_eval_episodes,
            'success':      sum(rollout_stats['episode_successes'])     / n_eval_episodes,
        }
        for k, vals in custom_metrics.items():
            summary[k] = sum(vals) / len(vals) if vals else 0.0
        records.append(summary)

        df = pd.DataFrame(records)
        csv_path = os.path.join(trial_dir, 'rollout_stats.csv')
        df.to_csv(csv_path, index=False)
        print(f'Mean reward: {summary["total_reward"]:.3f}  '
              f'Success: {summary["success"]:.3f}')
        print(f'Stats → {csv_path}')

    env.close()
    return rollout_stats