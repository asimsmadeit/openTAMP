#
#   Configurable Recurrent PPO baseline
#   Supports any well-defined environment 
#
#   To add custom environment metrics, you can add callbacks to your environment.
#   These metrics will show up in tensorboard.
#
#   class MyEnv(...):
#       ...
#       def get_step_metrics(self):
#           return {'example_metric': self.example_metric()}
#
#       def get_episode_metrics(self):
#           return {
#               'ex_ep_metric_1': self.ex_ep_metric_1(),
#               'ex_ep_metric_2': self.ex_ep_metric_2()
#           }
#
#   Example baseline run:
#   python3 rppo_baseline.py \
#       --env opentamp.envs.experimental_floorplan_env.FloorplanEnvWrapper \
#       --trial_name my_experiment --num_timesteps 5000000 \
#       --save_dir saved_baselines
#
#   Example gif generation from saved model:
#   python3 rppo_baseline.py \
#       --env opentamp.envs.experimental_floorplan_env.FloorplanEnvWrapper \
#       --rollout --trial_name my_experiment \
#       --num_episodes 20
#
#   To view logs in tensorboard dashboard (localhost:6006):
#   tensorboard --logdir saved_baselines/my_experiment/tensorboard_logs
#

import os
import sys

# Headless: set before any env imports that use pygame/glfw
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("XDG_RUNTIME_DIR", "/tmp")
if "DISPLAY" not in os.environ:
    os.environ["DISPLAY"] = ""

import argparse
import datetime 
import importlib
import traceback 
import torch

from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO  # Add import for regular PPO

from stable_baselines3.common.monitor import Monitor
from opentamp.baselines.auxiliary_ppo import (
    AuxiliaryRecurrentPPO,
    DEFAULT_AUX_TARGET_DIMS,
    DENSE_AUX_TARGET_DIMS,
)
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
#from stable_baselines3.common.utils import linear_schedule

from opentamp.baselines.custom_models import (
    ImageCNNFeatureExtractor,
    PairImageCNNFeatureExtractor,
    PairImageVecCNNFeatureExtractor,
    PairImageFusionCNNFeatureExtractor,
    ImagePairVecFusionLSTMNetFlatPreLSTMFeatureExtractor,
    AuxiliaryFeedforwardMlpLSTMPolicy,
)

DETERMINISTIC_ROLLOUT = False

def linear_schedule(initial_value):
    def func(progress_remaining):
        return progress_remaining * initial_value
    return func

def warmup_linear_schedule(initial_value, warmup_fraction=0.1):
    """
    Piecewise schedule:
    - Warm up LR linearly from 0 -> initial_value over the first `warmup_fraction` of training
    - Then decay LR linearly from initial_value -> 0 over the remaining steps
    SB3 passes `progress_remaining` in [1.0 -> 0.0] across training.
    """
    if not (0.0 <= warmup_fraction < 1.0):
        raise ValueError("warmup_fraction must be in [0.0, 1.0).")
    def func(progress_remaining):
        progress = 1.0 - progress_remaining  # 0.0 at start -> 1.0 at end
        if progress < warmup_fraction:
            # Linear warmup
            return initial_value * (progress / max(warmup_fraction, 1e-8))
        # Linear decay after warmup
        remaining_portion = max(1.0 - warmup_fraction, 1e-8)
        lr = initial_value * (1.0 - (progress - warmup_fraction) / remaining_portion)
        return max(0.0, lr)
    return func

def save_gif(frames, filename='example_baseline.gif', duration=50):
    try:
        from matplotlib.animation import FuncAnimation
        import matplotlib.pyplot as plt
        import os

        # Create output directory if it doesn't exist
        out_dir = os.path.dirname(filename)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        # Render frames into a Matplotlib figure to standardize resolution/quality
        fig, ax = plt.subplots(figsize=(8, 8))  # ~800x800 at 100 DPI
        ax.axis('off')

        def update(frame_idx):
            ax.clear()
            ax.imshow(frames[frame_idx], interpolation='nearest')
            ax.axis('off')
            return [ax]

        ani = FuncAnimation(fig, update, frames=len(frames), interval=duration)
        ani.save(filename, writer='pillow', dpi=100)
        plt.close(fig)
        print(filename + " saved.")
    except Exception as e:
        print(f"Error saving {filename}: {e}")

# dynamically import environment class from cmdline argument
def import_env(path):
    try:
        module_path, class_name = path.rsplit('.', 1)
        module = importlib.import_module(module_path)
        EnvClass = getattr(module, class_name)
        return EnvClass 
    except (ImportError, AttributeError, ValueError) as e:
        print(f'Error: Could not import environment {path}: {e}')
        sys.exit(1)

def make_env(env_class):
    def _init():
        env = env_class()
        env = Monitor(env)
        return env
    return _init

class TrainingCallback(BaseCallback):
    """
    Hook for custom environment-defined metrics
    """
    def __init__(self,  model, save_path='', display_metrics=True, success_checkpoint=1.0, checkpoint_interval=500000, verbose=2):
        super(TrainingCallback, self).__init__(verbose)

        self.step_metric_histories = {}
        self.episode_metric_histories = {}
        self.model = model
        self.save_path = save_path
        self.success_checkpoint = success_checkpoint
        self.checkpoint_interval = checkpoint_interval
        self.display_metrics = display_metrics

        self.record_step_metrics = False
        self.record_episode_metrics = False

        self.last_checkpoint_step = 0
        self.best_success_rate = -float('inf')
        self.current_interval_step = 0
    
    def _on_training_start(self):
        try:
            self.training_env.get_attr('get_step_metrics')
            self.record_step_metrics = True
        except (AttributeError, NotImplementedError) as _:
            self.record_step_metrics = False

        try:
            self.training_env.get_attr('get_episode_metrics')
            self.record_episode_metrics = True
        except (AttributeError, NotImplementedError) as e:
            print(f"can't find episode metrics callback {e}")
            self.record_episode_metrics = False

        print(f"Env has step metrics: {self.record_step_metrics}")
        print(f"Env has episode metrics: {self.record_episode_metrics}")
    
    def _on_step(self):
        self.current_interval_step += 1
        if self.record_step_metrics:
            try:
                step_metrics_list = self.training_env.get_attr('get_step_metrics')
                
                all_step_metrics = [env_fn() for env_fn in step_metrics_list]
                
                # Use only the first environment's metrics for simplicity
                # Could also average across environments or track separately
                step_metrics = all_step_metrics[0]

                for metric, value in step_metrics.items():
                    self.logger.record(f"step/{metric}", value)

            except Exception as e:
                print(f"Error getting step metrics: {e}")
                traceback.print_exc()
                self.record_step_metrics = False

        # Checkpoint based on timestep interval (skip if checkpoint_interval >= 10M = disable)
        if self.checkpoint_interval and self.checkpoint_interval < 10_000_000:
            if self.current_interval_step >= self.checkpoint_interval:
                print("\n\n\nsaving checkpoint model\n\n\n")
                self._save_checkpoint(reason="interval")
                self.current_interval_step = 0
            
            # rollout with model, n envs 

        return True

    def _on_rollout_end(self):
        print(f"_on_rollout_end {self.record_episode_metrics}")

        if self.record_episode_metrics:
            try:
                episode_metrics_fns = self.training_env.get_attr('get_episode_metrics')
                all_episode_metrics = [env_fn() for env_fn in episode_metrics_fns]
                episode_metrics = all_episode_metrics[0]

                for metric, value in episode_metrics.items():
                    self.logger.record(f"episode/{metric}", value)

            except Exception as e:
                print(f"Error getting episode metrics: {e}")
                traceback.print_exc()
                self.record_episode_metrics = False

        success_rate = self.logger.name_to_value.get("rollout/success_rate", None)
        if success_rate is not None:
            if success_rate > self.best_success_rate and success_rate >= self.success_checkpoint:
                print(f"New best success rate {success_rate:.3f} (previous {self.best_success_rate:.3f})")
                self.best_success_rate = success_rate
                self._save_checkpoint(reason=f"best_success_rate_{success_rate:.3f}")

    def _save_checkpoint(self, reason=""):
        if not self.save_path:
            print("No save_path set; skipping checkpoint save.")
            return

        os.makedirs(self.save_path, exist_ok=True)
        checkpoint_name = f"checkpoint_{self.num_timesteps}_steps"
        if reason:
            checkpoint_name += f"_{reason.replace(' ', '_')}"
        save_file = os.path.join(self.save_path, checkpoint_name)

        print(f"Saving model checkpoint at {save_file} (Reason: {reason})")
        self.model.save(save_file)

def train_baseline(trial_name, trial_dir, num_envs, env_class, num_timesteps, num_episodes, success_checkpoint, checkpoint_interval, display_metrics, hyperparams, load=False):
    
    env = SubprocVecEnv([make_env(env_class) for _ in range(num_envs)])
    # If using pixel features, disable observation normalization (env already emits CHW images)
    if hyperparams.get('pixel_feat', False):
        env = VecNormalize(env, norm_obs=False, norm_reward=True)
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True)
  
    tensorboard_log = os.path.join(trial_dir, 'tensorboard_logs')

    # Determine which algorithm to use
    use_aux = hyperparams.get('aux', False)
    if hyperparams.get('non_recurrent', False):
        model_class = PPO
    elif use_aux:
        model_class = AuxiliaryRecurrentPPO
    else:
        model_class = RecurrentPPO
    
    if load:
        model = model_class.load(os.path.join(trial_dir, 'saved_model'))
    else:
        # Common parameters for both PPO and RecurrentPPO
        policy_kwargs = {'net_arch': dict(pi=[128], vf=[128], lstm_hidden_size=256, optimizer_class=torch.optim.AdamW)}
        if use_aux:
            aux_target_dims = DENSE_AUX_TARGET_DIMS if hyperparams.get('aux_dense', False) else DEFAULT_AUX_TARGET_DIMS
            policy_kwargs['aux_target_dims'] = aux_target_dims
        
        if hyperparams.get('pixel_feat', False):
            policy_kwargs.update({
                'features_extractor_class': ImagePairVecFusionLSTMNetFlatPreLSTMFeatureExtractor,
                'features_extractor_kwargs': {
                    'features_dim': 128,
                    'img_dim': hyperparams.get('img_dim', 64),
                },
            })
        model_params = {
            'policy': AuxiliaryFeedforwardMlpLSTMPolicy if use_aux else hyperparams['policy'],
            'env': env,
            'gamma': 0.999,
            'verbose': hyperparams['verbose'],
            'batch_size': hyperparams['batch_size'],
            'learning_rate': warmup_linear_schedule(hyperparams['lr'], warmup_fraction=0.10),
            'ent_coef': hyperparams['ent_coef'],
            'policy_kwargs': policy_kwargs,
            'target_kl': 0.02,
            'clip_range': 0.2,
            'max_grad_norm': hyperparams['max_grad_norm'],
            'n_epochs': hyperparams['n_epochs'],
            'n_steps': hyperparams['n_steps'],
            'device': 'cuda',
            'tensorboard_log': tensorboard_log
        }
        if use_aux:
            aux_target_dims = DENSE_AUX_TARGET_DIMS if hyperparams.get('aux_dense', False) else DEFAULT_AUX_TARGET_DIMS
            model_params['aux_target_dims'] = aux_target_dims
            model_params['aux_coef'] = hyperparams.get('aux_coef', 0.1)
        
        try:
            model = model_class(**model_params)
        except ValueError as e:
            # Try to find the policy in custom_models module
            print(f"Policy '{hyperparams['policy']}' not found in SB3. Searching in custom_models...")
            try:
                import opentamp.baselines.custom_models
                policy_class = getattr(opentamp.baselines.custom_models, hyperparams['policy'])
                model_params['policy'] = policy_class
                model = model_class(**model_params) 
                print(f"Successfully loaded custom policy: {hyperparams['policy']}")
            except (ImportError, AttributeError) as custom_e:
                print(f"Failed to load custom policy '{hyperparams['policy']}': {custom_e}")
                raise e

    callback = TrainingCallback(
        model,
        save_path=trial_dir,
        display_metrics=display_metrics,
        success_checkpoint=success_checkpoint,
        checkpoint_interval=checkpoint_interval,
    )

    print(f"Training with {num_timesteps} total timesteps")

    model.set_logger(configure(tensorboard_log, ['stdout', 'tensorboard']))

    model.learn(total_timesteps=num_timesteps, callback=callback, log_interval=1)
    model.save(os.path.join(trial_dir, 'saved_model'))
    env.save(os.path.join(trial_dir, 'saved_env_state.pkl'))

    mean_reward = eval_rollout(model, env_class, trial_dir, n_eval_episodes=num_episodes, pixel_feat=hyperparams.get('pixel_feat', False))
    print(f"Mean reward: {mean_reward}")
    env.close()
    
def load_baseline(trial_dir, num_envs, env_class, num_episodes, non_recurrent=False, pixel_feat: bool = False):
    env = SubprocVecEnv([make_env(env_class) for _ in range(num_envs)])
    env = VecNormalize.load(os.path.join(trial_dir, 'saved_env_state.pkl'), env)
    
    # Check if the model is RecurrentPPO or regular PPO by examining the saved model
    model_path = os.path.join(trial_dir, 'saved_model')
    if non_recurrent:
        model = PPO.load(model_path, map_location='cpu')
    else:
        model = RecurrentPPO.load(model_path, map_location='cpu')
    
    rollout_stats = eval_rollout(model, env_class, trial_dir, n_eval_episodes=num_episodes, pixel_feat=pixel_feat) 
    print(f"Mean episode return: {rollout_stats['mean_total_reward']}")
    env.close()

def eval_rollout(model, env_class, trial_dir, n_eval_episodes, pixel_feat: bool = False):
    print(f"\n\nRolling out on {n_eval_episodes} episodes.")
    
    env = DummyVecEnv([make_env(env_class)])
    # Try load VecNormalize stats; if absent, keep env as is
    try:
        env = VecNormalize.load(os.path.join(trial_dir, 'saved_env_state.pkl'), env)
    except Exception:
        pass
    has_episode_metrics = hasattr(env.envs[0], 'get_episode_metrics') 

    rollout_stats = {
        'episode_mean_rewards': [],
        'episode_total_rewards': [],    
        'episode_successes': [],
    }
    records = [] # for CSV
    custom_metrics = {}

    # Check if model is recurrent
    is_recurrent = isinstance(model, RecurrentPPO)

    for episode in range(n_eval_episodes):
        obs = env.reset()
        lstm_states = None if is_recurrent else None
        episode_starts = np.ones((env.num_envs,), dtype=bool)
        done = False
        frames = []
        step = 0

        step_rewards = []
        total_reward = 0
        is_success = False
        ep_custom_metrics = {}

        while not done:
            if is_recurrent:
                action, lstm_states = model.predict(
                    obs, 
                    state=lstm_states, 
                    episode_start=episode_starts,
                    deterministic=DETERMINISTIC_ROLLOUT
                )
            else:
                action, _ = model.predict(
                    obs,
                    deterministic=DETERMINISTIC_ROLLOUT
                )
            
            obs, rewards, terminateds, info = env.step(action)

            if has_episode_metrics and not terminateds[0]:
                try:
                    ep_custom_metrics = env.get_attr('get_episode_metrics')[0]()
                    for k, v in ep_custom_metrics.items():
                        custom_metrics.setdefault(k, []).append(v)
                except Exception as _:
                    breakpoint()
                    has_episode_metrics = False

            done = terminateds[0]
            total_reward += rewards[0]
            step_rewards.append(rewards[0])
            if done and info[0].get('is_success', False):
                is_success = True 
            
            episode_starts = terminateds
            
            frames.append(env.envs[0].render())
            
            step += 1
        
        rollout_stats['episode_successes'].append(is_success)
        rollout_stats['episode_mean_rewards'].append(total_reward/step)
        rollout_stats['episode_total_rewards'].append(total_reward)

        record = {
            'episode': episode,
            'total_reward': total_reward,
            'mean_reward': total_reward / step if step > 0 else 0.0,
            'success': is_success
        }
        if has_episode_metrics:
            record.update(ep_custom_metrics)
        records.append(record)
        
        if frames:
            episodes_dir = os.path.join(trial_dir, 'episodes')
            if not os.path.exists(episodes_dir):
                os.makedirs(episodes_dir)
            
            save_gif(frames, filename=os.path.join(episodes_dir, f'episode_{episode}.gif'))

    if n_eval_episodes > 0:
        summary = {
            'episode': 'summary',
            'total_reward': sum(rollout_stats['episode_total_rewards']) / n_eval_episodes, 
            'mean_reward': sum(rollout_stats['episode_mean_rewards']) / n_eval_episodes,
            'success': sum(rollout_stats['episode_successes']) / n_eval_episodes
        }
        for k, vals in custom_metrics.items():
            summary[k] = sum(vals) / len(vals) if vals else 0.0

        records.append(summary)

        df = pd.DataFrame(records)
        csv_path = os.path.join(trial_dir, "rollout_stats.csv")
        df.to_csv(csv_path, index=False) 

    env.close()
    return rollout_stats

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # general configuration
    parser.add_argument("--trial_name", nargs='?', default='', type=str, help='Name for trial. Defaults to trial_[datetime]')
    parser.add_argument("--save_dir", nargs='?', default='saved_baselines', type=str, help='Directory to store saved baselines')
    parser.add_argument("--load", action="store_true", default=False, help="Load existing model to continue training")
    parser.add_argument("--rollout", action="store_true", default=False, help="Load existing model to generate rollout gifs")
    parser.add_argument("--num_episodes", default=20, type=int, help="Number of rollout episodes/saved gifs")
    parser.add_argument("--display_metrics", action="store_true", default=False, help="Show metric plots on training end")
    parser.add_argument("--env", nargs='?', default='opentamp.envs.experimental_floorplan_env.FloorplanEnvWrapper', type=str, help='Module path for enviroment to use.')
    parser.add_argument("--pixel_feat", action="store_true", default=False, help="Use CNN feature extractor for pixel observations (with VecTransposeImage and norm_obs=False)")
    parser.add_argument("--img_dim", default=64, type=int, help="Image dimension (H=W) for pixel feature networks. Default 64.")
    # training configuration. hyperparam defaults match SB3 defaults.
    parser.add_argument("--success_checkpoint", default=1.0, type=float, help="Rollout success rate to save policy version at")
    parser.add_argument("--checkpoint_interval", default=500000, type=int, help="Timestep interval to save model checkpoints")
    parser.add_argument("--num_envs", default=32, type=int, help="Number of environments")
    parser.add_argument('--num_timesteps', default=100000, type=int, help="Number of training timesteps")
    parser.add_argument('--policy', default='MlpLstmPolicy', type=str, help='RPPO policy to use.')
    parser.add_argument('--non_recurrent', action="store_true", default=False, help="Use regular PPO instead of RecurrentPPO")
    parser.add_argument('--verbose', default=2, type=int)
    parser.add_argument('--clip_range', default=0.25, type=float)
    parser.add_argument('--batch_size', default=2048, type=int)
    parser.add_argument('--n_steps', default=128, type=int)
    parser.add_argument('--n_epochs', default=4, type=int)
    parser.add_argument('--lr', default=3e-4, type=float)
    parser.add_argument('--ent_coef', default=0.05, type=float)
    parser.add_argument('--max_grad_norm', default=0.5, type=float)
    parser.add_argument('--aux', action="store_true", default=False, help="Use auxiliary prediction loss (pct_explored_current_room, pct_explored_total). Env must provide info['aux_targets'].")
    parser.add_argument('--aux_dense', action="store_true", default=False, help="Use dense aux targets (rel_pos_to_waypoint, rel_pos_to_door). Implies --aux. Use with Nav2DAuxEnvWrapperWaypoint.")
    parser.add_argument('--aux_coef', default=0.1, type=float, help="Coefficient for auxiliary loss when --aux is set.")

    args = parser.parse_args()

    # dynamic import for environment classes
    env_class = import_env(args.env) 

    if args.trial_name:
        trial_name = args.trial_name
    else:
        trial_name = datetime.datetime.now().strftime("trial_%y-%m-%d_%H:%M:%S")

    trial_dir = os.path.join(args.save_dir, trial_name)
    os.makedirs(args.save_dir, exist_ok=True)
    if os.path.exists(trial_dir) and not args.rollout:
        # Find a unique directory name by incrementing
        counter = 0
        original_trial_dir = trial_dir
        while os.path.exists(trial_dir):
            trial_dir = f"{original_trial_dir}_{counter}"
            counter += 1
        print(f"Trial directory already exists! Using {trial_dir} instead.")
    os.makedirs(trial_dir, exist_ok=True)

    if args.rollout:
        print(f"\n\nLoading saved RPPO baseline for trial {trial_name}")
        load_baseline(trial_dir, args.num_envs, env_class, args.num_episodes, args.non_recurrent, pixel_feat=args.pixel_feat)
    else:
        print(f"\n\nTraining {'PPO' if args.non_recurrent else 'RecurrentPPO'} baseline for trial {trial_name}")

        # SB3 RecurrentPPO hyperparams
        use_aux = args.aux or args.aux_dense
        hyperparams = {
            'policy':     args.policy,
            'verbose':    args.verbose,
            'clip_range': args.clip_range,
            'batch_size': args.batch_size,
            'n_steps':    args.n_steps,
            'n_epochs': args.n_epochs,
            'lr':         args.lr,
            'ent_coef':   args.ent_coef,
            'max_grad_norm': args.max_grad_norm,
            'non_recurrent': args.non_recurrent,
            'pixel_feat': args.pixel_feat,
            'img_dim': args.img_dim,
            'aux': use_aux,
            'aux_dense': args.aux_dense,
            'aux_coef': args.aux_coef,
        }
        train_baseline(
            trial_name, trial_dir, 
            args.num_envs, env_class, 
            args.num_timesteps, args.num_episodes,
            args.success_checkpoint,
            args.checkpoint_interval,
            args.display_metrics, hyperparams, load=args.load
        )
    sys.exit(0)
