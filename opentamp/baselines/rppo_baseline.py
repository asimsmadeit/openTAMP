#
#   Configurable Recurrent PPO baseline
#   Supports any well-defined environment 
#

import os
import sys 
import argparse
import random 
import datetime 
import importlib

from PIL import Image
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from sb3_contrib import RecurrentPPO

from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common import results_plotter
from stable_baselines3.common.callbacks import BaseCallback
# from opentamp.core import *
# from opentamp.envs.floorplan_env import FloorplanEnv, FloorplanEnvWrapper

def save_gif(frames, filename='example_baseline.gif', duration=10):
    img = [Image.fromarray(frame) for frame in frames]
    img[0].save(filename, save_all=True, append_images=img[1:], duration=duration, loop=0)
    print(filename + " saved.")

# TODO multiplot
def save_plot(title, xlabel, ylabel, filename, values, show=True, figsize=(15, 10)):
    plt.figure(figsize=figsize)

    # generate x axis
    timesteps = np.arange(len(values))
    plt.plot(timesteps, values, label='ylabel', linewidth=2)

    plt.title(title, fontsize=16)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)

    plt.savefig(filename, bbox_inches='tight', dpi=300)

    if show:
        plt.show()

    plt.close()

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

class TrainingMetricCallback(BaseCallback):
    """
    Hook for custom environment-defined metrics
    """
    def __init__(self,  model, save_path='', display_metrics=True, verbose=2):
        super(TrainingMetricCallback, self).__init__(verbose)

        # to impl in envs: get_step_metrics()
        # ex: get_step_metrics() -> { 'dist_to_target': 50, 'angle': 0.5 }
        # can use to visualize subrewards 
        # compile here via _on_step

        self.reward_history = []
        self.step_metric_histories = {}
        self.episode_metric_histories = {}
        self.model = model # hack?
        self.save_path = save_path
        self.display_metrics = display_metrics

        # check if env has callbacks implemented
        # for now only takes metrics from one environment
        try:
            self.get_step_metrics = self.training_env.get_attr('get_step_metrics')[0] 
            self.record_step_metrics = True
        except AttributeError as _:
            self.record_step_metrics = False 

        try:
            self.get_episode_metrics = self.training_env.get_attr('get_episode_metrics')[0] 
            self.record_episode_metrics = True
        except AttributeError as _:
            self.record_episode_metrics = False 

        print(f"Env has step metrics: {self.record_step_metrics}")
        print(f"Env has episode metrics: {self.record_episode_metrics}")
    
    def _on_step(self):
        if self.record_step_metrics:
            step_metrics = self.get_step_metrics()

            for metric, v in step_metrics.items():
                if metric in self.step_metric_histories:
                    self.step_metric_histories[metric].append(v)
                else:
                    self.step_metric_histories[metric] = [v]

        return True

    def _on_rollout_end(self):
        if self.record_episode_metrics:
            episode_metrics = self.get_episode_metrics()

            for metric, v in episode_metrics.items():
                if metric in self.episode_metric_histories:
                    self.episode_metric_histories[metric].append(v)
                else:
                    self.episode_metric_histories[metric] = [v]

    
    def _on_training_end(self): 
        if self.episode_metric_histories:
            for metric in self.episode_metric_histories.keys():
                save_plot(
                    f'{metric} vs. Episode', 'Episode', metric,
                    os.path.join(self.save_path, f'{metric}.png'), np.array(self.episode_metric_histories[metric]),
                    show = self.display_metrics 
                )

        if self.step_metric_histories:
            for metric in self.step_metric_histories.keys():
                save_plot(
                    f'{metric} vs. Timestep', 'Timestep', metric,
                    os.path.join(self.save_path, f'{metric}.png'), np.array(self.step_metric_histories[metric]),
                    show = self.display_metrics
                )


def train_baseline(trial_dir, num_envs, env_class, num_timesteps, num_episodes, display_metrics, hyperparams):
    
    env = DummyVecEnv([make_env(env_class) for _ in range(num_envs)])
    env = VecNormalize(env, norm_obs=True, norm_reward=True)
    
    model = RecurrentPPO(hyperparams['policy'], env, verbose=hyperparams['verbose'], 
                         clip_range=hyperparams['clip_range'], 
                         batch_size=hyperparams['batch_size'],
                         #n_steps=hyperparams['n_steps'],
                         learning_rate=hyperparams['lr'],
                         ent_coef=hyperparams['ent_coef'], device='auto')

    callback = TrainingMetricCallback(model, trial_dir, display_metrics)

    print(f"Training with {num_timesteps} total timesteps")
    model.learn(total_timesteps=num_timesteps, callback=callback)
    
    mean_reward = custom_eval(model, env, trial_dir, n_eval_episodes=num_episodes)
    print(f"Mean reward: {mean_reward}")
    
    model.save(os.path.join(trial_dir, 'saved_model'))
    return model, env

def load_baseline(trial_dir, num_envs, env_class, num_episodes):
    env = DummyVecEnv([make_env(env_class) for _ in range(num_envs)])
    env = VecNormalize(env, norm_obs=True, norm_reward=True)

    model = RecurrentPPO.load(os.path.join(trial_dir, 'saved_model'))
    mean_reward = custom_eval(model, env, trial_dir, n_eval_episodes=num_episodes) 
    print(f"Mean reward: {mean_reward}")
    return model, env 

def custom_eval(model, env, trial_dir, n_eval_episodes):
    print(f"\n\nRolling out on {n_eval_episodes} episodes.")
    all_rewards = []
    
    for episode in range(n_eval_episodes):
        obs = env.reset()
        lstm_states = None
        episode_starts = np.ones((env.num_envs,), dtype=bool)
        done = False
        episode_reward = 0
        frames = []
        step = 0
        
        while not done:
            action, lstm_states = model.predict(
                obs, 
                state=lstm_states, 
                episode_start=episode_starts, 
                deterministic=True
            )
            
            obs, rewards, terminateds, _ = env.step(action)
            episode_reward += rewards[0]
            
            episode_starts = terminateds
            
            if step % 10 == 0:
                frames.append(env.envs[0].render())
            
            done = terminateds[0]
            step += 1
        
        all_rewards.append(episode_reward)
        
        if frames:
            episodes_dir = os.path.join(trial_dir, 'episodes')
            if not os.path.exists(episodes_dir):
                os.makedirs(episodes_dir)
            
            save_gif(frames, filename=os.path.join(episodes_dir, f'episode_{episode}.gif'))
    
    mean_reward = np.mean(all_rewards)
    return mean_reward

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # general configuration
    parser.add_argument("--trial_name", nargs='?', default='', type=str, help='Name for trial. Defaults to trial_[datetime]')
    parser.add_argument("--save_dir", nargs='?', default='saved_baselines', type=str, help='Directory to store saved baselines')
    parser.add_argument("--load", action="store_true", default=False, help="Load existing model")
    parser.add_argument("--num_episodes", default=1, type=int, help="Number of rollout episodes/saved gifs")
    parser.add_argument("--display_metrics", action="store_true", default=False, help="Show metric plots on training end")
    parser.add_argument("--env", nargs='?', default='opentamp.envs.example_env.ExampleEnv', type=str, help='Module path for enviroment to use.')
    # training configuration. hyperparam defaults match SB3 defaults.
    parser.add_argument("--num_envs", default=4, type=int, help="Number of environments")
    parser.add_argument('--num_timesteps', default=1000, type=int, help="Number of training timesteps")
    parser.add_argument('--policy', default='MlpLstmPolicy', type=str, help='RPPO policy to use.')
    parser.add_argument('--verbose', default=2, type=int)
    parser.add_argument('--clip_range', default=0.2, type=float)
    parser.add_argument('--batch_size', default=512, type=int)
    parser.add_argument('--n_steps', default=512, type=int)
    parser.add_argument('--lr', default=3e-4, type=float)
    parser.add_argument('--ent_coef', default=0.05, type=float)

    args = parser.parse_args()

    # dynamic import for environment classes
    env_class = import_env(args.env) 

    if args.trial_name:
        trial_name = args.trial_name
    else:
        trial_name = datetime.datetime.now().strftime("trial_%y-%m-%d_%H:%M:%S")

    trial_dir = os.path.join(args.save_dir, trial_name)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(trial_dir, exist_ok=True)

    #log_dir = os.path.join(trial_dir, 'log')
    #if not os.path.exists(log_dir):
    #    os.makedirs(log_dir)

    if args.load:
        print(f"\n\nLoading saved RPPO baseline for trial {trial_name}")
        model, env = load_baseline(args.save_dir, args.num_envs, env_class, args.num_episodes)
    else:
        print(f"\n\nTraining RPPO baseline for trial {trial_name}")

        # SB3 RecurrentPPO hyperparams
        hyperparams = {
            'policy':     args.policy,
            'verbose':    args.verbose,
            'clip_range': args.clip_range,
            'batch_size': args.batch_size,
            'n_steps':    args.n_steps,
            'lr':         args.lr,
            'ent_coef':   args.ent_coef
        }
        model, env = train_baseline(trial_dir, args.num_envs, env_class, args.num_timesteps, args.num_episodes, args.display_metrics, hyperparams)
