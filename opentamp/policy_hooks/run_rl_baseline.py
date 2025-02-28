import numpy as np

import gymnasium as gym

import random
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from opentamp.envs.floorplan_env import FloorplanEnv, FloorplanEnvWrapper

from stable_baselines3.common.callbacks import BaseCallback, EvalCallback

from stable_baselines3.common.monitor import Monitor 

from stable_baselines3.common.logger import configure

import mediapy as media
import imageio

import pickle

import matplotlib.pyplot as plt

# import multiprocessing
# multiprocessing.set_start_method('spawn')

# env = BlankEnvWrapperBimodal()

class tmp_env(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Box(low=np.array([0.]*1), high=np.array([1.0]*1), shape=(1,), dtype='float32')
        self.observation_space = gym.spaces.Box(low=np.array([0.]*1), high=np.array([1.0]*1), shape=(1,), dtype='float32')

    def reset(self, seed=None):
        self.num = random.random()
        self.t = 0
        return np.array([self.num]), {}

    def step(self, action):
        self.t += 1
        if self.t == 2:
            done = True
            reward = -np.linalg.norm(self.num - action)
            info = {'constant_stat': 1.0}
        else:
            done = False
            reward = 0.0
            info = {'constant_stat': 0.0}

        return np.array([0.0]), reward, done, False, info

    def render(self):
        return np.zeros((100, 100, 3), dtype=np.uint8)

class TmpCallback(BaseCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.episode_stats = []

    def _on_step(self):
        infos = self.locals.get('infos', [])
        # In vectorized environments, iterate over each environment instance
        num_envs = 0
        grip_closest_distances = []
        for info in infos:
            # Check if the episode is finished (Monitor wrapper adds an 'episode' key)
            if 'episode' in info:                # When an episode ends, check for a custom statistic in the info dict
                for key in ['grip_closest_distance']:
                    num_envs += 1   
                    grip_closest_distances.append(info[key])
        
        self.logger.record('eval/grip_closest_distance', np.mean(grip_closest_distances) if num_envs > 0 else None)
        return True  # Continue training


# del model # remove to demonstrate saving and loading

# model = RecurrentPPO.load("ppo_recurrent")

# obs = vec_env.reset()
# # cell and hidden state of the LSTM
# lstm_states = None
# num_envs = 1
# # Episode start signals are used to reset the lstm states
# episode_starts = np.ones((num_envs,), dtype=bool)
# while True:
#     action, lstm_states = model.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=True)
#     obs, rewards, dones, info = vec_env.step(action)
#     episode_starts = dones
    # print(rewards)
    # vec_env.render("human") ## TODO fill in with render logic here


def make_env_dummy():
    env = tmp_env()
    return Monitor(env)

# have to add walls and stuff manually here... (env not created in client code)
def make_env():
    env = FloorplanEnvWrapper()
    env.walls = [
        (np.array([0., 0.]), np.array([0., 5.])),
        (np.array([0., 0.]), np.array([5., 0.])),
        (np.array([5.0, 0.0]), np.array([5., 5.])),
        (np.array([0., 5.]), np.array([5., 5.])),
        (np.array([0., 2.5]), np.array([2.0, 2.5])),
        (np.array([3.0, 2.5]), np.array([5.0, 2.5]))
    ]
    env.reset()
    return Monitor(env)


def main_load(load_string, num_envs, num_gifs=1):
    stats_dicts = []

    import os

    model_path = load_string + '/model.zip'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No model found at {model_path}")

    videos_dir = load_string + '/videos'
    if not os.path.exists(videos_dir):
        os.makedirs(videos_dir)
    else:
        for filename in os.listdir(videos_dir):
            file_path = os.path.join(videos_dir, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)

    model = RecurrentPPO.load(load_string + '/model.zip')
    vec_env = DummyVecEnv([make_env for _ in range(num_envs)])

    vec_env.render_mode = 'rgb_array'

    for i in range(num_gifs):
        obs = vec_env.reset()
        # while np.linalg.norm(vec_env.envs[0].position - vec_env.envs[0].target) < 3.0:
        #     obs = vec_env.reset()

        # cell and hidden state of the LSTM
        lstm_states = None
        # Episode start signals are used to reset the lstm states
        episode_starts = np.ones((num_envs,), dtype=bool)

        should_stop = False
        gif_images = []

        dummy_env = make_env()
        dummy_env.reset()

        dummy_env.env.position = vec_env.envs[0].position
        dummy_env.env.target = vec_env.envs[0].target
        dummy_env.env.walls = vec_env.envs[0].walls
        dummy_env.env.curr_angle = vec_env.envs[0].curr_angle

        curr_stats_dict = None

        while not should_stop:
            action, lstm_states = model.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=True)
            obs, rewards, dones, info = vec_env.step(action)

            if dones[0]:
                stats_dicts.append(curr_stats_dict)

            episode_starts = dones
            dummy_env.step(action[0])

            gif_images.append(dummy_env.render())        
            media.write_image('tmp_image', gif_images[-1])
            should_stop = dones[0]

            # curr_stats_dict = dummy_env.compute_stats_dict()

        print('Finished episode!')

        imageio.mimwrite(load_string + f'/videos/baseline_rollout_{i}.gif', gif_images, duration=1)
    
    import seaborn as sns
    sns.set_theme(style="darkgrid")
    import pandas as pd
    df = pd.read_csv(load_string + '/progress.csv')
    breakpoint()
    timesteps = df['time/total_timesteps'].to_numpy()
    mean_rewards = df['eval/mean_reward'].to_numpy()
    mean_stats = df['eval/grip_closest_distance'].to_numpy()
    plt.plot(timesteps, pd.Series(mean_rewards).interpolate(method='linear'))
    plt.xlabel('Timesteps')
    plt.ylabel('Mean Reward')
    plt.savefig(load_string + '/plot_mean_reward.pdf')
    plt.clf()

    plt.plot(timesteps, pd.Series(mean_stats).interpolate(method='linear'))
    plt.xlabel('Timesteps')
    plt.ylabel('Mean Grip Closest Distance')
    plt.savefig(load_string + '/plot_grip_closest_distance.pdf')
    plt.clf()
    # with open(load_string + '/stats_dicts.pkl', 'wb') as f:    
    #     pickle.dump(stats_dicts, f)

    
    
def main_train(save_str, num_ts, num_envs):
    # set up logger
    new_logger = configure(save_str, ["stdout", "csv"])

    env = SubprocVecEnv([make_env for _ in range(num_envs)])

    # env = tmp_env()

    model = RecurrentPPO("MlpLstmPolicy", env, verbose=2, clip_range=0.05, ent_coef=0.01, batch_size=4096)
    model.set_logger(new_logger)
    model.learn(num_ts, callback=EvalCallback(SubprocVecEnv([make_env for _ in range(num_envs)]), callback_after_eval=TmpCallback(), eval_freq=1000, n_eval_episodes=20))

    vec_env = model.get_env()
    mean_reward, std_reward = evaluate_policy(model, vec_env, n_eval_episodes=20, warn=False)
    print(mean_reward)

    model.save(save_str + '/model.zip')

    # num_gif = 20

    # for i in range(num_gif):
    #     obs = vec_env.reset()
    #     while np.linalg.norm(vec_env.envs[0].position - vec_env.envs[0].target) < 3.0:
    #         obs = vec_env.reset()

    #     # cell and hidden state of the LSTM
    #     lstm_states = None
    #     # Episode start signals are used to reset the lstm states
    #     episode_starts = np.ones((num_envs,), dtype=bool)

    #     should_stop = False
    #     gif_images = []

    #     while not should_stop:
    #         action, lstm_states = model.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=True)
    #         obs, rewards, dones, info = vec_env.step(action)
    #         episode_starts = dones
    #         gif_images.append(vec_env.envs[0].render())
    #         # media.write_image('tmp_image', imgs[0])
    #         should_stop = dones[0]

    #         print('Finished episode!')

    #         imageio.mimwrite("./tmp/server_saves/" + save_str + '_' + str(i), gif_images, duration=0.0001)

import argparse
import os
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("trial_name", type=str, help="Name of the trial")
    parser.add_argument("--load", action='store_true', default=False, help="Flag to load the model")
    parser.add_argument("--num_ts", type=int, default=1e7, help="Number of time steps")
    parser.add_argument("--num_envs", type=int, default=2, help="Number of environments")
    parser.add_argument("--num_gifs", type=int, default=1, help="Number of gifs to save")
    args = parser.parse_args()
    

    trial_path = "saved_baseline_runs/" + args.trial_name
    if os.path.isdir(trial_path) and not args.load:
        raise FileExistsError("Trial already exists")
    os.makedirs(trial_path, exist_ok=True)

    if args.load:
        main_load(f'{trial_path}', args.num_envs, args.num_gifs)
    else:
        main_train(f'{trial_path}', args.num_ts, args.num_envs)

    print('Finished training!')

# if __name__ == '__main__':
    # env = make_env()
    # env.reset()
    # done = False
    # imgs = []
    # while not done:
        # action = env.action_space.sample()
        # obs, reward, done, _, info = env.step(action)
        # imgs.append(env.render())
    # imageio.mimwrite('test_env.gif', imgs, duration=0.0001)
    