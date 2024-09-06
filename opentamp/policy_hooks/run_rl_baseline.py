import numpy as np

import gymnasium as gym

import random
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from opentamp.envs.floorplan_env import FloorplanEnv

from stable_baselines3.common.callbacks import BaseCallback, EvalCallback

from stable_baselines3.common.logger import configure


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
            reward = 1.0 if np.linalg.norm(self.num - action) < 0.1 else 0.0
        else:
            done = False
            reward = 0.0

        return np.array([0.0]), reward, done, False, {}

    def render(self):
        pass

class TmpCallback(BaseCallback):
    def _on_step(self):
        print(self.locals['rewards'])

        return True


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

def main():
    def make_env():
        return tmp_env()

    tmp_path = "./tmp/logs/"
    # set up logger
    new_logger = configure(tmp_path, ["stdout", "csv"])
    num_envs = 64
    num_ts = 10,000,000

    env = SubprocVecEnv([make_env for _ in range(num_envs)])

    # env = tmp_env()

    model = RecurrentPPO("MlpLstmPolicy", env, verbose=2, clip_range=0.05, ent_coef=0.05, batch_size=4096)
    model.set_logger(new_logger)
    model.learn(num_ts, callback=EvalCallback(DummyVecEnv([make_env for _ in range(num_envs)])))

    vec_env = model.get_env()
    mean_reward, std_reward = evaluate_policy(model, vec_env, n_eval_episodes=20, warn=False)
    print(mean_reward)

    model.save("ppo_recurrent_bimodal")

if __name__ == '__main__':
    main()