"""
GoalEnv wrapper for Nav2DRoomsEnv8RoomProcUnseen.
Exposes achieved_goal (agent position) and desired_goal (target position) for HAC/HER.

Nav2DGoalEnvWrapper: full GoalEnv with Dict(observation, achieved_goal, desired_goal).
Nav2DGoalEnvHACAdapter: wraps it for unmodified HAC - flat obs, step returns 4-tuple.
Use goal = env.current_goal after reset() for the episode's desired_goal.
"""

import numpy as np
from gymnasium import spaces
from gymnasium.core import ObsType
from gymnasium import Wrapper

from opentamp.envs.nav_2d_rooms_env import Nav2DRoomsEnv8RoomProcUnseen


class Nav2DGoalEnvWrapper(Nav2DRoomsEnv8RoomProcUnseen):
    """
    Thin wrapper around Nav2DRoomsEnv8RoomProcUnseen that exposes a GoalEnv interface.
    - achieved_goal: agent position (x, y)
    - desired_goal: target position (x, y)
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        goal_space = spaces.Box(
            low=np.array([-100.0, -100.0], dtype=np.float32),
            high=np.array([100.0, 100.0], dtype=np.float32),
            shape=(2,),
            dtype=np.float32,
        )
        raw_obs_space = self.observation_space
        self.observation_space = spaces.Dict(
            {
                "observation": raw_obs_space,
                "achieved_goal": goal_space,
                "desired_goal": goal_space,
            }
        )

    def _get_obs(self) -> dict:
        obs = super()._get_observation()
        return {
            "observation": obs.astype(np.float32),
            "achieved_goal": self._state.astype(np.float32).copy(),
            "desired_goal": self._target.astype(np.float32).copy(),
        }

    def compute_reward(
        self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info: dict
    ) -> float:
        dist = np.linalg.norm(achieved_goal - desired_goal)
        return 0.0 if dist < self.success_threshold else -1.0

    def reset(self, *, seed=None, options=None) -> tuple[ObsType, dict]:
        obs, info = super().reset(seed=seed, options=options)
        return self._get_obs(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        goal_obs = self._get_obs()
        info["is_success"] = bool(
            np.linalg.norm(self._state - self._target) < self.success_threshold
        )
        return goal_obs, reward, terminated, truncated, info

    def reset_to_state(self, state):
        obs, info = super().reset_to_state(state)
        return self._get_obs(), info


class Nav2DGoalEnvHACAdapter(Wrapper):
    """
    Adapter so HAC works without modifying HAC code.
    - observation = achieved_goal (flat 2D)
    - step() returns 4-tuple (next_state, reward, done, info) for old gym API
    - After reset(), use env.current_goal for the episode's desired_goal
    """

    def __init__(self, env: Nav2DGoalEnvWrapper):
        super().__init__(env)
        self.observation_space = spaces.Box(
            low=-100.0, high=100.0, shape=(2,), dtype=np.float32
        )
        self.current_goal: np.ndarray | None = None

    def reset(self, *, seed=None, options=None) -> tuple[np.ndarray, dict]:
        obs, info = self.env.reset(seed=seed, options=options)
        self.current_goal = obs["desired_goal"].copy()
        info["goal"] = self.current_goal
        return obs["achieved_goal"].astype(np.float32), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        next_state = obs["achieved_goal"].astype(np.float32)
        done = bool(terminated or truncated)
        return next_state, float(reward), done, info


def make_hac_nav2d_env(**kwargs) -> Nav2DGoalEnvHACAdapter:
    """Factory: Nav2DGoalEnvHACAdapter(Nav2DGoalEnvWrapper(...)). Use env.current_goal after reset."""
    return Nav2DGoalEnvHACAdapter(Nav2DGoalEnvWrapper(**kwargs))


if __name__ == "__main__":
    # Quick smoke test
    env = make_hac_nav2d_env(max_steps=20)
    state, info = env.reset(seed=0)
    goal = env.current_goal
    print("state:", state, "goal:", goal, "state_dim:", env.observation_space.shape[0])
    for _ in range(5):
        state, r, done, info = env.step(env.action_space.sample())
        print("step state:", state, "reward:", r, "done:", done)
