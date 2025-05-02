import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
import pygame

class GridEnv(gym.Env):
    """
    A simple 2D grid environment where the agent navigates from the origin to a target.
    
    State space: Continuous 2D coordinates between -1 and 1
    Action space: Continuous 2D vector representing change in position
    """
    
    def __init__(self):
        super(GridEnv, self).__init__()
        
        # Define action and observation space
        # Action space: dx, dy values to move the agent
        self.action_space = spaces.Box(low=-0.1, high=0.1, shape=(2,), dtype=np.float32)
        
        # Observation space: x, y coordinates of the agent and the target
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        
        # Initialize state
        self.reset()
        
        # For visualization
        self.fig = None
        self.ax = None
        self.agent_circle = None
        self.target_circle = None
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Agent starts at the origin
        self.agent_pos = np.random.uniform(-1.0, 1.0, size=2)
        self.start_pos = self.agent_pos.copy()
        
        # Target is randomly placed in the grid
        self.target_pos = np.random.uniform(-1.0, 1.0, size=2)
        
        # Return observation and info
        observation = np.concatenate([self.agent_pos, self.target_pos])
        info = {}
        
        return observation, info
    
    def step(self, action):
        # Update agent position based on action
        self.agent_pos += action
        
        # Clip position to stay within bounds
        self.agent_pos = np.clip(self.agent_pos, -1.0, 1.0)
        
        # Calculate distance to target
        distance = np.linalg.norm(self.agent_pos - self.target_pos)
        
        # Determine if goal is reached (within 0.1 units)
        done = distance < 0.1
        
        # Reward is negative distance to target
        reward = -distance
        
        # Add bonus for reaching target
        if done:
            reward += 10.0
        
        # Return observation, reward, done, truncated, info
        observation = np.concatenate([self.agent_pos, self.target_pos])
        truncated = False
        info = {}
        
        return observation, reward, done, truncated, info

    # for constructing the state_inds dictionary
    def get_state(self):
        return np.concatenate([self.agent_pos, self.start_pos, self.target_pos])
    
    def reset_to_state(self, state):
        self.agent_pos = state[:2]
        self.start_pos = state[2:4]
        self.target_pos = state[4:]

    def render(self):        
        # Constants for rendering
        SCREEN_SIZE = 600
        GRID_COLOR = (200, 200, 200)
        AGENT_COLOR = (255, 0, 0)  # Red
        TARGET_COLOR = (0, 255, 0)  # Green
        BG_COLOR = (255, 255, 255)  # White
        
        # Create a surface for rendering
        surface = pygame.Surface((SCREEN_SIZE, SCREEN_SIZE))
        surface.fill(BG_COLOR)
        
        # Draw grid lines
        for i in range(-10, 11, 2):
            # Convert from environment coordinates to screen coordinates
            pos = int((i / 10.0 + 1) * SCREEN_SIZE / 2)
            # Horizontal lines
            pygame.draw.line(surface, GRID_COLOR, (0, pos), (SCREEN_SIZE, pos), 1)
            # Vertical lines
            pygame.draw.line(surface, GRID_COLOR, (pos, 0), (pos, SCREEN_SIZE), 1)
        
        # Convert positions from environment coordinates (-1 to 1) to screen coordinates (0 to SCREEN_SIZE)
        agent_screen_pos = ((self.agent_pos[0] + 1) * SCREEN_SIZE / 2, 
                           (self.agent_pos[1] + 1) * SCREEN_SIZE / 2)
        target_screen_pos = ((self.target_pos[0] + 1) * SCREEN_SIZE / 2, 
                            (self.target_pos[1] + 1) * SCREEN_SIZE / 2)
        
        # Draw agent and target
        agent_radius = int(0.05 * SCREEN_SIZE / 2)
        target_radius = int(0.05 * SCREEN_SIZE / 2)
        
        pygame.draw.circle(surface, AGENT_COLOR, 
                          (int(agent_screen_pos[0]), int(agent_screen_pos[1])), 
                          agent_radius)
        pygame.draw.circle(surface, TARGET_COLOR, 
                          (int(target_screen_pos[0]), int(target_screen_pos[1])), 
                          target_radius)
        
        # Convert the pygame surface to a numpy array
        image_array = pygame.surfarray.array3d(surface)
        
        # Return the image array
        return image_array

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
            self.agent_circle = None
            self.target_circle = None