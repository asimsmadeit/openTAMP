from opentamp.minimal_tamp.main import run_planner_from_files
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import pygame
import matplotlib.animation as animation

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
        self.agent_pos = np.array([0.0, 0.0])
        
        # Target is randomly placed in the grid
        self.target_pos = self.np_random.uniform(-0.8, 0.8, size=2)
        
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

def run_episode(env, max_steps=100):
    """Run a single episode with random actions and render each step."""
    observation, info = env.reset()
    
    frames = []
    
    for step in range(max_steps):
        # Take a random action
        action = env.action_space.sample()
        
        # Step the environment
        observation, reward, done, truncated, info = env.step(action)
        
        # Render
        image_array = env.render()
        
        # Capture frame for animation if needed
        frames.append(image_array)
        
        # Break if episode is done
        if done or truncated:
            break
    # Create a GIF from the frames
    if frames:
        from PIL import Image
        
        # Convert frames to uint8 if they're not already
        frames_uint8 = [frame.astype('uint8') if frame.dtype != 'uint8' else frame for frame in frames]
        
        # Convert numpy arrays to PIL Images
        pil_frames = [Image.fromarray(frame) for frame in frames_uint8]
        
        # Save as GIF with optimization disabled
        pil_frames[0].save(
            'episode_animation.gif',
            save_all=True,
            append_images=pil_frames[1:],
            optimize=False,
            duration=100,  # 10 fps = 100ms per frame
            loop=0
        )
    env.close()
    return frames
    
def get_action_from_plan_at_t(plan, t):
    action = plan.params['rob'].pose[:,t+1] - plan.params['rob'].pose[:,t]
    return action

def rollout_action(plan, env, ts, init_observation):
    frames = []
    samples = []
    observation = init_observation
    for t in range(ts[0], ts[1]):
        action = get_action_from_plan_at_t(plan, t)
        new_observation, reward, done, truncated, info = env.step(action)
        frame = env.render()
        frames.append(frame)
        samples.append((observation, action))
        observation = new_observation
    return samples, frames, observation

def execution_monitor(env, samples):
    return True

def rollout_plan(plan, env):
    init_obs = env.reset()
    frames = []
    for a in plan.actions:
        ts = a.active_timesteps
        samples, frames, init_obs = rollout_action(plan, env, ts, init_observation = init_obs)
        if not execution_monitor(env, samples):
            break
        frames.extend(frames)
    
    if frames:
        from PIL import Image
        
        # Convert frames to uint8 if they're not already
        frames_uint8 = [frame.astype('uint8') if frame.dtype != 'uint8' else frame for frame in frames]
        
        # Convert numpy arrays to PIL Images
        pil_frames = [Image.fromarray(frame) for frame in frames_uint8]
        
        # Save as GIF with optimization disabled
        pil_frames[0].save(
            'episode_animation.gif',
            save_all=True,
            append_images=pil_frames[1:],
            optimize=False,
            duration=100,  # 10 fps = 100ms per frame
            loop=1,
            disposal=2
        )

if __name__ == "__main__":
    domain_file = "minimal_tamp/sample_domain/sample_meta.json"
    acts_file = "minimal_tamp/sample_domain/sample_acts.json"
    problem_file = "minimal_tamp/sample_domain/sample_prob.json"
    plan = run_planner_from_files(domain_file, acts_file, problem_file)

    env = GridEnv() # TODO generate in a config? idk
    rollout_plan(plan, env)
