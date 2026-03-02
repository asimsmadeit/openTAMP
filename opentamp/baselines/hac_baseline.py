"""
HAC baseline for Nav2D goal-conditioned navigation.
Uses Nav2DGoalEnvHACAdapter with Nav2DRoomsEnv8RoomProcUnseen.

Outputs:
  - Models saved to: {save_dir}/{trial_name}/preTrained/
  - Log CSV: {save_dir}/{trial_name}/log.csv (episode, reward)
  - TensorBoard: {save_dir}/{trial_name}/tensorboard_logs/

Run:
  python -m opentamp.baselines.hac_baseline --trial_name hac_nav2d_1 --max_episodes 500
"""

import os
import sys

# Headless before any env imports
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("XDG_RUNTIME_DIR", "/tmp")
if "DISPLAY" not in os.environ:
    os.environ["DISPLAY"] = ""

# Add HAC repo to path
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_HAC_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "..", "Hierarchical-Actor-Critic-HAC-PyTorch")
sys.path.insert(0, os.path.abspath(_HAC_DIR))

import argparse
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from opentamp.envs.nav_2d_goal_env import make_hac_nav2d_env


def train(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Env
    env = make_hac_nav2d_env(max_steps=args.max_steps)
    state_dim = 2
    action_dim = 2

    # Action: [-1, 1] for dx, dy
    action_bounds = 1.0
    action_offset = np.array([0.0, 0.0])
    action_offset_t = torch.FloatTensor(action_offset.reshape(1, -1)).to(device)
    action_clip_low = np.array([-1.0, -1.0])
    action_clip_high = np.array([1.0, 1.0])

    # State/subgoal bounds (generous for procedural maps)
    state_bounds_np = np.array([100.0, 100.0])
    state_bounds = torch.FloatTensor(state_bounds_np.reshape(1, -1)).to(device)
    state_offset = np.array([0.0, 0.0])
    state_offset_t = torch.FloatTensor(state_offset.reshape(1, -1)).to(device)
    state_clip_low = np.array([-100.0, -100.0])
    state_clip_high = np.array([100.0, 100.0])

    threshold = np.array([args.success_threshold, args.success_threshold])

    # HAC agent
    from HAC import HAC

    agent = HAC(
        args.k_level,
        args.H,
        state_dim,
        action_dim,
        render=False,
        threshold=threshold,
        action_bounds=action_bounds,
        action_offset=action_offset_t,
        state_bounds=state_bounds,
        state_offset=state_offset_t,
        lr=args.lr,
    )
    agent.set_parameters(
        args.lamda,
        args.gamma,
        action_clip_low,
        action_clip_high,
        state_clip_low,
        state_clip_high,
        np.array([args.exploration_action_noise] * 2),
        np.array([args.exploration_state_noise] * 2),
    )

    # Output dirs
    out_dir = os.path.join(args.save_dir, args.trial_name)
    preTrained_dir = os.path.join(out_dir, "preTrained")
    log_path = os.path.join(out_dir, "log.csv")
    tb_dir = os.path.join(out_dir, "tensorboard_logs")
    os.makedirs(preTrained_dir, exist_ok=True)
    writer = SummaryWriter(tb_dir)

    # Seed
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    # Log file
    with open(log_path, "w") as f:
        f.write("episode,reward,timesteps,success\n")

    print(f"HAC training: {args.trial_name}")
    print(f"  save_dir={out_dir}")
    print(f"  log={log_path}")
    print(f"  tensorboard={tb_dir}")

    for i_episode in range(1, args.max_episodes + 1):
        agent.reward = 0
        agent.timestep = 0

        state, info = env.reset(seed=args.seed)
        goal = env.current_goal

        last_state, done = agent.run_HAC(env, args.k_level - 1, state, goal, False)
        success = agent.check_goal(last_state, goal, threshold)

        agent.update(args.n_iter, args.batch_size)

        with open(log_path, "a") as f:
            f.write(f"{i_episode},{agent.reward},{agent.timestep},{int(success)}\n")

        writer.add_scalar("train/reward", agent.reward, i_episode)
        writer.add_scalar("train/timesteps", agent.timestep, i_episode)
        writer.add_scalar("train/success", int(success), i_episode)

        if success:
            print(f"Episode {i_episode}: Solved!")
            agent.save(preTrained_dir, args.trial_name + "_solved")

        if i_episode % args.save_episode == 0:
            agent.save(preTrained_dir, args.trial_name)

        if i_episode % 10 == 0 or i_episode == 1:
            print(f"Episode {i_episode}\t Reward: {agent.reward:.2f}\t Steps: {agent.timestep}\t Success: {success}")

    writer.close()
    print(f"Training done. Models in {preTrained_dir}")


def main():
    parser = argparse.ArgumentParser(description="HAC baseline for Nav2D")
    parser.add_argument("--trial_name", type=str, default="hac_nav2d")
    parser.add_argument("--save_dir", type=str, default="saved_baselines")
    parser.add_argument("--max_episodes", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--k_level", type=int, default=2)
    parser.add_argument("--H", type=int, default=20)
    parser.add_argument("--success_threshold", type=float, default=0.3)
    parser.add_argument("--lamda", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--n_iter", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--exploration_action_noise", type=float, default=0.1)
    parser.add_argument("--exploration_state_noise", type=float, default=2.0)
    parser.add_argument("--save_episode", type=int, default=50)

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
