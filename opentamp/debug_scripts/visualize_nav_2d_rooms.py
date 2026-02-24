#!/usr/bin/env python3
"""
Visualize Nav2DRoomsEnv (2D navigation with rooms and doors).

Modes:
- Random: roll out with random actions, save GIF
- Path: compute path from start to target, animate robot traveling through floorplan
"""

import os
import sys
import argparse
import heapq
import numpy as np

# Add project root for imports
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)

from opentamp.envs.nav_2d_rooms_env import Nav2DRoomsEnv


def _point_in_room(p, room, eps=1e-6):
    """Check if point p is inside room rect."""
    (x_lo, y_lo), (x_hi, y_hi) = room
    return x_lo - eps <= p[0] <= x_hi + eps and y_lo - eps <= p[1] <= y_hi + eps


def _point_in_some_room(p, rooms):
    return any(_point_in_room(p, r) for r in rooms)


def _point_to_segment_dist(p, a0, a1):
    p, a0, a1 = np.asarray(p), np.asarray(a0), np.asarray(a1)
    d = a1 - a0
    seg_len = np.dot(d, d) + 1e-12
    t = np.clip(np.dot(p - a0, d) / seg_len, 0, 1)
    closest = a0 + t * d
    return float(np.linalg.norm(p - closest))


def _clearance_at(p, walls):
    """Min distance from point p to any wall."""
    return min(_point_to_segment_dist(p, w0, w1) for (w0, w1) in walls) if walls else float("inf")


def compute_path(start, target, rooms, walls, low_bound, high_bound, robot_radius=0.15, grid_res=0.2, margin_override=None):
    """
    A* path from start to target through the floorplan.
    Returns list of (x, y) waypoints.
    margin_override: when set (e.g. for arm retracted), use this instead of robot_radius+0.02.
    """
    margin = margin_override if margin_override is not None else robot_radius + 0.02

    def walkable(p):
        if not _point_in_some_room(p, rooms):
            return False
        for (w0, w1) in walls:
            if _point_to_segment_dist(p, w0, w1) < margin:
                return False
        return True

    def to_grid(p):
        return (int(round((p[0] - low_bound[0]) / grid_res)),
                int(round((p[1] - low_bound[1]) / grid_res)))

    def from_grid(g):
        return (low_bound[0] + g[0] * grid_res, low_bound[1] + g[1] * grid_res)

    g_start = to_grid(start)
    g_target = to_grid(target)
    if not walkable(start):
        return [start, target]
    if not walkable(target):
        return [start, target]

    # A*
    open_set = [(0, g_start)]
    came_from = {}
    g_score = {g_start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == g_target:
            path = []
            while current in came_from:
                path.append(from_grid(current))
                current = came_from[current]
            path.append(from_grid(current))
            path.reverse()
            return path

        cx, cy = current
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            neighbor = (cx + dx, cy + dy)
            p = from_grid(neighbor)
            if not walkable(p):
                continue
            step = grid_res * (1.414 if dx != 0 and dy != 0 else 1.0)
            tentative = g_score.get(current, float("inf")) + step
            if tentative < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                h = np.linalg.norm(np.array(neighbor) - np.array(g_target)) * grid_res
                heapq.heappush(open_set, (tentative + h, neighbor))

    return [start, target]


def action_toward(env, target_xy, desired_arm=None, desired_elbow=None, suction=0.0):
    """Compute action to move toward target_xy. For manipulation, include arm and suction."""
    curr = env.get_state()[:2]
    delta = np.array(target_xy) - curr
    dist = np.linalg.norm(delta) + 1e-12
    step = env.movement_step_size
    move_mag = min(1.0, dist / step)
    dx = delta[0] / dist * move_mag
    dy = delta[1] / dist * move_mag
    if env.is_manipulation:
        d_arm, d_elbow = 0.0, 0.0
        if desired_arm is not None and desired_elbow is not None:
            da = (desired_arm - env._arm_angle + np.pi) % (2 * np.pi) - np.pi
            de = desired_elbow - env._elbow_angle
            d_arm = np.clip(da / 0.15, -1, 1)
            d_elbow = np.clip(de / 0.15, -1, 1)
        return np.array([dx, dy, d_arm, d_elbow, 0.0, suction], dtype=np.float32)
    return np.array([dx, dy], dtype=np.float32)


def interpolate_path(path, step_size=0.3):
    """Interpolate path with waypoints every step_size distance (agent step ~0.3)."""
    if len(path) < 2:
        return path
    out = [tuple(path[0])]
    dist_since_last = 0.0
    for i in range(len(path) - 1):
        a, b = np.array(path[i]), np.array(path[i + 1])
        seg_vec = b - a
        seg_len = np.linalg.norm(seg_vec) + 1e-12
        seg_dir = seg_vec / seg_len
        traveled = 0.0
        while traveled < seg_len:
            to_next_waypoint = step_size - dist_since_last
            step = min(to_next_waypoint, seg_len - traveled)
            pos = a + seg_dir * (traveled + step)
            traveled += step
            dist_since_last += step
            if dist_since_last >= step_size - 1e-9:
                out.append(tuple(pos))
                dist_since_last = 0.0
    out.append(tuple(path[-1]))
    return out


def save_gif(frames, filename, fps=15, figsize=None):
    """Save frames as a GIF animation."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter
    except ImportError:
        print("matplotlib required for GIF: pip install matplotlib")
        return False

    h, w = frames[0].shape[:2]
    if figsize is None:
        figsize = (w / 32, h / 32)
    fig, ax = plt.subplots(figsize=figsize)

    def update(frame_idx):
        ax.clear()
        ax.imshow(frames[frame_idx], vmin=0, vmax=255)
        ax.set_title(f"Step {frame_idx} / {len(frames)}")
        ax.axis("off")
        return [ax]

    ani = FuncAnimation(
        fig, update, frames=len(frames), interval=1000 / fps
    )
    ani.save(filename, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    print(f"Saved GIF: {filename}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Visualize random episode of Nav2DRoomsEnv"
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=400,
        help="Number of steps to roll out",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="nav_2d_rooms_rollout.gif",
        help="Output GIF filename",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Frames per second for GIF",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=1,
        help="Save every N frames (1=all, 2=every other, etc.)",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Display final frame with matplotlib",
    )
    parser.add_argument(
        "--procgen",
        type=int,
        default=None,
        metavar="N",
        help="Enable procedural map generation: sample 1..N rooms at each reset",
    )
    parser.add_argument(
        "--path",
        action="store_true",
        help="Compute path from start to target and animate traveling through floorplan",
    )
    parser.add_argument(
        "--path_step_size",
        type=float,
        default=0.3,
        help="Distance per step along path (for --path mode)",
    )
    parser.add_argument(
        "--num_gifs",
        type=int,
        default=1,
        help="Number of GIFs to generate (each with a new episode)",
    )
    parser.add_argument(
        "--unseen_targ",
        action="store_true",
        default=True,
        help="Unseen target mode: map shows prior (possible locations), target visible in ego only when close (default: True)",
    )
    parser.add_argument(
        "--no_unseen_targ",
        action="store_false",
        dest="unseen_targ",
        help="Disable unseen target mode (map shows actual target)",
    )
    parser.add_argument(
        "--is_manipulation",
        action="store_true",
        help="Manipulation mode: pick object, bring to target (arm + gripper)",
    )
    parser.add_argument(
        "--num_obstacles",
        type=int,
        default=0,
        metavar="N",
        help="Number of red obstacles (manipulation only): invisible on map, visible in ego, must grab to move",
    )
    args = parser.parse_args()

    env = Nav2DRoomsEnv(
        max_steps=args.num_steps + 1,
        procgen_map_maxnum=args.procgen,
        unseen_targ=args.unseen_targ,
        is_manipulation=args.is_manipulation,
        num_obstacles=args.num_obstacles,
        movement_step_size=args.path_step_size if args.path else 0.1,
    )

    outdir = os.path.dirname(os.path.abspath(__file__)) if not os.path.isabs(args.output) else os.path.dirname(args.output)
    base = os.path.splitext(os.path.basename(args.output))[0]
    if args.path:
        if args.unseen_targ:
            base = base.replace("rollout", "search").replace("path", "search") if "rollout" in base or "path" in base else base + "_search"
        else:
            base = base.replace("rollout", "path") if "rollout" in base else base + "_path"

    total_reward_sum = 0.0
    for gif_idx in range(args.num_gifs):
        seed = (args.seed + gif_idx) if args.seed is not None else None
        obs, info = env.reset(seed=seed)

        state = env.get_state()
        start = np.array(state[:2])
        if env.is_manipulation:
            object_pos = np.array(state[2:4])
            target = np.array(state[4:6])
        else:
            target = np.array(state[2:4])

        print(f"\n--- GIF {gif_idx + 1}/{args.num_gifs} ---")
        print(f"Nav2DRoomsEnv: {len(env.rooms)} rooms, {len(env.doors)} doors" +
              (f" (procgen max={args.procgen})" if args.procgen else "") +
              (" [manipulation]" if env.is_manipulation else "") +
              (f" {env.num_obstacles} obstacles" if env.num_obstacles else ""))
        print(f"Robot start: {start}")
        if env.is_manipulation:
            if args.unseen_targ and env.get_possible_locations():
                print(f"Object: possible locations {len(env.get_possible_locations())}")
            else:
                print(f"Object:  {object_pos}")
            print(f"Target (drop-off): {target}")
        elif args.unseen_targ and env.get_possible_locations():
            print(f"Possible locations: {len(env.get_possible_locations())} (target hidden)")
        else:
            print(f"Target:      {target}")

        frames_hires = []
        frames_lores = []

        if args.path:
            if env.is_manipulation:
                # Manipulation path via env.step(): go to object, grab, go to target, place
                obj_pos = np.array(env.get_state()[2:4])
                targ = np.array(env.get_state()[4:6])
                margin_retracted = env.robot_radius + 0.25
                path1 = compute_path(start, obj_pos, env.rooms, env.walls, env.low_bound, env.high_bound,
                                    margin_override=margin_retracted)
                path1 = interpolate_path(path1, step_size=args.path_step_size)
                for waypoint in path1:
                    wp = np.array(waypoint)
                    for _ in range(50):
                        curr = env.get_state()[:2]
                        if np.linalg.norm(curr - wp) < 0.15:
                            break
                        clearance = _clearance_at(curr, env.walls)
                        if clearance < 0.5 or np.linalg.norm(curr - obj_pos) > 0.6:
                            des_arm, des_elbow = np.pi, -np.pi / 2
                        else:
                            ik = env._solve_ik(obj_pos)
                            des_arm, des_elbow = (np.pi, -np.pi / 2) if ik is None else ik
                        act = action_toward(env, wp, des_arm, des_elbow, suction=0.0)
                        obs, r, term, trunc, info = env.step(act)
                        frames_hires.append(env.render(obs_res=False))
                        frames_lores.append(env.render(obs_res=True))
                        if term or trunc:
                            break
                for _ in range(10):
                    act = action_toward(env, obj_pos, *env._solve_ik(obj_pos) or (np.pi, -np.pi/2), suction=1.0)
                    obs, r, term, trunc, info = env.step(act)
                    frames_hires.append(env.render(obs_res=False))
                    frames_lores.append(env.render(obs_res=True))
                    if env._holding or term or trunc:
                        break
                arm_reach = env.arm_len_upper + env.arm_len_lower
                path2 = compute_path(env.get_state()[:2], targ, env.rooms, env.walls, env.low_bound, env.high_bound,
                                    margin_override=margin_retracted)
                path2 = interpolate_path(path2, step_size=args.path_step_size)
                for waypoint in path2:
                    wp = np.array(waypoint)
                    if np.linalg.norm(wp - targ) < arm_reach * 0.9:
                        break
                    for _ in range(50):
                        curr = env.get_state()[:2]
                        if np.linalg.norm(curr - wp) < 0.15:
                            break
                        clearance = _clearance_at(curr, env.walls)
                        if clearance < 0.5:
                            des_arm, des_elbow = np.pi, -np.pi / 2
                        else:
                            des_arm = np.arctan2(targ[1] - curr[1], targ[0] - curr[0])
                            des_elbow = 0.0
                        act = action_toward(env, wp, des_arm, des_elbow, suction=1.0)
                        obs, r, term, trunc, info = env.step(act)
                        frames_hires.append(env.render(obs_res=False))
                        frames_lores.append(env.render(obs_res=True))
                        if term or trunc:
                            break
                for _ in range(15):
                    ik = env._solve_ik(targ)
                    if ik is None:
                        break
                    act = action_toward(env, env.get_state()[:2], *ik, suction=1.0)
                    obs, r, term, trunc, info = env.step(act)
                    frames_hires.append(env.render(obs_res=False))
                    frames_lores.append(env.render(obs_res=True))
                    if np.linalg.norm(env._compute_gripper_pos() - targ) < 0.15 or term or trunc:
                        break
                for _ in range(5):
                    act = action_toward(env, env.get_state()[:2], suction=0.0)
                    obs, r, term, trunc, info = env.step(act)
                    frames_hires.append(env.render(obs_res=False))
                    frames_lores.append(env.render(obs_res=True))
                print(f"Manipulation path (via step): object -> target")
            elif args.unseen_targ and env.get_possible_locations():
                # Search path via env.step(): visit possible locations until target found
                possible = env.get_possible_locations()
                target = np.array(env.get_state()[2:])
                found_threshold = 2.0
                found = np.linalg.norm(target - start) < found_threshold
                cand_idx = 0
                for cand_idx, cand in enumerate(possible):
                    if found:
                        break
                    seg_path = compute_path(
                        env.get_state()[:2], np.array(cand),
                        env.rooms, env.walls,
                        env.low_bound, env.high_bound,
                    )
                    seg_path = interpolate_path(seg_path, step_size=args.path_step_size)
                    for waypoint in seg_path:
                        wp = np.array(waypoint)
                        for _ in range(50):
                            curr = env.get_state()[:2]
                            if np.linalg.norm(curr - wp) < 0.15:
                                break
                            act = action_toward(env, wp)
                            obs, r, term, trunc, info = env.step(act)
                            frames_hires.append(env.render(obs_res=False))
                            frames_lores.append(env.render(obs_res=True))
                            if np.linalg.norm(target - env.get_state()[:2]) < found_threshold or term or trunc:
                                found = True
                                break
                        if found:
                            break
                if found:
                    final_path = compute_path(
                        env.get_state()[:2], target,
                        env.rooms, env.walls,
                        env.low_bound, env.high_bound,
                    )
                    final_path = interpolate_path(final_path, step_size=args.path_step_size)
                    for waypoint in final_path:
                        wp = np.array(waypoint)
                        for _ in range(50):
                            curr = env.get_state()[:2]
                            if np.linalg.norm(curr - wp) < 0.15:
                                break
                            act = action_toward(env, wp)
                            obs, r, term, trunc, info = env.step(act)
                            frames_hires.append(env.render(obs_res=False))
                            frames_lores.append(env.render(obs_res=True))
                            if term or trunc:
                                break
                print(f"Search path (via step): visited up to cand {cand_idx + 1}/{len(possible)}, found={found}")
            else:
                # Direct A* path to target via env.step()
                path = compute_path(
                    start, target,
                    env.rooms, env.walls,
                    env.low_bound, env.high_bound,
                )
                path = interpolate_path(path, step_size=args.path_step_size)
                print(f"Path: {len(path)} waypoints (via step)")

                for waypoint in path:
                    wp = np.array(waypoint)
                    for _ in range(50):
                        curr = env.get_state()[:2]
                        if np.linalg.norm(curr - wp) < 0.15:
                            break
                        act = action_toward(env, wp)
                        obs, r, term, trunc, info = env.step(act)
                        frames_hires.append(env.render(obs_res=False))
                        frames_lores.append(env.render(obs_res=True))
                        if term or trunc:
                            break
        else:
            # Random rollout
            total_reward = 0.0
            step = 0
            info = {}
            print(f"Rolling out {args.num_steps} steps...")
            for step in range(args.num_steps):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward

                if step % args.save_every == 0:
                    frames_hires.append(env.render(obs_res=False))
                    frames_lores.append(env.render(obs_res=True))

                if terminated or truncated:
                    print(f"Episode ended at step {step + 1}")
                    break

            if step % args.save_every != 0:
                frames_hires.append(env.render(obs_res=False))
                frames_lores.append(env.render(obs_res=True))

            total_reward_sum += total_reward

        if args.path:
            print(f"Path animation: {len(frames_hires)} frames")
        else:
            print(f"Total reward: {total_reward:.2f}")
            print(f"Final distance: {info.get('distance', float('nan')):.3f}")
            print(f"Success: {info.get('is_success', False)}")
        print(f"Frames captured: {len(frames_hires)} (hires), {len(frames_lores)} (lores)")

        gif_base = f"{base}_{gif_idx}" if args.num_gifs > 1 else base
        outpath_hires = os.path.join(outdir, f"{gif_base}_hires.gif")
        outpath_lores = os.path.join(outdir, f"{gif_base}_lores.gif")

        ok_hires = save_gif(frames_hires, outpath_hires, fps=args.fps)
        ok_lores = save_gif(frames_lores, outpath_lores, fps=args.fps)
        if ok_hires:
            print(f"  Hi-res: {outpath_hires}")
        if ok_lores:
            print(f"  Lo-res: {outpath_lores}")

        if not (ok_hires or ok_lores) and frames_hires and frames_lores:
            # Fallback: save first and last frame as PNG
            try:
                import matplotlib.pyplot as plt
                fig, axes = plt.subplots(2, 2, figsize=(10, 10))
                axes[0, 0].imshow(frames_hires[0], vmin=0, vmax=255)
                axes[0, 0].set_title("Start (hi-res)")
                axes[0, 0].axis("off")
                axes[0, 1].imshow(frames_hires[-1], vmin=0, vmax=255)
                axes[0, 1].set_title("End (hi-res)")
                axes[0, 1].axis("off")
                axes[1, 0].imshow(frames_lores[0], vmin=0, vmax=255)
                axes[1, 0].set_title("Start (lo-res)")
                axes[1, 0].axis("off")
                axes[1, 1].imshow(frames_lores[-1], vmin=0, vmax=255)
                axes[1, 1].set_title("End (lo-res)")
                axes[1, 1].axis("off")
                png_path = os.path.join(outdir, f"{gif_base}.png")
                plt.savefig(png_path)
                plt.close()
                print(f"Saved PNG: {png_path}")
            except Exception as e:
                print(f"Could not save: {e}")

        if args.display and frames_hires and gif_idx == args.num_gifs - 1:
            try:
                import matplotlib.pyplot as plt
                fig, axes = plt.subplots(1, 2, figsize=(12, 6))
                axes[0].imshow(frames_hires[-1], vmin=0, vmax=255)
                axes[0].set_title("Final (hi-res)")
                axes[0].axis("off")
                axes[1].imshow(frames_lores[-1], vmin=0, vmax=255)
                axes[1].set_title("Final (lo-res / obs)")
                axes[1].axis("off")
                plt.show()
            except Exception as e:
                print(f"Display failed: {e}")

    return total_reward_sum if not args.path else 0.0


if __name__ == "__main__":
    main()
