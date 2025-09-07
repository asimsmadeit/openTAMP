import opentamp
import subprocess
import random
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import io
import cv2
import matplotlib.pyplot as plt
import torch
from shapely.geometry import LineString, Point, Polygon
import pygame

from matplotlib.patches import Wedge
from collections import OrderedDict

MOV_INCR = 1
NUM_OBSTACLES = 1
ACTION_SCALE = 10
IS_EGOCENTRIC = True
IS_TWOIM = False
OPEN_WORLD = True
OBS_DIM = 2 * 3 * 64 * 64 if IS_TWOIM else 3 * 64 * 64


class FloorplanEnvNineRoom(gym.Env):
    def __init__(self, use_waypoint_reward: bool = False):
        # World is 24x24 split into 3x3 rooms (8x8 each)
        self.world_size = 24.0
        self.split_coords = [8.0, 16.0]  # internal walls at x/y=8,16
        self.door_centers = [4.0, 12.0, 20.0]  # door centers per wall
        self.door_half_height = 1.0
        self.door_margin = 0.25

        self.walls = self._build_walls()
        self.locations = []
        self.obstacles = []
        self.position = np.array([0.0, 0.0])
        self.target = np.array([0.0, 0.0])
        self.midpoint = np.array([0.0, 0.0])
        self.target_offset = np.array([0.0, 0.0])
        self.obstacle = np.array([0.0, 0.0])

        self.action_space = spaces.Box(low=np.array([-ACTION_SCALE, -ACTION_SCALE]),
                                       high=np.array([ACTION_SCALE, ACTION_SCALE]),
                                       shape=(2,), dtype='float32')
        self.observation_space = spaces.Box(low=np.array([-10.0] * (OBS_DIM)),
                                            high=np.array([10.0] * (OBS_DIM)),
                                            shape=(OBS_DIM,), dtype='float32')

        self.curr_state = np.concatenate([self.position, np.array([0.0, 0.0]), self.target_offset + self.target])
        self.low_bound = np.array([0.0, 0.0])
        self.high_bound = np.array([self.world_size, self.world_size])
        self.past_obs = np.ones(OBS_DIM,) * -1.
        self.vel = 0.0
        self.constraint_viol = False
        self.render_mode = 'rgb_array'
        self.curr_angle = 0.0
        self.init_angle = 0.0
        self.door_loc = 0.0
        self.t = 0
        self.skolem_seq = []
        self.skolem_idx = None
        self.has_seen_midpoint = False
        pygame.init()

        self.use_waypoint_reward = bool(use_waypoint_reward)
        self.sample_path = []
        self.sample_path_tail = []
        self.active_waypoint_idx = 0
        self.view_radius = 2.0

    def _build_walls(self):
        walls = []
        W = self.world_size
        # Outer walls
        # No exterior walls; render only internal boundaries
        # Internal vertical walls at x=8 and x=16 with three door gaps (y in (3–5), (11–13), (19–21))
        keep_segments_y = [(0.0, 3.0), (5.0, 11.0), (13.0, 19.0), (21.0, self.world_size)]
        for xw in self.split_coords:
            for y0, y1 in keep_segments_y:
                walls.append((np.array([xw, y0]), np.array([xw, y1])))

        # Internal horizontal walls at y=8 and y=16 with three door gaps (x in (3–5), (11–13), (19–21))
        keep_segments_x = [(0.0, 3.0), (5.0, 11.0), (13.0, 19.0), (21.0, self.world_size)]
        for yw in self.split_coords:
            for x0, x1 in keep_segments_x:
                walls.append((np.array([x0, yw]), np.array([x1, yw])))

        return walls

    def compute_observation(self):
        if IS_TWOIM:
            render_output_fullroom = self.render(is_egocentric=False)
            render_output_egocentric = self.render(is_egocentric=True)
            if len(render_output_fullroom.shape) == 3:
                render_output_fullroom = render_output_fullroom.transpose(2, 0, 1).astype(np.float32).copy()
            else:
                render_output_fullroom = render_output_fullroom.astype(np.float32).copy()
            if len(render_output_egocentric.shape) == 3:
                render_output_egocentric = render_output_egocentric.transpose(2, 0, 1).astype(np.float32).copy()
            else:
                render_output_egocentric = render_output_egocentric.astype(np.float32).copy()
            return np.concatenate([render_output_fullroom.flatten(), render_output_egocentric.flatten()]) / 127.5 - 1.
        else:
            render_output = self.render()
            if len(render_output.shape) == 3:
                render_output = render_output.transpose(2, 0, 1).astype(np.float32).copy()
            else:
                render_output = render_output.astype(np.float32).copy()
            return render_output.flatten() / 127.5 - 1.

    def _room_bin(self, pos):
        # Map position to (ix, iy) in {0,1,2}x{0,1,2}
        ix = int(np.clip(pos[0] // 8.0, 0, 2))
        iy = int(np.clip(pos[1] // 8.0, 0, 2))
        return ix, iy

    def in_same_room(self, pos1, pos2):
        return self._room_bin(pos1) == self._room_bin(pos2)

    def in_clearance_region(self, pos1, pos2):
        # Clearance rectangles around each door (both vertical and horizontal)
        clear = []
        dh = self.door_half_height
        # Vertical walls at x=8,16 with y doors at 4,12,20
        for xw in self.split_coords:
            for yc in self.door_centers:
                clear.append(([xw - 1.0, yc - dh], [xw + 1.0, yc + dh]))
        # Horizontal walls at y=8,16 with x doors at 4,12,20
        for yw in self.split_coords:
            for xc in self.door_centers:
                clear.append(([xc - dh, yw - 1.0], [xc + dh, yw + 1.0]))

        for (min_xy, max_xy) in clear:
            min_x, min_y = min_xy
            max_x, max_y = max_xy
            pos1_in = (pos1[0] >= min_x and pos1[0] <= max_x and pos1[1] >= min_y and pos1[1] <= max_y)
            pos2_in = (pos2[0] >= min_x and pos2[0] <= max_x and pos2[1] >= min_y and pos2[1] <= max_y)
            if pos1_in and pos2_in:
                return True
        return False

    def is_in_view_from(self, viewpoint, pos):
        return (np.linalg.norm(viewpoint - pos) < self.view_radius)

    def is_in_view(self, pos):
        return self.is_in_view_from(self.position, pos)

    def _nearest_vertical_door_y(self, y):
        # Clamp y into the closest vertical door gap neighborhood
        best = None
        best_dist = 1e9
        for yc in self.door_centers:
            low = yc - self.door_half_height + self.door_margin
            high = yc + self.door_half_height - self.door_margin
            cand = max(low, min(high, float(y)))
            d = abs(y - yc)
            if d < best_dist:
                best_dist = d
                best = cand
        return float(best)

    def _nearest_horizontal_door_x(self, x):
        best = None
        best_dist = 1e9
        for xc in self.door_centers:
            low = xc - self.door_half_height + self.door_margin
            high = xc + self.door_half_height - self.door_margin
            cand = max(low, min(high, float(x)))
            d = abs(x - xc)
            if d < best_dist:
                best_dist = d
                best = cand
        return float(best)

    def door_crossing_point_vertical(self, from_point: np.ndarray, x_wall: float) -> np.ndarray:
        y = self._nearest_vertical_door_y(float(from_point[1]))
        return np.array([x_wall, y], dtype=float)

    def door_crossing_point_horizontal(self, from_point: np.ndarray, y_wall: float) -> np.ndarray:
        x = self._nearest_horizontal_door_x(float(from_point[0]))
        return np.array([x, y_wall], dtype=float)

    def compute_reward_1(self):
        rot_mat_inv = np.array([[np.cos(-self.curr_angle), -np.sin(-self.curr_angle)],
                                [np.sin(-self.curr_angle), np.cos(-self.curr_angle)]])
        rel_pos = self.target + self.target_offset - self.position

        if self.in_same_room(self.position, self.target + self.target_offset):
            dist_to_gripper = -np.linalg.norm((rot_mat_inv @ rel_pos) - np.array([0.5, 0.0]))
        else:
            # encourage moving toward center (12,12) if not in same room
            dist_to_gripper = -np.linalg.norm(self.position - np.array([self.world_size/2, self.world_size/2])) \
                              - np.linalg.norm(self.target + self.target_offset - np.array([self.world_size/2, self.world_size/2]))

        grip_bonus = 0.0
        if self.is_grasping() and not self.has_grasped:
            grip_bonus = 50.
            self.has_grasped = True
        return dist_to_gripper + grip_bonus

    def compute_reward_2(self):
        reward_1 = self.compute_reward_1()
        obs = self.compute_observation()
        if obs[-1] > -10.0:
            return reward_1 + 10.0
        else:
            return reward_1

    def get_gripper_endpoints(self, grip_incr=0.0):
        grip_len = 0.4
        grip_base_len = 0.2
        grip_base = np.array([grip_base_len, 0.])
        grip_top_close = np.array([grip_base_len, self.curr_state[3] + grip_incr])
        grip_bot_close = np.array([grip_base_len, -self.curr_state[3] + grip_incr])
        grip_top_far = np.array([grip_base_len + grip_len, self.curr_state[3] + grip_incr])
        grip_bot_far = np.array([grip_base_len + grip_len, -self.curr_state[3] + grip_incr])

        rot_mat = np.array([[np.cos(self.curr_angle), -np.sin(self.curr_angle)],
                            [np.sin(self.curr_angle), np.cos(self.curr_angle)]])
        grip_base = rot_mat @ grip_base
        grip_top_close = rot_mat @ grip_top_close
        grip_bot_close = rot_mat @ grip_bot_close
        grip_top_far = rot_mat @ grip_top_far
        grip_bot_far = rot_mat @ grip_bot_far

        return [grip_base, grip_top_close, grip_bot_close, grip_top_far, grip_bot_far]

    def collides_with_rob(self):
        circle1 = Point(self.position).buffer(7.5 * 5. / 232)
        circle2 = Point(self.target + self.target_offset).buffer(5 * 5. / 232)
        return bool(circle1.intersects(circle2))

    def collides_with_gripper(self):
        circle2 = Point(self.target + self.target_offset).buffer(5 * 5. / 232)
        grip_endpoints = self.get_gripper_endpoints()
        grip_lines = [LineString([self.position, self.position + grip_endpoints[0]]),
                      LineString([self.position + grip_endpoints[1], self.position + grip_endpoints[2]]),
                      LineString([self.position + grip_endpoints[1], self.position + grip_endpoints[3]]),
                      LineString([self.position + grip_endpoints[2], self.position + grip_endpoints[4]])]
        for line in grip_lines:
            if line.intersects(circle2):
                return True
        return False

    def is_grasping(self):
        grip_endpoints = self.get_gripper_endpoints()
        gripper_area = Polygon([self.position + grip_endpoints[i] for i in [1, 2, 4, 3]])
        inside_gripper = gripper_area.contains(Point(self.target + self.target_offset))
        return inside_gripper and self.curr_state[3] < 0.15

    def step(self, action):
        self.past_obs = self.compute_observation()
        xy_action = action / ACTION_SCALE

        small_incr = xy_action / MOV_INCR
        for _ in range(MOV_INCR):
            if self.wall_collides_after_action(small_incr, 0., 0.):
                break
            else:
                self.position += small_incr
                self.position = np.minimum(self.position, self.high_bound)
                self.position = np.maximum(self.position, self.low_bound)

        self.curr_state[:2] = self.position
        self.curr_state[2] = self.curr_angle
        self.curr_state[4:6] = self.target_offset + self.target
        self.curr_angle = self.curr_state[2]
        # Update seen particle mask (room-aware by 3x3 bins, within radius 2.0)
        if hasattr(self, 'seen_particle_mask') and self.seen_particle_mask is not None and hasattr(self, 'particles') and self.particles is not None and len(self.particles) > 0:
            ax = (self.particles[:, 0] // 8.0).astype(int)
            ay = (self.particles[:, 1] // 8.0).astype(int)
            rx = int(self.position[0] // 8.0)
            ry = int(self.position[1] // 8.0)
            same_room = (ax == rx) & (ay == ry)
            dists = np.linalg.norm(self.particles - self.position, axis=1)
            in_view = same_room & (dists < 2.0)
            self.seen_particle_mask = np.logical_or(self.seen_particle_mask, in_view)

        if np.linalg.norm(self.position - self.midpoint) < 0.3:
            self.has_seen_midpoint = True

        if np.linalg.norm(self.target - self.position) < self.closest_distance:
            self.closest_distance = np.linalg.norm(self.target - self.position)

        if np.linalg.norm(self.target - np.array([-10., -10.])) < 0.3:
            if self.seen_particle_mask.mean() >= 0.45:
                self.has_seen_target = True # have seen 95% of particles in room
        else:
            if np.linalg.norm(self.position - self.target) < 2.0 and self.in_same_room(self.position, self.target):
                self.has_seen_target = True

        reward = self.compute_reward_path_progression() if self.use_waypoint_reward else 0.0

        for i, loc in enumerate(self.explore_locations):
            if np.linalg.norm(self.position - loc, ord=np.inf) < 1.0 and not self.seen_explore_locations[i]:
                self.seen_explore_locations[i] = True

        observation = self.compute_observation()
        self.t += 1
        return np.concatenate([observation]), reward, self.t == 400, False, {'is_success': self.is_success(), 'grip_closest_distance': 0.5}

    def get_episode_metrics(self):
        return {'dist_to_target': np.linalg.norm(self.position - self.target),
                'has_seen_target': 1.0 if self.has_seen_target else 0.0,
                'min_dist': self.closest_distance}

    def get_step_metrics(self):
        return {'dist_to_target_step': np.linalg.norm(self.position - self.target),
                'has_seen_target_step': 1.0 if self.has_seen_target else 0.0,
                'min_dist': self.closest_distance}

    def compute_reward_coverage(self):
        reward = 0.
        if self.in_same_room(self.position, self.target) and np.linalg.norm(self.position - self.target) < 2.0:
            reward -= np.linalg.norm(self.position - self.target)
        else:
            reward -= 2.0

        explore_bonus = 10.0

        if self.in_same_room(self.position, self.target) and np.linalg.norm(self.position - self.target) < 2.0:
            if not self.has_seen_target:
                reward += explore_bonus * (len(self.explore_locations) - sum(self.seen_explore_locations))
                self.seen_explore_locations = [True for _ in range(len(self.explore_locations))]
            self.has_seen_target = True

        for i, loc in enumerate(self.explore_locations):
            if (self.in_same_room(self.position, loc) and np.linalg.norm(self.position - loc) < 1.0 and not self.seen_explore_locations[i]):
                reward += explore_bonus
                self.seen_explore_locations[i] = True

        return reward

    def compute_skolem_cost(self):
        if self.skolem_idx == len(self.skolem_seq):
            return 0.0
        curr_skolem = self.skolem_seq[self.skolem_idx]
        rel_skolem_pose = curr_skolem - self.position
        angle_diff = (np.arctan2(rel_skolem_pose[1], rel_skolem_pose[0]) - self.curr_angle) % (2 * np.pi)
        if np.linalg.norm(rel_skolem_pose) < 2.0 and (angle_diff < np.pi/8 or angle_diff > 15/8 * np.pi):
            self.skolem_idx += 1
        return max(-np.linalg.norm(curr_skolem - (self.position + np.array([np.cos(self.curr_angle), np.sin(self.curr_angle)]))), -2.0) - 2.0 * (len(self.skolem_seq) - self.skolem_idx)

    def compute_skolem_seq(self):
        # Optional: define waypoints per room; keeping simple for parity
        pass

    def build_particle_waypoint_path(self):
        if not hasattr(self, 'particles') or self.particles is None or len(self.particles) == 0:
            self.sample_path = [self.target.copy()]
            self.sample_path_tail = [0.0]
            self.active_waypoint_idx = 0
            return

        num_particles = self.particles.shape[0]
        if num_particles > 10000:
            sample_indices = np.random.choice(num_particles, size=100, replace=False)
            particles_subset = self.particles[sample_indices]
        else:
            particles_subset = self.particles

        # Filter out sentinel particles (open world placeholders)
        particles_subset = particles_subset[np.linalg.norm(particles_subset - np.array([-10., -10.]), axis=1) >= 0.3]

        viewpoint = self.position.copy()
        num_subset_particles = particles_subset.shape[0]
        seen_mask = np.zeros((num_subset_particles,), dtype=bool)
        seen_mask |= np.linalg.norm(particles_subset - viewpoint, axis=1) < self.view_radius
        path = []
        # Continue until target is in view AND we have seen >=95% of non-sentinel particles
        while (not self.is_in_view_from(viewpoint, self.target)) and (seen_mask.mean() < 0.95):
            candidates_idx = np.where(~seen_mask)[0]
            if candidates_idx.size == 0:
                break
            candidates = particles_subset[candidates_idx]
            dists = np.linalg.norm(candidates - viewpoint, axis=1)
            next_rel_idx = int(np.argmin(dists))
            next_idx = int(candidates_idx[next_rel_idx])
            next_point = particles_subset[next_idx]
            if self.is_in_view_from(viewpoint, next_point):
                seen_mask[next_idx] = True
                continue
            path.append(next_point.copy())
            viewpoint = next_point.copy()
            seen_mask |= np.linalg.norm(particles_subset - viewpoint, axis=1) < self.view_radius
        # Append target if in view, else fallback to midpoint
        if self.is_in_view_from(viewpoint, self.target):
            path.append(self.target.copy())
        else:
            path.append(self.midpoint.copy())

        stitched = []
        prev_point = self.position.copy()
        for node in path:
            # Handle crossings with each vertical wall in order
            for xw in self.split_coords:
                crosses_vertical = (prev_point[0] < xw and node[0] > xw) or (prev_point[0] > xw and node[0] < xw)
                if crosses_vertical and (not self.in_clearance_region(prev_point, node)):
                    door_v = self.door_crossing_point_vertical(prev_point, xw)
                    stitched.append(door_v)
                    prev_point = door_v
            # Then horizontal walls in order
            for yw in self.split_coords:
                crosses_horizontal = (prev_point[1] < yw and node[1] > yw) or (prev_point[1] > yw and node[1] < yw)
                if crosses_horizontal and (not self.in_clearance_region(prev_point, node)):
                    door_h = self.door_crossing_point_horizontal(prev_point, yw)
                    stitched.append(door_h)
                    prev_point = door_h
            stitched.append(node.copy())
            prev_point = node.copy()
        self.sample_path = stitched

        self.sample_path_tail = [0.0 for _ in range(len(self.sample_path))]
        tail = 0.0
        for i in range(len(self.sample_path) - 2, -1, -1):
            tail += float(np.linalg.norm(self.sample_path[i+1] - self.sample_path[i]))
            self.sample_path_tail[i] = tail
        self.active_waypoint_idx = 0

    def compute_reward_path_progression(self):
        if self.sample_path is None or len(self.sample_path) == 0:
            return -float(np.linalg.norm(self.position - self.target))
        last_index = len(self.sample_path) - 1
        while self.active_waypoint_idx < last_index:
            curr_wp = self.sample_path[self.active_waypoint_idx]
            if self.is_in_view(curr_wp) and float(np.linalg.norm(self.position - curr_wp)) < 0.3:
                self.active_waypoint_idx += 1
            else:
                break
        idx = min(self.active_waypoint_idx, last_index)
        dist_to_next = float(np.linalg.norm(self.position - self.sample_path[idx]))
        tail_remaining = float(self.sample_path_tail[idx])
        return -(dist_to_next + tail_remaining)

    def reset(self, seed=None):
        self.t = 0
        # Define 3x3 rooms as [ [1+8i,1+8j], [7+8i,7+8j] ]
        rooms = []
        for i in range(3):
            for j in range(3):
                rooms.append(([1. + 8.*i, 1. + 8.*j], [7. + 8.*i, 7. + 8.*j]))

        robot_room_idx = np.random.randint(0, 9)
        robot_room_bounds = rooms[robot_room_idx]
        rand1 = np.random.uniform(robot_room_bounds[0], robot_room_bounds[1])

        # Sample 9 means (one per room index, randomized)
        means = []
        for _ in range(9):
            ridx = np.random.randint(0, 9)
            means.append(np.random.uniform(rooms[ridx][0], rooms[ridx][1]))
        means = np.array(means)

        # Sample particles from mixture, with optional OPEN_WORLD sentinel particles
        num_samples = 5000
        if OPEN_WORLD:
            prob_not_at_midpoint = 0.5
            loc_samples = int(num_samples * prob_not_at_midpoint)
            samps = []
            for _ in range(loc_samples):
                mode_idx = np.random.randint(0, len(means))
                sample = np.random.normal(means[mode_idx], 0.25, size=(2,))
                samps.append(sample)
            for _ in range(num_samples - loc_samples):
                samps.append(np.array([-10., -10.]))
            samps = np.array(samps)
        else:
            loc_samples = num_samples
            samps = []
            for _ in range(loc_samples):
                mode_idx = np.random.randint(0, len(means))
                sample = np.random.normal(means[mode_idx], 0.25, size=(2,))
                samps.append(sample)
            samps = np.array(samps)

        rand2 = samps[np.random.randint(0, samps.shape[0])]
        rand_mid = np.random.rand(2,)
        rand_mid[0] = rand_mid[0] * self.world_size
        rand_mid[1] = rand_mid[1] * self.world_size

        self.max_violation = 0.0
        self.position = rand1
        self.target = rand2
        self.target_offset = np.array([0.0, 0.0])
        self.midpoint = rand_mid
        self.obstacle = np.random.rand(2,) * 5.0
        self.has_grasped = False
        rot_mat_inv = np.array([[np.cos(-self.curr_angle), -np.sin(-self.curr_angle)],
                                [np.sin(-self.curr_angle), np.cos(-self.curr_angle)]])
        rel_pos = self.target + self.target_offset - self.position
        self.grip_closest_distance = np.linalg.norm(rot_mat_inv @ rel_pos - np.array([0.5, 0.0]))
        self.past_obs = np.ones(OBS_DIM,) * -1.
        self.vel = 0.0
        while np.linalg.norm(self.target - self.obstacle) < 1.0 or np.linalg.norm(self.position - self.obstacle) < 1.0:
            self.obstacle = np.random.rand(2,) * 5.0

        self.explore_locations = []
        # Reuse a simple 4x4 grid for exploration markers in the lower-left room for parity
        for i in range(4):
            for j in range(4):
                self.explore_locations.append(np.array([i, j]) * 2.0 + np.array([1., 1.]))

        self.seen_explore_locations = [False for _ in range(len(self.explore_locations))]
        self.has_seen_target = False

        self.curr_angle = 0.0
        self.init_angle = 0.0
        self.curr_state[:2] = self.position
        self.curr_state[2] = self.curr_angle
        self.curr_state[3] = 0.2
        self.curr_state[4:6] = self.target_offset + self.target
        self.constraint_viol = False
        self.closest_distance = np.linalg.norm(self.target - self.position)
        self.has_seen_midpoint = False

        self.particles = samps
        self.num_particles = int(self.particles.shape[0])
        self.seen_particle_mask = np.zeros(self.num_particles, dtype=bool)
        self.build_particle_waypoint_path()
        return np.concatenate([self.compute_observation()]), {}

    def get_pixel_position(self, pos, sq_height, edge_width, is_egocentric=False):
        if is_egocentric:
            return (int((pos[0] - self.position[0] + 6.) * (sq_height - 2 * edge_width) / 12 + edge_width),
                    int((pos[1] - self.position[1] + 6.) * (sq_height - 2 * edge_width) / 12 + edge_width))
        else:
            return (int(pos[0] * (sq_height - 2 * edge_width) / self.world_size + edge_width),
                    int(pos[1] * (sq_height - 2 * edge_width) / self.world_size + edge_width))

    def render(self, mode='rgb', is_egocentric=True):
        sq_height = 64.
        width, height = sq_height, sq_height
        screen = pygame.Surface((sq_height, sq_height))
        edge_width = 2.

        black = (0, 0, 0)
        white = (255, 255, 255)
        red = (255, 0, 0)
        green = (0, 255, 0)
        blue = (0, 0, 255)
        orange = (255, 165, 0)
        yellow_translucent = (255, 255, 0, 0.5 * 256)

        screen.fill(white)
        circle_radius = 4.0
        pixel_obstacle = tuple(self.get_pixel_position(self.obstacle, sq_height, edge_width, is_egocentric))
        pixel_target = tuple(self.get_pixel_position(self.target + self.target_offset, sq_height, edge_width, is_egocentric))
        pixel_position = tuple(self.get_pixel_position(self.position, sq_height, edge_width, is_egocentric))
        pixel_midpoint = tuple(self.get_pixel_position(self.midpoint, sq_height, edge_width, is_egocentric))
        circle_positions = {
            "red": pixel_obstacle,
            "green": pixel_target,
            "blue": pixel_position,
            "orange": pixel_midpoint
        }

        for wall in self.walls:
            interior = sq_height - 2 * edge_width
            if is_egocentric:
                pygame.draw.line(screen, black,
                                 tuple((wall[0] - self.position + np.array([6., 6.])) * interior / 12 + edge_width),
                                 tuple((wall[1] - self.position + np.array([6., 6.])) * interior / 12 + edge_width), 2)
            else:
                pygame.draw.line(screen, black,
                                 tuple((wall[0]) * interior / self.world_size + edge_width),
                                 tuple((wall[1]) * interior / self.world_size + edge_width), 2)

        

        particle_surface = pygame.Surface((width, height), pygame.SRCALPHA)

        pixel_particles = []
        for i in range(min(1000, len(self.particles))):
            particle_pos = self.particles[i]
            if OPEN_WORLD and np.linalg.norm(particle_pos - np.array([-10., -10.])) <= 0.3:
                continue
            pixel_particle = tuple(self.get_pixel_position(particle_pos, sq_height, edge_width, is_egocentric))
            if self.in_same_room(self.position, particle_pos) or not is_egocentric:
                pygame.draw.circle(particle_surface, red, pixel_particle, int(circle_radius))
            pixel_particles.append(pixel_particle)
        if len(pixel_particles) > 0:
            pixel_particles = np.stack(pixel_particles)

        screen.blit(particle_surface, (0, 0))

        cone_surface = pygame.Surface((width, height), pygame.SRCALPHA)
        arc_center = circle_positions["blue"]
        if is_egocentric:
            circle_r = 2 * ((sq_height - 2 * edge_width) / 12)
        else:
            circle_r = 2 * ((sq_height - 2 * edge_width) / self.world_size)
        pygame.draw.circle(cone_surface, yellow_translucent, arc_center, int(circle_r))
        circle_radius = 3.0
        if (np.linalg.norm(self.position - self.target) < 2.0 and is_egocentric) and self.in_same_room(self.position, self.target):
            pygame.draw.circle(screen, green, circle_positions["green"], circle_radius)
        pygame.draw.circle(screen, blue, circle_positions["blue"], circle_radius)
        if OPEN_WORLD and (not is_egocentric or self.in_same_room(self.position, self.midpoint)):
            pygame.draw.circle(screen, orange, circle_positions["orange"], circle_radius)
        screen.blit(cone_surface, (0, 0))

        image_data = pygame.surfarray.array3d(screen)
        image_data = np.transpose(image_data, (1, 0, 2))
        return image_data

    def compute_stats_dict(self):
        return {'dist_to_targ': np.linalg.norm(self.target - self.position),
                'min_dist': self.closest_distance,
                'max_constraint_violation': self.max_violation}

    def wall_collides_after_action(self, incr, ang_incr, grip_incr):
        # If staying in same room or within door clearance, skip collision checks
        if self.in_same_room(self.position, self.position + incr):
            return False
        if self.in_clearance_region(self.position, self.position + incr):
            return False
        return True

    def reset_to_state(self, state):
        self.t = 0
        num_particles = 5000
        num_explore = 16
        base_len = 6
        particles_flat_len = num_particles * 2
        mask_len = num_particles

        self.position = state[:2]
        self.target = state[2:4]
        self.midpoint = state[4:6]
        self.past_obs = np.ones(OBS_DIM,) * -1.
        self.curr_state[:2] = self.position
        self.curr_state[3] = state[3]

        explore_start = base_len
        explore_end = explore_start + num_explore
        self.seen_explore_locations = state[explore_start:explore_end].astype(bool)

        self.particles = state[-particles_flat_len:].reshape(num_particles, 2)

        total_len = len(state)
        if total_len >= base_len + num_explore + mask_len + particles_flat_len:
            mask_start = explore_end
            mask_end = mask_start + mask_len
            self.seen_particle_mask = state[mask_start:mask_end].astype(bool)
        else:
            self.seen_particle_mask = np.zeros(num_particles, dtype=bool)

        self.num_particles = int(self.particles.shape[0])

        self.constraint_viol = False
        self.target_offset = state[2:4] - self.target
        self.curr_angle = state[2]
        self.max_violation = 0.0
        self.vel = 0.0
        self.closest_distance = np.linalg.norm(self.target - self.position)
        rot_mat = np.array([[np.cos(-self.curr_angle), -np.sin(-self.curr_angle)],
                            [np.sin(-self.curr_angle), np.cos(-self.curr_angle)]])
        self.has_seen_midpoint = False

        self.explore_locations = []
        for i in range(4):
            for j in range(4):
                self.explore_locations.append(np.array([i, j]) * 2.0 + np.array([1., 1.]))

        self.build_particle_waypoint_path()
        observation = self.compute_observation()
        return np.concatenate([observation])

    def get_state(self):
        seen_mask_as_float = self.seen_particle_mask.astype(float) if hasattr(self, 'seen_particle_mask') and self.seen_particle_mask is not None else np.zeros(self.particles.shape[0], dtype=float)
        return np.concatenate([self.position, self.target, self.midpoint,
                               np.array([1.0 if self.seen_explore_locations[i] else 0.0 for i in range(len(self.explore_locations))]),
                               seen_mask_as_float,
                               self.particles.flatten()])

    def is_success(self):
        return bool(np.linalg.norm(self.position - self.target) < 0.3 or ((np.linalg.norm(self.target - np.array([-10., -10.])) < 0.3 and self.seen_particle_mask.mean() >= 0.45)) and np.linalg.norm(self.position - self.midpoint) < 0.3)


class FloorplanEnvNineRoomRandomizeFloorplan(FloorplanEnvNineRoom):
    def __init__(self, use_waypoint_reward: bool = False):
        super().__init__(use_waypoint_reward=use_waypoint_reward)
        # active_mask: 3x3 boolean of active rooms (contiguous subset)
        self.active_mask = np.zeros((3, 3), dtype=bool)
        # Track open doors between adjacent active rooms
        self.open_vertical_doors = []   # list of (x_wall, y_center)
        self.open_horizontal_doors = [] # list of (x_center, y_wall)
        self.reset_floorplan()

    def reset_floorplan(self):
        # Sample a random contiguous subset size between 3 and 9
        k = np.random.randint(3, 10)
        # BFS grow from a random start cell
        start = (np.random.randint(0, 3), np.random.randint(0, 3))
        active = set([start])
        frontier = [start]
        while len(active) < k and frontier:
            cx, cy = frontier[np.random.randint(0, len(frontier))]
            neighbors = []
            if cx > 0: neighbors.append((cx - 1, cy))
            if cx < 2: neighbors.append((cx + 1, cy))
            if cy > 0: neighbors.append((cx, cy - 1))
            if cy < 2: neighbors.append((cx, cy + 1))
            np.random.shuffle(neighbors)
            added = False
            for nx, ny in neighbors:
                if (nx, ny) not in active:
                    active.add((nx, ny))
                    frontier.append((nx, ny))
                    added = True
                    break
            if not added:
                # dead end; pop
                frontier.remove((cx, cy))
        self.active_mask[:, :] = False
        self.active_rooms = []
        for (cx, cy) in active:
            self.active_mask[cy, cx] = True
            self.active_rooms.append(cy * 3 + cx + 1)
        # Rebuild walls with doors only between adjacent active rooms
        self.walls = self._build_walls_from_active()

    def _room_bounds(self, cx, cy):
        # Bounds as in reset: [1+8i, 7+8i] x [1+8j, 7+8j]
        low = np.array([1.0 + 8.0 * cx, 1.0 + 8.0 * cy])
        high = np.array([7.0 + 8.0 * cx, 7.0 + 8.0 * cy])
        return low, high

    def _build_walls_from_active(self):
        # reset tracked open doors
        self.open_vertical_doors = []
        self.open_horizontal_doors = []
        walls = []
        W = self.world_size
        # No exterior walls; render only internal boundaries
        # Vertical walls at x=8 and x=16, draw only between pairs of active rooms
        x_walls = [8.0, 16.0]
        door_gaps_y = [(3.0, 5.0), (11.0, 13.0), (19.0, 21.0)]
        row_bounds = [(0.0, 8.0), (8.0, 16.0), (16.0, W)]
        for xi, xw in enumerate(x_walls):
            # xi=0 separates cx=0 and cx=1, xi=1 separates cx=1 and cx=2
            for row in range(3):
                left_active = self.active_mask[row, xi]
                right_active = self.active_mask[row, xi + 1]
                yg0, yg1 = door_gaps_y[row]
                y_start, y_end = row_bounds[row]
                if left_active and right_active:
                    # Track open door center and draw wall segments above/below the door gap within this row only
                    y_center = 0.5 * (yg0 + yg1)
                    self.open_vertical_doors.append((xw, y_center))
                    walls.append((np.array([xw, y_start]), np.array([xw, yg0])))
                    walls.append((np.array([xw, yg1]), np.array([xw, y_end])))
                else:
                    # Boundary between active and inactive rooms should be a solid wall across the row band
                    if left_active or right_active:
                        walls.append((np.array([xw, y_start]), np.array([xw, y_end])))
        # Horizontal walls at y=8 and y=16, draw only between pairs of active rooms
        y_walls = [8.0, 16.0]
        door_gaps_x = [(3.0, 5.0), (11.0, 13.0), (19.0, 21.0)]
        col_bounds = [(0.0, 8.0), (8.0, 16.0), (16.0, W)]
        for yi, yw in enumerate(y_walls):
            # yi=0 separates cy=0 and cy=1, yi=1 separates cy=1 and cy=2
            for col in range(3):
                top_active = self.active_mask[yi, col]
                bot_active = self.active_mask[yi + 1, col]
                xg0, xg1 = door_gaps_x[col]
                x_start, x_end = col_bounds[col]
                if top_active and bot_active:
                    x_center = 0.5 * (xg0 + xg1)
                    self.open_horizontal_doors.append((x_center, yw))
                    walls.append((np.array([x_start, yw]), np.array([xg0, yw])))
                    walls.append((np.array([xg1, yw]), np.array([x_end, yw])))
                else:
                    # Boundary between active and inactive rooms should be a solid wall across the column band
                    if top_active or bot_active:
                        walls.append((np.array([x_start, yw]), np.array([x_end, yw])))
        # Add outer boundary walls for active rooms at the world edge
        # Vertical outer edges at x=0 and x=W for rows 0..2
        for row in range(3):
            y_start, y_end = row_bounds[row]
            # Left world edge (x=0) if leftmost cell in row is active
            if self.active_mask[row, 0]:
                walls.append((np.array([0.0, y_start]), np.array([0.0, y_end])))
            # Right world edge (x=W) if rightmost cell in row is active
            if self.active_mask[row, 2]:
                walls.append((np.array([W, y_start]), np.array([W, y_end])))
        # Horizontal outer edges at y=0 and y=W for cols 0..2
        for col in range(3):
            x_start, x_end = col_bounds[col]
            # Bottom world edge (y=0) if bottom cell in col is active
            if self.active_mask[0, col]:
                walls.append((np.array([x_start, 0.0]), np.array([x_end, 0.0])))
            # Top world edge (y=W) if top cell in col is active
            if self.active_mask[2, col]:
                walls.append((np.array([x_start, W]), np.array([x_end, W])))
        return walls

    def _cell_of_pos(self, pos):
        ix = int(np.clip(pos[0] // 8.0, 0, 2))
        iy = int(np.clip(pos[1] // 8.0, 0, 2))
        return ix, iy

    def _door_center_between(self, a, b):
        (ax, ay), (bx, by) = a, b
        if ax == bx and abs(ay - by) == 1:
            # Vertical adjacency across y-wall at y=8 or 16
            y_wall = 8.0 if min(ay, by) == 0 else 16.0
            x_center = [4.0, 12.0, 20.0][ax]
            return np.array([x_center, y_wall])
        if ay == by and abs(ax - bx) == 1:
            # Horizontal adjacency across x-wall at x=8 or 16
            x_wall = 8.0 if min(ax, bx) == 0 else 16.0
            y_center = [4.0, 12.0, 20.0][ay]
            return np.array([x_wall, y_center])
        return None

    def _bfs_cells(self, start_cell, goal_cell):
        from collections import deque
        sx, sy = start_cell
        gx, gy = goal_cell
        if not self.active_mask[sy, sx] or not self.active_mask[gy, gx]:
            return []
        q = deque([(sx, sy)])
        prev = { (sx, sy): None }
        while q:
            cx, cy = q.popleft()
            if (cx, cy) == (gx, gy):
                break
            for nx, ny in [(cx-1, cy), (cx+1, cy), (cx, cy-1), (cx, cy+1)]:
                if 0 <= nx < 3 and 0 <= ny < 3 and self.active_mask[ny, nx]:
                    if (nx, ny) not in prev:
                        prev[(nx, ny)] = (cx, cy)
                        q.append((nx, ny))
        if (gx, gy) not in prev:
            return []
        path = []
        cur = (gx, gy)
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return path

    def build_particle_waypoint_path(self):
        # Build BFS path over active rooms using door centers as waypoints,
        # then augment with particle-based waypoints (non-sentinel only) until
        # target is in view and >=95% of non-sentinel particles are seen.
        if not hasattr(self, 'particles') or self.particles is None:
            self.sample_path = [self.target.copy()]
            self.sample_path_tail = [0.0]
            self.active_waypoint_idx = 0
            return
        start_cell = self._cell_of_pos(self.position)
        goal_cell = self._cell_of_pos(self.target)
        cell_path = self._bfs_cells(start_cell, goal_cell)
        path = []
        prev_pos = self.position.copy()
        if cell_path:
            for i in range(len(cell_path) - 1):
                a = cell_path[i]
                b = cell_path[i + 1]
                door = self._door_center_between(a, b)
                if door is not None:
                    path.append(door.copy())
        # Particle-aware augmentation: filter out sentinel particles and continue exploring
        particles_subset = self.particles
        particles_subset = particles_subset[np.linalg.norm(particles_subset - np.array([-10., -10.]), axis=1) >= 0.3]
        viewpoint = prev_pos.copy()
        if particles_subset.shape[0] > 0:
            seen_mask = np.zeros((particles_subset.shape[0],), dtype=bool)
            seen_mask |= np.linalg.norm(particles_subset - viewpoint, axis=1) < self.view_radius
            while (not self.is_in_view_from(viewpoint, self.target)) and (seen_mask.mean() < 0.95):
                candidates_idx = np.where(~seen_mask)[0]
                if candidates_idx.size == 0:
                    break
                candidates = particles_subset[candidates_idx]
                dists = np.linalg.norm(candidates - viewpoint, axis=1)
                next_rel_idx = int(np.argmin(dists))
                next_idx = int(candidates_idx[next_rel_idx])
                next_point = particles_subset[next_idx]
                if self.is_in_view_from(viewpoint, next_point):
                    seen_mask[next_idx] = True
                    continue
                path.append(next_point.copy())
                viewpoint = next_point.copy()
                seen_mask |= np.linalg.norm(particles_subset - viewpoint, axis=1) < self.view_radius

        # Append final target or midpoint depending on visibility
        if self.is_in_view_from(viewpoint, self.target):
            path.append(self.target.copy())
        else:
            path.append(self.midpoint.copy())

        # Stitch path: sequence the doors and particle waypoints to final goal
        self.sample_path = path
        self.sample_path_tail = [0.0 for _ in range(len(self.sample_path))]
        tail = 0.0
        for i in range(len(self.sample_path) - 2, -1, -1):
            tail += float(np.linalg.norm(self.sample_path[i+1] - self.sample_path[i]))
            self.sample_path_tail[i] = tail
        self.active_waypoint_idx = 0

    def reset(self, seed=None):
        self.t = 0
        # Re-randomize floorplan
        self.reset_floorplan()
        # Collect active room bounds
        rooms = []
        for i in range(3):
            for j in range(3):
                if self.active_mask[j, i]:
                    rooms.append(self._room_bounds(i, j))
        # Fallback if something went wrong
        if not rooms:
            rooms = [self._room_bounds(1, 1)]
        # Random start and target from active rooms
        robot_room_bounds = rooms[np.random.randint(0, len(rooms))]
        rand1 = np.random.uniform(robot_room_bounds[0], robot_room_bounds[1])
        means = []
        for _ in range(min(9, len(rooms))):
            rb = rooms[np.random.randint(0, len(rooms))]
            means.append(np.random.uniform(rb[0], rb[1]))
        means = np.array(means)
        num_samples = 5000
        if OPEN_WORLD:
            prob_not_at_midpoint = 0.5
            loc_samples = int(num_samples * prob_not_at_midpoint)
            samps = []
            for _ in range(loc_samples):
                mode_idx = np.random.randint(0, len(means))
                sample = np.random.normal(means[mode_idx], 0.25, size=(2,))
                samps.append(sample)
            for _ in range(num_samples - loc_samples):
                samps.append(np.array([-10., -10.]))
            samps = np.array(samps)
        else:
            loc_samples = num_samples
            samps = []
            for _ in range(loc_samples):
                mode_idx = np.random.randint(0, len(means))
                sample = np.random.normal(means[mode_idx], 0.25, size=(2,))
                samps.append(sample)
            samps = np.array(samps)
        rand2 = samps[np.random.randint(0, samps.shape[0])]
        # Spawn midpoint in an actual room instead of anywhere on the map
        midpoint_room_bounds = rooms[np.random.randint(0, len(rooms))]
        rand_mid = np.random.uniform(midpoint_room_bounds[0], midpoint_room_bounds[1])

        self.max_violation = 0.0
        self.position = rand1
        self.target = rand2
        self.target_offset = np.array([0.0, 0.0])
        self.midpoint = rand_mid
        self.obstacle = np.random.rand(2,) * 5.0
        self.has_grasped = False
        rot_mat_inv = np.array([[np.cos(-self.curr_angle), -np.sin(-self.curr_angle)],
                                [np.sin(-self.curr_angle), np.cos(-self.curr_angle)]])
        rel_pos = self.target + self.target_offset - self.position
        self.grip_closest_distance = np.linalg.norm(rot_mat_inv @ rel_pos - np.array([0.5, 0.0]))
        self.past_obs = np.ones(OBS_DIM,) * -1.
        self.vel = 0.0
        while np.linalg.norm(self.target - self.obstacle) < 1.0 or np.linalg.norm(self.position - self.obstacle) < 1.0:
            self.obstacle = np.random.rand(2,) * 5.0

        self.explore_locations = []
        for i in range(4):
            for j in range(4):
                self.explore_locations.append(np.array([i, j]) * 2.0 + np.array([1., 1.]))

        self.seen_explore_locations = [False for _ in range(len(self.explore_locations))]
        self.has_seen_target = False

        self.curr_angle = 0.0
        self.init_angle = 0.0
        self.curr_state[:2] = self.position
        self.curr_state[2] = self.curr_angle
        self.curr_state[3] = 0.2
        self.curr_state[4:6] = self.target_offset + self.target
        self.constraint_viol = False
        self.closest_distance = np.linalg.norm(self.target - self.position)
        self.has_seen_midpoint = False

        self.particles = samps
        self.num_particles = int(self.particles.shape[0])
        self.seen_particle_mask = np.zeros(self.num_particles, dtype=bool)
        self.build_particle_waypoint_path()
        return np.concatenate([self.compute_observation()]), {}

    def in_clearance_region(self, pos1, pos2):
        # Only allow clearance through tracked open doors
        dh = self.door_half_height
        # Vertical open doors: rectangles around (x_wall, y_center)
        for (xw, yc) in self.open_vertical_doors:
            min_x, max_x = xw - 1.0, xw + 1.0
            min_y, max_y = yc - dh, yc + dh
            pos1_in = (pos1[0] >= min_x and pos1[0] <= max_x and pos1[1] >= min_y and pos1[1] <= max_y)
            pos2_in = (pos2[0] >= min_x and pos2[0] <= max_x and pos2[1] >= min_y and pos2[1] <= max_y)
            if pos1_in and pos2_in:
                return True
        # Horizontal open doors: rectangles around (x_center, y_wall)
        for (xc, yw) in self.open_horizontal_doors:
            min_x, max_x = xc - dh, xc + dh
            min_y, max_y = yw - 1.0, yw + 1.0
            pos1_in = (pos1[0] >= min_x and pos1[0] <= max_x and pos1[1] >= min_y and pos1[1] <= max_y)
            pos2_in = (pos2[0] >= min_x and pos2[0] <= max_x and pos2[1] >= min_y and pos2[1] <= max_y)
            if pos1_in and pos2_in:
                return True
        return False 