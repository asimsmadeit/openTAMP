import opentamp
import os
import subprocess
import random

# Headless: must be set before pygame.init() for compute nodes without display
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import io
import cv2
import torch
from shapely.geometry import LineString, Point, Polygon
import pygame
pygame.init()

from matplotlib.patches import Wedge

from collections import OrderedDict
try:
    import moderngl
    _HAS_MODERNGL = True
except Exception:
    moderngl = None
    _HAS_MODERNGL = False

MOV_INCR = 1
NUM_OBSTACLES = 1
ACTION_SCALE = 10
IS_TWOIM = True
OPEN_WORLD = True

ONLY_IN_ROOM = False
ONLY_OUT_OF_ROOM = False

OBS_DIM = 2 * 3 * 64 * 64 if IS_TWOIM else 3 * 64 * 64

class FloorplanEnvTworoom(gym.Env):
    def __init__(self, use_waypoint_reward: bool = False, render_backend: str = 'pygame', hide_position_in_fullview: bool = True):
        ## assemble the board, and initialize position of to the center of a random square
        # Outer walls (low and high bounds)
        self.walls = [
            # Bottom wall (y=4)
            (np.array([0.0, 0.0]), np.array([16.0, 0.0])),
            # Top wall (y=12)
            (np.array([0.0, 8.0]), np.array([16.0, 8.0])),
            # Left wall (x=0)
            (np.array([0.0, 0.0]), np.array([0.0, 8.0])),
            # Right wall (x=8)
            (np.array([16.0, 0.0]), np.array([16.0, 8.0])),
            # Door (x=8)
            (np.array([8.0, 0.0]), np.array([8.0, 3.0])),
            (np.array([8.0, 5.0]), np.array([8.0, 8.0])),
        ]
        self.locations = []
        self.obstacles = []
        self.position = np.array([0.0, 0.0])
        self.init_position = np.array(self.position, copy=True)
        self.target = np.array([0.0,0.0])
        self.midpoint = np.array([0.0,0.0])
        self.target_offset = np.array([0.0,0.0])
        self.obstacle = np.array([0.0,0.0])
        self.action_space = spaces.Box(low=np.array([-ACTION_SCALE,-ACTION_SCALE], dtype=np.float32), high=np.array([ACTION_SCALE,ACTION_SCALE], dtype=np.float32), shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=np.array([-10.0]*(OBS_DIM), dtype=np.float32), high=np.array([10.0]*(OBS_DIM), dtype=np.float32), shape=(OBS_DIM,), dtype=np.float32)
        self.curr_state = np.concatenate([self.position, np.array([0.0, 0.0]), self.target_offset+self.target])
        self.low_bound = np.array([0.0, 0.0])
        self.high_bound = np.array([16.0, 8.0])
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
        self.is_ever_success = False
        # waypoint reward toggle/state
        self.use_waypoint_reward = bool(use_waypoint_reward)
        self.sample_path = []
        self.sample_path_tail = []
        self.active_waypoint_idx = 0
        self.view_radius = 2.0
        self.has_seen_target = False
        # Preallocate reusable PyGame Surfaces for rendering
        self.sq_height = 64.
        self.edge_width = 2.
        self._screen = pygame.Surface((int(self.sq_height), int(self.sq_height)))
        self._particle_surface = pygame.Surface((int(self.sq_height), int(self.sq_height)), pygame.SRCALPHA)
        self._cone_surface = pygame.Surface((int(self.sq_height), int(self.sq_height)), pygame.SRCALPHA)
        # Translucent floor tiling overlay (drawn behind objects)
        self._tile_surface = pygame.Surface((int(self.sq_height), int(self.sq_height)), pygame.SRCALPHA)
        # Per-episode floor tiling config: split each room into NxN tiles.
        # (User request: use 2x2 tiles; e.g. [0,4]x[0,4], [4,8]x[0,4], etc.)
        self.floor_tiles_per_room = 2
        # Slightly higher opacity for easier tracking
        self.floor_tile_alpha = 110
        # Minimum L2 distance between any two tile RGB colors (per room)
        self.floor_tile_min_rgb_dist = 85.0
        # RGBA colors for each tile: [room(2), ty(N), tx(N), 4]
        self._floor_tile_rgba = None
        # World-space room bounds (x_lo, y_lo, x_hi, y_hi). Matches in_same_room() split at x=8.
        self._room_bounds = ((0.0, 0.0, 8.0, 8.0), (8.0, 0.0, 16.0, 8.0))
        # Rendering backend selection: 'pygame' (default) or 'opengl'
        self.render_backend = render_backend if render_backend in ('pygame', 'opengl') else 'pygame'
        # Flag: when True, hide precise robot marker in non-egocentric view and highlight the room instead
        self.hide_position_in_fullview = bool(hide_position_in_fullview)
        # ModernGL resources (lazy-init)
        self._gl_ctx = None
        self._gl_fbo = None
        self._gl_prog_points = None
        self._gl_prog_lines = None
        self._gl_vao_points = None
        self._gl_vao_lines = None
        self._gl_vbo_points = None
        self._gl_vbo_lines = None

    def compute_observation(self):
        # obs_arr = [self.position]
        # if np.linalg.norm(self.position - self.target) < 2.0:
        #     obs_arr.append(self.target - self.position)
        #     obs_arr.append(self.target)
        # else:
        #     obs_arr.append(np.array([-10., -10.]))
        #     obs_arr.append(np.array([-10., -10.]))
        
        # # obs_arr.append(np.array([1.0 if self.seen_explore_locations[i] else 0.0 for i in range(len(self.explore_locations))]))
        
        if IS_TWOIM:
            # return two images, one of the full room and one of the egocentric view, for two-view model
            render_output_fullroom = self.render_subimage(is_egocentric=False)
            render_output_egocentric = self.render_subimage(is_egocentric=True)
            if len(render_output_fullroom.shape) == 3:
                render_output_fullroom = render_output_fullroom.transpose(2, 0, 1).copy()
            else:
                render_output_fullroom = render_output_fullroom.copy()
            if len(render_output_egocentric.shape) == 3:
                render_output_egocentric = render_output_egocentric.transpose(2, 0, 1).copy()
            else:
                render_output_egocentric = render_output_egocentric.copy()
            
            return np.concatenate([render_output_fullroom.flatten(), render_output_egocentric.flatten()]) # returns standardized image
        else:
            render_output = self.render_subimage()
            # Transpose from (H,W,C) to (C,H,W) and flatten
            if len(render_output.shape) == 3:
                render_output = render_output.transpose(2, 0, 1).copy()
            else:
                render_output = render_output.copy()
            return render_output.flatten() # returns standardized image

    def in_same_room(self, pos1, pos2):
        # always returns false for any sentinels
        return ((pos1[0] <= 8.0 and pos2[0] <= 8.0) or (pos1[0] >= 8.0 and pos2[0] >= 8.0)) and (pos1[0] >= -1.0 and pos2[0] >= -1.0)
    
    # returns true if entry and exit point is above the wall (approximation to remove collisions)
    def in_clearance_region(self, pos1, pos2):
        return (pos1[1] >= 3.0 and pos1[1] <= 5.0) and (pos2[1] >= 3.0 and pos2[1] <= 5.0)

    def is_in_view_from(self, viewpoint, pos):
        return self.in_same_room(viewpoint, pos) and np.linalg.norm(viewpoint - pos) < self.view_radius

    def is_in_view(self, pos):
        return self.is_in_view_from(self.position, pos)

    def door_crossing_point_from(self, from_point: np.ndarray) -> np.ndarray:
        y = float(from_point[1])
        y_clamped = max(3.0 + 0.25, min(5.0 - 0.25, y))
        return np.array([8.0, y_clamped], dtype=float)

    def compute_reward_1(self):
        rot_mat_inv = np.array([[np.cos(-self.curr_angle), -np.sin(-self.curr_angle)], [np.sin(-self.curr_angle), np.cos(-self.curr_angle)]])
        rel_pos = self.target + self.target_offset - self.position

        if self.in_same_room(self.position, self.target + self.target_offset):
            dist_to_gripper = -np.linalg.norm((rot_mat_inv @ rel_pos) - np.array([0.5, 0.0]))
        else:
            dist_to_gripper = -np.linalg.norm(self.position - np.array([2.5, 2.5])) - np.linalg.norm(self.target + self.target_offset - np.array([2.5, 2.5]))
            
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
        grip_top_close = np.array([grip_base_len, self.curr_state[3]+grip_incr])
        grip_bot_close = np.array([grip_base_len, -self.curr_state[3]+grip_incr])
        grip_top_far = np.array([grip_base_len + grip_len, self.curr_state[3]+grip_incr])
        grip_bot_far = np.array([grip_base_len + grip_len, -self.curr_state[3]+grip_incr])

        rot_mat = np.array([[np.cos(self.curr_angle), -np.sin(self.curr_angle)], [np.sin(self.curr_angle), np.cos(self.curr_angle)]])
        grip_base = rot_mat @ grip_base
        grip_top_close = rot_mat @ grip_top_close
        grip_bot_close = rot_mat @ grip_bot_close
        grip_top_far = rot_mat @ grip_top_far
        grip_bot_far = rot_mat @ grip_bot_far

        return [grip_base, grip_top_close, grip_bot_close, grip_top_far, grip_bot_far]

    def collides_with_rob(self):
        # define circle objects for collision
        circle1 = Point(self.position).buffer(7.5 * 5. / 232)
        circle2 = Point(self.target + self.target_offset).buffer(5 * 5. / 232)
        if circle1.intersects(circle2):
            return True
        
    def collides_with_gripper(self):
        circle1 = Point(self.position).buffer(7.5 * 5. / 232)
        circle2 = Point(self.target + self.target_offset).buffer(5 * 5. / 232)
        # define line objects for collision
        grip_endpoints = self.get_gripper_endpoints()
        grip_lines = [LineString([self.position, self.position + grip_endpoints[0]]), 
                      LineString([self.position+grip_endpoints[1], self.position + grip_endpoints[2]]), 
                      LineString([self.position+grip_endpoints[1], self.position + grip_endpoints[3]]), 
                      LineString([self.position+grip_endpoints[2], self.position + grip_endpoints[4]])]
        # check if any line intersects with any circle
        for line in grip_lines:
            if line.intersects(circle2):
                return True
        return False

   # returns whether currently grasping 
    def is_grasping(self):
        grip_endpoints = self.get_gripper_endpoints()
        gripper_area = Polygon([self.position + grip_endpoints[i] for i in [1, 2, 4, 3]])
        inside_gripper = gripper_area.contains(Point(self.target + self.target_offset))
        return inside_gripper and self.curr_state[3] < 0.15

    def step(self, action):
        self.past_obs = self.compute_observation()
        
        # Compute progression metric before applying action (for delta reward)
        saved_active_idx = getattr(self, 'active_waypoint_idx', None)
        progress_before = self.compute_reward_path_progression()
        if saved_active_idx is not None:
            self.active_waypoint_idx = saved_active_idx
        
        # xy_action = rot_mat @ (action[:2] / ACTION_SCALE)
        xy_action = action / ACTION_SCALE

        small_incr = xy_action / MOV_INCR
        for _ in range(MOV_INCR):
                # simply move the object along with the gripper
            # if np.abs(self.position[0] // 1 - (self.position[0] + small_incr[0])//1) > 0.001:
            #     square_idx_old = int((self.position[0] // 1) * self.num_columns + (self.position[1] // 1))
            #     square_idx_new = int(((self.position[0] + small_incr[0]) // 1) * self.num_columns + ((self.position[1] + small_incr[1]) // 1))
            #     if self.grid_graph[square_idx_new] in self.grid_graph[square_idx_old].neighbors:
            #         self.position += small_incr
            #     elif self.grid_graph[square_idx_new] in self.grid_graph[square_idx_old].door_neighbors:
            #         if 1/3 < (self.position[1] % 1) < 2/3 and 1/3 < ((self.position[1] + small_incr[1]) % 1) < 2/3:
            #             self.position += small_incr
            #         else:
            #             break
            #     else:
            #         break
            # elif np.abs(self.position[1] // 1 - (self.position[1] + small_incr[1])//1) > 0.001:
            #     square_idx_old = int((self.position[0] // 1) * self.num_columns + (self.position[1] // 1))
            #     square_idx_new = int(((self.position[0] + small_incr[0]) // 1) * self.num_columns + ((self.position[1] + small_incr[1]) // 1))
            #     if self.grid_graph[square_idx_new] in self.grid_graph[square_idx_old].neighbors:
            #         self.position += small_incr
            #     elif self.grid_graph[square_idx_new] in self.grid_graph[square_idx_old].door_neighbors:
            #         if 1/3 < (self.position[0] % 1) < 2/3 and 1/3 < ((self.position[0] + small_incr[0]) % 1) < 2/3:
            #             self.position += small_incrs
            #         else:
            #             break
            #     else:
            #         break
            if self.wall_collides_after_action(small_incr, 0., 0.):
                # Move 5 steps backwards in direction of small_incr when colliding
                # for _ in range(2):
                #     self.position -= small_incr
                #     # Optionally, check for wall collision again and stop if needed
                #     if self.wall_collides_after_action(-small_incr, -action[2] / (ACTION_SCALE * 10), -action[3] / (ACTION_SCALE * 10)):
                #         break
                break
            else:
                self.position += small_incr
                self.position = np.minimum(self.position, self.high_bound)
                self.position = np.maximum(self.position, self.low_bound)
                # if self.is_grasping():
                #     # simply move the object along with the gripper
                #     is_grasp_this_step = True
                #     self.target_offset = rel_targ_pos + self.position - self.target

        # if (not self.is_grasping()):
        #     # resolve robot + gripper collisions with balls
        #     i=0
        #     while (self.collides_with_rob() or self.collides_with_gripper()) and i < 10: # so doesn't loop infintely 
        #         rel_targ_pos = self.target + self.target_offset - self.position
        #         ang_incr = self.curr_angle - init_angle
        #         rot_mat = np.array([[np.cos(ang_incr), -np.sin(ang_incr)], [np.sin(ang_incr), np.cos(ang_incr)]])
        #         rot_rel_targ_pos = rot_mat @ rel_targ_pos
        #         self.target_offset += (rot_rel_targ_pos - rel_targ_pos) / 10.
        #         self.target_offset += (self.position - init_pos) / 10.
        #         i += 1

        self.curr_state[:2] = self.position
        self.curr_state[2] = self.curr_angle
        self.curr_state[4:6] = self.target_offset + self.target
        self.curr_angle = self.curr_state[2]
        # Update seen particle mask based on current viewpoint (room-aware)
        if hasattr(self, 'seen_particle_mask') and self.seen_particle_mask is not None and hasattr(self, 'particles') and self.particles is not None and len(self.particles) > 0:
            pos_x = float(self.position[0])
            same_room = (((self.particles[:, 0] <= 8.0) & (pos_x <= 8.0)) | ((self.particles[:, 0] >= 8.0) & (pos_x >= 8.0)))
            dists = np.linalg.norm(self.particles - self.position, axis=1)
            in_view = same_room & (dists < 2.0)
            self.seen_particle_mask = np.logical_or(self.seen_particle_mask, in_view)

        reward = 0.0

        if np.linalg.norm(self.position - self.midpoint) < 0.3:
            self.has_seen_midpoint = True

        if np.linalg.norm(self.target - self.position) < self.closest_distance:
            self.closest_distance = np.linalg.norm(self.target - self.position)

        # for obstacle in self.obstacles:
        # if np.linalg.norm(self.position - self.obstacle) < 0.3:
        #     constraint_viol = 0.3 - np.linalg.norm(self.position - self.obstacle)
        #     if constraint_viol > self.max_violation:
        #         self.max_violation = constraint_viol
        #     self.constraint_viol = True


        # if np.linalg.norm(self.position - self.obstacle) < 0.7:
        #     reward -= 50 # huge penalty for obstacle a@voidance, clearance around the obstacle

        # reward = self.compute_reward_coverage()
        
        # Delta-based reward: after - before
        progress_after = self.compute_reward_path_progression()
        reward = progress_after - progress_before
        #if self.in_same_room(self.position, self.target):
        #    reward = -np.linalg.norm(self.position - self.target)
        #else:
        #    reward = -np.linalg.norm(self.position - np.array([8.0, 4.0])) - np.linalg.norm(self.target - np.array([8.0, 4.0]))
        
        if np.linalg.norm(self.target - np.array([-10., -10.])) < 0.3:
            if self.seen_particle_mask.mean() >= 0.475:
                self.has_seen_target = True # have seen 95% of particles in room
        else:
            if np.linalg.norm(self.position - self.target) < 2.0 and self.in_same_room(self.position, self.target):
                self.has_seen_target = True

        ## update the explore locations
        for i, loc in enumerate(self.explore_locations):
            if np.linalg.norm(self.position - loc, ord=np.inf) < 1.0 and not self.seen_explore_locations[i]:
                self.seen_explore_locations[i] = True

        observation = self.compute_observation()

        self.t += 1

        if self.is_success():
            self.is_ever_success = True

        # if np.linalg.norm(rel_pose) < 2.0 and (angle_diff < np.pi/4 or angle_diff > 7/4 * np.pi):
        #     reward += -np.linalg.norm(self.target - self.position)
        # else:
        #     reward += -2.@0
        
        # reward += self.compute_skolem_cost()

            # reward how far up you point the pointer
        # reward = np.dot(np.array([0.,1.]), np.array([np.cos(self.curr_state[2]), np.sin(self.curr_state[2])]))

        # reward -- penalty for distance, with constant away from target
        return np.concatenate([observation]), reward, self.t == 200, False, {'is_success': self.is_success(), 'grip_closest_distance': 0.5}
   
    def get_episode_metrics(self):
        return {'dist_to_target': np.linalg.norm(self.position - self.target),
                'has_seen_target': 1.0 if self.has_seen_target else 0.0,
                'is_ever_success': 1.0 if self.is_ever_success else 0.0,
                'min_dist': self.closest_distance}
    
    def get_step_metrics(self):
        return {'dist_to_target_step': np.linalg.norm(self.position - self.target),
                'has_seen_target_step': 1.0 if self.has_seen_target else 0.0,
                'is_ever_success_step': 1.0 if self.is_ever_success else 0.0,
                'min_dist': self.closest_distance}

    def compute_reward_coverage(self):
        """
        Computes a reward that encourages exploration of the environment.
        
        If the agent is in the same room as the first exploration location, it gets a negative reward
        based on distance to target. Otherwise, it gets a negative reward based on the sum of distances
        from the agent to the center point (8.0, 8.0) and from the target to that same point.
        
        The agent gets a bonus of 1.0 for each exploration location it visits (within 2.0 distance)
        in the same room, and these locations are then removed from the exploration list.
        
        If the agent gets close enough to the target (within 2.0) and in the same room, it marks
        the target as seen, which stops the exploration bonuses.
        """
        reward = 0.
        # threshold explore distance to 2.0, otherwise just reward exploring particles 
        if self.in_same_room(self.position, self.target) and np.linalg.norm(self.position - self.target) < 2.0:
            reward -= np.linalg.norm(self.position - self.target)
        else:
            reward -= 2.0

        explore_bonus = 10.0
        if self.in_same_room(self.position, self.target) and np.linalg.norm(self.position - self.target) < 2.0:
            if not self.has_seen_target:
                # give a one-time bonus for first location, for unseen targets, and clear out remaning explore locs
                reward += explore_bonus * (len(self.explore_locations) - sum(self.seen_explore_locations))
                self.seen_explore_locations = [True for i in range(len(self.explore_locations))]
            self.has_seen_target = True
        
        for i, loc in enumerate(self.explore_locations):
            if (self.in_same_room(self.position, loc) and np.linalg.norm(self.position - loc) < 1.0 and not self.seen_explore_locations[i]):
                reward += explore_bonus
                self.seen_explore_locations[i] = True
        
        return reward  
    
    def compute_skolem_cost(self):
        # hit all subgoals
        if self.skolem_idx == len(self.skolem_seq):
            return 0.0
        
        curr_skolem = self.skolem_seq[self.skolem_idx]
        rel_skolem_pose = curr_skolem - self.position

        angle_diff = (np.arctan2(rel_skolem_pose[1], rel_skolem_pose[0]) - self.curr_angle) % (2 * np.pi)

        # advance to next skolem, if pointing at the curent one
        if np.linalg.norm(rel_skolem_pose) < 2.0 and (angle_diff < np.pi/8 or angle_diff > 15/8 * np.pi):
            self.skolem_idx += 1

        return max(-np.linalg.norm(curr_skolem - (self.position + np.array([np.cos(self.curr_angle), np.sin(self.curr_angle)]))), -2.0) - 2.0 * (len(self.skolem_seq) - self.skolem_idx)

    def compute_skolem_seq(self):
        box_lls = [np.array([1.25, 3.75]), np.array([3.75, 3.75]), np.array([3.75, 1.25]), np.array([1.25,1.25])]
        start_skolem = 0
        for i in range(4):
            if np.linalg.norm(box_lls[i] - self.position, ord=np.inf) < 1.25:
                start_skolem = i

        targ_skolem = 0
        for i in range(4):
            if np.linalg.norm(box_lls[i] - self.target, ord=np.inf) < 1.25:
                targ_skolem = i

        self.skolem_seq = []
        idx = start_skolem
        while idx != targ_skolem:
            self.skolem_seq.append(box_lls[idx])
            idx = (idx + 1) % 4
        
        self.skolem_seq.append(box_lls[targ_skolem])
        self.skolem_idx = 0

    def build_particle_waypoint_path(self):
        # Build a sequence of particle waypoints until the target becomes visible
        if not hasattr(self, 'particles') or self.particles is None or len(self.particles) == 0:
            self.sample_path = [self.target.copy()]
            self.sample_path_tail = [0.0]
            self.active_waypoint_idx = 0
            return
        
        # Subsample particles to around 100 for efficient waypoint assessment
        num_particles = self.particles.shape[0]

        if num_particles > 10000:
            sample_indices = np.random.choice(num_particles, size=100, replace=False)
            particles_subset = self.particles[sample_indices]
        else:
            particles_subset = self.particles

        particles_subset = particles_subset[np.linalg.norm(particles_subset - np.array([-10., -10.]), axis=1) >= 0.3]
        viewpoint = self.position.copy()
        num_subset_particles = particles_subset.shape[0]
        seen_mask = np.zeros((num_subset_particles,), dtype=bool)
        # Mark particles currently visible from the start as seen
        seen_mask |= np.linalg.norm(particles_subset - viewpoint, axis=1) < self.view_radius
        path = []
        # While the target is not in view from the current viewpoint, select next waypoint
        while not self.is_in_view_from(viewpoint, self.target) and seen_mask.mean() < 0.95:
            candidates_idx = np.where(~seen_mask)[0]
            if candidates_idx.size == 0:
                break
            candidates = particles_subset[candidates_idx]
            dists = np.linalg.norm(candidates - viewpoint, axis=1)
            next_rel_idx = int(np.argmin(dists))
            next_idx = int(candidates_idx[next_rel_idx])
            next_point = particles_subset[next_idx]
            # Skip if already visible from the current viewpoint
            if self.is_in_view_from(viewpoint, next_point):
                seen_mask[next_idx] = True
                continue
            path.append(next_point.copy())
            viewpoint = next_point.copy()
            # Upon moving to this waypoint, mark all particles now in view as seen
            seen_mask |= np.linalg.norm(particles_subset - viewpoint, axis=1) < self.view_radius
        # Append target as final waypoint
        if self.is_in_view_from(viewpoint, self.target):
            path.append(self.target.copy())
        else:
            path.append(self.midpoint.copy())
        
        # Insert door waypoint when crossing rooms outside the clearance region
        stitched = []
        prev_point = self.position.copy()
        for node in path:
            if (not self.in_same_room(prev_point, node)) and (not self.in_clearance_region(prev_point, node)):
                stitched.append(self.door_crossing_point_from(prev_point))
            stitched.append(node.copy())
            prev_point = node.copy()
        self.sample_path = stitched
        # Precompute tail distances for efficient reward computation
        self.sample_path_tail = [0.0 for _ in range(len(self.sample_path))]
        tail = 0.0
        for i in range(len(self.sample_path) - 2, -1, -1):
            tail += float(np.linalg.norm(self.sample_path[i+1] - self.sample_path[i]))
            self.sample_path_tail[i] = tail
        self.active_waypoint_idx = 0

    def compute_reward_path_progression(self):
        # If no planned path, fall back to simple distance-to-target
        if self.sample_path is None or len(self.sample_path) == 0:
            return -float(np.linalg.norm(self.position - self.target))
        # Advance active waypoint if it is now in view AND reached closely
        last_index = len(self.sample_path) - 1
        while self.active_waypoint_idx < last_index:
            curr_wp = self.sample_path[self.active_waypoint_idx]
            if self.is_in_view(curr_wp) and float(np.linalg.norm(self.position - curr_wp)) < 0.5:
                self.active_waypoint_idx += 1
            else:
                break
        idx = min(self.active_waypoint_idx, last_index)
        dist_to_next = float(np.linalg.norm(self.position - self.sample_path[idx]))
        tail_remaining = float(self.sample_path_tail[idx])
        full_path_distance = self.sample_path_tail[0]
        if self.has_seen_target:
            if np.linalg.norm(self.target - self.sample_path[-1]) > 0.3:
                return -(dist_to_next + tail_remaining) + full_path_distance + min(10.0, -np.log(np.linalg.norm(self.position - self.midpoint))) # increase reward through time, positive for better credit assignment, with precision reward
            else:
                return -(dist_to_next + tail_remaining) + full_path_distance + min(10.0, -np.log(np.linalg.norm(self.position - self.target))) # increase reward through time, positive for better credit assignment
        else:
            return -(dist_to_next + tail_remaining) + full_path_distance # increase reward through time, positive for better credit assignment

    def reset(self, seed=None):
        self.t = 0
        self.is_ever_success = False
        ## reset position + target
        # init_square = random.randrange(self.width * self.heighta
        # Initialize within the rectangle (0,0) and (8,8)
        # Randomly choose room for rand1 (50% chance each)

        # Define the two rooms as rectangles
        room1_bounds = ([1., 1.], [7., 7.])
        room2_bounds = ([9., 1.], [15., 7.])

        rand1_room = np.random.choice([0, 1])  # 0 for room1, 1 for room2
        
        # Sample rand1 from chosen room
        if rand1_room == 0:
            rand1 = np.random.uniform(room1_bounds[0], room1_bounds[1])
        else:
            rand1 = np.random.uniform(room2_bounds[0], room2_bounds[1])
        
        # Randomly choose rooms for each mean (50% chance each)
        mean1_room = np.random.choice([0, 1])  # 0 for room1, 1 for room2
        mean2_room = np.random.choice([0, 1])  # 0 for room1, 1 for room2
        
        # Sample means from chosen rooms
        if mean1_room == 0:
            mean1 = np.random.uniform(room1_bounds[0], room1_bounds[1])
        else:
            mean1 = np.random.uniform(room2_bounds[0], room2_bounds[1])
            
        if mean2_room == 0:
            mean2 = np.random.uniform(room1_bounds[0], room1_bounds[1])
        else:
            mean2 = np.random.uniform(room2_bounds[0], room2_bounds[1])

        means = np.array([mean1, mean2])
        # Sample from mixture of Gaussians with 0.5 variance at each mean,
        # optionally accommodating an open world with out-of-view particles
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
                samps.append(np.array([-10., -10.]))  # add unviewable particles for open world
            samps = np.array(samps)
        else:
            loc_samples = num_samples
            samps = []
            for _ in range(loc_samples):
                mode_idx = np.random.randint(0, len(means))
                sample = np.random.normal(means[mode_idx], 0.25, size=(2,))
                samps.append(sample)
            samps = np.array(samps)

        # Sample target from either in-room or out-of-room particles -- flags for selective metrics
        if ONLY_IN_ROOM:
            rand2 = samps[np.random.randint(0, samps.shape[0]/2)]
        elif ONLY_OUT_OF_ROOM:
            rand2 = samps[np.random.randint(samps.shape[0]/2, samps.shape[0])]
        else:
            rand2 = samps[np.random.randint(0, samps.shape[0])]

        # Sample midpoint from same distribution as particle means, ensuring distance >= 2 from all particles
        max_attempts = 100
        for attempt in range(max_attempts):
            # Choose room for midpoint (50% chance each)
            mid_room = np.random.choice([0, 1])  # 0 for room1, 1 for room2
            
            # Sample midpoint from chosen room
            if mid_room == 0:
                rand_mid = np.random.uniform(room1_bounds[0], room1_bounds[1])
            else:
                rand_mid = np.random.uniform(room2_bounds[0], room2_bounds[1])
            
            # Check if midpoint is at least distance 2 from all particles
            min_dist_to_particles = np.min(np.linalg.norm(samps - rand_mid, axis=1))
            if min_dist_to_particles >= 2.0:
                break
        
        self.max_violation = 0.0
        self.position = rand1
        self.init_position = np.array(self.position, copy=True)
        self.target = rand2
        self.target_offset = np.array([0.0,0.0])
        self.midpoint = rand_mid
        self.obstacle = np.random.rand(2,) * 5.0
        self.has_grasped = False
        rot_mat_inv = np.array([[np.cos(-self.curr_angle), -np.sin(-self.curr_angle)], [np.sin(-self.curr_angle), np.cos(-self.curr_angle)]])
        rel_pos = self.target + self.target_offset - self.position
        self.grip_closest_distance = np.linalg.norm(rot_mat_inv @ rel_pos - np.array([0.5, 0.0]))
        self.past_obs = np.ones(OBS_DIM,) * -1.
        self.vel = 0.0
        while np.linalg.norm(self.target - self.obstacle) < 1.0 or np.linalg.norm(self.position - self.obstacle) < 1.0 :
            self.obstacle = np.random.rand(2,) * 5.0

        self.explore_locations = []

        for i in range(4):
            for j in range(4):
                self.explore_locations.append(np.array([i, j]) * 2.0 + np.array([1., 1.]))
        
        self.seen_explore_locations = [False for _ in range(len(self.explore_locations))]
        # while len(self.explore_locations) < 10:
        #     loc = np.random.rand(2,)
        #     loc[0] = loc[0] * 8.0  # x between 0 and 8
        #     loc[1] = loc[1] * 8.0  # y between 0 and 8
        #     if np.linalg.norm(loc - self.position, ord=np.inf) > 2.0:
        #         self.explore_locations.append(loc)
        self.has_seen_target = False

        self.curr_angle = 0.0
        self.init_angle = 0.0
        self.curr_state[:2] = self.position
        self.curr_state[2] = self.curr_angle 
        self.curr_state[3] = 0.2
        self.curr_state[3] = 0.2
        self.curr_state[4:6] = self.target_offset + self.target
        self.constraint_viol = False
        self.closest_distance = np.linalg.norm(self.target - self.position)
        self.has_seen_midpoint = False

        # Sample 5000 particles from the same distribution as rand2
        self.particles = samps
        self.num_particles = int(self.particles.shape[0])
        self.seen_particle_mask = np.zeros(self.num_particles, dtype=bool)
        self.build_particle_waypoint_path()

        # self.compute_skolem_seq()

        # Per-episode floor tiling colors (shared across egocentric + full views)
        self._reset_floor_tile_colors()

        return np.concatenate([self.compute_observation()]), {}

    def _reset_floor_tile_colors(self):
        """Sample per-tile RGBA colors once per episode (used in both views)."""
        n = int(getattr(self, 'floor_tiles_per_room', 2))
        n = max(1, n)
        alpha = int(np.clip(getattr(self, 'floor_tile_alpha', 110), 0, 255))
        min_dist = float(getattr(self, 'floor_tile_min_rgb_dist', 85.0))

        # Use numpy RNG (consistent with rest of env); do not tie to seed since env doesn't elsewhere.
        # Sample brighter-ish colors so the tiling is visible even at higher alpha.
        def _sample_rgb():
            return np.random.randint(70, 256, size=(3,), dtype=np.uint8)

        rgb = np.zeros((2, n, n, 3), dtype=np.uint8)
        for room_idx in range(2):
            chosen = []
            for ty in range(n):
                for tx in range(n):
                    c = None
                    for _ in range(200):
                        cand = _sample_rgb()
                        if len(chosen) == 0:
                            c = cand
                            break
                        # Enforce a minimum distance from all previously chosen colors in this room.
                        dists = [float(np.linalg.norm(cand.astype(np.float32) - prev.astype(np.float32))) for prev in chosen]
                        if min(dists) >= min_dist:
                            c = cand
                            break
                    if c is None:
                        # Fallback: accept the best we found (maximizes min-distance).
                        best = _sample_rgb()
                        best_score = -1.0
                        for _ in range(200):
                            cand = _sample_rgb()
                            dists = [float(np.linalg.norm(cand.astype(np.float32) - prev.astype(np.float32))) for prev in chosen]
                            score = min(dists) if len(dists) else 1e9
                            if score > best_score:
                                best = cand
                                best_score = score
                        c = best
                    rgb[room_idx, ty, tx, :] = c
                    chosen.append(c)

        a = np.full((2, n, n, 1), alpha, dtype=np.uint8)
        self._floor_tile_rgba = np.concatenate([rgb, a], axis=-1)

    def _iter_room_tiles_world(self):
        """Yield (room_idx, tx, ty, (x0,y0,x1,y1)) for NxN tiles in each room, in world coords."""
        n = int(getattr(self, 'floor_tiles_per_room', 2))
        n = max(1, n)
        for room_idx, (x_lo, y_lo, x_hi, y_hi) in enumerate(self._room_bounds):
            xs = np.linspace(float(x_lo), float(x_hi), n + 1)
            ys = np.linspace(float(y_lo), float(y_hi), n + 1)
            for ty in range(n):
                for tx in range(n):
                    yield room_idx, tx, ty, (xs[tx], ys[ty], xs[tx + 1], ys[ty + 1])

    def _draw_floor_tiling_pygame(self, screen, sq_height, edge_width, is_egocentric: bool):
        """
        Draw translucent floor tiling as a background hint.
        No gaps: use floor/ceil for pixel bounds so tiles fully cover the room area.
        """
        if getattr(self, '_floor_tile_rgba', None) is None:
            self._reset_floor_tile_colors()
        tile_surface = self._tile_surface
        tile_surface.fill((0, 0, 0, 0))
        W, H = int(screen.get_width()), int(screen.get_height())

        for room_idx, tx, ty, (x0, y0, x1, y1) in self._iter_room_tiles_world():
            p_tl = self.get_pixel_position(np.array([x0, y0], dtype=float), sq_height, edge_width, is_egocentric=is_egocentric)
            p_br = self.get_pixel_position(np.array([x1, y1], dtype=float), sq_height, edge_width, is_egocentric=is_egocentric)

            xa0 = int(np.floor(min(p_tl[0], p_br[0])))
            ya0 = int(np.floor(min(p_tl[1], p_br[1])))
            xa1 = int(np.ceil(max(p_tl[0], p_br[0])))
            ya1 = int(np.ceil(max(p_tl[1], p_br[1])))

            # Clip to screen
            x0c = max(0, xa0)
            y0c = max(0, ya0)
            x1c = min(W, xa1)
            y1c = min(H, ya1)
            if x1c <= x0c or y1c <= y0c:
                continue

            n = int(getattr(self, 'floor_tiles_per_room', 2))
            n = max(1, n)
            txc = int(np.clip(tx, 0, n - 1))
            tyc = int(np.clip(ty, 0, n - 1))
            color = tuple(int(c) for c in self._floor_tile_rgba[room_idx, tyc, txc])
            pygame.draw.rect(tile_surface, color, pygame.Rect(x0c, y0c, x1c - x0c, y1c - y0c))

        screen.blit(tile_surface, (0, 0))
    
    def get_pixel_position(self, pos, sq_height, edge_width, is_egocentric=False):
        if is_egocentric:
            return (int((pos[0] - self.position[0] + 2.) * (sq_height - 2 * edge_width)/4 + edge_width), int((pos[1]-self.position[1] + 2.) * (sq_height - 2 * edge_width)/4 + edge_width))
        else:
            return (int(pos[0] * (sq_height - 2 * edge_width)/16 + edge_width), int((pos[1] + 4.) * (sq_height - 2 * edge_width)/16 + edge_width))
    
    def render(self, mode='rgb', is_egocentric=True):
        return np.concatenate([self.render_subimage(mode=mode, is_egocentric=True), self.render_subimage(mode=mode, is_egocentric=False)], axis=0)

    def render_subimage(self, mode='rgb', is_egocentric=True):
        if self.render_backend == 'opengl':
            img = self._render_opengl(is_egocentric=is_egocentric)
            if img is not None:
                return img
            # Fallback to pygame if GL unavailable
            # Switch to pygame for subsequent renders to avoid repeated attempts
            self.render_backend = 'pygame'
        pygame.event.pump()
        
        ## simply do the environment with an added dot for the current location of the objcet
        self._ensure_surfaces()
        sq_height = self.sq_height
        width, height = int(sq_height), int(sq_height)
        screen = self._screen

        edge_width = self.edge_width

        # Set up colors
        black = (0, 0, 0)
        white = (255, 255, 255)
        red = (255, 0, 0)
        green = (0, 255, 0)
        blue = (0, 0, 255)
        neon_blue = (0, 255, 255)
        orange = (255, 165, 0)
        violet = (160, 0, 255)
        yellow_translucent = (255, 255, 0, 0.5 * 256)  # RGBA with alpha for translucency
        gray = (120, 120, 120)

        # Fill background
        # Draw circles
        # for i in range(1):
        screen.fill(white)
        # Floor tiling background (per-episode colors), drawn before walls/objects.
        self._draw_floor_tiling_pygame(screen, sq_height, edge_width, is_egocentric=is_egocentric)
        if is_egocentric:
            circle_radius = 10.
        else:
            circle_radius = 2.
        pixel_obstacle = tuple(self.get_pixel_position(self.obstacle, sq_height, edge_width, is_egocentric))
        pixel_target = tuple(self.get_pixel_position(self.target+self.target_offset, sq_height, edge_width, is_egocentric))
        pixel_position = tuple(self.get_pixel_position(self.position, sq_height, edge_width, is_egocentric))
        pixel_midpoint = tuple(self.get_pixel_position(self.midpoint, sq_height, edge_width, is_egocentric))
        pixel_init = None
        if hasattr(self, 'init_position') and self.init_position is not None:
            pixel_init = tuple(self.get_pixel_position(self.init_position, sq_height, edge_width, is_egocentric))
        circle_positions = {
            "red": pixel_obstacle,
            "green": pixel_target,
            "blue": pixel_position,
            "orange": pixel_midpoint
        }

        for wall in self.walls:
            interior = sq_height - 2 * edge_width
            if is_egocentric:
                pygame.draw.line(screen, black, tuple((wall[0] - self.position + np.array([2., 2.])) * interior/4 + edge_width), tuple((wall[1] - self.position + np.array([2., 2.])) * interior/4 + edge_width), 6)
            else:
                pygame.draw.line(screen, black, tuple((wall[0] + np.array([0., 4.])) * interior/16 + edge_width), tuple((wall[1] + np.array([0., 4.])) * interior/16 + edge_width), 2)
        
        # pygame.draw.circle(screen, red, circle_positions["red"], circle_radius)
        
        # Draw the first 100 particles as very faint dots
        particle_color_unseen = (128, 128, 128)  # Gray with low alpha for faintness
        particle_color_seen = (255, 165, 150)  # Orange with low alpha for faintness
        particle_surface = self._particle_surface  # Reuse
        particle_surface.fill((0, 0, 0, 0))  # Clear with full transparency

        pixel_particles = []
        for i in range(min(100, len(self.particles))):
            particle_pos = self.particles[i]
            pixel_particle = tuple(self.get_pixel_position(particle_pos, sq_height, edge_width, is_egocentric))

            # Draw small circles for particles with radius 2
            if not is_egocentric or self.in_same_room(self.position, particle_pos):
                if not OPEN_WORLD or np.linalg.norm(particle_pos - np.array([-10., -10.])) > 0.3:
                    # Highlight particles that are actually "in view"
                    # (same-room + within view_radius) in violet (high contrast vs red & green).
                    if self.is_in_view(particle_pos):
                        pygame.draw.circle(particle_surface, violet, pixel_particle, 4.0)
                    else:
                        pygame.draw.circle(particle_surface, red, pixel_particle, 4.0)
            # else:
            #     pygame.draw.circle(particle_surface, particle_color_unseen, pixel_particle, circle_radius)
            pixel_particles.append(pixel_particle)

        pixel_particles = np.stack(pixel_particles)

        if pixel_particles.shape[0] > 0:
            avg_pixel_pos = tuple(map(int, np.mean(pixel_particles, axis=0)))
            # pygame.draw.circle(particle_surface, particle_color, avg_pixel_pos, 2)
        
        # Blit the particle surface onto the main screen
        screen.blit(particle_surface, (0, 0))

        # grip_endpoints = self.get_gripper_endpoints()
        # pygame.draw.line(screen, black, circle_positions["blue"], circle_positions["blue"] + grip_endpoints[0] * (232/5), 2)
        # pygame.draw.line(screen, black, circle_positions["blue"] + grip_endpoints[2] * (232/5), circle_positions["blue"] + grip_endpoints[1] * (232/5), 2)
        # pygame.draw.line(screen, black, circle_positions["blue"] + grip_endpoints[1] * (232/5), circle_positions["blue"] + grip_endpoints[3] * (232/5), 2)
        # pygame.draw.line(screen, black, circle_positions["blue"] + grip_endpoints[2] * (232/5), circle_positions["blue"] + grip_endpoints[4] * (232/5), 2)
        # Draw a translucent, rounded yellow cone from the blue circle
        ang1 = -self.curr_angle  - np.pi/4
        ang2 = -self.curr_angle  + np.pi/4

        cone_surface = self._cone_surface  # Reuse
        cone_surface.fill((0, 0, 0, 0))  # Clear with full transparency
        arc_center = circle_positions["blue"]  # Center of the cone (at the blue circle)
        arc_radius = 2 * ((sq_height - 2 * edge_width)/4)  # Radius of the arc for the cone effect
        # start_angle = -np.pi / 4  # 30 degrees in radians
        # end_angle = np.pi / 4     # -45 to 45 degrees for a 90-degree arc

        # # Draw the arc
        # pygame.draw.arc(cone_surface, yellow_translucent, 
        #                 (arc_center[0] - arc_radius, arc_center[1] - arc_radius, arc_radius * 2, arc_radius * 2),
        #                 ang1, ang2, 2 * (232//5))  # Thickness of 50 pixels for the cone width

        # Draw a translucent circle with radius 2 (skip in non-egocentric if hiding fullview position)
        if is_egocentric or (not getattr(self, 'hide_position_in_fullview', False)):
            if is_egocentric:
                circle_radius = 2 * ((sq_height - 2 * edge_width)/4)  # Radius of 2 in game units
                pygame.draw.circle(cone_surface, yellow_translucent, 
                                arc_center, circle_radius)
            else:
                circle_radius = 2 * ((sq_height - 2 * edge_width)/16)  # Radius of 2 in game units
                pygame.draw.circle(cone_surface, yellow_translucent, 
                                arc_center, circle_radius)
        
        if is_egocentric:
            circle_radius = 8.
        else:
            circle_radius = 3.

        if np.linalg.norm(self.position - self.target) < 2.0 and is_egocentric:
            pygame.draw.circle(screen, green, circle_positions["green"], circle_radius)
        # pygame.draw.circle(screen, orange, circle_positions["orange"], circle_radius * 1.5)
        # Draw the robot only if egocentric view or if not hiding in full view
        if is_egocentric or (not getattr(self, 'hide_position_in_fullview', False)):
            pygame.draw.circle(screen, blue, circle_positions["blue"], circle_radius)
        if OPEN_WORLD and (not is_egocentric or self.in_same_room(self.position, self.midpoint)):
            pygame.draw.circle(screen, orange, circle_positions["orange"], circle_radius)
        if (not is_egocentric) and pixel_init is not None:
            init_radius = max(3, circle_radius)
            pygame.draw.circle(screen, neon_blue, pixel_init, init_radius)

        # Blit the circle onto the main screen
        # screen.blit(cone_surface, (0, 0))
        # Blit the cone surface onto the main screen
        screen.blit(cone_surface, (0, 0))
        # Update the display
        # pygame.display.flip()

        # Capture the screen as a 3D NumPy array
        image_data = pygame.surfarray.array3d(screen)  # Shape will be (width, height, 3)

        # Transpose to (height, width, 3) to match typical image data format
        image_data = np.transpose(image_data, (1, 0, 2))

        return image_data

    def _ensure_gl(self, width: int, height: int) -> bool:
        if not _HAS_MODERNGL:
            return False
        try:
            if self._gl_ctx is None:
                # Create a headless context
                try:
                    self._gl_ctx = moderngl.create_standalone_context()
                except Exception:
                    # Try EGL backend explicitly if default fails
                    self._gl_ctx = moderngl.create_standalone_context(backend='egl')
            # Create or resize framebuffer
            recreate_fbo = (
                self._gl_fbo is None or
                getattr(self._gl_fbo, 'size', None) != (width, height)
            )
            if recreate_fbo:
                if self._gl_fbo is not None:
                    try:
                        self._gl_fbo.release()
                    except Exception:
                        pass
                self._gl_fbo = self._gl_ctx.simple_framebuffer((int(width), int(height)), components=4)
            # Compile shaders once
            if self._gl_prog_points is None:
                self._gl_prog_points = self._gl_ctx.program(
                    vertex_shader='\n'.join([
                        '#version 330',
                        'in vec2 in_pos;',
                        'uniform float u_point_size;',
                        'void main() {',
                        '    gl_Position = vec4(in_pos, 0.0, 1.0);',
                        '    gl_PointSize = u_point_size;',
                        '}'
                    ]),
                    fragment_shader='\n'.join([
                        '#version 330',
                        'uniform vec4 u_color;',
                        'out vec4 f_color;',
                        'void main() {',
                        '    vec2 c = gl_PointCoord * 2.0 - 1.0;',
                        '    if (dot(c, c) > 1.0) { discard; }',
                        '    f_color = u_color;',
                        '}'
                    ]),
                )
            if self._gl_prog_lines is None:
                self._gl_prog_lines = self._gl_ctx.program(
                    vertex_shader='\n'.join([
                        '#version 330',
                        'in vec2 in_pos;',
                        'void main() {',
                        '    gl_Position = vec4(in_pos, 0.0, 1.0);',
                        '}'
                    ]),
                    fragment_shader='\n'.join([
                        '#version 330',
                        'uniform vec4 u_color;',
                        'out vec4 f_color;',
                        'void main() {',
                        '    f_color = u_color;',
                        '}'
                    ]),
                )
            return True
        except Exception:
            # Cleanup on failure
            try:
                if self._gl_ctx is not None:
                    self._gl_ctx.release()
            except Exception:
                pass
            self._gl_ctx = None
            self._gl_fbo = None
            self._gl_prog_points = None
            self._gl_prog_lines = None
            return False

    def _to_ndc_from_pixel(self, px: float, py: float, width: int, height: int):
        # Convert pixel coords (origin top-left) to NDC (origin center, y up)
        x_ndc = (px / float(width)) * 2.0 - 1.0
        y_ndc = -((py / float(height)) * 2.0 - 1.0)
        return x_ndc, y_ndc

    def _render_opengl(self, is_egocentric: bool = True):
        try:
            sq_height = int(self.sq_height)
            width, height = sq_height, sq_height
            if not self._ensure_gl(width, height):
                return None
            ctx = self._gl_ctx
            fbo = self._gl_fbo
            fbo.use()
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            # Clear to white
            fbo.clear(1.0, 1.0, 1.0, 1.0)

            edge_width = float(self.edge_width)
            circle_radius_px_small = 4.0
            # Compute larger translucent view circle pixel radius
            interior = float(self.sq_height - 2.0 * edge_width)
            if is_egocentric:
                view_circle_radius_px = 2.0 * (interior / 12.0)
            else:
                view_circle_radius_px = 2.0 * (interior / 16.0)

            # Helper to map world->pixel like pygame version
            def world_to_pixel(pos):
                p = tuple(self.get_pixel_position(np.array(pos, dtype=float), self.sq_height, self.edge_width, is_egocentric))
                return float(p[0]), float(p[1])

            # 1) Draw walls as lines (black)
            wall_pts = []
            for wall in self.walls:
                p0x, p0y = world_to_pixel(wall[0])
                p1x, p1y = world_to_pixel(wall[1])
                x0, y0 = self._to_ndc_from_pixel(p0x, p0y, width, height)
                x1, y1 = self._to_ndc_from_pixel(p1x, p1y, width, height)
                wall_pts.extend([x0, y0, x1, y1])
            if len(wall_pts) > 0:
                try:
                    ctx.line_width = 3.0 if is_egocentric else 1.0
                except Exception:
                    pass
                vbo_lines = ctx.buffer(np.asarray(wall_pts, dtype='f4').tobytes())
                vao_lines = ctx.simple_vertex_array(self._gl_prog_lines, vbo_lines, 'in_pos')
                self._gl_prog_lines['u_color'].value = (0.0, 0.0, 0.0, 1.0)
                vao_lines.render(mode=moderngl.LINES)
                vao_lines.release()
                vbo_lines.release()

            # 2) Draw particles as points.
            # Highlight in-view particles as violet and others as red.
            particle_positions_ndc = []
            particle_positions_ndc_in_view = []
            num_to_draw = min(100, int(len(self.particles))) if hasattr(self, 'particles') and self.particles is not None else 0
            if num_to_draw > 0:
                for i in range(num_to_draw):
                    particle_pos = self.particles[i]
                    if is_egocentric and (not self.in_same_room(self.position, particle_pos)):
                        continue
                    if OPEN_WORLD and np.linalg.norm(particle_pos - np.array([-10., -10.])) <= 0.3:
                        continue
                    px, py = world_to_pixel(particle_pos)
                    x, y = self._to_ndc_from_pixel(px, py, width, height)
                    if self.is_in_view(particle_pos):
                        particle_positions_ndc_in_view.extend([x, y])
                    else:
                        particle_positions_ndc.extend([x, y])
                if len(particle_positions_ndc) > 0:
                    vbo_pts = ctx.buffer(np.asarray(particle_positions_ndc, dtype='f4').tobytes())
                    vao_pts = ctx.simple_vertex_array(self._gl_prog_points, vbo_pts, 'in_pos')
                    self._gl_prog_points['u_point_size'].value = float(circle_radius_px_small * 2.0)
                    # Red
                    self._gl_prog_points['u_color'].value = (1.0, 0.0, 0.0, 1.0)
                    vao_pts.render(mode=moderngl.POINTS)
                    vao_pts.release()
                    vbo_pts.release()
                if len(particle_positions_ndc_in_view) > 0:
                    vbo_pts2 = ctx.buffer(np.asarray(particle_positions_ndc_in_view, dtype='f4').tobytes())
                    vao_pts2 = ctx.simple_vertex_array(self._gl_prog_points, vbo_pts2, 'in_pos')
                    self._gl_prog_points['u_point_size'].value = float(circle_radius_px_small * 2.0)
                    # Violet (160,0,255)
                    self._gl_prog_points['u_color'].value = (0.627, 0.0, 1.0, 1.0)
                    vao_pts2.render(mode=moderngl.POINTS)
                    vao_pts2.release()
                    vbo_pts2.release()

            # 2b) Draw noninteractive grid objects (egocentric view only)
            # 3) Translucent view circle centered at agent (yellow, alpha=0.5)
            if is_egocentric or (not getattr(self, 'hide_position_in_fullview', False)):
                px, py = world_to_pixel(self.position)
                x, y = self._to_ndc_from_pixel(px, py, width, height)
                vbo_view = ctx.buffer(np.asarray([x, y], dtype='f4').tobytes())
                vao_view = ctx.simple_vertex_array(self._gl_prog_points, vbo_view, 'in_pos')
                self._gl_prog_points['u_point_size'].value = float(view_circle_radius_px * 2.0)
                self._gl_prog_points['u_color'].value = (1.0, 1.0, 0.0, 0.5)
                vao_view.render(mode=moderngl.POINTS)
                vao_view.release()
                vbo_view.release()

            # 4) Agent (blue)
            vbo_agent = ctx.buffer(np.asarray([x, y], dtype='f4').tobytes())
            vao_agent = ctx.simple_vertex_array(self._gl_prog_points, vbo_agent, 'in_pos')
            self._gl_prog_points['u_point_size'].value = float(circle_radius_px_small * 2.0)
            self._gl_prog_points['u_color'].value = (0.0, 0.0, 1.0, 1.0)
            vao_agent.render(mode=moderngl.POINTS)
            vao_agent.release()
            vbo_agent.release()

            # 4b) Initial pose (purple) in non-egocentric view
            if (not is_egocentric) and hasattr(self, 'init_position') and self.init_position is not None:
                ipx, ipy = world_to_pixel(self.init_position)
                ix, iy = self._to_ndc_from_pixel(ipx, ipy, width, height)
                vbo_init = ctx.buffer(np.asarray([ix, iy], dtype='f4').tobytes())
                vao_init = ctx.simple_vertex_array(self._gl_prog_points, vbo_init, 'in_pos')
                self._gl_prog_points['u_point_size'].value = float(circle_radius_px_small * 2.0)
                self._gl_prog_points['u_color'].value = (0.0, 1.0, 1.0, 1.0)
                vao_init.render(mode=moderngl.POINTS)
                vao_init.release()
                vbo_init.release()

            # 5) Target (green if within 2.0 and egocentric)
            if np.linalg.norm(self.position - self.target) < 2.0 and is_egocentric:
                tx, ty = world_to_pixel(self.target + self.target_offset)
                gx, gy = self._to_ndc_from_pixel(tx, ty, width, height)
                vbo_t = ctx.buffer(np.asarray([gx, gy], dtype='f4').tobytes())
                vao_t = ctx.simple_vertex_array(self._gl_prog_points, vbo_t, 'in_pos')
                self._gl_prog_points['u_point_size'].value = float(circle_radius_px_small * 2.0)
                self._gl_prog_points['u_color'].value = (0.0, 1.0, 0.0, 1.0)
                vao_t.render(mode=moderngl.POINTS)
                vao_t.release()
                vbo_t.release()

            # 6) Midpoint (orange) if visible criteria (match pygame: always in fullroom; in egocentric only if same room)
            if OPEN_WORLD and (not is_egocentric or self.in_same_room(self.position, self.midpoint)):
                mx, my = world_to_pixel(self.midpoint)
                ox, oy = self._to_ndc_from_pixel(mx, my, width, height)
                vbo_m = ctx.buffer(np.asarray([ox, oy], dtype='f4').tobytes())
                vao_m = ctx.simple_vertex_array(self._gl_prog_points, vbo_m, 'in_pos')
                self._gl_prog_points['u_point_size'].value = float(circle_radius_px_small * 2.0)
                self._gl_prog_points['u_color'].value = (1.0, 0.647, 0.0, 1.0)
                vao_m.render(mode=moderngl.POINTS)
                vao_m.release()
                vbo_m.release()

            # Read back RGB
            data = fbo.read(components=3, alignment=1)
            img = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3))
            # Flip vertically to match pygame's top-left origin
            img = np.flip(img, axis=0)
            return img
        except Exception:
            return None
    
    def compute_stats_dict(self):
        return {'is_ever_success': 1.0 if self.is_ever_success else 0.0,
                'has_seen_target': self.has_seen_target}

    def wall_collides_after_action(self, incr, ang_incr, grip_incr):
        #for wall in self.walls:
        if self.in_same_room(self.position, self.position+incr):
            return False # don't check for collisions if you know you're staying in the same room
        if self.in_clearance_region(self.position, self.position+incr):
            return False # don't check for collisions if you're in the clearance region
            
        # gripper collision stuff, no longer relevant.
        # self.curr_angle += ang_incr
        # grip_endpoints = self.get_gripper_endpoints(grip_incr)
        # grip_lines = [
        #     LineString([self.position + incr, self.position + incr + grip_endpoints[0]]), 
        #     LineString([self.position + incr + grip_endpoints[1], self.position + incr + grip_endpoints[2]]), 
        #     LineString([self.position + incr + grip_endpoints[1], self.position + incr + grip_endpoints[3]]), 
        #     LineString([self.position + incr + grip_endpoints[2], self.position + grip_endpoints[4]])
        # ]

        # for wall in self.walls:
        #     for grip_line in grip_lines:
        #         if grip_line.intersects(LineString(wall)):
        #             self.curr_angle -= ang_incr
        #             return True
        # self.curr_angle -= ang_incr
        return True

    def reset_to_state(self, state):
        self.t = 0
        # Decode fixed sizes
        num_particles = 5000
        num_explore = 16
        base_len = 6
        particles_flat_len = num_particles * 2
        mask_len = num_particles

        # Core positions
        self.position = state[0:2]
        self.init_position = np.array(self.position, copy=True)
        self.target = state[2:4]
        self.midpoint = state[4:6]
        self.past_obs = np.ones(OBS_DIM,) * -1.
        self.curr_state[:2] = self.position
        self.curr_state[3] = state[3]
        
        # Seen explore flags
        explore_start = base_len
        explore_end = explore_start + num_explore
        self.seen_explore_locations = state[explore_start:explore_end].astype(bool)

        # Particles (always taken from the tail for legacy compatibility)
        self.particles = state[-particles_flat_len:].reshape(num_particles, 2)

        # Seen particle mask (if present, otherwise initialize to zeros)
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
        rot_mat = np.array([[np.cos(-self.curr_angle), -np.sin(-self.curr_angle)], [np.sin(-self.curr_angle), np.cos(-self.curr_angle)]])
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
        return np.concatenate([self.position, self.target, self.midpoint, np.array([1.0 if self.seen_explore_locations[i] else 0.0 for i in range(len(self.explore_locations))]), seen_mask_as_float, self.particles.flatten()])
    
    def is_success(self):
        return bool(np.linalg.norm(self.position - self.target) < 0.5 or ((np.linalg.norm(self.target - np.array([-10., -10.])) < 0.5 and self.seen_particle_mask.mean() >= 0.475)) and np.linalg.norm(self.position - self.midpoint) < 0.5)

    def get_cond_dict(self):
        return {
            'navigate_to_vantage_and_observe': {
                'pre': lambda hl_param: np.min(np.linalg.norm(self.particles[~self.seen_particle_mask] - self.position - hl_param, axis=1)) < 0.3 if np.any(~self.seen_particle_mask) else False,
                'post': lambda prev_hl_param, prev_state, hl_param: np.linalg.norm(hl_param) < 0.5,
            },
            'navigate_to_found_target': {
                'pre': lambda hl_param: self.is_in_view(self.target) and self.in_same_room(self.position, self.target),
                'post': lambda prev_hl_param, prev_state, hl_param: np.linalg.norm(self.position - self.target) < 0.5,
            },
            'navigate_to_unfound_target': {
                'pre': lambda hl_param: np.mean(self.seen_particle_mask) >= 0.475 and self.in_same_room(self.position, self.midpoint),
                'post': lambda prev_hl_param, prev_state, hl_param: np.linalg.norm(self.position - self.midpoint) < 0.5,
            },
            'navigate_to_other_room': {
                'pre': lambda hl_param: len([p for p in self.particles[~self.seen_particle_mask] if self.in_same_room(self.position, p)]) <= 0.1 * len([p for p in self.particles if self.in_same_room(self.position, p)]) or self.has_seen_target,
                'post': lambda prev_hl_param, prev_state, hl_param: not self.in_same_room(self.position, prev_state[:2]) 
                            and (np.linalg.norm(self.position - np.array([7.0, 4.0])) < 0.5 if self.in_same_room(self.position, np.array([7.0, 4.0])) else np.linalg.norm(self.position - np.array([9.0, 4.0])) < 0.5),
            },
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        # Drop non-picklable pygame Surfaces; they will be recreated lazily
        state['_screen'] = None
        state['_particle_surface'] = None
        state['_cone_surface'] = None
        state['_tile_surface'] = None
        # Drop OpenGL objects (not picklable)
        for gl_attr in ('_gl_ctx', '_gl_fbo', '_gl_prog_points', '_gl_prog_lines', '_gl_vao_points', '_gl_vao_lines', '_gl_vbo_points', '_gl_vbo_lines'):
            if gl_attr in state:
                state[gl_attr] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Surfaces are recreated lazily on first render

    def _ensure_surfaces(self):
        if getattr(self, '_screen', None) is None:
            if not pygame.get_init():
                pygame.init()
            self.sq_height = getattr(self, 'sq_height', 64.)
            self.edge_width = getattr(self, 'edge_width', 2.)
            wh = (int(self.sq_height), int(self.sq_height))
            self._screen = pygame.Surface(wh)
            self._particle_surface = pygame.Surface(wh, pygame.SRCALPHA)
            self._cone_surface = pygame.Surface(wh, pygame.SRCALPHA)
            self._tile_surface = pygame.Surface(wh, pygame.SRCALPHA)

    def close(self):
        for attr in ("_screen", "_particle_surface", "_cone_surface", "_tile_surface"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        # Release GL resources
        for res_attr in ("_gl_vao_points", "_gl_vao_lines", "_gl_vbo_points", "_gl_vbo_lines", "_gl_prog_points", "_gl_prog_lines", "_gl_fbo"):
            obj = getattr(self, res_attr, None)
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
                setattr(self, res_attr, None)
        if getattr(self, '_gl_ctx', None) is not None:
            try:
                self._gl_ctx.release()
            except Exception:
                pass
            self._gl_ctx = None

class FloorplanEnvTworoomSixMode(FloorplanEnvTworoom):
    def reset(self, seed=None):
        self.t = 0
        rand1 = np.random.rand(2,)
        # Choose a room (0 or 1) and spawn in its interior
        room_choice = np.random.choice([0, 1])
        if room_choice == 0:
            # Room 1 interior bounds: [1, 7] x [1, 7]
            rand1[0] = 1.0 + rand1[0] * 6.0
            rand1[1] = 1.0 + rand1[1] * 6.0
        else:
            # Room 2 interior bounds: [9, 15] x [1, 7]
            rand1[0] = 9.0 + rand1[0] * 6.0
            rand1[1] = 1.0 + rand1[1] * 6.0

        # Define the two rooms
        room1_bounds = ([1., 1.], [7., 7.])
        room2_bounds = ([9., 1.], [15., 7.])

        # Create 6 means; each independently assigned to a room with 50% probability (≈3 per room on average)
        means = []
        for _ in range(6):
            which = np.random.choice([0, 1])
            if which == 0:
                means.append(np.random.uniform(room1_bounds[0], room1_bounds[1]))
            else:
                means.append(np.random.uniform(room2_bounds[0], room2_bounds[1]))
        means = np.array(means)
        rand_mid = np.random.rand(2,) * np.array([16.0, 8.0])

        # Sample from mixture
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
                samps.append(np.array([-10., -10.])) # add unviewable particles for open world
            samps = np.array(samps)
        else:
            loc_samples = 5000
            samps = []
            for _ in range(loc_samples):
                mode_idx = np.random.randint(0, len(means))
                sample = np.random.normal(means[mode_idx], 0.25, size=(2,))
                samps.append(sample)
            samps = np.array(samps)

        rand2 = samps[np.random.randint(0, samps.shape[0])]  # where the target will go -- which of these targets is valid

        print('Target at: ', rand2)

        self.max_violation = 0.0
        self.position = rand1
        self.init_position = np.array(self.position, copy=True)
        self.target = rand2
        self.target_offset = np.array([0.0,0.0])
        self.midpoint = rand_mid
        self.obstacle = np.random.rand(2,) * 5.0
        self.has_grasped = False
        rot_mat_inv = np.array([[np.cos(-self.curr_angle), -np.sin(-self.curr_angle)], [np.sin(-self.curr_angle), np.cos(-self.curr_angle)]])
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
        self.curr_state[3] = 0.2
        self.curr_state[4:6] = self.target_offset + self.target
        self.constraint_viol = False
        self.closest_distance = np.linalg.norm(self.target - self.position)
        self.has_seen_midpoint = False

        self.particles = samps
        self.num_particles = int(self.particles.shape[0])
        self.seen_particle_mask = np.zeros(self.num_particles, dtype=bool)
        self.build_particle_waypoint_path()

        # Per-episode floor tiling colors (shared across egocentric + full views)
        self._reset_floor_tile_colors()

        return np.concatenate([self.compute_observation()]), {}

class FloorplanEnvTworoomIcon(FloorplanEnvTworoom):
    """
    128x128 variant that overlays a 16x16 colored silhouette at the target in egocentric view.
    Silhouettes are read from a .mat file key 'X' where X[i] is a 1/0 mask.
    The dataset is cached once per path. Preference is to access lazily via h5py
    (low RAM). If that fails, fall back to SciPy loadmat (loads into RAM once).

    Provide the MAT path via icon_mat_path or OPENTAMP_ICON_MAT_PATH.
    """

    _ICON_SRC_TYPE = None  # 'h5' or 'mem'
    _ICON_MEM_X = None
    _ICON_H5_PATH = None
    _ICON_H5_SHAPE = None
    # Caches for labels and names (small; safe to keep in memory)
    _ICON_MEM_Y = None
    _ICON_MEM_CLASSNAMES = None
    # Precomputed eligible indices (by class name)
    _ELIGIBLE = None
    # Mapping from dataset label index -> position in DISTINGUISHABLE_CLASS_LIST
    _AUG_LABEL_TO_POS = None

    DISTINGUISHABLE_CLASS_LIST = [
        'anchor',
        'brontosaurus',
        'ceiling fan',
        'dolphin',
        'lamp',
        'saxophone',
        'scorpion',
        'sea horse',
        'starfish',
        'umbrella',
        'gramophone',
        'grand piano',
        'car side'
    ]

    def __init__(self, use_waypoint_reward: bool = False, render_backend: str = 'pygame', icon_mat_path: str = "caltech101_silhouettes_16.mat"):
        super().__init__(use_waypoint_reward=use_waypoint_reward, render_backend=render_backend)

        # Upgrade render resolution to 128x128 and recreate pygame Surfaces
        self.sq_height = 64.
        self.edge_width = getattr(self, 'edge_width', 2.)
        wh = (int(self.sq_height), int(self.sq_height))
        self._screen = pygame.Surface(wh)
        self._particle_surface = pygame.Surface(wh, pygame.SRCALPHA)
        self._cone_surface = pygame.Surface(wh, pygame.SRCALPHA)

        # Update observation space to match new resolution
        if IS_TWOIM:
            obs_dim = 2 * 3 * int(self.sq_height) * int(self.sq_height) + len(self.DISTINGUISHABLE_CLASS_LIST)
        else:
            obs_dim = 3 * int(self.sq_height) * int(self.sq_height) + len(self.DISTINGUISHABLE_CLASS_LIST)
        self.observation_space = spaces.Box(
            low=np.array([-10.0] * obs_dim, dtype=np.float32),
            high=np.array([10.0] * obs_dim, dtype=np.float32),
            shape=(obs_dim,),
            dtype=np.float32,
        )
        self.past_obs = np.ones(obs_dim,) * -1.

        # MAT dataset path
        self.icon_mat_path = icon_mat_path or os.environ.get('OPENTAMP_ICON_MAT_PATH', None)

        # Initialize icon data source once per path
        cls = self.__class__
        if self.icon_mat_path is not None and (cls._ICON_SRC_TYPE is None or cls._ICON_H5_PATH != self.icon_mat_path):
            # Prefer h5py (lazy, low RAM)
            try:
                import h5py  # type: ignore
                with h5py.File(self.icon_mat_path, 'r') as f:
                    X = f['X']
                    cls._ICON_H5_SHAPE = X.shape
                    # Also cache labels and classnames (small)
                    try:
                        Y = np.array(f['Y']).squeeze()
                        cls._ICON_MEM_Y = Y
                    except Exception:
                        cls._ICON_MEM_Y = None
                    try:
                        cn = f['classnames']
                        names = []
                        # Handle cellstr-like 1 x C references
                        if len(cn.shape) == 2 and cn.shape[0] == 1:
                            C = cn.shape[1]
                            for j in range(C):
                                ref = cn[0, j]
                                node = f[ref]
                                arr = node[()]
                                try:
                                    # numeric char codes
                                    s = ''.join(chr(int(x)) for x in np.array(arr).ravel())
                                except Exception:
                                    # bytes
                                    s = bytes(arr).decode('utf-8', errors='ignore')
                                names.append(s)
                        else:
                            # Fallback best-effort
                            for j in range(cn.shape[0]):
                                ref = cn[j] if len(cn.shape) == 1 else cn[j, 0]
                                node = f[ref]
                                arr = node[()]
                                try:
                                    s = ''.join(chr(int(x)) for x in np.array(arr).ravel())
                                except Exception:
                                    s = bytes(arr).decode('utf-8', errors='ignore')
                                names.append(s)
                        cls._ICON_MEM_CLASSNAMES = names
                    except Exception:
                        cls._ICON_MEM_CLASSNAMES = None
                cls._ICON_SRC_TYPE = 'h5'
                cls._ICON_H5_PATH = self.icon_mat_path
                cls._ICON_MEM_X = None
            except Exception:
                # Fallback: SciPy (loads into RAM once)
                try:
                    from scipy.io import loadmat  # type: ignore
                    mat = loadmat(self.icon_mat_path, squeeze_me=True, struct_as_record=False)
                    X = mat.get('X', None)
                    if X is None:
                        raise KeyError("Key 'X' not found in MAT file")
                    cls._ICON_SRC_TYPE = 'mem'
                    cls._ICON_MEM_X = X
                    cls._ICON_H5_PATH = None
                    cls._ICON_H5_SHAPE = getattr(X, 'shape', None)
                    # Cache labels and names
                    cls._ICON_MEM_Y = mat.get('Y', None)
                    cn = mat.get('classnames', None)
                    if cn is not None:
                        try:
                            # Convert MATLAB cell array to list of strings
                            names = [str(x) if isinstance(x, str) else ''.join(x.tolist()) for x in cn.squeeze().tolist()]
                        except Exception:
                            names = [str(x) for x in np.array(cn).ravel().tolist()]
                        cls._ICON_MEM_CLASSNAMES = names
                    else:
                        cls._ICON_MEM_CLASSNAMES = None
                except Exception as exc:
                    print(f"Warning: Failed to set up icon dataset from {self.icon_mat_path}: {exc}")

        # Selected icon index and cached one-hot for current episode
        self._icon_index = None
        self._icon_onehot = None
        self.distractor_position = np.array([-10., -10.])
        self._distractor_index = -1

        # Precompute eligible indices once per process (fast random sampling on reset)
        try:
            self.__class__._build_eligible_once()
        except Exception:
            pass

    @staticmethod
    def _pick_contrasting_color_to_red() -> tuple:
        # Choose a bright color far from red (255,0,0)
        # for _ in range(10):
        #     r = np.random.randint(0, 256)
        #     g = np.random.randint(100, 256)
        #     b = np.random.randint(100, 256)
        #     dist = np.sqrt((r - 255) ** 2 + (g - 0) ** 2 + (b - 0) ** 2)
        #     if dist > 220:
        #         return (int(r), int(g), int(b))
        return (0, 255, 0) # for now just return green 

    @staticmethod
    def _reshape_mask_to_16x16(arr) -> np.ndarray:
        flat = np.asarray(arr).astype(float).ravel()
        if flat.size < 256:
            pad = np.zeros(256 - flat.size, dtype=float)
            flat = np.concatenate([flat, pad], axis=0)
        flat = flat[:256]
        mask = flat.reshape(16, 16).T
        mask = (mask > 0.5).astype(np.uint8)
        return 1 - mask

    @classmethod
    def _get_icon_vector(cls, idx: int):
        if cls._ICON_SRC_TYPE == 'mem' and cls._ICON_MEM_X is not None:
            try:
                return cls._ICON_MEM_X[idx]
            except Exception:
                idx = idx % cls._ICON_MEM_X.shape[0]
                return cls._ICON_MEM_X[idx]
        if cls._ICON_SRC_TYPE == 'h5' and cls._ICON_H5_PATH is not None:
            try:
                import h5py  # type: ignore
                with h5py.File(cls._ICON_H5_PATH, 'r') as f:
                    X = f['X']
                    n = X.shape[0]
                    idx2 = idx % n
                    return X[idx2]
            except Exception:
                return None
        return None

    @classmethod
    def _get_icon_onehot(cls, idx: int):
        # Ensure mapping ready
        cls._build_aug_mapping_once()
        # One-hot over DISTINGUISHABLE_CLASS_LIST only
        onehot = np.zeros(len(cls.DISTINGUISHABLE_CLASS_LIST), dtype=np.float32)
        if cls._ICON_MEM_Y is None or cls._AUG_LABEL_TO_POS is None:
            return onehot
        try:
            y_val = int(np.asarray(cls._ICON_MEM_Y).astype(int).ravel()[idx])
        except Exception:
            return onehot
        # Normalize to 0-based if needed
        if y_val >= 1 and len(cls._ICON_MEM_CLASSNAMES or []) > 0 and y_val <= len(cls._ICON_MEM_CLASSNAMES):
            y_val = y_val - 1
        pos = cls._AUG_LABEL_TO_POS.get(int(y_val), None)
        if pos is not None and 0 <= pos < onehot.shape[0]:
            onehot[pos] = 1.0
        return onehot

    @classmethod
    def _normalize_name(cls, s: str) -> str:
        try:
            import re
            s2 = ''.join(ch.lower() if ch.isalnum() else ' ' for ch in str(s))
            s2 = re.sub(r"\s+", " ", s2).strip()
            return s2
        except Exception:
            return str(s).lower().strip()

    @classmethod
    def _load_caches_if_needed(cls, path: str):
        # Ensure dataset caches are present in this process (spawn-safe)
        if (cls._ICON_MEM_Y is not None and cls._ICON_MEM_CLASSNAMES is not None and
            (cls._ICON_SRC_TYPE == 'mem' or (cls._ICON_SRC_TYPE == 'h5' and cls._ICON_H5_PATH == path))):
            return
        if path is None:
            return
        try:
            import h5py  # type: ignore
            with h5py.File(path, 'r') as f:
                # Minimal: record shapes and small arrays
                if 'X' in f:
                    cls._ICON_H5_SHAPE = f['X'].shape
                try:
                    cls._ICON_MEM_Y = np.array(f['Y']).squeeze()
                except Exception:
                    cls._ICON_MEM_Y = None
                try:
                    cn = f['classnames']
                    names = []
                    if len(cn.shape) == 2 and cn.shape[0] == 1:
                        C = cn.shape[1]
                        for j in range(C):
                            ref = cn[0, j]
                            node = f[ref]
                            arr = node[()]
                            try:
                                s = ''.join(chr(int(x)) for x in np.array(arr).ravel())
                            except Exception:
                                s = bytes(arr).decode('utf-8', errors='ignore')
                            names.append(s)
                    else:
                        for j in range(cn.shape[0]):
                            ref = cn[j] if len(cn.shape) == 1 else cn[j, 0]
                            node = f[ref]
                            arr = node[()]
                            try:
                                s = ''.join(chr(int(x)) for x in np.array(arr).ravel())
                            except Exception:
                                s = bytes(arr).decode('utf-8', errors='ignore')
                            names.append(s)
                    cls._ICON_MEM_CLASSNAMES = names
                except Exception:
                    cls._ICON_MEM_CLASSNAMES = None
            cls._ICON_SRC_TYPE = 'h5'
            cls._ICON_H5_PATH = path
            cls._ICON_MEM_X = None
        except Exception:
            try:
                from scipy.io import loadmat  # type: ignore
                mat = loadmat(path, squeeze_me=True, struct_as_record=False)
                X = mat.get('X', None)
                if X is not None:
                    cls._ICON_MEM_X = X
                    cls._ICON_SRC_TYPE = 'mem'
                    cls._ICON_H5_PATH = None
                    cls._ICON_H5_SHAPE = getattr(X, 'shape', None)
                cls._ICON_MEM_Y = mat.get('Y', None)
                cn = mat.get('classnames', None)
                if cn is not None:
                    try:
                        names = [str(x) if isinstance(x, str) else ''.join(x.tolist()) for x in cn.squeeze().tolist()]
                    except Exception:
                        names = [str(x) for x in np.array(cn).ravel().tolist()]
                    cls._ICON_MEM_CLASSNAMES = names
                else:
                    cls._ICON_MEM_CLASSNAMES = None
            except Exception:
                pass

    @classmethod
    def _build_eligible_once(cls):
        if cls._ELIGIBLE is not None:
            return
        if cls._ICON_MEM_Y is None or cls._ICON_MEM_CLASSNAMES is None:
            cls._ELIGIBLE = np.array([], dtype=int)
            return
        y = np.asarray(cls._ICON_MEM_Y).astype(int).ravel()
        # Convert 1-based to 0-based if needed
        if y.size > 0 and y.min() >= 1 and y.max() <= len(cls._ICON_MEM_CLASSNAMES):
            y = y - 1
        # Normalize names for robust matching
        allowed = set(cls._normalize_name(n) for n in cls.DISTINGUISHABLE_CLASS_LIST)
        norm_names = [cls._normalize_name(n) for n in cls._ICON_MEM_CLASSNAMES]
        eligible = []
        for i, ci in enumerate(y.tolist()):
            try:
                name = norm_names[int(ci)]
            except Exception:
                continue
            if name in allowed:
                eligible.append(i)
        cls._ELIGIBLE = np.array(eligible, dtype=int)

    @classmethod
    def _build_aug_mapping_once(cls):
        # Build mapping from dataset label index to position within DISTINGUISHABLE_CLASS_LIST
        if cls._AUG_LABEL_TO_POS is not None:
            return
        cls._AUG_LABEL_TO_POS = {}
        if cls._ICON_MEM_CLASSNAMES is None:
            return
        # Normalize dataset classnames
        norm_names = [cls._normalize_name(n) for n in cls._ICON_MEM_CLASSNAMES]
        # Normalize distinguishable list
        aug_names = [cls._normalize_name(n) for n in cls.DISTINGUISHABLE_CLASS_LIST]
        # Create mapping from dataset label -> pos (first match wins)
        for pos, aug_name in enumerate(aug_names):
            try:
                label_idx = norm_names.index(aug_name)
                cls._AUG_LABEL_TO_POS[int(label_idx)] = int(pos)
            except ValueError:
                continue

    def _choose_eligible_icon_index(self):
        # Ensure dataset caches exist in this process
        self.__class__._load_caches_if_needed(self.icon_mat_path)
        # Use precomputed eligible set for fast sampling (build if needed)
        self.__class__._build_eligible_once()
        pool = self.__class__._ELIGIBLE
        if not isinstance(pool, np.ndarray) or pool.size == 0:
            # Retry build after ensuring caches
            self.__class__._ELIGIBLE = None
            self.__class__._build_eligible_once()
            pool = self.__class__._ELIGIBLE
        if isinstance(pool, np.ndarray) and pool.size > 0:
            return int(np.random.choice(pool))
        # Fallback: sample any index from dataset
        n = 0
        try:
            if self.__class__._ICON_MEM_Y is not None:
                n = int(np.asarray(self.__class__._ICON_MEM_Y).shape[0])
            elif self.__class__._ICON_MEM_X is not None:
                n = int(self.__class__._ICON_MEM_X.shape[0])
            elif self.__class__._ICON_H5_SHAPE is not None:
                n = int(self.__class__._ICON_H5_SHAPE[0])
        except Exception:
            n = 0
        if n <= 0:
            print("Warning: Icon dataset size unknown; defaulting to index 0")
            return 0
        print("Warning: No eligible icon indices found; using random index from full set")
        return int(np.random.randint(0, n))

    def _overlay_icon_on_image(self, image: np.ndarray, center_px: tuple, color: tuple, idx: int = None) -> None:
        H, W, _ = image.shape
        icon_size = 16
        half = icon_size // 2
        cx, cy = int(center_px[0]), int(center_px[1])
        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(W, cx - half + icon_size)
        y1 = min(H, cy - half + icon_size)
        if x0 >= x1 or y0 >= y1:
            return

        # Choose icon vector
        if idx is None:
            # Fallback to random if not set
            Xshape0 = None
            if self.__class__._ICON_SRC_TYPE == 'mem' and self.__class__._ICON_MEM_X is not None:
                Xshape0 = getattr(self.__class__._ICON_MEM_X, 'shape', (0,))[0]
            elif self.__class__._ICON_SRC_TYPE == 'h5' and self.__class__._ICON_H5_SHAPE is not None:
                Xshape0 = self.__class__._ICON_H5_SHAPE[0]
            num_icons = int(Xshape0) if Xshape0 else 1000
            idx_use = np.random.randint(0, max(1, num_icons))
        else:
            idx_use = int(idx)

        icon_raw = self.__class__._get_icon_vector(idx_use)
        if icon_raw is None:
            return
        mask16 = self._reshape_mask_to_16x16(icon_raw)

        # Adjust for borders
        mx0 = 0 if cx - half >= 0 else -(cx - half)
        my0 = 0 if cy - half >= 0 else -(cy - half)
        mx1 = mx0 + (x1 - x0)
        my1 = my0 + (y1 - y0)
        submask = mask16[my0:my1, mx0:mx1]

        region = image[y0:y1, x0:x1]
        if region.size == 0:
            return
        m = submask.astype(bool)
        if m.any():
            region[m] = np.array(color, dtype=np.uint8)

    def render_subimage(self, mode='rgb', is_egocentric=True):
        if self.render_backend == 'opengl':
            img = self._render_opengl(is_egocentric=is_egocentric)
            if img is not None:
                return img
            # Fallback to pygame if GL unavailable
            # Switch to pygame for subsequent renders to avoid repeated attempts
            self.render_backend = 'pygame'
        pygame.event.pump()
        
        ## simply do the environment with an added dot for the current location of the objcet
        self._ensure_surfaces()
        sq_height = self.sq_height
        width, height = int(sq_height), int(sq_height)
        screen = self._screen

        edge_width = self.edge_width

        # Set up colors
        black = (0, 0, 0)
        white = (255, 255, 255)
        red = (255, 0, 0)
        green = (0, 255, 0)
        blue = (0, 0, 255)
        neon_blue = (0, 255, 255)
        orange = (255, 165, 0)
        violet = (160, 0, 255)
        yellow_translucent = (255, 255, 0, 0.5 * 256)  # RGBA with alpha for translucency
        gray = (120, 120, 120)

        # Fill background
        # Draw circles
        # for i in range(1):
        screen.fill(white)
        # Floor tiling background (per-episode colors), drawn before walls/objects.
        self._draw_floor_tiling_pygame(screen, sq_height, edge_width, is_egocentric=is_egocentric)
        if is_egocentric:
            circle_radius = 10.
        else:
            circle_radius = 4.
        pixel_obstacle = tuple(self.get_pixel_position(self.obstacle, sq_height, edge_width, is_egocentric))
        pixel_target = tuple(self.get_pixel_position(self.target+self.target_offset, sq_height, edge_width, is_egocentric))
        pixel_position = tuple(self.get_pixel_position(self.position, sq_height, edge_width, is_egocentric))
        pixel_midpoint = tuple(self.get_pixel_position(self.midpoint, sq_height, edge_width, is_egocentric))
        pixel_init = None
        if hasattr(self, 'init_position') and self.init_position is not None:
            pixel_init = tuple(self.get_pixel_position(self.init_position, sq_height, edge_width, is_egocentric))
        circle_positions = {
            "red": pixel_obstacle,
            "green": pixel_target,
            "blue": pixel_position,
            "orange": pixel_midpoint
        }

        for wall in self.walls:
            interior = sq_height - 2 * edge_width
            if is_egocentric:
                pygame.draw.line(screen, black, tuple((wall[0] - self.position + np.array([2., 2.])) * interior/4 + edge_width), tuple((wall[1] - self.position + np.array([2., 2.])) * interior/4 + edge_width), 6 if sq_height == 64 else 12)
            else:
                pygame.draw.line(screen, black, tuple((wall[0] + np.array([0., 4.])) * interior/16 + edge_width), tuple((wall[1] + np.array([0., 4.])) * interior/16 + edge_width), 2 if sq_height == 64 else 4)

        # pygame.draw.circle(screen, red, circle_positions["red"], circle_radius)
        
        # Draw the first 100 particles as very faint dots
        particle_color_unseen = (128, 128, 128)  # Gray with low alpha for faintness
        particle_color_seen = (255, 165, 150)  # Orange with low alpha for faintness
        particle_surface = self._particle_surface  # Reuse
        particle_surface.fill((0, 0, 0, 0))  # Clear with full transparency

        pixel_particles = []
        for i in range(min(100, len(self.particles))):
            particle_pos = self.particles[i]
            pixel_particle = tuple(self.get_pixel_position(particle_pos, sq_height, edge_width, is_egocentric))

            # Draw small circles for particles with radius 2
            if not is_egocentric or self.in_same_room(self.position, particle_pos):
                if not OPEN_WORLD or np.linalg.norm(particle_pos - np.array([-10., -10.])) > 0.3:
                    # Highlight particles that are actually "in view"
                    # (same-room + within view_radius) in violet (high contrast vs red & green).
                    if self.is_in_view(particle_pos):
                        pygame.draw.circle(particle_surface, violet, pixel_particle, 1.)
                    else:
                        pygame.draw.circle(particle_surface, red, pixel_particle, 1.)
            # else:
            #     pygame.draw.circle(particle_surface, particle_color_unseen, pixel_particle, circle_radius)
            pixel_particles.append(pixel_particle)

        pixel_particles = np.stack(pixel_particles)

        if pixel_particles.shape[0] > 0:
            avg_pixel_pos = tuple(map(int, np.mean(pixel_particles, axis=0)))
            # pygame.draw.circle(particle_surface, particle_color, avg_pixel_pos, 2)
        
        # Blit the particle surface onto the main screen
        screen.blit(particle_surface, (0, 0))

        # grip_endpoints = self.get_gripper_endpoints()
        # pygame.draw.line(screen, black, circle_positions["blue"], circle_positions["blue"] + grip_endpoints[0] * (232/5), 2)
        # pygame.draw.line(screen, black, circle_positions["blue"] + grip_endpoints[2] * (232/5), circle_positions["blue"] + grip_endpoints[1] * (232/5), 2)
        # pygame.draw.line(screen, black, circle_positions["blue"] + grip_endpoints[1] * (232/5), circle_positions["blue"] + grip_endpoints[3] * (232/5), 2)
        # pygame.draw.line(screen, black, circle_positions["blue"] + grip_endpoints[2] * (232/5), circle_positions["blue"] + grip_endpoints[4] * (232/5), 2)
        # Draw a translucent, rounded yellow cone from the blue circle
        ang1 = -self.curr_angle  - np.pi/4
        ang2 = -self.curr_angle  + np.pi/4

        cone_surface = self._cone_surface  # Reuse
        cone_surface.fill((0, 0, 0, 0))  # Clear with full transparency
        arc_center = circle_positions["blue"]  # Center of the cone (at the blue circle)
        arc_radius = 2 * ((sq_height - 2 * edge_width)/4)  # Radius of the arc for the cone effect
        # start_angle = -np.pi / 4  # 30 degrees in radians
        # end_angle = np.pi / 4     # -45 to 45 degrees for a 90-degree arc

        # # Draw the arc
        # pygame.draw.arc(cone_surface, yellow_translucent, 
        #                 (arc_center[0] - arc_radius, arc_center[1] - arc_radius, arc_radius * 2, arc_radius * 2),
        #                 ang1, ang2, 2 * (232//5))  # Thickness of 50 pixels for the cone width

        # Draw a translucent circle with radius 2
        if is_egocentric:
            circle_radius = 2 * ((sq_height - 2 * edge_width)/4)  # Radius of 2 in game units
            pygame.draw.circle(cone_surface, yellow_translucent, 
                            arc_center, circle_radius)
        else:
            circle_radius = 2 * ((sq_height - 2 * edge_width)/16)  # Radius of 2 in game units
            pygame.draw.circle(cone_surface, yellow_translucent, 
                            arc_center, circle_radius)
        
        if is_egocentric:
            circle_radius = 8.
        else:
            circle_radius = 3.

        # if np.linalg.norm(self.position - self.target) < 2.0 and is_egocentric:
        #     pixel_target = tuple(self.get_pixel_position(self.target + self.target_offset, self.sq_height, self.edge_width, is_egocentric))
        #     color = self._pick_contrasting_color_to_red()
        #     self._overlay_icon_on_image(screen, pixel_target, color, idx=self._icon_index)

        # pygame.draw.circle(screen, orange, circle_positions["orange"], circle_radius * 1.5)
        pygame.draw.circle(screen, blue, circle_positions["blue"], circle_radius)
        if OPEN_WORLD and (not is_egocentric or self.in_same_room(self.position, self.midpoint)):
            pygame.draw.circle(screen, orange, circle_positions["orange"], circle_radius)
        if (not is_egocentric) and pixel_init is not None:
            init_radius = max(3, circle_radius)
            pygame.draw.circle(screen, neon_blue, pixel_init, init_radius)

        # Blit the circle onto the main screen
        # screen.blit(cone_surface, (0, 0))
        # Blit the cone surface onto the main screen
        screen.blit(cone_surface, (0, 0))
        # Update the display
        # pygame.display.flip()

        # Capture the screen as a 3D NumPy array
        image_data = pygame.surfarray.array3d(screen)  # Shape will be (width, height, 3)

        # Transpose to (height, width, 3) to match typical image data format
        image_data = np.transpose(image_data, (1, 0, 2))

        # Render a random particle with an icon if particles exist
        if self._distractor_index != -1:
            if np.linalg.norm(self.position - self.distractor_position) < 2.0 and is_egocentric:
                pixel_distractor = tuple(self.get_pixel_position(self.distractor_position, self.sq_height, self.edge_width, is_egocentric))
                color = self._pick_contrasting_color_to_red()
                self._overlay_icon_on_image(image_data, pixel_distractor, color, idx=int(self._distractor_index))

        if np.linalg.norm(self.position - self.target) < 2.0 and is_egocentric and self._icon_index is not None:
            pixel_target = tuple(self.get_pixel_position(self.target + self.target_offset, self.sq_height, self.edge_width, is_egocentric))
            color = self._pick_contrasting_color_to_red()
            self._overlay_icon_on_image(image_data, pixel_target, color, idx=int(self._icon_index))

        return image_data

    def compute_observation_icon(self):
        obs = super().compute_observation()
        # Use cached one-hot; compute once per episode for speed
        onehot = self._icon_onehot
        if onehot is None:
            oh = self.__class__._get_icon_onehot(int(self._icon_index)) if self._icon_index is not None else None
            if oh is None or oh.shape[0] != len(self.DISTINGUISHABLE_CLASS_LIST):
                oh = np.zeros(len(self.DISTINGUISHABLE_CLASS_LIST), dtype=np.float32)
            self._icon_onehot = oh
            onehot = oh
        obs = np.concatenate([obs, onehot])
        return obs

    def reset(self, seed=None):
        # Pick a random element whose class name is in the distinguishable list
        obs, info = super().reset(seed=seed)
        # Ensure caches/mappings in this process
        self.__class__._load_caches_if_needed(self.icon_mat_path)
        self.__class__._build_aug_mapping_once()
        self._icon_index = self._choose_eligible_icon_index()
        while self._icon_index is None:
            self._icon_index = self._choose_eligible_icon_index()
        # Cache one-hot once per episode
        onehot = self.__class__._get_icon_onehot(int(self._icon_index))
        if onehot is None or onehot.shape[0] != len(self.DISTINGUISHABLE_CLASS_LIST):
            onehot = np.zeros(len(self.DISTINGUISHABLE_CLASS_LIST), dtype=np.float32)
        self._icon_onehot = onehot
        r = random.random()
        if r < 0.5:
            self._distractor_index = self._choose_eligible_icon_index()
            tries = 0
            max_tries = 10
            while (
                tries < max_tries and
                (self._distractor_index is None or self._icon_index is None or (
                    self.__class__._ICON_MEM_Y is not None and
                    self.__class__._ICON_MEM_Y[int(self._distractor_index)] == self.__class__._ICON_MEM_Y[int(self._icon_index)]
                ))
            ):
                self._distractor_index = self._choose_eligible_icon_index()
                tries += 1
            # Choose a random particle position that is at least distance 1 from target
            while True:
                random_particle_idx = np.random.randint(0, len(self.particles))
                candidate_position = self.particles[random_particle_idx]
                if np.linalg.norm(candidate_position - self.target) >= 0.25:
                    self.distractor_position = candidate_position
                    break
        else:
            self._distractor_index = -1
            self.distractor_position = np.array([-10., -10.])

        info['icon_index'] = self._icon_index
        info['distractor_index'] = self._distractor_index
        return self.compute_observation_icon(), info
    
    def get_state(self):
        state = super().get_state()
        # Insert the icon index after the 6th index
        if len(state) > 6:
            if self._icon_index is not None:
                state = np.concatenate([state[:6], [self._icon_index], self.distractor_position, [self._distractor_index], state[6:]], dtype=np.float32)
            else:
                state = np.concatenate([state[:6], [-1], state[6:]], dtype=np.float32)  # Use -1 to indicate no icon
        else:
            # If state is shorter than expected, append at the end
            if self._icon_index is not None:
                state = np.concatenate([state, [self._icon_index], self.distractor_position, [self._distractor_index]], dtype=np.float32)
            else:
                state = np.concatenate([state, -1], dtype=np.float32)  # Use -1 to indicate no icon
        return state

    def reset_to_state(self, state):
        # Extract icon index from the end of the state
        if len(state) > 4:  # Assuming base state has 4 elements (position + target)
            self._icon_index = int(state[6])
            self.distractor_position = state[7:9]
            self._distractor_index = int(state[9])
            base_state = np.concatenate([state[:6], state[10:]], dtype=np.float32)  # Remove icon index from base state
        else:
            self._icon_index = -1
            base_state = state
        # Cache one-hot for restored state
        onehot = self.__class__._get_icon_onehot(int(self._icon_index)) if self._icon_index is not None and self._icon_index >= 0 else None
        if onehot is None:
            onehot = np.zeros(len(self.DISTINGUISHABLE_CLASS_LIST), dtype=np.float32)
        self._icon_onehot = onehot
        
        super().reset_to_state(base_state)

        return self.compute_observation_icon()

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        info['icon_index'] = self._icon_index
        info['distractor_index'] = self._distractor_index
        obs = self.compute_observation_icon()
        return obs, reward, done, truncated, info
    

