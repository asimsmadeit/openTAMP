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
OBS_DIM = 15
ACTION_SCALE = 10
IS_EGOCENTRIC = True

class FloorplanEnvFourroom(gym.Env):
    def __init__(self):
        ## assemble the board, and initialize position of to the center of a random square
        # Outer walls (low and high bounds)
        self.walls = [
            # Bottom wall (y=4)
            (np.array([0.0, 0.0]), np.array([16.0, 0.0])),
            # Top wall (y=12)
            (np.array([0.0, 16.0]), np.array([16.0, 16.0])),
            # Left wall (x=0)
            (np.array([0.0, 0.0]), np.array([0.0, 16.0])),
            # Right wall (x=8)
            (np.array([16.0, 0.0]), np.array([16.0, 16.0])),
            # Door (x=8)
            (np.array([8.0, 0.0]), np.array([8.0, 3.0])),
            (np.array([8.0, 5.0]), np.array([8.0, 11.0])),
            (np.array([8.0, 13.0]), np.array([8.0, 16.0])),
           # Door (y=8)
            (np.array([0.0, 8.0]), np.array([3.0, 8.0])),
            (np.array([5.0, 8.0]), np.array([11.0, 8.0])),
            (np.array([13.0, 8.0]), np.array([16.0, 8.0])),
        ]
        self.locations = []
        self.obstacles = []
        self.position = np.array([0.0, 0.0])
        self.target = np.array([0.0,0.0])
        self.midpoint = np.array([0.0,0.0])
        self.target_offset = np.array([0.0,0.0])
        self.obstacle = np.array([0.0,0.0])
        self.action_space = spaces.Box(low=np.array([-ACTION_SCALE,-ACTION_SCALE]), high=np.array([ACTION_SCALE,ACTION_SCALE]), shape=(2,), dtype='float32')
        self.observation_space = spaces.Box(low=np.array([-10.0]*(OBS_DIM)), high=np.array([10.0]*(OBS_DIM)), shape=(OBS_DIM,), dtype='float32')
        self.curr_state = np.concatenate([self.position, np.array([0.0, 0.0]), self.target_offset+self.target])
        self.low_bound = np.array([0.0, 0.0])
        self.high_bound = np.array([16.0, 16.0])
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

    def compute_observation(self):
        # obs_arr = [self.position]
        # if np.linalg.norm(self.position - self.target) < 2.0:
        #     obs_arr.append(self.target - self.position)
        #     obs_arr.append(self.target)
        # else:
        #     obs_arr.append(np.array([-10., -10.]))
        #     obs_arr.append(np.array([-10., -10.]))

        # # obs_arr.append(np.array([1.0 if self.seen_explore_locations[i] else 0.0 for i in range(len(self.explore_locations))]))

        render_output = self.render()
        # Transpose from (H,W,C) to (C,H,W) and flatten
        if len(render_output.shape) == 3:
            render_output = render_output.transpose(2, 0, 1).astype(np.float32).copy()
        else:
            render_output = render_output.astype(np.float32).copy()
        return render_output.flatten() / 127.5 - 1.

    def in_same_room(self, pos1, pos2):
        return (pos1[0] <= 8.0 and pos2[0] <= 8.0) or (pos1[0] >= 8.0 and pos2[0] >= 8.0)
    
    # returns true if entry and exit point is above the wall (approximation to remove collisions)
    def in_clearance_region(self, pos1, pos2):
        # Check if both positions are in any of the clearance regions
        clearance_regions = [
            ([7.0, 3.0], [9.0, 5.0]),   # Region 1
            ([11.0, 7.0], [13.0, 9.0]), # Region 2
            ([7.0, 11.0], [9.0, 13.0]), # Region 3
            ([3.0, 7.0], [5.0, 9.0])    # Region 4
        ]
        
        for (min_x, min_y), (max_x, max_y) in clearance_regions:
            pos1_in_region = (pos1[0] >= min_x and pos1[0] <= max_x and 
                             pos1[1] >= min_y and pos1[1] <= max_y)
            pos2_in_region = (pos2[0] >= min_x and pos2[0] <= max_x and 
                             pos2[1] >= min_y and pos2[1] <= max_y)
            
            if pos1_in_region and pos2_in_region:
                return True
                
        return False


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

        reward = 0.0

        ## update the explore locations
        for i, loc in enumerate(self.explore_locations):
            if np.linalg.norm(self.position - loc, ord=np.inf) < 1.0 and not self.seen_explore_locations[i]:
                self.seen_explore_locations[i] = True

        observation = self.compute_observation()

        self.t += 1

        # if np.linalg.norm(rel_pose) < 2.0 and (angle_diff < np.pi/4 or angle_diff > 7/4 * np.pi):
        #     reward += -np.linalg.norm(self.target - self.position)
        # else:
        #     reward += -2.@0
        
        # reward += self.compute_skolem_cost()

            # reward how far up you point the pointer
        # reward = np.dot(np.array([0.,1.]), np.array([np.cos(self.curr_state[2]), np.sin(self.curr_state[2])]))

        # reward -- penalty for distance, with constant away from target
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

    
    def reset(self, seed=None):
        self.t = 0
        ## reset position + target
        # init_square = random.randrange(self.width * self.heighta
        # Initialize within the rectangle (0,0) and (8,8)
        # Define the four rooms
        rooms = [
            ([1., 1.], [7., 7.]),      # Room 1
            ([9., 1.], [15., 7.]),     # Room 2  
            ([9., 9.], [15., 15.]),    # Room 3
            ([1., 9.], [7., 15.])      # Room 4
        ]
        
        # Randomly select a room for the robot
        robot_room_idx = np.random.randint(0, 4)
        robot_room_bounds = rooms[robot_room_idx]
        rand1 = np.random.uniform(robot_room_bounds[0], robot_room_bounds[1])
        
        # Randomly select a room for mean1
        mean1_room_idx = np.random.randint(0, 4)
        mean1_room_bounds = rooms[mean1_room_idx]
        mean1 = np.random.uniform(mean1_room_bounds[0], mean1_room_bounds[1])
        
        # Randomly select a room for mean2
        mean2_room_idx = np.random.randint(0, 4)
        mean2_room_bounds = rooms[mean2_room_idx]
        mean2 = np.random.uniform(mean2_room_bounds[0], mean2_room_bounds[1])
        
        means = np.array([mean1, mean2])
        # Sample from mixture of Gaussians with 0.5 variance at each mean
        num_samples = 5000
        samps = []
        
        for _ in range(num_samples):
            # Randomly choose which mode to sample from for each particle
            mode_idx = np.random.randint(0, len(means))
            sample = np.random.normal(means[mode_idx], 0.25, size=(2,))
            samps.append(sample)
        
        samps = np.array(samps)

        rand2 = samps[np.random.randint(0, 5000)]
        
        rand_mid = np.random.rand(2,)
        rand_mid[0] = rand_mid[0] * 8.0  # x between 0 and 8
        rand_mid[1] = rand_mid[1] * 8.0  # y between 0 and 8
        
        self.max_violation = 0.0
        self.position = rand1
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

        # self.compute_skolem_seq()

        return np.concatenate([self.compute_observation()]), {}
    
    def get_pixel_position(self, pos, sq_height, edge_width, is_egocentric=False):
        if is_egocentric:
            return (int((pos[0] - self.position[0] + 6.) * (sq_height - 2 * edge_width)/12 + edge_width), int((pos[1]-self.position[1] + 6.) * (sq_height - 2 * edge_width)/12 + edge_width))
        else:
            return (int(pos[0] * (sq_height - 2 * edge_width)/16 + edge_width), int((pos[1] + 4.) * (sq_height - 2 * edge_width)/16 + edge_width))
    
    def render(self, mode='rgb'):
        ## simply do the environment with an added dot for the current location of the objcet
        sq_height = 64.
        width, height = sq_height, sq_height
        screen = pygame.Surface((sq_height, sq_height))

        edge_width = 2.

        # Set up colors
        black = (0, 0, 0)
        white = (255, 255, 255)
        red = (255, 0, 0)
        green = (0, 255, 0)
        blue = (0, 0, 255)
        orange = (255, 165, 0)
        yellow_translucent = (255, 255, 0, 0.5 * 256)  # RGBA with alpha for translucency

        # Fill background
        # Draw circles
        # for i in range(1):
        screen.fill(white)
        circle_radius = 2.0
        pixel_obstacle = tuple(self.get_pixel_position(self.obstacle, sq_height, edge_width, IS_EGOCENTRIC))
        pixel_target = tuple(self.get_pixel_position(self.target+self.target_offset, sq_height, edge_width, IS_EGOCENTRIC))
        pixel_position = tuple(self.get_pixel_position(self.position, sq_height, edge_width, IS_EGOCENTRIC))
        pixel_midpoint = tuple(self.get_pixel_position(self.midpoint, sq_height, edge_width, IS_EGOCENTRIC))
        circle_positions = {
            "red": pixel_obstacle,
            "green": pixel_target,
            "blue": pixel_position,
            "orange": pixel_midpoint
        }

        for wall in self.walls:
            interior = sq_height - 2 * edge_width
            if IS_EGOCENTRIC:
                pygame.draw.line(screen, black, tuple((wall[0] - self.position + np.array([6., 6.])) * interior/12 + edge_width), tuple((wall[1] - self.position + np.array([6., 6.])) * interior/12 + edge_width), 2)
            else:
                pygame.draw.line(screen, black, tuple((wall[0] + np.array([0., 4.])) * interior/16 + edge_width), tuple((wall[1] + np.array([0., 4.])) * interior/16 + edge_width), 2)

        # pygame.draw.circle(screen, red, circle_positions["red"], circle_radius)
        if np.linalg.norm(self.position - self.target) < 2.0:
            pygame.draw.circle(screen, green, circle_positions["green"], circle_radius)
        # pygame.draw.circle(screen, orange, circle_positions["orange"], circle_radius * 1.5)
        pygame.draw.circle(screen, blue, circle_positions["blue"], circle_radius)
        # Draw the first 100 particles as very faint dots
        particle_color = (128, 128, 128, 100)  # Gray with low alpha for faintness
        particle_surface = pygame.Surface((width, height), pygame.SRCALPHA)  # Enable alpha

        pixel_particles = []
        for i in range(min(1000, len(self.particles))):
            particle_pos = self.particles[i]
            pixel_particle = tuple(self.get_pixel_position(particle_pos, sq_height, edge_width, IS_EGOCENTRIC))
            # Draw small circles for particles with radius 2
            pygame.draw.circle(particle_surface, particle_color, pixel_particle, circle_radius * 1.5)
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

        cone_surface = pygame.Surface((width, height), pygame.SRCALPHA)  # Enable alpha
        arc_center = circle_positions["blue"]  # Center of the cone (at the blue circle)
        arc_radius = 2 * ((sq_height - 2 * edge_width)/16)  # Radius of the arc for the cone effect
        # start_angle = -np.pi / 4  # 30 degrees in radians
        # end_angle = np.pi / 4     # -45 to 45 degrees for a 90-degree arc

        # # Draw the arc
        # pygame.draw.arc(cone_surface, yellow_translucent, 
        #                 (arc_center[0] - arc_radius, arc_center[1] - arc_radius, arc_radius * 2, arc_radius * 2),
        #                 ang1, ang2, 2 * (232//5))  # Thickness of 50 pixels for the cone width

        # Draw a translucent circle with radius 2
        circle_radius = 2 * ((sq_height - 2 * edge_width)/16)  # Radius of 2 in game units
        pygame.draw.circle(cone_surface, yellow_translucent, 
                          arc_center, circle_radius)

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
    
    def compute_stats_dict(self):
        return {'dist_to_targ': np.linalg.norm(self.target - self.position),
                'min_dist': self.closest_distance,
                    'max_constraint_violation': self.max_violation}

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
        self.position = state[:2]
        self.target = state[2:4]
        self.midpoint = state[4:6]
        self.past_obs = np.ones(OBS_DIM,) * -1.
        self.curr_state[:2] = self.position
        self.curr_state[3] = state[3]
        self.seen_explore_locations = state[6:].astype(bool)
        self.constraint_viol = False
        self.t = 0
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

        self.particles = state[-10000:].reshape(5000, 2)

        observation = self.compute_observation()        

        return np.concatenate([observation])
    
    def get_state(self):
        return np.concatenate([self.position, self.target, self.midpoint, np.array([1.0 if self.seen_explore_locations[i] else 0.0 for i in range(len(self.explore_locations))]), self.particles.flatten()])
    
    def is_success(self):
        return bool(np.linalg.norm(self.position - self.target) < 0.3)

# class FloorplanEnvWrapper(FloorplanEnv):
    # def reset_to_state(self, state, render=False):
        # self.position = state[:2]
        # self.past_obs = np.ones(OBS_DIM,) * -1.
        # self.curr_state[:2] = self.position
        # self.curr_state[3] = state[3]
        # self.constraint_viol = False
        # self.t = 0
        # self.target_offset = state[4:6] - self.target
        # self.curr_angle = state[2]
        # self.max_violation = 0.0
        # self.vel = 0.0
        # observation = self.compute_observation()
        # rot_mat = np.array([[np.cos(-self.curr_angle), -np.sin(-self.curr_angle)], [np.sin(-self.curr_angle), np.cos(-self.curr_angle)]])
        # return np.concatenate([observation])

    # def get_vector(self):
        # state_vector_include = {
            # 'rob': ['pose', 'theta', 'grip'],
            # 'targ': ['value']
        # }
        
        # action_vector_include = {
            # 'rob': ['pose', 'theta', 'grip']
        # }

        # target_vector_include = {
        # }
        
        # return state_vector_include, action_vector_include, target_vector_include

    # def get_prim_choices(self, task_list=None):
        # out = OrderedDict({})
        # out[utils.TASK_ENUM] = sorted([
            # 'move_near_loc_and_observe',
            # 'view_vantage',
            # 'zzzzz',
            # 'approach_vantage',
            # 'approach_origin',
            # 'approach_targ',
            # 'approach_pregrasp',
            # 'approach_grasp_targ',
            # 'approach_pg_loc',
            # 'close_gripper',
            # 'move_in_room_while_grasp',
            # 'move_to_loc_same_room',
            # 'move_through_door',
        # ])
        # return out

    # # reset without affecting the simulator
    # def get_random_init_state(self):
        # # self.doors = []
        # # self.walls = []
        # # # init_pose = random.random() * np.pi/2  # give random initial state between 0 and 90 degrees
        # # init_pose = np.array([0.0,0.0,0.0])
        # # # init_theta = np.array([random.random() * 2 * np.pi - np.pi]) ## random on -np.pi to np.pi
        # # # init_vel = np.array([0.0])

        # # is_valid = False
        # # while not is_valid:
        # #     proposal_targ = self.dist.sample().detach().numpy()

        # #     if np.linalg.norm(proposal_targ) <= 4.0:
        # #         continue

        # #     rand = random.random()

        # #     avg_val = torch.tensor(proposal_targ * rand) 

        # #     obstacle_dist = distros.Uniform(avg_val - torch.tensor([1.0, 1.0]), 
        # #                                     avg_val + torch.tensor([1.0, 1.0]))
        # #     proposal_obs = obstacle_dist.sample().detach().numpy()

        # #     if np.linalg.norm(proposal_targ-proposal_obs) < 1.5 or np.linalg.norm(proposal_obs) < 1.5 :
        # #         continue
                
        # #     is_valid = True
        
        # # # by default, point at the obstacle at spawn
        # # obstacle_abs_angle = np.arctan(proposal_obs[1]/proposal_obs[0]) if np.abs(proposal_obs[0]) > 0.001 else (np.pi/2 if proposal_obs[1]*proposal_obs[0]>0 else -np.pi/2)
        # # obstacle_angle = obstacle_abs_angle if proposal_obs[0] >= 0  else (obstacle_abs_angle + np.pi if -np.pi/2 <= obstacle_abs_angle < 0 else obstacle_abs_angle - np.pi)
        # # init_pose[2] = obstacle_angle

        # ## initalize to center
        # arr = self.reset()[0]

        # return np.concatenate([arr[:2], np.array([0.0])])

    # def postproc_im(self, base_im, s, t, path, cam_id):
        # return base_im

    # def sample_belief_true(self):
        # self.obstacles = []

        # for i in range(NUM_OBSTACLES):
            # obstacle = np.random.rand(2,) * 5.0
            # while np.linalg.norm(self.target - self.obstacle) < 1.0 or np.linalg.norm(self.position - self.obstacle) < 1.0 :
                # self.obstacle = np.random.rand(2,) * 5.0
            # self.obstacles.append(obstacle)


        # # while np.linalg.norm(self.target - self.obstacle) < 1.0 or np.linalg.norm(self.position - self.obstacle) < 1.0 :
        # #     self.obstacle = np.random.rand(2,) * 5.0
        # belief_true = {'targ': torch.tensor(self.target)}
        # belief_true.update({'o0': torch.tensor(self.obstacle)})
        # return belief_true

    # def set_belief_true(self, belief_dict):
        # self.belief_true = belief_dict
        # self.target = belief_dict['targ'].numpy()

    # def get_im(self):
        # return self.render()

    # def populate_sim_with_facts(self, problem):
       # ## clear all prior info
        # self.walls = []
        # self.locations = []
        # self.obstacles = []

        # for param_name, param in problem.init_state.params.items():
            # if param._type == 'Wall':
                # self.walls.append((param.endpoint1.reshape(-1), param.endpoint2.reshape(-1)))
            # elif param._type == 'DomainSettings':
                # self.low_bound, self.high_bound = param.low_bound.reshape(-1), param.high_bound.reshape(-1)
                # # populate with the four boundary walls
                # self.walls.append((self.low_bound, np.array([self.high_bound[0], self.low_bound[1]])))
                # self.walls.append((self.low_bound, np.array([self.low_bound[0], self.high_bound[1]])))
                # self.walls.append((np.array([self.low_bound[0], self.high_bound[1]]), self.high_bound))
                # self.walls.append((np.array([self.high_bound[0], self.low_bound[1]]), self.high_bound))
            # elif param._type == 'Location':
                # if param.name == 'targ':
                    # self.target = param.value.reshape(-1)
                # else:
                    # self.locations.append(param.value.reshape(-1))
            # elif param._type == 'Target':
                # self.target = param.value.reshape(-1)
            # elif param._type == 'Obstacle':
                # self.obstacles.append(param.value.reshape(-1))
            # elif param._type == 'Robot':
                # self.position = param.pose[:,0].reshape(-1)

        # rel_targ = self.target - self.position
        # # self.init_angle = np.arctan2(rel_targ[1], rel_targ[0])
        # # self.curr_angle = self.init_angle

    # def return_dict_with_facts(self):
        # return {
            # 'walls': [[list(w) for w in wall] for wall in self.walls],
            # 'locations': [list(w) for w in self.locations],
            # 'obstacles': [list(w) for w in self.obstacles],
            # 'position': list(self.position),
            # 'target': list(self.target)
        # }

    # # determine whether or not a given state satisfies a goal condition
    # def assess_goal(self, condition, state, targets=None, cont=None):

        # # angle = self.curr_state[2]
        # # # if pointing directly at the object

        # ## add same room logic here TODO alter for targe TODO alter for targett
        # if self.is_grasping():
            # # print(self.target)
            # # print(self.position)
            # return 0.0
        # else:
            # return 1.0
        # # return 0.0 ## always succeeds for now

    # # determine whether constraints have been violated since last reset
    # def assess_constraint_viol(self):
        # if self.constraint_viol:
            # return 1.0
        # else:
            # return 0.0

    
