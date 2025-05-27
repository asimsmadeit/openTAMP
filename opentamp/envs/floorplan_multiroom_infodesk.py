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



from collections import OrderedDict

MOV_INCR = 1
NUM_OBSTACLES = 1
OBS_DIM = 31
ACTION_SCALE = 10

class FloorplanEnvMultiroomInfodesk(gym.Env):
    def __init__(self):
        ## assemble the board, and initialize position of to the center of a random square
        # Outer walls (low and high bounds)
        self.walls = [
            # Bottom wall (y=4)
            (np.array([0.0, 0.0]), np.array([12.0, 0.0])),
            # Top wall (y=12)
            (np.array([0.0, 12.0]), np.array([12.0, 12.0])),
            # Left wall (x=0)
            (np.array([0.0, 0.0]), np.array([0.0, 12.0])),
            # Right wall (x=8)
            (np.array([12.0, 0.0]), np.array([12.0, 12.0])),
            # Middle cross
            (np.array([4.0, 6.0]), np.array([8.0, 6.0])),
            (np.array([6.0, 4.0]), np.array([6.0, 8.0])),
            # wall edges 
            (np.array([0.0, 6.0]), np.array([2.0, 6.0])),
            (np.array([10.0, 6.0]), np.array([12.0, 6.0])),
            (np.array([6.0, 0.0]), np.array([6.0, 2.0])),
            (np.array([6.0, 10.0]), np.array([6.0, 12.0])),
        ]
        self.locations = []
        self.obstacles = []
        self.position = np.array([0.0, 0.0])
        self.targets = [np.array([0.0,0.0]), np.array([0.0, 0.0])]
        self.true_targ = 0
        self.start_state = np.array([0.0,0.0])
        self.target_offset = np.array([0.0,0.0])
        self.obstacle = np.array([0.0,0.0])
        self.infodesk = np.array([0.0,0.0])
        self.action_space = spaces.Box(low=np.array([-ACTION_SCALE,-ACTION_SCALE]), high=np.array([ACTION_SCALE,ACTION_SCALE]), shape=(2,), dtype='float32')
        self.observation_space = spaces.Box(low=np.array([-10.0]*(OBS_DIM)), high=np.array([10.0]*(OBS_DIM)), shape=(OBS_DIM,), dtype='float32')
        self.curr_state = np.concatenate([self.position, np.array([0.0, 0.0]), self.target_offset+self.targets[self.true_targ]])
        self.low_bound = np.array([0.0, 0.0])
        self.high_bound = np.array([12.0, 12.0])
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
        pygame.init()

    ## fully observed test -- see if, provided targ idx + all targs, can navigate to the correct targ
    def compute_fullobs_observation(self):
        return np.concatenate([targ - self.position for targ in self.targets] + [np.array([self.true_targ])])

    def compute_observation(self):
        # obs_arr = [rot_mat @ (self.position - np.array([2.5,2.0])), rot_mat @ (self.position - np.array([2.5,3.0])), np.array([self.curr_state[3]])]
        # # obs_arr = []
        # angles = np.arange(0, (33/16)*np.pi, np.pi/8)
        # # for i in range(len(angles)-1):
        #     # min_dist = 4.0
        #     # for obs in self.obstacles:

        # corners = [np.array([0.0, 0.0]), np.array([0.0, 5.0]), np.array([5.0, 0.0]), np.array([5.0, 5.0])]
        # for corner in corners:
        #     rel_pose = corner - self.position
        #     obs_arr.append(rot_mat @ rel_pose)

        # rel_pose = (self.target + self.target_offset) - self.position

        # angle_diff = (np.arctan2(rel_pose[1], rel_pose[0]) - self.curr_angle) % (2 * np.pi)
        
        # in_viewcone = False
        # if np.linalg.norm(rel_pose) < 2.0 and (angle_diff < np.pi/4 or angle_diff > 7/4 * np.pi):
        #     in_viewcone = True
        #     for wall in self.walls:
        #         if LineString([self.position, self.position + rel_pose]).intersects(LineString(wall)):
        #             in_viewcone = False
        #             break
        #     if in_viewcone:
        #         obs_arr.append(rot_mat @ rel_pose) ## give target pose in relative frame...
        #         rel_pose_grip = (rot_mat @ rel_pose) - np.array([0.4,0.0])
        #         obs_arr.append(rel_pose_grip)
        
        # if not in_viewcone:
        #     obs_arr.append(np.array([-10., -10., -10., -10.]))


        # rel_obs_pose = self.obstacle - self.position
        # angle_diff_obs = (np.arctan2(rel_obs_pose[1], rel_obs_pose[0]) - self.curr_angle) % (2 * np.pi)

        # # if np.linalg.norm(rel_obs_pose) < 2.0 and (angle_diff_obs < np.pi/4 or angle_diff_obs > 7/4 * np.pi):
        # obs_arr.append(rel_obs_pose)
        # else:
        #     obs_arr.append(np.array([-10., -10.]))

            # rel_angle = (np.arctan2(rel_pose[1], rel_pose[0])) % (2*np.pi)
            # if angles[i] <= rel_angle and rel_angle < angles[i+1]:
            #     if np.linalg.norm(rel_pose) < min_dist:
            #         min_dist = np.linalg.norm(rel_pose)
            # if min_dist < 4.0:
            #     obs_arr.append(np.array([min_dist]))
            # else:
            #     obs_arr.append(np.array([10.0]))  ## clearly distinct no-read
        
        obs_arr = [self.position - np.array([6., 3.]), self.position - np.array([6., 9.]), self.position - np.array([3., 6.]), self.position - np.array([9., 6.])]
        rel_dists = [self.targets[i] - self.position for i in range(len(self.targets))]

        # add observation of whether in same room as target
        for i in range(len(self.targets)):
            if self.has_seen_targets[i]:
                obs_arr.append(rel_dists[i])
            else:
                obs_arr.append(np.array([-10., -10.]))

        # give index of true target if the infodesk has been seen in the episode, else give uninformative -1, and to start, provide infodesk position
        if self.has_seen_infodesk:
            obs_arr.append(self.infodesk - self.position)
        else:
            obs_arr.append(np.array([-10., -10.]))

        if self.has_seen_infodesk:
            obs_arr.append([self.true_targ])
        else:
            obs_arr.append([-1.])

        obs_arr.append(np.array([1. if self.seen_explore_locations_targs[i] else 0. for i in range(len(self.explore_locations_targs))]))
        return np.concatenate(obs_arr)
    
    def get_room_idx(self, pos):
        if pos[0] <= 6.0 and pos[1] <= 6.0:
            return 0
        elif pos[0] >= 6.0 and pos[1] <= 6.0:
            return 1
        elif pos[0] <= 6.0 and pos[1] >= 6.0:
            return 2
        elif pos[0] >= 6.0 and pos[1] >= 6.0:
            return 3

    def in_same_room(self, pos1, pos2):
        return self.get_room_idx(pos1) == self.get_room_idx(pos2)
    
    def get_door_connect(self, pos1, pos2):
        doors = [np.array([6.0, 3.0]), np.array([9.0, 6.0]), np.array([6.0, 9.0]), np.array([9.0, 3.0])]
        room_idx1 = self.get_room_idx(pos1)
        room_idx2 = self.get_room_idx(pos2)

        # need to switch room indices to get the modulo logic working 
        if room_idx1 == 2 or room_idx1 == 3:
            room_idx1 = 2 if room_idx1 == 3 else 3
        if room_idx2 == 2 or room_idx2 == 3:
            room_idx2 = 2 if room_idx2 == 3 else 3

        room_zero_doors = [[], [0], [0,1], [3]]
        return [doors[(i + room_idx1) % 4] for i in room_zero_doors[room_idx2]]
    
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
        if self.has_achieved_target:
            # make the goal a sink state
            xy_action = np.array([0.0, 0.0])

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
                self.position = np.minimum(self.position, np.array([8.0, 8.0]))
                self.position = np.maximum(self.position, np.array([0.0, 0.0]))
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
        self.curr_state[4:6] = self.target_offset + self.targets[self.true_targ]
        self.curr_angle = self.curr_state[2]

        reward = 0.0

        room_aware_dist = np.linalg.norm(self.targets[self.true_targ] - self.position) if self.in_same_room(self.position, self.targets[self.true_targ]) else 6 * np.sqrt(2)

        if room_aware_dist < self.closest_distance:
            self.closest_distance = room_aware_dist

        # for obstacle in self.obstacles:
        # if np.linalg.norm(self.position - self.obstacle) < 0.3:
        #     constraint_viol = 0.3 - np.linalg.norm(self.position - self.obstacle)
        #     if constraint_viol > self.max_violation:
        #         self.max_violation = constraint_viol
        #     self.constraint_viol = True


        # if np.linalg.norm(self.position - self.obstacle) < 0.7:
        #     reward -= 50 # huge penalty for obstacle a@voidance, clearance around the obstacle

        reward = self.compute_reward_coverage()

        observation = self.compute_observation()

        done = self.t == 999 # happens before the increment

        for i, targ in enumerate(self.targets):
            # if selected a target
            if self.in_same_room(self.position, targ) and np.linalg.norm(self.position - targ) < 0.5:
                if not self.has_seen_infodesk or i != self.true_targ:
                    done = True # ep done only when wrong target / too early -- otherwise, get sweet sweet sink state reward
                else:
                    self.has_achieved_target = True
        self.t += 1

        # if np.linalg.norm(rel_pose) < 2.0 and (angle_diff < np.pi/4 or angle_diff > 7/4 * np.pi):
        #     reward += -np.linalg.norm(self.target - self.position)
        # else:
        #     reward += -2.@0
        
        # reward += self.compute_skolem_cost()


            # reward how far up you point the pointer
        # reward = np.dot(np.array([0.,1.]), np.array([np.cos(self.curr_state[2]), np.sin(self.curr_state[2])]))

        # reward -- penalty for distance, with constant away from target
        return np.concatenate([observation]), reward, done, False, {'is_success': self.is_success(), 'grip_closest_distance': 0.5}
   
    def get_episode_metrics(self):
        room_aware_dist = np.linalg.norm(self.targets[self.true_targ] - self.position) if self.in_same_room(self.position, self.targets[self.true_targ]) else 6 * np.sqrt(2)
        return {'dist_to_target': room_aware_dist,
                'has_seen_target': 1.0 if self.has_seen_targets[self.true_targ] else 0.0,
                'min_dist': self.closest_distance}
    
    def get_step_metrics(self):
        room_aware_dist = np.linalg.norm(self.targets[self.true_targ] - self.position) if self.in_same_room(self.position, self.targets[self.true_targ]) else 6 * np.sqrt(2)
        return {'dist_to_target_step': room_aware_dist,
                'has_seen_target_step': 1.0 if self.has_seen_targets[self.true_targ] else 0.0,
                'min_dist': self.closest_distance}
    
    def compute_reward_fullobs(self):
        return np.linalg.norm(self.targets[self.true_targ] - self.position)
    
    def compute_path_dist(self, pos1, pos2):
        door_list = self.get_door_connect(pos1, pos2)
        if len(door_list) == 0:
            return np.linalg.norm(pos1 - pos2)
        elif len(door_list) == 1:
            return np.linalg.norm(pos1 - door_list[0]) + np.linalg.norm(door_list[0] - pos2)
        else:
            return np.linalg.norm(pos1 - door_list[0]) + np.linalg.norm(door_list[0] - door_list[1]) + np.linalg.norm(door_list[1] - pos2)
    
    def near_door(self, pos):
        doors = [np.array([6.0, 3.0]), np.array([9.0, 6.0]), np.array([6.0, 9.0]), np.array([9.0, 3.0])]
        for door in doors:
            if np.linalg.norm(pos - door) < 1.0:
                return True
        return False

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
        if self.has_seen_targets[self.true_targ] and self.has_seen_infodesk:
            dist_to_target = self.compute_path_dist(self.position, self.targets[self.true_targ])
            reward += 22.0 - dist_to_target - min(np.log(dist_to_target / 22.0), np.log(0.5 / 22.0)) # add log term to encourage precision

        explore_bonus = 50.0

        for i, targ in enumerate(self.targets):
            if (self.in_same_room(targ, self.position) or self.near_door(self.position)) and np.linalg.norm(targ - self.position) < 1.5:
                if not self.has_seen_infodesk or i != self.true_targ:
                    # avoidance penalty for preemptively being too close to the target
                    reward += (np.linalg.norm(self.position - self.infodesk) - 1.5) * 10.0

        # update infodesk
        if np.linalg.norm(self.infodesk - self.position) < 2.0 and self.in_same_room(self.position, self.infodesk):
            if not self.has_seen_infodesk:
                reward += 100.0
                if self.owed_reward:
                    # now made certain about target location, saw it before, give full explore bonus
                    reward += explore_bonus * (len(self.explore_locations_infodesk) - sum(self.seen_explore_locations_infodesk))
                    self.seen_explore_locations_infodesk = [True for i in range(len(self.explore_locations_infodesk))]
            self.has_seen_infodesk = True

        # update to true once seen the infodesk 
        for i in range(len(self.targets)):
            if (self.in_same_room(self.position, self.targets[i]) and np.linalg.norm(self.position - self.targets[i]) < 2.0):
                if not self.has_seen_targets[i] and i == self.true_targ:
                    if self.has_seen_infodesk:
                        # give a one-time bonus for seeing the true target, for unseen targets, and clear out remaning explore locs
                        reward += explore_bonus * (len(self.explore_locations_targs) - sum(self.seen_explore_locations_targs))
                        self.seen_explore_locations_targs = [True for i in range(len(self.explore_locations_targs))]
                    else:
                        self.owed_reward = True # defer the reward until infodesk is seen, so that the agent doesn't stop exploring until it knows where the object is
                self.has_seen_targets[i] = True
        
        for i, loc in enumerate(self.explore_locations_targs):
            # only give explore bonus if infodesk has been seen
            if (self.in_same_room(self.position, loc) and np.linalg.norm(self.position - loc) < 1.0) and not self.seen_explore_locations_targs[i]:
                reward += explore_bonus
                self.seen_explore_locations_targs[i] = True
        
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

    
    def randomly_spawn_in_room(self, room):
        # add offset to avoid wall weirdness
        if room == 0:
            return np.random.rand(2,) * 5.5 + np.array([0.25, 0.25])
        elif room == 1:
            return np.array([6.25, 0.25]) + np.random.rand(2,) * 5.5
        elif room == 2:
            return np.array([0.25, 6.25]) + np.random.rand(2,) * 5.5
        elif room == 3:
            return np.array([6.25, 6.25]) + np.random.rand(2,) * 5.5
    
    def reset(self, seed=None):
        self.t = 0
        
        ## choose rooms for each target and the infodesk
        rooms = [0, 1, 2, 3]
        target_rooms = []
        infodesk_room = np.random.choice(rooms)
        rooms.remove(infodesk_room)

        for i in range(len(self.targets)):
            target_room = np.random.choice(rooms)
            target_rooms.append(target_room)
            rooms.remove(target_room)

        
        self.infodesk = self.randomly_spawn_in_room(infodesk_room)
        self.targets = [self.randomly_spawn_in_room(target_rooms[i]) for i in range(len(self.targets))]

        ## reset position + target
        # init_square = random.randrange(self.width * self.height)
        # Initialize within the rectangle (0,0) and (8,8)
        
        self.true_targ = np.random.randint(0, len(self.targets))

        self.max_violation = 0.0
        
        # can spawn position in room, but not too close to other targets or infodesk
        is_close_to_other = True
        while is_close_to_other:
            self.position = np.random.rand(2,) * 12.0 
            is_close_to_other = np.linalg.norm(self.position - self.infodesk) < 1.0
            for target in self.targets:
                if np.linalg.norm(self.position - target) < 1.0:
                    is_close_to_other = True

        self.start_state = self.position.copy()
        self.target_offset = np.array([0.0,0.0])
        self.obstacle = np.random.rand(2,) * 5.0
        self.has_grasped = False
        rot_mat_inv = np.array([[np.cos(-self.curr_angle), -np.sin(-self.curr_angle)], [np.sin(-self.curr_angle), np.cos(-self.curr_angle)]])
        rel_pos = self.infodesk - self.position
        self.grip_closest_distance = np.linalg.norm(rot_mat_inv @ rel_pos - np.array([0.5, 0.0]))
        self.past_obs = np.ones(OBS_DIM,) * -1.
        self.vel = 0.0
        self.obstacle = np.random.rand(2,) * 5.0

        self.explore_locations_targs = [np.array([2.,2.]), np.array([2.,4.]), np.array([2.,8.]), np.array([2.,10.]),
                                  np.array([4.,2.]), np.array([4.,4.]), np.array([4.,8.]), np.array([4.,10.]),
                                  np.array([8.,2.]), np.array([8.,4.]), np.array([8.,8.]), np.array([8.,10.]),
                                  np.array([10.,2.]), np.array([10.,4.]), np.array([10.,8.]), np.array([10.,10.]),
                                  ]
        

        self.explore_locations_infodesk = [np.array([2.,2.]), np.array([2.,4.]), np.array([2.,8.]), np.array([2.,10.]),
                                  np.array([4.,2.]), np.array([4.,4.]), np.array([4.,8.]), np.array([4.,10.]),
                                  np.array([8.,2.]), np.array([8.,4.]), np.array([8.,8.]), np.array([8.,10.]),
                                  np.array([10.,2.]), np.array([10.,4.]), np.array([10.,8.]), np.array([10.,10.]),
                                  ]
        
        self.seen_explore_locations_targs = [False for i in range(len(self.explore_locations_targs))]
        self.seen_explore_locations_infodesk = [False for i in range(len(self.explore_locations_infodesk))]
        self.has_achieved_target = False

        # while len(self.explore_locations) < 10:
        #     loc = np.random.rand(2,)
        #     loc[0] = loc[0] * 8.0  # x between 0 and 8
        #     loc[1] = loc[1] * 8.0  # y between 0 and 8
        #     if np.linalg.norm(loc - self.position, ord=np.inf) > 2.0:
        #         self.explore_locations.append(loc)
        self.has_seen_targets = [False for i in range(len(self.targets))]
        
        self.has_seen_infodesk = False
        self.owed_reward = False

        self.curr_angle = 0.0
        self.init_angle = 0.0
        self.curr_state[:2] = self.position
        self.curr_state[2] = self.curr_angle 
        self.curr_state[3] = 0.2
        self.curr_state[3] = 0.2
        self.curr_state[4:6] = self.target_offset + self.targets[self.true_targ]
        self.constraint_viol = False
        self.closest_distance = np.linalg.norm(self.targets[self.true_targ] - self.position)

        # self.compute_skolem_seq()

        return np.concatenate([self.compute_observation()]), {}
    
    def get_pixel_position(self, pos):
        return (int(pos[0] * (256.-24.)/12 + 12.), int(pos[1] * (256.-24.)/12 + 12.))
    
    def render(self, mode='rgb'):
        ## simply do the environment with an added dot for the current location of the objcet
        width, height = 256, 256
        screen = pygame.Surface((256, 256))

        # Set up colors
        black = (0, 0, 0)
        white = (255, 255, 255)
        red = (255, 0, 0)
        grey = (128, 128, 128)
        green = (0, 255, 0)
        blue = (0, 0, 255)
        yellow_translucent = (255, 255, 0, 0.5 * 256)  # RGBA with alpha for translucency

        # Fill background
        # Draw circles
        # for i in range(1):
        screen.fill(white)
        circle_radius = 5
        pixel_infodesk = tuple(self.get_pixel_position(self.infodesk))
        pixel_targets = [tuple(self.get_pixel_position(self.targets[i])) for i in range(len(self.targets))]
        pixel_position = tuple(self.get_pixel_position(self.position))

        for wall in self.walls:
            pygame.draw.line(screen, black, tuple(wall[0] * 232./12 + 12), tuple(wall[1] * 232./12 + 12), 2)

        pygame.draw.circle(screen, red, pixel_infodesk, circle_radius)
        for i, pixel_target in enumerate(pixel_targets):
            if i == self.true_targ: 
                pygame.draw.circle(screen, green, pixel_target, circle_radius)
            else:
                pygame.draw.circle(screen, grey, pixel_target, circle_radius)
        pygame.draw.circle(screen, blue, pixel_position, circle_radius * 1.5)


        # grip_endpoints = self.get_gripper_endpoints()
        # pygame.draw.line(screen, black, circle_positions["blue"], circle_positions["blue"] + grip_endpoints[0] * (232/5), 2)
        # pygame.draw.line(screen, black, circle_positions["blue"] + grip_endpoints[2] * (232/5), circle_positions["blue"] + grip_endpoints[1] * (232/5), 2)
        # pygame.draw.line(screen, black, circle_positions["blue"] + grip_endpoints[1] * (232/5), circle_positions["blue"] + grip_endpoints[3] * (232/5), 2)
        # pygame.draw.line(screen, black, circle_positions["blue"] + grip_endpoints[2] * (232/5), circle_positions["blue"] + grip_endpoints[4] * (232/5), 2)
        # Draw a translucent, rounded yellow cone from the blue circle
        ang1 = -self.curr_angle  - np.pi/4
        ang2 = -self.curr_angle  + np.pi/4

        cone_surface = pygame.Surface((width, height), pygame.SRCALPHA)  # Enable alpha
        arc_center = pixel_position  # Center of the cone (at the blue circle)
        arc_radius = 2 * (232/12)  # Radius of the arc for the cone effect
        # start_angle = -np.pi / 4  # 30 degrees in radians
        # end_angle = np.pi / 4     # -45 to 45 degrees for a 90-degree arc

        # # Draw the arc
        # pygame.draw.arc(cone_surface, yellow_translucent, 
        #                 (arc_center[0] - arc_radius, arc_center[1] - arc_radius, arc_radius * 2, arc_radius * 2),
        #                 ang1, ang2, 2 * (232//5))  # Thickness of 50 pixels for the cone width

        # Draw a translucent circle with radius 2
        circle_radius = 2 * (232/12)  # Radius of 2 in game units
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
        return {'dist_to_targ': np.linalg.norm(self.targets[self.true_targ] - self.position),
                'min_dist': self.closest_distance,
                    'max_constraint_violation': self.max_violation}

    def wall_collides_after_action(self, incr, ang_incr, grip_incr):
        #for wall in self.walls:
        if self.in_same_room(self.position, self.position+incr):
            return False # don't check for collisions if you know you're staying in the same room
            
        # gripper collision stuff, no longer relevant.
        # self.curr_angle += ang_incr
        # grip_endpoints = self.get_gripper_endpoints(grip_incr)
        # grip_lines = [
        #     LineString([self.position + incr, self.position + incr + grip_endpoints[0]]), 
        #     LineString([self.position + incr + grip_endpoints[1], self.position + incr + grip_endpoints[2]]), 
        #     LineString([self.position + incr + grip_endpoints[1], self.position + incr + grip_endpoints[3]]), 
        #     LineString([self.position + incr + grip_endpoints[2], self.position + grip_endpoints[4]])
        # ]

        # regions around the doors that permit passage through it
        boxes = [
            (np.array([5.0, 2.0]), np.array([7.0, 4.0])),
            (np.array([8.0, 5.0]), np.array([10.0, 7.0])),
            (np.array([5.0, 8.0]), np.array([7.0, 10.0])),
            (np.array([2.0, 5.0]), np.array([4.0, 7.0])),
        ]

        for box in boxes:
            if (box[0] <= self.position).all() and (self.position <= box[1]).all() and (box[0] <= self.position + incr).all() and (self.position + incr <= box[1]).all():
                return False

        return True

    def reset_to_state(self, state):
        self.position = state[:2]
        self.start_state = state[2:4]
        self.target = state[4:6]
        self.past_obs = np.ones(OBS_DIM,) * -1.
        self.curr_state[:2] = self.position
        self.curr_state[3] = state[3]
        self.constraint_viol = False
        self.t = 0
        self.target_offset = state[4:6] - self.targets[self.true_targ]
        self.curr_angle = state[2]
        self.max_violation = 0.0
        self.vel = 0.0
        self.closest_distance = np.linalg.norm(self.targets[self.true_targ] - self.position)
        observation = self.compute_observation()
        rot_mat = np.array([[np.cos(-self.curr_angle), -np.sin(-self.curr_angle)], [np.sin(-self.curr_angle), np.cos(-self.curr_angle)]])
        return np.concatenate([observation])
    
    def get_state(self):
        return np.concatenate([self.position, self.start_state, self.target_offset+self.targets[self.true_targ]])

    def is_success(self):
        return bool(np.linalg.norm(self.position - self.targets[self.true_targ]) < 0.5 and self.has_seen_infodesk)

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

    
