# Rapidly Exploring Random Trees

import pygame
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

import random
from collections import deque
import os
from datetime import datetime

import pickle

import math



class RRTSolver:
    def __init__(self, game):
        self.game = game
        self.nodes = [] # x,y coords of nodes
        self.parent_indices = [] # Store index parent node for each node
        self.max_iter = 2000 # Max iterations
        self.step_size = 30
        self.goal_sampling_rate = 0.1 # 10% chance of sampling the goal directly 

        self.TREE_COLOUR = (0, 0, 255)
        self.PATH_COLOUR = (255, 155, 0)
        self.NODE_COLOUR = (100, 100, 250)

        self.start = game.robot_pos
        self.goal = game.goal_pos

        # Initialize tree
        self.nodes.append(self.start)
        self.parent_indices.append(0) # root node is its own parent

        # How close the robot needs to be to a poiint to consider reaching it
        self.position_threshold = 20 # (Tuning)
        
    # Return distance between two points
    def distance(self, p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 )
    
    # Sample random point in the space
    def sample_random_point(self):
        if random.random() < self.goal_sampling_rate:
            return self.goal
        
        return (
            random.randint(20, self.game.WIDTH - 40),
            random.randint(20, self.game.HEIGHT - 40)
        )

    def find_nearest_node(self, point):
        distances = [self.distance(point, node) for node in self.nodes]
        return distances.index(min(distances))
    
    # Steer from point to point with limited step size
    def steer(self, from_point, to_point):
        dist = self.distance(from_point, to_point)
        if dist <= self.step_size:
            return to_point
        
        theta = math.atan2(to_point[1] - from_point[1], to_point[0] - from_point[0])

        return (
            from_point[0] + self.step_size * math.cos(theta),
            from_point[1] + self.step_size * math.sin(theta)

        )

    # Check if line between p1 and p2 collides with obstacles
    # By walking along the line and checking
    def check_collision(self, p1, p2):
        
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        dist = math.sqrt(dx*dx + dy*dy)

        if dist == 0:
            return False
        
        steps = int(dist / 5) # Check every 5 pixels
        steps = max(1, steps)

        for i in range(steps + 1):
            t = i / steps
            x = p1[0] + t * dx
            y = p1[1] + t * dy

            if self.game.check_wall_collision([x, y]):
                return True
            
        return False
    
    # Build the RRT until goal or max iterations
    def find_path(self):
        
        for _ in range(self.max_iter):
            random_point = self.sample_random_point()
            nearest_idx = self.find_nearest_node(random_point)
            nearest_node = self.nodes[nearest_idx]
            new_node = self.steer(nearest_node, random_point)

            if not self.check_collision(nearest_node, new_node):
                self.nodes.append(new_node)
                self.parent_indices.append(nearest_idx)

                pygame.time.delay(50)
                self.visualize_tree()
                pygame.display.flip()

                if self.distance(new_node, self.goal) < self.step_size:
                    if not self.check_collision(new_node, self.goal):
                        self.nodes.append(self.goal)
                        self.parent_indices.append(len(self.nodes) - 2)
                        return True
                    
        return False
    
    # Reconstruct the path from goal to start
    def get_path(self):
        if self.nodes[-1] != self.goal:
            return None
        
        path = []
        current_idx = len(self.nodes) - 1

        while current_idx != 0:
            path.append(self.nodes[current_idx])
            current_idx = self.parent_indices[current_idx]

        path.append(self.start)
        return path[::-1]
    
    # Determine direction to reach target
    def get_movement_direction(self, current_pos, target_pos):
        dx = target_pos[0] - current_pos[0]
        dy = target_pos[1] - current_pos[1]
        
        # Prioritize the larger difference
        if abs(dx) > abs(dy):
            if dx > 0:
                return 'RIGHT'
            else:
                return 'LEFT'
        else:
            if dy > 0:
                return 'DOWN'
            else:
                return 'UP'
            
    # Send robot along the path discovered to goal
    def follow_path(self, path):

        if not path:
            return
        

        current_point_index = 1 # Start at first point after start
        clock = pygame.time.Clock()
        running = True

        while running and current_point_index < len(path):

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break

            target_point = path[current_point_index]
            direction = self.get_movement_direction(self.game.robot_pos, target_point)

            state, done = self.game.step(direction)

            # Check if reached target point
            current_pos = self.game.robot_pos
            if self.distance(current_pos, target_point) < self.position_threshold:
                current_point_index += 1
                print(f"At waypoint {current_point_index} of {len(path)}")
            
            self.visualize_tree()
            self.visualize_path(path)

            # Draw current target point
            pygame.draw.circle(self.game.screen, (255, 0, 0), (int(target_point[0]), int(target_point[1])), 5)

            pygame.display.flip()
            clock.tick(30)

            if done:
                print('Reached goal')
                break

        return running
    

    # Visualization functions

    def visualize_tree(self):
        self.game.render()

        for i, node in enumerate(self.nodes[1:], 1):
            parent = self.nodes[self.parent_indices[i]]
            pygame.draw.line(self.game.screen, self.TREE_COLOUR, parent, node, 1)
        
        for node in self.nodes:
            pygame.draw.circle(self.game.screen, self.NODE_COLOUR, (int(node[0]), int(node[1])), 2)

    def visualize_path(self, path):
        if not path:
            return
        
        for i in range(len(path) - 1):
            pygame.draw.line(self.game.screen, self.PATH_COLOUR, path[i], path[i + 1], 3)

def run_rrt(robot_game):
    game = robot_game()

    rrt = RRTSolver(game)

    print('pathfinding. . .')
    if rrt.find_path():
        print('Path success')
        path = rrt.get_path()

        rrt.follow_path(path)

        pygame.time.wait(2000)

    else:
        print('Path failed')

    game.close()