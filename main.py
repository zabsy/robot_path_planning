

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

from q_learner import QLearningAgent, train_qlearning, run_trained_qlearning
from dqn_learner import DQN, DQNAgent, ReplayBuffer, train_dqn, run_trained_dqn
from rrt_solver import RRTSolver, run_rrt
from game import RobotGame, run_player_game

# Temporary menu system to quickly access all parts of the project
def menu():
    while True:
        print("\n=== Robot Path Planning Menu ===")
        print("1. Train Q-Learning Agent")
        print("2. Run trained Q-Learning Agent")
        print("3. Train DQN Agent")
        print("4. Run trained DQN Agent")
        print("5. Run RRT Solver")
        print("6. Play the Game Yourself")
        print("0. Exit")

        choice = input("Enter choice: ").strip()

        if choice == "1":
            train_qlearning(False, 10000, False, RobotGame) # Set render=false, and don't load previous model
        elif choice == "2":
            run_trained_qlearning(10, RobotGame)
        elif choice == "3":
            train_dqn(True, 60, RobotGame)
        elif choice == "4":
            run_trained_dqn("best_dqn.pth", 10, 60, RobotGame)
        elif choice == "5":
            run_rrt(RobotGame)
        elif choice == "6":
            run_player_game()
        elif choice == "0":
            break
        else:
            print("Retry")



menu()


