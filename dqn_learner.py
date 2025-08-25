# Deep Q-Learning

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




class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__() 

        # Sequential container for neural network layers, layers executed in order they're added
        self.network = nn.Sequential(
            # Input layer, takes state information (4 dimensions)
            nn.Linear(input_size, 64), # Input layer --> Hidden layer 1
            nn.ReLU(),
            nn.Linear(64, 64), # Hidden layer 1 --> Hidden layer 2
            nn.ReLU(),
            # Output layer, produce q-values for each of the 4 possible actions
            nn.Linear(64, output_size) # Hidden layer 2 --> output layer

        )

    # Forward pass of network
    def forward(self, x):
        return self.network(x)

# Experience Replay Buffer for storing/sampling transitoins
class ReplayBuffer:
    def __init__(self, capacity):
        # Use deque for efficient appending/removing elements, 
        # and automatically removing oldest elements at capcity
        self.buffer = deque(maxlen = capacity)

    # Store transitions in the buffer
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    # Randomly sample batch of transitions from the buffer
    def sample(self, batch_size):

        # Randomly select the batch_size of experiences
        batch = random.sample(self.buffer, batch_size)

        # extract states, actions, rewrads, next_states, and dones from the batch
        states = np.array([x[0] for x in batch])
        actions = np.array([x[1] for x in batch])
        rewards = np.array([x[2] for x in batch])
        next_states = np.array([x[3] for x in batch])
        dones = np.array([x[4] for x in batch])

        return states, actions, rewards, next_states, dones
    
    # Return current size of buffer
    def len(self):
        return len(self.buffer)
    
    

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size

        # Chose between CPU and GPU
        # Added this to make it less annoying to switch between laptops for training
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")


        # Hyperparameters (tuning)
        self.memory = ReplayBuffer(10000) # Experience replay buffer capacity
        self.gamma = 0.99 # Discount factor for future rewards, i found that tuning and changing this value was a bad idea...
        self.epsilon = 1.0 # Initial epsilon, exploratoin rate of 100%
        self.epsilon_min = 0.01 # Minimum exploration rate
        self.epsilon_decay = 0.995 # Decay rate for epsilon
        self.batch_size = 64 # Number of samples to train on in each step
        self.learning_rate = 0.001 # Learning rate for optimizer


        # Initialize two networks to help stabilize training
        # policy_net for selecting actions
        # target_net for evaluating actions

        self.policy_net = DQN(state_size, action_size).to(self.device)

        self.target_net = DQN(state_size, action_size).to(self.device)

        # Copy the weights from the policy to target network

        self.target_net.load_state_dict(self.policy_net.state_dict())

        # Use Adam optimizer, Adaptive Learning rate optimization algorithm
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)

        # Map actions to directions
        self.action_map = {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: 'RIGHT'}

        # Tracking performance
        self.episode_rewards = []
        self.avg_rewards = []
        self.previous_state = None 


    # Calculate reward based off of the actions of the agent 
    # (Tuning)
    def calculate_reward(self, state, next_state, done, hit_wall):
        reward = 0

        if done:
            reward += 10000 # Very large positive reward for success
            return reward
        
        if hit_wall:
            reward -= 100

        # Penalize for moving pack to previous state
        # This is a result of the DQN keeping on getting trapped going back and forth
        if self.previous_state is not None and np.array_equal(next_state, self.previous_state):
            reward -= 50

        reward -= 1 # Small penalty each step to encourage finding the path of least steps

        return reward
    
    # Select action using epsilon greedy policy, choosing between exploratoin and exploitation
    def select_action(self, state):
        # Choose to explore (random action) with probability epsilon
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)
        
        # Else select best action according to policy network
        with torch.no_grad(): # No gradients for action selection
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state)
            return q_values.argmax().item() # Select action with highest of q-values
        
    # Train DQN on a batch of experiences
    def train(self):
        
        # Check if there are enough samples for training
        if self.memory.len() < self.batch_size:
            return 0 
        
        # Sample random batch form the memory
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        # Convert np arrays to PyTorch sensors and move to the correct device (I got this as a recommendation in the terminal)
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).unsqueeze(1).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Compute the current q-values
        current_q_values  = self.policy_net(states).gather(1, actions) # ########

        # Compute next q-values using the target network for stability
        next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1).detach() ## ############

        # Use bellman equation to compute the expected q-values
        expected_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # Compute the loss using the mean squared error
        loss = nn.MSELoss()(current_q_values, expected_q_values)

        # Optimize the policy network
        self.optimizer.zero_grad() # To clear prev gradients
        loss.backward() # Compute gradients
        self.optimizer.step() # Update the weights

        return loss.item()


    # Update the target network by copying over the weights from policy network
    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())


    # Save models, saving current state of the agent (networks, optimizer, parameters)
    def save_model(self, episode):
        directory = "test_models"

        if not os.path.exists(directory):
            os.makedirs(directory)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{directory}/dqn_robot_episode_{episode}_{timestamp}.pth"

        # Save all the relevant info

        torch.save({
            'episode': episode,
            'model_state_dict': self.policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'episode_rewards': self.episode_rewards,
            'avg_rewards': self.avg_rewards
        }, filename)


    # Load a previous models information in
    def load_model(self, filepath):
        checkpoint = torch.load(filepath, weights_only=False, map_location="cpu")  # add weights_only=False
        self.policy_net.load_state_dict(checkpoint['model_state_dict'])
        self.target_net.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.episode_rewards = checkpoint['episode_rewards']
        self.avg_rewards = checkpoint['avg_rewards']






# Main training loop for DQN
def train_dqn(render, fps, robot_game):
    env = robot_game()
    state_size = 4 # 4 base states
    action_size = 4 # actions
    agent = DQNAgent(state_size, action_size)

    # Training parameters
    # (Tuning)
    n_episodes = 1000
    target_update = 10 # update target network every n episodes
    max_steps = 15000

    # Initialize pygame if training with rendering
    if render:
        pygame.font.init()
        font = pygame.font.Font(None, 36)
        clock = pygame.time.Clock()

    # Main training loop

    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0
        steps = 0

        # Episodes loop
        while True:
            
            # Pygame events if rendering
            if render:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        env.close()
                        return agent
                    
            
            agent.previous_state = state

            # Select/perform action
            action_idx = agent.select_action(state)
            action = agent.action_map[action_idx] #####

            # Store position before step
            old_pos = np.array(env.robot_pos)

            # Take step
            next_state, done = env.step(action)

            # Check if wall collision
            hit_wall = np.array_equal(old_pos, np.array(env.robot_pos))

            # Calculate reward and store the transitoin
            reward = agent.calculate_reward(state, next_state, done, hit_wall)
            agent.memory.push(state, action_idx, reward, next_state, done)

            # Train network
            loss = agent.train()

            state = next_state
            total_reward += reward
            steps += 1

            if render:
                env.render()

                stats = [
                f"Training DQN",
                f"Episode: {episode}",
                f"Steps: {steps}",
                f"Reward: {total_reward:.1f}",  # to 1 decimal place
                f"Epsilon: {agent.epsilon:.3f}",  # to 3 decimal places
                f"Loss: {loss:.3f}" if loss else "Loss: N/A"
                ]

                for i, text in enumerate(stats):
                    surface = font.render(text, True, (0, 0, 0))
                    env.screen.blit(surface, (10, 10 + i *30))
                pygame.display.flip()
                clock.tick(fps)

            # Complete episode
            if done or steps >= max_steps:
                break

        # Decay exploraiton rate
        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

        # Update target network on multiples of the target_update
        if episode % target_update == 0:
            agent.update_target_network()

        
        # Tracking rewards
        agent.episode_rewards.append(total_reward)
        avg_reward = np.mean(agent.episode_rewards[-100:])
        agent.avg_rewards.append(avg_reward)

        # Save model every 10 episodes of training
        if episode % 10 == 0:
            agent.save_model(episode)

        print(f"Episode {episode} took {steps} steps | Total reward = {total_reward:.2f} | Epsilon = {agent.epsilon} | Loss = {loss}")

    env.close()
    return agent


def run_trained_dqn(model_path, num_episodes, fps, robot_game):
    env = robot_game()
    state_size = 4
    action_size = 4
    agent = DQNAgent(state_size, action_size)

    print(f"Model path: {model_path}")

    agent.load_model(model_path)

    # Set epsilon to 0 so the model is exploiting, no exploring
    agent.epsilon = 0

    pygame.font.init()
    font = pygame.font.Font(None, 36)
    clock = pygame.time.Clock()

    for episode in range(num_episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    env.close()
                    return
                
            action_idx = agent.select_action(state)
            action = agent.action_map[action_idx]

            old_pos = env.robot_pos
            next_state, done = env.step(action)
            hit_wall = (old_pos == env.robot_pos)

            reward = agent.calculate_reward(state, next_state, done, hit_wall)
            total_reward += reward
            state = next_state
            steps += 1

            env.render()

            stats = [
                f"Running trained DQN",
                f"Episode: {episode}",
                f"Steps: {steps}",
                f"Reward: {total_reward:.1f}",  # to 1 decimal place
            ]

            for i, text in enumerate(stats):
                surface = font.render(text, True, (0, 0, 0))
                env.screen.blit(surface, (10, 10 + i *30))
            pygame.display.flip()
            clock.tick(30)

            if done:
                print(f"Episode {episode} took {steps} steps | Total reward = {total_reward:.2f}")
                running = False

        pygame.time.wait(100)
    
    env.close()

