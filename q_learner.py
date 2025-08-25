# Q-Learning 

import pygame
import numpy as np

import os

import pickle



class QLearningAgent:
    def __init__(self):
        self.state_bins = 10
        self.lr = 0.1 # Learning Rate
        self.gamma = 0.95 # Discout factor
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

        self.q_table = {}
        self.actions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        
    
    # Simplify the state down by organizing the state down to different "bins"
    def simplify_state(self, state):
        scaled_state = state * self.state_bins
        simplified_state = tuple(int(x) for x in scaled_state)
        return simplified_state
    
    def get_action(self, state, exploit=False):
        simplify_state = self.simplify_state(state)

        # Choose to explore, with probability epsilon
        # No exploration if chosing to exploit
        if not exploit and np.random.random() < self.epsilon:
            return np.random.choice(self.actions)
        
        # Initialize Q_Values if state not in q table
        if simplify_state not in self.q_table:
            self.q_table[simplify_state] = {action: 0 for action in self.actions}

        
        # Else, choose action with highest q value
        q_values = self.q_table[simplify_state]
        best_action = max(q_values, key=q_values.get)
        return best_action
    
    def update(self, state, action, reward, next_state, done):
        state = self.simplify_state(state)

        next_state = self.simplify_state(next_state)

        if state not in self.q_table:
            self.q_table[state] = {action: 0 for action in self.actions}
        if next_state not in self.q_table:
            self.q_table[next_state] = {action: 0 for action in self.actions}

        current_q = self.q_table[state][action]
        
        if not done:
            next_max_q = max(self.q_table[next_state].values()) 
        else:
            next_max_q = 0

        new_q = current_q + self.lr * (reward + self.gamma * next_max_q - current_q)
        self.q_table[state][action] = new_q

        if done:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump({'q_table': self.q_table, 'epsilon': self.epsilon}, f)

    def load(self, filename):
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                data = pickle.load(f)
                self.q_table = data['q_table']
                self.epsilon = data['epsilon']

def train_qlearning(render, episodes, load_existing, robot_game):
    game = robot_game()
    agent = QLearningAgent()

    model_file = 'test_q.pkl'
    if load_existing and os.path.exists(model_file):
        agent.load(model_file)

    episode_rewards = []
    episode_steps = []
    best_episode_steps = float('inf')

    pygame.font.init()
    font = pygame.font.Font(None, 36)

    for episode in range(episodes):
        state = game.reset()
        total_reward = 0
        steps = 0

        while True:
            if render:
                game.render()


                # Display stats
                stats = [
                    f"Episode: {episode + 1}/{episodes}",
                    f"Steps: {steps}",
                    f"Best: {best_episode_steps}"
                    f"Epsilon: {agent.epsilon:.3f}" # To 3 decimal places
                ]

                for i, text in enumerate(stats):
                    surface = font.render(text, True, (0, 0, 0))
                    game.screen.blit(surface, (10, 10 + i * 30))
                pygame.display.flip()

            action = agent.get_action(state)
            next_state, done = game.step(action)

            if done:
                reward = 1
            else:
                reward = -0.1

            agent.update(state, action, reward, next_state, done)

            total_reward += reward
            steps += 1
            state = next_state

            if done: 
                episode_rewards.append(total_reward)
                episode_steps.append(steps)
                best_episode_steps = min(best_episode_steps, steps)
                break

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    game.close()
                    return
                
        if (episode + 1) % 10 ==  0:
            agent.save(model_file)
            print(f"Episode {episode + 1}: Steps = {steps}, Epsilon = {agent.epsilon:.3f}")

    game.close()

def run_trained_qlearning(episodes, robot_game):
    game = robot_game()
    agent = QLearningAgent()
    model_file = 'pre_trained_q_learning.pkl'
    agent.load(model_file)

    pygame.font.init()
    font = pygame.font.Font(None, 36)

    for episode in range(episodes):
        state = game.reset()
        steps = 0

        while True:
            game.render()

            stats = [
                f"Running loaded agent",
                f"Episode: {episode}",
                f"Steps: {steps}"
            ]

            for i, text in enumerate(stats):
                surface = font.render(text, True, (0, 0, 0))
                game.screen.blit(surface, (10, 10 + i *30))
            pygame.display.flip()

            action = agent.get_action(state, exploit=True)
            next_state, done = game.step(action)

            steps += 1
            state  = next_state

            if done: 
                print(f"Episode {episode + 1} completed in {steps} steps")
                pygame.time.wait(100) # Some extra delays for run mode
                break

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    game.close()
                    return
                
            pygame.time.wait(100) # Some extra delays for run mode

    game.close()
    
    