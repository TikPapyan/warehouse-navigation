import numpy as np
from collections import defaultdict
import random

class ImprovedRLAgent:
    def __init__(self, env, algorithm='q_learning', **params):
        self.env = env
        self.algorithm = algorithm
        
        self.alpha = params.get('alpha', 0.1)  # Learning rate
        self.gamma = params.get('gamma', 0.95)  # Discount factor
        self.epsilon = params.get('epsilon', 0.1)  # Exploration rate
        self.epsilon_decay = params.get('epsilon_decay', 0.995)
        self.epsilon_min = params.get('epsilon_min', 0.01)
        
        self.n_steps = params.get('n_steps', 3)
        
        self.Q = defaultdict(lambda: np.zeros(env.n_actions))
        
        self.memory = []
        self.batch_size = params.get('batch_size', 32)
        
        self.training_steps = 0
    
    def get_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randrange(self.env.n_actions)
        else:
            return np.argmax(self.Q[state])
    
    def update_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def q_learning_update(self, state, action, reward, next_state, done):
        best_next_action = np.argmax(self.Q[next_state])
        td_target = reward + self.gamma * self.Q[next_state][best_next_action] * (1 - done)
        td_error = td_target - self.Q[state][action]
        
        adaptive_alpha = self.alpha / (1 + self.training_steps * 0.0001)
        self.Q[state][action] += adaptive_alpha * td_error
        
        self.training_steps += 1
    
    def double_q_learning_update(self, state, action, reward, next_state, done):
        if random.random() < 0.5:
            best_next_action = np.argmax(self.Q[next_state])
            td_target = reward + self.gamma * self.Q[next_state][best_next_action] * (1 - done)
        else:
            td_target = reward + self.gamma * np.max(self.Q[next_state]) * (1 - done)
        
        td_error = td_target - self.Q[state][action]
        self.Q[state][action] += self.alpha * td_error
        
        self.training_steps += 1
    
    def sarsa_update(self, state, action, reward, next_state, next_action, done):
        td_target = reward + self.gamma * self.Q[next_state][next_action] * (1 - done)
        td_error = td_target - self.Q[state][action]
        self.Q[state][action] += self.alpha * td_error
        
        self.training_steps += 1
    
    def n_step_sarsa_update(self, episode_buffer):
        if len(episode_buffer) < self.n_steps:
            return
        
        state, action = episode_buffer[0][:2]
        G = 0
        
        for i in range(self.n_steps):
            if i < len(episode_buffer):
                _, _, reward = episode_buffer[i]
                G += (self.gamma ** i) * reward
        
        if len(episode_buffer) >= self.n_steps:
            next_state, next_action = episode_buffer[self.n_steps-1][:2]
            G += (self.gamma ** self.n_steps) * self.Q[next_state][next_action]
        
        self.Q[state][action] += self.alpha * (G - self.Q[state][action])
        
        self.training_steps += 1
    
    def monte_carlo_update(self, episode):
        G = 0
        visited = set()
        
        for t in reversed(range(len(episode))):
            state, action, reward = episode[t]
            G = self.gamma * G + reward
            
            if (state, action) not in visited:
                visited.add((state, action))
                self.Q[state][action] += self.alpha * (G - self.Q[state][action])
        
        self.training_steps += 1
    
    def update(self, *args):
        if self.algorithm == 'q_learning':
            self.q_learning_update(*args[:5])
        elif self.algorithm == 'double_q':
            self.double_q_learning_update(*args[:5])
        elif self.algorithm == 'sarsa':
            self.sarsa_update(*args[:6])
        elif self.algorithm == 'n_step_sarsa':
            self.n_step_sarsa_update(args[0])
        elif self.algorithm == 'monte_carlo':
            self.monte_carlo_update(args[0])
    
    def get_policy(self):
        policy = {}
        for state in self.Q.keys():
            policy[state] = np.argmax(self.Q[state])
        return policy
    
    def get_value_map(self):
        value_map = np.zeros((self.env.grid_size, self.env.grid_size, 2))
        
        for state in self.Q.keys():
            row, col, has_package = self.env.decode_state(state)
            value_map[row, col, has_package] = np.max(self.Q[state])
        
        return value_map
    
    def save_model(self, filename):
        import pickle
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.Q), f)
    
    def load_model(self, filename):
        import pickle
        with open(filename, 'rb') as f:
            q_dict = pickle.load(f)
            self.Q = defaultdict(lambda: np.zeros(self.env.n_actions), q_dict)