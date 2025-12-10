import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

class WarehouseEnv:
    def __init__(self, grid_size=6, stochastic=False):
        self.grid_size = grid_size
        self.stochastic = stochastic
        
        self.pickup = (0, 0)
        self.dropoff = (grid_size-1, grid_size-1)
        
        self.obstacles = [
            (1, 2), (1, 3), (1, 4),
            (2, 2), (2, 4),
            (3, 1), (3, 2), (3, 4),
            (4, 3), (4, 4)
        ]
        
        self.action_space = ['UP', 'RIGHT', 'DOWN', 'LEFT', 'PICKUP', 'DROPOFF']
        self.n_actions = len(self.action_space)
        
        self.n_positions = grid_size * grid_size
        self.n_states = self.n_positions * 2
        
        self.cmap = colors.ListedColormap(['white', 'gray', 'green', 'red', 'blue', 'orange'])
        self.bounds = [0, 1, 2, 3, 4, 5, 6]
        self.norm = colors.BoundaryNorm(self.bounds, self.cmap.N)
        
        self.reset()
    
    def reset(self):
        self.robot_pos = [0, 1]
        self.has_package = 0
        self.steps = 0
        self.done = False
        
        if tuple(self.robot_pos) in self.obstacles:
            self.robot_pos = [0, 2]
        
        return self.get_state()
    
    def get_state(self):
        r, c = self.robot_pos
        position_index = r * self.grid_size + c
        state_index = position_index + self.has_package * self.n_positions
        return state_index
    
    def decode_state(self, state_index):
        has_package = state_index // self.n_positions
        position_index = state_index % self.n_positions
        row = position_index // self.grid_size
        col = position_index % self.grid_size
        return row, col, has_package
    
    def step(self, action):
        reward = -0.1
        self.steps += 1
        
        at_pickup = tuple(self.robot_pos) == self.pickup
        at_dropoff = tuple(self.robot_pos) == self.dropoff
        
        # Movement actions (0-3)
        if action < 4:
            next_pos = self.robot_pos.copy()
            
            if self.stochastic and np.random.random() < 0.2:
                action = (action + np.random.choice([-1, 1])) % 4
            
            if action == 0:  # UP
                next_pos[0] = max(0, next_pos[0] - 1)
            elif action == 1:  # RIGHT
                next_pos[1] = min(self.grid_size - 1, next_pos[1] + 1)
            elif action == 2:  # DOWN
                next_pos[0] = min(self.grid_size - 1, next_pos[0] + 1)
            elif action == 3:  # LEFT
                next_pos[1] = max(0, next_pos[1] - 1)
            
            if tuple(next_pos) in self.obstacles:
                reward = -2.0
                next_pos = self.robot_pos.copy()
            else:
                self.robot_pos = next_pos
            
            if not self.has_package:
                dist_to_pickup = abs(self.robot_pos[0] - self.pickup[0]) + abs(self.robot_pos[1] - self.pickup[1])
                reward += 0.05 * (6 - dist_to_pickup)  # Closer = better
            else:
                dist_to_dropoff = abs(self.robot_pos[0] - self.dropoff[0]) + abs(self.robot_pos[1] - self.dropoff[1])
                reward += 0.1 * (6 - dist_to_dropoff)  # Stronger reward when carrying
        
        # PICKUP action
        elif action == 4:
            if at_pickup and not self.has_package:
                self.has_package = 1
                reward = 5.0  # Good pickup reward
            else:
                reward = -1.0  # Bad pickup attempt
        
        # DROPOFF action
        elif action == 5:
            if at_dropoff and self.has_package:
                self.has_package = 0
                reward = 20.0  # Successful delivery
                self.done = True
            else:
                reward = -1.0  # Bad dropoff attempt
        
        # Timeout
        if self.steps >= 100:
            self.done = True
            reward -= 5.0  # Timeout penalty
        
        return self.get_state(), reward, self.done
    
    def render(self, ax=None, show=True):
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 8))
            standalone = True
        else:
            standalone = False
        
        grid = np.zeros((self.grid_size, self.grid_size))
        
        for (r, c) in self.obstacles:
            grid[r, c] = 1
        
        grid[self.pickup] = 2
        grid[self.dropoff] = 3
        
        r, c = self.robot_pos
        if self.has_package:
            grid[r, c] = 5  # Orange with package
        else:
            grid[r, c] = 4  # Blue without package
        
        im = ax.imshow(grid, cmap=self.cmap, norm=self.norm)
        
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if (i, j) == self.pickup:
                    ax.text(j, i, 'PICKUP', ha='center', va='center', 
                           fontweight='bold', fontsize=10, color='white')
                elif (i, j) == self.dropoff:
                    ax.text(j, i, 'DROP', ha='center', va='center', 
                           fontweight='bold', fontsize=10, color='white')
                elif (i, j) in self.obstacles:
                    ax.text(j, i, 'X', ha='center', va='center', 
                           fontweight='bold', fontsize=12, color='white')
        
        ax.set_xticks(np.arange(-0.5, self.grid_size, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, self.grid_size, 1), minor=True)
        ax.grid(which='minor', color='black', linestyle='-', linewidth=2)
        ax.tick_params(which='both', bottom=False, left=False, 
                      labelbottom=False, labelleft=False)
        
        ax.set_title(f"Step: {self.steps}, Package: {'YES' if self.has_package else 'NO'}")
        
        if standalone and show:
            plt.tight_layout()
            plt.show()
        elif standalone:
            return fig, ax
        
    def save_frame(self, filename='temp_frame.png'):
        fig, ax = plt.subplots(figsize=(6, 6))
        self.render(ax=ax, show=False)
        plt.tight_layout()
        plt.savefig(filename, dpi=100, bbox_inches='tight')
        plt.close(fig)
        return filename