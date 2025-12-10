import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from warehouse_env import WarehouseEnv
from rl_agent import ImprovedRLAgent

def train_agent(env, agent, episodes=1000, max_steps=100, 
                eval_freq=50, render_eval=False):
    rewards = []
    eval_rewards = []
    episode_lengths = []
    success_rate = []
    
    for episode in tqdm(range(episodes), desc=f"Training {agent.algorithm}"):
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0
        episode_buffer = []
        
        if agent.algorithm == 'n_step_sarsa':
            trajectory = []
        
        while not done and steps < max_steps:
            if agent.algorithm == 'sarsa' and steps > 0:
                action = next_action
            else:
                action = agent.get_action(state)
            
            next_state, reward, done = env.step(action)
            total_reward += reward
            steps += 1
            
            if agent.algorithm == 'n_step_sarsa':
                trajectory.append((state, action, reward))
                if len(trajectory) >= agent.n_steps:
                    agent.n_step_sarsa_update(trajectory[:agent.n_steps])
                    trajectory.pop(0)
            elif agent.algorithm == 'monte_carlo':
                episode_buffer.append((state, action, reward))
            elif agent.algorithm == 'sarsa':
                next_action = agent.get_action(next_state)
                agent.sarsa_update(state, action, reward, next_state, next_action, done)
            else:
                agent.update(state, action, reward, next_state, done)
            
            state = next_state
        
        if agent.algorithm == 'monte_carlo' and len(episode_buffer) > 0:
            agent.monte_carlo_update(episode_buffer)
        
        if episode % 10 == 0:
            agent.update_epsilon()
        
        rewards.append(total_reward)
        episode_lengths.append(steps)
        
        if episode % eval_freq == 0:
            eval_reward, success = evaluate_agent(env, agent, n_episodes=10, 
                                                  max_steps=max_steps, 
                                                  render=render_eval and (episode % 500 == 0))
            eval_rewards.append(eval_reward)
            success_rate.append(success)
    
    return {
        'rewards': rewards,
        'eval_rewards': eval_rewards,
        'episode_lengths': episode_lengths,
        'success_rate': success_rate,
        'final_agent': agent
    }

def evaluate_agent(env, agent, n_episodes=20, max_steps=100, render=False):
    total_rewards = []
    successes = 0
    
    for ep in range(n_episodes):
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0
        
        if render and ep == 0:
            frames = []
            env.save_frame(f'temp_frame_{ep}.png')
        
        while not done and steps < max_steps:
            action = agent.get_action(state, training=False)
            state, reward, done = env.step(action)
            total_reward += reward
            steps += 1
            
            if render and ep == 0 and steps % 2 == 0:
                env.save_frame(f'temp_frame_{ep}_{steps}.png')
        
        total_rewards.append(total_reward)
        if done and env.has_package == 0:
            successes += 1
    
    avg_reward = np.mean(total_rewards)
    success_rate = successes / n_episodes
    
    return avg_reward, success_rate

def compare_algorithms():
    env = WarehouseEnv(grid_size=6, stochastic=False)
    
    algorithms = [
        ('q_learning', {'alpha': 0.15, 'epsilon': 0.2}),
        ('double_q', {'alpha': 0.15, 'epsilon': 0.2}),
        ('sarsa', {'alpha': 0.15, 'epsilon': 0.2}),
        ('n_step_sarsa', {'alpha': 0.1, 'epsilon': 0.2, 'n_steps': 3}),
        ('monte_carlo', {'alpha': 0.2, 'epsilon': 0.3}),
    ]
    
    results = {}
    
    for algo_name, params in algorithms:
        agent = ImprovedRLAgent(env, algorithm=algo_name, **params)
        result = train_agent(env, agent, episodes=800, max_steps=100, eval_freq=40)
        results[algo_name] = result
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax = axes[0, 0]
    window = 30
    for algo_name, result in results.items():
        rewards = result['rewards']
        smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax.plot(smoothed, label=algo_name, linewidth=2)
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward (smoothed)')
    ax.set_title('Learning Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    for algo_name, result in results.items():
        if result['success_rate']:
            ax.plot(result['success_rate'], label=algo_name, linewidth=2, marker='o', markersize=4)
    
    ax.set_xlabel('Evaluation Checkpoint (every 40 episodes)')
    ax.set_ylabel('Success Rate')
    ax.set_title('Success Rate During Training')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Episode lengths
    ax = axes[1, 0]
    for algo_name, result in results.items():
        lengths = result['episode_lengths']
        smoothed = np.convolve(lengths, np.ones(window)/window, mode='valid')
        ax.plot(smoothed, label=algo_name, linewidth=2, alpha=0.7)
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Length')
    ax.set_title('Episode Lengths During Training')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    algo_names = []
    final_success_rates = []
    
    for algo_name, result in results.items():
        if result['success_rate']:
            final_success = result['success_rate'][-1]
            algo_names.append(algo_name)
            final_success_rates.append(final_success)
    
    bars = ax.bar(algo_names, final_success_rates, color=plt.cm.Set3(np.arange(len(algo_names))))
    ax.set_ylabel('Final Success Rate')
    ax.set_title('Final Performance Comparison')
    ax.set_ylim([0, 1])
    
    for bar, rate in zip(bars, final_success_rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{rate:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('visualization/comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return results

def visualize_best_agent():
    env = WarehouseEnv(grid_size=6)
    
    agent = ImprovedRLAgent(env, algorithm='q_learning', 
                           alpha=0.15, epsilon=0.2)
    
    train_agent(env, agent, episodes=500, max_steps=100)
    
    policy = agent.get_policy()
    value_map = agent.get_value_map()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    im1 = axes[0].imshow(value_map[:, :, 0], cmap='viridis')
    axes[0].set_title('Value Function (No Package)')
    axes[0].set_xlabel('Column')
    axes[0].set_ylabel('Row')
    plt.colorbar(im1, ax=axes[0])
    
    im2 = axes[1].imshow(value_map[:, :, 1], cmap='viridis')
    axes[1].set_title('Value Function (Has Package)')
    axes[1].set_xlabel('Column')
    axes[1].set_ylabel('Row')
    plt.colorbar(im2, ax=axes[1])
    
    action_symbols = ['↑', '→', '↓', '←', 'P', 'D']
    
    policy_grid = np.zeros((env.grid_size, env.grid_size, 2))
    
    for state, action in policy.items():
        row, col, has_package = env.decode_state(state)
        policy_grid[row, col, has_package] = action
    
    axes[2].imshow(np.zeros((env.grid_size, env.grid_size)), cmap='Greys', vmin=0, vmax=1)
    
    for row in range(env.grid_size):
        for col in range(env.grid_size):
            for has_package in [0, 1]:
                if policy_grid[row, col, has_package] > 0:
                    action = int(policy_grid[row, col, has_package])
                    color = 'orange' if has_package else 'blue'
                    axes[2].text(col, row, action_symbols[action], 
                                ha='center', va='center', 
                                fontsize=12, fontweight='bold',
                                color=color)
    
    axes[2].text(env.pickup[1], env.pickup[0], 'P', 
                ha='center', va='center', 
                fontsize=14, fontweight='bold', color='green',
                bbox=dict(boxstyle="circle,pad=0.3", facecolor='white', edgecolor='green'))
    
    axes[2].text(env.dropoff[1], env.dropoff[0], 'D', 
                ha='center', va='center', 
                fontsize=14, fontweight='bold', color='red',
                bbox=dict(boxstyle="circle,pad=0.3", facecolor='white', edgecolor='red'))
    
    for (r, c) in env.obstacles:
        axes[2].text(c, r, 'X', 
                    ha='center', va='center', 
                    fontsize=12, fontweight='bold', color='white',
                    bbox=dict(boxstyle="square,pad=0.3", facecolor='gray'))
    
    axes[2].set_title('Learned Policy\n(Blue=No Package, Orange=Has Package)')
    axes[2].set_xlabel('Column')
    axes[2].set_ylabel('Row')
    
    plt.tight_layout()
    plt.savefig('visualization/policy_value_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    create_demo_gif(env, agent)

def create_demo_gif(env, agent, n_episodes=3, max_steps=50):
    import imageio
    import os
    
    frames = []
    
    for ep in range(n_episodes):
        state = env.reset()
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            fig, ax = plt.subplots(figsize=(6, 6))
            env.render(ax=ax, show=False)
            
            fig.canvas.draw()
            frame = np.array(fig.canvas.renderer.buffer_rgba())
            frames.append(frame)
            
            plt.close(fig)
            
            action = agent.get_action(state, training=False)
            state, _, done = env.step(action)
            steps += 1
    
    if frames:
        imageio.mimsave('visualization/agent_demo.gif', frames, fps=5)
    
    for file in os.listdir('.'):
        if file.startswith('temp_frame_'):
            os.remove(file)

def run_experiment():
    results = compare_algorithms()
    
    best_algo = None
    best_success = 0
    
    for algo_name, result in results.items():
        if result['success_rate']:
            final_success = result['success_rate'][-1]
            print(f"{algo_name}: Final Success Rate = {final_success:.2%}")
            if final_success > best_success:
                best_success = final_success
                best_algo = algo_name
    
    print(f"\nBest Algorithm: {best_algo} (Success Rate: {best_success:.2%})")
    
    visualize_best_agent()
    
    env = WarehouseEnv(grid_size=6)
    
    final_agent = ImprovedRLAgent(env, algorithm=best_algo or 'q_learning',
                                 alpha=0.1, epsilon=0.1)
    
    final_result = train_agent(env, final_agent, episodes=1000, max_steps=100)
    
    test_reward, test_success = evaluate_agent(env, final_agent, n_episodes=100)
    print(f"Test Performance:")
    print(f"  Average Reward: {test_reward:.2f}")
    print(f"  Success Rate: {test_success:.2%}")
    
    final_agent.save_model('model/trained_agent.pkl')
    print("\nTrained agent saved as 'trained_agent.pkl'")
    
    return test_success

if __name__ == "__main__":
    np.random.seed(42)
    
    run_experiment()