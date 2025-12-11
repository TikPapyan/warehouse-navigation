# Warehouse Robot Navigation using Reinforcement Learning

## Project Overview

This project implements and compares multiple Reinforcement Learning (RL) algorithms for autonomous navigation in a warehouse environment. The robot agent learns to efficiently navigate to a pickup location, collect a package, and deliver it to a dropoff location while avoiding obstacles.

## Results Summary

### Algorithm Performance (Success Rates)
- Q-learning: 100%
- Double Q-learning: 100%
- SARSA: 100%
- Monte Carlo: 100%
- N-step SARSA: 0% (requires parameter tuning)

The trained agent achieves a 100% success rate with an average reward of 25.7 per episode.

## Demonstration

![til](visualization/agent_demo.gif)

## Quick Start

### Installation
```
pip install numpy matplotlib seaborn pandas imageio tqdm
```

### Running the Project

```
python train.py
```

## Project Structure
```
warehouse_env_fixed.py    # Custom warehouse grid environment
rl_agent_improved.py      # Implementation of RL algorithms
train_improved.py         # Training, evaluation, and comparison
run.py                    # Main execution script
model/                    # Saved trained models
visualization/            # Results, plots, and demonstration GIFs
```

### Implemented Algorithms

- Q-learning (standard off-policy TD control)
- Double Q-learning (reduces overestimation bias)
- SARSA (on-policy TD control)
- N-step SARSA (multi-step bootstrapping)
- Monte Carlo Control (first-visit)

## Technical Details

### Environment Specifications

- State space: (row, column, has_package) with 72 total states
- Action space: {UP, RIGHT, DOWN, LEFT, PICKUP, DROPOFF}
- Rewards: Shaped rewards with distance-based guidance
- Grid size: 6x6 with obstacles forming navigation challenges

### Key Features

- Reward shaping for efficient learning
- Multiple algorithm comparison with consistent evaluation
- Comprehensive visualization of policies and value functions
- Model persistence and loading capabilities
- Configurable stochastic transitions

### Methodoloy

- The project follows the standard RL pipeline:
- Environment modeling as Markov Decision Process (MDP)
- Implementation of multiple tabular RL algorithms
- Systematic hyperparameter tuning
- Performance evaluation using success rate and average reward
- Visualization of learned policies and value functions