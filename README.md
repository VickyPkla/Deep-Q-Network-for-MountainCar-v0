# Mountain Car DQN

A Deep Q-Network (DQN) implementation that solves the classic Mountain Car reinforcement learning problem from OpenAI Gym.

## MountainCar simulation

![Car Simulation](dqn.gif)

## What This Project Does

This project implements a Deep Q-Network agent to solve the Mountain Car environment, where a car must learn to drive up a steep hill by building momentum. The agent uses experience replay, target networks, and epsilon-greedy exploration to learn an optimal policy.

The implementation includes:
- Complete DQN agent with replay buffer
- Training loop with configurable hyperparameters
- Model persistence and loading
- Performance visualization and evaluation
- GIF generation for trained agent demonstrations

## Getting Started

### Prerequisites

- Python 3.8 or higher
- PyTorch 2.0+
- CUDA-compatible GPU (optional, for faster training)

### Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd Deep-Q-Network-for-MountainCar-v0
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install torch torchvision torchaudio
   pip install gymnasium matplotlib imageio numpy
   ```

### Usage

#### Training the Agent

Open `dqn.ipynb` in Jupyter Notebook or JupyterLab and run all cells to train the DQN agent:

```python
# Key hyperparameters (modify as needed)
MAX_EPISODES = 1000
BATCH_SIZE = 64
GAMMA = 0.99
LR = 1e-3

# Run training
all_returns = []
for seed in range(NUM_SEEDS):
    returns = train(seed, BATCH_SIZE)
    all_returns.append(returns)
```

The best model will be automatically saved as `best_model.pth`.

#### Evaluating the Trained Agent

After training, generate a demonstration GIF:

```python
# Load and render the trained agent
render_gif("best_model.pth", "dqn.gif")
```

This creates an animated GIF showing the agent successfully solving the Mountain Car problem.

#### Viewing Results

The notebook generates training plots showing:
- Episode rewards over time
- Moving average performance
- Confidence intervals across multiple seeds

## Configuration

Key hyperparameters you can modify in the notebook:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_EPISODES` | 1000 | Number of training episodes |
| `BATCH_SIZE` | 64 | Experience replay batch size |
| `GAMMA` | 0.99 | Discount factor |
| `LR` | 1e-3 | Learning rate |
| `BUFFER_SIZE` | 10000 | Replay buffer capacity |
| `EPS_DECAY` | 80000 | Epsilon decay rate |



## Dependencies

- `torch` - Deep learning framework
- `gymnasium` - Reinforcement learning environments
- `numpy` - Numerical computations
- `matplotlib` - Plotting and visualization
- `imageio` - GIF generation
