# Mountain Car DQN

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29+-green.svg)](https://gymnasium.farama.org/)

A Deep Q-Network (DQN) implementation that solves the classic Mountain Car reinforcement learning problem from OpenAI Gym.

## What This Project Does

This project implements a Deep Q-Network agent to solve the Mountain Car environment, where a car must learn to drive up a steep hill by building momentum. The agent uses experience replay, target networks, and epsilon-greedy exploration to learn an optimal policy.

The implementation includes:
- Complete DQN agent with replay buffer
- Training loop with configurable hyperparameters
- Model persistence and loading
- Performance visualization and evaluation
- GIF generation for trained agent demonstrations

## Why This Project Is Useful

- **Educational Value**: Learn DQN fundamentals through a clean, well-documented implementation
- **Benchmarking**: Compare different hyperparameters and training strategies
- **Visualization**: Generate training plots and agent behavior GIFs
- **Extensible**: Easy to modify for other Gym environments or DQN variants

## Getting Started

### Prerequisites

- Python 3.8 or higher
- PyTorch 2.0+
- CUDA-compatible GPU (optional, for faster training)

### Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd mountain-car-dqn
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

## Project Structure

```
mountain-car-dqn/
├── dqn.ipynb          # Main training notebook
├── best_model.pth     # Trained model weights
├── dqn.gif           # Generated demonstration
└── README.md         # This file
```

## Dependencies

- `torch` - Deep learning framework
- `gymnasium` - Reinforcement learning environments
- `numpy` - Numerical computations
- `matplotlib` - Plotting and visualization
- `imageio` - GIF generation

## Getting Help

- **Issues**: Report bugs or request features via GitHub Issues
- **Discussions**: Join community discussions for questions and ideas
- **Documentation**: 
  - [PyTorch Documentation](https://pytorch.org/docs/)
  - [Gymnasium Documentation](https://gymnasium.farama.org/)
  - [Mountain Car Environment](https://gymnasium.farama.org/environments/classic_control/mountain_car/)

## Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details on:

- Code style and standards
- Testing requirements
- Pull request process
- Development setup

### Development Setup

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes and test thoroughly
4. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Based on the classic DQN paper: [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236)
- Uses the [Mountain Car environment](https://gymnasium.farama.org/environments/classic_control/mountain_car/) from Gymnasium