# Gymnasium

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Personal Reinforcement Learning playground built with [Gymnasium](https://gymnasium.farama.org/) — covering core API usage, a tabular Q-learning agent for Blackjack, and custom 1D/2D environments.

## Contents

| Path | Description |
| :--- | :--- |
| `Basic_usage/Introduction_to_gym.py` | Minimal `CartPole-v1` environment loop |
| `Basic_usage/cart_pole.py` | Rendered `CartPole-v1` episode rollout |
| `Basic_usage/spaces_in_cart_pole.py` | Inspecting `Discrete` action and `Box` observation spaces |
| `Basic_usage/modifying_env.py` | Wrapping `Pendulum-v1` with `FlattenObservation` |
| `Training_agent/black_jack.py` | Tabular Q-learning `BlackjackAgent` with training progress via `tqdm` |
| `custom_env/1D_env.py` | Custom 1D grid environment (`gym.Env`) |
| `custom_env/2D_env.py` | Custom 2D grid environment with optional human rendering |
| `custom_env/obstacle_env.py` | Custom 2D environment with obstacles rendered via `pygame` |

## Setup & Run

```bash
pip install gymnasium numpy pygame tqdm
python3 Training_agent/black_jack.py
```

Run any other script the same way:

```bash
python3 Basic_usage/cart_pole.py
python3 custom_env/2D_env.py
```

## License

[MIT](LICENSE)
