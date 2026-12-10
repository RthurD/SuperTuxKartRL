# SuperTuxKartRL
CS175: PPO vs. BC+PPO vs. Double DQN in SuperTuxKart

Environment setup, demonstration collection, and experiment launcher instructions:
[docs/environment.md](docs/environment.md).
We train reinforcement learning agents to race a full lap of SuperTuxKart.
These are the three approaches we are comparing:
- Double DQN: learns a value for each action (PyTorch)
- PPO: learns action probabilities directly (Stable-Baselines3)
- BC + PPO: copies the game's built-in AI, then continues with PPO

# Team

| Name | GitHub | Owns |
|----------------------|
|Arthur Dmitriyenko| @RthurD | Double DQN, evaluation, plots, videos
|Andrew Yu| @andrewyu54 | PPO, BC->PPO, multitrack
|Kevin Zhong| @guorenzgr |  Environment, reward, demos, experiments

# Setup (Python 3.10-3.13)
```
bash
git clone <https://github.com/RthurD/SuperTuxKartRL.git>
cd SuperTuxKartRL
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

# Layout
| Path | What it is |
|-------------------|
| `kartrl/` | Python package: game wrapper and shared settings
| `tools/` | Helper scripts
| `data/` | Normalization stats
| `tests/` | Automated tests
| `results/` | Small result files (CSV / JSON / PNG)
| `docs/` | Report and slides
