# SuperTuxKartRL
CS175: PPO vs. BC+PPO vs. Double DQN in SuperTuxKart

We train reinforcement learning agents to race a full lap of SuperTuxKart.
These are the three approaches we are comparing:
- Double DQN: learns a value for each action (PyTorch)
- PPO: learns action probabilities directly (Stable-Baselines3)
- BC + PPO: copies the game's built-in AI, then continues with PPO

# Team

| Name | GitHub | Owns |
|----------------------|
|Arthur Dmitriyenko|
|Andrew Yu|
|Kevin Zhong|

# Setup (Python 3.10-3.13)
```
bash
git clone <https://github.com/RthurD/SuperTuxKartRL.git>
cd SuperTuxKartRL
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```