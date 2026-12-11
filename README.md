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
|------|--------|------|
|Arthur Dmitriyenko| @RthurD | Double DQN, evaluation, plots, videos
|Andrew Yu| @andrewyu54 | PPO, BC->PPO, multitrack
|Kevin Zhong| @guorenzgr |  Environment, reward, demos, experiments

# Setup (Python 3.10-3.13)
```bash
git clone https://github.com/RthurD/SuperTuxKartRL.git
cd SuperTuxKartRL
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
```

# Files
| Path | What it is |
|------|------------|
| `project.ipynb` | Demo notebook: loads sample data and trained models, shows their decisions and our results |
| `project.html` | The notebook with all outputs shown |
| `docs/contributions` | Each team member's individual contribution statement |
| `demo/` | Sample data and 3 trained models (PPO, BC+PPO, DQN) used by the notebook |
| `src/kartrl/env.py` | Game wrapper: observations, 7 actions, reward, progress guard |
| `src/kartrl/config.py` | Shared settings (tracks, step length, file paths) |
| `src/kartrl/experiment.py`, `validation.py` | Multi-track helpers and best-checkpoint selection |
| `train_ppo.py` | Trains PPO, BC+PPO and multi-track PPO |
| `train_dqn.py` | Trains Double DQN |
| `pretrain_bc.py` | Copies the built-in Al |
| `evaluate.py` | Tests a model for N laps and saves lap times |
| `plot.py` | Plots learning curves |
| `record.py`, `watch.py` | Records a lap to video / watches an agent drive |
| `run_all.sh`, `run_eval.py` | Trains and evaluates all Lighthouse experiments |
| `run_stretch.sh`, `run_guard.py`, `run_eval_snow.sh` | Trains and evaluates the Snowtuxpeak experiments |
| `make_videos.sh` | Renders all videos |
| `tools/collect_demos.py` | Records built-in Al driving and normalization stats |
| `tools/check_env.py` | Environment sanity checks |
| `tools/summarize.py`, `summarize_tracks.py` | Turns results into summary tables |
| `tools/make_demo.py` | Builds the 'demo/' folder for the notebook |
| `tools/experiment_common.sh` | Shared settings for the 'run_*.sh' scripts |
| `tests/` | Automated tests |
| `data/` | Normalization stats and demo collection info |
| `results/` | Result tables (CSV / JSON) and plots (PNG) |
| `docs/environment.md` | Environment notes |
| `docs/presentation.pdf` | Slides from our final presentation |
| `requirements.txt`, `requirements-dev.txt`, `pyproject.toml` | Dependencies and package setup |
