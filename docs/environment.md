# Kevin's environment and experiment tools

The installable package is `src/kartrl`, preserving `from kartrl import make_env`.
The top-level `kartrl/` directory is an ignored local reference checkout and must
never be added to Git. No runtime path points into that checkout.

## Setup and checks

Use Python 3.10+ and install the environment from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python tools/check_env.py --speed-steps 2000
```

The environment dependencies are declared in `pyproject.toml`. Training packages
such as PyTorch and Stable Baselines3 belong to the trainers' dependency setup.
The native game must be able to start subprocesses. On macOS, standalone
`make_env` replaces the native process between episodes to avoid the engine's
race-restart crash. `in_worker=True` disables nested processes; callers using
persistent workers on macOS should instead use standalone environments.

## Environment contract

`make_env(track="lighthouse", use_ai=False, reward_mode="shaped", normalize=True,
render=False, in_worker=False, guard_progress=True, obs_stats="data/obs_stats.npz",
tracks=None)` returns a Gymnasium environment. Data paths are relative to the
working directory; launchers always change to the repository root.

Observations are 152 float32 values: 13 kart/centerline features; 8 path segments
with 9 values each; the nearest 5 items with 3 position and 7 type values each;
and one-hot jumping (2), phase (4), and powerup type (11). Missing path/item slots
are zero-filled. Nonfinite numeric readings are sanitized. With statistics,
observations are standardized and clipped to [-10, 10]. Missing statistics emit
a warning and leave observations raw; malformed statistics raise an error.

Actions always accelerate fully, with no brake, nitro, fire, or rescue:

| Index | Steering | Drift |
| --- | --- | --- |
| 0 | 0 | no |
| 1 | -0.5 | no |
| 2 | +0.5 | no |
| 3 | -1 | no |
| 4 | +1 | no |
| 5 | -1 | yes |
| 6 | +1 | yes |

Negative steering turns left. The AI's continuous steer/drift is quantized to
these actions in `info["expert_action"]`, aligned with the observation returned
by that same reset/step. AI control ignores the supplied driving command.

One kart drives one lap, at 0.1 simulated seconds per step, with the upstream
1500-step time limit. `terminated` denotes a genuine game finish; `truncated`
denotes timeout, 50 steps without new best progress, or a rejected finish jump.
`info` includes `track`, `finished`, `stuck`, `lap_time_s` (NaN unless finished),
`progress_m` (best accepted progress), and `progress_guarded`.

The upstream single-kart reward is 0.1 times distance gained, minus 0.1 per step,
plus 10 on finish. `reward_mode="shaped"` additionally subtracts 0.1 when outside
the track width and 2 when stuck. `"default"` disables those two penalties.
The progress guard cancels both positive and negative distance discontinuities
over 20 metres per step, while preserving subsequent real movement. A finish
on such a jump is truncated and loses the finish bonus. The guard is enabled by
default, independently of shaping; explicitly set `guard_progress=False` only
for the unguarded reward-hacking ablation. This is a discontinuity heuristic,
not a geometric proof that the kart completed the course.

## Demonstrations and normalization

```sh
python tools/collect_demos.py --laps 30 --random-episodes 10 --seed 0 --force
# Separate training-track collection, never validation/test tracks:
python tools/collect_demos.py --tracks lighthouse snowtuxpeak --out-dir data/multitrack
```

The collector writes raw `obs` (N,152), discrete `acts` (N,), and `tracks` (N,)
to `demos.npz`. It computes `obs_stats.npz` (`mean`, `std`, training `tracks`)
from AI and additional random-driving observations. Constant features use
standard deviation 1. `collection.json` records seeds, episode completion,
and sample counts. Random actions and resets are seeded. Existing output files
require `--force` or a fresh directory. `--laps` counts attempted AI episodes;
completion is recorded rather than assumed. Demos are ignored by Git because
of their size; the normalization artifact and its provenance are committed.

## Experiment launchers and teammate integration

```sh
bash run_all.sh
bash run_eval.sh
bash run_stretch.sh
bash run_guard.sh
bash run_eval_snow.sh
DRY_RUN=1 bash run_all.sh
SEEDS="0" STEPS=1000 N_ENVS=1 PYTHON=.venv/bin/python bash run_stretch.sh
```

`PYTHON`, `SEEDS`, `STEPS` (training), `N_ENVS`, `EPISODES` (evaluation), `OUT`,
and `GENERALIZATION_OUT` (main evaluation only) can be overridden. Dry runs print
shell-escaped commands without executing them or requiring checkpoints. Normal
runs check prerequisites before starting and stop at the first failure.

Arthur's `train_dqn.py`/`evaluate.py` and Andrew's `train_ppo.py`/`pretrain_bc.py`
are intentionally not implemented in this branch. The launchers become runnable
when those entry points are merged. Their expected CLI follows the reference:

- Trainers accept `--name`, `--track`, `--seed`, `--steps`; PPO also accepts
  `--n-envs`, `--init`, `--lr`, `--reward-mode`, and `--guard-progress`.
- DQN accepts `--eps-duration` and `--learning-starts`.
- BC pretraining consumes `data/demos.npz` plus the normalization statistics and
  writes `checkpoints/bc_policy.pt`.
- PPO writes `checkpoints/NAME_sSEED/final.zip`; DQN writes `final.pt`.
- Evaluation accepts `--kind`, `--path`, `--label`, `--track`, `--episodes`,
  `--out`; creates the output directory and appends a result record. It must use
  guarded rewards for every baseline/model and each model's training statistics.
- To reproduce the Snowtuxpeak ablation, PPO explicitly passes the boolean
  `--guard-progress` argument into `make_env` (false when absent, true when
  present). Thus `run_stretch.sh` is unguarded and `run_guard.sh` is guarded.

The main launchers use three seeds, 150k training steps, and 20 evaluation
episodes. Stretch/guard use 300k steps. Zen Garden is evaluation-only. Evaluation
outputs append according to the evaluator contract; choose a fresh `OUT` to
avoid mixing repeated runs. The launchers do not overwrite or delete old models.
