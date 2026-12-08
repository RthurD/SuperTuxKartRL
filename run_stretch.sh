#!/usr/bin/env bash
# Snowtuxpeak baseline, 300k steps. PPO trainer's --guard-progress is opt-in.
source "$(dirname "${BASH_SOURCE[0]}")/tools/experiment_common.sh"
STEPS="${STEPS:-300000}"
require_files train_ppo.py train_dqn.py data/obs_stats.npz
for s in "${SEED_LIST[@]}"; do
  run train_ppo.py --name ppo_snow --track snowtuxpeak --seed "$s" --steps "$STEPS" --n-envs "$N_ENVS"
done
run train_dqn.py --name dqn_snow --track snowtuxpeak --seed 0 --steps "$STEPS" --eps-duration 100000 --learning-starts 5000
