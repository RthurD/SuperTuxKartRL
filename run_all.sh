#!/usr/bin/env bash
# Lighthouse: PPO, Double DQN, BC+PPO, and the reward-shaping ablation.
source "$(dirname "${BASH_SOURCE[0]}")/tools/experiment_common.sh"
STEPS="${STEPS:-150000}"
require_files pretrain_bc.py train_ppo.py train_dqn.py data/demos.npz data/obs_stats.npz
run pretrain_bc.py
for s in "${SEED_LIST[@]}"; do
  run train_ppo.py --name ppo --track lighthouse --seed "$s" --steps "$STEPS" --n-envs "$N_ENVS"
  run train_dqn.py --name dqn --track lighthouse --seed "$s" --steps "$STEPS" --eps-duration 50000 --learning-starts 5000
  run train_ppo.py --name bcppo --track lighthouse --seed "$s" --steps "$STEPS" --n-envs "$N_ENVS" --init checkpoints/bc_policy.pt --lr 1e-4
  run train_ppo.py --name ppo_default --track lighthouse --reward-mode default --seed "$s" --steps "$STEPS" --n-envs "$N_ENVS"
done
