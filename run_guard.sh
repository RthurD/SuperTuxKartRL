#!/usr/bin/env bash
# Snowtuxpeak progress-guard ablation: train and evaluate each guarded PPO.
source "$(dirname "${BASH_SOURCE[0]}")/tools/experiment_common.sh"
STEPS="${STEPS:-300000}"
OUT="${OUT:-results/eval_snow.jsonl}"
require_files train_ppo.py evaluate.py data/obs_stats.npz
for s in "${SEED_LIST[@]}"; do
  run train_ppo.py --name ppo_snow_guard --track snowtuxpeak --guard-progress --seed "$s" --steps "$STEPS" --n-envs "$N_ENVS"
done
for s in "${SEED_LIST[@]}"; do
  require_files "checkpoints/ppo_snow_guard_s$s/final.zip"
  run evaluate.py --kind ppo --path "checkpoints/ppo_snow_guard_s$s/final.zip" --label "ppo_snow_guard_s$s" --track snowtuxpeak --episodes "$EPISODES" --out "$OUT"
done
