#!/usr/bin/env bash
# Snowtuxpeak baseline models and AI; run_guard.sh evaluates guarded models.
source "$(dirname "${BASH_SOURCE[0]}")/tools/experiment_common.sh"
OUT="${OUT:-results/eval_snow.jsonl}"
require_files evaluate.py data/obs_stats.npz checkpoints/dqn_snow_s0/final.pt
for s in "${SEED_LIST[@]}"; do require_files "checkpoints/ppo_snow_s$s/final.zip"; done
for s in "${SEED_LIST[@]}"; do
  run evaluate.py --kind ppo --path "checkpoints/ppo_snow_s$s/final.zip" --label "ppo_snow_s$s" --track snowtuxpeak --episodes "$EPISODES" --out "$OUT"
done
run evaluate.py --kind dqn --path checkpoints/dqn_snow_s0/final.pt --label dqn_snow_s0 --track snowtuxpeak --episodes "$EPISODES" --out "$OUT"
run evaluate.py --kind ai --label ai_snow --track snowtuxpeak --episodes "$EPISODES" --out "$OUT"
