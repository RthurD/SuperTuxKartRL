#!/usr/bin/env bash
# Main baselines/models, then unseen Zen Garden generalization.
source "$(dirname "${BASH_SOURCE[0]}")/tools/experiment_common.sh"
OUT="${OUT:-results/eval.jsonl}"
GENERALIZATION_OUT="${GENERALIZATION_OUT:-results/eval_generalization.jsonl}"
require_files evaluate.py data/obs_stats.npz checkpoints/bc_policy.pt
for s in "${SEED_LIST[@]}"; do
  require_files "checkpoints/ppo_s$s/final.zip" "checkpoints/dqn_s$s/final.pt" "checkpoints/bcppo_s$s/final.zip" "checkpoints/ppo_default_s$s/final.zip"
done
run evaluate.py --kind random --label random --track lighthouse --episodes "$EPISODES" --out "$OUT"
run evaluate.py --kind ai --label builtin_ai --track lighthouse --episodes "$EPISODES" --out "$OUT"
run evaluate.py --kind bc --path checkpoints/bc_policy.pt --label bc --track lighthouse --episodes "$EPISODES" --out "$OUT"
for s in "${SEED_LIST[@]}"; do
  for model in ppo dqn bcppo ppo_default; do
    kind=ppo; ext=zip
    if [[ "$model" == dqn ]]; then kind=dqn; ext=pt; fi
    run evaluate.py --kind "$kind" --path "checkpoints/${model}_s$s/final.$ext" --label "${model}_s$s" --track lighthouse --episodes "$EPISODES" --out "$OUT"
  done
  run evaluate.py --kind ppo --path "checkpoints/ppo_s$s/final.zip" --label "ppo_on_zen_s$s" --track zengarden --episodes "$EPISODES" --out "$GENERALIZATION_OUT"
done
run evaluate.py --kind ai --label ai_zen --track zengarden --episodes "$EPISODES" --out "$GENERALIZATION_OUT"
