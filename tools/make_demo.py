import os
import shutil

import numpy as np
import torch
from stable_baselines3 import PPO

MODELS = {
    "checkpoints/ppo_s0/final.zip": "demo/models/ppo_policy.pt",
    "checkpoints/bcppo_s0/final.zip": "demo/models/bcppo_policy.pt",
    "checkpoints/dqn_s0/final.pt": "demo/models/dqn.pt",
}
N_SAMPLES = 1000

os.makedirs("demo/models", exist_ok=True)
for src, dst in MODELS.items():
    if not os.path.exists(src):
        raise SystemExit(f"Missing {src}: run the training scripts first (run_all.sh).")
    if src.endswith(".zip"):
        # keep only the policy weights (drops the optimizer state, ~6x smaller)
        torch.save(PPO.load(src, device="cpu").policy.state_dict(), dst)
    else:
        shutil.copy(src, dst)
    print(f"saved {src} -> {dst}")

if not os.path.exists("data/demos.npz"):
    raise SystemExit("Missing data/demos.npz: run tools/collect_demos.py first.")
with np.load("data/demos.npz") as d:
    obs, acts = d["obs"], d["acts"]
idx = np.linspace(0, len(obs) - 1, N_SAMPLES).astype(int)   # evenly spread over the 30 laps
np.savez_compressed("demo/sample_obs.npz", obs=obs[idx], acts=acts[idx])
print(f"saved {N_SAMPLES} of {len(obs)} recorded AI steps -> demo/sample_obs.npz")

total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk("demo") for f in fs)
print(f"demo/ total size: {total / 1e6:.2f} MB")