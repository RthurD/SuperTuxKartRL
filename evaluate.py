import argparse, json, os
import numpy as np
import torch
from stable_baselines3 import PPO
from kartrl import make_env
from kartrl import config as C


def load_policy(kind, path, env):
    if kind == "ppo":
        model = PPO.load(path, device="cpu")
        return lambda obs: int(model.predict(obs, deterministic=True)[0])
    if kind == "bc":
        from pretrain_bc import SpacesOnly
        from train_ppo import PPO_KWARGS
        model = PPO("MlpPolicy", SpacesOnly(), device="cpu", **PPO_KWARGS)
        model.policy.load_state_dict(torch.load(path, map_location="cpu"))
        return lambda obs: int(model.predict(obs, deterministic=True)[0])
    if kind == "dqn":
        from train_dqn import QNetwork
        q = QNetwork(env.observation_space.shape[0], env.action_space.n)
        q.load_state_dict(torch.load(path, map_location="cpu"))
        q.eval()
        def act(obs):
            with torch.no_grad():
                return int(q(torch.as_tensor(obs)[None]).argmax())
        return act
    if kind in ("random", "ai"):
        return lambda obs: env.action_space.sample()   # ignored by the env when the AI drives
    raise ValueError(kind)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["ppo", "dqn", "bc", "random", "ai"])
    ap.add_argument("--path", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--track", default=C.TRACK)
    ap.add_argument("--render", action="store_true", help="open a window and watch")
    ap.add_argument("--out", default="results/eval.jsonl",
                    help="results file (use your own, e.g. results/eval_kevin.jsonl, to avoid Git conflicts)")
    a = ap.parse_args()

    env = make_env(track=a.track, use_ai=(a.kind == "ai"), render=a.render, guard_progress=True)
    policy = load_policy(a.kind, a.path, env)

    episodes = []
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=10_000 + ep)     # evaluation seeds differ from training
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            total += r
            done = term or trunc
        episodes.append(dict(ret=total, finished=info["finished"],
                             lap_time_s=info["lap_time_s"], progress_m=info["progress_m"]))
    env.close()

    laps = [e["lap_time_s"] for e in episodes if e["finished"]]
    summary = dict(
        label=a.label, kind=a.kind, track=a.track, episodes=a.episodes,
        mean_return=float(np.mean([e["ret"] for e in episodes])),
        completion_rate=float(np.mean([e["finished"] for e in episodes])),
        mean_lap_time_s=float(np.mean(laps)) if laps else None,
        best_lap_time_s=float(np.min(laps)) if laps else None,
        mean_progress_m=float(np.mean([e["progress_m"] for e in episodes])),
    )
    print(json.dumps(summary, indent=2))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(summary) + "\n")
