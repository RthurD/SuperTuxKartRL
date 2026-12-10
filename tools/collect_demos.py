"""Collect raw AI observations/actions and training-only normalization statistics."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kartrl import ACTION_NAMES, make_env
from kartrl import config as C
from kartrl.env import OBS_DIM


def collect(tracks, laps, random_episodes, seed):
    observations, actions, sample_tracks, extra, episodes = [], [], [], [], []
    for track in tracks:
        for expert, count in ((True, laps), (False, random_episodes)):
            if not count:
                continue
            env = make_env(track=track, use_ai=expert, normalize=False, guard_progress=True)
            try:
                for episode in range(count):
                    episode_seed = seed + episode + (0 if expert else 1000)
                    env.action_space.seed(episode_seed)
                    obs, info = env.reset(seed=episode_seed)
                    done = False
                    while not done:
                        if expert:
                            observations.append(obs)
                            actions.append(info["expert_action"])
                            sample_tracks.append(track)
                        else:
                            extra.append(obs)
                        obs, _, terminated, truncated, info = env.step(
                            0 if expert else env.action_space.sample())
                        done = terminated or truncated
                    episodes.append(dict(track=track, expert=expert, seed=episode_seed,
                                         finished=bool(info["finished"])))
                    print(f"{track} {'AI' if expert else 'random'} {episode + 1}/{count}: "
                          f"finished={bool(info['finished'])}", flush=True)
            finally:
                env.close()
    obs = np.asarray(observations, dtype=np.float32)
    all_obs = np.concatenate((obs, np.asarray(extra, dtype=np.float32).reshape(-1, OBS_DIM)))
    # Accumulate in float64, then store the float32 model inputs.
    mean = all_obs.mean(axis=0, dtype=np.float64)
    std = all_obs.std(axis=0, dtype=np.float64)
    std = np.where(std < 1e-6, 1.0, std)
    return obs, np.asarray(actions, dtype=np.int64), np.asarray(sample_tracks), mean, std, episodes, len(extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laps", type=int, default=30, help="AI episodes per training track")
    parser.add_argument("--random-episodes", type=int, default=10)
    parser.add_argument("--track", default=C.TRACK)
    parser.add_argument("--tracks", nargs="+", help="training tracks only; equal episodes per track")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true", help="replace existing collection outputs")
    args = parser.parse_args()
    tracks = args.tracks or [args.track]
    if args.laps < 1 or args.random_episodes < 0 or args.seed < 0 or args.seed + 1000 + max(args.laps, args.random_episodes) >= 2**32:
        parser.error("require positive laps, nonnegative random episodes, and valid uint32 seeds")
    if len(tracks) != len(set(tracks)):
        parser.error("training tracks must be unique")
    outputs = [args.out_dir / name for name in ("demos.npz", "obs_stats.npz", "collection.json")]
    if not args.force and any(path.exists() for path in outputs):
        parser.error("output exists; choose a fresh --out-dir or pass --force")
    obs, acts, labels, mean, std, episodes, extra_count = collect(
        tracks, args.laps, args.random_episodes, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outputs[0], obs=obs, acts=acts, tracks=labels)
    np.savez(outputs[1], mean=mean.astype(np.float32), std=std.astype(np.float32), tracks=np.asarray(tracks))
    metadata = dict(tracks=tracks, seed=args.seed, laps=args.laps,
                    random_episodes=args.random_episodes, demo_steps=len(acts),
                    random_steps=extra_count, observation_dim=OBS_DIM,
                    guard_progress=True, episodes=episodes)
    outputs[2].write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {len(acts)} demo steps and normalization statistics to {args.out_dir}")
    for name, count in zip(ACTION_NAMES, np.bincount(acts, minlength=len(ACTION_NAMES))):
        print(f"  {name:12s} {count:6d}")


if __name__ == "__main__":
    main()
