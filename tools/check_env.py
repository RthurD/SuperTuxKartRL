"""Check the real game API, baseline episodes, and optional throughput."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kartrl import make_env
from kartrl import config as C


def validate(env, obs, reward, terminated, truncated, info):
    assert env.observation_space.contains(obs), "observation outside declared space"
    assert obs.dtype == np.float32 and np.isfinite(obs).all()
    assert isinstance(reward, float) and np.isfinite(reward)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert {"track", "finished", "stuck", "lap_time_s", "progress_m", "progress_guarded"} <= info.keys()
    assert bool(info["finished"]) == terminated
    assert np.isfinite(info["lap_time_s"]) if terminated else np.isnan(info["lap_time_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", default=C.TRACK)
    parser.add_argument("--obs-stats", default=C.OBS_STATS)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--speed-steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.speed_steps < 0:
        parser.error("--speed-steps must be nonnegative")
    for policy in ("random", "straight", "ai"):
        env = make_env(track=args.track, use_ai=policy == "ai", normalize=not args.no_normalize,
                       obs_stats=args.obs_stats, guard_progress=True)
        try:
            env.action_space.seed(args.seed)
            obs, _ = env.reset(seed=args.seed)
            assert env.observation_space.contains(obs)
            total, steps, done = 0.0, 0, False
            while not done:
                result = env.step(env.action_space.sample() if policy == "random" else 0)
                validate(env, *result)
                obs, reward, terminated, truncated, info = result
                total += reward
                steps += 1
                done = terminated or truncated
            print(f"{policy}: return={total:.2f}, steps={steps}, progress={info['progress_m']:.1f}m, "
                  f"finished={bool(info['finished'])}, stuck={bool(info['stuck'])}", flush=True)
            if policy == "random" and args.speed_steps:
                env.reset(seed=args.seed + 1)
                start = time.perf_counter()
                for _ in range(args.speed_steps):
                    result = env.step(env.action_space.sample())
                    validate(env, *result)
                    if result[2] or result[3]:
                        env.reset()
                print(f"Throughput: {args.speed_steps / (time.perf_counter() - start):.0f} steps/s", flush=True)
        finally:
            env.close()
    print("Environment checks passed.")


if __name__ == "__main__":
    main()
