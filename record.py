import argparse, os, shutil, subprocess
import numpy as np
import cv2
import pystk2
from evaluate import load_policy
from kartrl import make_env
from kartrl import config as C

def ffmpeg_binary():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found. Install it with `brew install ffmpeg` "
                         "or `pip install imageio-ffmpeg`.")

def caption(frame, text, sub):
    h, w = frame.shape[:2]
    band = frame.copy()
    cv2.rectangle(band, (0, h - 64), (w, h), (20, 33, 61), -1)
    frame = cv2.addWeighted(band, 0.75, frame, 0.25, 0)
    cv2.putText(frame, text, (24, h - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (251, 251, 248), 2, cv2.LINE_AA)
    cv2.putText(frame, sub, (24, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 158, 66), 1, cv2.LINE_AA)
    return frame


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["ppo", "dqn", "bc", "random", "ai"])
    ap.add_argument("--path", default=None)
    ap.add_argument("--track", default=C.TRACK)
    ap.add_argument("--out", required=True, help="output .mp4 file")
    ap.add_argument("--label", default=None, help="caption shown at the bottom of the video")
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--max-steps", type=int, default=1500)
    a = ap.parse_args()

    g = pystk2.GraphicsConfig.sd()
    g.display = False                      # render offscreen, no window
    g.screen_width, g.screen_height = a.width, a.height
    env = make_env(track=a.track, use_ai=(a.kind == "ai"), guard_progress=True, graphics_config=g)
    policy = load_policy(a.kind, a.path, env)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    # one env step = 0.1 s of game time -> 10 frames per second of real time
    cmd = [ffmpeg_binary(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{a.width}x{a.height}", "-r", "10", "-i", "-",
           "-vf", "fps=30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    label = a.label or f"{a.kind} on {a.track}"
    obs, _ = env.reset(seed=a.seed)
    t, done = 0, False
    while not done and t < a.max_steps:
        obs, r, term, trunc, info = env.step(policy(obs))
        t += 1
        done = term or trunc
        frame = np.asarray(env.unwrapped._stk.race.render_data[0].image)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        status = f"t = {t * C.STEP_SECONDS:5.1f} s   progress {info['progress_m']:5.0f} m"
        if term:
            status += f"   FINISHED in {info['lap_time_s']:.1f} s"
        elif info["stuck"]:
            status += "   STUCK"
        ff.stdin.write(caption(frame, label, status).tobytes())
    # hold the last frame for 2 seconds
    for _ in range(20):
        ff.stdin.write(caption(frame, label, status).tobytes())
    ff.stdin.close()
    ff.wait()
    env.close()
    result = f"finished in {info['lap_time_s']:.1f} s" if info["finished"] else "did not finish"
    print(f"saved {a.out}  ({t} steps, {result})")