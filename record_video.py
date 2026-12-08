"""Record a side-view video (GIF, and MP4 if ffmpeg is available) of a controller,
optionally with horizontal pushes at t = 2 s and t = 4 s.

    MUJOCO_GL=egl python record_video.py --env wheeled --run results/wheeled_sac_cheb-d4-tensor_s0 \
        --push 40 --out videos/wheeled_sac_cheb.gif
    MUJOCO_GL=egl python record_video.py --env rolabola --lqr --out videos/rolabola_lqr.gif

On macOS leave out MUJOCO_GL (the default backend works). A coloured bar at the
top of the frame marks the time the push is applied.
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402

from rlbalance.envs import make_env  # noqa: E402
from rlbalance.evaluate import as_policy  # noqa: E402
from rlbalance.lqr import LQRController  # noqa: E402
from rlbalance.train import load_agent  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True, choices=["wheeled", "rolabola"])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="trained run directory (contains model.pt)")
    g.add_argument("--lqr", action="store_true")
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--push", type=float, default=0.0, help="push force [N], 0.1 s at t=2 s (+) and t=4 s (-)")
    p.add_argument("--init", type=float, nargs=2, default=None,
                   help="initial condition on env.roa_axes (e.g. theta0 theta_dot0)")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    env = make_env(a.env, max_steps=int(a.seconds * 100))
    if a.lqr:
        policy = LQRController(make_env(a.env)).bind(env)
        title = "LQR"
    else:
        agent, cfg = load_agent(a.run)
        policy = as_policy(agent)
        title = os.path.basename(a.run.rstrip("/"))
    init = env.init_from_grid(*a.init) if a.init else None
    o, _ = env.reset(seed=3, options={"init": init} if init else None)
    every = max(1, int(round(1.0 / (a.fps * env.dt))))
    frames, fell = [], False
    for k in range(env.max_steps):
        t = k * env.dt
        f = a.push if 2.0 <= t < 2.1 else (-a.push if 4.0 <= t < 4.1 else 0.0)
        env.clear_push()
        if f:
            env.apply_push(env.push_body, f)
        o, r, term, trunc, _ = env.step(policy(o))
        if k % every == 0:
            fr = env.render().copy()
            if f:
                fr[:8] = (235, 161, 0)
            frames.append(fr)
        if term:
            fell = True
            frames += [frames[-1]] * a.fps
            break
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    imageio.mimsave(a.out, frames, duration=1000 / a.fps, loop=0)
    try:
        imageio.mimsave(os.path.splitext(a.out)[0] + ".mp4", frames, fps=a.fps)
    except Exception as e:  # no ffmpeg backend
        print("mp4 skipped:", e)
    print(f"{title}: {'FELL' if fell else 'balanced'} -> {a.out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
