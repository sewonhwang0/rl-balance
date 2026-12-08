"""Post-training analysis of every finished run (+ the LQR baseline).

For each run directory in --results it computes
    * region-of-attraction grid (success map over env.roa_axes)
    * maximum recoverable push force
    * linearisation around the upright equilibrium: closed-loop spectral
      radius of the learned policy, its Jacobian vs the LQR gain
and writes results/analysis/{summary.csv, roa_<run>.npz, linear_<run>.json}.

    python analyze.py --results results --n_jobs 4 --grid 25
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import traceback

import numpy as np
import pandas as pd
import torch

from rlbalance.envs import make_env, CUSTOM_ENVS
from rlbalance.evaluate import roa_grid, max_push, linear_analysis, as_policy, evaluate
from rlbalance.lqr import LQRController
from rlbalance.train import load_agent

_LQR = {}
# bump when the analysis changes; cached rows from older versions are refreshed
#   v2: rho on the controllable part (rolling invariant), sensor-noise robustness,
#       LQR with invariant factoring
ANALYSIS_VERSION = 2
NOISE_LEVELS = (0.005, 0.02, 0.05)   # std of Gaussian noise on the normalised observation


def lqr_for(env_name):
    if env_name not in _LQR:
        _LQR[env_name] = LQRController(make_env(env_name))
    return _LQR[env_name]


def _jsonable(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            if np.iscomplexobj(v) or k.startswith("eig") or k.endswith("eig"):
                v = v.astype(complex)
                out[k] = {"re": v.real.tolist(), "im": v.imag.tolist()}
            else:
                out[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def noise_and_linear(name, env_name, policy, agent, out_dir):
    """The cheap part of the analysis (re-run when ANALYSIS_VERSION changes)."""
    row = {"analysis_version": ANALYSIS_VERSION}
    for sigma in NOISE_LEVELS:
        ev = evaluate(make_env(env_name, obs_noise=sigma), policy, 20, seed=5151)
        row[f"noise{sigma}_success"] = ev["success"]
        row[f"noise{sigma}_return"] = ev["return"]
    if env_name not in CUSTOM_ENVS:      # standard Gymnasium tasks: no LQR / linearisation
        return row
    lqr = lqr_for(env_name)
    if agent is not None:
        lin = linear_analysis(env_name, agent, lqr)
        row.update(rho=lin["rho"], rho_full=lin["rho_full"], cos_sim_lqr=lin["cos_sim"],
                   a_eq=float(np.abs(lin["a_eq"]).max()))
        with open(os.path.join(out_dir, f"linear_{name}.json"), "w") as f:
            json.dump(_jsonable(lin), f)
    else:
        row.update(rho=lqr.rho, rho_full=float(np.max(np.abs(lqr.closed_loop_eigs))),
                   cos_sim_lqr=1.0, a_eq=0.0)
        with open(os.path.join(out_dir, f"linear_{name}.json"), "w") as f:
            json.dump(_jsonable({"eig": lqr.closed_loop_eigs, "J": -lqr.K_obs,
                                 "rho": lqr.rho}), f)
    return row


def analyze_controller(name, env_name, policy, agent, out_dir, grid, push_trials):
    if env_name not in CUSTOM_ENVS:      # ladder tasks: evaluation + sensor noise only
        ev = evaluate(make_env(env_name), policy, 20, seed=4242)
        row = dict(run=name, roa_area=None, push_mean=None, push_std=None)
        row.update({f"eval_{k}": v for k, v in ev.items()})
        row.update(noise_and_linear(name, env_name, policy, agent, out_dir))
        return row
    roa = roa_grid(env_name, policy, n=grid)
    np.savez(os.path.join(out_dir, f"roa_{name}.npz"), **{k: v for k, v in roa.items()})
    push_mean, push_std = max_push(env_name, policy, n_trials=push_trials)
    row = dict(run=name, roa_area=roa["area"], push_mean=push_mean, push_std=push_std)
    ev = evaluate(make_env(env_name), policy, 20, seed=4242)
    row.update({f"eval_{k}": v for k, v in ev.items()})
    row.update(noise_and_linear(name, env_name, policy, agent, out_dir))
    return row


def _work(args):
    run_dir, out_dir, grid, push_trials = args
    torch.set_num_threads(1)
    name = (run_dir[4:] + "_lqr") if run_dir.startswith("LQR:") else os.path.basename(run_dir)
    cache = os.path.join(out_dir, f"row_{name}.json")
    if os.path.exists(cache):          # already analysed (e.g. in an earlier Kaggle version)
        row = json.load(open(cache))
        if row.get("analysis_version", 1) >= ANALYSIS_VERSION:
            return row
        if not run_dir.startswith("LQR:"):
            # older cache: keep the expensive ROA/push numbers, refresh the cheap part
            try:
                agent, cfg = load_agent(run_dir)
                row.update(noise_and_linear(name, cfg["env"], as_policy(agent), agent, out_dir))
                with open(cache, "w") as f:
                    json.dump({k: (None if isinstance(v, float) and np.isnan(v) else v)
                               for k, v in row.items()}, f, default=float)
                return row
            except Exception:
                traceback.print_exc()
                return row
        # the LQR itself changed -> full re-analysis of the LQR row
    row = _work_uncached(run_dir, out_dir, grid, push_trials)
    if row is not None:
        with open(cache, "w") as f:
            json.dump({k: (None if isinstance(v, float) and np.isnan(v) else v)
                       for k, v in row.items()}, f, default=float)
    return row


def _work_uncached(run_dir, out_dir, grid, push_trials):
    try:
        if run_dir.startswith("LQR:"):
            env_name = run_dir[4:]
            ctrl = lqr_for(env_name)
            row = analyze_controller(f"{env_name}_lqr", env_name, ctrl, None, out_dir, grid, push_trials)
            row.update(env=env_name, algo="lqr", policy="linear", degree=None, basis=None,
                       seed=0, tag="", actor_params=int(np.size(ctrl.K)))
            return row
        agent, cfg = load_agent(run_dir)
        name = os.path.basename(run_dir)
        row = analyze_controller(name, cfg["env"], as_policy(agent), agent, out_dir, grid, push_trials)
        row.update(env=cfg["env"], algo=cfg["algo"], policy=cfg["policy"],
                   degree=cfg.get("degree") if cfg["policy"] == "cheb" else None,
                   basis=cfg.get("basis") if cfg["policy"] == "cheb" else None,
                   family=cfg.get("family", "chebyshev") if cfg["policy"] == "cheb" else None,
                   seed=cfg["seed"], tag=cfg.get("tag", ""), actor_params=cfg["actor_params"])
        return row
    except Exception:
        traceback.print_exc()
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--grid", type=int, default=25)
    p.add_argument("--push_trials", type=int, default=3)
    p.add_argument("--n_jobs", type=int, default=max(1, os.cpu_count() or 1))
    a = p.parse_args()
    out_dir = os.path.join(a.results, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    runs = sorted(d for d in glob.glob(os.path.join(a.results, "*"))
                  if os.path.exists(os.path.join(d, "model.pt")))
    envs = sorted({json.load(open(os.path.join(r, "config.json")))["env"] for r in runs})
    jobs = [(f"LQR:{e}", out_dir, a.grid, a.push_trials) for e in envs if e in CUSTOM_ENVS]
    jobs += [(r, out_dir, a.grid, a.push_trials) for r in runs]
    print(f"analysing {len(jobs)} controllers")
    if a.n_jobs == 1:
        rows = [_work(j) for j in jobs]
    else:
        with mp.get_context("fork").Pool(a.n_jobs) as pool:
            rows = pool.map(_work, jobs)
    df = pd.DataFrame([r for r in rows if r is not None])
    df.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    cols = ["roa_area", "push_mean", "rho"] + [f"noise{s}_success" for s in NOISE_LEVELS] + ["eval_return"]
    cols = [c for c in cols if c in df]
    print(df.groupby(["env", "algo", "policy"])[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
