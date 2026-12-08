"""Run a grid of experiments in parallel (resumable: finished runs are skipped).

Examples
--------
# main comparison: 5 algorithms x {MLP, Chebyshev} x 5 seeds on the wheeled pendulum
python run_experiments.py --envs wheeled --algos sac td3 ddpg ppo ars \
    --policies mlp cheb --seeds 0 1 2 3 4 --steps 100000 --n_jobs 4

# degree sweep for Chebyshev SAC
python run_experiments.py --envs wheeled --algos sac --policies cheb \
    --sweep degree=2,3,4,5,6 --seeds 0 1 2 --tag degsweep

# rola-bola with the total-degree basis
python run_experiments.py --envs rolabola --algos sac td3 ppo --policies mlp cheb \
    --set basis=total degree=4 --steps 300000

# hyper-parameter ablation (fixed vs automatic SAC temperature)
python run_experiments.py --envs wheeled --algos sac --policies mlp --sweep alpha=auto,0.05,0.2
"""
import argparse
import itertools
import multiprocessing as mp
import os
import traceback

from rlbalance.train import train_one, str2val, run_name
from rlbalance.envs import make_env

_OBS_DIM = {}


def obs_dim(env):
    if env not in _OBS_DIM:
        _OBS_DIM[env] = make_env(env).observation_space.shape[0]
    return _OBS_DIM[env]

# sensible per-algorithm defaults for the policy classes
ARS_POLICY_MAP = {"mlp": "mlp", "cheb": "cheb", "linear": "linear"}


def _worker(cfg):
    try:
        return train_one(cfg, verbose=cfg.get("verbose", True))
    except Exception:
        traceback.print_exc()
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=["wheeled"])
    p.add_argument("--algos", nargs="+", default=["sac", "td3", "ddpg", "ppo", "ars"])
    p.add_argument("--policies", nargs="+", default=["mlp", "cheb"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--n_jobs", type=int, default=max(1, os.cpu_count() or 1))
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="")
    p.add_argument("--set", nargs="*", default=[], help="fixed key=value for all runs")
    p.add_argument("--sweep", nargs="*", default=[], help="key=v1,v2,... (cartesian product)")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()

    fixed = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        fixed[k] = str2val(v)
    sweep_keys, sweep_vals = [], []
    for kv in a.sweep:
        k, v = kv.split("=", 1)
        sweep_keys.append(k)
        sweep_vals.append([str2val(x) for x in v.split(",")])

    cfgs = []
    for env, algo, pol, seed in itertools.product(a.envs, a.algos, a.policies, a.seeds):
        for combo in itertools.product(*sweep_vals) if sweep_vals else [()]:
            cfg = dict(env=env, algo=algo, policy=pol, seed=seed, steps=a.steps,
                       eval_every=a.eval_every, out=a.out, verbose=a.n_jobs == 1, **fixed)
            if pol == "cheb" and "basis" not in fixed and obs_dim(env) > 6:
                cfg["basis"] = "total"   # tensor basis (d+1)^n is too large for n > 6
            tag = [a.tag] if a.tag else []
            for k, v in zip(sweep_keys, combo):
                cfg[k] = v
                if k not in ("degree", "basis", "family"):
                    tag.append(f"{k}{v}")
            cfg["tag"] = "-".join(tag)
            cfgs.append(cfg)
    print(f"{len(cfgs)} runs -> {a.out}  (n_jobs={a.n_jobs})")
    if a.dry:
        for c in cfgs:
            print(" ", run_name(c))
        return
    if a.n_jobs == 1:
        for c in cfgs:
            _worker(c)
    else:
        with mp.get_context("fork").Pool(a.n_jobs) as pool:
            for i, out in enumerate(pool.imap_unordered(_worker, cfgs), 1):
                print(f"[{i}/{len(cfgs)}] finished {out}", flush=True)


if __name__ == "__main__":
    main()
