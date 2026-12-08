"""Train a single agent.

    python -m rlbalance.train --env wheeled --algo sac --policy cheb --degree 4 \
        --steps 100000 --seed 0 --out results

Writes  results/<run_name>/{config.json, log.csv, model.pt}.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .algos import make_agent, describe
from .envs import make_env
from .evaluate import make_eval_fn, evaluate, as_policy


def run_name(cfg):
    pol = cfg["policy"]
    if pol == "cheb":
        pol += f"-d{cfg.get('degree', 4)}-{cfg.get('basis', 'tensor')}"
        if cfg.get("family", "chebyshev") != "chebyshev":
            pol += f"-{cfg['family']}"
    tag = f"_{cfg['tag']}" if cfg.get("tag") else ""
    return f"{cfg['env']}_{cfg['algo']}_{pol}{tag}_s{cfg['seed']}"


ENV_KEYS = ("max_steps", "reward_type", "obs_noise", "domain_rand", "init_range",
            "pos_weight", "xdot_weight")
AGENT_SKIP = ("env", "algo", "seed", "steps", "eval_every", "out", "tag", "eval_episodes",
              "verbose") + ENV_KEYS


def train_one(cfg: dict, verbose=True):
    cfg = dict(cfg)
    torch.set_num_threads(1)
    name = run_name(cfg)
    out = os.path.join(cfg.get("out", "results"), name)
    if os.path.exists(os.path.join(out, "model.pt")):
        if verbose:
            print(f"skip (done): {name}")
        return out
    os.makedirs(out, exist_ok=True)
    env_kw = {k: cfg[k] for k in ENV_KEYS if k in cfg and cfg[k] is not None}
    eval_kw = {k: v for k, v in env_kw.items() if k != "domain_rand"}  # evaluate on nominal model
    env = make_env(cfg["env"], **env_kw)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    agent_kw = {k: v for k, v in cfg.items() if k not in AGENT_SKIP and v is not None}
    agent = make_agent(cfg["algo"], obs_dim, act_dim, seed=cfg["seed"], **agent_kw)
    eval_fn = make_eval_fn(cfg["env"], cfg.get("eval_episodes", 10), eval_kw)
    meta = {**cfg, **describe(agent), "run_name": name}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    if verbose:
        print(f"=== {name}  actor params: {meta['actor_params']}", flush=True)
    t0 = time.time()
    rows = agent.train(env, eval_fn, cfg["steps"], cfg.get("eval_every", 5000),
                       seed=cfg["seed"], verbose=verbose)
    df = pd.DataFrame(rows)
    for k in ("env", "algo", "policy", "degree", "basis", "family", "seed", "tag"):
        df[k] = cfg.get(k, meta.get(k))
    df["actor_params"] = meta["actor_params"]
    df.to_csv(os.path.join(out, "log.csv"), index=False)
    final = evaluate(make_env(cfg["env"], **eval_kw), as_policy(agent), 50, seed=777)
    final.update(train_time=time.time() - t0)
    with open(os.path.join(out, "final.json"), "w") as f:
        json.dump(final, f, indent=2)
    agent.save(os.path.join(out, "model.pt"))
    return out


def load_agent(run_dir):
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    env_kw = {k: cfg[k] for k in ENV_KEYS if k in cfg and cfg[k] is not None}
    env = make_env(cfg["env"], **env_kw)
    agent_kw = {k: v for k, v in cfg.items()
                if k not in AGENT_SKIP and k not in ("actor_params", "run_name") and v is not None}
    agent_kw.pop("algo_name", None)
    agent = make_agent(cfg["algo"], env.observation_space.shape[0], env.action_space.shape[0],
                       seed=cfg["seed"], **agent_kw)
    agent.load(os.path.join(run_dir, "model.pt"))
    return agent, cfg


def str2val(s):
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(s.lower(), s)


def main():
    p = argparse.ArgumentParser()
    from .envs import ALL_ENVS
    p.add_argument("--env", default="wheeled", choices=list(ALL_ENVS))
    p.add_argument("--algo", default="sac", choices=["sac", "td3", "ddpg", "ppo", "ars"])
    p.add_argument("--policy", default="mlp", choices=["mlp", "cheb", "linear"])
    p.add_argument("--degree", type=int, default=4)
    p.add_argument("--basis", default="tensor", choices=["tensor", "total"])
    p.add_argument("--family", default="chebyshev",
                   choices=["chebyshev", "legendre", "monomial", "cosine"])
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="")
    p.add_argument("--set", nargs="*", default=[], help="extra key=value (agent or env)")
    a = p.parse_args()
    cfg = {k: v for k, v in vars(a).items() if k != "set"}
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = str2val(v)
    train_one(cfg)


if __name__ == "__main__":
    main()
