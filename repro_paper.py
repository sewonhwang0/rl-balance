"""Reproduction of Huber et al. (ICML 2026), "Chebyshev Policies and the Mountain Car Problem",
with the paper's own tools: Stable-Baselines3 / sb3-contrib and the RL Baselines3 Zoo
hyperparameters, the paper's polynomial degrees and its evaluation protocol. Size-matched MLP
actors are added, and every configuration is reported both as a mean over seeds and as the best
of all seeds (the paper selects the best of 20 agents for some of its tables).

Chebyshev policy (paper Sec. 4, App. C.8): observations are mapped linearly onto [-1, 1] with the
observation bounds, expanded into the tensor-product Chebyshev basis of max-degree d
((d+1)^n features, the constant T_0...T_0 included), and fed to "a single neuron with linear
activation" (net_arch = []). For PPO the value function is linear in the same features
(a Chebyshev critic, as in the paper). For SAC the critics stay MLPs on top of the features.
With gSDE (use_sde) the exploration noise is linear in the features as well.

Evaluation (paper Sec. 5): deterministic policy,
  * MountainCarContinuous-v0: 100 evenly spaced start positions x0 in [-0.6, -0.4], v0 = 0;
  * Pendulum-v1: 50 x 50 evenly spaced start states, angle in [-pi, pi], velocity in [-1, 1].

Usage:
  python repro_paper.py run --env mcar --algo ppo --policy cheb --seed 0 --out results_paper
  python repro_paper.py grid --out results_paper --seeds 0 1 2 3 4 5 6 7 8 9 --n_jobs 4
  python repro_paper.py summary --out results_paper
"""
import argparse
import copy
import itertools
import json
import os
import time
from multiprocessing import Pool

import gymnasium as gym
import numpy as np

GYM = {"mcar": "MountainCarContinuous-v0", "pendulum": "Pendulum-v1"}

# Harder-exploration variants (Stages 12-13). Each key maps to (base task, options):
#   mcar_pXX     : Mountain Car with engine power XX * 1e-4 (default 15). Less power means more swings
#                  before the first reward, so the "do nothing" optimum is harder to leave.
#   pendsparseXX : Pendulum with a sparse reward: +1 while cos(theta) > XX/100 and |theta_dot| < 2,
#                  else 0. Same dynamics, observations and actions as Pendulum-v1.
VARIANTS = {f"mcar_p{p:02d}": ("mcar", dict(power=p * 1e-4)) for p in (15, 10, 7, 5)}
VARIANTS.update({f"pendsparse{c}": ("pendulum", dict(sparse=c / 100)) for c in (50, 90)})


def base(env):
    return VARIANTS[env][0] if env in VARIANTS else env


class SparseUpright(gym.Wrapper):
    def __init__(self, env, cos_min):
        super().__init__(env)
        self.cos_min = cos_min

    def step(self, a):
        o, _, term, trunc, info = self.env.step(a)
        th, thd = self.env.unwrapped.state
        r = float(np.cos(th) > self.cos_min and abs(thd) < 2.0)
        return o, r, term, trunc, info


def make_raw_env(env):
    b, opt = VARIANTS.get(env, (env, {}))
    e = gym.make(GYM[b])
    if "power" in opt:
        e.unwrapped.power = opt["power"]
    if "sparse" in opt:
        e = SparseUpright(e, opt["sparse"])
    return e
DEGREE = {("mcar", "ppo"): 3, ("mcar", "sac"): 3, ("mcar", "ars"): 3,   # paper: CH-3 on Mountain Car
          ("pendulum", "ppo"): 5, ("pendulum", "sac"): 5, ("pendulum", "ars"): 6}
STEPS_CHEB = {("mcar", "ppo"): 70_000, ("mcar", "ars"): 80_000}         # paper App. C.1

# RL Baselines3 Zoo hyperparameters (rl_zoo3 2.x, hyperparams/*.yml), copied so that the
# notebook does not depend on the rl_zoo3 package version.
ZOO = {
    ("mcar", "ppo"): dict(normalize=dict(norm_obs=True, norm_reward=True), n_envs=1, n_timesteps=20_000,
                          kw=dict(batch_size=256, n_steps=8, gamma=0.9999, learning_rate=7.77e-05,
                                  ent_coef=0.00429, clip_range=0.1, n_epochs=10, gae_lambda=0.9,
                                  max_grad_norm=5, vf_coef=0.19, use_sde=True),
                          pk=dict(log_std_init=-3.29, ortho_init=False)),
    ("pendulum", "ppo"): dict(normalize=None, n_envs=4, n_timesteps=100_000,
                              kw=dict(n_steps=1024, gae_lambda=0.95, gamma=0.9, n_epochs=10, ent_coef=0.0,
                                      learning_rate=1e-3, clip_range=0.2, use_sde=True, sde_sample_freq=4),
                              pk=dict()),
    ("mcar", "sac"): dict(normalize=None, n_envs=1, n_timesteps=50_000,
                          kw=dict(learning_rate=3e-4, buffer_size=50_000, batch_size=512, ent_coef=0.1,
                                  train_freq=32, gradient_steps=32, gamma=0.9999, tau=0.01,
                                  learning_starts=0, use_sde=True),
                          pk=dict(log_std_init=-3.67, net_arch=[64, 64], use_expln=True)),
    ("pendulum", "sac"): dict(normalize=None, n_envs=1, n_timesteps=20_000,
                              kw=dict(learning_rate=1e-3), pk=dict()),
    ("mcar", "ars"): dict(normalize=dict(norm_obs=True, norm_reward=False), n_envs=1, n_timesteps=500_000,
                          kw=dict(learning_rate=0.018, n_delta=4, n_top=1, delta_std=0.2, zero_policy=False),
                          pk=dict(net_arch=[16])),
    ("pendulum", "ars"): dict(normalize=dict(norm_obs=True, norm_reward=False), n_envs=1, n_timesteps=2_000_000,
                              kw=dict(learning_rate=0.018, n_delta=4, n_top=1, delta_std=0.1, zero_policy=False),
                              pk=dict(net_arch=[16])),
}


# ----------------------------------------------------------------------------- Chebyshev features
def cheb_1d(x, d):
    """T_0..T_d at x (x in [-1, 1]); returns (..., d+1)."""
    T = [np.ones_like(x), x]
    for _ in range(2, d + 1):
        T.append(2 * x * T[-1] - T[-2])
    return np.stack(T[: d + 1], axis=-1)


class ChebyshevFeatures(gym.ObservationWrapper):
    """obs -> tensor-product Chebyshev basis of max-degree d on the bound-scaled observation."""

    def __init__(self, env, degree):
        super().__init__(env)
        lo = env.observation_space.low.astype(np.float64)
        hi = env.observation_space.high.astype(np.float64)
        self.c, self.s, self.d, self.n = 0.5 * (hi + lo), 0.5 * (hi - lo), degree, lo.size
        nf = (degree + 1) ** self.n
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (nf,), np.float32)

    def observation(self, o):
        x = np.clip((np.asarray(o, np.float64) - self.c) / self.s, -1, 1)
        T = cheb_1d(x, self.d)                      # (n, d+1)
        f = T[0]
        for i in range(1, self.n):
            f = np.multiply.outer(f, T[i])
        return f.reshape(-1).astype(np.float32)


# ----------------------------------------------------------------------------- one run
# Budgets and settings of the harder variants; identical for every actor of a variant
VARIANT_STEPS = {("mcar", "sac"): 50_000, ("mcar", "ppo"): 70_000,
                 ("pendulum", "sac"): 50_000, ("pendulum", "ppo"): 200_000}


def config(env, algo, policy, arch=None, steps=None, degree=None):
    b = base(env)
    z = copy.deepcopy(ZOO[(b, algo)])
    if env in VARIANTS:
        z["n_timesteps"] = VARIANT_STEPS[(b, algo)]
        if b == "pendulum" and algo == "ppo":
            z["kw"]["gamma"] = 0.99     # a 10-step horizon (gamma 0.9) cannot see a sparse reward
    kw, pk = z["kw"], z["pk"]
    norm = z["normalize"]
    deg = None
    if policy == "cheb":
        deg = degree or DEGREE[(b, algo)]
        norm = (dict(norm_obs=False, norm_reward=norm["norm_reward"]) if norm and norm.get("norm_reward") else None)
        if algo == "ppo":
            pk["net_arch"] = dict(pi=[], vf=[])               # linear actor and linear (Chebyshev) critic
        elif algo == "sac":
            pk["net_arch"] = dict(pi=[], qf=pk.get("net_arch", [256, 256]))
        else:                                                 # ARS: single neuron, no bias
            pk = dict(net_arch=[], with_bias=False)
        n_steps = steps or (z["n_timesteps"] if env in VARIANTS else STEPS_CHEB.get((env, algo), z["n_timesteps"]))
    else:
        if arch is not None:                                  # size-matched MLP actor
            if algo == "ppo":
                pk["net_arch"] = dict(pi=list(arch), vf=[64, 64])
            elif algo == "sac":
                pk["net_arch"] = dict(pi=list(arch), qf=pk.get("net_arch", [256, 256]))
            else:
                pk["net_arch"] = list(arch)
        n_steps = steps or z["n_timesteps"]
    return dict(env=env, algo=algo, policy=policy, degree=deg, arch=arch, n_timesteps=int(n_steps),
                n_envs=z["n_envs"], normalize=norm, kw=kw, pk=pk)


def run_name(env, algo, policy, degree=None, arch=None, seed=0, tag=""):
    p = f"cheb{degree}" if policy == "cheb" else ("mlp" if arch is None else "mlp" + "x".join(map(str, arch)))
    return f"{env}_{algo}_{p}{'_' + tag if tag else ''}_s{seed}"


def make_env_fn(env, deg):
    def f():
        e = make_raw_env(env)
        return ChebyshevFeatures(e, deg) if deg else e
    return f


def actor_params(model, algo):
    import torch.nn as nn
    p = model.policy
    if algo == "ars":
        mods = [p.action_net]
    elif algo == "ppo":
        mods = [p.mlp_extractor.policy_net, p.action_net]
    else:
        mods = [p.actor.latent_pi, p.actor.mu]
    return int(sum(q.numel() for m in mods if isinstance(m, nn.Module) for q in m.parameters()))


def evaluate(model, cfg, vecnorm=None):
    env = make_raw_env(cfg["env"])
    feat = ChebyshevFeatures(env, cfg["degree"]) if cfg["degree"] else None
    b = base(cfg["env"])
    if b == "mcar":
        starts = [np.array([x0, 0.0]) for x0 in np.linspace(-0.6, -0.4, 100)]
    else:
        starts = [np.array([a, v]) for a in np.linspace(-np.pi, np.pi, 50) for v in np.linspace(-1, 1, 50)]
    rets, succ = [], []
    for st in starts:
        env.reset(seed=0)
        u = env.unwrapped
        u.state = st.astype(np.float64)
        o = u._get_obs() if hasattr(u, "_get_obs") else np.array(u.state, dtype=np.float32)
        R, done, t, term = 0.0, False, 0, False
        while not done:
            x = feat.observation(o) if feat else np.asarray(o, np.float32)
            if vecnorm is not None:
                x = vecnorm.normalize_obs(x[None])[0]
            a, _ = model.predict(x, deterministic=True)
            o, r, term, trunc, _ = env.step(a)
            R += r
            done = term or trunc
            t += 1
        rets.append(R)
        if b == "mcar":
            succ.append(bool(term))
        else:
            th, thd = u.state
            succ.append(bool(np.cos(th) > 0.95 and abs(thd) < 1.0))
    return float(np.mean(rets)), float(np.std(rets)), float(np.mean(succ))


def run(env, algo, policy, seed=0, out="results_paper", arch=None, steps=None, degree=None, tag=""):
    import torch
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize
    from sb3_contrib import ARS
    torch.set_num_threads(1)
    cfg = config(env, algo, policy, arch, steps, degree)
    name = run_name(env, algo, policy, cfg["degree"], arch, seed, tag)
    d = os.path.join(out, name)
    if os.path.exists(os.path.join(d, "result.json")):
        return name, "cached"
    os.makedirs(d, exist_ok=True)
    venv = make_vec_env(make_env_fn(env, cfg["degree"]), n_envs=cfg["n_envs"], seed=seed)
    vn = None
    if cfg["normalize"]:
        venv = vn = VecNormalize(venv, gamma=cfg["kw"].get("gamma", 0.99), **cfg["normalize"])
    pk = dict(cfg["pk"])
    with_bias = pk.pop("with_bias", None)
    Algo = dict(ppo=PPO, sac=SAC, ars=ARS)[algo]
    if algo == "ars":
        pol = "LinearPolicy" if with_bias is False else "MlpPolicy"
        if with_bias is False:
            pk = {}
        model = Algo(pol, venv, seed=seed, policy_kwargs=pk, verbose=0, **cfg["kw"])
    else:
        model = Algo("MlpPolicy", venv, seed=seed, policy_kwargs=pk, verbose=0, **cfg["kw"])
    t0 = time.time()
    model.learn(total_timesteps=cfg["n_timesteps"])
    train_time = time.time() - t0
    if vn is not None:
        vn.training = False
    obs_norm = vn if (vn is not None and cfg["normalize"].get("norm_obs")) else None
    mean, std, succ = evaluate(model, cfg, obs_norm)
    res = dict(name=name, seed=seed, tag=tag, actor_params=actor_params(model, algo), eval_return=mean,
               eval_std=std, eval_success=succ, train_time=train_time,
               **{k: v for k, v in cfg.items() if k not in ("kw", "pk")}, kw=cfg["kw"], pk=str(cfg["pk"]))
    model.save(os.path.join(d, "model"))
    if vn is not None:
        vn.save(os.path.join(d, "vecnormalize.pkl"))
    json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=1)
    return name, f"return {mean:.2f} success {succ:.2f} params {res['actor_params']} ({train_time:.0f}s)"


# ----------------------------------------------------------------------------- grid and summary
# (env, algo, policy, arch): the paper's settings plus size-matched MLP actors
GRID = [
    ("mcar", "ppo", "mlp", None), ("mcar", "ppo", "cheb", None), ("mcar", "ppo", "mlp", (4,)),
    ("mcar", "sac", "mlp", None), ("mcar", "sac", "cheb", None), ("mcar", "sac", "mlp", (4,)),
    ("mcar", "ars", "mlp", None), ("mcar", "ars", "cheb", None), ("mcar", "ars", "mlp", (4,)),
    ("pendulum", "ppo", "mlp", None), ("pendulum", "ppo", "cheb", None), ("pendulum", "ppo", "mlp", (12, 12)),
    ("pendulum", "sac", "mlp", None), ("pendulum", "sac", "cheb", None), ("pendulum", "sac", "mlp", (12, 12)),
    ("pendulum", "ars", "mlp", None), ("pendulum", "ars", "cheb", None), ("pendulum", "ars", "mlp", (16, 16)),
]


# Stage 12: Mountain Car exploration ladder; Stage 13: sparse-reward Pendulum.
# Actors: Chebyshev (paper degree), Chebyshev d1 (linear in the observation), size-matched MLP, RL Zoo MLP.
GRID_MCAR_LADDER = [(f"mcar_p{p:02d}", a, pol, ar, d) for p in (15, 10, 7, 5) for a in ("sac", "ppo")
                    for pol, ar, d in (("cheb", None, 3), ("cheb", None, 1), ("mlp", (4,), None), ("mlp", None, None))]
GRID_PEND_SPARSE = [(f"pendsparse{c}", a, pol, ar, d) for c in (50, 90) for a in ("sac", "ppo")
                    for pol, ar, d in (("cheb", None, 5), ("cheb", None, 1), ("mlp", (12, 12), None), ("mlp", None, None))]
GRIDS = {"paper": [(e, a, p, ar, None) for e, a, p, ar in GRID],
         "mcar_ladder": GRID_MCAR_LADDER, "pend_sparse": GRID_PEND_SPARSE}


def _job(a):
    try:
        return run(**a)
    except Exception as e:  # noqa: BLE001
        return run_name(a["env"], a["algo"], a["policy"], a.get("degree"), a.get("arch"), a["seed"]), f"FAILED {e!r}"


def grid(out, seeds, n_jobs, envs=None, algos=None, which="paper"):
    jobs = [dict(env=e, algo=a, policy=p, arch=ar, degree=d, seed=s, out=out)
            for (e, a, p, ar, d), s in itertools.product(GRIDS[which], seeds)
            if (not envs or e in envs) and (not algos or a in algos)]
    # longest jobs first
    order = {"ars": 0, "sac": 1, "ppo": 2}
    jobs.sort(key=lambda j: (order[j["algo"]], base(j["env"]) != "pendulum"))
    print(len(jobs), "runs", flush=True)
    with Pool(n_jobs) as pool:
        for i, (name, msg) in enumerate(pool.imap_unordered(_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {name}: {msg}", flush=True)


def summary(out):
    import pandas as pd
    rows = [json.load(open(os.path.join(out, d, "result.json"))) for d in sorted(os.listdir(out))
            if os.path.exists(os.path.join(out, d, "result.json"))]
    if not rows:
        print("no results"); return None
    df = pd.DataFrame(rows)
    df["actor"] = df.apply(lambda r: f"Chebyshev d{int(r.degree)}" if r.policy == "cheb" else
                           ("MLP (zoo)" if r.arch is None or (isinstance(r.arch, float) and np.isnan(r.arch))
                            else "MLP " + "x".join(map(str, r.arch))), axis=1)
    g = df.groupby(["env", "algo", "actor"])
    t = g.agg(n=("seed", "size"), params=("actor_params", "first"),
              mean=("eval_return", "mean"), sd=("eval_return", "std"),
              best=("eval_return", "max"), worst=("eval_return", "min"),
              success=("eval_success", "mean"),
              solved=("eval_success", lambda x: int((x >= 0.9).sum()))).reset_index()
    t["ci95"] = 1.96 * t.sd / np.sqrt(t.n)
    t = t[["env", "algo", "actor", "n", "params", "mean", "ci95", "best", "worst", "success", "solved"]]
    print(t.round(2).to_string(index=False))
    t.to_csv(os.path.join(out, "summary_paper.csv"), index=False)
    with open(os.path.join(out, "summary_paper.md"), "w") as f:
        f.write(t.round(2).to_markdown(index=False))
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "grid", "summary"])
    ap.add_argument("--env"); ap.add_argument("--algo"); ap.add_argument("--policy", default="cheb")
    ap.add_argument("--arch", default=None, help="comma-separated hidden sizes of an MLP actor")
    ap.add_argument("--degree", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--envs", nargs="*", default=None); ap.add_argument("--algos", nargs="*", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--grid", default="paper", choices=["paper", "mcar_ladder", "pend_sparse"])
    ap.add_argument("--n_jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results_paper")
    a = ap.parse_args()
    if a.cmd == "run":
        arch = tuple(int(x) for x in a.arch.split(",")) if a.arch else None
        print(run(a.env, a.algo, a.policy, a.seed, a.out, arch, a.steps, a.degree, a.tag))
    elif a.cmd == "grid":
        grid(a.out, a.seeds, a.n_jobs, a.envs, a.algos, a.grid)
    else:
        summary(a.out)
