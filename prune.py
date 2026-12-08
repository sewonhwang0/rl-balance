"""Coefficient pruning of trained Chebyshev policies: how many terms does the
control law really need, and what does it look like as a formula?

For every Chebyshev run (no tag, SAC/TD3/DDPG/ARS; PPO skipped), the mean head
mu(s) = sum_alpha w_alpha T_alpha(s) is pruned to its k largest |w_alpha|, for
k = 1, 2, 3, 5, 8, 12, 20, 40, 80, 160, all.  Because |T_alpha| <= 1 on [-1, 1]^n,
|w_alpha| bounds the term's contribution, so it is a fair importance score.
Every pruned policy is evaluated on the nominal env (10 episodes, fixed seeds).

    python prune.py --results results --n_jobs 4

Writes results/analysis/prune.csv (one row per run x k) and
results/analysis/prune_formulas.md (the smallest law that keeps >= 95 % of the
full return, written out term by term, for seed 0 of each method).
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

from rlbalance.envs import make_env
from rlbalance.evaluate import evaluate, as_policy
from rlbalance.train import load_agent, ENV_KEYS


def train_env(cfg):
    """The environment the policy was trained in (reward weights, horizon), noise-free."""
    kw = {k: cfg[k] for k in ENV_KEYS if k in cfg and cfg[k] is not None
          and k not in ("domain_rand", "obs_noise")}
    return make_env(cfg["env"], **kw)

KS = [1, 2, 3, 5, 8, 12, 20, 40, 80, 160]


# ------------------------------------------------------------------ distillation
def monomial_indices(n, d):
    import itertools
    idx = [a for a in itertools.product(range(d + 1), repeat=n) if sum(a) <= d]
    idx.sort(key=lambda a: (sum(a), a[::-1]))
    return np.array(idx)


def monomials(X, idx):
    return np.prod(X[:, None, :] ** idx[None, :, :], axis=2)


def stlsq(Phi, y, lam, iters=10):
    """Sequentially thresholded least squares (SINDy, Brunton et al. 2016)."""
    c = np.linalg.lstsq(Phi, y, rcond=None)[0]
    for _ in range(iters):
        small = np.abs(c) < lam
        c[small] = 0.0
        big = ~small
        if not big.any():
            break
        c[big] = np.linalg.lstsq(Phi[:, big], y, rcond=None)[0]
    return c


class DistilledPolicy:
    def __init__(self, idx, coef, squash):
        self.idx, self.coef, self.squash = idx, coef, squash

    def __call__(self, o):
        x = np.clip(np.asarray(o, float), -1, 1)[None]
        mu = float((monomials(x, self.idx) @ self.coef)[0])
        return np.array([np.tanh(mu) if self.squash else np.clip(mu, -1, 1)])


def distill(agent, cfg, env, full_return, episodes, max_degree=3):
    """Fit the trained mean mu(s) with a sparse polynomial of total degree <= 3 in the
    normalised observation, on states visited by the trained policy (plus perturbed
    starts), and return the sparsest law that keeps >= 95 % of the full return."""
    if env.observation_space.shape[0] > 8 or agent.actor.mu.weight.shape[0] != 1:
        return None                                   # keep it to readable, 1-action laws
    rng = np.random.default_rng(0)
    pol = as_policy(agent)
    X = []
    for ep in range(30):
        o, _ = env.reset(seed=900 + ep)
        for t in range(env.max_steps):
            X.append(np.clip(o, -1, 1))
            a = pol(o)
            if ep % 2:                                 # perturbed rollouts widen the data
                a = np.clip(a + 0.3 * rng.standard_normal(a.shape), -1, 1)
            o, r, term, trunc, _ = env.step(a)
            if term or trunc:
                break
    X = np.array(X)
    with torch.no_grad():
        y = agent.actor.mu(agent.actor.features(torch.as_tensor(X, dtype=torch.float32)))[:, 0].numpy()
    squash = cfg["algo"] != "ars"
    best = None
    for d in range(1, max_degree + 1):
        idx = monomial_indices(X.shape[1], d)
        Phi = monomials(X, idx)
        c_ls = np.linalg.lstsq(Phi, y, rcond=None)[0]
        scale = np.abs(c_ls).max()
        for frac in [0.3, 0.1, 0.03, 0.01, 0.0]:
            c = stlsq(Phi, y, frac * scale)
            nz = int((c != 0).sum())
            ev = evaluate(env, DistilledPolicy(idx, c, squash), episodes, seed=31337)
            rel = rel_return(ev["return"], full_return, env)
            r2 = 1 - np.mean((Phi @ c - y) ** 2) / max(np.var(y), 1e-12)
            cand = dict(degree=d, n_terms=nz, ret_rel=rel, success=ev["success"], r2=r2,
                        idx=idx, coef=c)
            if rel >= 0.95 and (best is None or nz < best["n_terms"]):
                best = cand
        if best is not None:
            break
    return best


def rel_return(ret, full, env):
    """Return relative to the full policy. Tasks whose returns are not positive (Pendulum-v1)
    are measured from env.return_floor, the return of a policy that achieves nothing."""
    floor = getattr(env, "return_floor", 0.0)
    if full is None or not np.isfinite(full) or full - floor <= 0:
        return np.nan
    return (ret - floor) / (full - floor)


def poly_str(idx, coef, names, scales=None):
    out = []
    for a, c in sorted(zip(idx.tolist(), coef), key=lambda t: (sum(t[0]), -abs(t[1]))):
        if c == 0:
            continue
        cc = c
        if scales is not None:                         # physical units: o_i = phys_i / s_i
            cc = c / np.prod(np.asarray(scales) ** np.asarray(a))
        mono = "\u00b7".join(f"{names[i]}" + (f"^{p}" if p > 1 else "") for i, p in enumerate(a) if p)
        out.append(f"{cc:+.3f}" + (f"*{mono}" if mono else ""))
    return " ".join(out) if out else "0"


def var_names(env):
    names = getattr(env, "obs_names", None)
    if names:
        return list(names)
    return [f"x{i + 1}" for i in range(env.observation_space.shape[0])]


def term_str(alpha, names):
    parts = [f"T{a}({names[i]})" for i, a in enumerate(alpha) if a > 0]
    return "1" if not parts else "·".join(parts)


def prune_run(args):
    run_dir, episodes = args
    torch.set_num_threads(1)
    try:
        agent, cfg = load_agent(run_dir)
        if cfg["policy"] not in ("cheb", "mlp") or cfg["algo"] == "ppo":
            return None
        # evaluate pruned / distilled laws in the training environment: in a weakly penalised
        # env, terms that matter for stability (e.g. position feedback) barely change the
        # return and would be dropped by the 95 %-of-return criterion
        env = train_env(cfg)
        if cfg["policy"] == "mlp":
            # MLP: no coefficients to prune; distil the same way for a fair comparison
            full = evaluate(env, as_policy(agent), episodes, seed=31337)["return"]
            dist = distill(agent, cfg, env, full, episodes)
            names = var_names(env)
            formula = dict(run=os.path.basename(run_dir), env=cfg["env"], algo=cfg["algo"],
                           policy="mlp", seed=cfg["seed"], k95=None, n_terms=None, bias=None,
                           terms=[], obs_scale=list(map(float, getattr(env, "obs_scale", []))))
            row = dict(run=os.path.basename(run_dir), env=cfg["env"], algo=cfg["algo"],
                       policy="mlp", seed=cfg["seed"], k=None, full_return=full)
            if dist is not None:
                scales = getattr(env, "obs_scale", None)
                formula["distilled"] = dict(
                    degree=dist["degree"], n_terms=dist["n_terms"], ret_rel=dist["ret_rel"],
                    success=dist["success"], r2=dist["r2"],
                    law_norm=poly_str(dist["idx"], dist["coef"], names),
                    law_phys=poly_str(dist["idx"], dist["coef"], names, scales) if scales is not None else None,
                    linear={names[i]: float(c) for a, c in zip(dist["idx"].tolist(), dist["coef"])
                            for i in range(len(a)) if sum(a) == 1 and a[i] == 1})
                row.update(distill_degree=dist["degree"], distill_terms=dist["n_terms"],
                           distill_ret_rel=dist["ret_rel"], distill_success=dist["success"])
            else:
                row.update(distill_degree=None, distill_terms=None, distill_ret_rel=None, distill_success=None)
            return [row], formula
        head = agent.actor.mu
        W0 = head.weight.detach().clone()          # [act_dim, M]
        b0 = head.bias.detach().clone()
        idx = agent.actor.features.idx.numpy()
        M = W0.shape[1]
        order = np.argsort(-W0.abs().max(0).values.numpy())   # importance over action dims
        rows = []
        full = None
        for k in KS + [M]:
            if k > M:
                continue
            keep = torch.zeros(M, dtype=torch.bool)
            keep[torch.as_tensor(order[:k])] = True
            with torch.no_grad():
                head.weight.copy_(W0 * keep)
                head.bias.copy_(b0)
            ev = evaluate(env, as_policy(agent), episodes, seed=31337)
            rows.append(dict(run=os.path.basename(run_dir), env=cfg["env"], algo=cfg["algo"],
                             policy="cheb", family=cfg.get("family", "chebyshev"), degree=cfg.get("degree"),
                             seed=cfg["seed"], k=k, n_terms=M, frac=k / M,
                             ret=ev["return"], success=ev["success"], smoothness=ev["smoothness"]))
            if k == M:
                full = ev["return"]
        with torch.no_grad():
            head.weight.copy_(W0)
        for r in rows:
            r["ret_rel"] = rel_return(r["ret"], full, env)
        # smallest k with >= 95 % of the full return
        k95 = min((r["k"] for r in rows if r["ret_rel"] >= 0.95), default=M)
        names = var_names(env)
        terms = [(float(W0[0, j]), term_str(idx[j], names)) for j in order[:k95]]
        formula = dict(run=os.path.basename(run_dir), env=cfg["env"], algo=cfg["algo"],
                       seed=cfg["seed"], k95=int(k95), n_terms=int(M), bias=float(b0[0]),
                       terms=terms, obs_scale=list(map(float, getattr(env, "obs_scale", []))))
        dist = distill(agent, cfg, env, full, episodes) if full else None
        if dist is not None:
            scales = getattr(env, "obs_scale", None)
            formula.update(distilled=dict(
                degree=dist["degree"], n_terms=dist["n_terms"], ret_rel=dist["ret_rel"],
                success=dist["success"], r2=dist["r2"],
                law_norm=poly_str(dist["idx"], dist["coef"], names),
                law_phys=poly_str(dist["idx"], dist["coef"], names, scales) if scales is not None else None,
                linear={names[i]: float(c) for a, c in zip(dist["idx"].tolist(), dist["coef"])
                        for i in range(len(a)) if sum(a) == 1 and a[i] == 1}))
            for r in rows:
                r.update(distill_degree=dist["degree"], distill_terms=dist["n_terms"],
                         distill_ret_rel=dist["ret_rel"], distill_success=dist["success"])
        return rows, formula
    except Exception:
        traceback.print_exc()
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--n_jobs", type=int, default=max(1, os.cpu_count() or 1))
    a = p.parse_args()
    runs = []
    for d in sorted(glob.glob(os.path.join(a.results, "*"))):
        cfgf = os.path.join(d, "config.json")
        if not os.path.exists(os.path.join(d, "model.pt")) or not os.path.exists(cfgf):
            continue
        c = json.load(open(cfgf))
        if c.get("policy") in ("cheb", "mlp") and c.get("algo") != "ppo" \
                and (c.get("tag") or "") in ("", "posfix") \
                and c.get("env") in ("wheeled", "rolabola", "invpend", "pendulum", "mcar"):
            runs.append(d)
    print(f"pruning / distilling {len(runs)} runs (Chebyshev and MLP)")
    jobs = [(r, a.episodes) for r in runs]
    if a.n_jobs == 1:
        out = [prune_run(j) for j in jobs]
    else:
        with mp.get_context("fork").Pool(a.n_jobs) as pool:
            out = pool.map(prune_run, jobs)
    out = [o for o in out if o]
    if not out:
        return
    os.makedirs(os.path.join(a.results, "analysis"), exist_ok=True)
    df = pd.DataFrame([r for rows, _ in out for r in rows])
    df.to_csv(os.path.join(a.results, "analysis", "prune.csv"), index=False)
    # LQR gains in the same (normalised observation) coordinates, for comparison
    lqr_gain = {}
    try:
        from rlbalance.lqr import LQRController
        from rlbalance.envs import CUSTOM_ENVS
        for env_name in sorted({f["env"] for _, f in out} & set(CUSTOM_ENVS)):
            e = make_env(env_name)
            g = -LQRController(e).K_obs.ravel()
            lqr_gain[env_name] = dict(zip(var_names(e), map(float, g)))
    except Exception:
        traceback.print_exc()
    lines = ["# Pruned Chebyshev control laws\n",
             "Smallest number of terms keeping >= 95 % of the full return (seed 0). "
             "Variables are *normalised* observations (physical value / obs_scale); "
             "T_k is the k-th Chebyshev polynomial (T1(x) = x, T2(x) = 2x^2 - 1, T3(x) = 4x^3 - 3x).\n"]
    for _, f in sorted(out, key=lambda o: (o[1]["env"], o[1]["algo"], o[1]["seed"])):
        if f["seed"] != 0:
            continue
        pol = f.get("policy", "cheb")
        if pol == "mlp":
            lines.append(f"\n## {f['env']} / {f['algo'].upper()} / MLP\n")
        else:
            lines.append(f"\n## {f['env']} / {f['algo'].upper()} / Chebyshev: pruning keeps 95 % with "
                         f"{f['k95']} of {f['n_terms']} terms\n")
            if f["obs_scale"]:
                lines.append(f"obs_scale = {np.round(f['obs_scale'], 3).tolist()}\n")
            lines.append("```\nmu(s) = {:+.3f}".format(f["bias"]))
            for w, t in f["terms"][:30]:
                lines.append(f"\n      {w:+.3f} * {t}")
            if len(f["terms"]) > 30:
                lines.append(f"\n      ... ({len(f['terms']) - 30} more terms)")
            lines.append("\naction = tanh(mu)  (SAC/TD3/DDPG) or clip(mu) (ARS)\n```\n")
        dd = f.get("distilled")
        if dd:
            lines.append(f"\n**Distilled law** (total degree <= {dd['degree']}, {dd['n_terms']} monomials, "
                         f"R² = {dd['r2']:.3f} on visited states, {100 * dd['ret_rel']:.0f} % of the full return, "
                         f"success {dd['success']:.2f}):\n\n```\nmu = {dd['law_norm']}      (normalised obs)\n")
            if dd.get("law_phys"):
                lines.append(f"mu = {dd['law_phys']}      (physical units)\n")
            lines.append("```\n")
            if f["env"] in lqr_gain and dd["linear"]:
                lines.append("\n| linear coefficient | distilled RL law | LQR (u = -K x) |\n|---|---|---|\n")
                for v, g in lqr_gain[f["env"]].items():
                    lines.append(f"| {v} | {dd['linear'].get(v, 0.0):+.3f} | {g:+.3f} |\n")
    with open(os.path.join(a.results, "analysis", "prune_formulas.md"), "w") as fh:
        fh.write("".join(lines))
    # distillation summary: Chebyshev vs MLP (all seeds)
    dd = df.drop_duplicates("run")
    if "distill_terms" in dd:
        summ = dd.groupby(["env", "algo", "policy"])[["distill_degree", "distill_terms",
                                                      "distill_ret_rel", "distill_success"]].mean()
        summ.to_csv(os.path.join(a.results, "analysis", "distill_summary.csv"))
        print(summ.round(2).to_string())
    pr = df[df.policy == "cheb"]
    if len(pr):
        print(pr.groupby(["env", "algo", "k"])["ret_rel"].mean().unstack("k").round(2).to_string())


if __name__ == "__main__":
    main()
