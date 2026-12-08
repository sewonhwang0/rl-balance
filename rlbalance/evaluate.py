"""Evaluation utilities: returns, region-of-attraction maps, push recovery,
and linearisation / Jacobian analysis of learned policies vs LQR."""
from __future__ import annotations

import numpy as np
import torch

from .envs import make_env
from .lqr import equilibrium, linearize, reduced_index, uncontrollable_invariants, controllable_rho


def as_policy(agent_or_ctrl):
    """Turn an Agent or an LQRController into obs -> action."""
    if hasattr(agent_or_ctrl, "act"):
        return lambda o: agent_or_ctrl.act(o, deterministic=True)
    return agent_or_ctrl


def rollout(env, policy, seed=None, init=None):
    if hasattr(policy, "bind"):
        policy.bind(env)
    o, _ = env.reset(seed=seed, options={"init": init} if init is not None else None)
    ret, n, term, info = 0.0, 0, False, {"obs_phys": env._obs_phys(env.data)}
    us = []
    while True:
        a = policy(o)
        us.append(np.asarray(a).copy())
        o, r, term, trunc, info = env.step(a)
        ret += r
        n += 1
        if term or trunc:
            break
    us = np.array(us)
    o_phys = info["obs_phys"]
    if getattr(env, "term_is_success", False):     # goal-reaching tasks: termination = success
        success = bool(term) and env.success(o_phys)
    else:
        success = (not term) and env.success(o_phys)
    smooth = float(np.mean(np.abs(np.diff(us, axis=0)))) if len(us) > 1 else 0.0
    energy = float(np.mean(us ** 2))
    return dict(ret=ret, length=n, success=success, smoothness=smooth, energy=energy)


def evaluate(env, policy, n_episodes=10, seed=10_000):
    rs = [rollout(env, policy, seed=seed + k) for k in range(n_episodes)]
    return {"return": float(np.mean([r["ret"] for r in rs])),
            "success": float(np.mean([r["success"] for r in rs])),
            "length": float(np.mean([r["length"] for r in rs])),
            "smoothness": float(np.mean([r["smoothness"] for r in rs])),
            "energy": float(np.mean([r["energy"] for r in rs]))}


def make_eval_fn(env_name, n_episodes=10, env_kw=None):
    env = make_env(env_name, **(env_kw or {}))

    def fn(agent):
        return evaluate(env, as_policy(agent), n_episodes)
    return fn


# ------------------------------------------------------------------ ROA
def roa_grid(env_name, policy, n=25, env_kw=None):
    """Success / return on an n x n grid of initial conditions given by
    env.roa_axes (e.g. theta0 x theta_dot0 for the wheeled pendulum)."""
    env = make_env(env_name, **(env_kw or {}))
    (na, ra), (nb, rb) = env.roa_axes
    A = np.linspace(-ra, ra, n)
    B = np.linspace(-rb, rb, n)
    succ = np.zeros((n, n))
    ret = np.zeros((n, n))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            r = rollout(env, policy, init=env.init_from_grid(a, b))
            succ[j, i], ret[j, i] = r["success"], r["ret"]
    return dict(a=A, b=B, success=succ, ret=ret, a_name=na, b_name=nb,
                area=float(succ.mean()))


# ------------------------------------------------------------------ push
def max_push(env_name, policy, n_trials=5, t_push=1.0, duration=0.1,
             f_max=400.0, iters=10, env_kw=None, seed=20_000):
    """Largest horizontal impulse force (N, applied for `duration` s) on the
    top body from which the controller still recovers.  Binary search,
    averaged over trials with random initial states."""
    env = make_env(env_name, **(env_kw or {}))
    if hasattr(policy, "bind"):
        policy.bind(env)
    k_push = int(round(t_push / env.dt))
    k_dur = max(1, int(round(duration / env.dt)))

    def survives(force, s):
        o, _ = env.reset(seed=s)
        for k in range(env.max_steps):
            if k == k_push:
                env.apply_push(env.push_body, force)
            if k == k_push + k_dur:
                env.clear_push()
            o, r, term, trunc, info = env.step(policy(o))
            if term:
                env.clear_push()
                return False
            if trunc:
                break
        env.clear_push()
        return True

    out = []
    for t in range(n_trials):
        res = []
        for sign in (+1, -1):
            lo, hi = 0.0, f_max
            if not survives(0.0, seed + t):
                res.append(0.0)
                continue
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                if survives(sign * mid, seed + t):
                    lo = mid
                else:
                    hi = mid
            res.append(lo)
        out.append(np.mean(res))
    return float(np.mean(out)), float(np.std(out))


# ------------------------------------------------------------------ Jacobian
def policy_jacobian(agent, obs0):
    """d action / d obs of the deterministic policy at obs0 (normalised obs)."""
    o = torch.as_tensor(obs0, dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    a = agent.actor.deterministic(o)
    J = []
    for k in range(a.shape[1]):
        g, = torch.autograd.grad(a[0, k], o, retain_graph=True)
        J.append(g[0].numpy())
    return np.array(J, dtype=np.float64), a.detach().numpy()[0]


def linear_analysis(env_name, agent, lqr=None, env_kw=None):
    """Compare a learned policy with LQR around the upright equilibrium.

    Closed-loop matrix of the policy: A + B J C, where J = d pi / d obs and
    C = d obs / d x.  Returns spectral radii (discrete time; < 1 = locally
    stable), the equivalent continuous-time eigenvalues log(lambda)/dt, the
    policy Jacobian in observation coordinates, the LQR gain in the same
    coordinates (-K_obs) and their cosine similarity."""
    env = make_env(env_name, **(env_kw or {}))
    x_eq = equilibrium(env)
    A, B, C = linearize(env, x_eq)
    idx = reduced_index(env)
    A, B, C = A[np.ix_(idx, idx)], B[idx], C[:, idx]
    o_eq = env.obs_from_full_state(x_eq)
    J, a_eq = policy_jacobian(agent, o_eq)
    Acl = A + B @ J @ C
    eig = np.linalg.eigvals(Acl)
    L = uncontrollable_invariants(A, B)
    # rho on the controllable part: conserved invariants (rola-bola rolling
    # constraint) have eigenvalue exactly 1 under *any* feedback
    res = dict(J=J, a_eq=a_eq, eig=eig, rho=controllable_rho(A, B, Acl, L),
               rho_full=float(np.max(np.abs(eig))), n_invariants=len(L),
               eig_ct=np.log(eig.astype(complex)) / env.dt)
    if lqr is not None:
        g = -lqr.K_obs.ravel()
        res.update(lqr_gain=g, lqr_eig=lqr.closed_loop_eigs, lqr_rho=lqr.rho,
                   cos_sim=float(J.ravel() @ g / (np.linalg.norm(J) * np.linalg.norm(g) + 1e-12)))
    return res
