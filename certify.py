"""SOS certification of the region of attraction (wheeled pendulum).

A learned *polynomial* policy makes the closed loop polynomial, so stability can
be **proved** on a region instead of only sampled:

1. Identify a control-affine polynomial model from MuJoCo, in normalised
   observation coordinates o = (theta, theta_dot, x, x_dot) / obs_scale:
       d/dt theta  = (s1/s0) theta_dot            (exact kinematics)
       d/dt x      = (s3/s2) x_dot                (exact kinematics)
       d/dt theta_dot, d/dt x_dot = f0(o) + g(o) a,   f0 odd (deg 1, 3), g even (deg 0, 2)
   (mirror symmetry of the system; it also makes o = 0 an exact equilibrium)
   (x does not enter: translation invariance).
2. The policy as a polynomial a(o):
     * learned Chebyshev/MLP policies -> their exact linearisation at the
       equilibrium, mu(o) ~ mu(0) + J o (J = d mu / d o by autograd), with
       tanh(mu) ~ mu - mu^3/3, valid for |mu| <= 0.6 (error < 0.01), enforced on
       the certified set;  the original (full) policy is then validated in MuJoCo;
     * LQR -> its gain in observation coordinates, a = -K_obs o, |a| <= 1 enforced
       (no saturation inside the set).
   If the policy ignores x, x is a cyclic coordinate and the state is (theta,
   theta_dot, x_dot); otherwise all four.
3. Quadratic Lyapunov function V = o^T P o from the linearised closed loop
   (A_cl^T P + P A_cl = -I).  The largest certified level c solves, by bisection,
       -dV/dt - eps |o|^2 - l1(o) (c - V)  is SOS,   l1 SOS
       m^2   - a_or_mu(o)^2 - l2(o) (c - V) is SOS,  l2 SOS
   (S-procedure).  Then {V <= c} is a certified region of attraction **of the
   identified model**; it is validated in MuJoCo by simulating from sampled
   boundary points with the linear law *and* the original policy.

    python certify.py --results results            (all wheeled SAC/TD3 runs + LQR)
    python certify.py --runs results/wheeled_sac_cheb-d4-tensor_s0 --lqr
"""
import argparse
import glob
import itertools
import json
import os

import cvxpy as cp
import mujoco
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from rlbalance import sos
from rlbalance.envs import make_env
from rlbalance.envs.wheeled_pendulum import R_WHEEL
from rlbalance.evaluate import as_policy
from rlbalance.lqr import LQRController, equilibrium
from rlbalance.train import load_agent

S = np.array([1.0, 5.0, 2.0, 3.0])        # obs_scale of the wheeled pendulum
NAMES = ["theta", "theta_dot", "x", "x_dot"]


# ------------------------------------------------------------------ MuJoCo helpers
class Sim:
    def __init__(self):
        self.env = make_env("wheeled")
        self.z_eq = equilibrium(self.env)[1]

    def set(self, o):
        th, thd, x, xd = np.asarray(o) * S
        d = self.env.data
        d.qpos[:] = [x, self.z_eq, th, -th]
        d.qvel[:] = [xd, 0.0, thd, xd / R_WHEEL - thd]
        d.ctrl[:] = 0
        mujoco.mj_forward(self.env.model, d)

    def obs(self):
        q, v = self.env.data.qpos, self.env.data.qvel
        return np.array([q[2], v[2], q[0], v[0]]) / S

    def step(self, a):
        self.env.data.ctrl[:] = np.clip(a, -1, 1)
        for _ in range(self.env.frame_skip):
            mujoco.mj_step(self.env.model, self.env.data)

    def recovers(self, o0, policy, T=1000):
        """Upright after 10 s, judged on the pitch only (the certificate is about the
        dynamics, not about the finite track, so x is not limited here)."""
        self.set(o0)
        for _ in range(T):
            o = self.obs()
            if abs(o[0] * S[0]) > 1.0:
                return False
            self.step(policy(o))
        o = self.obs()
        return abs(o[0] * S[0]) < 0.05 and abs(o[1] * S[1]) < 0.2


# ------------------------------------------------------------------ 1. model
def identify(sim, n=8000, seed=0):
    """Least-squares control-affine polynomial model; returns polys in 4 vars."""
    rng = np.random.default_rng(seed)
    O, A, D = [], [], []
    for _ in range(n):
        o = np.array([rng.uniform(-0.7, 0.7), rng.uniform(-3, 3) / 5, 0.0, rng.uniform(-1.5, 1.5) / 3])
        a = rng.uniform(-1, 1)
        sim.set(o)
        sim.step(a)
        O.append(o)
        A.append(a)
        D.append((sim.obs() - o) / sim.env.dt)
    O, A, D = map(np.array, (O, A, D))
    vars3 = [0, 1, 3]
    # mirror symmetry (theta, theta_dot, x_dot, a) -> -(...) maps solutions to solutions, so
    # f0 is odd (degrees 1, 3) and g is even (degrees 0, 2).  This also pins the equilibrium
    # exactly at the origin (no spurious constant term from the least-squares fit).
    I3 = [m for m in sos.monomials(3, 0, 3) if sum(m) % 2 == 1]
    I2 = [m for m in sos.monomials(3, 0, 2) if sum(m) % 2 == 0]
    Z = O[:, vars3]
    Phi = np.hstack([np.prod(Z[:, None] ** np.array(I3)[None], 2),
                     np.prod(Z[:, None] ** np.array(I2)[None], 2) * A[:, None]])
    model, fit = {}, {}
    for k in (1, 3):
        c = np.linalg.lstsq(Phi, D[:, k], rcond=None)[0]
        pred = Phi @ c
        fit[NAMES[k]] = dict(r2=float(1 - np.mean((pred - D[:, k]) ** 2) / np.var(D[:, k])),
                             rms=float(np.sqrt(np.mean((pred - D[:, k]) ** 2))))

        def lift(m3):                      # (theta, theta_dot, x_dot) -> 4 vars
            return (m3[0], m3[1], 0, m3[2])
        f0 = {lift(m): float(v) for m, v in zip(I3, c[:len(I3)]) if abs(v) > 1e-10}
        g = {lift(m): float(v) for m, v in zip(I2, c[len(I3):]) if abs(v) > 1e-10}
        model[k] = (f0, g)
    return model, fit


def vector_field(model, a_poly, keep):
    """Closed-loop d/dt o restricted to the kept coordinates."""
    n4 = 4
    f = [sos.p_var(n4, 1, S[1] / S[0]),                                    # theta
         sos.p_add(model[1][0], sos.p_mul(model[1][1], a_poly)),           # theta_dot
         sos.p_var(n4, 3, S[3] / S[2]),                                    # x
         sos.p_add(model[3][0], sos.p_mul(model[3][1], a_poly))]           # x_dot
    return [restrict(f[i], keep) for i in keep]


def restrict(p, keep):
    out = {}
    for m, c in p.items():
        if any(m[i] for i in range(4) if i not in keep):
            continue                                                       # x = 0 slice (cyclic)
        out[tuple(m[i] for i in keep)] = out.get(tuple(m[i] for i in keep), 0.0) + c
    return out


def linearization(fvec, n):
    A = np.zeros((n, n))
    for i, p in enumerate(fvec):
        for m, c in p.items():
            if sum(m) == 1:
                A[i, m.index(1)] += c
    return A


# ------------------------------------------------------------------ 2./3. SOS
def certify_level(fvec, P, sat_poly, m_sat, n, eps=1e-3, c_hi=None, iters=14):
    """Largest c with {V <= c} certified (bisection on SOS feasibility)."""
    V = sos.quadratic(P)
    Vdot = sos.gradient_dot(P, fvec)
    neg = sos.p_add(sos.p_scale(Vdot, -1.0),
                    {tuple(2 if j == i else 0 for j in range(n)): -eps for i in range(n)})
    dV = sos.p_deg(neg)
    dmu = sos.p_deg(sat_poly)

    def feasible(c):
        cmV = sos.p_add(sos.p_const(n, c), sos.p_scale(V, -1.0))
        s0 = sos.GramSOS(n, 1, (dV + 1) // 2, "s0")
        l1 = sos.GramSOS(n, 0, max(0, (dV - 2) // 2), "l1")
        s1 = sos.GramSOS(n, 0, dmu, "s1")
        l2 = sos.GramSOS(n, 0, max(0, dmu - 1), "l2")
        c1 = sos.identity_constraints(neg, sos.p_scale_expr(l1.expansion(cmV), -1.0),
                                      sos.p_scale_expr(s0.expansion(), -1.0))
        fixed2 = sos.p_add(sos.p_const(n, m_sat ** 2), sos.p_scale(sos.p_mul(sat_poly, sat_poly), -1.0))
        c2 = sos.identity_constraints(fixed2, sos.p_scale_expr(l2.expansion(cmV), -1.0),
                                      sos.p_scale_expr(s1.expansion(), -1.0))
        if c1 is None or c2 is None:
            return False
        prob = cp.Problem(cp.Minimize(0), c1 + c2 + [s0.psd(), l1.psd(), s1.psd(), l2.psd()])
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:
            try:
                prob.solve(solver=cp.SCS, eps=1e-7, max_iters=20000)
            except Exception:
                return False
        return prob.status in ("optimal", "optimal_inaccurate")

    # bracket on a log scale from tiny levels upwards, then bisect geometrically
    c = 1e-8
    if not feasible(c):
        return 0.0
    lo = c
    while c < 1e3:
        c *= 4.0
        if feasible(c):
            lo = c
        else:
            break
    hi = c
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if feasible(mid) else (lo, mid)
    return lo


def tanh_poly(mu, n):
    """tanh(mu) ~ mu - mu^3/3   (|error| < 0.01 for |mu| <= 0.6)."""
    return sos.p_add(mu, sos.p_scale(sos.p_mul(mu, sos.p_mul(mu, mu)), -1.0 / 3.0))


def closed_loop_equilibrium(fvec, n):
    """Equilibrium of the closed-loop polynomial model near the origin."""
    from scipy.optimize import root
    fun = lambda y: np.array([sos.p_eval(p, y[None])[0] for p in fvec])  # noqa: E731
    sol = root(fun, np.zeros(n), method="hybr")
    return sol.x if sol.success and np.abs(fun(sol.x)).max() < 1e-8 else None


def certify_policy(name, a_poly4, sat_poly4, m_sat, model, sim, validate):
    uses_x = any(m[2] for m in a_poly4)
    keep = [0, 1, 2, 3] if uses_x else [0, 1, 3]
    n = len(keep)
    fvec = vector_field(model, a_poly4, keep)
    # a learned policy usually has a small bias, so its closed-loop equilibrium is not
    # exactly the origin (slightly tilted, slightly displaced): certify around it
    y_eq = closed_loop_equilibrium(fvec, n)
    res = dict(name=name, state=[NAMES[i] for i in keep])
    if y_eq is None:
        res.update(certified=False, reason="no closed-loop equilibrium near the origin", c=0.0)
        return res
    fvec = [sos.p_shift(p, y_eq) for p in fvec]
    sat_shift = sos.p_shift(restrict(sat_poly4, keep), y_eq)
    A = linearization(fvec, n)
    eig = np.linalg.eigvals(A)
    o_eq = np.zeros(4)
    o_eq[keep] = y_eq
    res.update(max_re_eig=float(np.max(eig.real)), equilibrium={NAMES[i]: float(o_eq[i] * S[i]) for i in range(4)})
    if np.max(eig.real) >= -1e-6:
        res.update(certified=False, reason="linearised closed loop not asymptotically stable "
                                           "(on the kept coordinates)", c=0.0)
        return res
    P = solve_continuous_lyapunov(A.T, -np.eye(n))
    P = P / np.max(np.linalg.eigvalsh(P))
    c = certify_level(fvec, P, sat_shift, m_sat, n)
    res.update(certified=bool(c > 0), c=float(c), P=P.tolist())
    if c > 0:
        # slice of the certified ellipsoid at x = x_dot = 0 (theta, theta_dot plane), physical units
        Pth = P[:2, :2]
        res["slice_area_phys"] = float(np.pi * c / np.sqrt(np.linalg.det(Pth)) * S[0] * S[1])
        # largest |theta| inside the slice (around the equilibrium): sqrt(c * (Pth^-1)_00)
        res["theta_max_deg"] = float(np.degrees(np.sqrt(c * np.linalg.inv(Pth)[0, 0]) * S[0]))
        res["center"] = [float(o_eq[0] * S[0]), float(o_eq[1] * S[1])]
        # validation in MuJoCo from boundary points of {V = c}
        rng = np.random.default_rng(1)
        pts = []
        for _ in range(200):
            v = rng.standard_normal(n)
            v = v / np.sqrt(v @ P @ v) * np.sqrt(c) * 0.999
            o = o_eq.copy()
            o[keep] += v
            pts.append(o)
        res["validation"] = {k: float(np.mean([sim.recovers(o, pol) for o in pts]))
                             for k, pol in validate.items()}
    return res


# ------------------------------------------------------------------ policies
def linear_law(run_dir):
    """First-order (Jacobian) law of the learned policy at the equilibrium:
    mu(o) ~ mu(0) + J o.  This is the exact linearisation of the policy (a sparse
    distilled law can drop small terms that decide stability, e.g. position feedback)."""
    import torch
    agent, cfg = load_agent(run_dir)
    env = make_env("wheeled")
    o_eq = env.obs_from_full_state(equilibrium(env))
    # Jacobian of the *pre-tanh* mean mu(o); the law below applies tanh itself
    o = torch.as_tensor(o_eq[None], dtype=torch.float32).requires_grad_(True)
    m = agent.actor.mu(agent.actor.features(o))[0, 0]
    (g,) = torch.autograd.grad(m, o)
    J = g.numpy().astype(np.float64).reshape(1, -1)
    mu0 = float(m.detach())
    mu = {(0, 0, 0, 0): mu0} if abs(mu0) > 1e-6 else {}
    for i in range(4):
        if abs(J[0, i]) > 1e-9:
            mu[tuple(1 if j == i else 0 for j in range(4))] = float(J[0, i])
    return dict(mu=mu), agent, cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=None, help="certify all wheeled SAC/TD3 runs found here")
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--lqr", action="store_true")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    runs = list(a.runs)
    if a.results:
        for d in sorted(glob.glob(os.path.join(a.results, "wheeled_*_s*"))):
            cfgf = os.path.join(d, "config.json")
            if os.path.exists(os.path.join(d, "model.pt")) and os.path.exists(cfgf):
                c = json.load(open(cfgf))
                if c["algo"] in ("sac", "td3") and c["policy"] in ("cheb", "mlp") \
                        and (c.get("tag") or "") in ("", "posfix"):
                    runs.append(d)
        a.lqr = True
    out_dir = a.out or os.path.join(a.results or "results", "analysis")
    os.makedirs(out_dir, exist_ok=True)

    sim = Sim()
    model, fit = identify(sim)
    print("identified model:", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in fit.items()})
    results = dict(model_fit=fit, controllers=[])

    if a.lqr:
        lqr = LQRController(make_env("wheeled"))
        k = -lqr.K_obs.ravel()                                  # a = k . o
        a_poly = {tuple(1 if j == i else 0 for j in range(4)): float(k[i]) for i in range(4) if abs(k[i]) > 1e-9}
        law = lambda o, k=k: np.clip(k @ o, -1, 1)              # noqa: E731
        r = certify_policy("LQR (obs gain)", a_poly, a_poly, 1.0, model, sim, {"law": law})
        r["law"] = {NAMES[i]: float(k[i]) for i in range(4)}
        results["controllers"].append(r)
        print(f"LQR: certified={r['certified']} c={r['c']:.4g} {r.get('validation', '')}")

    for d in runs:
        dist, agent, cfg = linear_law(d)
        name = os.path.basename(d).replace("wheeled_", "")
        mu = dist["mu"]
        a_poly = tanh_poly(mu, 4)
        kvec = np.zeros(4)
        for m, c in mu.items():
            if sum(m) == 1:
                kvec[m.index(1)] = c
        law = lambda o, kv=kvec, b=mu.get((0, 0, 0, 0), 0.0): np.tanh(b + kv @ o)  # noqa: E731
        pol = as_policy(agent)
        r = certify_policy(name, a_poly, mu, 0.6, model, sim, {"linear law": law, "original policy": pol})
        r.update(algo=cfg["algo"], policy=cfg["policy"], seed=cfg["seed"], tag=cfg.get("tag") or "",
                 law={NAMES[i]: float(kvec[i]) for i in range(4)})
        results["controllers"].append(r)
        print(f"{name}: certified={r['certified']} c={r.get('c', 0):.4g} "
              f"law={np.round(kvec, 2)} {r.get('validation', r.get('reason', ''))}")

    with open(os.path.join(out_dir, "certify.json"), "w") as f:
        json.dump(results, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("->", os.path.join(out_dir, "certify.json"))


if __name__ == "__main__":
    main()
