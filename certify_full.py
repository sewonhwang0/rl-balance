"""Rigorous SOS certification of the *full* learned policy (wheeled pendulum).

`certify.py` certifies the policy's linearisation and replaces tanh by its cubic Taylor polynomial.
That certifies a surrogate of the policy, not the policy. Here every coefficient of the learned
policy is accounted for, and tanh is handled exactly:

  closed loop (identified model, normalised obs o, shifted to the closed-loop equilibrium o*):
      dy/dt = F(y) + G(y) v,   y = o - o*
      w     = mu(o* + y) - mu(o*)                    (pre-tanh policy output, shifted)
      v     = tanh(mu* + w) - tanh(mu*)              (applied action, shifted)

  facts used by the S-procedure on {V(y) <= c}, all *rigorous*:
      (sector)    (v - a w)(b w - v) >= 0     a, b = min / max secant slope of tanh on |w| <= W
      (range)     W^2 - w^2 >= 0
      (policy)    H^2 - (w - p_k(y))^2 >= 0   p_k = the policy's Taylor part up to degree k (exact),
                                              H   = bound on everything of degree > k on the set

  Chebyshev policy: the policy *is* a polynomial, so p_k is exact for any k (we use k = 3). H is
      a coefficient bound: sum_{|b|>k} |c_b| r^b over the box that contains the ellipsoid.
  MLP policy (ReLU): k = 1 (exact Jacobian J at o*). H comes from interval bounds on the
      Jacobian over the box (mean-value theorem): H = sum_i max_box |d_i mu - J_i| r_i.
      This is also rigorous. Both classes are compared within the same framework.

  Then  -dV/dt - eps |y|^2 - sum_i lambda_i g_i  is SOS (lambda_i SOS)  =>  {V <= c} is a certified
  region of attraction of the identified model for the *unmodified* policy. Bisection on c, where
  H(c), W(c), a(c), b(c) are recomputed for every c. Validation: the original policy is simulated in
  MuJoCo from 200 points on the boundary {V = c}.

  Caveats: (i) the certificate is for the identified polynomial model (R^2 ~ 0.994), not for MuJoCo
  itself; (ii) the SDP is solved in floating point.

    python certify_full.py --results <results dir> [--quick]
"""
import argparse
import glob
import json
import os
import time
from collections import defaultdict

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
import torch
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import root

from certify import NAMES, S, Sim, identify
from rlbalance import sos
from rlbalance.evaluate import as_policy
from rlbalance.train import load_agent

N4 = 4


# ------------------------------------------------------------------ policies as exact objects
def cheb_monomial(k):
    """Coefficients of T_k in the power basis (index = power)."""
    T = [np.array([1.0]), np.array([0.0, 1.0])]
    for _ in range(2, k + 1):
        nxt = np.zeros(len(T[-1]) + 1)
        nxt[1:] += 2 * T[-1]
        nxt[: len(T[-2])] -= T[-2]
        T.append(nxt)
    return T[k]


def chebyshev_policy_poly(actor):
    """mu(o) as an exact polynomial dict in o (4 variables), from the Chebyshev coefficients."""
    feats = actor.features
    assert feats.family == "chebyshev", feats.family
    idx = feats.idx.numpy()
    w = actor.mu.weight.detach().numpy().astype(np.float64)[0]
    b = float(actor.mu.bias.detach()[0])
    uni = [cheb_monomial(k) for k in range(feats.degree + 1)]
    out = defaultdict(float)
    out[(0,) * N4] += b
    for coef, alpha in zip(w, idx):
        terms = {(): coef}
        for i in range(N4):
            nxt = {}
            for m, c in terms.items():
                for p, ck in enumerate(uni[alpha[i]]):
                    if ck != 0.0:
                        nxt[m + (p,)] = nxt.get(m + (p,), 0.0) + c * ck
            terms = nxt
        for m, c in terms.items():
            out[m] += c
    return {m: c for m, c in out.items() if c != 0.0}


class ChebInterval:
    """Rigorous ranges of partial derivatives of mu(o) = b + sum_a w_a prod_i T_{a_i}(o_i) over a box,
    computed in the Chebyshev basis (coefficients O(1)) instead of the power basis (coefficients
    in the thousands after conversion). Univariate ranges of T_k^(d) on an interval are exact
    (end points and real critical points); products and sums use interval arithmetic."""

    def __init__(self, actor):
        f = actor.features
        self.idx = f.idx.numpy()
        self.w = actor.mu.weight.detach().double().numpy()[0]
        self.deg = f.degree
        self.T = [np.polynomial.Polynomial(cheb_monomial(k)) for k in range(self.deg + 1)]

    def _uni(self, k, d, l, u):
        p = self.T[k].deriv(d) if d else self.T[k]
        pts = [l, u]
        if p.degree() >= 2:
            for z in p.deriv().roots():
                if abs(z.imag) < 1e-12 and l <= z.real <= u:
                    pts.append(z.real)
        v = p(np.array(pts))
        return v.min(), v.max()

    def deriv_bound(self, lo, hi, order):
        """max over the box of |d^order mu| (order: tuple of 4 derivative counts)."""
        tab = {}
        tot_lo, tot_hi = 0.0, 0.0
        for wa, a in zip(self.w, self.idx):
            if any(a[i] < order[i] for i in range(4)):
                continue
            plo, phi = 1.0, 1.0
            for i in range(4):
                key = (i, a[i], order[i])
                if key not in tab:
                    tab[key] = self._uni(a[i], order[i], lo[i], hi[i])
                l, u = tab[key]
                c = [plo * l, plo * u, phi * l, phi * u]
                plo, phi = min(c), max(c)
            c = [wa * plo, wa * phi]
            tot_lo += min(c); tot_hi += max(c)
        return max(abs(tot_lo), abs(tot_hi))


def mlp_parts(actor):
    net = actor.features.net
    W1, b1 = net[0].weight.detach().double().numpy(), net[0].bias.detach().double().numpy()
    W2, b2 = net[2].weight.detach().double().numpy(), net[2].bias.detach().double().numpy()
    w3, b3 = actor.mu.weight.detach().double().numpy()[0], float(actor.mu.bias.detach()[0])
    return W1, b1, W2, b2, w3, b3


def mlp_eval(parts, o):
    W1, b1, W2, b2, w3, b3 = parts
    h1 = np.maximum(W1 @ o + b1, 0)
    h2 = np.maximum(W2 @ h1 + b2, 0)
    return float(w3 @ h2 + b3)


def mlp_jacobian(parts, o):
    W1, b1, W2, b2, w3, _ = parts
    z1 = W1 @ o + b1
    z2 = W2 @ np.maximum(z1, 0) + b2
    return ((w3 * (z2 > 0)) @ W2 * (z1 > 0)) @ W1


def mlp_jacobian_interval(parts, lo, hi):
    """Rigorous interval enclosure of d mu / d o over the box [lo, hi] (ReLU MLP).
    Interval bound propagation for the pre-activations, then the Jacobian
    w3 diag(d2) W2 diag(d1) W1 with d_k in {0}, {1} or [0, 1] in centre-radius arithmetic."""
    W1, b1, W2, b2, w3, _ = parts
    c, r = (lo + hi) / 2, (hi - lo) / 2
    z1c, z1r = W1 @ c + b1, np.abs(W1) @ r
    l1, u1 = z1c - z1r, z1c + z1r
    a1l, a1u = np.maximum(l1, 0), np.maximum(u1, 0)
    a1c, a1r = (a1l + a1u) / 2, (a1u - a1l) / 2
    z2c, z2r = W2 @ a1c + b2, np.abs(W2) @ a1r
    l2, u2 = z2c - z2r, z2c + z2r

    def relu_d(l, u):                                   # derivative interval of ReLU
        dl = (l > 0).astype(float)
        du = (u > 0).astype(float)
        return dl, du

    d2l, d2u = relu_d(l2, u2)
    # row = w3 * d2 (interval)
    p = np.stack([w3 * d2l, w3 * d2u])
    rl, ru = p.min(0), p.max(0)
    # row @ W2 (interval vector times point matrix)
    rc, rr = (rl + ru) / 2, (ru - rl) / 2
    sc, sr = rc @ W2, rr @ np.abs(W2)
    sl, su = sc - sr, sc + sr
    d1l, d1u = relu_d(l1, u1)
    cand = np.stack([sl * d1l, sl * d1u, su * d1l, su * d1u])
    tl, tu = cand.min(0), cand.max(0)
    tc, tr = (tl + tu) / 2, (tu - tl) / 2
    jc, jr = tc @ W1, tr @ np.abs(W1)
    return jc - jr, jc + jr


# ------------------------------------------------------------------ closed loop pieces
def model_rows(model):
    """Return (f0, g) polynomial dicts (4 vars) for the theta_dot and x_dot rows."""
    return {k: model[k] for k in (1, 3)}


def numeric_field(model, mu_fn):
    rows = model_rows(model)

    def f(o):
        u = np.tanh(mu_fn(o))
        out = np.zeros(4)
        out[0] = S[1] / S[0] * o[1]
        out[2] = S[3] / S[2] * o[3]
        for k in (1, 3):
            f0, g = rows[k]
            out[k] = sos.p_eval(f0, o[None])[0] + sos.p_eval(g, o[None])[0] * u
        return out
    return f


def find_equilibrium(f):
    best = None
    for x0 in (0.0, 0.2, -0.2, 0.5, -0.5):
        sol = root(f, np.array([0.0, 0.0, x0, 0.0]), method="hybr")
        if sol.success and np.abs(f(sol.x)).max() < 1e-9 and np.all(np.abs(sol.x) < 0.9):
            if best is None or np.linalg.norm(sol.x) < np.linalg.norm(best):
                best = sol.x
    return best


def embed(p, n=6):
    return {m + (0,) * (n - len(m)): c for m, c in p.items()}


def split_by_degree(p, k):
    low = {m: c for m, c in p.items() if 1 <= sum(m) <= k}
    high = {m: c for m, c in p.items() if sum(m) > k}
    return low, high


def coef_bound(p, r):
    """sup over the box |y_i| <= r_i of |p(y)| <= sum |c_m| r^m  (rigorous)."""
    return float(sum(abs(c) * np.prod(r ** np.array(m)) for m, c in p.items()))


def secant_slopes(mu0, W, n=4001):
    w = np.linspace(-W, W, n)
    w = w[np.abs(w) > 1e-12]
    s = (np.tanh(mu0 + w) - np.tanh(mu0)) / w
    s0 = 1 - np.tanh(mu0) ** 2
    lo, hi = min(s.min(), s0), max(s.max(), s0)
    return lo * (1 - 1e-6), hi * (1 + 1e-6)          # tiny outward margin for the grid


# ------------------------------------------------------------------ fast SOS feasibility
class SOSProblem:
    """Builds  fixed + sum_k sign_k * mult_k * (z_k^T Q_k z_k) == 0  as sparse linear equalities."""

    def __init__(self, n):
        self.n, self.terms = n, []

    def add(self, deg_min, deg_max, mult=None, sign=-1.0):
        z = sos.monomials(self.n, deg_min, deg_max)
        Q = cp.Variable((len(z), len(z)), PSD=True)
        self.terms.append((z, Q, mult if mult is not None else {(0,) * self.n: 1.0}, sign))
        return Q

    def feasible(self, fixed):
        index = {}
        def ix(m):
            if m not in index:
                index[m] = len(index)
            return index[m]
        for m in fixed:
            ix(m)
        mats = []
        for z, Q, mult, sign in self.terms:
            k = len(z)
            Z = np.array(z)
            rows, cols, vals = [], [], []
            for i in range(k):
                base = Z[i] + Z                                       # k x n
                for mm, cc in mult.items():
                    mons = base + np.array(mm)
                    for j in range(k):
                        rows.append(ix(tuple(mons[j]))); cols.append(i + j * k); vals.append(sign * cc)
            mats.append((rows, cols, vals, k, Q))
        nm = len(index)
        expr = 0
        for rows, cols, vals, k, Q in mats:
            A = sp.csr_matrix((vals, (rows, cols)), shape=(nm, k * k))
            expr = expr + A @ cp.vec(Q, order="F")
        f = np.zeros(nm)
        for m, c in fixed.items():
            f[index[m]] += c
        prob = cp.Problem(cp.Minimize(0), [expr + f == 0])
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:
            return False
        self.status = prob.status
        return prob.status == "optimal"


# ------------------------------------------------------------------ the certificate
def build(model, o_eq, mu0, J, p_low, P, eps=1e-3):
    """Polynomial pieces in z = (y1..y4, w, v) that do not depend on c."""
    rows = model_rows(model)
    u0 = np.tanh(mu0)
    n = 6
    f = [None] * 4
    f[0] = embed(sos.p_var(4, 1, S[1] / S[0]))
    f[2] = embed(sos.p_var(4, 3, S[3] / S[2]))
    vvar = sos.p_var(n, 5)
    for k in (1, 3):
        f0, g = rows[k]
        F = sos.p_add(sos.p_shift(f0, o_eq), sos.p_scale(sos.p_shift(g, o_eq), u0))
        G = sos.p_shift(g, o_eq)
        f[k] = sos.p_add(embed(F), sos.p_mul(embed(G), vvar))
        f[k] = {m: c for m, c in f[k].items() if abs(c) > 1e-13}
    Vdot = {}
    for i in range(4):
        for j in range(4):
            if P[i, j] != 0:
                Vdot = sos.p_add(Vdot, sos.p_scale(sos.p_mul(sos.p_var(n, i), f[j]), 2 * P[i, j]))
    neg = sos.p_add(sos.p_scale(Vdot, -1.0), {tuple(2 if j == i else 0 for j in range(n)): -eps for i in range(4)})
    Vpoly = embed(sos.quadratic(P))
    p_full = sos.p_add(embed({m: float(J[m.index(1)]) for m in sos.monomials(4, 1, 1)}), embed(p_low))
    return dict(neg=neg, V=Vpoly, p_full=p_full)


def scale_vars(p, factors):
    """q(z) = p(D z) with D = diag(factors)."""
    f = np.asarray(factors, float)
    return {m: c * float(np.prod(f ** np.array(m))) for m, c in p.items()}


def quadratic_remainder_weights(high, r):
    """Rigorous  |sum_{b in high} c_b y^b| <= sum_i h_i y_i^2  on the box |y_i| <= r_i
    (every |b| >= 2).  For each monomial split b = g + (b - g) with |g| = 2, where g takes the
    coordinates with the largest r_i; then |y^(b-g)| <= r^(b-g) and |y^g| <= sum_i (g_i / 2) y_i^2."""
    h = np.zeros(4)
    order = np.argsort(-r)
    for m, c in high.items():
        g = np.zeros(4, int); left = np.array(m); need = 2
        for i in order:
            t = min(left[i], need); g[i] += t; left[i] -= t; need -= t
            if need == 0:
                break
        h += abs(c) * float(np.prod(r ** left)) * g / 2.0
    return h


def feasible_at(pieces, c, a, b, W, quad_w, mode, mu0=0.0):
    """SOS feasibility in normalised variables y = sqrt(c) y~, w = W w~, v = b W v~.
    The policy is described by a constraint that vanishes at the equilibrium:
      poly : (sum_i h_i y_i^2)^2 - (w - p_k(y))^2 >= 0      (remainder of degree > k)
      mlp  : sum_i q_i y_i^2      - (w - J y)^2   >= 0      (q_i = D delta_i, Cauchy-Schwarz)"""
    n = 6
    rc = np.sqrt(c)
    fac = [rc] * 4 + [W, b * W]
    neg = sos.p_scale(scale_vars(pieces["neg"], fac), 1.0 / c)
    neg = {m: v for m, v in neg.items() if abs(v) > 1e-12}
    gV = sos.p_add(sos.p_const(n, 1.0), sos.p_scale(scale_vars(pieces["V"], fac), -1.0 / c))
    w, v = sos.p_var(n, 4), sos.p_var(n, 5)
    gsec = sos.p_mul(sos.p_add(v, sos.p_scale(w, -a / b)), sos.p_add(w, sos.p_scale(v, -1.0)))
    gW = sos.p_add(sos.p_const(n, 1.0), sos.p_scale(sos.p_mul(w, w), -1.0))
    # tanh Taylor model about mu0:  |v - s1 w - s2 w^2| <= (M3/6)|w|^3 <= (M3 W/6) w^2,
    # M3 = max |tanh^(3)| = 2 on the real line
    t = np.tanh(mu0); s1 = 1 - t * t; s2 = -s1 * t
    taylor = sos.p_add(sos.p_scale(v, b), sos.p_scale(w, -s1), sos.p_scale(sos.p_mul(w, w), -s2 * W))
    bound = sos.p_scale(sos.p_mul(w, w), (2.0 / 6.0) * W)
    gT = sos.p_add(sos.p_mul(bound, bound), sos.p_scale(sos.p_mul(taylor, taylor), -1.0))
    pk = sos.p_scale(scale_vars(pieces["p_full"], fac), 1.0 / W)
    resid = sos.p_add(w, sos.p_scale(pk, -1.0))
    resid = {m: v for m, v in resid.items() if abs(v) > 1e-12}
    quad = {tuple(2 if j == i else 0 for j in range(n)): float(quad_w[i]) * c / W for i in range(4) if quad_w[i] > 0}
    if mode == "poly":
        gR = sos.p_add(sos.p_mul(quad, quad), sos.p_scale(sos.p_mul(resid, resid), -1.0))
    else:
        quad = {m: v / W for m, v in quad.items()}                 # q_i c / W^2
        gR = sos.p_add(quad, sos.p_scale(sos.p_mul(resid, resid), -1.0))
    gR = {m: v for m, v in gR.items() if abs(v) > 1e-14}
    dR = sos.p_deg(gR)
    top = max(4, dR)
    top += top % 2
    prob = SOSProblem(n)
    prob.add(0, top // 2)                                        # sigma_0
    lam_deg = (top - 2) // 2
    for g in (gV, gsec, gW):
        prob.add(0, lam_deg, g)
    prob.add(0, (top - dR) // 2, gR)
    prob.add(0, (top - 4) // 2, gT)
    return prob.feasible(neg)


def certify(name, model, mu_fn, kind, ctx, sim, policy, k_order, quick=False):
    """kind: 'poly' (ctx = polynomial dict of mu) or 'mlp' (ctx = parts)."""
    t0 = time.time()
    res = dict(name=name, kind=kind, k=k_order)
    f = numeric_field(model, mu_fn)
    o_eq = find_equilibrium(f)
    if o_eq is None:
        res.update(certified=False, reason="no closed-loop equilibrium near the origin", c=0.0)
        return res
    mu0 = mu_fn(o_eq)
    if kind == "poly":
        m = sos.p_shift(ctx["poly"], o_eq)
        m.pop((0,) * 4, None)
        J = np.array([m.get(tuple(1 if j == i else 0 for j in range(4)), 0.0) for i in range(4)])
        p_low, high = split_by_degree({mm: cc for mm, cc in m.items() if sum(mm) >= 2}, k_order)
        full_shift = m
    else:
        J = mlp_jacobian(ctx, o_eq)
        p_low, high, full_shift = {}, None, None
    # linearised closed loop -> Lyapunov matrix
    rows = model_rows(model)
    A = np.zeros((4, 4)); A[0, 1] = S[1] / S[0]; A[2, 3] = S[3] / S[2]
    sech2 = 1 - np.tanh(mu0) ** 2
    for k in (1, 3):
        f0, g = rows[k]
        Fsh = sos.p_add(sos.p_shift(f0, o_eq), sos.p_scale(sos.p_shift(g, o_eq), np.tanh(mu0)))
        for mm, cc in Fsh.items():
            if sum(mm) == 1:
                A[k, mm.index(1)] += cc
        g0 = sos.p_eval(g, o_eq[None])[0]
        A[k] += g0 * sech2 * J
    eig = np.linalg.eigvals(A)
    res.update(equilibrium={NAMES[i]: float(o_eq[i] * S[i]) for i in range(4)}, mu_star=float(mu0),
               max_re_eig=float(eig.real.max()))
    if eig.real.max() >= -1e-6:
        res.update(certified=False, reason="linearised closed loop not asymptotically stable", c=0.0)
        return res
    P = solve_continuous_lyapunov(A.T, -np.eye(4))
    lam = np.max(np.linalg.eigvalsh(P))
    P = P / lam                                   # A^T P + P A = -I / lam
    Pinv = np.linalg.inv(P)
    eps = 0.05 / lam                              # demand 5% of the nominal decrease rate
    pieces = build(model, o_eq, mu0, J, p_low, P, eps=eps)
    res["eps"] = float(eps)

    def bounds(c):
        r = np.sqrt(c * np.diag(Pinv))
        if np.any(np.abs(o_eq) + r > 1.0):                       # policy input clamp would be active
            return None
        if kind == "poly":
            lo_b, hi_b = o_eq - r, o_eq + r
            E = np.eye(4, dtype=int)
            G = np.array([ctx["iv"].deriv_bound(lo_b, hi_b, tuple(E[i])) for i in range(4)])
            # two rigorous bounds; keep the smaller one (power-basis coefficients about o*, or
            # Chebyshev-basis interval arithmetic) -- each is valid on its own
            W = min(float(G @ r), coef_bound(full_shift, r))
            q = np.zeros(4)
            if k_order == 1:                                       # |N| <= 1/2 sum_ij Hm_ij |y_i||y_j|
                for i in range(4):
                    for j in range(4):
                        hm = ctx["iv"].deriv_bound(lo_b, hi_b, tuple(E[i] + E[j]))
                        q[i] += 0.25 * hm; q[j] += 0.25 * hm
            else:                                                  # |N3| <= 1/6 sum_ijk Dm_ijk |y_i y_j y_k|
                for i in range(4):
                    for j in range(4):
                        for k in range(4):
                            dm = ctx["iv"].deriv_bound(lo_b, hi_b, tuple(E[i] + E[j] + E[k]))
                            q[i] += dm * r[k] / 12.0; q[j] += dm * r[k] / 12.0
            q_coef = quadratic_remainder_weights(high, r)
            if q_coef @ r ** 2 < q @ r ** 2:
                q = q_coef
            H = float(q @ r ** 2)                                  # sup of the remainder bound (report)
        else:
            lo, hi = mlp_jacobian_interval(ctx, o_eq - r, o_eq + r)
            delta = np.maximum(np.abs(hi - J), np.abs(lo - J))
            q = delta.sum() * delta
            W = float(np.sum(np.maximum(np.abs(hi), np.abs(lo)) * r))
            H = float(delta @ r)
        a, b = secant_slopes(mu0, W)
        return dict(r=r, H=H, W=W, a=a, b=b, q=q)

    def ok(c):
        bd = bounds(c)
        return bd is not None and feasible_at(pieces, c, bd["a"], bd["b"], bd["W"], bd["q"], kind, mu0)

    c = 1e-12
    if not ok(c):
        res.update(certified=False, reason="SOS infeasible even at tiny level", c=0.0, P=P.tolist())
        return res
    lo = c
    while c < 10:
        c *= 8
        if ok(c):
            lo = c
        else:
            break
    hi = c
    for _ in range(6 if quick else 9):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    c = lo
    bd = bounds(c)
    Pth = P[:2, :2]
    res.update(certified=True, c=float(c), P=P.tolist(), H=bd["H"], W=bd["W"], sector=[bd["a"], bd["b"]],
               theta_max_deg=float(np.degrees(np.sqrt(c * np.linalg.inv(Pth)[0, 0]) * S[0])),
               theta_proj_deg=float(np.degrees(np.sqrt(c * Pinv[0, 0]) * S[0])),
               box_phys={NAMES[i]: float(bd["r"][i] * S[i]) for i in range(4)})
    rng = np.random.default_rng(1)
    pts = []
    for _ in range(60 if quick else 200):
        v = rng.standard_normal(4)
        v = v / np.sqrt(v @ P @ v) * np.sqrt(c) * 0.999
        pts.append(o_eq + v)
    res["validation_original_policy"] = float(np.mean([sim.recovers(o, policy) for o in pts]))
    res["seconds"] = time.time() - t0
    return res


def runs_in(results):
    out = []
    for d in sorted(glob.glob(os.path.join(results, "wheeled_*_s*"))):
        cf = os.path.join(d, "config.json")
        if not (os.path.exists(cf) and os.path.exists(os.path.join(d, "model.pt"))):
            continue
        c = json.load(open(cf))
        tag = c.get("tag") or ""
        fam = c.get("family") or "chebyshev"
        if c["algo"] not in ("sac", "td3") or c["policy"] not in ("cheb", "mlp"):
            continue
        if tag in ("", "posfix", "small") or (tag == "deg" and c["policy"] == "cheb"):
            if c["policy"] == "cheb" and fam != "chebyshev":
                continue
            out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "analysis", "certify_full.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = json.load(open(out)) if os.path.exists(out) else dict(controllers=[])
    seen = {(r["name"], r["k"]) for r in done["controllers"]}
    sim = Sim()
    model, fit = identify(sim)
    done["model_fit"] = fit
    print("model fit:", fit, flush=True)
    for d in (a.runs or runs_in(a.results)):
        agent, cfg = load_agent(d)
        actor = agent.actor
        name = os.path.basename(d).replace("wheeled_", "")
        pol = as_policy(agent)
        if cfg["policy"] == "cheb":
            poly = chebyshev_policy_poly(actor)
            # sanity: the polynomial reproduces the network
            O = np.random.default_rng(0).uniform(-0.5, 0.5, (64, 4))
            with torch.no_grad():
                net = actor.mu(actor.features(torch.as_tensor(O, dtype=torch.float32)))[:, 0].double().numpy()
            err = np.abs(sos.p_eval(poly, O) - net).max()
            assert err < 1e-3, f"polynomial mismatch {err}"
            mu_fn = lambda o, p=poly: float(sos.p_eval(p, np.asarray(o)[None])[0])  # noqa: E731
            ctxp = dict(poly=poly, iv=ChebInterval(actor))
            jobs = [("poly", ctxp, 2), ("poly", ctxp, 1)]
        else:
            parts = mlp_parts(actor)
            mu_fn = lambda o, pr=parts: mlp_eval(pr, np.asarray(o, float))  # noqa: E731
            jobs = [("mlp", parts, 1)]
        for kind, ctx, k in jobs:
            if (name, k) in seen:
                continue
            r = certify(name, model, mu_fn, kind, ctx, sim, pol, k, quick=a.quick)
            r.update(algo=cfg["algo"], policy=cfg["policy"], seed=cfg["seed"], tag=cfg.get("tag") or "",
                     degree=cfg.get("degree") if cfg["policy"] == "cheb" else None)
            done["controllers"].append(r)
            json.dump(done, open(out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            print(f"{name:40s} k={k} certified={r['certified']} theta={r.get('theta_max_deg', 0):.2f}deg "
                  f"H={r.get('H', float('nan')):.2e} val={r.get('validation_original_policy', '-')} "
                  f"{r.get('reason', '')} ({r.get('seconds', 0):.0f}s)", flush=True)
    print("->", out)


if __name__ == "__main__":
    main()
