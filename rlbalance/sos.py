"""Minimal sum-of-squares (SOS) toolkit on top of cvxpy.

Polynomials are dicts {exponent tuple: coefficient}.  An SOS polynomial is
represented by a Gram matrix:  s(x) = z(x)^T Q z(x),  Q >= 0, where z(x) is a
vector of monomials.  Coefficient matching turns polynomial identities into
linear equality constraints on the Gram matrices, i.e. an SDP.

Only what certify.py needs: products, gradients, Gram expansions, and an
identity  fixed(x) + sum_k  (Gram-k expansion)(x) == 0.
"""
from __future__ import annotations

import itertools
from collections import defaultdict

import cvxpy as cp
import numpy as np


# ------------------------------------------------------------------ polynomials
def monomials(n, deg_min, deg_max):
    out = [a for a in itertools.product(range(deg_max + 1), repeat=n)
           if deg_min <= sum(a) <= deg_max]
    return sorted(out, key=lambda a: (sum(a), a[::-1]))


def p_add(*ps):
    out = defaultdict(float)
    for p in ps:
        for m, c in p.items():
            out[m] += c
    return {m: c for m, c in out.items() if c != 0.0}


def p_scale(p, s):
    return {m: s * c for m, c in p.items()}


def p_mul(p, q):
    out = defaultdict(float)
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            out[tuple(a + b for a, b in zip(m1, m2))] += c1 * c2
    return {m: c for m, c in out.items() if c != 0.0}


def p_const(n, c):
    return {(0,) * n: float(c)}


def p_var(n, i, c=1.0):
    e = [0] * n
    e[i] = 1
    return {tuple(e): float(c)}


def p_deg(p):
    return max((sum(m) for m in p), default=0)


def p_eval(p, X):
    X = np.atleast_2d(X)
    out = np.zeros(len(X))
    for m, c in p.items():
        out += c * np.prod(X ** np.array(m), axis=1)
    return out


def quadratic(P):
    n = P.shape[0]
    out = defaultdict(float)
    for i in range(n):
        for j in range(n):
            e = [0] * n
            e[i] += 1
            e[j] += 1
            out[tuple(e)] += P[i, j]
    return dict(out)


def gradient_dot(P, fvec):
    """d/dt (x^T P x) = 2 x^T P f(x)  for a vector field f given as a list of polys."""
    n = P.shape[0]
    out = {}
    for i in range(n):
        for j in range(n):
            if P[i, j] != 0:
                out = p_add(out, p_scale(p_mul(p_var(n, i), fvec[j]), 2 * P[i, j]))
    return out


# ------------------------------------------------------------------ SOS / SDP
class GramSOS:
    """s(x) = z^T Q z  (optionally multiplied by a fixed polynomial g)."""

    def __init__(self, n, deg_min, deg_max, name=""):
        self.z = monomials(n, deg_min, deg_max)
        self.Q = cp.Variable((len(self.z), len(self.z)), symmetric=True, name=name)

    def expansion(self, times=None):
        """dict monomial -> cvxpy expression of  (z^T Q z) * times."""
        terms = defaultdict(list)
        k = len(self.z)
        for i in range(k):
            for j in range(i, k):
                base = {tuple(a + b for a, b in zip(self.z[i], self.z[j])): 1.0}
                prod = p_mul(base, times) if times is not None else base
                w = 1.0 if i == j else 2.0
                for m, c in prod.items():
                    terms[m].append(w * c * self.Q[i, j])
        return {m: cp.sum(cp.hstack(v)) if len(v) > 1 else v[0] for m, v in terms.items()}

    def psd(self):
        return self.Q >> 0


def identity_constraints(fixed, *expansions):
    """fixed(x) + sum(expansions)(x) == 0, coefficient by coefficient."""
    mons = set(fixed)
    for e in expansions:
        mons |= set(e)
    cons = []
    for m in mons:
        expr = fixed.get(m, 0.0)
        for e in expansions:
            if m in e:
                expr = expr + e[m]
        if isinstance(expr, float):
            if abs(expr) > 1e-9:
                return None          # infeasible by construction
            continue
        cons.append(expr == 0)
    return cons


def p_scale_expr(expansion, s):
    """Scale an expansion dict (monomial -> cvxpy expression)."""
    return {m: s * e for m, e in expansion.items()}


def p_shift(p, shift):
    """q(y) = p(y + shift)  (binomial expansion)."""
    from math import comb
    n = len(shift)
    out = defaultdict(float)
    for m, c in p.items():
        # expand prod_i (y_i + s_i)^{m_i}
        partial = {(0,) * n: c}
        for i, a in enumerate(m):
            if a == 0:
                continue
            nxt = defaultdict(float)
            for mm, cc in partial.items():
                for k in range(a + 1):
                    e = list(mm)
                    e[i] += k
                    nxt[tuple(e)] += cc * comb(a, k) * shift[i] ** (a - k)
            partial = nxt
        for mm, cc in partial.items():
            out[mm] += cc
    return {m: c for m, c in out.items() if abs(c) > 1e-14}
