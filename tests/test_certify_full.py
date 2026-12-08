import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from rlbalance import sos
from rlbalance.policies import DeterministicActor
from certify_full import (ChebInterval, chebyshev_policy_poly, mlp_jacobian, mlp_jacobian_interval,
                          mlp_parts, quadratic_remainder_weights, secant_slopes)


def _cheb_actor(seed=0):
    torch.manual_seed(seed)
    a = DeterministicActor(4, 1, kind="cheb", degree=3)
    with torch.no_grad():
        a.mu.weight.normal_(0, 0.3); a.mu.bias.normal_(0, 0.1)
    return a


def test_chebyshev_policy_is_exact_polynomial():
    a = _cheb_actor()
    O = np.random.default_rng(0).uniform(-0.9, 0.9, (100, 4))
    with torch.no_grad():
        net = a.mu(a.features(torch.as_tensor(O, dtype=torch.float32)))[:, 0].numpy()
    assert np.abs(sos.p_eval(chebyshev_policy_poly(a), O) - net).max() < 1e-4


def test_cheb_interval_encloses_samples():
    a = _cheb_actor(1)
    iv, poly = ChebInterval(a), chebyshev_policy_poly(a)
    lo, hi = np.array([-0.3, 0.1, -0.2, 0.0]), np.array([0.1, 0.4, 0.3, 0.2])
    O = np.random.default_rng(1).uniform(lo, hi, (4000, 4))
    for order in ((1, 0, 0, 0), (0, 1, 1, 0), (0, 0, 0, 2)):
        d = poly
        for i, k in enumerate(order):
            for _ in range(k):
                d = {tuple(m[j] - (j == i) for j in range(4)): c * m[i] for m, c in d.items() if m[i] > 0}
        assert np.abs(sos.p_eval(d, O)).max() <= iv.deriv_bound(lo, hi, order) + 1e-9


def test_mlp_jacobian_interval_encloses_samples():
    torch.manual_seed(0)
    a = DeterministicActor(4, 1, kind="mlp", hidden=32)
    parts = mlp_parts(a)
    c = np.array([0.1, -0.2, 0.05, 0.0]); r = np.full(4, 0.05)
    lo, hi = mlp_jacobian_interval(parts, c - r, c + r)
    for o in np.random.default_rng(2).uniform(c - r, c + r, (2000, 4)):
        J = mlp_jacobian(parts, o)
        assert np.all(J >= lo - 1e-9) and np.all(J <= hi + 1e-9)


def test_quadratic_remainder_bound():
    high = {(2, 0, 0, 0): 3.0, (1, 1, 1, 0): -5.0, (0, 0, 3, 1): 2.0}
    r = np.array([0.1, 0.2, 0.05, 0.3])
    q = quadratic_remainder_weights(high, r)
    Y = np.random.default_rng(3).uniform(-r, r, (5000, 4))
    assert np.all(np.abs(sos.p_eval(high, Y)) <= (Y ** 2) @ q + 1e-12)


def test_tanh_sector():
    a, b = secant_slopes(0.3, 0.8)
    w = np.linspace(-0.8, 0.8, 1001); w = w[w != 0]
    s = (np.tanh(0.3 + w) - np.tanh(0.3)) / w
    assert s.min() >= a and s.max() <= b
