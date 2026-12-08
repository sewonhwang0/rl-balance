"""Fast sanity tests (about 1 min on CPU):  python -m pytest -q tests"""
import numpy as np
import pytest
import torch
from numpy.polynomial import chebyshev as npcheb

from rlbalance.algos import make_agent
from rlbalance.envs import make_env
from rlbalance.evaluate import evaluate, make_eval_fn, linear_analysis
from rlbalance.lqr import (LQRController, equilibrium, linearize, reduced_index,
                           uncontrollable_invariants)
from rlbalance.policies import ChebyshevFeatures


def test_chebyshev_basis_matches_numpy():
    f = ChebyshevFeatures(2, 3, "tensor")
    x = torch.tensor([[0.3, -0.7]])
    out = f(x).numpy()[0]
    ref = [npcheb.chebval(0.3, np.eye(4)[a]) * npcheb.chebval(-0.7, np.eye(4)[b])
           for a, b in f.idx.numpy()]
    assert np.allclose(out, ref, atol=1e-6)


@pytest.mark.parametrize("n,d,basis,size", [(4, 4, "tensor", 625), (8, 4, "total", 495),
                                            (4, 4, "total", 70)])
def test_chebyshev_basis_size(n, d, basis, size):
    assert ChebyshevFeatures(n, d, basis).out_dim == size


@pytest.mark.parametrize("name,obs_dim", [("wheeled", 4), ("rolabola", 8)])
def test_env_api(name, obs_dim):
    env = make_env(name)
    o, _ = env.reset(seed=0)
    assert o.shape == (obs_dim,)
    o, r, term, trunc, info = env.step(np.zeros(1))
    assert np.isfinite(r) and o.shape == (obs_dim,)
    # without control the system falls over
    for _ in range(env.max_steps):
        o, r, term, trunc, info = env.step(np.zeros(1))
        if term or trunc:
            break
    assert term


@pytest.mark.parametrize("name", ["wheeled", "rolabola"])
def test_lqr_stabilises(name):
    ctrl = LQRController(make_env(name))
    assert ctrl.rho < 1.0
    assert evaluate(make_env(name), ctrl, 5)["success"] == 1.0


def test_rolabola_rolling_invariant():
    """x_b - 2 x_r - h alpha is conserved (no slip at both contacts), h = board half thickness."""
    from rlbalance.envs.rolabola import HH
    env = make_env("rolabola")
    A, B, C = linearize(env, equilibrium(env))
    idx = reduced_index(env)
    L = uncontrollable_invariants(A[np.ix_(idx, idx)], B[idx])
    assert len(L) == 1
    names = ["rx", "rz", "rpsi", "bx", "bz", "alpha", "ankle"]
    names = [(names + [n + "_dot" for n in names])[i] for i in idx]
    l = L[0] / L[0][names.index("bx")]
    assert abs(l[names.index("rx")] + 2.0) < 0.01
    assert abs(l[names.index("alpha")] + HH) < 0.002


def test_wheeled_has_no_invariant():
    env = make_env("wheeled")
    A, B, C = linearize(env, equilibrium(env))
    idx = reduced_index(env)
    assert len(uncontrollable_invariants(A[np.ix_(idx, idx)], B[idx])) == 0


@pytest.mark.parametrize("algo,policy", [("sac", "mlp"), ("sac", "cheb"), ("td3", "cheb"),
                                         ("ddpg", "mlp"), ("ppo", "cheb"), ("ars", "linear")])
def test_agents_run(algo, policy):
    env = make_env("wheeled")
    kw = dict(start_steps=200, batch=64) if algo in ("sac", "td3", "ddpg") else {}
    if algo == "ppo":
        kw = dict(n_steps=256, minibatch=64, epochs=1)
    agent = make_agent(algo, 4, 1, policy=policy, seed=0, **kw)
    rows = agent.train(env, make_eval_fn("wheeled", 1), 600, eval_every=300, verbose=False)
    assert rows and np.isfinite(rows[-1]["return"])
    lin = linear_analysis("wheeled", agent)
    assert np.isfinite(lin["rho"])


@pytest.mark.parametrize("family,ref", [
    ("legendre", lambda x, k: np.polynomial.legendre.legval(x, np.eye(5)[k])),
    ("monomial", lambda x, k: x ** k),
    ("cosine", lambda x, k: np.cos(k * np.pi * (x + 1) / 2)),
])
def test_polynomial_families(family, ref):
    f = ChebyshevFeatures(1, 4, "tensor", family)
    x = torch.tensor([[0.37]])
    out = f(x).numpy()[0]
    assert np.allclose(out, [ref(0.37, int(k)) for k in f.idx.numpy()[:, 0]], atol=1e-6)


@pytest.mark.parametrize("name,obs_dim", [("invpend", 4), ("invdpend", 9), ("hopper", 11)])
def test_gym_ladder_envs(name, obs_dim):
    env = make_env(name)
    o, _ = env.reset(seed=0)
    assert o.shape == (obs_dim,) and np.all(np.abs(o) < 1)
    o, r, term, trunc, info = env.step(np.zeros(env.nu))
    assert np.isfinite(r) and "obs_phys" in info


@pytest.mark.parametrize("name,obs_dim,steps", [("pendulum", 3, 200), ("mcar", 2, 999)])
def test_classic_control_envs(name, obs_dim, steps):
    """Bounded observation spaces are mapped linearly onto [-1, 1]; episodes have the task's own length."""
    from rlbalance.evaluate import rollout
    env = make_env(name)
    assert env.max_steps == steps and env.linear_obs
    o, _ = env.reset(seed=0)
    assert o.shape == (obs_dim,) and np.all(np.abs(o) <= 1)
    raw = env._obs_phys()
    assert np.allclose(o, (raw - env.obs_centre) / env.obs_scale)
    r = rollout(env, lambda o: np.zeros(env.nu), seed=0)
    assert r["length"] == steps and r["success"] is False      # doing nothing solves neither task
    if name == "mcar":                                          # energy pumping reaches the flag
        r = rollout(env, lambda o: np.array([np.sign(o[1]) if o[1] != 0 else 1.0]), seed=0)
        assert r["success"] is True and r["length"] < steps and r["ret"] > 0


def test_actor_hidden_changes_only_the_actor():
    """actor_hidden gives a parameter-matched MLP actor; critics keep their width."""
    from rlbalance.algos import make_agent
    n = lambda m: sum(p.numel() for p in m.parameters())
    big = make_agent("sac", 4, 1, policy="mlp")
    small = make_agent("sac", 4, 1, policy="mlp", actor_hidden=22)
    cheb = make_agent("sac", 4, 1, policy="cheb", degree=4)
    assert n(small.q1) == n(big.q1) and n(small.actor) < n(big.actor) / 50
    assert abs(n(small.actor) - n(cheb.actor)) / n(cheb.actor) < 0.1      # 662 vs 642


def test_repro_chebyshev_features():
    """Paper reproduction: tensor-product Chebyshev features of the bound-scaled observation."""
    import gymnasium as gym
    from repro_paper import ChebyshevFeatures, cheb_1d
    x = np.linspace(-1, 1, 7)
    assert np.allclose(cheb_1d(x, 4)[:, 3], np.cos(3 * np.arccos(x)))
    w = ChebyshevFeatures(gym.make("Pendulum-v1"), 5)
    o, _ = w.reset(seed=0)
    assert o.shape == (216,) and np.isclose(o[0], 1.0) and np.all(np.abs(o) <= 1 + 1e-6)


def test_sos_certifies_known_region():
    """dx/dt = -x + x^3 has region of attraction |x| < 1; with V = x^2 the certified level -> 1."""
    import cvxpy as cp
    from rlbalance import sos
    P = np.array([[1.0]])
    f = [{(1,): -1.0, (3,): 1.0}]
    V, Vdot = sos.quadratic(P), sos.gradient_dot(P, f)

    def feasible(c):
        neg = sos.p_add(sos.p_scale(Vdot, -1.0), {(2,): -1e-4})
        cmV = sos.p_add(sos.p_const(1, c), sos.p_scale(V, -1.0))
        s0, l1 = sos.GramSOS(1, 1, 2), sos.GramSOS(1, 0, 1)
        cons = sos.identity_constraints(neg, sos.p_scale_expr(l1.expansion(cmV), -1.0),
                                        sos.p_scale_expr(s0.expansion(), -1.0))
        prob = cp.Problem(cp.Minimize(0), cons + [s0.psd(), l1.psd()])
        prob.solve(solver=cp.CLARABEL)
        return prob.status in ("optimal", "optimal_inaccurate")
    assert feasible(0.9) and not feasible(1.1)


def test_polynomial_shift():
    from rlbalance import sos
    p = {(2, 1): 3.0, (0, 1): 1.0}
    q = sos.p_shift(p, [0.5, -1.0])
    y = np.array([[0.3, 0.7]])
    assert np.allclose(sos.p_eval(q, y), sos.p_eval(p, y + np.array([0.5, -1.0])))
