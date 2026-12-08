"""Policy / value function classes.

Three kinds of feature maps phi(s) are supported, all fed into a final
linear layer:
    "mlp"    : 2-layer ReLU MLP (hidden x hidden)
    "cheb"   : multivariate polynomial basis; by default Chebyshev (Huber et al.,
               ICML 2026), other univariate families for the basis ablation:
               "legendre", "monomial" (power basis x^k), "cosine" (cos(k pi (x+1)/2))
    "linear" : the (clipped) observation itself  ->  linear policy (ARS paper)

Chebyshev basis
---------------
Univariate Chebyshev polynomials T_k on [-1, 1] via the recurrence
    T_0 = 1, T_1 = x, T_{k+1} = 2 x T_k - T_{k-1}.
Multivariate basis functions are tensor products
    T_alpha(x) = prod_i T_{alpha_i}(x_i)
with the multi-index set either
    "tensor": max_i alpha_i <= d      -> (d+1)^n functions (as in the paper)
    "total" : sum_i alpha_i <= d      -> C(n+d, d) functions
The "total" basis avoids the curse of dimensionality for the 8-D rola-bola.
Inputs are clamped to [-1, 1] (observations are normalised by the env).
"""
from __future__ import annotations

import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def multi_indices(n: int, d: int, basis: str):
    if basis == "tensor":
        idx = list(itertools.product(range(d + 1), repeat=n))
    elif basis == "total":
        idx = [a for a in itertools.product(range(d + 1), repeat=n) if sum(a) <= d]
    else:
        raise ValueError(basis)
    # sort by total degree so that index 0 is the constant, then linear terms
    idx.sort(key=lambda a: (sum(a), a[::-1]))
    return torch.tensor(idx, dtype=torch.long)


FAMILIES = ("chebyshev", "legendre", "monomial", "cosine")


class ChebyshevFeatures(nn.Module):
    """Tensor-product polynomial features.  `family` selects the univariate
    basis (all span the same polynomial space for chebyshev/legendre/monomial;
    they differ in conditioning):
        chebyshev : T_0=1, T_1=x, T_{k+1} = 2x T_k - T_{k-1}   (= cos(k arccos x))
        legendre  : P_0=1, P_1=x, (k+1) P_{k+1} = (2k+1) x P_k - k P_{k-1}
        monomial  : x^k   (power basis; Vandermonde-type ill-conditioning)
        cosine    : cos(k pi (x+1)/2)   (Fourier cosine on a *uniform* grid in x;
                    Chebyshev is the same cosine basis in the variable arccos x)
    """

    def __init__(self, n: int, degree: int, basis: str = "tensor", family: str = "chebyshev"):
        super().__init__()
        if family not in FAMILIES:
            raise ValueError(family)
        self.n, self.degree, self.basis, self.family = n, degree, basis, family
        self.register_buffer("idx", multi_indices(n, degree, basis))
        self.out_dim = self.idx.shape[0]

    def univariate(self, x):  # x: [B, n] -> [B, n, d+1]
        d = self.degree
        if self.family == "chebyshev":
            Ts = [torch.ones_like(x), x]
            for _ in range(2, d + 1):
                Ts.append(2 * x * Ts[-1] - Ts[-2])
        elif self.family == "legendre":
            Ts = [torch.ones_like(x), x]
            for k in range(1, d):
                Ts.append(((2 * k + 1) * x * Ts[-1] - k * Ts[-2]) / (k + 1))
        elif self.family == "monomial":
            Ts = [torch.ones_like(x)]
            for _ in range(d):
                Ts.append(Ts[-1] * x)
        else:  # cosine
            Ts = [torch.cos(k * math.pi * (x + 1) / 2) for k in range(d + 1)]
        return torch.stack(Ts[: d + 1], dim=-1)

    def forward(self, x):
        x = x.clamp(-1.0, 1.0)
        T = self.univariate(x)                                  # [B, n, d+1]
        B = x.shape[0]
        gathered = T.gather(2, self.idx.T.unsqueeze(0).expand(B, -1, -1))  # [B, n, M]
        return gathered.prod(dim=1)                             # [B, M]


class ClampIdentity(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.out_dim = n

    def forward(self, x):
        return x.clamp(-1.0, 1.0)


class MLPFeatures(nn.Module):
    def __init__(self, n, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.out_dim = hidden

    def forward(self, x):
        return self.net(x)


def make_features(kind: str, n: int, hidden=256, degree=4, basis="tensor", family="chebyshev"):
    if kind == "mlp":
        return MLPFeatures(n, hidden)
    if kind == "cheb":
        return ChebyshevFeatures(n, degree, basis, family)
    if kind == "linear":
        return ClampIdentity(n)
    raise ValueError(kind)


def small_linear(i, o, scale=1e-3):
    """Linear head initialised near zero (paper: coefficients in +-1e-3)."""
    lin = nn.Linear(i, o)
    nn.init.uniform_(lin.weight, -scale, scale)
    nn.init.zeros_(lin.bias)
    return lin


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# --------------------------------------------------------------------- actors
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


class GaussianActor(nn.Module):
    """Gaussian policy  a ~ N(mu(s), sigma(s)), optionally tanh-squashed.

    For "cheb", sigma(s) is a separate low-degree Chebyshev polynomial
    (the paper reports that degree <= 3 for sigma helps); for "mlp" it is
    a second head on the shared trunk (state_dependent_std=True) or a free
    parameter vector (PPO default).
    """

    def __init__(self, obs_dim, act_dim, kind="mlp", hidden=256, degree=4,
                 basis="tensor", squash=True, state_dependent_std=True,
                 std_degree=2, init_log_std=0.0, family="chebyshev"):
        super().__init__()
        self.kind, self.squash = kind, squash
        self.features = make_features(kind, obs_dim, hidden, degree, basis, family)
        fd = self.features.out_dim
        self.mu = small_linear(fd, act_dim) if kind != "mlp" else nn.Linear(fd, act_dim)
        self.state_dependent_std = state_dependent_std
        if state_dependent_std:
            if kind == "cheb":
                self.std_features = ChebyshevFeatures(obs_dim, min(degree, std_degree), "total")
                self.log_std = small_linear(self.std_features.out_dim, act_dim)
            else:
                self.std_features = None
                self.log_std = nn.Linear(fd, act_dim)
            nn.init.constant_(self.log_std.bias, init_log_std)
        else:
            self.log_std_param = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist_params(self, obs):
        h = self.features(obs)
        mu = self.mu(h)
        if self.state_dependent_std:
            hs = self.std_features(obs) if self.std_features is not None else h
            log_std = self.log_std(hs)
        else:
            log_std = self.log_std_param.expand_as(mu)
        return mu, log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, obs):
        """Reparameterised sample, returns (action, log_prob) — used by SAC."""
        mu, log_std = self.dist_params(obs)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        pre = mu + std * eps
        logp = (-0.5 * eps ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        if self.squash:
            a = torch.tanh(pre)
            logp = logp - (2 * (math.log(2) - pre - F.softplus(-2 * pre))).sum(-1)
        else:
            a = pre
        return a, logp

    def log_prob(self, obs, act):
        """log pi(a|s) for an unsquashed Gaussian — used by PPO."""
        mu, log_std = self.dist_params(obs)
        z = (act - mu) / log_std.exp()
        return (-0.5 * z ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)

    def entropy(self, obs):
        _, log_std = self.dist_params(obs)
        return (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum(-1)

    def deterministic(self, obs):
        mu, _ = self.dist_params(obs)
        return torch.tanh(mu) if self.squash else mu.clamp(-1, 1)


class DeterministicActor(nn.Module):
    """a = tanh(head(phi(s)))  — TD3 / DDPG / ARS."""

    def __init__(self, obs_dim, act_dim, kind="mlp", hidden=256, degree=4,
                 basis="tensor", squash=True, family="chebyshev"):
        super().__init__()
        self.kind, self.squash = kind, squash
        self.features = make_features(kind, obs_dim, hidden, degree, basis, family)
        fd = self.features.out_dim
        self.mu = small_linear(fd, act_dim) if kind != "mlp" else nn.Linear(fd, act_dim)

    def forward(self, obs):
        m = self.mu(self.features(obs))
        return torch.tanh(m) if self.squash else m.clamp(-1, 1)

    deterministic = forward


# --------------------------------------------------------------------- critics
class QNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, obs, act):
        return self.net(torch.cat([obs, act], -1)).squeeze(-1)


class ValueNetwork(nn.Module):
    def __init__(self, obs_dim, kind="mlp", hidden=256, degree=4, basis="tensor", family="chebyshev"):
        super().__init__()
        self.features = make_features(kind, obs_dim, hidden, degree, basis, family)
        self.head = nn.Linear(self.features.out_dim, 1)
        if kind != "mlp":
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, obs):
        return self.head(self.features(obs)).squeeze(-1)
