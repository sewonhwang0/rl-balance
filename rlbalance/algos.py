"""Self-implemented RL algorithms: SAC, TD3, DDPG, PPO, ARS.

Every agent exposes
    agent.train(env, eval_fn, total_steps, eval_every)  -> list of log rows
    agent.act(obs, deterministic=True)                  -> np.ndarray action
    agent.actor                                          -> torch module with
                                                            .deterministic(obs)
The actor class (MLP / Chebyshev / linear) is chosen with `policy=`.
Critics of the off-policy methods are always MLPs, so that the comparison
isolates the effect of the *policy* class.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .policies import (GaussianActor, DeterministicActor, QNetwork, ValueNetwork,
                       n_params)


# ============================================================== utilities
class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size):
        self.o = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros((size, act_dim), np.float32)
        self.r = np.zeros(size, np.float32)
        self.o2 = np.zeros((size, obs_dim), np.float32)
        self.d = np.zeros(size, np.float32)
        self.size, self.ptr, self.full = size, 0, False

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.o[i], self.a[i], self.r[i], self.o2[i], self.d[i] = o, a, r, o2, d
        self.ptr = (i + 1) % self.size
        self.full = self.full or self.ptr == 0

    def __len__(self):
        return self.size if self.full else self.ptr

    def sample(self, batch, rng):
        idx = rng.integers(0, len(self), batch)
        t = lambda x: torch.as_tensor(x[idx])
        return t(self.o), t(self.a), t(self.r), t(self.o2), t(self.d)


def soft_update(target, source, tau):
    with torch.no_grad():
        for tp, p in zip(target.parameters(), source.parameters()):
            tp.mul_(1 - tau).add_(tau * p)


class Agent:
    name = "agent"

    def act(self, obs, deterministic=True):
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            if deterministic:
                a = self.actor.deterministic(o)
            else:
                a = self._explore(o)
        return a.squeeze(0).numpy().astype(np.float64)

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "config": self.config}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])


def _log(rows, step, t0, eval_fn, agent, extra=None):
    stats = eval_fn(agent)
    row = {"step": step, "time": time.time() - t0, **stats, **(extra or {})}
    rows.append(row)
    return row


# ============================================================== SAC
class SAC(Agent):
    """Soft Actor-Critic (Haarnoja et al. 2018b) with automatic temperature."""
    name = "sac"

    def __init__(self, obs_dim, act_dim, policy="mlp", degree=4, basis="tensor",
                 hidden=256, lr=3e-4, actor_lr=None, gamma=0.99, tau=0.005,
                 batch=256, buffer=1_000_000, start_steps=5000, alpha="auto",
                 init_alpha=0.2, seed=0, family="chebyshev", actor_hidden=None, **_):
        self.config = dict(algo="sac", policy=policy, degree=degree, basis=basis, family=family,
                           hidden=hidden, lr=lr, actor_lr=actor_lr, gamma=gamma,
                           tau=tau, batch=batch, start_steps=start_steps,
                           alpha=alpha, init_alpha=init_alpha, actor_hidden=actor_hidden)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        # actor_hidden: width of an MLP *actor* only (the critics keep `hidden`), for a
        # parameter-matched MLP baseline
        self.actor = GaussianActor(obs_dim, act_dim, policy, actor_hidden or hidden, degree, basis,
                                   squash=True, state_dependent_std=True,
                                   init_log_std=0.0, family=family)
        self.q1, self.q2 = QNetwork(obs_dim, act_dim, hidden), QNetwork(obs_dim, act_dim, hidden)
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr or lr)
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.auto_alpha = alpha == "auto"
        self.log_alpha = torch.tensor(np.log(init_alpha if self.auto_alpha else float(alpha)),
                                      requires_grad=self.auto_alpha)
        self.a_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -float(act_dim)
        self.buf = ReplayBuffer(obs_dim, act_dim, buffer)
        self.gamma, self.tau, self.batch, self.start_steps = gamma, tau, batch, start_steps
        self.act_dim = act_dim

    def _explore(self, o):
        return self.actor.sample(o)[0]

    def update(self):
        o, a, r, o2, d = self.buf.sample(self.batch, self.rng)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor.sample(o2)
            q_t = torch.min(self.q1_t(o2, a2), self.q2_t(o2, a2)) - alpha * logp2
            y = r + self.gamma * (1 - d) * q_t
        q_loss = F.mse_loss(self.q1(o, a), y) + F.mse_loss(self.q2(o, a), y)
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()

        a_pi, logp = self.actor.sample(o)
        q_pi = torch.min(self.q1(o, a_pi), self.q2(o, a_pi))
        pi_loss = (alpha * logp - q_pi).mean()
        self.pi_opt.zero_grad()
        pi_loss.backward()
        self.pi_opt.step()

        if self.auto_alpha:
            a_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.a_opt.zero_grad()
            a_loss.backward()
            self.a_opt.step()
        soft_update(self.q1_t, self.q1, self.tau)
        soft_update(self.q2_t, self.q2, self.tau)
        return {"q_loss": q_loss.item(), "alpha": alpha.item()}

    def train(self, env, eval_fn, total_steps, eval_every=5000, seed=0, verbose=True):
        return off_policy_loop(self, env, eval_fn, total_steps, eval_every, seed, verbose)


# ============================================================== TD3 / DDPG
class TD3(Agent):
    """TD3 (Fujimoto et al. 2018).  With twin=False, policy_delay=1,
    target_noise=0 this reduces to DDPG (Lillicrap et al. 2016)."""
    name = "td3"

    def __init__(self, obs_dim, act_dim, policy="mlp", degree=4, basis="tensor",
                 hidden=256, lr=3e-4, actor_lr=None, gamma=0.99, tau=0.005,
                 batch=256, buffer=1_000_000, start_steps=5000, expl_noise=0.1,
                 target_noise=0.2, noise_clip=0.5, policy_delay=2, twin=True,
                 seed=0, algo_name="td3", family="chebyshev", actor_hidden=None, **_):
        self.name = algo_name
        self.config = dict(algo=algo_name, policy=policy, degree=degree, basis=basis, family=family,
                           hidden=hidden, lr=lr, actor_lr=actor_lr, gamma=gamma, tau=tau,
                           batch=batch, start_steps=start_steps, expl_noise=expl_noise,
                           target_noise=target_noise, noise_clip=noise_clip,
                           policy_delay=policy_delay, twin=twin, actor_hidden=actor_hidden)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.actor = DeterministicActor(obs_dim, act_dim, policy, actor_hidden or hidden, degree, basis,
                                        family=family)
        self.actor_t = copy.deepcopy(self.actor)
        self.q1, self.q2 = QNetwork(obs_dim, act_dim, hidden), QNetwork(obs_dim, act_dim, hidden)
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.twin = twin
        qp = list(self.q1.parameters()) + (list(self.q2.parameters()) if twin else [])
        self.q_opt = torch.optim.Adam(qp, lr=lr)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr or lr)
        self.buf = ReplayBuffer(obs_dim, act_dim, buffer)
        self.gamma, self.tau, self.batch, self.start_steps = gamma, tau, batch, start_steps
        self.expl_noise, self.target_noise, self.noise_clip = expl_noise, target_noise, noise_clip
        self.policy_delay = policy_delay
        self.n_updates = 0
        self.act_dim = act_dim

    def _explore(self, o):
        a = self.actor(o)
        return (a + self.expl_noise * torch.randn_like(a)).clamp(-1, 1)

    def update(self):
        o, a, r, o2, d = self.buf.sample(self.batch, self.rng)
        with torch.no_grad():
            a2 = self.actor_t(o2)
            if self.target_noise > 0:
                noise = (self.target_noise * torch.randn_like(a2)).clamp(-self.noise_clip, self.noise_clip)
                a2 = (a2 + noise).clamp(-1, 1)
            q_t = self.q1_t(o2, a2)
            if self.twin:
                q_t = torch.min(q_t, self.q2_t(o2, a2))
            y = r + self.gamma * (1 - d) * q_t
        q_loss = F.mse_loss(self.q1(o, a), y)
        if self.twin:
            q_loss = q_loss + F.mse_loss(self.q2(o, a), y)
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()
        self.n_updates += 1
        if self.n_updates % self.policy_delay == 0:
            pi_loss = -self.q1(o, self.actor(o)).mean()
            self.pi_opt.zero_grad()
            pi_loss.backward()
            self.pi_opt.step()
            soft_update(self.actor_t, self.actor, self.tau)
            soft_update(self.q1_t, self.q1, self.tau)
            if self.twin:
                soft_update(self.q2_t, self.q2, self.tau)
        return {"q_loss": q_loss.item()}

    def train(self, env, eval_fn, total_steps, eval_every=5000, seed=0, verbose=True):
        return off_policy_loop(self, env, eval_fn, total_steps, eval_every, seed, verbose)


def DDPG(obs_dim, act_dim, **kw):
    kw = {**dict(twin=False, policy_delay=1, target_noise=0.0), **kw}
    return TD3(obs_dim, act_dim, algo_name="ddpg", **kw)


def off_policy_loop(agent, env, eval_fn, total_steps, eval_every, seed, verbose):
    rows, t0 = [], time.time()
    o, _ = env.reset(seed=seed)
    ep_ret, ep_rets = 0.0, []
    extra = {}
    for step in range(1, total_steps + 1):
        if step <= agent.start_steps:
            a = agent.rng.uniform(-1, 1, agent.act_dim)
        else:
            a = agent.act(o, deterministic=False)
        o2, r, term, trunc, _ = env.step(a)
        agent.buf.add(o, a, r, o2, float(term))
        o, ep_ret = o2, ep_ret + r
        if term or trunc:
            ep_rets.append(ep_ret)
            o, _ = env.reset()
            ep_ret = 0.0
        if step > agent.start_steps // 2 and len(agent.buf) >= agent.batch:
            extra = agent.update()
        if step % eval_every == 0:
            row = _log(rows, step, t0, eval_fn, agent,
                       {"train_return": float(np.mean(ep_rets[-10:])) if ep_rets else np.nan,
                        **extra})
            if verbose:
                print(f"[{agent.name}/{agent.config['policy']}] step {step:7d} "
                      f"eval {row['return']:8.1f} succ {row['success']:.2f} "
                      f"len {row['length']:6.1f}  t={row['time']:.0f}s", flush=True)
    return rows


# ============================================================== PPO
class PPO(Agent):
    """PPO-clip (Schulman et al. 2017) with GAE.  Unsquashed Gaussian policy,
    actions clipped by the environment (as in SB3)."""
    name = "ppo"

    def __init__(self, obs_dim, act_dim, policy="mlp", degree=4, basis="tensor",
                 hidden=64, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, n_steps=2048,
                 epochs=10, minibatch=64, ent_coef=0.0, vf_coef=0.5, max_grad=0.5,
                 init_log_std=-0.5, seed=0, value_kind=None, family="chebyshev", **_):
        self.config = dict(algo="ppo", policy=policy, degree=degree, basis=basis, family=family,
                           hidden=hidden, lr=lr, gamma=gamma, lam=lam, clip=clip,
                           n_steps=n_steps, epochs=epochs, minibatch=minibatch,
                           ent_coef=ent_coef, init_log_std=init_log_std)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        cheb = policy == "cheb"
        # paper: sigma is a (low-degree) polynomial for Chebyshev policies
        self.actor = GaussianActor(obs_dim, act_dim, policy, hidden, degree, basis,
                                   squash=False, state_dependent_std=cheb,
                                   init_log_std=init_log_std, family=family)
        value_kind = value_kind or ("cheb" if cheb else "mlp")
        self.vf = ValueNetwork(obs_dim, value_kind, hidden, degree, basis, family)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.vf.parameters()), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.n_steps, self.epochs, self.minibatch = n_steps, epochs, minibatch
        self.ent_coef, self.vf_coef, self.max_grad = ent_coef, vf_coef, max_grad
        self.obs_dim, self.act_dim = obs_dim, act_dim

    def _explore(self, o):
        mu, log_std = self.actor.dist_params(o)
        return mu + log_std.exp() * torch.randn_like(mu)

    def train(self, env, eval_fn, total_steps, eval_every=5000, seed=0, verbose=True):
        rows, t0 = [], time.time()
        o, _ = env.reset(seed=seed)
        N = self.n_steps
        step, next_eval, ep_ret, ep_rets = 0, eval_every, 0.0, []
        while step < total_steps:
            O = np.zeros((N, self.obs_dim), np.float32)
            A = np.zeros((N, self.act_dim), np.float32)
            Rw, D, V, LP = (np.zeros(N, np.float32) for _ in range(4))
            Vnext = np.zeros(N, np.float32)
            for t in range(N):
                with torch.no_grad():
                    ot = torch.as_tensor(o, dtype=torch.float32).unsqueeze(0)
                    a = self._explore(ot)
                    LP[t] = self.actor.log_prob(ot, a).item()
                    V[t] = self.vf(ot).item()
                a = a.squeeze(0).numpy()
                o2, r, term, trunc, _ = env.step(a)
                O[t], A[t], Rw[t] = o, a, r
                ep_ret += r
                if term or trunc:
                    # bootstrap through time-limit truncation, not termination
                    if trunc and not term:
                        with torch.no_grad():
                            Vnext[t] = self.vf(torch.as_tensor(o2, dtype=torch.float32).unsqueeze(0)).item()
                    D[t] = 1.0
                    ep_rets.append(ep_ret)
                    ep_ret = 0.0
                    o, _ = env.reset()
                else:
                    o = o2
                step += 1
                if step >= next_eval:
                    next_eval += eval_every
                    row = _log(rows, step, t0, eval_fn, self,
                               {"train_return": float(np.mean(ep_rets[-10:])) if ep_rets else np.nan})
                    if verbose:
                        print(f"[ppo/{self.config['policy']}] step {step:7d} eval {row['return']:8.1f} "
                              f"succ {row['success']:.2f} len {row['length']:6.1f} t={row['time']:.0f}s",
                              flush=True)
            with torch.no_grad():
                v_last = self.vf(torch.as_tensor(o, dtype=torch.float32).unsqueeze(0)).item()
            # GAE
            adv = np.zeros(N, np.float32)
            last = 0.0
            for t in reversed(range(N)):
                if D[t]:
                    nv, last = Vnext[t], 0.0
                else:
                    nv = V[t + 1] if t + 1 < N else v_last
                delta = Rw[t] + self.gamma * nv - V[t]
                last = delta + self.gamma * self.lam * last
                adv[t] = last
            ret = adv + V
            self._update(O, A, LP, adv, ret)
        return rows

    def _update(self, O, A, LP, adv, ret):
        O, A, LP = map(torch.as_tensor, (O, A, LP))
        adv, ret = torch.as_tensor(adv), torch.as_tensor(ret)
        N = len(O)
        for _ in range(self.epochs):
            perm = torch.as_tensor(self.rng.permutation(N))
            for s in range(0, N, self.minibatch):
                i = perm[s:s + self.minibatch]
                a_n = (adv[i] - adv[i].mean()) / (adv[i].std() + 1e-8)
                ratio = (self.actor.log_prob(O[i], A[i]) - LP[i]).exp()
                pg = -torch.min(ratio * a_n, ratio.clamp(1 - self.clip, 1 + self.clip) * a_n).mean()
                v_loss = F.mse_loss(self.vf(O[i]), ret[i])
                ent = self.actor.entropy(O[i]).mean()
                loss = pg + self.vf_coef * v_loss - self.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.vf.parameters()),
                                         self.max_grad)
                self.opt.step()


# ============================================================== ARS
class ARS(Agent):
    """Augmented Random Search V1-t (Mania et al. 2018) on the flat parameter
    vector of a deterministic actor (linear / Chebyshev / MLP features)."""
    name = "ars"

    def __init__(self, obs_dim, act_dim, policy="linear", degree=4, basis="tensor",
                 hidden=32, step_size=0.02, noise=0.03, n_dirs=16, top=8,
                 seed=0, family="chebyshev", **_):
        self.config = dict(algo="ars", policy=policy, degree=degree, basis=basis, family=family,
                           hidden=hidden, step_size=step_size, noise=noise,
                           n_dirs=n_dirs, top=top)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.actor = DeterministicActor(obs_dim, act_dim, policy, hidden, degree, basis,
                                        squash=False, family=family)
        if policy != "mlp":  # paper: start from (almost) zero coefficients
            with torch.no_grad():
                for p in self.actor.mu.parameters():
                    p.zero_()
        self.theta = nn.utils.parameters_to_vector(self.actor.parameters()).detach().numpy().copy()
        self.step_size, self.noise, self.n_dirs, self.top = step_size, noise, n_dirs, top

    def _set(self, theta):
        nn.utils.vector_to_parameters(torch.as_tensor(theta, dtype=torch.float32),
                                      self.actor.parameters())

    def _explore(self, o):
        return self.actor(o)

    def _rollout(self, env, theta, seed):
        self._set(theta)
        o, _ = env.reset(seed=seed)
        total, n = 0.0, 0
        while True:
            o, r, term, trunc, _ = env.step(self.act(o))
            total += r
            n += 1
            if term or trunc:
                return total, n

    def train(self, env, eval_fn, total_steps, eval_every=5000, seed=0, verbose=True):
        rows, t0 = [], time.time()
        step, next_eval, it = 0, eval_every, 0
        while step < total_steps:
            it += 1
            deltas = self.rng.standard_normal((self.n_dirs, len(self.theta)))
            rp, rm = np.zeros(self.n_dirs), np.zeros(self.n_dirs)
            for k in range(self.n_dirs):
                s = int(self.rng.integers(1 << 30))  # common random numbers for +/- pair
                rp[k], n1 = self._rollout(env, self.theta + self.noise * deltas[k], s)
                rm[k], n2 = self._rollout(env, self.theta - self.noise * deltas[k], s)
                step += n1 + n2
            order = np.argsort(-np.maximum(rp, rm))[: self.top]
            sigma_r = np.concatenate([rp[order], rm[order]]).std() + 1e-8
            grad = ((rp[order] - rm[order])[:, None] * deltas[order]).sum(0)
            self.theta += self.step_size / (self.top * sigma_r) * grad
            self._set(self.theta)
            while step >= next_eval:
                next_eval += eval_every
                row = _log(rows, step, t0, eval_fn, self,
                           {"train_return": float(np.mean(np.concatenate([rp, rm])))})
                if verbose:
                    print(f"[ars/{self.config['policy']}] step {step:7d} eval {row['return']:8.1f} "
                          f"succ {row['success']:.2f} len {row['length']:6.1f} t={row['time']:.0f}s",
                          flush=True)
        return rows


ALGOS = {"sac": SAC, "td3": TD3, "ddpg": DDPG, "ppo": PPO, "ars": ARS}


def make_agent(algo, obs_dim, act_dim, **kw):
    return ALGOS[algo](obs_dim, act_dim, **kw)


def describe(agent):
    return {"actor_params": n_params(agent.actor), **agent.config}
