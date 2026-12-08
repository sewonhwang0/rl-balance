"""Standard Gymnasium MuJoCo tasks behind the same interface as the custom envs.

Used for the *dimension ladder*: how does the Chebyshev policy compare with
an MLP as the state dimension grows and the task changes from balancing
(smooth optimal policy) to locomotion (contact switching)?

Observations are mapped smoothly into (-1, 1), which the Chebyshev basis
requires:  o' = tanh((o - m) / s), where the per-dimension centre m and scale s
are estimated once, from a fixed-seed random rollout (so they are identical
for every run).
Actions in [-1, 1] are rescaled to the env's action range.

Two classic-control tasks are included as well, because they are the tasks of the
Chebyshev-policy paper and need a genuinely nonlinear policy:
``pendulum`` (Pendulum-v1 swing-up, obs = cos, sin, angular velocity) and ``mcar``
(MountainCarContinuous-v0). Their observation spaces are bounded, so the map to
[-1, 1] is exact and linear (no tanh): o' = (o - m) / s with m, s from the bounds.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

GYM_IDS = {
    "invpend": "InvertedPendulum-v5",          # 4-D, balance
    "invdpend": "InvertedDoublePendulum-v5",   # 9-D, balance
    "hopper": "Hopper-v5",                     # 11-D, locomotion (contact switching)
    "pendulum": "Pendulum-v1",                 # 3-D, swing-up (nonlinear policy needed)
    "mcar": "MountainCarContinuous-v0",        # 2-D, sparse reward, energy pumping
}
BOUNDED = ("pendulum", "mcar")                 # finite observation bounds -> exact linear map
DEFAULT_STEPS = {"pendulum": 200, "mcar": 999}
# return of a policy that achieves nothing; used to normalise returns that are not positive
RETURN_FLOOR = {"pendulum": -1500.0}

_SCALE_CACHE: dict = {}


def _estimate_scale(gym_id, n_steps=5000, seed=0):
    if gym_id in _SCALE_CACHE:
        return _SCALE_CACHE[gym_id]
    env = gym.make(gym_id)
    rng = np.random.default_rng(seed)
    o, _ = env.reset(seed=seed)
    obs = [o]
    for _ in range(n_steps):
        a = rng.uniform(env.action_space.low, env.action_space.high)
        o, r, te, tr, _ = env.step(a)
        obs.append(o)
        if te or tr:
            o, _ = env.reset()
    obs = np.array(obs)
    centre = obs.mean(0)
    scale = np.maximum(2.0 * obs.std(0), 0.05)
    env.close()
    _SCALE_CACHE[gym_id] = (centre, scale)
    return centre, scale


class GymEnv:
    """Minimal adapter: reset/step/success/obs_phys like PlanarBalanceEnv."""

    def __init__(self, name: str, max_steps: int | None = None, obs_noise: float = 0.0,
                 render_mode: str | None = None, **_ignored):
        self.name = name
        self.gym_id = GYM_IDS[name]
        if max_steps is None:
            max_steps = DEFAULT_STEPS.get(name, 1000)
        self.linear_obs = name in BOUNDED
        self.term_is_success = name == "mcar"      # reaching the goal terminates the episode
        self.return_floor = RETURN_FLOOR.get(name, 0.0)
        self.env = gym.make(self.gym_id, max_episode_steps=max_steps, render_mode=render_mode)
        self.max_steps = max_steps
        self.obs_noise = obs_noise
        if self.linear_obs:
            lo = self.env.observation_space.low.astype(np.float64)
            hi = self.env.observation_space.high.astype(np.float64)
            self.obs_centre, self.obs_scale = 0.5 * (hi + lo), 0.5 * (hi - lo)
        else:
            self.obs_centre, self.obs_scale = _estimate_scale(self.gym_id)
        n = self.env.observation_space.shape[0]
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (n,), np.float64)
        self.act_low = self.env.action_space.low
        self.act_high = self.env.action_space.high
        self.action_space = gym.spaces.Box(-1.0, 1.0, self.env.action_space.shape, np.float64)
        self.nu = self.action_space.shape[0]
        self.dt = getattr(self.env.unwrapped, "dt", 0.02)
        self.np_random = np.random.default_rng()
        self._last_raw = np.zeros(n)

    def _norm(self, o):
        o = (np.asarray(o, dtype=np.float64) - self.obs_centre) / self.obs_scale
        o = np.clip(o, -1.0, 1.0) if self.linear_obs else np.tanh(o)
        if self.obs_noise > 0:
            o = o + self.obs_noise * self.np_random.standard_normal(o.shape)
        return o

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        o, info = self.env.reset(seed=None if seed is None else int(seed))
        self._last_raw = o
        return self._norm(o), info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(self.nu), -1, 1)
        a = self.act_low + (a + 1.0) * 0.5 * (self.act_high - self.act_low)
        o, r, term, trunc, info = self.env.step(a)
        self._last_raw = o
        info = dict(info, obs_phys=o)
        return self._norm(o), float(r), bool(term), bool(trunc), info

    # interface used by evaluate.rollout
    def _obs_phys(self, data=None):
        return self._last_raw

    @property
    def data(self):
        return None

    def success(self, o_phys):
        if self.name == "pendulum":      # upright and (almost) at rest at the end of the episode
            return bool(o_phys[0] > 0.95 and abs(o_phys[2]) < 1.0)
        if self.name == "mcar":          # reached the flag
            return bool(o_phys[0] >= 0.45)
        return True          # "success" = survived the full episode without termination

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
