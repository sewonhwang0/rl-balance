"""Common base class for the planar MuJoCo balancing environments.

All joints are slide/hinge joints, so the MuJoCo state is simply
    x_full = [qpos, qvel]  (dimension 2 * nv)
which makes finite-difference linearisation (for LQR and for the policy
Jacobian analysis) straightforward.

Each subclass defines
    XML                  : MJCF model string
    obs_scale            : physical scale for each observation entry
    _obs_phys(data)      : physical observation vector (un-normalised)
    _set_initial(qpos, qvel, params) : write a consistent initial state
    _terminated(obs_phys)
    _reward(obs_phys, u)
"""
from __future__ import annotations

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


class PlanarBalanceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    XML: str = ""
    obs_scale: np.ndarray = None  # set in subclass
    obs_names: list = []
    frame_skip = 5  # timestep 0.002 -> control at 100 Hz

    def __init__(self, max_steps: int = 500, reward_type: str = "dense",
                 obs_noise: float = 0.0, param_scale: dict | None = None,
                 domain_rand: float = 0.0, render_mode: str | None = None):
        self.max_steps = max_steps
        self.reward_type = reward_type
        self.obs_noise = obs_noise
        self.domain_rand = domain_rand
        self.render_mode = render_mode
        self.model = mujoco.MjModel.from_xml_string(self.XML)
        self.data = mujoco.MjData(self.model)
        self._nominal_mass = self.model.body_mass.copy()
        self._nominal_inertia = self.model.body_inertia.copy()
        self._nominal_friction = self.model.geom_friction.copy()
        self.param_scale = dict(param_scale or {})
        self._apply_params(self.param_scale)
        self.nv = self.model.nv
        self.nu = self.model.nu
        n = len(self.obs_scale)
        self.observation_space = spaces.Box(-np.inf, np.inf, (n,), np.float64)
        self.action_space = spaces.Box(-1.0, 1.0, (self.nu,), np.float64)
        self.dt = self.model.opt.timestep * self.frame_skip
        self._renderer = None
        self.t = 0
        self.np_random = np.random.default_rng()

    # ------------------------------------------------------------------ params
    def _apply_params(self, scale: dict):
        """scale = {"mass": s_m, "friction": s_f} multiplicative factors."""
        sm = scale.get("mass", 1.0)
        sf = scale.get("friction", 1.0)
        self.model.body_mass[:] = self._nominal_mass * sm
        self.model.body_inertia[:] = self._nominal_inertia * sm
        self.model.geom_friction[:] = self._nominal_friction * sf

    # ------------------------------------------------------------------ obs
    def _obs_phys(self, data) -> np.ndarray:
        raise NotImplementedError

    def normalize(self, obs_phys: np.ndarray) -> np.ndarray:
        return obs_phys / self.obs_scale

    def get_obs(self) -> np.ndarray:
        o = self.normalize(self._obs_phys(self.data))
        if self.obs_noise > 0:
            o = o + self.obs_noise * self.np_random.standard_normal(o.shape)
        return o

    # ------------------------------------------------------------------ state
    def get_full_state(self) -> np.ndarray:
        return np.concatenate([self.data.qpos, self.data.qvel]).copy()

    def set_full_state(self, x: np.ndarray):
        self.data.qpos[:] = x[: self.nv]
        self.data.qvel[:] = x[self.nv:]
        self.data.ctrl[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def obs_from_full_state(self, x: np.ndarray) -> np.ndarray:
        """Normalised (noise-free) observation of a given full state."""
        d = mujoco.MjData(self.model)
        d.qpos[:] = x[: self.nv]
        d.qvel[:] = x[self.nv:]
        mujoco.mj_forward(self.model, d)
        return self.normalize(self._obs_phys(d))

    # ------------------------------------------------------------------ gym API
    def _set_initial(self, params: dict | None):
        raise NotImplementedError

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        if self.domain_rand > 0:
            dr = self.domain_rand
            self._apply_params({
                "mass": self.np_random.uniform(1 - dr, 1 + dr),
                "friction": self.np_random.uniform(1 - dr, 1 + dr)})
        mujoco.mj_resetData(self.model, self.data)
        params = (options or {}).get("init", None)
        self._set_initial(params)
        mujoco.mj_forward(self.model, self.data)
        self.t = 0
        return self.get_obs(), {}

    def step(self, action):
        u = np.clip(np.asarray(action, dtype=np.float64).reshape(self.nu), -1, 1)
        self.data.ctrl[:] = u
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.t += 1
        o_phys = self._obs_phys(self.data)
        terminated = bool(self._terminated(o_phys)) or not np.all(np.isfinite(o_phys))
        truncated = self.t >= self.max_steps
        r = float(self._reward(o_phys, u)) if not terminated else 0.0
        info = {"obs_phys": o_phys}
        return self.get_obs(), r, terminated, truncated, info

    def apply_push(self, body: str, force_x: float):
        """External horizontal force on a body (cleared by clear_push)."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
        self.data.xfrc_applied[bid, 0] = force_x

    def clear_push(self):
        self.data.xfrc_applied[:] = 0

    # ------------------------------------------------------------------ render
    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 384, 512)
        self._renderer.update_scene(self.data, camera="side")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
