"""Rola-bola: a board resting on a free rolling cylinder, with a rider.

Bodies (all planar):
    roller : capsule lying along y, free in (x, z, pitch); contacts floor
    board  : box resting on the roller, free in (x, z, pitch); NOT attached,
             it can roll and slide on the roller (contact with friction)
    rider  : inverted pendulum hinged at the board centre; the only actuator
             is the "ankle" torque between board and rider.

Observation (physical units):
    [alpha, alpha_dot, beta, beta_dot, s, s_dot, xr, xr_dot]
    alpha : board pitch            beta : rider absolute pitch
    s     : board centre minus roller centre (x)   xr : roller x
Action: u in [-1, 1], ankle torque = GEAR * u.
"""
import numpy as np
from .base import PlanarBalanceEnv

R = 0.06          # roller radius
HH = 0.012        # board half thickness
HL = 0.35         # board half length
RIDER_LEN = 0.7
GEAR = 10.0

XML = f"""
<mujoco model="rolabola">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual><global offwidth="640" offheight="480"/>
    <headlight ambient=".45 .45 .45" diffuse=".55 .55 .55" specular=".1 .1 .1"/></visual>
  <default>
    <geom friction="1.5 0.005 0.0001" solref="0.004 1"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".95 .95 .95"
             width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.05"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".93 .94 .96" rgb2=".72 .76 .82"
             width="256" height="256"/>
  </asset>
  <worldbody>
    <light pos="0 -2 3" dir="0 1 -1"/>
    <camera name="side" pos="0 -2.4 0.5" xyaxes="1 0 0 0 0 1"/>
    <geom name="floor" type="plane" size="10 2 0.1" material="grid"/>
    <body name="roller" pos="0 0 {R}">
      <joint name="rx" type="slide" axis="1 0 0"/>
      <joint name="rz" type="slide" axis="0 0 1"/>
      <joint name="rpsi" type="hinge" axis="0 1 0" damping="0.0005"/>
      <geom name="roller" type="capsule" fromto="0 -0.15 0 0 0.15 0" size="{R}"
            mass="1.5" rgba=".3 .3 .3 1"/>
      <geom name="mark" type="box" size="{R*0.95} 0.152 0.006" mass="0.001"
            rgba=".9 .9 .2 1" contype="0" conaffinity="0"/>
    </body>
    <body name="board" pos="0 0 {2*R + HH}">
      <joint name="bx" type="slide" axis="1 0 0"/>
      <joint name="bz" type="slide" axis="0 0 1"/>
      <joint name="balpha" type="hinge" axis="0 1 0"/>
      <geom name="board" type="box" size="{HL} 0.12 {HH}" mass="1.0" rgba=".7 .5 .3 1"/>
      <body name="rider" pos="0 0 {HH}">
        <joint name="ankle" type="hinge" axis="0 1 0" damping="0.01"/>
        <geom name="legs" type="capsule" fromto="0 0 0.02 0 0 {RIDER_LEN}" size="0.04"
              mass="3.0" rgba=".2 .4 .8 1" contype="0" conaffinity="0"/>
        <geom name="head" type="sphere" pos="0 0 {RIDER_LEN + 0.06}" size="0.06" mass="1.0"
              rgba=".9 .3 .2 1" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="ankle" joint="ankle" gear="{GEAR}" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""


class RolaBolaEnv(PlanarBalanceEnv):
    XML = XML
    obs_names = ["alpha", "alpha_dot", "beta", "beta_dot", "s", "s_dot", "xr", "xr_dot"]
    obs_scale = np.array([0.35, 3.0, 0.8, 4.0, 0.3, 1.5, 2.0, 2.0])
    ALPHA_FAIL = 0.33   # board end touches the floor around 0.34 rad
    BETA_FAIL = 0.8
    S_FAIL = 0.30
    X_FAIL = 2.0
    push_body = "rider"
    roa_axes = (("alpha0 [rad]", 0.30), ("beta0 [rad]", 0.6))

    def __init__(self, init_range: float = 0.03, **kw):
        self.init_range = init_range
        super().__init__(**kw)

    def _obs_phys(self, d):
        rx, rz, rpsi, bx, bz, al, ank = d.qpos
        rxd, rzd, rpsid, bxd, bzd, ald, ankd = d.qvel
        return np.array([al, ald, al + ank, ald + ankd, bx - rx, bxd - rxd, rx, rxd])

    def _place(self, alpha, beta, s=0.0, xr=0.0):
        """Board tangent to the roller at pitch alpha, offset s along the board."""
        n = np.array([np.sin(alpha), np.cos(alpha)])     # board normal (x, z)
        t = np.array([np.cos(alpha), -np.sin(alpha)])    # board tangent (x, z)
        c_roll = np.array([xr, R])
        c_board = c_roll + (R + HH) * n + s * t
        q = self.data.qpos
        q[:] = [xr, 0.0, 0.0,
                c_board[0], c_board[1] - (2 * R + HH), alpha,
                beta - alpha]
        self.data.qvel[:] = 0.0

    def _set_initial(self, params):
        if params is None:
            a = self.init_range
            self._place(self.np_random.uniform(-a, a), self.np_random.uniform(-a, a),
                        s=self.np_random.uniform(-0.005, 0.005))
        else:
            self._place(params.get("alpha", 0.0), params.get("beta", 0.0),
                        params.get("s", 0.0), params.get("xr", 0.0))

    def init_from_grid(self, a, b):
        return {"alpha": a, "beta": b}

    def _terminated(self, o):
        return (abs(o[0]) > self.ALPHA_FAIL or abs(o[2]) > self.BETA_FAIL
                or abs(o[4]) > self.S_FAIL or abs(o[6]) > self.X_FAIL)

    def _reward(self, o, u):
        al, ald, be, bed, s, sd, xr, xrd = o
        if self.reward_type == "alive":
            return 1.0
        r = (1.0 - 0.5 * (al / 0.33) ** 2 - 0.3 * (be / 0.8) ** 2 - 0.3 * (s / 0.3) ** 2
             - 0.05 * xr ** 2 - 0.005 * (ald ** 2 + bed ** 2))
        if self.reward_type == "dense":
            r -= 0.05 * float(np.sum(u ** 2))
        return r

    def success(self, o):
        return abs(o[0]) < 0.1 and abs(o[2]) < 0.15
