"""Wheeled inverted pendulum (planar Segway).

A pole pivots about the axle of a wheel that rolls on the floor (real
MuJoCo contact with friction). A motor between pole and wheel applies
torque; the reaction acts on the pole, so the only way to keep the pole
upright is to drive the wheel underneath it.

Generalised coordinates (all slide/hinge):
    qpos = [x, z, theta, phi]   x,z: axle position, theta: pole pitch
                                (positive = tilting toward +x), phi: wheel
                                angle relative to the pole
Observation (physical units, then divided by obs_scale):
    [theta, theta_dot, x, x_dot]
Action: u in [-1, 1], motor torque = GEAR * u.
"""
import numpy as np
from .base import PlanarBalanceEnv

R_WHEEL = 0.10
POLE_LEN = 0.80
GEAR = 4.0

XML = f"""
<mujoco model="wheeled_pendulum">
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
    <camera name="side" pos="0 -3.0 0.6" xyaxes="1 0 0 0 0 1"/>
    <geom name="floor" type="plane" size="10 2 0.1" material="grid"/>
    <body name="pole" pos="0 0 {R_WHEEL}">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="z" type="slide" axis="0 0 1"/>
      <joint name="theta" type="hinge" axis="0 1 0"/>
      <geom name="pole" type="capsule" fromto="0 0 0 0 0 {POLE_LEN}" size="0.025"
            mass="3.0" rgba=".2 .4 .8 1" contype="0" conaffinity="0"/>
      <geom name="head" type="sphere" pos="0 0 {POLE_LEN}" size="0.05" mass="0.5"
            rgba=".9 .3 .2 1" contype="0" conaffinity="0"/>
      <body name="wheel" pos="0 0 0">
        <joint name="phi" type="hinge" axis="0 1 0" damping="0.001"/>
        <geom name="wheel" type="cylinder" fromto="0 -0.03 0 0 0.03 0" size="{R_WHEEL}"
              mass="1.0" rgba=".2 .2 .2 1"/>
        <geom name="spoke" type="box" size="{R_WHEEL*0.9} 0.032 0.008" mass="0.001"
              rgba=".9 .9 .2 1" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor" joint="phi" gear="{GEAR}" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""


class WheeledPendulumEnv(PlanarBalanceEnv):
    XML = XML
    obs_names = ["theta", "theta_dot", "x", "x_dot"]
    obs_scale = np.array([1.0, 5.0, 2.0, 3.0])
    THETA_FAIL = 1.0
    X_FAIL = 2.0
    push_body = "pole"
    # grid used for region-of-attraction maps: (name, index in obs_phys, range)
    roa_axes = (("theta0 [rad]", 0.9), ("theta_dot0 [rad/s]", 4.0))

    def __init__(self, init_range: float = 0.15, pos_weight: float = 0.1,
                 xdot_weight: float = 0.01, **kw):
        self.init_range = init_range
        self.pos_weight = pos_weight        # reward weight on x^2  (default 0.1)
        self.xdot_weight = xdot_weight      # reward weight on x_dot^2 (default 0.01)
        super().__init__(**kw)

    def _obs_phys(self, d):
        x, z, th, phi = d.qpos
        xd, zd, thd, phid = d.qvel
        return np.array([th, thd, x, xd])

    def _set_initial(self, params):
        if params is None:
            a = self.init_range
            th = self.np_random.uniform(-a, a)
            thd = self.np_random.uniform(-a, a)
            x = self.np_random.uniform(-0.2, 0.2)
        else:
            th, thd = params.get("theta", 0.0), params.get("theta_dot", 0.0)
            x = params.get("x", 0.0)
        q = self.data.qpos
        v = self.data.qvel
        q[:] = [x, 0.0, th, -th]      # wheel absolute angle 0
        v[:] = [0.0, 0.0, thd, -thd]  # wheel not spinning -> no slip

    def init_from_grid(self, a, b):
        return {"theta": a, "theta_dot": b}

    def _terminated(self, o):
        return abs(o[0]) > self.THETA_FAIL or abs(o[2]) > self.X_FAIL

    def _reward(self, o, u):
        th, thd, x, xd = o
        if self.reward_type == "alive":
            return 1.0
        r = (1.0 - 0.5 * (th / 0.5) ** 2 - self.pos_weight * x ** 2 - 0.01 * thd ** 2
             - self.xdot_weight * xd ** 2)
        if self.reward_type == "dense":
            r -= 0.05 * float(np.sum(u ** 2))
        return r  # "noenergy": same without the control penalty

    def success(self, o):
        return abs(o[0]) < 0.1 and abs(o[2]) < self.X_FAIL
