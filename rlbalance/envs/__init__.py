from .wheeled_pendulum import WheeledPendulumEnv
from .rolabola import RolaBolaEnv
from .gym_wrapper import GymEnv, GYM_IDS

ENVS = {"wheeled": WheeledPendulumEnv, "rolabola": RolaBolaEnv}
CUSTOM_ENVS = tuple(ENVS)          # envs with LQR / ROA / push analysis
ALL_ENVS = CUSTOM_ENVS + tuple(GYM_IDS)


def make_env(name: str, **kw):
    if name in GYM_IDS:
        return GymEnv(name, **{k: v for k, v in kw.items() if k in ("max_steps", "obs_noise", "render_mode")})
    return ENVS[name](**kw)
