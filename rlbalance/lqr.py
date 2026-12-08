"""Linearisation of the MuJoCo environments and a discrete-time LQR baseline.

The linear model is obtained by central finite differences of the
*control-period* map  x_{k+1} = F(x_k, u_k)  (frame_skip physics steps),
around an equilibrium x* in which the contact penetrations have settled.
"""
from __future__ import annotations

import numpy as np
import mujoco
from scipy.linalg import solve_discrete_are

# indices of qpos entries that are free to settle (vertical slides on contact)
SETTLE_FREE = {"WheeledPendulumEnv": [1], "RolaBolaEnv": [1, 4]}
# cyclic coordinates (wheel / roller angle): the dynamics do not depend on
# them, and MuJoCo friction has no positional "spring", so they are
# uncontrollable integrators.  They are dropped from the LQR state.
CYCLIC = {"WheeledPendulumEnv": [3], "RolaBolaEnv": [2]}


def reduced_index(env):
    drop = CYCLIC[type(env).__name__]
    return np.array([i for i in range(2 * env.nv) if i not in drop])


def equilibrium(env, n_settle: int = 1500) -> np.ndarray:
    """Upright equilibrium with contact penetrations settled."""
    env.reset(options={"init": {}})
    x0 = env.get_full_state()
    free = SETTLE_FREE[type(env).__name__]
    m, d = env.model, env.data
    for _ in range(n_settle):
        d.ctrl[:] = 0
        mujoco.mj_step(m, d)
        q = d.qpos.copy()
        keep = [i for i in range(env.nv) if i not in free]
        q[keep] = x0[keep]
        d.qpos[:] = q
        d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    return env.get_full_state()


def step_map(env, x: np.ndarray, u: np.ndarray) -> np.ndarray:
    env.set_full_state(x)
    env.data.ctrl[:] = u
    for _ in range(env.frame_skip):
        mujoco.mj_step(env.model, env.data)
    return env.get_full_state()


def linearize(env, x_eq: np.ndarray, eps: float = 1e-6):
    """A = dF/dx, B = dF/du (control period), C = d obs_normalised / dx."""
    n, nu = len(x_eq), env.nu
    u0 = np.zeros(nu)
    A = np.zeros((n, n))
    B = np.zeros((n, nu))
    no = len(env.obs_scale)
    C = np.zeros((no, n))
    for i in range(n):
        dx = np.zeros(n)
        dx[i] = eps
        A[:, i] = (step_map(env, x_eq + dx, u0) - step_map(env, x_eq - dx, u0)) / (2 * eps)
        C[:, i] = (env.obs_from_full_state(x_eq + dx) - env.obs_from_full_state(x_eq - dx)) / (2 * eps)
    for j in range(nu):
        du = np.zeros(nu)
        du[j] = eps
        B[:, j] = (step_map(env, x_eq, du) - step_map(env, x_eq, -du)) / (2 * eps)
    return A, B, C


def uncontrollable_invariants(A, B, mag_tol=1e-3, ctrl_tol=1e-4):
    """Left eigenvectors l of A with |lambda| ~ 1 that B cannot excite (l B ~ 0).

    Such an l gives a conserved quantity z0 = l x of the linearised dynamics
    (l A = l, l B = 0).  For the rola-bola this is the integral of the two
    no-slip rolling constraints,
        x_b_dot - h alpha_dot = 2 x_r_dot   =>   x_b - 2 x_r - h alpha = const,
    i.e. the rider cannot move the contact point on the board.  A finite-
    difference model makes l B only *numerically* zero, so the test is on the
    normalised |l B| rather than on the PBH rank."""
    w, Vl = np.linalg.eig(A.T)
    rows = []
    for lam, v in zip(w, Vl.T):
        if abs(lam.imag) > 1e-9 or abs(abs(lam) - 1) > mag_tol:
            continue
        v = np.real(v)
        if np.abs(v @ B).max() / (np.linalg.norm(v) * np.linalg.norm(B) + 1e-15) < ctrl_tol:
            rows.append(v / np.abs(v).max())
    return np.array(rows).reshape(len(rows), A.shape[0])


def invariant_transform(L, n):
    """T = [L; selected unit rows] so that z = T x = [z0 (invariants); z_r]."""
    replaced = []
    for row in L:
        order = [i for i in np.argsort(-np.abs(row)) if i not in replaced]
        replaced.append(order[0])
    rest = [i for i in range(n) if i not in replaced]
    return np.vstack([L, np.eye(n)[rest]]) if len(L) else np.eye(n)


def controllable_rho(A, B, Acl, L=None):
    """Spectral radius of a closed loop A_cl on the controllable part, i.e.
    after removing the conserved invariants (whose eigenvalue is exactly 1
    for *any* feedback).  If L is None, the invariants are detected."""
    L = uncontrollable_invariants(A, B) if L is None else L
    k = len(L)
    if k == 0:
        return float(np.max(np.abs(np.linalg.eigvals(Acl))))
    T = invariant_transform(L, A.shape[0])
    Az = T @ Acl @ np.linalg.inv(T)
    return float(np.max(np.abs(np.linalg.eigvals(Az[k:, k:]))))


class LQRController:
    """u = clip(-K (x - x*)) using the full simulator state (privileged).

    If the linearisation has conserved invariants z0 = L x (rola-bola), the
    Riccati equation is solved on the controllable part z_r only, and the
    controller regulates z_r to the best equilibrium reachable for the
    current z0 instead of to the origin (steady-state feed-forward from a
    KKT system):
        min_{z_r*, u*}  z_r*' Q z_r* + u*' R u*
        s.t.  (A_rr - I) z_r* + B_r u* + A_r0 z0 = 0
        u = u* - K (z_r - z_r*)   with  z_r* = Gz z0,  u* = Gu z0.
    Set factor_invariants=False for the plain LQR (ablation)."""

    def __init__(self, env, q_obs=None, r: float = 0.5, eps_reg: float = 1e-4,
                 factor_invariants: bool = True):
        self.env = env
        self.x_eq = equilibrium(env)
        A, B, C = linearize(env, self.x_eq)
        self.idx = reduced_index(env)
        A, B, C = A[np.ix_(self.idx, self.idx)], B[self.idx], C[:, self.idx]
        self.A, self.B, self.C = A, B, C
        n = A.shape[0]
        q_obs = np.ones(C.shape[0]) if q_obs is None else np.asarray(q_obs)
        Q = C.T @ np.diag(q_obs) @ C + eps_reg * np.eye(n)
        R = r * np.eye(B.shape[1])
        L = uncontrollable_invariants(A, B) if factor_invariants else np.zeros((0, n))
        self.invariants = L
        k = len(L)
        T = invariant_transform(L, n)
        Ti = np.linalg.inv(T)
        Az, Bz, Qz = T @ A @ Ti, T @ B, Ti.T @ Q @ Ti
        Ar, Br, Qr = Az[k:, k:], Bz[k:], Qz[k:, k:]
        P = solve_discrete_are(Ar, Br, Qr, R)
        Kr = np.linalg.solve(R + Br.T @ P @ Br, Br.T @ P @ Ar)
        if k:
            nr, nu = Ar.shape[0], Br.shape[1]
            H = np.block([[Qr, np.zeros((nr, nu))], [np.zeros((nu, nr)), R]])
            Cc = np.hstack([Ar - np.eye(nr), Br])
            KKT = np.block([[2 * H, Cc.T], [Cc, np.zeros((nr, nr))]])
            rhs = np.vstack([np.zeros((nr + nu, k)), -Az[k:, :k]])
            sol = np.linalg.lstsq(KKT, rhs, rcond=None)[0]
            Gz, Gu = sol[:nr], sol[nr:nr + nu]
            # u = Gu z0 - Kr (z_r - Gz z0)  ->  one linear map of x
            M = (Gu + Kr @ Gz) @ T[:k] - Kr @ T[k:]
        else:
            M = -Kr @ T
        K = -M
        # do not feed back the contact-penetration coordinates (z, z_dot):
        # they are fast, stable, and their equilibrium value is only known
        # up to the solver's penetration depth.
        nv = env.nv
        zcols = [j for j, i in enumerate(self.idx)
                 if (i % nv) in SETTLE_FREE[type(env).__name__]]
        K[:, zcols] = 0.0
        self.K = K
        self.P = P
        self.closed_loop_eigs = np.linalg.eigvals(A - B @ self.K)
        self.rho = controllable_rho(A, B, A - B @ self.K, uncontrollable_invariants(A, B))
        # gain expressed in (normalised) observation coordinates, least squares
        self.Cpinv = np.linalg.pinv(C)
        self.K_obs = self.K @ self.Cpinv

    def bind(self, env):
        """Read the state from `env` (the environment being evaluated)."""
        self.env = env
        return self

    def __call__(self, obs=None):
        x = self.env.get_full_state()
        dx = (x - self.x_eq)[self.idx]
        if getattr(self.env, "obs_noise", 0) > 0:
            # same sensor noise as the RL agents: noise on the (normalised)
            # observation, mapped to state coordinates.  States the agents do
            # not observe stay exact (LQR keeps privileged information there).
            n = self.env.obs_noise * self.env.np_random.standard_normal(self.C.shape[0])
            dx = dx + self.Cpinv @ n
        return np.clip(-self.K @ dx, -1, 1)

    def reduced(self, x):
        return (x - self.x_eq)[self.idx]


def open_loop_eigs(env):
    x_eq = equilibrium(env)
    A, B, C = linearize(env, x_eq)
    i = reduced_index(env)
    return np.linalg.eigvals(A[np.ix_(i, i)])
