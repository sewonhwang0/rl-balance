"""Does the linearisation-based certificate (certify.py) hold for the *full* policy?

For every controller that certify.py certified, sample points in its certified ellipsoid
{(o - o_lin)^T P (o - o_lin) <= c} and evaluate dV/dt along the identified model closed with the
*unmodified* policy (exact tanh, all polynomial terms / the full MLP). Report the fraction of points
where V does not decrease, and the largest sub-level c' <= c on which no violation was sampled.
Sampling can only find violations; it does not prove their absence.

    python check_linear_certs.py --results <results dir>
"""
import argparse
import json
import os
import warnings

import numpy as np
import torch

from certify import S, Sim, identify
from certify_full import numeric_field
from rlbalance.train import load_agent

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    old = json.load(open(os.path.join(a.results, "analysis", "certify.json")))
    model, _ = identify(Sim())
    rng = np.random.default_rng(0)
    out = []
    for r in old["controllers"]:
        if not r.get("certified") or r["name"].startswith("LQR"):
            continue
        agent, cfg = load_agent(os.path.join(a.results, "wheeled_" + r["name"]))
        actor = agent.actor

        def mu_fn(o, actor=actor):
            with torch.no_grad():
                return float(actor.mu(actor.features(torch.as_tensor(np.asarray(o)[None], dtype=torch.float32)))[0, 0])
        f = numeric_field(model, mu_fn)
        keep = [i for i, nm in enumerate(["theta", "theta_dot", "x", "x_dot"]) if nm in r["state"]]
        P = np.array(r["P"]); c = r["c"]
        o_eq = np.array([r["equilibrium"][k] for k in ("theta", "theta_dot", "x", "x_dot")]) / S
        # batch evaluation of the closed loop with the full policy
        n = len(keep)
        Y = rng.standard_normal((a.n, n))
        rad = np.sqrt(np.einsum("ij,jk,ik->i", Y, P, Y))
        lev = rng.uniform(0, 1, a.n)                               # fraction of c
        Y = Y / rad[:, None] * np.sqrt(lev * c)[:, None]
        bad_levels = []
        for y, l in zip(Y, lev):
            o = o_eq.copy(); o[keep] += y
            vd = 2 * y @ P @ f(o)[keep]
            if vd >= 0:
                bad_levels.append(l)
        frac = len(bad_levels) / a.n
        c_ok = (min(bad_levels) * c) if bad_levels else c
        th = lambda cc: float(np.degrees(np.sqrt(cc * np.linalg.inv(P[:2, :2])[0, 0]) * S[0]))  # noqa: E731
        row = dict(name=r["name"], c_linear=c, theta_linear_deg=th(c), violation_fraction=frac,
                   c_no_violation=c_ok, theta_no_violation_deg=th(c_ok), holds=frac == 0.0)
        out.append(row)
        print(f"{r['name']:35s} linear cert {row['theta_linear_deg']:.2f} deg | full policy violates dV<0 on "
              f"{100 * frac:.1f}% of samples | holds up to {row['theta_no_violation_deg']:.2f} deg", flush=True)
    json.dump(out, open(os.path.join(a.results, "analysis", "linear_cert_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
