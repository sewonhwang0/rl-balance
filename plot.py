"""Figures and tables for the report.

    python plot.py --results results

Produces in results/figures/:
    curves_<env>.png        learning curves, mean +- 95% CI over seeds
    final_<env>.csv / .md   final performance table (mean, 95% CI, IQM)
    roa_<env>.png           region-of-attraction maps (seed 0 of each method + LQR)
    roa_area_<env>.png      ROA area and push recovery, mean +- 95% CI
    eig_<env>.png           closed-loop eigenvalues at the equilibrium vs LQR
    noise_<env>.png         success under sensor noise
    ablation_td3_<env>.png  TD3 -> DDPG component ablation (MLP vs Chebyshev)
    families_<env>.png      polynomial-family ablation (chebyshev/legendre/monomial/cosine)
    ladder_<algo>.png       dimension ladder: Chebyshev vs MLP from 4-D to 11-D tasks
    prune.png               return kept vs number of Chebyshev terms (needs prune.py first)
    certify_wheeled.png     empirical ROA with the SOS-certified region (needs certify.py first)
    sweep_<key>_<env>.png   any hyper-parameter sweep found (tag/degree)

Encoding: colour = algorithm (fixed order), line style = policy class
(solid = MLP, dashed = Chebyshev, dotted = linear), grey = LQR.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# validated categorical palette (fixed order, never cycled) — one slot per algorithm
ALGO_COLORS = {"sac": "#2a78d6", "td3": "#eb6834", "ddpg": "#1baf7a",
               "ppo": "#eda100", "ars": "#e87ba4"}
LQR_COLOR = "#52514e"
POLICY_STYLE = {"mlp": "-", "cheb": "--", "linear": ":"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
    "legend.frameon": False,
})


def ci95(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def iqm(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n < 4:
        return float(np.mean(x))
    return float(np.mean(x[n // 4: n - n // 4]))


def label_of(row):
    pol = row["policy"]
    if pol == "cheb":
        fam = row.get("family", "chebyshev")
        fam = "" if fam in ("chebyshev", "", None) or fam != fam else f",{fam}"
        pol = f"cheb(d={int(row['degree'])},{row['basis']}{fam})"
    tag = f" [{row['tag']}]" if isinstance(row.get("tag"), str) and row["tag"] else ""
    return f"{row['algo'].upper()} / {pol}{tag}"


def load_logs(results):
    dfs = []
    for f in glob.glob(os.path.join(results, "*", "log.csv")):
        df = pd.read_csv(f)
        df["run"] = os.path.basename(os.path.dirname(f))
        fin = os.path.join(os.path.dirname(f), "final.json")
        if os.path.exists(fin):
            for k, v in json.load(open(fin)).items():
                df[f"final_{k}"] = v
        dfs.append(df)
    if not dfs:
        raise SystemExit(f"no runs found in {results}")
    df = pd.concat(dfs, ignore_index=True)
    df["tag"] = df["tag"].fillna("").astype(str)
    df["degree"] = df["degree"].fillna(0)
    df["basis"] = df["basis"].fillna("")
    if "family" not in df:
        df["family"] = "chebyshev"
    df["family"] = df["family"].fillna("chebyshev")
    df["label"] = df.apply(label_of, axis=1)
    return df


def plot_curves(df, env, out):
    d = df[(df.env == env) & (df.tag == "")]
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for (label, algo, pol), g in d.groupby(["label", "algo", "policy"]):
        for ax, metric in zip(axes, ["return", "success"]):
            piv = g.pivot_table(index="step", columns="seed", values=metric)
            m = piv.mean(axis=1)
            c = piv.apply(ci95, axis=1)
            ax.plot(m.index, m.values, POLICY_STYLE.get(pol, "-"),
                    color=ALGO_COLORS.get(algo, MUTED), label=label)
            ax.fill_between(m.index, m - c, m + c, color=ALGO_COLORS.get(algo, MUTED),
                            alpha=0.12, linewidth=0)
    axes[0].set(title=f"{env}: evaluation return", xlabel="environment steps", ylabel="return")
    axes[1].set(title=f"{env}: success rate", xlabel="environment steps", ylabel="success rate",
                ylim=(-0.03, 1.03))
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.text(0.01, 0.01, "mean ± 95% CI over seeds (t-distribution)", color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"curves_{env}.png"), bbox_inches="tight")
    plt.close(fig)


def final_table(df, env, out):
    d = df[df.env == env].sort_values("step").groupby("run").tail(1)
    if "final_return" not in d:
        return None
    rows = []
    for label, g in d.groupby("label"):
        rows.append(dict(method=label, n_seeds=len(g), actor_params=int(g.actor_params.iloc[0]),
                         return_mean=g.final_return.mean(), return_ci95=ci95(g.final_return),
                         return_iqm=iqm(g.final_return),
                         success_mean=g.final_success.mean(), success_ci95=ci95(g.final_success),
                         smoothness=g.final_smoothness.mean(), energy=g.final_energy.mean(),
                         train_time_s=g.final_train_time.mean()))
    t = pd.DataFrame(rows).sort_values("return_mean", ascending=False)
    t.to_csv(os.path.join(out, f"final_{env}.csv"), index=False)
    with open(os.path.join(out, f"final_{env}.md"), "w") as f:
        f.write(t.round(3).to_markdown(index=False))
    return t


def plot_roa(results, env, out):
    adir = os.path.join(results, "analysis")
    files = sorted(glob.glob(os.path.join(adir, f"roa_{env}_*.npz")))
    files = [f for f in files if f.endswith("_s0.npz") or f.endswith("_lqr.npz")]
    files = [f for f in files if "_lqr" in f or os.path.basename(f).count("_") <= 4]
    if not files:
        return
    n = len(files)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.0 * rows), squeeze=False)
    for ax, f in zip(axes.flat, files):
        z = np.load(f, allow_pickle=True)
        A, B = z["a"], z["b"]
        ax.imshow(z["success"], origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=1.3,
                  extent=[A[0], A[-1], B[0], B[-1]])
        name = os.path.basename(f)[4:-4].replace(env + "_", "")
        ax.set_title(f"{name}\narea={float(z['area']):.2f}", fontsize=8)
        ax.set_xlabel(str(z["a_name"]), fontsize=8)
        ax.set_ylabel(str(z["b_name"]), fontsize=8)
        ax.grid(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"{env}: region of attraction (dark = recovers)", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"roa_{env}.png"), bbox_inches="tight")
    plt.close(fig)


def plot_roa_area(results, env, out):
    f = os.path.join(results, "analysis", "summary.csv")
    if not os.path.exists(f):
        return
    s = pd.read_csv(f)
    s = s[(s.env == env) & (s.tag.fillna("") == "")]
    if s.empty or s.roa_area.isna().all():
        return
    s["label"] = s.apply(lambda r: "LQR" if r.algo == "lqr" else
                         f"{r.algo.upper()}/{r.policy}", axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metric, title in [(axes[0], "roa_area", "ROA area (fraction of grid)"),
                              (axes[1], "push_mean", "max recoverable push [N]")]:
        g = s.groupby(["label", "algo", "policy"])[metric].agg(["mean", ci95]).reset_index()
        g = g.sort_values("mean")
        y = np.arange(len(g))
        colors = [LQR_COLOR if a == "lqr" else ALGO_COLORS.get(a, MUTED) for a in g.algo]
        bars = ax.barh(y, g["mean"], xerr=g["ci95"].fillna(0), color=colors, height=0.6,
                       edgecolor="white", linewidth=2, error_kw=dict(ecolor=MUTED, lw=1))
        for b, pol in zip(bars, g.policy):
            if pol == "cheb":
                b.set_hatch("//")
        ax.set_yticks(y, g.label, fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.02, "hatched = Chebyshev policy; error bars = 95% CI over seeds",
             color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"roa_area_{env}.png"), bbox_inches="tight")
    plt.close(fig)


def plot_noise(results, env, out):
    """Success rate under Gaussian sensor noise (normalised observation units)."""
    f = os.path.join(results, "analysis", "summary.csv")
    if not os.path.exists(f):
        return
    s = pd.read_csv(f)
    s = s[(s.env == env) & (s.tag.fillna("") == "")]
    cols = sorted(c for c in s.columns if c.startswith("noise") and c.endswith("_success"))
    if s.empty or not cols:
        return
    s["label"] = s.apply(lambda r: "LQR" if r.algo == "lqr" else f"{r.algo.upper()}/{r.policy}", axis=1)
    s["success_clean"] = s["eval_success"]
    levels = ["success_clean"] + cols
    names = ["σ = 0"] + [c[len("noise"):-len("_success")] for c in cols]
    names = [n if n.startswith("σ") else f"σ = {n}" for n in names]
    g = s.groupby(["label", "algo", "policy"])[levels].mean().reset_index()
    g = g.sort_values(levels[-1])
    fig, axes = plt.subplots(1, len(levels), figsize=(3.6 * len(levels), 0.35 * len(g) + 1.6),
                             sharey=True)
    y = np.arange(len(g))
    for ax, col, nm in zip(axes, levels, names):
        colors = [LQR_COLOR if a == "lqr" else ALGO_COLORS.get(a, MUTED) for a in g.algo]
        bars = ax.barh(y, g[col], color=colors, height=0.6, edgecolor="white", linewidth=2)
        for b, pol in zip(bars, g.policy):
            if pol == "cheb":
                b.set_hatch("//")
        ax.set_xlim(0, 1.02)
        ax.set_title(f"success, sensor noise {nm}", fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, g.label, fontsize=8)
    fig.text(0.01, -0.02, "noise std in normalised observation units; LQR gets the same noise on the "
             "observed coordinates; hatched = Chebyshev", color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"noise_{env}.png"), bbox_inches="tight")
    plt.close(fig)


ABLATION_ORDER = [("td3", ""), ("td3", "abl-notwin"), ("td3", "abl-nodelay"),
                  ("td3", "abl-nosmooth"), ("ddpg", "")]
ABLATION_NAMES = ["TD3\n(all three)", "− twin\ncritic", "− delayed\nupdate",
                  "− target\nsmoothing", "DDPG\n(none)"]


def plot_ablation(df, env, out):
    """TD3 -> DDPG ablation: remove one of TD3's three changes at a time."""
    d = df[(df.env == env) & df.algo.isin(["td3", "ddpg"])].sort_values("step").groupby("run").tail(1)
    if "final_return" not in d or not (d.tag.str.startswith("abl")).any():
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(ABLATION_ORDER))
    width = 0.38
    for j, (pol, color, hatch) in enumerate([("mlp", ALGO_COLORS["td3"], ""),
                                             ("cheb", ALGO_COLORS["td3"], "//")]):
        for ax, metric, title in [(axes[0], "final_return", "final return"),
                                  (axes[1], "final_success", "success rate")]:
            means, cis = [], []
            for algo, tag in ABLATION_ORDER:
                g = d[(d.algo == algo) & (d.tag == tag) & (d.policy == pol)][metric]
                means.append(g.mean() if len(g) else np.nan)
                cis.append(ci95(g) if len(g) > 1 else 0)
            ax.bar(x + (j - 0.5) * width, means, width, yerr=np.nan_to_num(cis), color=color,
                   alpha=0.55 if pol == "mlp" else 1.0, hatch=hatch, edgecolor="white", linewidth=2,
                   error_kw=dict(ecolor=MUTED, lw=1), label="MLP" if pol == "mlp" else "Chebyshev")
            ax.set_xticks(x, ABLATION_NAMES, fontsize=8)
            ax.set_title(f"{env}: {title}")
            ax.grid(axis="x", visible=False)
    axes[1].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8)
    fig.text(0.01, -0.04, "each column removes one TD3 component (DDPG = all removed); "
             "mean ± 95% CI over seeds", color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"ablation_td3_{env}.png"), bbox_inches="tight")
    plt.close(fig)


LADDER = [("invpend", "InvertedPendulum\n4-D, balance"), ("wheeled", "wheeled pendulum\n4-D, balance+contact"),
          ("rolabola", "rola-bola\n8-D, balance+contacts"), ("invdpend", "InvertedDoublePend.\n9-D, balance"),
          ("hopper", "Hopper\n11-D, locomotion")]


def plot_ladder(df, out, algo="sac"):
    """Dimension ladder: Chebyshev vs MLP (same algorithm) across tasks of growing dimension."""
    d = df[(df.algo == algo) & (df.tag == "") & (df.family == "chebyshev")]
    d = d.sort_values("step").groupby("run").tail(1)
    if "final_return" not in d:
        return
    rows = []
    for env, name in LADDER:
        m = d[(d.env == env) & (d.policy == "mlp")]
        c = d[(d.env == env) & (d.policy == "cheb")]
        if len(m) and len(c):
            base = m.final_return.mean()
            rows.append(dict(env=env, name=name, ratio=c.final_return.mean() / base,
                             ratio_ci=ci95(c.final_return / base) if len(c) > 1 else 0,
                             mlp_ratio_ci=ci95(m.final_return / base) if len(m) > 1 else 0,
                             smooth=c.final_smoothness.mean() / max(m.final_smoothness.mean(), 1e-9),
                             params_c=int(c.actor_params.iloc[0]), params_m=int(m.actor_params.iloc[0])))
    if len(rows) < 2:
        return
    r = pd.DataFrame(rows)
    x = np.arange(len(r))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.axhline(1.0, color=MUTED, lw=1.2, ls="--")
    ax.errorbar(x, r.ratio, yerr=r.ratio_ci.fillna(0), marker="s", ms=8, color=ALGO_COLORS[algo],
                capsize=4, lw=2, label="Chebyshev")
    ax.fill_between(x, 1 - r.mlp_ratio_ci.fillna(0), 1 + r.mlp_ratio_ci.fillna(0), color=GRID,
                    alpha=0.8, linewidth=0, label="MLP ± 95% CI")
    ax.set_xticks(x, r.name, fontsize=8)
    ax.set_ylabel(f"final return / MLP return ({algo.upper()})")
    ax.set_title("performance relative to the MLP actor")
    ax.legend(fontsize=8)
    for xi, (pc, pm) in enumerate(zip(r.params_c, r.params_m)):
        ax.annotate(f"{pc} vs {pm//1000}k params", (xi, r.ratio.iloc[xi]), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=7, color=MUTED)
    ax = axes[1]
    ax.bar(x, r.smooth, color=ALGO_COLORS[algo], hatch="//", edgecolor="white", linewidth=2, width=0.6)
    ax.axhline(1.0, color=MUTED, lw=1.2, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(x, r.name, fontsize=8)
    ax.set_ylabel("mean |Δu|, Chebyshev / MLP")
    ax.set_title("control smoothness (< 1: Chebyshev smoother)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"ladder_{algo}.png"), bbox_inches="tight")
    plt.close(fig)
    r.to_csv(os.path.join(out, f"ladder_{algo}.csv"), index=False)


def plot_families(df, env, out, algo="sac"):
    """Basis ablation: is it Chebyshev, or any polynomial basis?"""
    d = df[(df.env == env) & (df.algo == algo)].sort_values("step").groupby("run").tail(1)
    fam = d[d.tag.str.startswith("fam")]
    if fam.empty or "final_return" not in d:
        return
    groups = [("MLP", d[(d.policy == "mlp") & (d.tag == "")])]
    for f in ["chebyshev", "legendre", "monomial", "cosine"]:
        g = d[(d.policy == "cheb") & (d.family == f) & ((d.tag == "") | d.tag.str.startswith("fam"))]
        if f == "chebyshev":
            g = g[g.tag == ""]
        groups.append((f, g))
    groups = [(n, g) for n, g in groups if len(g)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    x = np.arange(len(groups))
    for ax, metric, title in [(axes[0], "final_return", "final return"),
                              (axes[1], "final_success", "success rate"),
                              (axes[2], "final_smoothness", "mean |Δu| (lower = smoother)")]:
        means = [g[metric].mean() for _, g in groups]
        cis = [ci95(g[metric]) if len(g) > 1 else 0 for _, g in groups]
        colors = [ALGO_COLORS[algo] if n != "MLP" else "#9db9e0" for n, _ in groups]
        bars = ax.bar(x, means, yerr=np.nan_to_num(cis), color=colors, edgecolor="white", linewidth=2,
                      error_kw=dict(ecolor=MUTED, lw=1), width=0.6)
        for b, (n, _) in zip(bars, groups):
            if n != "MLP":
                b.set_hatch("//")
        ax.set_xticks(x, [n for n, _ in groups], fontsize=8)
        ax.set_title(f"{env}: {title}")
        ax.grid(axis="x", visible=False)
    axes[1].set_ylim(0, 1.05)
    fig.text(0.01, -0.03, f"{algo.upper()}, degree 4 tensor basis; same polynomial space for chebyshev/legendre/"
             "monomial, different conditioning; mean ± 95% CI over seeds", color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"families_{env}.png"), bbox_inches="tight")
    plt.close(fig)


def plot_prune(results, out):
    """Return kept (relative to the full policy) vs number of Chebyshev terms kept."""
    f = os.path.join(results, "analysis", "prune.csv")
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    if "policy" in d:
        d = d[d.policy == "cheb"]
    d = d.dropna(subset=["k"])
    groups = list(d.groupby(["env", "algo"]))
    if not groups:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    for (env, algo), g in groups:
        agg = g.groupby("k")[["ret_rel", "success"]].mean().reset_index()
        ls = {"wheeled": "-", "rolabola": "--"}.get(env, ":")
        for ax, col in zip(axes, ["ret_rel", "success"]):
            ax.plot(agg.k, agg[col], ls, marker="o", ms=5, color=ALGO_COLORS.get(algo, MUTED),
                    label=f"{env} / {algo.upper()}")
    for ax, t in zip(axes, ["return kept (pruned / full)", "success rate"]):
        ax.set_xscale("log")
        ax.set_xlabel("number of Chebyshev terms kept (largest |w|)")
        ax.set_title(t)
        ax.axhline(0.95 if "return" in t else 1.0, color=MUTED, lw=1, ls="--")
    axes[0].set_ylim(-0.1, 1.15)
    axes[1].set_ylim(-0.03, 1.05)
    axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "prune.png"), bbox_inches="tight")
    plt.close(fig)


def plot_certify(results, out):
    """Empirical ROA (MuJoCo grid) with the SOS-certified region overlaid (wheeled, x = x_dot = 0)."""
    f = os.path.join(results, "analysis", "certify.json")
    if not os.path.exists(f):
        return
    cert = json.load(open(f))
    ctrls = cert["controllers"]
    S = np.array([1.0, 5.0, 2.0, 3.0])
    # panels: LQR + seed 0 of every method
    show = [c for c in ctrls if c["name"].startswith("LQR") or c.get("seed") == 0]
    if not show:
        return
    cols = min(4, len(show))
    rows = int(np.ceil(len(show) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.1 * rows), squeeze=False)
    for ax, c in zip(axes.flat, show):
        run = "lqr" if c["name"].startswith("LQR") else c["name"]
        eq = c.get("equilibrium", {})
        npz = os.path.join(results, "analysis", f"roa_wheeled_{run}.npz")
        if os.path.exists(npz):
            z = np.load(npz, allow_pickle=True)
            A, B = z["a"], z["b"]
            ax.imshow(z["success"], origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=1.4,
                      extent=[A[0], A[-1], B[0], B[-1]])
        if c.get("certified"):
            # slice of the certified ellipsoid {(o - o*)^T P (o - o*) <= c} at x = x_dot = 0,
            # i.e. at the initial conditions used by the empirical ROA grid
            P = np.array(c["P"])
            names = c["state"]
            th_g = np.linspace(-0.9, 0.9, 241)
            td_g = np.linspace(-4.0, 4.0, 241)
            TH, TD = np.meshgrid(th_g, td_g)
            # slice through the equilibrium in (x, x_dot); for LQR this is x = x_dot = 0
            vals = {"theta": TH / S[0], "theta_dot": TD / S[1],
                    "x": np.full_like(TH, eq.get("x", 0.0) / S[2]),
                    "x_dot": np.full_like(TH, eq.get("x_dot", 0.0) / S[3])}
            idx = {"theta": 0, "theta_dot": 1, "x": 2, "x_dot": 3}
            Y = np.stack([vals[nm] - eq.get(nm, 0.0) / S[idx[nm]] for nm in names], -1)
            Vg = np.einsum("...i,ij,...j->...", Y, P, Y)
            if (Vg <= c["c"]).any():
                ax.contour(TH, TD, Vg, levels=[c["c"]], colors=[ALGO_COLORS["td3"]], linewidths=2.2)
            txt = f"certified |θ| ≤ {c['theta_max_deg']:.1f}°"
            if abs(eq.get("x", 0.0)) > 1e-3:
                txt += f" (slice at x* = {eq['x']:.2f} m)"
            if c.get("validation"):
                txt += "\nMuJoCo check: " + ", ".join(f"{100 * v:.0f}%" for v in c["validation"].values())
        else:
            txt = "not certifiable:\n" + ("unstable mode, Re λ = %+.3f" % c["max_re_eig"]
                                         if "max_re_eig" in c else c.get("reason", ""))
        ax.set_title(f"{run}\n{txt}", fontsize=7)
        ax.set_xlabel("θ0 [rad]", fontsize=8)
        ax.set_ylabel("θ̇0 [rad/s]", fontsize=8)
        ax.grid(False)
    for ax in list(axes.flat)[len(show):]:
        ax.axis("off")
    fig.suptitle("wheeled pendulum: empirical ROA (blue) and SOS-certified region (orange)", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "certify_wheeled.png"), bbox_inches="tight")
    plt.close(fig)
    # summary table
    rows_ = []
    for c in ctrls:
        rows_.append(dict(controller="LQR" if c["name"].startswith("LQR") else
                          f"{c.get('algo', '').upper()}/{c.get('policy', '')}" + (f" [{c['tag']}]" if c.get("tag") else ""),
                          seed=c.get("seed"), certified=c.get("certified", False),
                          theta_max_deg=c.get("theta_max_deg"), max_re_eig=c.get("max_re_eig"),
                          law=c.get("law")))
    t = pd.DataFrame(rows_)
    t.to_csv(os.path.join(out, "certify_wheeled.csv"), index=False)
    g = t.groupby("controller").agg(n=("certified", "size"), certified_frac=("certified", "mean"),
                                    theta_max_deg=("theta_max_deg", "mean"),
                                    max_re_eig=("max_re_eig", "mean")).reset_index()
    with open(os.path.join(out, "certify_wheeled.md"), "w") as fh:
        fh.write(g.round(4).to_markdown(index=False))


def _as_complex(v):
    """eigenvalues are stored as {"re": [...], "im": [...]} or as a real list."""
    if isinstance(v, dict):
        return np.array(v["re"]) + 1j * np.array(v["im"])
    return np.asarray(v, dtype=float).astype(complex)


def plot_eigs(results, env, out):
    files = sorted(glob.glob(os.path.join(results, "analysis", f"linear_{env}_*_s0.json")))
    lqr = os.path.join(results, "analysis", f"linear_{env}_lqr.json")
    if not files:
        return
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color=GRID, lw=1.2)
    for f in files:
        z = json.load(open(f))
        name = os.path.basename(f)[7:-5].replace(env + "_", "")
        if name.count("_") > 2:   # skip tagged sweep runs
            continue
        algo = name.split("_")[0]
        e = _as_complex(z["eig"])
        mk = "s" if "cheb" in name else "o"
        ax.scatter(e.real, e.imag, s=40, marker=mk, color=ALGO_COLORS.get(algo, MUTED),
                   edgecolor="white", linewidth=1.5, label=f"{name} (ρ={z['rho']:.3f})", zorder=3)
    if os.path.exists(lqr):
        z = json.load(open(lqr))
        e = _as_complex(z["eig"])
        ax.scatter(e.real, e.imag, s=60, marker="x", color=LQR_COLOR, label=f"LQR (ρ={z['rho']:.3f})",
                   zorder=4)
    ax.set(xlabel="Re λ", ylabel="Im λ", title=f"{env}: closed-loop eigenvalues of A + B·Dπ·C",
           aspect="equal")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(os.path.join(out, f"eig_{env}.png"), bbox_inches="tight")
    plt.close(fig)


def plot_sweeps(df, env, out):
    d = df[df.env == env].sort_values("step").groupby("run").tail(1)
    d = d[(d.tag != "") & ~d.tag.str.startswith("abl") & ~d.tag.str.startswith("fam")]
    if d.empty or "final_return" not in d:
        return
    for tag_root, g in d.groupby(d.tag.str.split("-").str[0]):
        x_key = "degree" if g.degree.nunique() > 1 else "tag"
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for (algo, pol), gg in g.groupby(["algo", "policy"]):
            agg = gg.groupby(x_key).final_return.agg(["mean", ci95]).reset_index()
            xs = agg[x_key].astype(str) if x_key == "tag" else agg[x_key]
            ax.errorbar(xs, agg["mean"], yerr=agg["ci95"].fillna(0), marker="o", ms=7,
                        ls=POLICY_STYLE.get(pol, "-"), color=ALGO_COLORS.get(algo, MUTED),
                        capsize=3, label=f"{algo.upper()}/{pol}")
        ax.set(xlabel=x_key, ylabel="final return", title=f"{env}: sweep '{tag_root}'")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"sweep_{tag_root}_{env}.png"), bbox_inches="tight")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    a = p.parse_args()
    out = os.path.join(a.results, "figures")
    os.makedirs(out, exist_ok=True)
    df = load_logs(a.results)
    for env in sorted(df.env.unique()):
        t = final_table(df, env, out)
        if t is not None:
            print(f"\n== {env} ==\n{t.round(3).to_string(index=False)}")
        for fn, args in [(plot_curves, (df, env, out)), (plot_roa, (a.results, env, out)),
                         (plot_roa_area, (a.results, env, out)), (plot_eigs, (a.results, env, out)),
                         (plot_noise, (a.results, env, out)), (plot_ablation, (df, env, out)),
                         (plot_families, (df, env, out)),
                         (plot_sweeps, (df, env, out))]:
            try:
                fn(*args)
            except Exception as e:  # keep going, report
                print(f"[warn] {fn.__name__}({env}) failed: {e!r}")
    for fn, args in [(plot_ladder, (df, out, "sac")), (plot_ladder, (df, out, "td3")),
                     (plot_prune, (a.results, out)), (plot_certify, (a.results, out))]:
        try:
            fn(*args)
        except Exception as e:
            print(f"[warn] {fn.__name__} failed: {e!r}")
    print(f"\nfigures -> {out}")


if __name__ == "__main__":
    main()


def plot_certify_full(res_dir, fig_dir):
    """Full-policy certificates (certify_full.py) and the linear-certificate check."""
    import pandas as pd
    f = os.path.join(res_dir, "analysis", "certify_full.json")
    if not os.path.exists(f):
        return
    R = pd.DataFrame(json.load(open(f))["controllers"])
    R["theta"] = R.get("theta_max_deg", pd.Series(0.0, index=R.index)).fillna(0.0)
    R["group"] = R.apply(lambda r: f"{r.algo.upper()} {'Chebyshev d' + str(int(r.degree)) if r.policy == 'cheb' else 'MLP'}"
                         + (" posfix" if r.tag == "posfix" else " 2x22" if r.tag == "small" else ""), axis=1)
    rows = []
    for (g, k), d in R.groupby(["group", "k"]):
        cert = d[d.certified.astype(bool)]
        rows.append(dict(group=g, k=k, certified=f"{len(cert)}/{len(d)}",
                         median_theta_deg=float(cert.theta.median()) if len(cert) else 0.0,
                         max_theta_deg=float(cert.theta.max()) if len(cert) else 0.0,
                         validation=float(cert.validation_original_policy.mean()) if len(cert) else float("nan"),
                         failures="; ".join(sorted(set(d[~d.certified.astype(bool)].reason.dropna())))))
    T = pd.DataFrame(rows).sort_values(["group", "k"])
    T.to_csv(os.path.join(fig_dir, "certify_full_summary.csv"), index=False)
    lin = os.path.join(res_dir, "analysis", "linear_cert_check.json")
    with open(os.path.join(fig_dir, "certify_full_summary.md"), "w") as fh:
        fh.write("# Full-policy SOS certificates (wheeled pendulum)\n\n"
                 "k = order of the policy's Taylor part that enters the SOS program exactly "
                 "(the rest is bounded rigorously). theta = largest |pitch| in the certified ellipsoid "
                 "(slice x = x_dot = 0). validation = MuJoCo recovery of the *original* policy from 200 "
                 "boundary points.\n\n" + T.round(3).to_markdown(index=False) + "\n")
        if os.path.exists(lin):
            L = pd.DataFrame(json.load(open(lin)))
            fh.write("\n## Do the linearisation-based certificates hold for the full policy?\n\n"
                     + L[["name", "theta_linear_deg", "violation_fraction", "theta_no_violation_deg"]].round(3).to_markdown(index=False) + "\n")
    fig, ax = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw=dict(width_ratios=[2.2, 1]))
    order = sorted(R.group.unique(), key=lambda g: (("MLP" in g), ("TD3" in g), g))
    for xi, g in enumerate(order):
        for k, mk, off in ((1, "o", -0.12), (2, "s", 0.12)):
            d = R[(R.group == g) & (R.k == k)]
            if d.empty:
                continue
            ok = d[d.certified.astype(bool)]
            ax[0].scatter(np.full(len(ok), xi + off), np.maximum(ok.theta, 1e-3), marker=mk,
                          color="#2b6cb0" if "Cheb" in g else "#c05621", alpha=0.8,
                          label=f"k = {k}" if xi == 0 else None)
            ax[0].annotate(f"{len(ok)}/{len(d)}", (xi + off, 1.4e-3), ha="center", fontsize=7)
    ax[0].axhline(15.0, color="k", ls="--", lw=1)
    ax[0].annotate("LQR (linear law, exact)", (len(order) - 1, 15.0), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=8)
    ax[0].set_yscale("log"); ax[0].set_ylim(1e-3, 40)
    ax[0].set_xticks(range(len(order))); ax[0].set_xticklabels(order, rotation=30, ha="right", fontsize=8)
    ax[0].set_ylabel("certified |pitch| (deg), log scale")
    ax[0].set_title("Rigorous certificates for the full learned policy\n(blue: Chebyshev, orange: MLP; n/N = certified seeds)")
    ax[0].legend(fontsize=8, loc="upper left")
    if os.path.exists(lin):
        L = pd.DataFrame(json.load(open(lin))).sort_values("theta_linear_deg")
        y = np.arange(len(L))
        ax[1].barh(y, L.theta_linear_deg, color="#cbd5e0", label="claimed by linearised certificate")
        ax[1].barh(y, L.theta_no_violation_deg, color="#c53030", label="V decreases for the full policy (sampled)")
        ax[1].set_yticks(y); ax[1].set_yticklabels(L.name, fontsize=7); ax[1].set_xlabel("|pitch| (deg)")
        ax[1].set_title("Linearised certificates overclaim"); ax[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "certify_full.png"), dpi=150)
    plt.close(fig)
