"""Lecture 9, 'Flow-GRPO: GRPO for image generators': how Flow-GRPO adds noise to the flow's path.

Lecture 8's 1-D picture: two clean images at -1 and +1, x_t = (1 - t) x0 + t eps (t = 1 noise, t = 0 data), and the
exact velocity v(x, t) = (x - tanh((1 - t) x / t^2)) / t (lecture 8, 'Vector field'). The score of p_t follows from
it: grad log p_t(x) = -(x + (1 - t) v) / t. Flow-GRPO's SDE (Liu et al., NeurIPS 2025, Eq. 8), run from t = 1 to 0:
    dx = [v + sigma_t^2 / (2t) (x + (1 - t) v)] dt + sigma_t dw,    sigma_t = a sqrt(t / (1 - t)),  a = 0.7,
with T = 10 steps, as the paper trains. One Euler-Maruyama step from t to t - dt has three parts:
    x' = x - dt v                          the flow step (lecture 8's ODE)
       + (sigma_t^2 dt / 2) grad log p_t   the score pull, toward where p_t is dense
       + sigma_t sqrt(dt) z                the random kick, z ~ N(0, 1)
so x' ~ N(mean, sigma_t^2 dt): a Gaussian, with a log-prob. Kick + pull is a Langevin step (lecture 8), which leaves
p_t unchanged; the flow step then carries p_t to p_(t - dt), as the ODE does. sigma_t is infinite at t = 1, so it is
evaluated at t = 1 - dt there.

Prints: from one noise eps, where the ODE ends and where the SDE ends (10,000 draws); the marginals check (SDE samples
from random noise vs the exact p_t, at t = 0.8, 0.5, 0.2: mean |x| and std); the three parts of the zoomed step.
Saves figures/flow_grpo_sde_path.png (the slide's: no text, fixed axes, see FIG and AXES) and
data/flow_grpo_sde_path.json.

Run: ../../.venv/bin/python flow_grpo_sde_path.py    (a few seconds)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, ConnectionPatch
import numpy as np

HERE = Path(__file__).parent
A, T, EPS = 0.7, 10, 0.2                  # noise level a, SDE steps (the paper's training sampler), the one noise
VIOLET, GREY, BLUE, GREEN, INK, MID = "#7C3AED", "#D1D5DB", "#2E6DA4", "#16A34A", "#1F2937", "#6B7280"  # lecture 8
ROAD = "#C4B5FD"                          # the ODE path, a light violet band under the SDE paths


def velocity(x, t):
    return (x - np.tanh((1 - t) * x / t ** 2)) / t


def score(x, t):
    return -(x + (1 - t) * velocity(x, t)) / t


def sigma(t, dt):
    t = min(t, 1 - dt)
    return A * np.sqrt(t / (1 - t))


def sde_step(x, t, dt, z):
    """One Flow-GRPO step from t to t - dt: the flow step, the score pull, the kick, and the next point."""
    s = sigma(t, dt)
    flow, pull, kick = -dt * velocity(x, t), 0.5 * s ** 2 * dt * score(x, t), s * np.sqrt(dt) * z
    return flow, pull, kick, x + flow + pull + kick


def sde_paths(x0, rng, steps=T):
    dt, xs = 1 / steps, [np.asarray(x0, float)]
    for k in range(steps):
        xs.append(sde_step(xs[-1], 1 - k * dt, dt, rng.standard_normal(np.shape(x0)))[3])
    return np.stack(xs, -1)                    # (..., steps + 1), times 1, 1 - dt, ..., 0


def ode_path(x0, steps=400):
    dt, xs = 1 / steps, [np.asarray(x0, float)]
    for k in range(steps):
        xs.append(xs[-1] - dt * velocity(xs[-1], 1 - k * dt))
    return np.stack(xs, -1)


def exact_pt(t, n, rng):
    return (1 - t) * rng.choice([-1.0, 1.0], n) + t * rng.standard_normal(n)


# ---------------------------------------------------------------- the slide's figure
FIG = (7.62, 3.76)                                 # inches; the main panel has lecture 8's scale: 1.32 in per unit of
AXES = [0.0, 0.0, 4.22 / 7.62, 1.0]                # x, 3.19 in per unit of t ('Vector field'). [left, bottom, width,
ZOOM = [4.67 / 7.62, 0.15, 2.95 / 7.62, 0.757]     # height] in figure fractions; ZOOM is the enlarged step
XLIM, TLIM = (-1.6, 1.6), (-0.1, 1.08)
FLOW_LINES = (-1.45, -1.0, -0.6, -0.2, 0.6, 1.0, 1.45)   # grey: the flow from other noise points (lecture 8)


def staircase(ax, steps, color_flow, color_kick, lw=1.6):
    """One SDE path, step by step: the flow step (slanted) then pull + kick (horizontal), a dot at every x_t."""
    for (x, t, flow, pull, kick, nx) in steps:
        ax.plot([x, x + flow], [t, t - 1 / T], c=color_flow, lw=lw * 0.8, solid_capstyle="round", zorder=4)
        ax.plot([x + flow, nx], [t - 1 / T, t - 1 / T], c=color_kick, lw=lw, solid_capstyle="round", zorder=4)
        ax.scatter([nx], [t - 1 / T], s=9, c=color_kick, zorder=5)


def figure(steps_by_path, zoom, path):
    """Main: the flow (grey), the ODE path from eps (violet), SDE paths from eps as staircases (violet flow steps,
    blue kicks). Zoom: one step: the flow step (violet), the score pull (green), the kick's Gaussian and draw (blue)."""
    fig = plt.figure(figsize=FIG)
    ax = fig.add_axes(AXES)
    ax.set(xlim=XLIM, ylim=TLIM, xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.plot([-1.6, XLIM[1]], [0, 0], c=MID, lw=1.0, zorder=0)       # t = 0; the slide puts "t = 0" left of it
    tt = np.linspace(1, 0, 401)
    for x0 in FLOW_LINES:
        ax.plot(ode_path(x0), tt, c=GREY, lw=1.1, zorder=1)
    ax.plot(ode_path(EPS), tt, c=ROAD, lw=6.5, solid_capstyle="round", zorder=2)
    for steps in steps_by_path:
        staircase(ax, steps, VIOLET, BLUE)
    ax.scatter([EPS], [1], s=70, c=BLUE, zorder=6)
    w = 0.16 * (XLIM[1] - XLIM[0]) / (FIG[0] * AXES[2])           # a 0.16-inch square in data units
    h = 0.16 * (TLIM[1] - TLIM[0]) / (FIG[1] * AXES[3])
    for x, face in ((-1, "black"), (1, "white")):                 # the two clean images, as on lecture 8's slides
        ax.add_patch(Rectangle((x - w / 2, -h / 2), w, h, fc=face, ec="black", lw=1.0, zorder=7))
    # the enlarged step
    x, t0, flow, pull, kick, nx = zoom
    dt, s = 1 / T, sigma(t0, 1 / T) * np.sqrt(1 / T)
    mean = x + flow + pull
    lo = min(x, x + flow, mean - 2.3 * s, nx) - 0.02
    hi = max(x, x + flow, mean + 2.3 * s, nx) + 0.02
    top, bot = t0 + 0.03, t0 - dt - 0.035
    ax.add_patch(Rectangle((lo, bot), hi - lo, top - bot, fill=False, ec=MID, lw=0.8, zorder=8))
    z = fig.add_axes(ZOOM)
    z.set(xlim=(lo, hi), ylim=(bot, top), xticks=[], yticks=[])
    for sp in z.spines.values():
        sp.set_color(MID); sp.set_linewidth(0.8)
    for yy in (top, bot):
        fig.add_artist(ConnectionPatch(xyA=(hi, yy), coordsA=ax.transData, xyB=(lo, yy), coordsB=z.transData,
                                       color=MID, lw=0.6, alpha=0.6, ls=(0, (4, 3))))
    z.axhline(t0, c=GREY, lw=0.8); z.axhline(t0 - dt, c=GREY, lw=0.8)
    g = np.linspace(lo, hi, 400)
    bell = t0 - dt + 0.62 * dt * np.exp(-0.5 * ((g - mean) / s) ** 2)
    z.fill_between(g, t0 - dt, bell, color=BLUE, alpha=0.15, lw=0)
    z.plot(g, bell, c=BLUE, lw=1.3)
    arrow = dict(arrowstyle="-|>", mutation_scale=11, shrinkA=0, shrinkB=0)
    z.add_patch(FancyArrowPatch((x, t0), (x + flow, t0 - dt), lw=2.2, color=VIOLET, zorder=4, **arrow))
    up = 0.004                                                     # the pull runs just above the line, the kick on it
    z.add_patch(FancyArrowPatch((x + flow, t0 - dt + up), (mean, t0 - dt + up), lw=2.4, color=GREEN, zorder=5, **arrow))
    z.add_patch(FancyArrowPatch((mean, t0 - dt), (nx, t0 - dt), lw=2.2, color=BLUE, zorder=5, shrinkB=4,
                                **{k: v for k, v in arrow.items() if k != "shrinkB"}))
    z.plot([mean, mean], [t0 - dt, t0 - dt + 0.62 * dt], c=BLUE, lw=0.8, ls=(0, (2, 2)), zorder=3)
    z.scatter([x], [t0], s=45, c=BLUE, zorder=6)
    z.scatter([nx], [t0 - dt], s=45, c=BLUE, zorder=6, edgecolors="white", linewidths=0.8)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=250)
    plt.close(fig)
    return {"zoom_x": [float(lo), float(hi)], "zoom_t": [float(bot), float(top)], "mean": float(mean),
            "flow_end": float(x + flow), "bell_top": float(t0 - dt + 0.62 * dt)}


if __name__ == "__main__":
    dt = 1 / T
    out = {"a": A, "T": T, "eps": EPS}
    # from one noise: the ODE's end and the SDE's ends
    x_ode = ode_path(EPS)[-1]
    ends = sde_paths(np.full(10000, EPS), np.random.default_rng(1))[:, -1]
    share_plus = float((ends > 0).mean())
    print(f"from eps = {EPS}: the ODE ends at {x_ode:+.3f}; the SDE ends on the +1 side in {share_plus:.2f} of 10,000 "
          f"draws, on the -1 side in {1 - share_plus:.2f}")
    out["one_noise"] = {"ode_end": float(x_ode), "sde_share_plus": share_plus}
    # the marginals: SDE from random noise vs the exact p_t
    xs = sde_paths(np.random.default_rng(2).standard_normal(200000), np.random.default_rng(3))
    out["marginals"] = {}
    for t in (0.8, 0.5, 0.2):
        k = round((1 - t) * T)
        ex = exact_pt(t, 200000, np.random.default_rng(4))
        a, b = xs[:, k], ex
        print(f"t = {t}: SDE mean |x| {np.abs(a).mean():.3f}, std {a.std():.3f}  |  exact p_t mean |x| "
              f"{np.abs(b).mean():.3f}, std {b.std():.3f}")
        out["marginals"][str(t)] = {"sde_mean_abs": float(np.abs(a).mean()), "sde_std": float(a.std()),
                                    "exact_mean_abs": float(np.abs(b).mean()), "exact_std": float(b.std())}
    # the drawn SDE paths: the first two draws of seed 0, as they come (one ends at +1, one at -1)
    rng = np.random.default_rng(0)
    steps_by_path = []
    for d in range(2):
        z, x, steps = rng.standard_normal(T), EPS, []
        for k in range(T):
            t = 1 - k * dt
            f, p, kk, nx = sde_step(x, t, dt, z[k])
            steps.append((x, t, f, p, kk, nx)); x = nx
        steps_by_path.append(steps)
        print(f"drawn SDE path {d}: ends at {x:+.2f}; x at t = 1, 0.9, ..., 0: "
              f"{[round(float(st[0]), 2) for st in steps] + [round(float(x), 2)]}")
    out["drawn_ends"] = [float(st[-1][5]) for st in steps_by_path]
    # the enlarged step: t = 0.2 -> 0.1 on the path that ends at -1 (flow step, pull and kick all visible there)
    j = next(i for i, st in enumerate(steps_by_path) if st[-1][5] < 0)
    zoom = steps_by_path[j][round(0.8 * T)]
    x, t0, f, p, kk, nx = zoom
    s = sigma(t0, dt) * np.sqrt(dt)
    print(f"enlarged step (path {j}, t {t0:.1f} -> {t0 - dt:.1f}): x {x:+.3f}; flow step {f:+.3f}, score pull {p:+.3f}, "
          f"kick {kk:+.3f} (a draw from N(0, {s:.3f}^2)); next x {nx:+.3f}")
    out["zoom"] = {"path": j, "t": [float(t0), float(t0 - dt)], **{k: float(v) for k, v in
                   dict(x=x, flow=f, pull=p, kick=kk, kick_std=s, next=nx).items()}}
    out["figure"] = figure(steps_by_path, zoom, HERE / "figures" / "flow_grpo_sde_path.png")
    out["figure"].update({"inches": FIG, "axes": AXES, "zoom_axes": ZOOM, "xlim": XLIM, "tlim": TLIM})
    # the marginals with 100 steps: the 10-step gap is discretization
    xs = sde_paths(np.random.default_rng(2).standard_normal(200000), np.random.default_rng(3), steps=100)
    for t in (0.8, 0.5, 0.2):
        print(f"100 steps, t = {t}: SDE std {xs[:, round((1 - t) * 100)].std():.3f} "
              f"(exact {exact_pt(t, 200000, np.random.default_rng(4)).std():.3f})")
        out["marginals"][str(t)]["sde_std_100_steps"] = float(xs[:, round((1 - t) * 100)].std())
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "flow_grpo_sde_path.json").write_text(json.dumps(out, indent=1))
    print("saved figures/flow_grpo_sde_path.png and data/flow_grpo_sde_path.json")
