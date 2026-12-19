"""Lecture 9, 'Flow-GRPO': GRPO on a flow-matching model, on the 2-D toy of tutorial 9 (tutorial 11, section 9).

Data: 8 Gaussians on a circle of radius 2 (std 0.15); the label (the "prompt") says which mode to draw. The flow model
is trained by flow matching on the straight path x_t = t x1 + (1 - t) x0 (t = 0 noise, t = 1 data) with half of the
labels replaced by random ones, so it lands in the prompted mode with probability 0.5 + 0.5/8 ~ 0.56.

Flow-GRPO (Liu et al., 2025, arXiv 2505.05470) samples with an SDE that has the ODE's marginals:
    dx = [v - sigma_t^2 / (2 (1 - t)) (x - t v)] dt + sigma_t dW,    sigma_t = a sqrt((1 - t) / t),  a = 0.7,
the paper's Eq. 8 with time reversed (the paper runs from t = 1, noise, to t = 0). One Euler-Maruyama step is a
Gaussian, so a 10-step sample has 10 log-probs, used like the token log-probs of one answer in GRPO's loss.
Reward: 1 if the sample's nearest mode is the prompted one. 100 updates of 8 prompts x G = 8 samples, beta = 0.04.

Prints: prompt-following and on-mode before and after, the spread inside the prompted mode; with --beta 0, the run
without the KL term (on-mode falls below its value before RL: samples leave the data but stay in the prompted
mode's region, which the verifier still rewards).
Saves: figures/flow_grpo_toy.png, figures/flow_grpo_toy_clean.png (the slide's: no text, fixed axes) and
data/flow_grpo_toy.json.

Run: ../../.venv/bin/python flow_grpo_toy.py [--beta 0.04]    (about 15 s on a laptop CPU)
"""
import argparse
import copy
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).parent
CENTERS = 2.0 * torch.stack([torch.cos(torch.arange(8) * 2 * math.pi / 8), torch.sin(torch.arange(8) * 2 * math.pi / 8)], 1)


def seed_all(s):
    torch.manual_seed(s); np.random.seed(s)


def eight_gaussians(n, std=0.15):
    y = torch.randint(0, 8, (n,))
    return CENTERS[y] + std * torch.randn(n, 2), y


def on_mode(x, std=0.15):                       # share of samples within 3 std of some mode center
    return (torch.cdist(x, CENTERS).min(1).values < 3 * std).float().mean().item()


def nearest_mode(x):
    return torch.cdist(x, CENTERS).argmin(1)


def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], -1)


class ToyNet(nn.Module):                         # velocity MLP with a label embedding
    def __init__(self, width=256, tdim=64, n_classes=8):
        super().__init__()
        self.tdim, self.cls = tdim, nn.Embedding(n_classes, tdim)
        self.net = nn.Sequential(nn.Linear(2 + tdim, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, x, t, y):
        return self.net(torch.cat([x, timestep_embedding(1000 * t, self.tdim) + self.cls(y)], 1))


def train_flow(steps=3000):
    seed_all(0)
    flow = ToyNet()
    opt = torch.optim.Adam(flow.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x1, y = eight_gaussians(512)
        y = torch.where(torch.rand(512) < 0.5, torch.randint(0, 8, (512,)), y)
        x0, t = torch.randn_like(x1), torch.rand(512)
        loss = F.mse_loss(flow(t[:, None] * x1 + (1 - t[:, None]) * x0, t, y), x1 - x0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return flow


@torch.no_grad()
def ode_sample(m, y, n_steps=50, x=None, traj=False):
    x = torch.randn(len(y), 2) if x is None else x
    xs = [x]
    for i in range(n_steps):
        x = x + m(x, torch.full((len(y),), i / n_steps), y) / n_steps
        xs.append(x)
    return torch.stack(xs, 1) if traj else x


def sde_step(m, x, t, dt, y, a=0.7):
    v = m(x, torch.full((len(x),), t), y)
    sigma = a * math.sqrt((1 - t) / max(t, dt))
    return x + (v - sigma ** 2 / (2 * (1 - t)) * (x - t * v)) * dt, sigma * math.sqrt(dt)


def gauss_logprob(x, mean, std):
    return -((x - mean) ** 2).sum(-1) / (2 * std ** 2) - 2 * math.log(std) - math.log(2 * math.pi)


@torch.no_grad()
def sde_sample(m, y, T=10, x=None):
    x = torch.randn(len(y), 2) if x is None else x
    traj = [x]
    for i in range(T):
        mean, std = sde_step(m, x, i / T, 1 / T, y)
        x = mean + std * torch.randn_like(x)
        traj.append(x)
    return x, torch.stack(traj, 1)


def step_logprobs(m, traj, y):
    T = traj.shape[1] - 1
    return torch.stack([gauss_logprob(traj[:, i + 1], *sde_step(m, traj[:, i], i / T, 1 / T, y)) for i in range(T)], 1)


def group_advantages(r, G, eps=1e-4):
    r = r.view(-1, G)
    return ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + eps)).view(-1)


def grpo_loss(lp, old_lp, ref_lp, adv, eps=0.2, beta=0.04):
    ratio = torch.exp(lp - old_lp)
    surrogate = torch.min(ratio * adv[:, None], torch.clamp(ratio, 1 - eps, 1 + eps) * adv[:, None])
    delta = ref_lp - lp
    k3 = torch.exp(delta) - delta - 1                       # the k3 estimate of KL(pi_theta || pi_ref) per step
    return (-(surrogate - beta * k3)).mean(1).mean()


def follows(m, n=256, seed=7):
    y = torch.arange(8).repeat_interleave(n)
    x = ode_sample(m, y, x=torch.randn(len(y), 2, generator=torch.Generator().manual_seed(seed)))
    return (nearest_mode(x) == y).float().mean().item(), on_mode(x)


def spread(m, n=256, seed=7):                     # std of the samples around their prompted mode (data: 0.15)
    y = torch.arange(8).repeat_interleave(n)
    x = ode_sample(m, y, x=torch.randn(len(y), 2, generator=torch.Generator().manual_seed(seed)))
    ok = nearest_mode(x) == y
    return (x - CENTERS[y])[ok].std().item()


def flow_grpo(m, ref, steps=100, G=8, T=10, lr=3e-4, beta=0.04, seed=1):
    seed_all(seed)
    opt = torch.optim.Adam(m.parameters(), lr)
    log = []
    for step in range(steps):
        y = torch.arange(8).repeat_interleave(G)
        x, traj = sde_sample(m, y, T)
        r = (nearest_mode(x) == y).float()
        lp = step_logprobs(m, traj, y)
        with torch.no_grad():
            ref_lp = step_logprobs(ref, traj, y)
        loss = grpo_loss(lp, lp.detach(), ref_lp, group_advantages(r, G), beta=beta)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if (step + 1) % 25 == 0:
            f, o = follows(m)
            log.append({"step": step + 1, "batch_reward": r.mean().item(), "follows": f, "on_mode": o})
            print(f"step {step + 1:3d}  batch reward {r.mean():.2f}  ODE: follows its prompt {f:.2f}, on-mode {o:.2f}")
    return m, log


FIG_W, FIG_H, LIM = 10, 4.8, 3.1                  # inches; data limits +-LIM in both panels
AXES = [[0.02, 0.021, 0.46, 0.958], [0.52, 0.021, 0.46, 0.958]]   # [left, bottom, width, height], figure fractions


def figure(before, after, path, clean=False):
    """Left: 16 SDE samples (blue) and the ODE sample (black) from one noise, prompt 0; the star marks the prompted
    mode, and the SDE paths that land there (reward 1) are solid, the rest faded. Right: 400 ODE samples for
    prompt 0 before (grey) and after (orange) Flow-GRPO. clean=True: no titles or legend (the slide's own text), fixed
    axes AXES so that data (x, y) sits at figure fraction (l + w (x + LIM) / (2 LIM), b + h (y + LIM) / (2 LIM))."""
    blue, orange, grey = "#4472C4", "#ED7D31", "#C9C9C9"
    if clean:
        fig = plt.figure(figsize=(FIG_W, FIG_H))
        ax = [fig.add_axes(r) for r in AXES]
    else:
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    seed_all(3)
    data, _ = eight_gaussians(2000)
    z, y0 = torch.randn(1, 2).repeat(16, 1), torch.zeros(16, dtype=torch.long)
    _, tr = sde_sample(before, y0, T=10, x=z.clone())
    ode = ode_sample(before, y0[:1], x=z[:1].clone(), traj=True)[0]
    yb = torch.zeros(400, dtype=torch.long)
    xb, xa = ode_sample(before, yb), ode_sample(after, yb)
    for a in ax:
        a.scatter(*data.T, s=2, c=grey, zorder=0)
        a.set(xlim=(-LIM, LIM), ylim=(-LIM, LIM), xticks=[], yticks=[]); a.set_aspect("equal")
        for s in a.spines.values():
            s.set_visible(False)
    hit = (nearest_mode(tr[:, -1]) == 0).tolist()  # SDE samples that land in the prompted mode (reward 1): solid
    for k in range(16):
        ax[0].plot(*tr[k].T, c=blue, lw=1.2 if hit[k] else 0.6, alpha=0.7 if hit[k] else 0.18, zorder=2 if hit[k] else 1)
        ax[0].scatter(*tr[k, -1], s=40, c=blue, alpha=1 if hit[k] else 0.4, edgecolors="white", linewidths=0.8,
                      zorder=3)
    ax[0].plot(*ode[:-1].T, c="k", lw=2.2, zorder=4)
    ax[0].annotate("", xy=tuple(ode[-1].tolist()), xytext=tuple(ode[-4].tolist()),
                   arrowprops=dict(arrowstyle="-|>", color="k", lw=2.2, mutation_scale=18), zorder=4)
    ax[0].scatter(*z[0], s=70, c="k", marker="o", zorder=5)
    ax[1].scatter(*xb.T, s=7, c="#7F7F7F", label="before RL", zorder=1)
    ax[1].scatter(*xa.T, s=7, c=orange, label="after Flow-GRPO", zorder=2)
    for a in ax:                                       # the prompted mode, on top of the samples
        a.scatter(*CENTERS[0], marker="*", s=300, c="k", edgecolors="white", linewidths=1.2, zorder=6)
    if not clean:
        ax[0].set_title("one noise $x_0$:  ODE (black), SDE (blue)", fontsize=13)
        ax[1].legend(loc="lower left", fontsize=11, frameon=False, markerscale=2.5)
        ax[1].set_title("prompt: the mode marked ★", fontsize=13)
        plt.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches=None if clean else "tight")
    plt.close(fig)
    return (nearest_mode(xb) == 0).float().mean().item(), (nearest_mode(xa) == 0).float().mean().item(), sum(hit)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, default=0.04)
    args = ap.parse_args()
    torch.set_num_threads(2)
    before = train_flow()
    ref = copy.deepcopy(before).requires_grad_(False)
    f0, o0 = follows(before)
    print(f"before RL (ODE, 50 steps): follows its prompt {f0:.2f}, on-mode {o0:.2f}, spread {spread(before):.3f}")
    after, log = flow_grpo(copy.deepcopy(before), ref, beta=args.beta)
    f1, o1 = follows(after)
    print(f"after Flow-GRPO (beta {args.beta}): follows its prompt {f1:.2f}, on-mode {o1:.2f}, spread {spread(after):.3f}")
    out = {"beta": args.beta, "before": {"follows": f0, "on_mode": o0, "spread": spread(before)},
           "after": {"follows": f1, "on_mode": o1, "spread": spread(after)}, "log": log}
    if args.beta == 0.04:
        b, a, n_hit = figure(before, after, HERE / "figures" / "flow_grpo_toy.png")
        figure(before, after, HERE / "figures" / "flow_grpo_toy_clean.png", clean=True)
        out["figure_share_in_mode0"] = {"before": b, "after": a}
        out["figure_sde_hits"] = {"of": 16, "in_prompted_mode": n_hit}
        print(f"figure, left: {n_hit} of 16 SDE samples from one noise land in the prompted mode (solid paths)")
        out["clean_figure"] = {"inches": [FIG_W, FIG_H], "axes": AXES, "lim": LIM}
        print(f"figure: {b:.2f} -> {a:.2f} of 400 samples in the prompted mode; saved figures/flow_grpo_toy.png and "
              f"figures/flow_grpo_toy_clean.png (the slide's, no text)")
    (HERE / "data").mkdir(exist_ok=True)
    name = "flow_grpo_toy.json" if args.beta == 0.04 else f"flow_grpo_toy_beta{args.beta:g}.json"
    (HERE / "data" / name).write_text(json.dumps(out, indent=1))
