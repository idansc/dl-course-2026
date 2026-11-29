"""Lecture 7, 'Interpolating a GAN': walk in a straight line between latent codes of a pretrained StyleGAN3 and watch the
images change smoothly. Clip: GANInterpolation (renders/w08/clean), a loop through a few codes; strip: six images
along one line, for the slide.

    z_t = (1 - t) z_1 + t z_2,   x_t = G(z_t),   0 <= t <= 1

The generator is NVIDIA's StyleGAN3-R trained on AFHQv2 (cats, dogs and wild animals, 512 x 512; Karras et al., "Alias-Free
Generative Adversarial Networks", NeurIPS 2021). Its code and weights are not in this repo (NVIDIA Source Code License,
non-commercial use); get them once:

    git clone https://github.com/NVlabs/stylegan3 ~/Library/Caches/dl-course/stylegan3/code
    curl -L -o ~/Library/Caches/dl-course/stylegan3/stylegan3-r-afhqv2-512x512.pkl \
        https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/stylegan3-r-afhqv2-512x512.pkl

Run from this folder with the course venv (uses the Apple GPU if there is one, else the CPU; the CPU takes ~30 s per image):

    ../../.venv/bin/python gan_interpolation.py                  # the clip and the strip
    ../../.venv/bin/python gan_interpolation.py --sheet 0 32     # a contact sheet of seeds, to choose the codes

What to change: SEEDS (the codes the loop visits), STRIP (the two ends of the strip), PSI (truncation: 1.0 = plain samples,
more variety and more odd ones; 0.7 = the paper's figures), STEPS (frames per segment).
"""
import argparse
import os
import subprocess
import sys
import types

import numpy as np
import packaging.version
import torch
from PIL import Image, ImageDraw

CACHE = os.path.expanduser("~/Library/Caches/dl-course/stylegan3")
sys.path.insert(0, os.path.join(CACHE, "code"))
sys.modules.setdefault("pkg_resources", types.SimpleNamespace(parse_version=packaging.version.parse))  # stylegan3 imports it
import legacy  # noqa: E402  (NVlabs/stylegan3)

HERE = os.path.dirname(os.path.abspath(__file__))
CLEAN = os.path.join(HERE, "..", "renders", "w08", "clean")
FIGS = os.path.join(HERE, "figures")
SEEDS = [2, 22, 24, 6]          # the loop: a tabby cat -> a lion -> a husky -> a fox -> the cat (seeds 0-31 sheet)
STRIP = (2, 22)                 # the strip on the slide: the cat -> the lion, the loop's first segment
PSI, STEPS, FPS = 0.7, 36, 24   # truncation, frames per segment (1.5 s), frames per second


def load(device):
    with open(os.path.join(CACHE, "stylegan3-r-afhqv2-512x512.pkl"), "rb") as f:
        return legacy.load_network_pkl(f)["G_ema"].eval().to(device)


def code(G, seed):
    """z ~ N(0, I), the same for a seed on every machine."""
    return torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).float()


@torch.no_grad()
def draw(G, z, device):
    """x = G(z): an RGB image as uint8, 512 x 512 x 3."""
    img = G(z.to(device), torch.zeros([1, G.c_dim], device=device), truncation_psi=PSI, noise_mode="const")
    return (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)[0].cpu().numpy()


def line(z1, z2, n, ease=True):
    """n points on the straight line from z1 to z2 (end excluded); eased so the loop pauses gently at each code."""
    t = np.arange(n) / n
    if ease:
        t = (1 - np.cos(np.pi * t)) / 2
    return [(1 - a) * z1 + a * z2 for a in t]


def clip(G, device):
    os.makedirs(CLEAN, exist_ok=True)
    zs = [code(G, s) for s in SEEDS]
    frames = []
    for i in range(len(zs)):
        frames += line(zs[i], zs[(i + 1) % len(zs)], STEPS)
    out = os.path.join(CLEAN, "GANInterpolation.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "512x512",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
                           "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for k, z in enumerate(frames):
        a = draw(G, z, device)
        if k == 0:
            Image.fromarray(a).save(os.path.join(CLEAN, "GANInterpolation.png"))     # the poster frame
        ff.stdin.write(a.tobytes())
        print(f"frame {k + 1}/{len(frames)}", flush=True)
    ff.stdin.close()
    ff.wait()
    print("clip:", out, f"{len(frames)} frames, {len(frames) / FPS:.1f} s, codes {SEEDS}, psi {PSI}")


def strip(G, device, n=6):
    """n images at t = 0, 1/(n-1), ..., 1 on the line from STRIP[0] to STRIP[1]."""
    os.makedirs(FIGS, exist_ok=True)
    z1, z2 = code(G, STRIP[0]), code(G, STRIP[1])
    for k in range(n):
        t = k / (n - 1)
        Image.fromarray(draw(G, (1 - t) * z1 + t * z2, device)).save(os.path.join(FIGS, f"gan_interp_{k}.jpg"),
                                                                      quality=92)
        print(f"strip t = {t:.1f}", flush=True)


def sheet(G, device, a, b):
    tiles = [(s, Image.fromarray(draw(G, code(G, s), device)).resize((192, 192))) for s in range(a, b)]
    img = Image.new("RGB", (8 * 196, ((len(tiles) + 7) // 8) * 210), "white")
    d = ImageDraw.Draw(img)
    for i, (s, im) in enumerate(tiles):
        img.paste(im, ((i % 8) * 196, (i // 8) * 210))
        d.text(((i % 8) * 196 + 4, (i // 8) * 210 + 194), f"seed {s}", fill="black")
    os.makedirs(FIGS, exist_ok=True)
    img.save(os.path.join(FIGS, f"gan_seeds_{a}_{b}.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", nargs=2, type=int)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() and not args.cpu else "cpu")
    G = load(dev)
    if args.sheet:
        sheet(G, dev, *args.sheet)
    else:
        strip(G, dev)
        clip(G, dev)
