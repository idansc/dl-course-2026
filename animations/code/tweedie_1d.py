"""Lecture 8, 'Tweedie: the best guess follows the score': a 1-D example of Tweedie's formula.

Data: two clean 'images', x0 = -1 and x0 = +1, each with probability 1/2. Noise as in the lecture: x_t = x0 + a * eps,
a = 0.5. Then p(x_t) is a mixture of N(-1, a^2) and N(+1, a^2), and
    E[x0 | x_t] = tanh(x_t / a^2)                       (the squared-error-optimal denoiser)
    E[x0 | x_t] = x_t + a^2 * d/dx log p(x_t)           (Tweedie's formula)
The script checks both at x_t = 0.2 (the slide's point): best guess 0.66, score 1.86.

Run: ../../.venv/bin/python tweedie_1d.py
"""
import numpy as np

A, XT = 0.5, 0.2


def log_p(x, a=A):
    return np.log(0.5 * np.exp(-0.5 * ((x + 1) / a) ** 2) + 0.5 * np.exp(-0.5 * ((x - 1) / a) ** 2))


posterior_mean = np.tanh(XT / A ** 2)
h = 1e-5
score = (log_p(XT + h) - log_p(XT - h)) / (2 * h)
print(f"x_t = {XT}: E[x0 | x_t] = tanh(x_t / a^2) = {posterior_mean:.3f}")
print(f"score d/dx log p(x_t) = {score:.3f}; Tweedie x_t + a^2 * score = {XT + A ** 2 * score:.3f}")
rng = np.random.default_rng(0)                                   # Monte Carlo check of the posterior mean
x0 = rng.choice([-1.0, 1.0], size=4_000_000)
xt = x0 + A * rng.standard_normal(x0.size)
near = np.abs(xt - XT) < 0.01
print(f"Monte Carlo: mean of x0 over {near.sum():,} samples with x_t near {XT}: {x0[near].mean():.3f}")
