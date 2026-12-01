"""Lecture 8, 'One draw is enough: the noises add up': two noise steps are one noise step.

x2 = x0 + s1*e0 + s2*e1 with e0, e1 ~ N(0, 1) independent. The sum s1*e0 + s2*e1 is Gaussian with variance
s1^2 + s2^2, so x2 = x0 + sqrt(s1^2 + s2^2) * e for a single fresh e. The slide draws s1 = 0.6, s2 = 0.8: std 1.0.

Run: ../../.venv/bin/python noise_sum.py
"""
import numpy as np

S1, S2, N, SEED = 0.6, 0.8, 1_000_000, 0
rng = np.random.default_rng(SEED)
total = S1 * rng.standard_normal(N) + S2 * rng.standard_normal(N)
print(f"std of s1*e0: {S1}, of s2*e1: {S2}")
print(f"std of the sum over {N:,} draws: {total.std():.3f}   (theory sqrt(s1^2 + s2^2) = {np.hypot(S1, S2):.3f})")
