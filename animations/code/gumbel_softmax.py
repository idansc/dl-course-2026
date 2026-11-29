"""Lecture 7, DALL-E's dVAE: the numbers on the Gumbel-softmax, temperature and KL slides.

One position (one token) with K = 4 codes and the encoder's probabilities q = (0.2, 0.3, 0.4, 0.1) (the example in the
figure, after Charlie Snell's "DALL-E Explained Pt. 2", ML@Berkeley 2021). Gumbel-softmax (Jang, Gu and Poole, ICLR 2017):

    g_j = -log(-log u_j),  u_j ~ Uniform(0, 1)                           (Gumbel noise)
    argmax_j (log q_j + g_j)                    is an exact sample from q  (Gumbel-max, Eq. 1)
    y_j = exp((log q_j + g_j) / tau) / sum_i exp((log q_i + g_i) / tau)    (Gumbel-softmax, Eq. 2)
    z = sum_j y_j e_j                                                       (a soft code: a mix of the codebook vectors)

KL to the uniform prior p = 1/K (DALL-E's): KL(q || p) = sum_j q_j log q_j + log K = log K - H(q).

Run: ../../.venv/bin/python gumbel_softmax.py     (prints the slide numbers and checks Gumbel-max by sampling)
What to change: SEED (another noise draw), TAUS, Q.
"""
import numpy as np

Q = np.array([0.2, 0.3, 0.4, 0.1])
SEED, TAUS = 0, (1.0, 0.5, 0.1)


def gumbel(rng, k):
    return -np.log(-np.log(rng.uniform(size=k)))


def soft_sample(q, g, tau):
    s = (np.log(q) + g) / tau
    e = np.exp(s - s.max())
    return e / e.sum()


def kl_to_uniform(q):
    q = np.asarray(q, float)
    nz = q > 0
    return float((q[nz] * np.log(q[nz])).sum() + np.log(len(q)))


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    g = gumbel(rng, len(Q))
    print("q              ", Q)
    print("g (one draw)   ", g.round(2))
    print("log q + g      ", (np.log(Q) + g).round(2), "-> argmax code", int(np.argmax(np.log(Q) + g)))
    for tau in TAUS:
        print(f"y at tau = {tau:<4}", soft_sample(Q, g, tau).round(2))
    n = 200_000                                             # Gumbel-max is exact: argmax frequencies = q
    G = -np.log(-np.log(rng.uniform(size=(n, len(Q)))))
    freq = np.bincount(np.argmax(np.log(Q) + G, axis=1), minlength=len(Q)) / n
    print("argmax frequencies over", n, "draws", freq.round(3))
    peaked, spread = np.array([0.97, 0.01, 0.01, 0.01]), np.full(4, 0.25)
    print("KL to uniform: peaked", round(kl_to_uniform(peaked), 2), "| spread", round(kl_to_uniform(spread), 2),
          "| the example q", round(kl_to_uniform(Q), 2), "| log K =", round(np.log(4), 2))
