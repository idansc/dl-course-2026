"""Lecture 11, the retrieval part: one question, eight short passages, four ways to rank them.

Question: "Can I take my bike on the night train?"  The answer is in passage 1 ("Bicycles are allowed on all trains after
19:00, free of charge."), which shares only the word "on" with the question.
    BM25            counts the shared words (k1 = 1.2, b = 0.75, all words kept, as in the slide's equation)
    dense           one vector per text, cosine similarity (sentence-transformers/all-MiniLM-L6-v2)
    cross-encoder   reads question and passage together (cross-encoder/ms-marco-MiniLM-L6-v2)
    ColBERT         one vector per token; each question token takes its best match in the passage, MaxSim
                    (answerdotai/answerai-colbert-small-v1)
Then: is the right passage near the top? recall@3, reciprocal rank and NDCG of the BM25 and of the dense order.
The passages are ours. The models are downloaded from Hugging Face on the first run (about 0.3 GB together).
Saves data/retrieval_bike.json; the deck build reads it. Run from this folder: ../../.venv/bin/python retrieval_bike.py
"""
import json
import math
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging

logging.set_verbosity_error()
HERE = Path(__file__).parent
Q = "Can I take my bike on the night train?"
P = ["Bicycles are allowed on all trains after 19:00, free of charge.",
     "Night train tickets: take a seat, a bed or a cabin.",
     "Bike parking at the station is open day and night.",
     "How to take the train to the airport.",
     "Refunds: when your train is more than 30 minutes late.",
     "Children under five travel free.",
     "Lost something on the train? Call our office.",
     "Quiet cars: please make no phone calls."]
RIGHT = 1                                                # the passage that answers the question (1-based)


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def bm25(q, docs, k1=1.2, b=0.75):
    """Per passage: {shared word: its share of the score}. score = sum over the shared words."""
    toks = [words(d) for d in docs]
    n, avg = len(docs), np.mean([len(t) for t in toks])
    df = Counter(w for t in toks for w in set(t))
    idf = {w: math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) for w in df}
    out = []
    for t in toks:
        tf = Counter(t)
        out.append({w: idf[w] * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg)) for w in words(q) if tf[w]})
    return out, {w: (df[w], idf[w]) for w in words(q) if w in df}


def dense(q, docs, name="sentence-transformers/all-MiniLM-L6-v2"):
    tok, m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    e = tok([q] + docs, padding=True, return_tensors="pt")
    with torch.no_grad():
        h = m(**e).last_hidden_state
    k = e["attention_mask"][..., None].float()
    v = torch.nn.functional.normalize((h * k).sum(1) / k.sum(1), dim=-1)
    return (v[1:] @ v[0]).tolist()


def cross(q, docs, name="cross-encoder/ms-marco-MiniLM-L6-v2"):
    tok, m = AutoTokenizer.from_pretrained(name), AutoModelForSequenceClassification.from_pretrained(name).eval()
    e = tok([q] * len(docs), docs, padding=True, return_tensors="pt")
    with torch.no_grad():
        return m(**e).logits[:, 0].tolist()


def colbert(q, docs, name="answerdotai/answerai-colbert-small-v1"):
    """MaxSim scores, and per passage the best match of every question word."""
    tok, m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    lin = load_file(hf_hub_download(name, "model.safetensors"))["linear.weight"]

    def encode(text, query):
        ids = [tok.cls_token_id, tok.convert_tokens_to_ids("[unused0]" if query else "[unused1]")]
        ids += tok(text, add_special_tokens=False)["input_ids"] + [tok.sep_token_id]
        if query:
            ids += [tok.mask_token_id] * (32 - len(ids))              # ColBERT pads the question with [MASK]
        x = torch.tensor([ids])
        with torch.no_grad():
            h = m(input_ids=x, attention_mask=(x != tok.mask_token_id).long()).last_hidden_state[0] @ lin.T
        return torch.nn.functional.normalize(h, dim=-1), tok.convert_ids_to_tokens(ids)

    qv, qt = encode(q, True)
    scores, best = [], []
    for d in docs:
        dv, dt = encode(d, False)
        keep = [i for i, t in enumerate(dt) if t not in string.punctuation]
        sim, dt = (qv @ dv[keep].T).numpy(), [dt[i] for i in keep]
        scores.append(float(sim.max(1).sum()))
        best.append({w: (dt[sim[qt.index(w)].argmax()], float(sim[qt.index(w)].max())) for w in words(q)})
    return scores, best


def order(scores):
    return [int(i) + 1 for i in np.argsort(-np.array(scores), kind="stable")]


def metrics(ranking, right=RIGHT, k=3):
    """One right passage, so the best possible DCG is 1 and NDCG = 1 / log2(1 + rank)."""
    r = ranking.index(right) + 1
    return {"rank": r, f"recall@{k}": float(r <= k), "reciprocal rank": 1 / r, "NDCG": 1 / math.log2(1 + r)}


if __name__ == "__main__":
    parts, idf = bm25(Q, P)
    s = {"BM25": [sum(x.values()) for x in parts], "dense": dense(Q, P), "cross-encoder": cross(Q, P)}
    s["ColBERT"], best = colbert(Q, P)
    print("Q:", Q)
    print("  BM25  dense  cross  ColBERT")
    for i, p in enumerate(P):
        print(f"{s['BM25'][i]:6.2f} {s['dense'][i]:6.3f} {s['cross-encoder'][i]:6.2f} {s['ColBERT'][i]:7.2f}   {i + 1}. {p}  "
              f"shared: {', '.join(f'{w} {v:.2f}' for w, v in parts[i].items()) or '-'}")
    print("word: in how many of the 8 passages, IDF:", {w: (d, round(v, 2)) for w, (d, v) in idf.items()})
    orders = {k: order(v) for k, v in s.items()}
    for k, v in orders.items():
        print(f"{k:14s} {v}  {({a: round(b, 2) for a, b in metrics(v).items()})}")
    print("best match of each question word in passage 1:", {w: (t, round(v, 2)) for w, (t, v) in best[0].items()})
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "retrieval_bike.json").write_text(json.dumps(
        {"question": Q, "passages": P, "scores": s, "bm25 parts": parts, "idf": idf, "orders": orders,
         "metrics": {k: metrics(v) for k, v in orders.items()}, "maxsim": best}, indent=1))
