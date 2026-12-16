"""Evaluation quantities: accuracy, macro-F1, UCR, CLC, Stab_K and Fleiss' kappa."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .labels import LABELS, LABEL_INDEX


def encode(labels_seq) -> np.ndarray:
    a = np.asarray(labels_seq)
    if a.dtype.kind in "iu":
        return a
    return np.array([LABEL_INDEX[x] for x in a], dtype=int)


def confusion(gold, pred, labels=LABELS) -> np.ndarray:
    k = len(labels)
    return np.bincount(encode(gold) * k + encode(pred), minlength=k * k).reshape(k, k)


def acc_f1(gold, pred, present_only: bool = False) -> dict:
    """Macro-F1 averages over all 14 labels, or over the labels present in `gold`
    (used for FalconCode, where Tab does not occur, and inside bootstrap resamples)."""
    cm = confusion(gold, pred)
    tp = np.diag(cm).astype(float)
    p_n, t_n = cm.sum(0).astype(float), cm.sum(1).astype(float)
    prec = np.divide(tp, p_n, out=np.zeros_like(tp), where=p_n > 0)
    rec = np.divide(tp, t_n, out=np.zeros_like(tp), where=t_n > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    mask = t_n > 0 if present_only else np.ones(len(tp), bool)
    return {"acc": tp.sum() / cm.sum(), "macro_f1": f1[mask].mean(),
            "f1": dict(zip(LABELS, f1)), "precision": dict(zip(LABELS, prec)), "recall": dict(zip(LABELS, rec))}


def ucr(unsupported_counts, claim_counts) -> float:
    """Equation (2): unsupported claims over all claims (micro average)."""
    return float(np.sum(unsupported_counts) / max(1, np.sum(claim_counts)))


def clc(pred_en, pred_zh, line_en, line_zh, emb_en=None, emb_zh=None) -> dict:
    label = float(np.mean(np.asarray(pred_en) == np.asarray(pred_zh)))
    le, lz = np.asarray(line_en, float), np.asarray(line_zh, float)
    loc = float(np.mean(np.abs(le - lz) <= 1))
    if emb_en is not None:
        a, b = np.asarray(emb_en), np.asarray(emb_zh)
        sem = float(np.mean((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))))
    else:
        sem = float("nan")
    return {"label": label, "location": loc, "semantic": sem, "clc": float(np.nanmean([label, loc, sem]))}


def semantic_embeddings(texts: list[str], model: str = "sentence-transformers/LaBSE"):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model).encode(texts, batch_size=64, normalize_embeddings=True)


def stab(samples: list[list[str]]) -> float:
    """Equation (3): mean pairwise agreement of K generations per submission."""
    vals = []
    for ys in samples:
        pairs = list(combinations(ys, 2))
        vals.append(np.mean([a == b for a, b in pairs]))
    return float(np.mean(vals))


def multilabel(gold_sets, pred_sets) -> dict:
    """Exact match, sample-averaged F1, micro-F1 and macro-F1 over the labels of the gold sets."""
    g = [set(x) for x in gold_sets]
    p = [set(x) for x in pred_sets]
    exact = float(np.mean([a == b for a, b in zip(g, p)]))
    sample_f1 = float(np.mean([2 * len(a & b) / (len(a) + len(b)) if a or b else 1.0 for a, b in zip(g, p)]))
    tp = sum(len(a & b) for a, b in zip(g, p))
    fp = sum(len(b - a) for a, b in zip(g, p))
    fn = sum(len(a - b) for a, b in zip(g, p))
    micro = 2 * tp / max(1, 2 * tp + fp + fn)
    f1s = []
    for y in sorted(set().union(*g)):
        t = sum(y in a and y in b for a, b in zip(g, p))
        f = sum(y not in a and y in b for a, b in zip(g, p))
        n = sum(y in a and y not in b for a, b in zip(g, p))
        f1s.append(2 * t / max(1, 2 * t + f + n))
    return {"exact": exact, "sample_f1": sample_f1, "micro_f1": float(micro), "macro_f1": float(np.mean(f1s)),
            "n_exact": int(sum(a == b for a, b in zip(g, p)))}


def fleiss_kappa(samples: list[list[str]]) -> float:
    n_items, k = len(samples), len(samples[0])
    counts = np.zeros((n_items, len(LABELS)))
    for i, ys in enumerate(samples):
        for y in ys:
            counts[i, LABEL_INDEX[y]] += 1
    p_j = counts.sum(0) / (n_items * k)
    P_i = ((counts ** 2).sum(1) - k) / (k * (k - 1))
    Pbar, Pe = P_i.mean(), (p_j ** 2).sum()
    return float((Pbar - Pe) / (1 - Pe))


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    cats = np.union1d(a, b)
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float((po - pe) / (1 - pe))
