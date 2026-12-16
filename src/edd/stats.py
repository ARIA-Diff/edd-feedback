"""Problem-level inference: cluster bootstrap over problems and the exact
sign-flip permutation test on per-problem differences. The logistic mixed model
with crossed random intercepts for problem and learner is in scripts/mixed_model.R."""
from __future__ import annotations

from itertools import product

import numpy as np

from .metrics import acc_f1, encode


def cluster_bootstrap(df, pred_cols: list[str], n_boot: int = 4000, seed: int = 99, level: float = 0.95) -> dict:
    """df: pandas DataFrame with columns problem_id, gold_label and one column per configuration.
    Resamples the problems with replacement; macro-F1 averages over the classes present."""
    probs = np.sort(df["problem_id"].unique())
    idx = np.random.default_rng(seed).integers(0, len(probs), (n_boot, len(probs)))
    cols = ["gold_label"] + list(pred_cols)
    groups = {p: {c: encode(df.loc[df["problem_id"] == p, c]) for c in cols} for p in probs}
    draws = {c: {"acc": [], "macro_f1": []} for c in pred_cols}
    for row in idx:
        pick = probs[row]
        g = np.concatenate([groups[p]["gold_label"] for p in pick])
        for c in pred_cols:
            y = np.concatenate([groups[p][c] for p in pick])
            m = acc_f1(g, y, present_only=True)
            draws[c]["acc"].append(m["acc"])
            draws[c]["macro_f1"].append(m["macro_f1"])
    a = (1 - level) / 2
    out = {}
    for c in pred_cols:
        out[c] = {k: tuple(np.quantile(v, [a, 1 - a])) for k, v in draws[c].items()}
        out[c]["draws"] = {k: np.asarray(v) for k, v in draws[c].items()}
    return out


def difference_ci(boot: dict, a: str, b: str, metric: str = "acc", level: float = 0.95):
    d = boot[a]["draws"][metric] - boot[b]["draws"][metric]
    q = (1 - level) / 2
    return tuple(np.quantile(d, [q, 1 - q]))


def per_problem(df, col: str) -> dict:
    return {p: float((g["gold_label"] == g[col]).mean()) for p, g in df.groupby("problem_id")}


def sign_flip_test(diffs) -> float:
    """Exact two-sided sign-flip permutation test of mean(diffs) = 0. With nine
    problems the smallest attainable p-value is 2 / 2^9."""
    d = np.asarray(diffs, float)
    obs = abs(d.mean())
    stats = [abs((d * np.array(s)).mean()) for s in product([1, -1], repeat=len(d))]
    return float(np.mean(np.array(stats) >= obs - 1e-12))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h
