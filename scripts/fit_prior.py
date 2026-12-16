"""Fit the evidence prior: weights on the training split, temperature on the
development split. Writes prior/weights.csv and prior/model.json.

  python scripts/fit_prior.py --cache runs/evidence     # evidence of every submission, from run.py
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edd.data import load_pymeta  # noqa: E402
from edd.evidence import extract  # noqa: E402
from edd.labels import LABELS  # noqa: E402
from edd.prior import extract_features, feature_names, fit  # noqa: E402
from edd.sandbox import Sandbox  # noqa: E402


def featurise(split: str, sandbox: Sandbox, names: list[str], cache: Path):
    path = cache / f"features_{split}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    df = load_pymeta(split)
    X, y = [], []
    for s in df.to_dict("records"):
        ev = extract(s["code"], s["statement"], s["reference"], sandbox)
        X.append(extract_features(ev, s["code"], names))
        y.append(LABELS.index(s["gold_label"]))
    out = (np.array(X), np.array(y))
    path.write_bytes(pickle.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="runs/evidence")
    ap.add_argument("--l2", type=float, default=1.0)
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    names = feature_names()
    sb = Sandbox()
    X, y = featurise("train", sb, names, cache)
    Xd, yd = featurise("dev", sb, names, cache)
    clf, T = fit(X, y, Xd, yd, a.l2)
    W = np.zeros((len(names), len(LABELS)))
    b = np.zeros(len(LABELS))
    W[:, clf.classes_] = clf.coef_.T
    b[clf.classes_] = clf.intercept_
    with open(ROOT / "prior" / "weights.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature"] + LABELS)
        w.writerow(["(intercept)"] + [f"{x:.4f}" for x in b])
        for n, row in zip(names, W):
            w.writerow([n] + [f"{x:.4f}" for x in row])
    meta = json.loads((ROOT / "prior" / "model.json").read_text())
    meta.update(temperature=round(T, 2), l2_penalty=a.l2)
    (ROOT / "prior" / "model.json").write_text(json.dumps(meta, indent=2))
    print(f"fitted {len(names)} features, T_g = {T:.2f}")


if __name__ == "__main__":
    main()
