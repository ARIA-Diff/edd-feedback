"""Recompute the reported numbers from the released files (no API access needed).

  python scripts/evaluate.py                 # PyMETA test split, FalconCode and audits
  python scripts/evaluate.py --preds runs/main/predictions --bootstrap 4000

Prints accuracy and macro-F1 for every backbone, configuration and language,
cluster-bootstrap intervals and sign-flip tests over the nine test problems,
cross-lingual label agreement, rule exclusions, the FalconCode transfer results,
and the agreement statistics of the claim audits.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edd.checker import calibrate_threshold  # noqa: E402
from edd.metrics import acc_f1, cohen_kappa  # noqa: E402
from edd.stats import cluster_bootstrap, difference_ci, per_problem, sign_flip_test, wilson  # noqa: E402

BACKBONES = ["gpt-4o", "deepseek-v3", "qwen2.5-coder-32b"]
CONFIGS = ["vanilla", "structured", "evidence", "edd"]


def pymeta(pred_dir: Path, n_boot: int):
    test = pd.read_csv(ROOT / "results" / "pymeta_test" / "test_split.csv")
    print(f"PyMETA test split: {len(test)} submissions, {test['problem_id'].nunique()} problems\n")
    print(f"{'backbone':<20}{'configuration':<13}{'Acc EN':>8}{'MF1 EN':>8}{'Acc ZH':>8}{'MF1 ZH':>8}{'label agr.':>11}")
    merged = test.copy()
    for bb in BACKBONES:
        for cfg in CONFIGS:
            p = pd.read_csv(pred_dir / f"{bb}_{cfg}.csv")
            d = test.merge(p, on="submission_id")
            en, zh = acc_f1(d["gold_label"], d["pred_en"]), acc_f1(d["gold_label"], d["pred_zh"])
            agr = (d["pred_en"] == d["pred_zh"]).mean()
            print(f"{bb:<20}{cfg:<13}{100*en['acc']:8.1f}{100*en['macro_f1']:8.1f}"
                  f"{100*zh['acc']:8.1f}{100*zh['macro_f1']:8.1f}{agr:11.3f}")
            for lg in ("en", "zh"):
                merged[f"{bb}|{cfg}|{lg}"] = d[f"pred_{lg}"].to_numpy()
    for cfg in ("vanilla", "edd"):
        f = pred_dir / f"deepseek-v4-pro_{cfg}.csv"
        if f.exists():
            d = test.merge(pd.read_csv(f), on="submission_id")
            m = acc_f1(d["gold_label"], d["pred_en"])
            print(f"{'deepseek-v4-pro':<20}{cfg:<13}{100*m['acc']:8.1f}{100*m['macro_f1']:8.1f}")

    print("\nPer-class F1, GPT-4o, English")
    for cfg in CONFIGS:
        m = acc_f1(merged["gold_label"], merged[f"gpt-4o|{cfg}|en"])
        print(f"  {cfg:<11}" + " ".join(f"{k[:5]}={100*v:.1f}" for k, v in m["f1"].items()))

    print(f"\nCluster bootstrap over problems ({n_boot} resamples), GPT-4o, English")
    cols = [f"gpt-4o|{c}|en" for c in CONFIGS]
    boot = cluster_bootstrap(merged, cols, n_boot=n_boot)
    for c in cols:
        lo, hi = boot[c]["acc"]
        print(f"  {c.split('|')[1]:<11} Acc 95% CI [{100*lo:.1f}, {100*hi:.1f}]   MF1 95% CI "
              f"[{100*boot[c]['macro_f1'][0]:.1f}, {100*boot[c]['macro_f1'][1]:.1f}]")
    for base in ("structured", "evidence"):
        lo, hi = difference_ci(boot, "gpt-4o|edd|en", f"gpt-4o|{base}|en", "acc")
        mlo, mhi = difference_ci(boot, "gpt-4o|edd|en", f"gpt-4o|{base}|en", "macro_f1")
        print(f"  EDD - {base:<11} Acc [{100*lo:.1f}, {100*hi:.1f}]  MF1 [{100*mlo:.1f}, {100*mhi:.1f}]")

    print("\nSign-flip tests on the nine per-problem accuracy differences (EDD vs. baseline)")
    for bb in BACKBONES:
        for lg in ("en", "zh"):
            e = per_problem(merged, f"{bb}|edd|{lg}")
            for base in ("structured", "evidence"):
                b = per_problem(merged, f"{bb}|{base}|{lg}")
                d = [e[p] - b[p] for p in e]
                print(f"  {bb:<18}{lg}  vs {base:<11} wins {sum(x > 0 for x in d)}/9  p = {sign_flip_test(d):.3f}")

    flags = pd.read_csv(ROOT / "results" / "pymeta_test" / "feasible_set_flags.csv")
    print(f"\nGold label excluded by the rules: {flags['gold_excluded_by_rules'].sum()} "
          f"({100*flags['gold_excluded_by_rules'].mean():.2f}%); empty feasible set: {flags['feasible_set_empty'].sum()}")


def falcon(pred_dir: Path):
    s = pd.read_csv(ROOT / "results" / "falconcode" / "sample.csv")
    print(f"\nFalconCode: {len(s)} submissions, {s['problem_id'].nunique()} problems (macro-F1 over classes present)")
    for bb in ("gpt-4o", "deepseek-v3"):
        for cfg in CONFIGS:
            d = s.merge(pd.read_csv(pred_dir / f"{bb}_{cfg}.csv"), on="submission_id")
            m = acc_f1(d["gold_label"], d["pred_en"], present_only=True)
            print(f"  {bb:<14}{cfg:<11} Acc {100*m['acc']:.1f}  MF1 {100*m['macro_f1']:.1f}")
    fl = pd.read_csv(ROOT / "results" / "falconcode" / "feasible_set_flags.csv")
    print(f"  gold label excluded by the rules: {fl['gold_excluded_by_rules'].sum()} "
          f"({100*fl['gold_excluded_by_rules'].mean():.2f}%)")


def audits():
    a = pd.read_csv(ROOT / "audits" / "set_A_verifier.csv")
    uns = a[a["instructor_label"] == "unsupported"]
    sup = a[a["instructor_label"] == "supported"]
    rho = (uns["verifier_decision"] == "rejected").mean()
    phi = (sup["verifier_decision"] == "rejected").mean()
    print(f"\nAudit set A ({len(a)} EDD claims before verification): unsupported {len(uns)}, "
          f"detection rate {rho:.2f}, false-rejection rate {phi:.3f}")

    b = pd.read_csv(ROOT / "audits" / "set_B_checker.csv")

    def two(x):
        h, c = x["instructor_label"] == "unsupported", x["checker_label"] == "unsupported"
        tp, fn, fp, tn = (h & c).sum(), (h & ~c).sum(), (~h & c).sum(), (~h & ~c).sum()
        return (f"TP {tp:3d} FN {fn:3d} FP {fp:3d} TN {tn:5d}  agree {100*(tp+tn)/len(x):.1f}%  "
                f"kappa {cohen_kappa(h, c):.2f}  prec {tp/max(1,tp+fp):.2f}  rec {tp/max(1,tp+fn):.2f}  "
                f"UCR instr. {100*h.mean():.1f}%  checker {100*c.mean():.1f}%")
    print(f"Audit set B ({len(b)} final-output claims, GPT-4o):")
    print(f"  all          {two(b)}")
    for lg, g in b.groupby("language"):
        print(f"  {lg:<12} {two(g)}")
    for cfg in CONFIGS:
        print(f"  {cfg:<12} {two(b[b['configuration'] == cfg])}")
    t = calibrate_threshold(ROOT / "audits" / "set_C_calibration.csv")
    print(f"Audit set C: checker threshold maximising kappa = {t:.2f}")
    lo, hi = wilson(51, 97)
    print(f"\nMulti-error exact match 51/97: 95% Wilson interval [{100*lo:.1f}, {100*hi:.1f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(ROOT / "results" / "pymeta_test" / "predictions"))
    ap.add_argument("--falcon-preds", default=str(ROOT / "results" / "falconcode" / "predictions"))
    ap.add_argument("--bootstrap", type=int, default=4000)
    a = ap.parse_args()
    np.set_printoptions(precision=3)
    pymeta(Path(a.preds), a.bootstrap)
    falcon(Path(a.falcon_preds))
    audits()
