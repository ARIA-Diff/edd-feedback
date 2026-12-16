"""Stability curves (Figure 6a) and multi-error scores (Table 12) from run outputs.

  python scripts/summarise_runs.py stability runs/stability/predictions
  python scripts/summarise_runs.py multi runs/multi/predictions --gold expert_gold.csv

For the multi-error scores, the gold file has the columns submission_id and gold_labels
(labels separated by ';'), exported from the PyMETA expert subset by edd.data.load_pymeta_expert."""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edd.metrics import multilabel, stab  # noqa: E402
from edd.stats import wilson  # noqa: E402

PAT = re.compile(r"(?P<bb>.+)_(?P<cfg>[a-z]+)_T(?P<t>[\d.]+)_r(?P<r>\d+)_k(?P<k>\d+)\.csv$")


def stability(pred_dir: Path):
    runs = defaultdict(dict)
    for f in pred_dir.glob("*.csv"):
        m = PAT.match(f.name)
        if m:
            runs[(m["bb"], m["cfg"], float(m["t"]), int(m["r"]))][int(m["k"])] = pd.read_csv(f).set_index("submission_id")
    table = defaultdict(list)
    for (bb, cfg, t, r), ks in sorted(runs.items()):
        for lang in ("en", "zh"):
            if f"pred_{lang}" in ks[0]:
                df = pd.concat([ks[k][f"pred_{lang}"] for k in sorted(ks)], axis=1)
                table[(bb, cfg, lang, t)].append(stab(df.to_numpy().tolist()))
    print("backbone            configuration  lang  T     Stab_5 mean   s.d.   repetitions")
    for (bb, cfg, lang, t), v in sorted(table.items()):
        sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
        print(f"{bb:20s}{cfg:15s}{lang:6s}{t:4.1f}   {np.mean(v):.3f}       {sd:.3f}  {len(v)}")


def multi(pred_dir: Path, gold_path: Path):
    gold = pd.read_csv(gold_path).set_index("submission_id")["gold_labels"].str.split(";")
    print("run                           column    exact   sample-F1  micro-F1  macro-F1   exact 95% Wilson")
    for f in sorted(pred_dir.glob("*-multi.csv")):
        p = pd.read_csv(f).set_index("submission_id")
        for col in [c for c in p.columns if c.startswith("pred_")]:
            pred = p.loc[gold.index, col].astype(str).str.split(";")
            m = multilabel(gold.tolist(), pred.tolist())
            lo, hi = wilson(m["n_exact"], len(gold))
            print(f"{f.stem:30s}{col[5:]:9s}{100 * m['exact']:6.2f}   {100 * m['sample_f1']:7.2f}  "
                  f"{100 * m['micro_f1']:7.2f}  {100 * m['macro_f1']:7.2f}   [{100 * lo:.1f}, {100 * hi:.1f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["stability", "multi"])
    ap.add_argument("pred_dir")
    ap.add_argument("--gold")
    a = ap.parse_args()
    stability(Path(a.pred_dir)) if a.what == "stability" else multi(Path(a.pred_dir), Path(a.gold))
