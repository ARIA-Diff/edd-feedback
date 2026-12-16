"""Cross-lingual consensus (Table 8) of runs with English and Chinese feedback: label
agreement, agreement of the line named in each language (within one line), and LaBSE
similarity of the two feedback texts.

  python scripts/score_clc.py runs/main/records/gpt-4o_edd.jsonl runs/main/records/gpt-4o_vanilla.jsonl"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edd.metrics import clc, semantic_embeddings  # noqa: E402

LINE = {"en": re.compile(r"\bline\s*(\d+)", re.I), "zh": re.compile(r"第\s*(\d+)\s*行")}


def parts(rec: dict, lang: str):
    """Label, feedback text and the first line number the feedback names."""
    if isinstance(rec.get("feedback"), dict) and lang in rec["feedback"]:
        fb = rec["feedback"][lang]
        label, text = fb["label"], fb["text"]
    else:
        label, text = rec[lang]["label"], rec[lang]["feedback"]
    m = LINE[lang].search(text or "")
    return label, text or "", int(m.group(1)) if m else np.nan


for path in sys.argv[1:]:
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    en = [parts(r, "en") for r in recs]
    zh = [parts(r, "zh") for r in recs]
    emb_en = semantic_embeddings([x[1] for x in en])
    emb_zh = semantic_embeddings([x[1] for x in zh])
    r = clc([x[0] for x in en], [x[0] for x in zh], [x[2] for x in en], [x[2] for x in zh], emb_en, emb_zh)
    print(f"{Path(path).stem:40s} label {r['label']:.3f}  location {r['location']:.3f}  "
          f"semantic {r['semantic']:.3f}  CLC {r['clc']:.3f}")
