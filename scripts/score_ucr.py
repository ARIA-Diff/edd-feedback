"""Unsupported-claim rate (Equation (2)) and claim retention of run records, scored by the
evaluation checker on the extended evidence set E+ (64 probes and the judge outcome).

  python scripts/score_ucr.py runs/main/records/gpt-4o_edd.jsonl runs/main/records/gpt-4o_vanilla.jsonl

The checker threshold is calibrated on audit set C (development split)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edd.checker import Checker, calibrate_threshold, extended_evidence  # noqa: E402
from edd.data import load_falconcode, load_pymeta  # noqa: E402
from edd.llm import LLM, Backbone  # noqa: E402
from edd.metrics import ucr  # noqa: E402
from edd.sandbox import Sandbox  # noqa: E402
from edd.verify import NLI  # noqa: E402


def feedback_texts(rec: dict, lang: str) -> tuple[str, int | None]:
    """Final feedback text and, for EDD, the number of claims before verification."""
    if "feedback" in rec and isinstance(rec["feedback"], dict) and lang in rec["feedback"]:
        fb = rec["feedback"][lang]
        return fb["text"], fb.get("n_extracted")
    return rec[lang]["feedback"], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", nargs="+")
    ap.add_argument("--dataset", default="pymeta", choices=["pymeta", "falconcode"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--extractor", default="gpt-4o", help="backbone of the claim-extraction prompt")
    args = ap.parse_args()

    default = yaml.safe_load(open(ROOT / "configs" / "default.yaml", encoding="utf-8"))
    bbs = yaml.safe_load(open(ROOT / "configs" / "backbones.yaml", encoding="utf-8"))
    spec = bbs[args.extractor]
    llm = LLM(Backbone(args.extractor, spec["model"], spec.get("base_url"), spec["api_key_env"], spec["json_mode"]),
              cache_dir=".cache/checker")
    checker = Checker(llm, NLI(default["nli"]["checker"]),
                      threshold=calibrate_threshold(ROOT / default["checker"]["threshold_from"]))
    sandbox = Sandbox(**default["sandbox"])
    df = load_pymeta(args.split) if args.dataset == "pymeta" else load_falconcode()
    subs = {s["submission_id"]: s for s in df.to_dict("records")}
    ev_cache = {}

    for path in args.records:
        recs = [json.loads(line) for line in open(path, encoding="utf-8")]
        langs = [lg for lg in ("en", "zh") if lg in (recs[0].get("feedback") or recs[0])]
        for lg in langs:
            uns, tot, kept, before = [], [], 0, 0
            for rec in recs:
                sub = subs[rec["submission_id"]]
                if sub["submission_id"] not in ev_cache:
                    ev_cache[sub["submission_id"]] = extended_evidence(sub, sandbox, sub["gold_label"])
                text, n0 = feedback_texts(rec, lg)
                u, n = checker.unsupported(text, ev_cache[sub["submission_id"]], lg)
                uns.append(u)
                tot.append(n)
                if n0:
                    kept += len(rec["feedback"][lg]["claims"])
                    before += n0
            line = f"{Path(path).stem:40s} {lg}  UCR {100 * ucr(uns, tot):5.1f}%  claims {sum(tot)}"
            if before:
                line += f"  retention {100 * kept / before:5.1f}%"
            print(line)


if __name__ == "__main__":
    main()
