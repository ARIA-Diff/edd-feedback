"""Evaluation checker for the unsupported-claim rate (Equation (2)).

The checker never sees EDD's citations. Claims of every configuration are
extracted by a separate prompt and matched against all atoms of the extended
evidence set E+(x) (64 probes plus the judge outcome recorded in PyMETA) with a
different NLI model, XLM-RoBERTa-large finetuned on XNLI. A claim is supported
if at least one atom passes both the symbolic check and the entailment threshold,
which is calibrated on audit set C (development split)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import prompts
from .atoms import Atom, render_atom
from .evidence import Evidence, extract
from .llm import LLM, parse_json
from .sandbox import Sandbox
from .verify import CLAIM_SCHEMA, NLI, symbolic_ok


def extended_evidence(sub: dict, sandbox: Sandbox, judge_label: str) -> Evidence:
    ev = extract(sub["code"], sub["statement"], sub["reference"], sandbox, n_probes=64, seed=7)
    ev.atoms.append(Atom(f"e{len(ev.atoms) + 1}", "exc" if judge_label not in ("No Error", "Logic") else "diff",
                         "JudgeOutcome", content={"cls": judge_label, "msg": "first error reported by the judge",
                                                  "expected": "", "actual": ""}))
    return ev


class Checker:
    def __init__(self, llm: LLM, nli: NLI | None = None, threshold: float = 0.5):
        self.llm = llm
        self.nli = nli or NLI("joeddav/xlm-roberta-large-xnli")
        self.threshold = threshold

    def claims(self, feedback: str, lang: str) -> list[str]:
        msgs = prompts.fill("checker_extract", lang, feedback=feedback)
        return [c["text"] for c in parse_json(self.llm.chat(msgs, schema=CLAIM_SCHEMA).text).get("claims", [])]

    def scores(self, claims: list[str], ev: Evidence, lang: str) -> list[float]:
        """Best entailment probability over atoms that pass the symbolic check (0 if none)."""
        out = []
        for c in claims:
            cand = [a for a in ev.atoms if symbolic_ok(c, [a])]
            probs = self.nli([(render_atom(a, lang), c) for a in cand]) if cand else []
            out.append(max(probs, default=0.0))
        return out

    def unsupported(self, feedback: str, ev: Evidence, lang: str) -> tuple[int, int]:
        cl = self.claims(feedback, lang)
        s = self.scores(cl, ev, lang)
        return sum(x < self.threshold for x in s), len(cl)


def calibrate_threshold(path: str | Path) -> float:
    """Threshold on the checker score that maximises Cohen's kappa with the instructors on set C."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    y = np.array([r["instructor_label"] == "unsupported" for r in rows])
    s = np.array([float(r["checker_score"]) for r in rows])
    best, best_k = 0.5, -1.0
    for t in np.round(np.arange(0.20, 0.90, 0.01), 2):
        pred = s < t
        po = (pred == y).mean()
        pe = pred.mean() * y.mean() + (1 - pred.mean()) * (1 - y.mean())
        k = (po - pe) / (1 - pe)
        if k > best_k:
            best, best_k = float(t), k
    return best
