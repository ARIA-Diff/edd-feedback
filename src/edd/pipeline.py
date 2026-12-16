"""Algorithm 1: the complete EDD procedure for one submission."""
from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, field

from .diagnose import diagnose
from .evidence import extract
from .llm import LLM
from .prior import EvidencePrior
from .render import Feedback, render
from .rules import Constraint
from .sandbox import Sandbox
from .verify import NLI, extract_claims, names_root_and_label, score_claims


@dataclass
class EDDConfig:
    beta: float = 0.6
    eta: float = 0.4
    tau: float = 0.70
    max_rounds: int = 2
    n_probes: int = 8
    languages: tuple[str, ...] = ("en", "zh")
    # ablation switches
    static_evidence: bool = True
    dynamic_evidence: bool = True
    structured_diagnosis: bool = True       # constrained MAP; False passes raw evidence to a free label choice
    language_pivot: bool = True             # False runs Stage 2 separately in every language
    claim_verification: bool = True


@dataclass
class EDDResult:
    label: str
    diagnosis: dict
    feasible: list[str]
    fallback: bool
    feedback: dict[str, Feedback]
    latency: dict[str, float] = field(default_factory=dict)
    llm_calls: int = 0


class EDD:
    def __init__(self, llm: LLM, nli: NLI | None, sandbox: Sandbox, cfg: EDDConfig = EDDConfig(),
                 prior: EvidencePrior | None = None, constraint: Constraint | None = None):
        self.llm, self.nli, self.sandbox, self.cfg = llm, nli, sandbox, cfg
        self.prior = prior or EvidencePrior()
        self.constraint = constraint or Constraint()

    def _evidence(self, sub):
        ev = extract(sub["code"], sub["statement"], sub["reference"], self.sandbox, self.cfg.n_probes,
                     seed=zlib.crc32(str(sub["submission_id"]).encode()))
        if not self.cfg.static_evidence:
            # parse errors are also reported when the program is executed, so they stay
            ev.atoms = [a for a in ev.atoms if a.provenance != "sta" or a.kind == "parse"]
            ev.static_enabled = False
        if not self.cfg.dynamic_evidence:
            ev.atoms = [a for a in ev.atoms if a.provenance == "sta"]
            ev.probes = []
        return ev

    def _verify(self, fb: Feedback, d, ev, sub) -> Feedback:
        atoms = ev.by_id()
        for t in range(self.cfg.max_rounds + 1):
            claims = extract_claims(self.llm, fb.text, fb.lang)
            scored = score_claims(claims, atoms, self.nli, fb.lang, self.cfg.eta)
            if t == 0:
                n0 = len(scored)
            bad = [c for c in scored if c.score < self.cfg.tau]
            kept = [c for c in scored if c.score >= self.cfg.tau]
            if fb.label != d.label:          # a restated label that contradicts the diagnosis fails the check
                bad.append(None)
            if not bad:
                fb.claims, fb.n_extracted = [c.__dict__ for c in kept], n0
                return fb
            remaining = " ".join(c.text for c in kept)
            if names_root_and_label(remaining, d.root_line, d.label, fb.lang) and fb.label == d.label:
                fb.text, fb.claims, fb.n_extracted = remaining, [c.__dict__ for c in kept], n0
                return fb
            if t == self.cfg.max_rounds:
                break
            fb = render(self.llm, d, ev, sub["statement"], sub["code"], fb.lang,
                        avoid=[c.text for c in bad if c is not None])
            fb.rounds = t + 1
        fb.text = " ".join(c.text for c in kept)          # final filter
        fb.claims, fb.n_extracted = [c.__dict__ for c in kept], n0
        return fb

    def run(self, sub: dict) -> EDDResult:
        lat, calls0 = {}, self.llm.calls
        t = time.perf_counter()
        ev = self._evidence(sub)
        lat["evidence_extraction"] = time.perf_counter() - t

        t = time.perf_counter()
        langs = self.cfg.languages
        pivots = {"*": "en"} if self.cfg.language_pivot else {lg: lg for lg in langs}
        diags = {}
        for key, lg in pivots.items():
            diags[key] = diagnose(self.llm, self.prior, self.constraint, sub["statement"], sub["code"],
                                  sub["reference"], ev, beta=self.cfg.beta if self.cfg.structured_diagnosis else 0.0,
                                  lang=lg, use_constraint=self.cfg.structured_diagnosis)
        lat["diagnosis_llm"] = time.perf_counter() - t

        feedback, t_r, t_v = {}, 0.0, 0.0
        for lg in langs:
            d = diags["*"] if self.cfg.language_pivot else diags[lg]
            t = time.perf_counter()
            fb = render(self.llm, d, ev, sub["statement"], sub["code"], lg)
            t_r += time.perf_counter() - t
            if self.cfg.claim_verification:
                t = time.perf_counter()
                fb = self._verify(fb, d, ev, sub)
                t_v += time.perf_counter() - t
            feedback[lg] = fb
        lat["rendering_llm"], lat["verification"] = t_r, t_v
        d = diags["*"] if self.cfg.language_pivot else diags[langs[0]]
        return EDDResult(d.label, d.to_json(), d.feasible.labels, d.feasible.fallback, feedback, lat,
                         self.llm.calls - calls0)
