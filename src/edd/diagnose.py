"""Stage 2: structured diagnosis by constrained MAP inference (Equation (4)).

Call 1 asks the model for a short rationale over the evidence followed by a
single-token label code; p_theta is read from the top-20 log-probabilities of that
token, and the residual mass is spread uniformly over the remaining labels.
Call 2 completes the diagnosis d = (y, l*, S, chi) in a JSON schema."""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import prompts
from .evidence import Evidence
from .labels import LABELS
from .llm import LLM, parse_json
from .prior import EvidencePrior
from .rules import Constraint, FeasibleSet

DIAG_SCHEMA = {
    "type": "object",
    "properties": {
        "root_line": {"type": "integer"},
        "support": {"type": "array", "items": {"type": "string"}},
        "chain": {"type": "array", "items": {"type": "object", "properties": {
            "statement": {"type": "string"}, "cite": {"type": "array", "items": {"type": "string"}}},
            "required": ["statement", "cite"]}},
    },
    "required": ["root_line", "support", "chain"],
}


@dataclass
class Diagnosis:
    label: str
    root_line: int | None
    support: list[str]
    chain: list[dict]
    feasible: FeasibleSet
    scores: dict[str, float]

    def to_json(self) -> dict:
        return {"label": self.label, "root_line": self.root_line, "support": self.support, "chain": self.chain}


def label_logprobs(reply, labels=LABELS) -> dict[str, float]:
    """log p_theta(y) from the top-20 alternatives at the label-code position."""
    pos = None
    for i in range(len(reply.tokens) - 1, -1, -1):
        if reply.tokens[i].strip() in prompts.LABEL_CODES and reply.tokens[i].strip():
            if "".join(reply.tokens[max(0, i - 4):i]).rstrip().endswith(("LABEL:", "LABEL :", "标签：", "标签:")):
                pos = i
                break
    if pos is None:
        return {y: math.log(1 / len(labels)) for y in labels}
    top = reply.top_logprobs[pos]
    probs = {}
    for tok, lp in top.items():
        t = tok.strip()
        if len(t) == 1 and t in prompts.LABEL_CODES:
            y = LABELS[prompts.LABEL_CODES.index(t)]
            probs[y] = probs.get(y, 0.0) + math.exp(lp)
    rest = [y for y in labels if y not in probs]
    resid = max(1e-6, 1.0 - sum(probs.values()))
    for y in rest:
        probs[y] = resid / len(rest)
    z = sum(probs[y] for y in labels)
    return {y: math.log(probs[y] / z) for y in labels}


def diagnose(llm: LLM, prior: EvidencePrior, constraint: Constraint, statement: str, code: str,
             reference: str, ev: Evidence, beta: float = 0.6, lang: str = "en",
             use_constraint: bool = True) -> Diagnosis:
    fs = constraint.feasible(ev) if use_constraint else FeasibleSet(list(LABELS), [], False)
    msgs = prompts.fill("edd_label", lang, q=statement, c=prompts.numbered(code), r=reference,
                        evidence=ev.to_json(), labels=prompts.label_list(lang, coded=True),
                        definitions=prompts.label_definitions(lang))
    rep = llm.chat(msgs, logprobs=True)
    lp = label_logprobs(rep)
    lg = prior.log_prob(ev, code, fs.labels) if beta > 0 else {y: 0.0 for y in fs.labels}
    scores = {y: lp[y] + beta * lg[y] for y in fs.labels}
    y_hat = max(scores, key=scores.get)
    msgs = prompts.fill("edd_complete", lang, q=statement, c=prompts.numbered(code), evidence=ev.to_json(),
                        label=y_hat, rationale=rep.text)
    out = parse_json(llm.chat(msgs, schema=DIAG_SCHEMA).text)
    ids = set(ev.by_id())
    support = [s for s in out.get("support", []) if s in ids]
    chain = [{"statement": c["statement"], "cite": [x for x in c.get("cite", []) if x in ids]}
             for c in out.get("chain", [])]
    return Diagnosis(y_hat, out.get("root_line"), support, chain, fs, scores)
