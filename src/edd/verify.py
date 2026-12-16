"""Stage 4: claim-level verification with the support score of Equation (1),
sigma(a) = eta * sigma_sym(a) + (1 - eta) * max_{e in cite(a)} NLI(rho(e) => a)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import prompts
from .atoms import Atom, render_atom
from .labels import LABELS, LABELS_ZH
from .llm import LLM, parse_json

CLAIM_SCHEMA = {"type": "object", "properties": {"claims": {"type": "array", "items": {
    "type": "object", "properties": {"text": {"type": "string"}, "cite": {"type": "array", "items": {"type": "string"}}},
    "required": ["text", "cite"]}}}, "required": ["claims"]}

CODE_SPAN = re.compile(r"`([^`]+)`")
LINE_REF = re.compile(r"(?:line|lines|第)\s*(\d+)\s*(?:行)?", re.I)
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")


class NLI:
    """Entailment probability of a multilingual NLI model (premise => hypothesis)."""

    def __init__(self, model: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
                 device: str | int = -1, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).eval()
        if device != -1:
            self.model.to(device)
        self.device = device
        self.bs = batch_size
        lab = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.ent = lab["entailment"]

    def __call__(self, pairs: list[tuple[str, str]]) -> list[float]:
        out = []
        for i in range(0, len(pairs), self.bs):
            batch = pairs[i:i + self.bs]
            enc = self.tok([p for p, _ in batch], [h for _, h in batch], truncation=True,
                           padding=True, max_length=384, return_tensors="pt")
            if self.device != -1:
                enc = enc.to(self.device)
            with self.torch.no_grad():
                probs = self.model(**enc).logits.softmax(-1)[:, self.ent]
            out += probs.tolist()
        return out


def mentions(text: str) -> tuple[set[str], set[int], set[str]]:
    """Identifiers, line numbers and literals mentioned in a claim."""
    idents, lits = set(), set()
    for span in CODE_SPAN.findall(text):
        for t in re.findall(r"[A-Za-z_]\w*|-?\d+(?:\.\d+)?|'[^']*'|\"[^\"]*\"", span):
            (lits if t[0] in "'\"-0123456789" else idents).add(t.strip("'\""))
    lines = {int(x) for x in LINE_REF.findall(text)}
    text_wo = LINE_REF.sub(" ", CODE_SPAN.sub(" ", text))
    lits |= set(NUMBER.findall(text_wo))
    return idents, lines, lits


def symbolic_ok(claim: str, cited: list[Atom], label_words=()) -> bool:
    idents, lines, lits = mentions(claim)
    if not cited:
        return not (idents or lines or lits)
    hay = " ".join([render_atom(a, "en") for a in cited] + [str(a.content) for a in cited])
    atom_lines = {a.line for a in cited if a.line is not None}
    atom_lines |= {int(x) for a in cited for x in re.findall(r"line (\d+)", str(a.content))}
    ok_ident = all(re.search(rf"(?<!\w){re.escape(i)}(?!\w)", hay) or i in label_words for i in idents)
    ok_line = all(ln in atom_lines for ln in lines)
    ok_lit = all(lit in hay for lit in lits)
    return ok_ident and ok_line and ok_lit


@dataclass
class ScoredClaim:
    text: str
    cite: list[str]
    sym: bool
    nli: float
    score: float


def extract_claims(llm: LLM, feedback: str, lang: str) -> list[dict]:
    msgs = prompts.fill("claim_extract", lang, feedback=feedback)
    return parse_json(llm.chat(msgs, schema=CLAIM_SCHEMA).text).get("claims", [])


def score_claims(claims: list[dict], atoms: dict[str, Atom], nli: NLI, lang: str, eta: float = 0.4) -> list[ScoredClaim]:
    label_words = set(LABELS) | set(LABELS_ZH.values())
    pairs, owner = [], []
    for i, c in enumerate(claims):
        for e in c.get("cite", []):
            if e in atoms:
                pairs.append((render_atom(atoms[e], lang), c["text"]))
                owner.append(i)
    probs = nli(pairs) if pairs else []
    best = [0.0] * len(claims)
    for i, p in zip(owner, probs):
        best[i] = max(best[i], p)
    out = []
    for i, c in enumerate(claims):
        cited = [atoms[e] for e in c.get("cite", []) if e in atoms]
        sym = symbolic_ok(c["text"], cited, label_words)
        out.append(ScoredClaim(c["text"], c.get("cite", []), sym, best[i], eta * sym + (1 - eta) * best[i]))
    return out


def names_root_and_label(text: str, root_line, label: str, lang: str) -> bool:
    has_line = root_line is None or bool(re.search(rf"(?:line\s*{root_line}\b|第\s*{root_line}\s*行)", text, re.I))
    names = [label, LABELS_ZH[label]] if lang == "zh" else [label]
    return has_line and any(n.lower() in text.lower() for n in names)
