"""Stage 3: evidence-constrained rendering of the language-neutral diagnosis."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import prompts
from .diagnose import Diagnosis
from .evidence import Evidence
from .labels import LABELS, LABELS_ZH
from .llm import LLM, parse_json

RENDER_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": LABELS},
        "feedback": {"type": "string"},
        "claims": {"type": "array", "items": {"type": "object", "properties": {
            "text": {"type": "string"}, "cite": {"type": "array", "items": {"type": "string"}}},
            "required": ["text", "cite"]}},
    },
    "required": ["label", "feedback", "claims"],
}
LANG_NAME = {"en": "English", "zh": "简体中文"}
AVOID_HEAD = {"en": "4. The following statements are not supported by the evidence; do not repeat them:\n",
              "zh": "4. 以下陈述没有证据支持，不要重复：\n"}


@dataclass
class Feedback:
    lang: str
    label: str                       # restated label hat-y_lambda (evaluated)
    text: str
    claims: list[dict] = field(default_factory=list)
    rounds: int = 0
    n_extracted: int = 0             # claims in the first rendering, before verification (retention)


def render(llm: LLM, d: Diagnosis, ev: Evidence, statement: str, code: str, lang: str,
           avoid: list[str] | None = None) -> Feedback:
    support = [a.to_json() for a in ev.atoms if a.id in set(d.support) | {c for s in d.chain for c in s["cite"]}]
    msgs = prompts.fill("edd_render", lang, q=statement, c=prompts.numbered(code),
                        diagnosis={"label": d.label if lang == "en" else f"{LABELS_ZH[d.label]} ({d.label})",
                                   "root_line": d.root_line, "chain": [s["statement"] for s in d.chain]},
                        evidence=support, language=LANG_NAME[lang], root_line=d.root_line,
                        avoid=(AVOID_HEAD[lang] + "\n".join(f"- {a}" for a in avoid)) if avoid else "")
    out = parse_json(llm.chat(msgs, schema=RENDER_SCHEMA).text)
    return Feedback(lang, out.get("label", d.label), out.get("feedback", ""), out.get("claims", []))
