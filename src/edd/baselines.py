"""Prompting baselines: vanilla, structured-diagnosis and evidence-augmented prompting.
All prompts instruct the model not to give a complete corrected program."""
from __future__ import annotations

from . import prompts
from .evidence import Evidence
from .labels import LABELS
from .llm import LLM, parse_json

STRUCT_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": LABELS},
        "root_line": {"type": "integer"},
        "cause": {"type": "string"},
        "reasoning": {"type": "array", "items": {"type": "string"}},
        "feedback": {"type": "string"},
    },
    "required": ["label", "root_line", "cause", "reasoning", "feedback"],
}
VANILLA_SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": LABELS},
                                                   "feedback": {"type": "string"}},
                  "required": ["label", "feedback"]}


def run_baseline(kind: str, llm: LLM, sub: dict, lang: str, ev: Evidence | None = None,
                 sample_index: int = 0, temperature: float | None = None) -> dict:
    common = dict(q=sub["statement"], c=prompts.numbered(sub["code"]), labels=prompts.label_list(lang))
    if kind == "vanilla":
        msgs, schema = prompts.fill("vanilla", lang, **common), VANILLA_SCHEMA
    elif kind == "structured":
        msgs = prompts.fill("structured", lang, definitions=prompts.label_definitions(lang), **common)
        schema = STRUCT_SCHEMA
    elif kind == "evidence":
        assert ev is not None
        msgs = prompts.fill("evidence", lang, definitions=prompts.label_definitions(lang), r=sub["reference"],
                            evidence=ev.to_json(), **common)
        schema = STRUCT_SCHEMA
    else:
        raise ValueError(kind)
    rep = llm.chat(msgs, schema=schema, sample_index=sample_index, temperature=temperature)
    out = parse_json(rep.text)
    label = out.get("label") if out.get("label") in LABELS else "Logic"
    return {"label": label, "root_line": out.get("root_line"), "feedback": out.get("feedback", ""),
            "latency": rep.latency, "usage": rep.usage}
