"""Multi-error extension: diagnose, apply a minimal patch for the diagnosed error,
re-execute the patched program and diagnose again, for up to R_rep repair rounds.
The limit R_rep is separate from the regeneration limit R of Stage 4."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import prompts
from .diagnose import diagnose
from .llm import parse_json
from .pipeline import EDD

PATCH_SCHEMA = {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}


@dataclass
class RepairTrace:
    labels: list[str] = field(default_factory=list)
    root_lines: list[int | None] = field(default_factory=list)
    programs: list[str] = field(default_factory=list)


def diagnose_all(edd: EDD, sub: dict, max_repairs: int = 3, lang: str = "en") -> RepairTrace:
    tr = RepairTrace()
    code = sub["code"]
    for r in range(max_repairs + 1):
        ev = edd._evidence({**sub, "code": code})
        d = diagnose(edd.llm, edd.prior, edd.constraint, sub["statement"], code, sub["reference"], ev,
                     beta=edd.cfg.beta, lang=lang)
        tr.programs.append(code)
        if d.label == "No Error":
            break
        if d.label not in tr.labels:
            tr.labels.append(d.label)
            tr.root_lines.append(d.root_line)
        if r == max_repairs:
            break
        msgs = prompts.fill("edd_repair", lang, q=sub["statement"], c=prompts.numbered(code),
                            label=d.label, root_line=d.root_line, chain=d.chain)
        patched = parse_json(edd.llm.chat(msgs, schema=PATCH_SCHEMA).text).get("code", "")
        if not patched.strip() or patched.strip() == code.strip():
            break
        code = patched
    if not tr.labels:
        tr.labels = ["No Error"]
    return tr
