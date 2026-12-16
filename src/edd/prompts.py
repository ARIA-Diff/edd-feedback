"""Loading and filling the prompt templates in prompts/{en,zh}/."""
from __future__ import annotations

import json
from pathlib import Path
from string import Template

from .labels import LABELS, LABELS_ZH

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
LABEL_CODES = "ABCDEFGHIJKLMN"            # one single-token code per label


def load(name: str, lang: str = "en") -> tuple[str, str]:
    """Returns (system, user) templates; the file separates them by a line 'USER:'."""
    text = (PROMPT_DIR / lang / f"{name}.txt").read_text(encoding="utf-8")
    sys_part, user_part = text.split("\nUSER:\n", 1)
    return sys_part.removeprefix("SYSTEM:\n").strip(), user_part.strip()


def fill(name: str, lang: str = "en", **kw) -> list[dict]:
    system, user = load(name, lang)
    kw = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in kw.items()}
    return [{"role": "system", "content": Template(system).safe_substitute(kw)},
            {"role": "user", "content": Template(user).safe_substitute(kw)}]


def numbered(code: str) -> str:
    return "\n".join(f"{i:>3} | {ln}" for i, ln in enumerate(code.splitlines(), 1))


def label_list(lang: str = "en", coded: bool = False, labels=LABELS) -> str:
    names = [LABELS_ZH[y] + f" ({y})" if lang == "zh" else y for y in labels]
    if coded:
        return "\n".join(f"({LABEL_CODES[LABELS.index(y)]}) {n}" for y, n in zip(labels, names))
    return ", ".join(names)


def label_definitions(lang: str = "en") -> str:
    return (PROMPT_DIR / lang / "label_definitions.txt").read_text(encoding="utf-8").strip()
