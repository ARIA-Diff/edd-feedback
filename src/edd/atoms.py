"""Evidence atoms (Definition 1 and Table 1 of the paper)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

KINDS = ("parse", "indent", "scope", "io", "exc", "state", "res", "diff", "pass")
PROVENANCE = {"parse": "sta", "indent": "sta", "scope": "sta", "io": "sta",
              "exc": "dyn", "state": "dyn", "res": "dyn", "diff": "dif", "pass": "dif"}


@dataclass
class Atom:
    id: str
    kind: str
    predicate: str
    line: int | None = None
    probe: str | None = None          # probe id, e.g. "s1" (sample) or "m3" (mutated)
    content: dict[str, Any] = field(default_factory=dict)

    @property
    def provenance(self) -> str:
        return PROVENANCE[self.kind]

    @property
    def on_sample(self) -> bool:
        return self.probe is not None and self.probe.startswith("s")

    @property
    def on_mutated(self) -> bool:
        return self.probe is not None and self.probe.startswith("m")

    def to_json(self) -> dict:
        d = asdict(self)
        d["provenance"] = self.provenance
        return {k: v for k, v in d.items() if v not in (None, {}, [])}


def render_atom(a: Atom, lang: str = "en") -> str:
    """Template rendering rho_lambda(e) used as the NLI premise."""
    c = a.content
    if lang == "zh":
        t = {
            "parse": lambda: f"第 {a.line} 行在解析时出现 {c.get('cls')}：{c.get('msg', '')}",
            "indent": lambda: f"第 {a.line} 行的缩进{c.get('detail', '不一致')}",
            "scope": lambda: f"名称 {c.get('name')} 在第 {a.line} 行{c.get('detail', '')}",
            "io": lambda: f"程序调用 input() {c.get('calls')} 次，题目输入格式需要 {c.get('expected')} 行",
            "exc": lambda: f"在输入 {a.probe} 上，第 {a.line} 行抛出 {c.get('cls')}：{c.get('msg', '')}",
            "state": lambda: f"在第 {a.line} 行，变量取值为 {c.get('vars')}",
            "res": lambda: f"在输入 {a.probe} 上发生资源限制事件 {a.predicate}",
            "diff": lambda: f"在输入 {a.probe} 上，期望输出 {c.get('expected')!r}，实际输出 {c.get('actual')!r}",
            "pass": lambda: "所有测试输入的输出都与参考答案一致",
        }
    else:
        t = {
            "parse": lambda: f"Parsing fails at line {a.line} with {c.get('cls')}: {c.get('msg', '')}",
            "indent": lambda: f"The indentation of line {a.line} is {c.get('detail', 'inconsistent')}",
            "scope": lambda: f"The name {c.get('name')} at line {a.line} {c.get('detail', '')}",
            "io": lambda: f"The program calls input() {c.get('calls')} times; the input format has {c.get('expected')} lines",
            "exc": lambda: f"On input {a.probe}, line {a.line} raises {c.get('cls')}: {c.get('msg', '')}",
            "state": lambda: f"At line {a.line}, the variables have the values {c.get('vars')}",
            "res": lambda: f"On input {a.probe}, the resource limit event {a.predicate} occurs",
            "diff": lambda: f"On input {a.probe}, the expected output is {c.get('expected')!r} and the actual output is {c.get('actual')!r}",
            "pass": lambda: "All probe outputs agree with the reference solution",
        }
    return t[a.kind]().strip()
