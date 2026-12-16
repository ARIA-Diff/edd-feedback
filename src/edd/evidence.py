"""Stage 1: program evidence extraction (Algorithm 1, lines 1-7)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .atoms import Atom
from .probes import Probe, build_probes, sample_inputs
from .sandbox import Sandbox, normalise_output
from .static import StaticFacts, static_atoms


@dataclass
class Evidence:
    atoms: list[Atom]
    facts: StaticFacts
    probes: list[Probe] = field(default_factory=list)
    static_enabled: bool = True          # False in the ablation without static evidence

    def by_id(self) -> dict[str, Atom]:
        return {a.id: a for a in self.atoms}

    def of_kind(self, *kinds) -> list[Atom]:
        return [a for a in self.atoms if a.kind in kinds]

    def to_json(self) -> list[dict]:
        return [a.to_json() for a in self.atoms]


def extract(code: str, statement: str, reference: str, sandbox: Sandbox,
            n_probes: int = 8, seed: int = 0, probes: list[Probe] | None = None) -> Evidence:
    atoms, facts = static_atoms(code, statement)
    ev = Evidence(atoms, facts)
    if not facts.compiles:
        return ev
    if n_probes < 0:                       # sample inputs only (sensitivity analysis)
        n_probes = len(sample_inputs(statement))
    ev.probes = probes if probes is not None else build_probes(statement, reference, sandbox, n_probes, seed)
    n = len(atoms)

    def new_id():
        nonlocal n
        n += 1
        return f"e{n}"

    all_pass = bool(ev.probes)
    for p in ev.probes:
        res = sandbox.run(code, p.stdin)
        if res.status == "exc":
            if res.cls == "RecursionError":
                ev.atoms.append(Atom(new_id(), "res", "DepthExceeded", res.line, p.id, {"depth": res.depth}))
            ev.atoms.append(Atom(new_id(), "exc", "Raises", res.line, p.id,
                                 {"cls": res.cls, "msg": res.msg, "input": p.stdin}))
            if res.vars:
                ev.atoms.append(Atom(new_id(), "state", "VarAt", res.line, p.id, {"vars": res.vars}))
            all_pass = False
        elif res.status in ("timeout", "memory", "crash"):
            pred = {"timeout": "Timeout", "memory": "MemoryKill", "crash": "StackOverflow"}[res.status]
            ev.atoms.append(Atom(new_id(), "res", pred, None, p.id, {"input": p.stdin}))
            all_pass = False
        else:
            actual = normalise_output(res.stdout)
            if actual != p.expected:
                ev.atoms.append(Atom(new_id(), "diff", "OutMismatch", None, p.id,
                                     {"input": p.stdin, "expected": p.expected, "actual": actual}))
                all_pass = False
    if all_pass:
        ev.atoms.append(Atom(new_id(), "pass", "AllProbesPass", content={"n_probes": len(ev.probes)}))
    return ev
