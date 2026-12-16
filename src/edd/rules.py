"""Compatibility constraint C(y, E): the 31 rules of rules/compatibility_rules.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .evidence import Evidence
from .labels import LABELS, exception_label, parse_label

DEFAULT_RULES = Path(__file__).resolve().parents[2] / "rules" / "compatibility_rules.yaml"
RULE_5_18 = {"NameError", "UnboundLocalError", "TypeError", "KeyError", "IndexError", "RecursionError",
             "EOFError", "ValueError", "AttributeError", "ZeroDivisionError", "RuntimeError", "MemoryError",
             "ModuleNotFoundError", "ImportError"}


@dataclass
class FeasibleSet:
    labels: list[str]
    fired: list[int]
    fallback: bool          # True if the rules left no label and C was dropped

    @property
    def singleton(self) -> bool:
        return len(self.labels) == 1


class Constraint:
    def __init__(self, path: Path | str = DEFAULT_RULES):
        with open(path, encoding="utf-8") as f:
            spec = yaml.safe_load(f)
        self.rules = spec["rules"]
        assert len(self.rules) == 31

    # -- facts about the evidence -------------------------------------------
    @staticmethod
    def _sample_exc(ev: Evidence) -> list[str]:
        return [a.content["cls"] for a in ev.of_kind("exc") if a.on_sample]

    @staticmethod
    def _mutated_labels(ev: Evidence) -> set[str]:
        return {exception_label(a.content["cls"]) for a in ev.of_kind("exc") if a.on_mutated}

    def holds(self, cond, ev: Evidence) -> bool:
        f = ev.facts
        sample_exc = self._sample_exc(ev)
        sample_res = [a.predicate for a in ev.of_kind("res") if a.on_sample]
        sample_diff = [a for a in ev.of_kind("diff") if a.on_sample]
        if isinstance(cond, dict) and "sample_exception" in cond:
            want = cond["sample_exception"]
            want = set(want) if isinstance(want, list) else {want}
            if "__other__" in want:
                return any(c not in RULE_5_18 for c in sample_exc)
            if "RuntimeError" in want:
                return "RuntimeError" in sample_exc
            return any(c in want for c in sample_exc)
        parse = ev.of_kind("parse")
        table = {
            "parse_tab_error": lambda: bool(parse) and parse_label(parse[0].content["cls"]) == "Tab",
            "parse_indentation_error": lambda: bool(parse) and parse_label(parse[0].content["cls"]) == "Indentation",
            "parse_syntax_error": lambda: bool(parse) and parse_label(parse[0].content["cls"]) == "Syntax",
            "compiles": lambda: f.compiles,
            "sample_exceptions_differ": lambda: len(set(sample_exc)) > 1,
            "sample_exception_after_mismatch": lambda: bool(sample_exc) and bool(sample_diff),
            "sample_memory_kill": lambda: "MemoryKill" in sample_res,
            "sample_stack_overflow": lambda: "StackOverflow" in sample_res,
            "sample_timeout_no_exception": lambda: "Timeout" in sample_res and not sample_exc,
            "sample_diff_no_exception": lambda: bool(sample_diff) and not sample_exc and not sample_res,
            "no_stdin_read": lambda: f.compiles and not f.reads_stdin,
            "no_scope_binds_and_reads": lambda: f.compiles and not f.scope_binds_and_reads,
            "all_reads_definitely_assigned": lambda: f.compiles and f.all_reads_definitely_assigned,
            "call_graph_acyclic": lambda: f.compiles and f.call_graph_acyclic,
            "no_subscript_no_pop_remove": lambda: f.compiles and not f.has_subscript and not f.has_pop_remove,
            "no_subscript_no_pop": lambda: f.compiles and not f.has_subscript and not f.has_pop,
            "no_tab_character": lambda: not f.has_tab,
        }
        return table[cond]()

    def _admitted(self, rule, ev: Evidence) -> set[str]:
        fs = rule["feasible"]
        M = self._mutated_labels(ev)
        if fs in ("union_of_5_18", "as_5_18"):
            return {exception_label(c) for c in self._sample_exc(ev)} | M
        if isinstance(fs, dict):
            return set(LABELS) - set(fs.get("except", []))
        out = set()
        for y in fs:
            out |= M if y == "M" else {y}
        return out

    def feasible(self, ev: Evidence) -> FeasibleSet:
        allowed, fired = set(LABELS), []
        sample_exc = set(self._sample_exc(ev))
        for r in self.rules:
            if not ev.static_enabled and r["basis"] == "static":
                continue        # rules 25-31 rest on static analysis
            if not self.holds(r["condition"], ev):
                continue
            fired.append(r["id"])
            if 5 <= r["id"] <= 18 and len(sample_exc) > 1:
                continue        # rule 19 takes the union over the classes observed
            allowed &= self._admitted(r, ev)
        labels = [y for y in LABELS if y in allowed]
        if not labels:
            return FeasibleSet(list(LABELS), fired, True)
        return FeasibleSet(labels, fired, False)
