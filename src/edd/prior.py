"""Evidence prior g(y | E) proportional to exp(w_y . phi(E) / T_g), renormalised over
the feasible set. Weights: L2-regularised multinomial logistic regression on the
PyMETA training split; T_g: fitted on the development split by minimising NLL."""
from __future__ import annotations

import ast
import csv
import json
import re
from pathlib import Path

import numpy as np
import yaml

from .evidence import Evidence
from .labels import LABELS

PRIOR_DIR = Path(__file__).resolve().parents[2] / "prior"


def feature_names(path: Path = PRIOR_DIR / "features.yaml") -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [ft["name"] for ft in yaml.safe_load(f)["features"]]


def static_feature_names(path: Path = PRIOR_DIR / "features.yaml") -> set[str]:
    with open(path, encoding="utf-8") as f:
        return {ft["name"] for ft in yaml.safe_load(f)["features"] if ft["kind"] == "static"}


def _ast_flags(code: str) -> dict[str, bool]:
    out = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return out
    depth = 0

    def nest(node, d):
        nonlocal depth
        depth = max(depth, d)
        for ch in ast.iter_child_nodes(node):
            nest(ch, d + isinstance(ch, (ast.If, ast.For, ast.While, ast.With, ast.Try, ast.FunctionDef)))
    nest(tree, 0)
    out["deep_nesting"] = depth >= 4
    builtins_rebound = {"list", "input", "str", "int", "dict", "sum", "max", "min", "len", "print"}
    names_store = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    out["shadowed_builtin"] = bool(names_store & builtins_rebound)
    out["del_statement"] = any(isinstance(n, ast.Delete) for n in ast.walk(tree))
    out["no_output_call"] = not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
                                    for n in ast.walk(tree))
    out["recursive_call"] = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "int" and n.args:
            a = n.args[0]
            if isinstance(a, ast.Call) and isinstance(a.func, ast.Name) and a.func.id == "input":
                out["int_of_split_line"] = True
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
            for side in (n.left, n.right):
                if isinstance(side, ast.Call) and isinstance(side.func, ast.Name) and side.func.id == "input":
                    out["no_int_conversion"] = True
            if isinstance(n.op, ast.Add) and any(isinstance(s, ast.Constant) and isinstance(s.value, str)
                                                 for s in (n.left, n.right)):
                out["str_int_concat"] = out.get("str_int_concat", False) or any(
                    isinstance(s, ast.Name) for s in (n.left, n.right))
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)) \
                and isinstance(n.right, ast.Name):
            out["division_by_input"] = True
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Name):
            out["dict_subscript_unguarded"] = True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "range" and n.args:
            a = n.args[-1]
            if isinstance(a, ast.BinOp) and isinstance(a.op, ast.Add) and isinstance(a.left, ast.Call) \
                    and getattr(a.left.func, "id", "") == "len":
                out["off_by_one_range"] = True
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [al.name for al in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            std = {"math", "sys", "collections", "itertools", "functools", "re", "string", "heapq", "bisect", "random"}
            out["import_nonstd"] = out.get("import_nonstd", False) or any(m.split(".")[0] not in std for m in mods)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Call):
            if getattr(n.func.value.func, "attr", "") in ("sort", "append", "reverse", "extend"):
                out["attribute_on_none_candidate"] = True
    return out


def extract_features(ev: Evidence, code: str, names: list[str]) -> np.ndarray:
    f = dict(ev.facts.flags)
    fa = ev.facts
    f.update(_ast_flags(code) if fa.compiles else {})
    f["parse_ok"] = fa.compiles
    f["mixed_tabs_spaces"] = fa.mixed_tabs
    f["tab_in_source"] = fa.has_tab
    f["inconsistent_dedent"] = any(a.content.get("cls") == "IndentationError" for a in ev.of_kind("parse"))
    f["augassign_on_global"] = fa.flags.get("local_shadows_global", False)
    f["use_before_def_unexecuted"] = bool(ev.of_kind("scope")) and not ev.of_kind("exc")
    f["misspelled_name"] = fa.flags.get("undefined_name_read", False)
    f["input_in_loop_unbounded"] = fa.input_in_unbounded_loop
    f["recursive_call"] = not fa.call_graph_acyclic
    f["recursion_without_base"] = fa.recursion_without_base
    f["print_format_extra"] = bool(re.search(r"print\(\s*['\"][^'\"]*[:：]", code))
    f["list_index_from_input"] = fa.has_subscript and fa.reads_stdin
    f["comparison_chain_suspect"] = False
    sd = [a for a in ev.of_kind("diff") if a.on_sample]
    md = [a for a in ev.of_kind("diff") if a.on_mutated]
    se = [a for a in ev.of_kind("exc") if a.on_sample]
    me = [a for a in ev.of_kind("exc") if a.on_mutated]
    sres = [a for a in ev.of_kind("res") if a.on_sample]
    mres = [a for a in ev.of_kind("res") if a.on_mutated]
    samples = [p for p in ev.probes if p.id.startswith("s")]
    muts = [p for p in ev.probes if p.id.startswith("m")]
    f["sample_all_pass"] = bool(samples) and not (sd or se or sres)
    f["sample_diff"] = bool(sd)
    f["sample_diff_whitespace_only"] = any(re.sub(r"\s+", "", a.content["expected"]) ==
                                           re.sub(r"\s+", "", a.content["actual"]) for a in sd)
    f["sample_timeout"] = any(a.predicate == "Timeout" for a in sres)
    f["mutated_all_pass"] = bool(muts) and not (md or me or mres)
    f["mutated_diff"] = bool(md)
    f["mutated_diff_boundary"] = any(next((p.operator for p in muts if p.id == a.probe), "") in
                                     ("int_small", "empty_or_single") for a in md)
    sample_cls = {a.content["cls"] for a in se}
    only_mut = {a.content["cls"] for a in me} - sample_cls
    for cls, key in [("IndexError", "index"), ("KeyError", "key"), ("ValueError", "value"), ("TypeError", "type"),
                     ("ZeroDivisionError", "zero_division"), ("RecursionError", "recursion"), ("EOFError", "eof")]:
        f[f"mutated_exc_{key}"] = cls in only_mut
    f["mutated_exc_other"] = bool(only_mut - {"IndexError", "KeyError", "ValueError", "TypeError",
                                              "ZeroDivisionError", "RecursionError", "EOFError"})
    f["mutated_timeout"] = any(a.predicate == "Timeout" for a in mres)
    f["unexecuted_branch"] = f["use_before_def_unexecuted"]
    if not ev.static_enabled:
        static = static_feature_names()
        f = {k: (v if k not in static else False) for k, v in f.items()}
    return np.array([float(bool(f.get(n, False))) for n in names])


class EvidencePrior:
    def __init__(self, directory: Path = PRIOR_DIR):
        self.names = feature_names(directory / "features.yaml")
        with open(directory / "weights.csv", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        assert rows[0][1:] == LABELS
        table = {r[0]: np.array([float(x) for x in r[1:]]) for r in rows[1:]}
        self.bias = table["(intercept)"]
        self.W = np.stack([table[n] for n in self.names])          # (46, 14)
        with open(directory / "model.json", encoding="utf-8") as fh:
            self.T = json.load(fh)["temperature"]

    def log_prob(self, ev: Evidence, code: str, feasible: list[str]) -> dict[str, float]:
        phi = extract_features(ev, code, self.names)
        z = (self.bias + phi @ self.W) / self.T
        idx = [LABELS.index(y) for y in feasible]
        zf = z[idx] - np.max(z[idx])
        logp = zf - np.log(np.exp(zf).sum())
        return dict(zip(feasible, logp.tolist()))


def fit(X: np.ndarray, y: np.ndarray, X_dev: np.ndarray, y_dev: np.ndarray, l2: float = 1.0):
    """Fit weights on the training split and the temperature on the development split."""
    from scipy.optimize import minimize_scalar
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=1.0 / l2, max_iter=2000)
    clf.fit(X, y)
    logits = clf.decision_function(X_dev)

    def nll(T):
        z = logits / T
        z = z - z.max(axis=1, keepdims=True)
        return -(z[np.arange(len(y_dev)), y_dev] - np.log(np.exp(z).sum(axis=1))).mean()

    T = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded").x
    return clf, float(T)
