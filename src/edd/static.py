"""Static evidence: tokenizer and ast parse, indentation profile, scope analysis
with def-use chains, and the I/O analyser. Also computes the static facts used by
the compatibility rules (rules 25-31) and by the evidence prior."""
from __future__ import annotations

import ast
import builtins
import io
import re
import tokenize
from dataclasses import dataclass, field

from .atoms import Atom

BUILTINS = set(dir(builtins))


@dataclass
class StaticFacts:
    compiles: bool = True
    parse_cls: str | None = None
    reads_stdin: bool = False
    input_calls: int = 0
    input_in_unbounded_loop: bool = False
    has_tab: bool = False
    mixed_tabs: bool = False
    scope_binds_and_reads: bool = False        # some local scope binds a name it also reads
    all_reads_definitely_assigned: bool = True
    call_graph_acyclic: bool = True
    recursion_without_base: bool = False
    has_subscript: bool = False
    has_pop: bool = False
    has_pop_remove: bool = False
    has_del: bool = False
    flags: dict[str, bool] = field(default_factory=dict)   # further binary features for the prior


class _Counter:
    def __init__(self):
        self.n = 0

    def __call__(self, prefix="e"):
        self.n += 1
        return f"{prefix}{self.n}"


def parse_atoms(code: str, new_id) -> tuple[list[Atom], ast.Module | None, StaticFacts]:
    facts = StaticFacts(has_tab="\t" in code)
    atoms: list[Atom] = []
    try:
        tree = ast.parse(code)
        compile(code, "<student>", "exec")
    except SyntaxError as e:
        facts.compiles, facts.parse_cls = False, type(e).__name__
        atoms.append(Atom(new_id(), "parse", "ParseFail", e.lineno,
                          content={"cls": type(e).__name__, "msg": e.msg, "col": e.offset}))
        if isinstance(e, IndentationError):
            atoms += indent_atoms(code, new_id, facts)
            if "unindent" in (e.msg or "") or "dedent" in (e.msg or ""):
                atoms.append(Atom(new_id(), "indent", "Dedent", e.lineno,
                                  content={"detail": "does not match any outer indentation level"}))
        return atoms, None, facts
    atoms += indent_atoms(code, new_id, facts)
    return atoms, tree, facts


def indent_atoms(code: str, new_id, facts: StaticFacts) -> list[Atom]:
    atoms = []
    for i, line in enumerate(code.splitlines(), 1):
        lead = re.match(r"[ \t]*", line).group(0)
        if "\t" in lead and " " in lead:
            facts.mixed_tabs = True
            atoms.append(Atom(new_id(), "indent", "MixedTabs", i, content={"detail": "mixes tabs and spaces"}))
    return atoms


class _ScopeVisitor(ast.NodeVisitor):
    """Builds per-scope bound and read names, the call graph and a conservative
    definite-assignment check (a name read before an assignment on some path)."""

    def __init__(self):
        self.scopes = []           # (name, bound set, read list[(name, line)], globals)
        self.calls = {}            # function -> called user functions
        self.funcs = set()
        self.cur = None
        self.module_bound = set()
        self.facts = StaticFacts()

    def visit_FunctionDef(self, node):
        self.funcs.add(node.name)
        self.module_bound.add(node.name) if self.cur is None else None
        prev = self.cur
        bound = {a.arg for a in node.args.args + node.args.kwonlyargs}
        if node.args.vararg:
            bound.add(node.args.vararg.arg)
        if node.args.kwarg:
            bound.add(node.args.kwarg.arg)
        self.cur = (node.name, bound, [], set())
        self.scopes.append(self.cur)
        self.calls.setdefault(node.name, set())
        for stmt in node.body:
            self.visit(stmt)
        self.cur = prev

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Global(self, node):
        if self.cur is not None:
            self.cur[3].update(node.names)

    visit_Nonlocal = visit_Global

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            (self.cur[1] if self.cur is not None and node.id not in self.cur[3] else self.module_bound).add(node.id)
        elif isinstance(node.ctx, ast.Load):
            if self.cur is not None:
                self.cur[2].append((node.id, node.lineno))
        elif isinstance(node.ctx, ast.Del):
            self.facts.has_del = True

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Name) and self.cur is not None and node.target.id not in self.cur[3]:
            self.cur[2].append((node.target.id, node.lineno))
            self.cur[1].add(node.target.id)
        self.generic_visit(node)

    def visit_Call(self, node):
        f = node.func
        if isinstance(f, ast.Name):
            if f.id == "input":
                self.facts.reads_stdin = True
                self.facts.input_calls += 1
            if self.cur is not None:
                self.calls[self.cur[0]].add(f.id)
        elif isinstance(f, ast.Attribute):
            if f.attr in ("readline", "readlines", "read") and isinstance(f.value, ast.Attribute) \
                    and getattr(f.value, "attr", "") == "stdin":
                self.facts.reads_stdin = True
            if f.attr in ("pop", "popitem"):
                self.facts.has_pop = True
                self.facts.has_pop_remove = True
            if f.attr == "remove":
                self.facts.has_pop_remove = True
        self.generic_visit(node)

    def visit_Subscript(self, node):
        self.facts.has_subscript = True
        self.generic_visit(node)

    def visit_Delete(self, node):
        self.facts.has_del = True
        self.generic_visit(node)

    def visit_While(self, node):
        if isinstance(node.test, ast.Constant) and node.test.value is True:
            if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "input"
                   for n in ast.walk(node)):
                self.facts.input_in_unbounded_loop = True
            if not any(isinstance(n, (ast.Break, ast.Return)) for n in ast.walk(node)):
                self.facts.flags["while_true_no_break"] = True
        self.generic_visit(node)


def _definitely_assigned(tree: ast.Module) -> tuple[bool, list[tuple[str, int]]]:
    """Conservative check: every name read at module level or in a function is a
    built-in, a parameter, or assigned on every path before the read. Assignments
    inside if/for/while/try bodies do not count as definite."""
    problems = []

    def walk_block(stmts, assigned: set, scope_globals: set):
        for st in stmts:
            for n in ast.walk(st) if not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else []:
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                    if n.id not in assigned and n.id not in BUILTINS and n.id not in scope_globals:
                        if not _assigned_earlier_in_stmt(st, n):
                            problems.append((n.id, n.lineno))
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assigned.add(st.name)
            elif isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Import, ast.ImportFrom)):
                for n in ast.walk(st):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        assigned.add(n.id)
                    if isinstance(n, ast.alias):
                        assigned.add((n.asname or n.name).split(".")[0])
            elif isinstance(st, ast.With):
                for item in st.items:
                    if isinstance(item.optional_vars, ast.Name):
                        assigned.add(item.optional_vars.id)

    module_assigned: set = set()
    walk_block(tree.body, module_assigned, set())
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        glob = {g for n in ast.walk(fn) if isinstance(n, (ast.Global, ast.Nonlocal)) for g in n.names}
        local_store = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        # names not stored locally resolve to the module scope at call time
        outer = {n for n in module_assigned if n not in local_store} | glob
        walk_block(fn.body, set(params), outer)
    return (not problems), problems


def _assigned_earlier_in_stmt(st, name_node) -> bool:
    # comprehension targets and for-loop targets bound within the same statement
    for n in ast.walk(st):
        if isinstance(n, ast.comprehension):
            for t in ast.walk(n.target):
                if isinstance(t, ast.Name) and t.id == name_node.id:
                    return True
        if isinstance(n, (ast.For, ast.AsyncFor)):
            for t in ast.walk(n.target):
                if isinstance(t, ast.Name) and t.id == name_node.id:
                    return True
        if isinstance(n, ast.Lambda) and name_node.id in {a.arg for a in n.args.args}:
            return True
        if isinstance(n, ast.NamedExpr) and n.target.id == name_node.id:
            return True
        if isinstance(n, ast.ExceptHandler) and n.name == name_node.id:
            return True
    return False


def _cyclic(calls: dict[str, set[str]]) -> tuple[bool, set[str]]:
    funcs = set(calls)
    color = {f: 0 for f in funcs}
    on_cycle = set()

    def dfs(f, stack):
        color[f] = 1
        stack.append(f)
        for g in calls[f] & funcs:
            if color[g] == 1:
                on_cycle.update(stack[stack.index(g):])
            elif color[g] == 0:
                dfs(g, stack)
        stack.pop()
        color[f] = 2

    for f in funcs:
        if color[f] == 0:
            dfs(f, [])
    return bool(on_cycle), on_cycle


def expected_input_lines(statement: str) -> int | None:
    """Number of input lines in the statement's input format, from its first sample."""
    m = re.search(r"(?:Sample Input|Input Example|输入样例|样例输入)[^\n]*\n(.*?)(?:\n\s*\n|Sample Output|Output Example|输出样例|样例输出)",
                  statement, re.S | re.I)
    return len([ln for ln in m.group(1).strip().splitlines() if ln.strip()]) if m else None


def static_atoms(code: str, statement: str) -> tuple[list[Atom], StaticFacts]:
    new_id = _Counter()
    atoms, tree, facts = parse_atoms(code, new_id)
    if tree is None:
        return atoms, facts
    v = _ScopeVisitor()
    v.facts = facts
    v.visit(tree)
    for name, bound, reads, _glob in v.scopes:
        local_reads = [(n, ln) for n, ln in reads if n in bound]
        if local_reads:
            facts.scope_binds_and_reads = True
        for n, ln in local_reads:
            if n in v.module_bound:
                atoms.append(Atom(new_id(), "scope", "Shadow", ln,
                                  content={"name": n, "function": name,
                                           "detail": f"is assigned inside {name}, so it is local to {name} and hides the global {n}"}))
                facts.flags["local_shadows_global"] = True
                break
    ok, problems = _definitely_assigned(tree)
    facts.all_reads_definitely_assigned = ok and not facts.has_del
    for n, ln in problems[:3]:
        atoms.append(Atom(new_id(), "scope", "UseBeforeDef", ln,
                          content={"name": n, "detail": "may be read before it is assigned"}))
        if not any(n == b for s in v.scopes for b in s[1]) and n not in v.module_bound:
            facts.flags["undefined_name_read"] = True
    cyc, on_cycle = _cyclic(v.calls)
    facts.call_graph_acyclic = not cyc
    if cyc:
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in on_cycle]:
            returns = [r for r in ast.walk(fn) if isinstance(r, ast.Return)]
            base = any(not any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in on_cycle
                               for c in ast.walk(r)) for r in returns)
            if not base:
                facts.recursion_without_base = True
    exp = expected_input_lines(statement)
    if exp is not None and not facts.input_in_unbounded_loop and facts.input_calls != exp:
        atoms.append(Atom(new_id(), "io", "InputArity", None,
                          content={"calls": facts.input_calls, "expected": exp}))
        facts.flags["input_arity_mismatch"] = True
    return atoms, facts


def code_tokens(code: str) -> set[str]:
    """Identifiers and literals of the program, used by the symbolic claim check."""
    out = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type in (tokenize.NAME, tokenize.NUMBER, tokenize.STRING):
                out.add(tok.string.strip("'\""))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out.update(re.findall(r"[A-Za-z_]\w*|\d+", code))
    return out
