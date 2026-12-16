"""Probe construction: the sample inputs of the statement, followed by
type-preserving mutations that the reference solution accepts.

Mutation operators replace an integer by 0, 1, -1 or the largest value allowed
by the statement; replace a string or collection by an empty or single-element
one; extend it to the maximal length allowed by the statement; duplicate, sort
or reverse its elements; and vary whitespace between tokens. Slots after the
sample inputs are filled in round-robin order over the operators with a fixed seed.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .sandbox import Sandbox, normalise_output

INT_RE = re.compile(r"-?\d+")


@dataclass
class Probe:
    id: str               # s1, s2, ... for sample inputs; m1, m2, ... for mutations
    stdin: str
    expected: str         # reference output r(p)
    operator: str = "sample"


def sample_inputs(statement: str) -> list[str]:
    pat = re.compile(r"(?:Sample Input|Input Example|输入样例|样例输入)[ \t]*\d*[ \t]*[:：]?[ \t]*\n(.*?)"
                     r"(?=\n\s*(?:Sample Output|Output Example|输出样例|样例输出))", re.S | re.I)
    return [m.group(1).strip("\n") + "\n" for m in pat.finditer(statement)]


def bounds(statement: str) -> tuple[int, int]:
    """Largest integer value and largest length mentioned in the constraints."""
    nums = [int(x.replace(",", "")) for x in re.findall(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?![\w.])", statement)]
    pow10 = [10 ** int(e) for e in re.findall(r"10\s*\^\s*\{?(\d+)\}?", statement)]
    big = max(nums + pow10 + [100])
    return big, min(big, 1000)


# --- operators: each maps an input text to a mutated text (or None) -----------
def _ints(text, rng):
    return list(INT_RE.finditer(text))


def op_zero(text, rng, big, maxlen):
    ms = _ints(text, rng)
    if not ms:
        return None
    m = rng.choice(ms)
    return text[:m.start()] + rng.choice(["0", "1", "-1"]) + text[m.end():]


def op_max_int(text, rng, big, maxlen):
    ms = _ints(text, rng)
    if not ms:
        return None
    m = rng.choice(ms)
    return text[:m.start()] + str(big) + text[m.end():]


def op_empty(text, rng, big, maxlen):
    lines = text.splitlines()
    multi = [i for i, ln in enumerate(lines) if len(ln.split()) > 1]
    if multi:
        i = rng.choice(multi)
        lines[i] = lines[i].split()[0] if rng.random() < 0.5 else ""
        return "\n".join(lines) + "\n"
    strs = [i for i, ln in enumerate(lines) if ln and not INT_RE.fullmatch(ln.strip())]
    if strs:
        i = rng.choice(strs)
        lines[i] = lines[i][:1] if rng.random() < 0.5 else ""
        return "\n".join(lines) + "\n"
    return None


def op_max_len(text, rng, big, maxlen):
    lines = text.splitlines()
    multi = [i for i, ln in enumerate(lines) if len(ln.split()) > 1]
    if not multi:
        return None
    i = rng.choice(multi)
    toks = lines[i].split()
    lines[i] = " ".join((toks * (maxlen // len(toks) + 1))[:maxlen])
    # keep a leading count consistent when the previous line is a single integer
    if i > 0 and INT_RE.fullmatch(lines[i - 1].strip()) and int(lines[i - 1]) == len(toks):
        lines[i - 1] = str(maxlen)
    return "\n".join(lines) + "\n"


def op_permute(text, rng, big, maxlen):
    lines = text.splitlines()
    multi = [i for i, ln in enumerate(lines) if len(ln.split()) > 1]
    if not multi:
        return None
    i = rng.choice(multi)
    toks = lines[i].split()
    how = rng.choice(["dup", "sort", "rev"])
    if how == "dup":
        toks = [toks[0]] * len(toks)
    elif how == "sort":
        toks = sorted(toks, key=lambda t: (len(t), t))
    else:
        toks = toks[::-1]
    lines[i] = " ".join(toks)
    return "\n".join(lines) + "\n"


def op_whitespace(text, rng, big, maxlen):
    lines = text.splitlines()
    return "\n".join(re.sub(r" +", lambda m: " " * rng.randint(1, 3), ln) + (" " if rng.random() < 0.5 else "")
                     for ln in lines) + "\n"


OPERATORS = [("int_small", op_zero), ("int_max", op_max_int), ("empty_or_single", op_empty),
             ("max_length", op_max_len), ("dup_sort_reverse", op_permute), ("whitespace", op_whitespace)]


def build_probes(statement: str, reference: str, sandbox: Sandbox, budget: int = 8,
                 seed: int = 0, max_tries: int = 60) -> list[Probe]:
    samples = sample_inputs(statement)
    probes, seen = [], set()
    for i, s in enumerate(samples[:budget], 1):
        res = sandbox.run(reference, s)
        exp = normalise_output(res.stdout)
        probes.append(Probe(f"s{i}", s, exp))
        seen.add(exp)
    if not samples:
        return probes
    rng = random.Random(seed)
    big, maxlen = bounds(statement)
    k, tries = 0, 0
    while len(probes) < budget and tries < max_tries:
        name, op = OPERATORS[k % len(OPERATORS)]
        k += 1
        tries += 1
        cand = op(rng.choice(samples), rng, big, maxlen)
        if cand is None:
            continue
        res = sandbox.run(reference, cand)
        if res.status != "ok":                         # the reference must accept the probe
            continue
        exp = normalise_output(res.stdout)
        if exp in seen:                                # same reference output as an earlier probe
            continue
        seen.add(exp)
        probes.append(Probe(f"m{len(probes) - len(samples) + 1}", cand, exp, name))
    return probes
