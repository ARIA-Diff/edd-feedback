"""Executed inside the sandbox: runs one program on one input and writes a JSON
record of the outcome to a report file (stdout and stderr belong to the program).

usage: python _runner.py <program.py> <recursion_limit> <report.json>
"""
import io
import json
import sys
import traceback


def snapshot(frame):
    out = {}
    for k, v in frame.f_locals.items():
        if k.startswith("__"):
            continue
        try:
            r = repr(v)
        except Exception:
            r = "<unrepresentable>"
        out[k] = r if len(r) <= 80 else r[:77] + "..."
    return out


def main():
    path, rec_limit = sys.argv[1], int(sys.argv[2])
    report = open(sys.argv[3], "w", encoding="utf-8")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    rec = {"status": "ok"}
    try:
        code = compile(src, "<student>", "exec")
    except SyntaxError as e:          # includes IndentationError and TabError
        rec = {"status": "parse", "cls": type(e).__name__, "msg": e.msg, "line": e.lineno, "col": e.offset}
        report.write(json.dumps(rec))
        report.close()
        return
    sys.setrecursionlimit(rec_limit)
    import random
    import time
    random.seed(0)                       # fixed random seed
    t0 = 1735689600.0                    # fixed clock: 2025-01-01 00:00:00 UTC
    time.time = lambda: t0
    time.time_ns = lambda: int(t0 * 1e9)
    g = {"__name__": "__main__", "__builtins__": __builtins__}
    try:
        exec(code, g)
    except SystemExit:
        pass
    except BaseException as e:      # noqa: BLE001 - every uncaught exception is evidence
        tb = e.__traceback__
        frames = [f for f in traceback.extract_tb(tb) if f.filename == "<student>"]
        last = None
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == "<student>":
                last = tb
            tb = tb.tb_next
        rec = {"status": "exc", "cls": type(e).__name__, "msg": str(e)[:200],
               "line": frames[-1].lineno if frames else None,
               "func": frames[-1].name if frames else None,
               "depth": len(frames),
               "vars": snapshot(last.tb_frame) if last is not None else {}}
    sys.stdout.flush()
    report.write(json.dumps(rec))
    report.close()


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", newline="\n")
    main()
