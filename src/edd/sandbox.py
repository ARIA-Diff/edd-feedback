"""Isolated execution of a program on one input.

In the experiments every probe ran in the Docker image of docker/Dockerfile
(CPython 3.11, no network, 2 s wall clock, 256 MB, recursion limit 1000).
`Sandbox(mode="local")` runs the same runner in a subprocess with the same limits
where the operating system supports them; it is meant for development only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

RUNNER = Path(__file__).with_name("_runner.py")


@dataclass
class RunResult:
    status: str                       # ok | parse | exc | timeout | memory | crash
    stdout: str = ""
    cls: str | None = None
    msg: str | None = None
    line: int | None = None
    depth: int | None = None
    vars: dict = field(default_factory=dict)


@dataclass
class Sandbox:
    mode: str = "docker"              # docker | local
    image: str = "edd-sandbox:py3.11"
    time_limit: float = 2.0
    memory_mb: int = 256
    recursion_limit: int = 1000

    def run(self, code: str, stdin: str) -> RunResult:
        with tempfile.TemporaryDirectory() as tmp:
            prog = Path(tmp, "prog.py")
            prog.write_text(code, encoding="utf-8")
            if self.mode == "docker":
                return self._run_docker(tmp, stdin)
            return self._run_local(prog, stdin)

    # ------------------------------------------------------------------
    def _env(self):
        # fixed hash seed and clock make every atom reproducible (Proposition 3)
        return {"PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8", "TZ": "UTC",
                "PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}

    def _finish(self, proc_out: str, report: str, returncode: int, timed_out: bool) -> RunResult:
        if timed_out:
            return RunResult("timeout", proc_out)
        if not report:
            # killed without a report: memory limit (137 under Docker) or interpreter crash
            return RunResult("memory" if returncode in (137, -9) else "crash", proc_out)
        rec = json.loads(report)
        return RunResult(rec.pop("status"), proc_out, **{k: rec.get(k) for k in ("cls", "msg", "line", "depth")},
                         vars=rec.get("vars", {}))

    def _run_local(self, prog: Path, stdin: str) -> RunResult:
        report_path = prog.with_name("report.json")
        kwargs = dict(input=stdin.encode(), capture_output=True, timeout=self.time_limit, env=self._env())
        if sys.platform != "win32":
            import resource
            lim = self.memory_mb * 1024 * 1024
            kwargs["preexec_fn"] = lambda: resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        cmd = [sys.executable, "-I", str(RUNNER), str(prog), str(self.recursion_limit), str(report_path)]
        timed_out, out, rc = False, "", 0
        try:
            p = subprocess.run(cmd, **kwargs)
            out, rc = p.stdout.decode("utf-8", "replace"), p.returncode
        except subprocess.TimeoutExpired as e:
            timed_out, out = True, (e.stdout or b"").decode("utf-8", "replace")
        report = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
        return self._finish(out, report, rc, timed_out)

    def _run_docker(self, tmp: str, stdin: str) -> RunResult:
        cmd = ["docker", "run", "--rm", "-i", "--network=none", f"--memory={self.memory_mb}m",
               "--memory-swap", f"{self.memory_mb}m", "--pids-limit=64", "--read-only", "--tmpfs", "/tmp:size=1m",
               "-v", f"{tmp}:/work:ro", self.image,
               "sh", "-c", f"python /opt/edd/_runner.py /work/prog.py {self.recursion_limit} /tmp/report;"
                           " rc=$?; echo; echo '@@REPORT@@'; cat /tmp/report; exit $rc"]
        timed_out, out, rc = False, "", 0
        try:
            p = subprocess.run(cmd, input=stdin.encode(), capture_output=True, timeout=self.time_limit + 1.5)
            out, rc = p.stdout.decode("utf-8", "replace"), p.returncode
        except subprocess.TimeoutExpired as e:
            timed_out, out = True, (e.stdout or b"").decode("utf-8", "replace")
        report = ""
        if "@@REPORT@@" in out:
            out, report = out.rsplit("@@REPORT@@", 1)
            out, report = out[:-1], report.strip()
        return self._finish(out, report, rc, timed_out)


def normalise_output(s: str) -> str:
    """Whitespace normalisation applied before comparing with the reference output."""
    return "\n".join(line.rstrip() for line in s.strip().splitlines())
