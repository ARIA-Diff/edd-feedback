"""Run one experiment configuration and write predictions in the release format.

  python scripts/run.py configs/experiments/main.yaml --out runs/main
  python scripts/run.py configs/experiments/main.yaml --backbone gpt-4o --configuration edd --limit 20

Predictions go to <out>/predictions/<backbone>_<configuration>.csv with the columns
submission_id, pred_en, pred_zh; full records (diagnosis, feedback, claims, latency)
go to <out>/records/<backbone>_<configuration>.jsonl. Ablation variants and
sensitivity settings are written as <backbone>_edd-<variant>.csv, stability samples as
<backbone>_<configuration>_T<temperature>_r<repetition>_k<sample>.csv, and the
multi-error run as <backbone>_edd-multi.csv with the columns pred_single and pred_repair.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edd.baselines import run_baseline  # noqa: E402
from edd.data import check_test_split, load_falconcode, load_pymeta, load_pymeta_expert  # noqa: E402
from edd.evidence import extract  # noqa: E402
from edd.llm import LLM, Backbone  # noqa: E402
from edd.pipeline import EDD, EDDConfig  # noqa: E402
from edd.prior import EvidencePrior  # noqa: E402
from edd.repair import diagnose_all  # noqa: E402
from edd.rules import Constraint  # noqa: E402
from edd.sandbox import Sandbox  # noqa: E402
from edd.verify import NLI  # noqa: E402


def load_yaml(p):
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def edd_job(llm, nli, sandbox, cfg: EDDConfig, langs, prior_argmax: bool = False):
    if prior_argmax:                      # evidence only: argmax of the prior over the feasible set
        con, prior = Constraint(), EvidencePrior()

        def job(s):
            ev = extract(s["code"], s["statement"], s["reference"], sandbox, cfg.n_probes)
            fs = con.feasible(ev)
            lp = prior.log_prob(ev, s["code"], fs.labels)
            y = max(lp, key=lp.get)
            return s["submission_id"], {lg: y for lg in langs}, {"label": y, "feasible": fs.labels}
        return job
    edd = EDD(llm, nli, sandbox, cfg)

    def job(s):
        r = edd.run(s)
        return s["submission_id"], {lg: r.feedback[lg].label for lg in langs}, {
            "label": r.label, "diagnosis": r.diagnosis, "feasible": r.feasible, "fallback": r.fallback,
            "root_line": r.diagnosis.get("root_line"),
            "feedback": {lg: r.feedback[lg].__dict__ for lg in langs},
            "latency": r.latency, "llm_calls": r.llm_calls}
    return job


def baseline_job(kind, llm, sandbox, n_probes, langs):
    def job(s):
        ev = extract(s["code"], s["statement"], s["reference"], sandbox, n_probes) if kind == "evidence" else None
        outs = {lg: run_baseline(kind, llm, s, lg, ev) for lg in langs}
        return s["submission_id"], {lg: o["label"] for lg, o in outs.items()}, outs
    return job


def execute(job, subs, out: Path, name: str, langs, concurrency: int):
    with ThreadPoolExecutor(concurrency) as pool:
        results = list(tqdm(pool.map(job, subs), total=len(subs), desc=name))
    rows = [{"submission_id": sid, **{f"pred_{lg}": lab[lg] for lg in langs}} for sid, lab, _ in results]
    pd.DataFrame(rows).to_csv(out / "predictions" / f"{name}.csv", index=False)
    with open(out / "records" / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for sid, _, rec in results:
            f.write(json.dumps({"submission_id": sid, **rec}, ensure_ascii=False, default=str) + "\n")


def load_split(exp, split, limit):
    if exp["dataset"] == "pymeta":
        df = load_pymeta(split)
        if split == "test":
            check_test_split(df)
    elif exp["dataset"] == "pymeta_expert":
        df = load_pymeta_expert()
    else:
        df = load_falconcode()
    return (df.head(limit) if limit else df).to_dict("records")


def proportional_subset(subs, size, seed=0):
    """Submissions sampled in proportion to the label distribution (largest remainder)."""
    rng = np.random.default_rng(seed)
    by = {}
    for s in subs:
        by.setdefault(s["gold_label"], []).append(s)
    quota = {y: size * len(v) / len(subs) for y, v in by.items()}
    n = {y: int(q) for y, q in quota.items()}
    for y in sorted(quota, key=lambda y: quota[y] - n[y], reverse=True)[: size - sum(n.values())]:
        n[y] += 1
    out = []
    for y, v in by.items():
        out += [v[i] for i in sorted(rng.choice(len(v), n[y], replace=False))]
    return sorted(out, key=lambda s: s["submission_id"])


def make_llm(bb, spec, decoding, temperature=None, sample_index=0):
    return LLM(Backbone(bb, spec["model"], spec.get("base_url"), spec["api_key_env"], spec["json_mode"]),
               temperature=decoding["temperature"] if temperature is None else temperature,
               seed=decoding["seed"], sample_index=sample_index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--backbone")
    ap.add_argument("--configuration")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    exp = load_yaml(args.experiment)
    default = load_yaml(ROOT / "configs" / "default.yaml")
    bbs = load_yaml(ROOT / "configs" / "backbones.yaml")
    sandbox = Sandbox(**default["sandbox"])
    langs = exp["languages"]
    base_cfg = {**default["edd"], "languages": tuple(langs)}
    dec, conc = default["decoding"], default["decoding"]["concurrency"]
    mode = exp.get("mode", "standard")
    nli = None

    for split in exp.get("splits", [exp.get("split", "test")]):
        subs = load_split(exp, split, args.limit)
        out = Path(args.out) / split if "splits" in exp else Path(args.out)
        (out / "predictions").mkdir(parents=True, exist_ok=True)
        (out / "records").mkdir(parents=True, exist_ok=True)
        all_bbs = exp.get("backbones") or sorted({b for r in exp["runs"].values() for b in r["backbones"]})
        for bb in [args.backbone] if args.backbone else all_bbs:
            spec = bbs[bb]
            llm = make_llm(bb, spec, dec)
            nli = nli or NLI(default["nli"]["verifier"])
            jobs = {}

            if mode == "stability":                                       # Table 4 Stab, Figure 6a
                st = default["stability"]
                subset = proportional_subset(subs, st["subset_size"])
                pd.DataFrame({"submission_id": [s["submission_id"] for s in subset]}).to_csv(
                    out / "stability_subset.csv", index=False)
                for run in exp["runs"].values():
                    if bb not in run["backbones"]:
                        continue
                    for cfg in ([args.configuration] if args.configuration else exp["configurations"]):
                        for temp in run["temperatures"]:
                            for rep in range(run["repetitions"]):
                                for k in range(st["k"]):
                                    lk = make_llm(bb, spec, dec, temperature=temp, sample_index=rep * st["k"] + k + 1)
                                    lr = run["languages"]
                                    job = (edd_job(lk, nli, sandbox, EDDConfig(**{**base_cfg, "languages": tuple(lr)}), lr)
                                           if cfg == "edd" else baseline_job(cfg, lk, sandbox, base_cfg["n_probes"], lr))
                                    name = f"{bb}_{cfg}_T{temp}_r{rep}_k{k}"
                                    if not (out / "predictions" / f"{name}.csv").exists():
                                        execute(job, subset, out, name, lr, conc)
                continue

            if mode == "multi_error":                                     # Table 12
                edd = EDD(llm, nli, sandbox, EDDConfig(**base_cfg))
                r_rep = exp["max_repairs"]

                def job(s):
                    tr = diagnose_all(edd, s, max_repairs=r_rep)
                    return s["submission_id"], {"single": tr.labels[0], "repair": ";".join(tr.labels)}, tr.__dict__
                execute(job, subs, out, f"{bb}_edd-multi", ["single", "repair"], conc)
                for cfg in exp.get("configurations", []):                 # single-label baselines
                    execute(baseline_job(cfg, llm, sandbox, base_cfg["n_probes"], langs), subs, out,
                            f"{bb}_{cfg}-multi", langs, conc)
                continue

            for cfg in ([args.configuration] if args.configuration else exp.get("configurations", [])):
                jobs[f"{bb}_{cfg}"] = (edd_job(llm, nli, sandbox, EDDConfig(**base_cfg), langs) if cfg == "edd"
                                       else baseline_job(cfg, llm, sandbox, base_cfg["n_probes"], langs))
            for name, over in exp.get("variants", {}).items():           # ablation
                over = dict(over)
                pa = over.pop("prior_argmax", False)
                jobs[f"{bb}_edd-{name}"] = edd_job(llm, nli, sandbox, EDDConfig(**{**base_cfg, **over}), langs, pa)
            for param, sw in exp.get("sweeps", {}).items():               # sensitivity
                if split not in sw.get("splits", [split]):
                    continue
                for v in sw["values"]:
                    v_ = -1 if v == "samples_only" else v
                    cfg = EDDConfig(**{**base_cfg, **sw.get("fixed", {}), param: v_})
                    jobs[f"{bb}_edd-{param}={v}"] = edd_job(llm, nli, sandbox, cfg, langs)
            for name, job in jobs.items():
                execute(job, subs, out, name, langs, conc)


if __name__ == "__main__":
    main()
