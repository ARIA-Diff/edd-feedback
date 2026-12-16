"""Loading PyMETA at a fixed revision and FalconCode from a local export."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from .labels import LABELS

ROOT = Path(__file__).resolve().parents[2]


def normalise_label(s: str, label_map: dict) -> str:
    """Dataset label names such as 'Key Error' or 'KeyError' -> the 14 names of LABELS."""
    s = str(s).strip()
    if s in label_map:
        return label_map[s]
    if s in LABELS:
        return s
    t = s.replace("Error", "").replace("_", " ").strip()
    for y in LABELS:
        if t.replace(" ", "").lower() == y.replace(" ", "").lower():
            return y
    return s


def data_config(path: Path = ROOT / "configs" / "data.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_pymeta(split: str = "test", cfg: dict | None = None) -> pd.DataFrame:
    """Returns one row per submission with the columns submission_id, problem_id,
    learner_id, statement, reference, code and gold_label."""
    from datasets import load_dataset

    cfg = (cfg or data_config())["pymeta"]
    ds = load_dataset(cfg["repo"], revision=cfg["revision"], split=cfg["splits"][split])
    df = ds.to_pandas().rename(columns={v: k for k, v in cfg["columns"].items()})
    df["gold_label"] = df["gold_label"].map(lambda s: normalise_label(s, cfg.get("label_map", {})))
    assert set(df["gold_label"]) <= set(LABELS), set(df["gold_label"]) - set(LABELS)
    return df[["submission_id", "problem_id", "learner_id", "statement", "reference", "code", "gold_label"]]


def check_test_split(df: pd.DataFrame) -> None:
    """The released identifiers and gold labels must match the loaded split exactly."""
    ref = pd.read_csv(ROOT / "results" / "pymeta_test" / "test_split.csv")
    merged = ref.merge(df[["submission_id", "gold_label"]], on="submission_id", suffixes=("", "_loaded"))
    assert len(merged) == len(ref) == len(df), "test split differs from results/pymeta_test/test_split.csv"
    assert (merged["gold_label"] == merged["gold_label_loaded"]).all()


def load_pymeta_expert(cfg: dict | None = None) -> pd.DataFrame:
    """The expert subset with every error of a submission annotated (multi-error evaluation).
    Returns the columns of load_pymeta with gold_labels, a list of labels, instead of gold_label."""
    from datasets import load_dataset

    cfg = (cfg or data_config())["pymeta"]
    ex = cfg["expert_subset"]
    ds = load_dataset(cfg["repo"], ex.get("config"), revision=cfg["revision"], split=ex["split"])
    df = ds.to_pandas().rename(columns={v: k for k, v in cfg["columns"].items() if k != "gold_label"})
    lm = cfg.get("label_map", {})
    df["gold_labels"] = df[ex["labels_column"]].map(
        lambda xs: sorted({normalise_label(x, lm) for x in (xs.split(";") if isinstance(xs, str) else xs)}))
    assert all(set(x) <= set(LABELS) for x in df["gold_labels"])
    assert len(df) == ex["n"], f"expected {ex['n']} expert submissions, found {len(df)}"
    return df[["submission_id", "problem_id", "statement", "reference", "code", "gold_labels"]]


def load_falconcode(cfg: dict | None = None) -> pd.DataFrame:
    """FalconCode is distributed under its own access terms; export the prompts,
    instructor tests and submissions locally and point configs/data.yaml to them."""
    cfg = (cfg or data_config())["falconcode"]
    root = Path(cfg["local_dir"])
    subs = pd.read_csv(root / cfg["submissions_file"])
    sample = pd.read_csv(ROOT / "results" / "falconcode" / "sample.csv")
    return sample.merge(subs, on="submission_id", how="left")
