# EDD-feedback

Code and released outputs for *An Evidence-Driven Diagnosis Algorithm for Verifiable Bilingual Feedback on Student Programming Source Codes* (Mathematics, under review).

## Reproduce the reported numbers

```bash
pip install -r requirements.txt
python scripts/evaluate.py
```

This recomputes the classification results, bootstrap intervals, sign-flip tests, FalconCode transfer and claim audits from `results/` and `audits/`, without API access.

## Run EDD

```bash
pip install -e .
docker build -t edd-sandbox:py3.11 -f docker/Dockerfile .
python scripts/run.py configs/experiments/main.yaml --out runs/main
```

The other experiments in `configs/experiments/` run in the same way. `scripts/score_ucr.py`, `scripts/score_clc.py` and `scripts/summarise_runs.py` score the runs. The operating point is in `configs/default.yaml`, and the PyMETA revision is in `configs/data.yaml`.

## Contents

- `src/edd/`: EDD and the baselines
- `prompts/`: all prompts, in English and Chinese
- `rules/`: the 31 compatibility rules
- `prior/`: the features and weights of the evidence prior
- `results/`: test identifiers, gold labels and per-submission predictions for PyMETA and FalconCode
- `audits/`: claim audits A, B and C

FalconCode records are available from their creators; only identifiers are included here.

## License

MIT. PyMETA is licensed under CC BY-NC 4.0.
