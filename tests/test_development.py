"""Development selection and scale overrides leave the published defaults intact."""

import csv
import json
import sys
from pathlib import Path
from statistics import fmean

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_paradigm import parse_args


def test_development_questions_and_means():
    db = json.loads((ROOT / "configs/splits.json").read_text())
    panels = db["panels"]
    rows = list(csv.DictReader((ROOT / "results/llama/development.csv").open()))
    sizes = {"boolq": 80, "folio": 102, "gsm8k": 80, "mmlu": 80}
    assert set(sizes) == set(panels["development"])
    for task, n in sizes.items():
        dev = db["selections"][panels["development"][task]]["items"]
        digests = {digest for _, digest in dev}
        assert len(dev) == len(digests) == n
        for panel in ("llama", "shared", "scale"):
            if task in panels[panel]:
                test = db["selections"][panels[panel][task]]["items"]
                assert digests.isdisjoint(digest for _, digest in test)
    means = []
    for scale in ("0.20", "0.35", "0.45", "0.50", "0.65", "0.80"):
        run = [r for r in rows if r["probe_scale"] == scale]
        assert len(run) == 4
        assert {r["dataset"]: int(r["questions"]) for r in run} == sizes
        means.append(round(fmean(float(r["lotr_pct"]) - float(r["identity_pct"]) for r in run), 2))
    assert means == [-1.25, 2.50, 0.76, 2.68, 0.00, 0.74]


def test_probe_scale_override(monkeypatch):
    command = [
        "run_paradigm.py", "--model-key", "llama_3_1_8b", "--dataset", "boolq",
        "--paradigm", "chain_of_thought", "--data", "in.jsonl", "--output", "out.jsonl",
    ]
    monkeypatch.setattr(sys, "argv", command)
    assert parse_args().probe_scale is None
    monkeypatch.setattr(sys, "argv", command + ["--probe-scale", "0.35"])
    assert parse_args().probe_scale == 0.35
    for value in ("0", "-1", "nan", "inf"):
        monkeypatch.setattr(sys, "argv", command + ["--probe-scale", value])
        with pytest.raises(SystemExit):
            parse_args()
    monkeypatch.setattr(sys, "argv", command + ["--identity", "--probe-scale", "0.5"])
    with pytest.raises(SystemExit):
        parse_args()
