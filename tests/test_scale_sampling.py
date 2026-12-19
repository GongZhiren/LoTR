import csv
import statistics
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_panel
import run_paradigm
from summarize_shared import collect


def test_scale_inputs():
    panel = yaml.safe_load(Path("configs/paper_panels.yaml").read_text())["scale_panel"]
    splits = json.loads(Path("configs/splits.json").read_text())
    assert panel["sampling_seeds"] == [42, 43, 44]
    counts = panel["questions_per_task"]
    assert sum(counts.values()) == 1000
    for task, n in counts.items():
        key = splits["panels"]["scale"][task]
        assert n == len(splits["selections"][key]["items"])


@pytest.mark.parametrize("model", ["qwen32", "llama70"])
@pytest.mark.parametrize("seed", [None, 42, 43, 44])
def test_scale_dispatch(model, seed, tmp_path, monkeypatch):
    splits = json.loads(Path("configs/splits.json").read_text())
    for dataset, key in splits["panels"]["scale"].items():
        items = splits["selections"][key]["items"]
        text = "".join(json.dumps(dict(id=i, question=h, answer="A")) + "\n" for i, h in items)
        (tmp_path / f"{dataset}.jsonl").write_text(text)
    monkeypatch.setattr(run_panel, "digest", lambda x: x["question"])
    commands = []
    monkeypatch.setattr(run_panel.subprocess, "run", lambda cmd, check: commands.append(cmd))
    argv = [
        "run_panel.py", "--suite", "scale", "--model", model,
        "--data-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"),
    ]
    if seed is not None:
        argv += ["--sampling-seed", str(seed)]
    monkeypatch.setattr(sys, "argv", argv)
    run_panel.main()
    assert len(commands) == 9
    for cmd in commands[:-1]:
        monkeypatch.setattr(sys, "argv", list(map(str, cmd[1:])))
        options = run_paradigm.parse_args()
        assert options.sampling_seed == seed and options.shared_sc
        key, task = options.model_key, options.dataset
        assert key == run_panel.MODELS[model]
        assert run_paradigm.vote_parser(key, task, shared=True) == run_paradigm.vote_parser(key, task)


def test_scale_rejects_other_panels(tmp_path):
    with pytest.raises(ValueError, match="qwen32 or llama70"):
        list(collect(tmp_path, "mixtral_8x7b", scale=True))
    with pytest.raises(ValueError, match="only one"):
        list(collect(tmp_path, "qwen32", scale=True, qwen_extra=True))


@pytest.mark.parametrize("model", ["qwen32", "llama70"])
def test_scale_tables(model):
    panel = yaml.safe_load(Path("configs/paper_panels.yaml").read_text())["scale_panel"]
    folder = Path("results") / model
    with (folder / "scale_seeds.csv").open(newline="") as f:
        draws = list(csv.DictReader(f))
    with (folder / "scale.csv").open(newline="") as f:
        summary = list(csv.DictReader(f))
    tasks = panel["questions_per_task"]
    seeds = panel["sampling_seeds"]
    assert len(draws) == len(seeds) * len(tasks)
    assert sorted(row["dataset"] for row in summary) == sorted(tasks)
    for row in summary:
        task = row["dataset"]
        group = [draw for draw in draws if draw["dataset"] == task]
        assert sorted(int(draw["sampling_seed"]) for draw in group) == seeds
        for item in [row, *group]:
            assert int(item["questions"]) == tasks[task]
            assert item["metric"] == panel["datasets"][task]
            assert item["paradigm"] == panel["paradigm"]
        for key in ("identity_pct", "lotr_pct"):
            mean = statistics.mean(float(draw[key]) for draw in group)
            assert float(row[key]) == pytest.approx(mean, abs=1e-8)
