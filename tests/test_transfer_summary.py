"""Check the paper breakdown against the individual SC seeds and both CoT sets."""

import csv
import runpy
from pathlib import Path
from statistics import fmean

import pytest

ROOT = Path(__file__).resolve().parents[1]


def records(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_transfer_summary():
    tool = runpy.run_path(str(ROOT / "cot_transfer" / "summarize.py"))
    result = tool["transfer_summary"]()
    for model in tool["MODELS"]:
        sc = records(ROOT / "results" / model / "shared_seeds.csv")
        assert {r["sampling_seed"] for r in sc} == {"42", "43", "44"}
        cot = [
            row
            for panel in ("shared", "replication")
            for row in records(ROOT / "cot_transfer" / "results" / f"{panel}.csv")
            if row["model"] == model and row["procedure"] == "chain_of_thought"
        ]
        for start, rows in [(0, sc), (3, cot)]:
            groups = {}
            for row in rows:
                groups.setdefault(row["dataset"], []).append(
                    float(row["lotr_pct"]) - float(row["identity_pct"])
                )
            assert set(groups) == {"qasc", "scienceqa_text", "boolq", "drop"}
            assert all(len(v) == (3 if start == 0 else 2) for v in groups.values())
            means = {d: fmean(v) for d, v in groups.items()}
            assert result[model][start : start + 3] == pytest.approx(
                (fmean(v for k, v in means.items() if k != "drop"),
                 means["drop"], fmean(means.values())), abs=1e-8
            )
    assert result["transfer"] == pytest.approx(
        [fmean(result[k][i] for k in ("qwen", "mixtral", "qwen32", "llama70"))
         for i in range(6)], abs=1e-8
    )


def test_paper_comparison():
    tool = runpy.run_path(str(ROOT / "cot_transfer" / "summarize.py"))
    out = tool["paper_comparison"]()
    ps = runpy.run_path(str(ROOT / "plan_transfer" / "summarize.py"))
    means = ps["summarize"](ROOT / "plan_transfer" / "shared_ps.csv")
    for name in tool["MODELS"]:
        assert out[name][:6] == pytest.approx(tool["transfer_summary"]()[name])
        assert out[name][-1] == pytest.approx(means[name][2])
        assert (3 * out[name][-3] + out[name][-2]) / 4 == pytest.approx(out[name][-1])
        assert 0 < tool["controller_mib"](name) < 13
    for col in range(9):
        assert out["transfer"][col] == pytest.approx(fmean(out[m][col] for m in tool["MODELS"][1:]))


def test_figure_summary():
    tool = runpy.run_path(str(ROOT / "cot_transfer" / "summarize.py"))
    entries = tool["paper_comparison"]()
    overall, counts = tool["figure_summary"](entries)
    for col in range(9):
        assert overall[col] == pytest.approx(fmean(entries[m][col] for m in tool["MODELS"]))
    assert [round(overall[j], 2) for j in (5, 8, 2)] == [1.29, 1.37, 1.03]
    assert [round(entries["transfer"][j], 2) for j in (5, 8, 2)] == [0.80, 0.67, 0.77]
    assert counts == {"all_five": (12, 15), "transfer": (9, 12)}


def test_relative_figure():
    tool = runpy.run_path(str(ROOT / "cot_transfer" / "summarize.py"))
    tasks, gains = tool["figure_gains"]()
    main = records(ROOT / "results/llama/main.csv")
    assert len(tasks) == 8
    for task, pair in tasks.items():
        group = [r for r in main if r["dataset"] == task]
        for quantity, value in zip(("pct", "completion_tokens"), pair):
            left, right = (sum(float(r[f"{arm}_{quantity}"]) for r in group)
                           for arm in ("identity", "lotr"))
            assert value == pytest.approx(100 * (right / left - 1))
    for model in tool["MODELS"]:
        by_seed = records(ROOT / "results" / model / "shared_seeds.csv")
        base = fmean(float(r["identity_pct"]) for r in by_seed)
        routed = fmean(float(r["lotr_pct"]) for r in by_seed)
        assert gains[model][2] == pytest.approx(100 * (routed / base - 1), abs=1e-8)
    for col in range(3):
        assert gains["all_five"][col] == pytest.approx(fmean(gains[m][col] for m in tool["MODELS"]))
    assert [round(v, 2) for v in gains["all_five"]] == [2.09, 2.26, 1.70]
    assert [round(v, 2) for v in gains["llama70"]] == [2.88, 3.73, 2.89]


def test_relative_gain_uses_ratio_of_means():
    tool = runpy.run_path(str(ROOT / "cot_transfer" / "summarize.py"))
    change = tool["relative_change"]
    rows = [{"identity_pct": 10, "lotr_pct": 15}, {"identity_pct": 90, "lotr_pct": 95}]
    assert change(rows) == pytest.approx(10)
    with pytest.raises(ValueError):
        change([{"identity_pct": 0, "lotr_pct": 1}])


def test_main_results_units(capsys):
    summary = runpy.run_path(str(ROOT / "scripts/summarize_results.py"))
    summary["main"]()
    text = capsys.readouterr().out
    assert "51.85 -> 54.38 (+2.53 pp, +4.88%)" in text
    assert "52.86 -> 55.47 (+2.61 pp, +4.94%)" in text
    assert "(+2.95 pp, +5.43%)" in text
    assert "(+4.59 pp, +8.30%)" in text
    assert "(+0.49 pp, +0.79%)" in text
    assert "(+1.06 pp, +1.71%)" in text
