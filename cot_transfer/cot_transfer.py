"""Use the LoTR repository's data loader, generator and scorer for greedy CoT.

Run this script from the root of a LoTR checkout after installation.
"""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "scripts" / "run_paradigm.py").is_file():
    raise SystemExit("Run from the root of your LoTR checkout.")
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_data
from run_panel import MODELS

PANELS = {
    "replication": ("qasc", "scienceqa_text", "boolq", "drop"),
    "shared": ("qasc", "scienceqa_text", "boolq", "drop"),
}


def manifest(panel, dataset):
    if panel == "replication":
        path = Path(__file__).with_name("replication_questions.json")
        return json.loads(path.read_text())[dataset]
    db = json.loads((ROOT / "configs" / "splits.json").read_text())
    key = db["panels"]["shared"][dataset]
    return db["selections"][key]


def prepare(panel, dataset, filename, source):
    spec = manifest(panel, dataset)
    if filename.is_file():
        samples = prepare_data.select(spec, prepare_data.local_rows(filename))
        actual = [json.loads(line) for line in filename.read_text().splitlines()]
        if actual != samples:
            raise ValueError(f"Unexpected input or order in {filename}")
        return
    records = (prepare_data.local_rows(source / (dataset + ".jsonl"))
               if source else prepare_data.source_rows(dataset, spec["split"]))
    samples = prepare_data.select(spec, records)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("x", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--source", type=Path, help="Optional folder of normalized dataset JSONL files")
    parser.add_argument("--data-dir", type=Path, default=Path("data/cot_transfer"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/cot_transfer"))
    parser.add_argument("--checkpoint", type=Path, help="Optional matching local base-model folder")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--plan", action="store_true", help="Prepare inputs and print commands")
    args = parser.parse_args()
    out = args.output_dir / args.panel / args.model
    if out.exists() and not (args.prepare_only or args.plan):
        raise FileExistsError(f"Choose an empty destination with --output-dir. Found {out}")
    paths = []
    commands = []
    for dataset in PANELS[args.panel]:
        data = args.data_dir / args.panel / (dataset + ".jsonl")
        prepare(args.panel, dataset, data, args.source)
        for arm in ("identity", "lotr"):
            path = out / (dataset + "-" + arm + ".jsonl")
            command = [sys.executable, "scripts/run_paradigm.py", "--data", str(data),
                       "--dataset", dataset, "--model-key", MODELS[args.model],
                       "--paradigm", "chain_of_thought", "--output", str(path)]
            if arm == "identity":
                command.append("--identity")
            if args.checkpoint:
                command.extend(["--checkpoint", str(args.checkpoint)])
            commands.append(command)
            paths.append(str(path))
    if args.prepare_only:
        return
    commands.append([sys.executable, "scripts/score_predictions.py", *paths,
                     "--json-out", str(out / "scores.json")])
    for command in commands:
        print(shlex.join(command), flush=True)
        if not args.plan:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
