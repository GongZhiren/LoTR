"""Materialize a fixed LoTR question list in order from upstream data or local JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SOURCES = {
    "qasc": ("allenai/qasc", None),
    "codah": ("jaredfern/codah", "codah"),
    "scienceqa_text": (
        "https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/problems.json",
        None,
    ),
    "hellaswag": ("Rowan/hellaswag", None),
    "mmlu": ("cais/mmlu", "all"),
    "folio": ("tasksource/folio", None),
    "boolq": ("google/boolq", None),
    "drop": ("ucinlp/drop", None),
    "humaneval": ("openai/openai_humaneval", None),
    "narrativeqa": ("deepmind/narrativeqa", None),
    "gsm8k": ("openai/gsm8k", "main"),
    "hotpotqa": ("hotpotqa/hotpot_qa", "distractor"),
}
ROOT = Path(__file__).resolve().parents[1]


def item(question, answer, choices=None, tests=None):
    if not isinstance(question, str) or not question.strip() or answer is None:
        raise ValueError("missing question or answer")
    result = {"question": question.strip(), "answer": str(answer)}
    if choices:
        result["choices"] = list(choices)
    if tests:
        result["tests"] = tests
    return result


def digest(row):
    # Bind the exact model input, gold label, option order and any executable tests.
    blob = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def letter(index):
    return chr(65 + int(index))


def convert(d, x):
    if d == "qasc":
        labels = x["choices"]["label"]
        if x["answerKey"] in labels:
            return item(
                x["question"],
                letter(labels.index(x["answerKey"])),
                x["choices"]["text"],
            )
    elif d == "codah":
        return item(
            x["question_propmt"],
            letter(x["correct_answer_idx"]),
            x["candidate_answers"],
        )
    elif d == "scienceqa_text":
        if x["image"] is None:
            return item(
                (x.get("hint") or "").strip() + "\n\n" + x["question"].strip(),
                letter(x["answer"]),
                x["choices"],
            )
    elif d == "hellaswag":
        return item(x["ctx"], letter(x["label"]), x["endings"])
    elif d == "mmlu":
        return item(x["question"], letter(x["answer"]), x["choices"])
    elif d == "folio":
        text = f"Premises:\n{x['premises'].strip()}\n\nConclusion: {x['conclusion'].strip()}\n\nIs the conclusion entailed?"
        return item(text, "Unknown" if x["label"] == "Uncertain" else x["label"])
    elif d == "humaneval":
        return item(x["prompt"], x["canonical_solution"], tests=x["test"])
    elif d in ("gsm8k", "hotpotqa"):
        return item(x["question"], x["answer"])
    elif d in ("boolq", "drop", "narrativeqa"):
        if d == "narrativeqa":
            text = x["document"]["summary"]["text"]
            question = x["question"]["text"]
            answer = x["answers"][0]["text"].strip()
        else:
            text = x["passage"]
            question = x["question"]
            if d == "drop":
                if not x["answers_spans"]["spans"]:
                    return None
                answer = x["answers_spans"]["spans"][0]
            else:
                answer = "yes" if x["answer"] else "no"
        return item(f"Context:\n{text.strip()}\n\nQuestion: {question.strip()}", answer)
    return None


def source_rows(dataset, split):
    from urllib.request import urlopen

    from datasets import load_dataset

    name, config = SOURCES[dataset]
    if dataset == "scienceqa_text":
        with urlopen(name, timeout=90) as stream:
            problems = json.load(stream)
        source_split = "val" if split == "validation" else split
        data = (x for x in problems.values() if x["split"] == source_split)
    else:
        data = load_dataset(name, config, split=split)
    for raw in data:
        yield from candidates(dataset, raw)


def candidates(dataset, raw):
    if dataset == "narrativeqa":
        # Bind each document and question to the selected reference even if
        # an upstream release has changed the order of the annotations.
        for answer in raw["answers"]:
            yield convert(dataset, dict(raw, answers=[answer]))
    else:
        yield convert(dataset, raw)


def local_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                x = json.loads(line)
                yield item(x["question"], x["answer"], x.get("choices"), x.get("tests"))


def select(manifest, source):
    wanted = {h for _, h in manifest["items"]}
    found = {}
    for row in source:
        if row is None:
            continue
        h = digest(row)
        if h in wanted:
            found[h] = row
            if len(found) == len(wanted):
                break
    missing = [uid for uid, h in manifest["items"] if h not in found]
    if missing:
        raise ValueError(
            f"{len(missing)} missing or altered items, first IDs: {missing[:3]}. Check the source split and version."
        )
    return [dict(id=uid, **found[h]) for uid, h in manifest["items"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(SOURCES), required=True)
    parser.add_argument(
        "--panel",
        choices=["llama", "qwen", "mixtral", "compilation", "development", "scale", "shared"],
        required=True,
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="normalized JSONL instead of downloading the dataset",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    db = json.loads((ROOT / "configs/splits.json").read_text())
    key = db["panels"][args.panel].get(args.dataset)
    if not key:
        parser.error("the dataset is not part of this panel")
    spec = db["selections"][key]
    rows = select(
        spec,
        local_rows(args.source)
        if args.source
        else source_rows(args.dataset, spec["split"]),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
    print(f"Wrote {len(rows)} {args.dataset} items to {args.output}")


if __name__ == "__main__":
    main()
