#!/usr/bin/env python3
"""Extract sentence-level layer readouts from fixed compilation trajectories.

Input is a JSONL file of paradigm runs (``scripts/run_paradigm.py`` writes this
format), one record per trajectory::

    {"id": ..., "dataset": ..., "paradigm": ..., "trajectory_correct": true,
     "segments": [{"prompt_ids": [...], "completion_ids": [...]}, ...]}

Each segment is one generation call of the outer paradigm. Its completion is
split into sentences at the delimiter tokens; the readout of a sentence at
layer ``l`` is the mean hidden state of layer ``l`` over the sentence span.
One forward pass per segment yields every sentence readout because the
backbone is causal.

Outputs, for ``--output-prefix work/llama``:

* ``work/llama.layers.npy`` -- ``[N, L, D]`` float16 layer readouts (memory-mapped);
* ``work/llama.final.npy``  -- ``[N, D]`` float32 final-layer readouts for clustering;
* ``work/llama.jsonl``      -- one row per sentence: trajectory id, dataset,
  paradigm, correctness, and the token prefix ending at the sentence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from lotr.model import load_model
from lotr.segmentation import delimiter_token_ids, sentence_spans


def read_trajectories(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trajectories", required=True, type=Path)
    parser.add_argument("--model-key", required=True, help="key in configs/models.yaml")
    parser.add_argument("--models-config", default="configs/models.yaml", type=Path)
    parser.add_argument("--output-prefix", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", help="local backbone directory")
    args = parser.parse_args()

    spec = yaml.safe_load(args.models_config.read_text(encoding="utf-8"))["models"][
        args.model_key
    ]
    trajectories = read_trajectories(args.trajectories)
    seen = set()
    for row in trajectories:
        key = (row["dataset"], row["paradigm"], str(row["id"]))
        if (
            key in seen
            or row.get("model_key", args.model_key) != args.model_key
            or row.get("arm", "identity") != "identity"
        ):
            raise ValueError(f"duplicate, routed or incompatible trajectory {key}")
        if type(row["trajectory_correct"]) is not bool or not row["segments"]:
            raise ValueError(f"invalid trajectory {key}")
        seen.add(key)
    if not seen:
        raise ValueError("empty trajectory bank")
    bundle = load_model(
        args.checkpoint or spec["checkpoint"],
        revision=None if args.checkpoint else spec["revision"],
        dtype=spec["dtype"],
        device=args.device,
        load_in_4bit=bool(spec["load_in_4bit"]),
    )
    delimiters = delimiter_token_ids(bundle.tokenizer)
    total = sum(
        len(sentence_spans(segment["completion_ids"], delimiters))
        for record in trajectories
        for segment in record["segments"]
    )
    num_layers = int(bundle.model.config.num_hidden_layers)
    hidden_size = int(bundle.model.config.hidden_size)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    args.output_prefix.with_suffix(".model.json").write_text(
        json.dumps(
            {
                "model_key": args.model_key,
                "checkpoint": spec["checkpoint"],
                "layers": num_layers,
                "hidden": hidden_size,
                "trajectories": len(trajectories),
            }
        )
        + "\n"
    )
    readouts = np.lib.format.open_memmap(
        args.output_prefix.with_suffix(".layers.npy"),
        mode="w+",
        dtype=np.float16,
        shape=(total, num_layers, hidden_size),
    )

    final = np.lib.format.open_memmap(
        args.output_prefix.with_suffix(".final.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(total, hidden_size),
    )

    row = 0
    with args.output_prefix.with_suffix(".jsonl").open("w", encoding="utf-8") as sink:
        for record_index, record in enumerate(trajectories):
            sentence_index = 0
            for segment in record["segments"]:
                prompt_ids = [int(token) for token in segment["prompt_ids"]]
                completion_ids = [int(token) for token in segment["completion_ids"]]
                spans = sentence_spans(completion_ids, delimiters)
                if not spans:
                    continue
                sequence = prompt_ids + completion_ids
                output = bundle.forward(torch.tensor([sequence], dtype=torch.long))
                hidden = torch.stack(output.hidden_states[1:])[:, 0]  # [L, T, D]
                offset = len(prompt_ids)
                for start, end in spans:
                    pooled = (
                        hidden[:, offset + start : offset + end].float().mean(dim=1)
                    )
                    pooled = pooled.cpu().numpy()
                    readouts[row] = pooled.astype(np.float16)
                    final[row] = pooled[-1]
                    sink.write(
                        json.dumps(
                            {
                                "trajectory_index": record_index,
                                "trajectory_id": str(record["id"]),
                                "sentence_index": sentence_index,
                                "dataset": record["dataset"],
                                "paradigm": record["paradigm"],
                                "correct": bool(record["trajectory_correct"]),
                                "input_ids": sequence[: offset + end],
                            }
                        )
                        + "\n"
                    )
                    sentence_index += 1
                    row += 1
    readouts.flush()
    final.flush()
    print(f"wrote {row} sentence readouts [{num_layers} x {hidden_size}]")


if __name__ == "__main__":
    main()
