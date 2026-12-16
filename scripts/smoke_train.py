"""Exercise the offline and online CLIs with a small local model and synthetic data."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        ckpt = work / "tiny"
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
                bos_token_id=1,
                eos_token_id=2,
            )
        )
        model.save_pretrained(ckpt)
        words = ["<unk>", "<bos>", "<eos>", ".", "yes", "no"] + [
            f"w{i}" for i in range(26)
        ]
        backend = Tokenizer(
            WordLevel(dict(zip(words, range(len(words)))), unk_token="<unk>")
        )
        backend.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token=words[0],
            bos_token=words[1],
            eos_token=words[2],
            chat_template="{{ messages[0]['content'] }}",
        )
        tok.save_pretrained(ckpt)
        for name in ("models", "paradigms", "method", "paper_panels"):
            config = yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text())
            if name == "models":
                config["models"] = {
                    "tiny": dict(
                        checkpoint="tiny",
                        dtype="float32",
                        probe_scale=0.5,
                        load_in_4bit=False,
                    )
                }
            if name == "method":
                config["method"].update(
                    num_states=2, probe_epochs=8, probe_learning_rate=0.04
                )
                config["template_fitting"].update(
                    steps=2,
                    sentences_per_class=3,
                    sentences_per_update_per_class=1,
                    batch_size=1,
                )
            if name == "paradigms":
                config["paradigms"]["vanilla"]["max_new_tokens"] = 10
            (work / f"{name}.yaml").write_text(yaml.safe_dump(config))
        # Paired synthetic labels ensure both template pools are populated.
        with (work / "train.jsonl").open("w") as f:
            for i in range(48):
                tokens = [6 + (i // 2) % 2] * 8 + [8 + (i // 2) % 16, 3]
                row = dict(
                    id=str(i),
                    dataset="boolq",
                    paradigm="vanilla",
                    trajectory_correct=bool(i % 2),
                    segments=[dict(prompt_ids=[1, 5], completion_ids=tokens)],
                )
                print(json.dumps(row), file=f)
        (work / "item.jsonl").write_text(
            json.dumps(dict(id="test", question="w1 w2", answer="yes")) + "\n"
        )

        def run(script, *args):
            subprocess.run(
                [sys.executable, str(ROOT / f"scripts/{script}.py"), *args],
                cwd=work,
                check=True,
                env={
                    **os.environ,
                    "HF_HUB_OFFLINE": "1",
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
            )

        shared = ["--model-key", "tiny", "--checkpoint", "tiny", "--device", "cpu"]
        run(
            "extract_readouts",
            *shared,
            "--models-config",
            "models.yaml",
            "--trajectories",
            "train.jsonl",
            "--output-prefix",
            "bank",
        )
        run(
            "compile_artifact",
            *shared,
            "--models-config",
            "models.yaml",
            "--config",
            "method.yaml",
            "--readouts",
            "bank",
            "--output",
            "controller",
        )
        for arm, opts in [
            ("identity", ["--identity"]),
            ("lotr", ["--artifact", "controller"]),
        ]:
            run(
                "run_paradigm",
                *shared,
                "--configs",
                ".",
                "--dataset",
                "boolq",
                "--data",
                "item.jsonl",
                "--paradigm",
                "vanilla",
                "--output",
                arm + ".jsonl",
                *opts,
            )
        run("score_predictions", "identity.jsonl", "lotr.jsonl")
        print("Finished the synthetic training and evaluation example.")


if __name__ == "__main__":
    main()
