#!/usr/bin/env python3
"""Verify the released paper artifacts against their manifest (CPU, seconds).

Checks every file's byte size and SHA256, then loads each artifact and runs
``LoTRArtifact.validate`` (shapes, routed-layer probe coverage, identity
foundation layers, finite templates within ``[0, 1]``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


from lotr.artifact import load_artifact


def check_single_state(root: Path, models: dict) -> None:
    manifest = json.loads((root / "llama-k1.json").read_text(encoding="utf-8"))
    expected = {"llama-k1/" + name for name in models["llama_3_1_8b"]["files"]}
    if set(manifest) != expected:
        raise ValueError("Incomplete comparison manifest")
    for name, digest in manifest.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
    one = load_artifact(root / "llama-k1")
    if (
        list(one.templates.shape) != [1, 32, 32]
        or one.metadata["model_key"] != "llama_3_1_8b"
    ):
        raise ValueError("Incorrect single-state artifact")
    print("ok   Llama K=1")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default="artifacts/paper-v1", type=Path)
    args = parser.parse_args()

    failures = verify_collection(args.root)
    if args.root == Path("artifacts/paper-v1"):
        check_single_state(
            args.root.parent,
            json.loads((args.root / "manifest.json").read_text())["artifacts"],
        )
        failures += verify_collection(args.root.parent / "scale")
    print("all artifacts verified" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


def verify_collection(root: Path) -> int:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    failures = 0
    for key, entry in manifest["artifacts"].items():
        directory = root / key
        for name, expected in entry["files"].items():
            data = (directory / name).read_bytes()
            if len(data) != expected["bytes"] or (
                hashlib.sha256(data).hexdigest() != expected["sha256"]
            ):
                print(f"FAIL {key}/{name}: size or checksum mismatch")
                failures += 1
        artifact = load_artifact(directory)
        shape = list(artifact.templates.shape)
        if shape != entry["shape"]:
            print(f"FAIL {key}: templates {shape} != manifest {entry['shape']}")
            failures += 1
            continue
        k, layers, heads = shape
        print(
            f"ok   {key:<14} K={k} layers={layers} heads={heads} "
            f"probe_scale={artifact.metadata['probe_scale']}"
        )
    return failures


if __name__ == "__main__":
    sys.exit(main())
