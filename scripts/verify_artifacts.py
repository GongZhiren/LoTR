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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default="artifacts/paper-v1", type=Path)
    args = parser.parse_args()

    manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    failures = 0
    for key, entry in manifest["artifacts"].items():
        directory = args.root / key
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
    print("all artifacts verified" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
