import hashlib
import json
from pathlib import Path

import pytest

from lotr.artifact import load_artifact

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "paper-v1"
MANIFEST = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("key", sorted(MANIFEST["artifacts"]))
def test_released_artifact_matches_manifest(key):
    entry = MANIFEST["artifacts"][key]
    for name, expected in entry["files"].items():
        data = (ROOT / key / name).read_bytes()
        assert len(data) == expected["bytes"]
        assert hashlib.sha256(data).hexdigest() == expected["sha256"]
    artifact = load_artifact(ROOT / key)
    assert list(artifact.templates.shape) == entry["shape"]
    assert artifact.metadata["num_states"] == 6
    assert artifact.metadata["foundation_layers"] == 3
