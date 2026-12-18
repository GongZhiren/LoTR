import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_panel import MODELS
from summarize_shared import collect


def test_extra_tasks_only_for_qwen(tmp_path):
    with pytest.raises(ValueError, match="Qwen2.5 14B"):
        list(collect(tmp_path, MODELS["llama"], qwen_extra=True))


def test_qwen_tasks_are_separate(tmp_path):
    for extra, first in [(True, "mmlu"), (False, "qasc")]:
        with pytest.raises(FileNotFoundError) as err:
            list(collect(tmp_path, MODELS["qwen"], qwen_extra=extra))
        assert Path(err.value.filename).name == f"{first}-self_consistency-identity.jsonl"
