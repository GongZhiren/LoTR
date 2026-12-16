from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_frozen_method_contract():
    config = load("method.yaml")
    method = config["method"]
    fitting = config["template_fitting"]
    runtime = config["runtime"]
    assert (
        method["num_states"],
        method["foundation_layers"],
        method["cluster_pca_dim"],
    ) == (6, 3, 3)
    assert (
        method["probe_learning_rate"],
        method["probe_weight_decay"],
        method["probe_epochs"],
    ) == (
        0.01,
        0.0001,
        30,
    )
    assert (fitting["steps"], fitting["learning_rate"]) == (80, 0.05)
    assert (fitting["contrast_weight"], fitting["identity_weight"]) == (0.3, 0.3)
    assert (
        fitting["sentences_per_class"],
        fitting["sentences_per_update_per_class"],
    ) == (64, 12)
    assert fitting["record_shuffle_seed"] == 42 and fitting["optimization_seed"] == 0
    assert (fitting["min_tokens"], fitting["max_tokens"]) == (8, 160)
    assert method["soft_target_assigned_weight"] == 0.15
    assert runtime["max_routing_updates"] == 8
    assert runtime["minimum_sentence_tokens"] == 6
    assert runtime["boundary_cooldown_tokens"] == 2


def test_frozen_panel_and_backbone_contract():
    panels = load("paper_panels.yaml")
    models = load("models.yaml")["models"]
    assert len(panels["primary_llama_panel"]["datasets"]) == 8
    assert len(panels["primary_llama_panel"]["paradigms"]) == 8
    assert len(panels["qwen_transfer_panel"]["datasets"]) == 6
    assert len(panels["mixtral_transfer_panel"]["datasets"]) == 4
    assert models["llama_3_1_8b"]["probe_scale"] == 0.5
    assert models["qwen_2_5_14b"]["probe_scale"] == 0.25
    assert models["mixtral_8x7b"]["probe_scale"] == 0.5
    assert models["mixtral_8x7b"]["load_in_4bit"] is True


def test_bundled_controller_settings():
    import json

    models = load("models.yaml")["models"]
    method = load("method.yaml")["method"]
    manifests = ("paper-v1", "scale")
    found = set()
    for collection in manifests:
        for path in (ROOT / "artifacts" / collection).glob("*/metadata.json"):
            key = path.parent.name
            metadata = json.loads(path.read_text(encoding="utf-8"))
            assert key == metadata["model_key"]
            assert metadata["checkpoint"] == models[key]["checkpoint"]
            assert metadata["probe_scale"] == models[key]["probe_scale"]
            assert metadata["foundation_layers"] == method["foundation_layers"]
            assert metadata["num_states"] == (5 if key == "llama70" else 6)
            assert key not in found
            found.add(key)
    assert found == set(models)


def test_model_and_tokenizer_share_the_configured_snapshot(monkeypatch):
    import re
    from unittest.mock import MagicMock

    from lotr import model

    backbone = MagicMock()
    tokenizer = MagicMock()
    monkeypatch.setattr(model.AutoModelForCausalLM, "from_pretrained", backbone)
    monkeypatch.setattr(model.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(model, "HeadGateHooks", MagicMock())
    for spec in load("models.yaml")["models"].values():
        revision = spec["revision"]
        assert re.fullmatch("[0-9a-f]{40}", revision)
        model.load_model(spec["checkpoint"], revision=revision, device="cpu")
        for loader in (backbone, tokenizer):
            assert loader.call_args.args[0] == spec["checkpoint"]
            assert loader.call_args.kwargs["revision"] == revision

    model.load_model("local/backbone", device="cpu")
    for loader in (backbone, tokenizer):
        assert "revision" not in loader.call_args.kwargs
