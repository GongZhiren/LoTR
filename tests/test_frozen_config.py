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
