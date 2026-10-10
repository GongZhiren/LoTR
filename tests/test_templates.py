from types import SimpleNamespace

import torch

from lotr.templates import fit_pathway_templates


class Hooks:
    def __init__(self):
        self.value = None

    def set(self, value):
        self.value = value


class FrozenToyBundle:
    def __init__(self):
        self.device = torch.device("cpu")
        self.tokenizer = SimpleNamespace(pad_token_id=0)
        self.model = SimpleNamespace(
            config=SimpleNamespace(num_hidden_layers=2, num_attention_heads=2)
        )
        self.hooks = Hooks()

    def forward(self, input_ids, *, attention_mask=None, gates=None, **_):
        self.hooks.set(gates)
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, 4)
        signal = gates[1].mean()
        logits[..., 1] = signal
        logits[..., 2] = -signal
        return SimpleNamespace(logits=logits)


def test_gradient_template_fitter_preserves_contract():
    bundle = FrozenToyBundle()
    correct = {0: [[1, 1, 1]] * 4, 1: [[1, 1, 1]] * 4}
    incorrect = {0: [[2, 2, 2]] * 4, 1: [[2, 2, 2]] * 4}
    templates = fit_pathway_templates(
        bundle,
        correct,
        incorrect,
        num_states=2,
        foundation_layers=1,
        steps=2,
        sentences_per_update=2,
        batch_size=2,
    )
    assert templates.shape == (2, 2, 2)
    assert torch.all(templates[:, 0] == 1)
    assert torch.all((templates >= 0) & (templates <= 1))
    assert bundle.hooks.value is None


def test_template_pools_filter_truncate_and_stop_when_full():
    from lotr.templates import build_template_pools

    sentences = [
        ([1] * 5, 0, True),  # too short: skipped
        (list(range(20)), 0, True),
        (list(range(20)), 0, False),
        (list(range(30)), 1, True),
        (list(range(30)), 1, False),
        (list(range(40)), 0, True),  # pools already full: never visited
    ]
    correct, incorrect = build_template_pools(
        sentences, num_states=2, per_class=1, max_tokens=10, min_tokens=8
    )
    assert correct[0] == [list(range(10))]
    assert incorrect[1] == [list(range(10))]
    assert all(len(pool) == 1 for pool in (*correct.values(), *incorrect.values()))
