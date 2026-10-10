import torch
from torch import nn

from lotr.hooks import HeadGateHooks


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.o_proj = nn.Identity()

    def forward(self, hidden):
        return self.o_proj(hidden)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Layer(), Layer()])


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Inner()
        self.config = type("Config", (), {"num_attention_heads": 2})()


def test_gate_is_applied_before_output_projection_by_head():
    model = DummyModel()
    hooks = HeadGateHooks(model)
    hooks.set(torch.tensor([[1.0, 0.0], [1.0, 1.0]]))
    hidden = torch.ones(1, 3, 4)
    output = model.model.layers[0].self_attn(hidden)
    assert torch.equal(output[..., :2], torch.ones(1, 3, 2))
    assert torch.equal(output[..., 2:], torch.zeros(1, 3, 2))
    hooks.close()


def test_position_specific_gate_does_not_change_earlier_positions():
    model = DummyModel()
    hooks = HeadGateHooks(model)
    gates = torch.ones(2, 3, 2)
    gates[0, 2, 1] = 0.0
    hooks.set(gates)
    output = model.model.layers[0].self_attn(torch.ones(1, 3, 4))
    assert torch.all(output[:, :2] == 1)
    assert torch.all(output[:, 2, 2:] == 0)
    hooks.close()
