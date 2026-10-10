import torch

from lotr.routing import compose_gates, route_from_readouts, state_activations


def test_nonexclusive_sigmoid_and_clipped_composition():
    logits = torch.tensor([[0.0, 0.0], [10.0, 10.0], [-10.0, -10.0]])
    activations = state_activations(logits, 1.0)
    assert torch.allclose(activations[0], torch.tensor([0.5, 0.5]))
    templates = torch.ones(2, 3, 4)
    gates = compose_gates(activations, templates, foundation_layers=1)
    assert torch.all(gates >= 0) and torch.all(gates <= 1)
    assert torch.all(gates[0] == 1)


def test_layer_local_probes_control_layer_local_gates():
    readouts = torch.tensor([[0.0, 0.0], [2.0, -1.0], [-1.0, 2.0]])
    state = {}
    for layer in (1, 2):
        state[f"layers.{layer}.weight"] = torch.eye(2)
        state[f"layers.{layer}.bias"] = torch.zeros(2)
    templates = torch.tensor(
        [
            [[1.0, 1.0], [0.2, 1.0], [0.2, 1.0]],
            [[1.0, 1.0], [1.0, 0.2], [1.0, 0.2]],
        ]
    )
    gates, activations = route_from_readouts(
        readouts, state, templates, foundation_layers=1, probe_scale=0.5
    )
    assert gates.shape == (3, 2)
    assert activations.shape == (3, 2)
    assert torch.all(gates[0] == 1)
    assert not torch.allclose(gates[1], gates[2])
