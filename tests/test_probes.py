import numpy as np
import torch

from lotr.probes import fit_layer_probes


def test_layer_probes_fit_selected_rows_of_a_memory_map(tmp_path):
    rng = np.random.default_rng(0)
    readouts = np.lib.format.open_memmap(
        tmp_path / "r.npy", mode="w+", dtype=np.float16, shape=(40, 3, 4)
    )
    readouts[:] = rng.normal(size=(40, 3, 4))
    rows = np.arange(0, 40, 2)
    targets = torch.softmax(torch.randn(len(rows), 2), dim=-1)
    probes, metrics = fit_layer_probes(
        readouts, targets, rows=rows, foundation_layers=1, epochs=2, device="cpu"
    )
    state = probes.portable_state_dict()
    assert sorted(state) == [
        "layers.1.bias",
        "layers.1.weight",
        "layers.2.bias",
        "layers.2.weight",
    ]
    assert state["layers.2.weight"].shape == (2, 4)
    assert set(metrics) == {"layer_1_validation_bce", "layer_2_validation_bce"}
