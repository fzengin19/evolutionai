from __future__ import annotations

import dataclasses


def test_all_three_weights_only_true_sites_load_a_real_checkpoint(tmp_path):
    """A real AtomicCheckpointStore checkpoint loads through all three sites."""
    import torch

    from calibrate_saturation import build_net_from_checkpoint
    from evolutionai.orchestration.wiring import build_base_network
    from evolutionai.training.checkpoint import AtomicCheckpointStore
    from run_kosu_a import KosuADriver
    from test_run_kosu_a import TINY_SPEC, build_run_a_base_spec

    base_spec = build_run_a_base_spec(TINY_SPEC)
    net = build_base_network(base_spec)
    built = int(sum(p.numel() for p in net.parameters()))
    base_spec = dataclasses.replace(base_spec, expected_param_count=built)
    optim = torch.optim.SGD(net.parameters(), lr=0.0)

    ckpt_path = tmp_path / "base_closing.pt"
    extra = {
        "val_stream": {"seed": 0, "window_starts": [0, 10, 20]},
        "run_spec": {**dataclasses.asdict(base_spec)},
    }
    AtomicCheckpointStore().save(ckpt_path, net, optim, None, step=100, extra=extra)

    driver = KosuADriver(
        run_dir=tmp_path,
        spec=TINY_SPEC,
        device="cpu",
        base_runner=lambda: None,
        restore_base=lambda _session: None,
    )
    driver.base_spec = base_spec

    result = driver._inherited_val_stream_payload()
    assert result is not None and result.get("seed") == 0

    class _Session:
        def __init__(self, net, optim):
            self.net = net
            self.optimizer = optim
            self.state_store = AtomicCheckpointStore()

    net2 = build_base_network(base_spec)
    optim2 = torch.optim.SGD(net2.parameters(), lr=0.0)
    driver._restore_base_into_session(_Session(net2, optim2))

    net3, _spec3 = build_net_from_checkpoint(ckpt_path)
    assert sum(p.numel() for p in net3.parameters()) > 0
