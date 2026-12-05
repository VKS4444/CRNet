"""CRNet: the size budget, output shapes, seeded from-scratch init, and safe checkpoint loading."""
from __future__ import annotations

import pickle

import pytest
import torch

from crbot.config import GRID_H, GRID_W, N_CARDS
from crbot.model import CRNet, count_params, load_ckpt, read_ckpt, save_ckpt


def batch(b=2):
    return (torch.randint(0, 255, (b, 9, 128, 72), dtype=torch.uint8),
            torch.randint(0, 255, (b, N_CARDS, 3, 40, 32), dtype=torch.uint8),
            torch.tensor([3.0, 9.5][:b]))


def test_parameter_budget():
    n = count_params(CRNet())
    assert n < 10_000_000, "problem statement: compact model under 10M parameters"
    assert 1_900_000 < n < 2_000_000                     # 1.95M, as documented in the README


def test_forward_shapes():
    m = CRNet().eval()
    cl, pl, v = m(*batch())
    assert cl.shape == (2, N_CARDS + 1)                   # 4 slots + WAIT
    assert pl.shape == (2, N_CARDS, GRID_H, GRID_W)       # one heatmap per card over the 32x18 tile grid
    assert v.shape == (2,)
    assert torch.isfinite(cl).all() and torch.isfinite(pl).all()


def test_random_init_is_seeded_and_from_scratch():
    torch.manual_seed(0); a = CRNet()
    torch.manual_seed(0); b = CRNet()
    torch.manual_seed(1); c = CRNet()
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)     # reproducible blank weights
    assert any(not torch.equal(sa[k], sc[k]) for k in sa if sa[k].is_floating_point())


def test_checkpoint_roundtrip(tmp_path):
    m = CRNet()
    p = tmp_path / "x.pt"
    save_ckpt(p, m, 7, {"val_loss": 1.5, "note": "ok", "bad": object()})   # non-plain values are dropped
    ck = read_ckpt(p)
    assert ck["epoch"] == 7 and ck["metrics"] == {"val_loss": 1.5, "note": "ok"}
    m2 = load_ckpt(p)
    assert all(torch.equal(m.state_dict()[k], m2.state_dict()[k]) for k in m.state_dict())


class _Evil:
    def __reduce__(self):                                 # would run code if unpickled unsafely
        import os
        return (os.system, ("echo pwned",))


def test_tampered_checkpoint_is_refused(tmp_path):
    p = tmp_path / "evil.pt"
    torch.save({"model": {}, "payload": _Evil()}, p)
    with pytest.raises(pickle.UnpicklingError):
        read_ckpt(p)


@pytest.mark.parametrize("name", ["weights.pkl", "missing.pt"])
def test_only_existing_pt_files_load(tmp_path, name):
    p = tmp_path / name
    if name.endswith(".pkl"):
        p.write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        read_ckpt(p)
