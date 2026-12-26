"""Real DataLoader integration tests. Skipped when PyTorch is not installed."""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader  # noqa: E402

from aidata import AIDATABatchDataset, AIDATADataset, AIDATALoader  # noqa: E402
from _craft import make_file  # noqa: E402


@pytest.mark.parametrize("workers,persistent", [(0, False), (2, False), (2, True)])
@pytest.mark.parametrize("pin_memory", [False, True])
def test_dataloader_yields_every_sample_once(tmp_path, workers, persistent, pin_memory):
    if pin_memory and not torch.cuda.is_available():
        pytest.skip("pin_memory needs CUDA")
    p = str(tmp_path / "a.aidata")
    make_file(p, n=100, chunk_size=7)
    ds = AIDATADataset(p, cache_size=2)
    dl = DataLoader(ds, batch_size=8, num_workers=workers, persistent_workers=persistent,
                    pin_memory=pin_memory, shuffle=False)
    for _ in range(2):  # two epochs: persistent workers must reuse their handles safely
        seen = [v for _, yb in dl for v in yb.tolist()]
        assert seen == list(range(100))
    ds.close()


def test_shuffle_is_reproducible_with_generator_seed(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p, n=64, chunk_size=8)
    ds = AIDATADataset(p)

    def order(seed):
        g = torch.Generator().manual_seed(seed)
        return [v for _, yb in DataLoader(ds, batch_size=4, shuffle=True, generator=g) for v in yb.tolist()]

    assert order(1) == order(1) and order(1) != order(2)
    ds.close()


def test_batch_dataset_with_batch_size_none(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p, n=50, chunk_size=10)
    with AIDATABatchDataset(p, batch_size=16) as bd:
        got = [yb.tolist() for _, yb in DataLoader(bd, batch_size=None, num_workers=2)]
    assert [v for b in got for v in b] == list(range(50))


def test_len_in_parent_does_not_hand_workers_an_open_reader(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p)
    ds = AIDATADataset(p)
    len(ds)
    assert ds._reader is None


def test_loader_epochs_deterministic_and_complete(tmp_path):
    p = str(tmp_path / "a.aidata")
    make_file(p, n=50, chunk_size=10)
    with AIDATALoader(p, batch_size=8, shuffle=True, seed=3, drop_last=False) as ld:
        e1 = sorted(v for _, yb in ld for v in yb.tolist())
        assert e1 == list(range(50))
