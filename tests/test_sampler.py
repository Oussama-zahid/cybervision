"""Tests de l'échantillonneur de lignes réelles (empirique / équilibré)."""
from __future__ import annotations

import numpy as np
import torch

from src.models.conditioning import RowSampler


def _sampler(mode: str) -> RowSampler:
    y = np.array([0] * 900 + [1] * 90 + [2] * 10)
    Z = np.column_stack([y, np.arange(len(y))]).astype(np.float32)
    g = torch.Generator().manual_seed(0)
    return RowSampler(Z, y, 4, torch.device("cpu"), mode, g)  # classe 3 absente


def test_balanced_uniform_over_present_classes_and_consistent_rows() -> None:
    s = _sampler("balanced")
    Zb, yb = s.sample(30000)
    counts = torch.bincount(yb, minlength=4).numpy()
    assert counts[3] == 0 and np.all(np.abs(counts[:3] / 30000 - 1 / 3) < 0.02)
    assert torch.equal(Zb[:, 0].long(), yb)  # la ligne tirée appartient bien à la classe tirée
    assert len(torch.unique(Zb[yb == 2, 1])) == 10  # toutes les lignes de la petite classe sont atteintes


def test_empirical_follows_data_distribution() -> None:
    _, yb = _sampler("empirical").sample(30000)
    assert abs((yb == 0).float().mean().item() - 0.9) < 0.02
