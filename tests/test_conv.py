"""Tests du WGAN-GP convolutif sur la matrice 8×8 (ablation MLP contre convolutif)."""
from __future__ import annotations

import numpy as np
import torch

from src.data.encode8x8 import to_matrix
from src.models.train import build_models
from src.models.wgan_gp_conv import ConvCritic, ConvGenerator, to_grid
from src.models.wgan_gp_mlp import gradient_penalty
from src.utils import load_run_config

D_FEAT, K = 53, 11


def test_to_grid_matches_encode8x8() -> None:
    x = np.random.default_rng(0).normal(size=(5, D_FEAT)).astype(np.float32)
    assert np.array_equal(to_grid(torch.from_numpy(x), D_FEAT)[:, 0].numpy(), to_matrix(x))


def test_shapes_and_gradient_penalty() -> None:
    torch.manual_seed(0)
    G = ConvGenerator(D_FEAT, K, 64, 16, [128, 64, 32])
    D = ConvCritic(D_FEAT, K, 16, [32, 64, 128], aux_classes=K)
    y = torch.randint(0, K, (8,))
    fake = G(torch.randn(8, 64), y)
    assert fake.shape == (8, D_FEAT)
    assert D(fake, y).shape == (8,)
    assert D.classify(fake).shape == (8, K)
    gp = gradient_penalty(D, torch.randn(8, D_FEAT), fake.detach(), y)
    assert torch.isfinite(gp) and gp >= 0


def test_config_builds_conv_and_mlp_unchanged() -> None:
    G, D = build_models(load_run_config("configs/gan/Cconv_N50.yaml"), D_FEAT, K)
    assert isinstance(G, ConvGenerator) and isinstance(D, ConvCritic) and D.aux is not None
    Gm, Dm = build_models(load_run_config("configs/gan/C_N50.yaml"), D_FEAT, K)
    assert type(Gm).__name__ == "Generator" and type(Dm).__name__ == "Critic"
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert 0.5 < n(G) / n(Gm) < 2 and 0.5 < n(D) / n(Dm) < 2   # budgets de paramètres comparables
