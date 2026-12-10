"""WGAN-GP conditionnel MLP (générateur + critique) et pénalité de gradient.

Implémentation originale (pas de code tiers repris), d'après Gulrajani et al. (2017),
« Improved Training of Wasserstein GANs ».
"""
from __future__ import annotations

import torch
from torch import nn

from src.models.conditioning import ClassEmbedding


def mlp(sizes: list[int], act: nn.Module, final_act: nn.Module | None = None) -> nn.Sequential:
    """Pile Linear + activation."""
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act)
    if final_act is not None:
        layers.append(final_act)
    return nn.Sequential(*layers)


class Generator(nn.Module):
    """G(bruit, classe) -> vecteur de variables normalisées."""

    def __init__(self, n_features: int, n_classes: int, z_dim: int, emb_dim: int, hidden: list[int]) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.emb = ClassEmbedding(n_classes, emb_dim)
        self.net = mlp([z_dim + emb_dim, *hidden, n_features], nn.LeakyReLU(0.2))

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, self.emb(y)], dim=1))


class Critic(nn.Module):
    """D(x, classe) -> score réel (sans normalisation par lot, incompatible avec la GP).

    ``aux_classes`` > 0 ajoute une tête auxiliaire de classification (type AC-GAN, variante C).
    """

    def __init__(self, n_features: int, n_classes: int, emb_dim: int, hidden: list[int], aux_classes: int = 0) -> None:
        super().__init__()
        self.emb = ClassEmbedding(n_classes, emb_dim)
        self.body = mlp([n_features + emb_dim, *hidden], nn.LeakyReLU(0.2), nn.LeakyReLU(0.2))
        self.head = nn.Linear(hidden[-1], 1)
        self.aux = nn.Linear(hidden[-1], aux_classes) if aux_classes else None
        self.aux_body = mlp([n_features, *hidden], nn.LeakyReLU(0.2), nn.LeakyReLU(0.2)) if aux_classes else None

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(torch.cat([x, self.emb(y)], dim=1))).squeeze(1)

    def classify(self, x: torch.Tensor) -> torch.Tensor:
        """Logits de la tête auxiliaire (sans accès à l'étiquette)."""
        assert self.aux is not None and self.aux_body is not None
        return self.aux(self.aux_body(x))


def gradient_penalty(critic: Critic, real: torch.Tensor, fake: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """E[(||∇_x̂ D(x̂, y)||₂ - 1)²] sur des interpolations réel/faux de même classe."""
    eps = torch.rand(real.size(0), 1, device=real.device)
    xh = (eps * real + (1 - eps) * fake).requires_grad_(True)
    out = critic(xh, y)
    grad, = torch.autograd.grad(out.sum(), xh, create_graph=True)
    return ((grad.norm(2, dim=1) - 1.0) ** 2).mean()
