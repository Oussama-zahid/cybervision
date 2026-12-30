"""WGAN-GP conditionnel convolutif sur la matrice 8×8 (ablation « MLP contre convolutif »).

Même interface que ``wgan_gp_mlp`` : G(z, y) renvoie le vecteur des variables normalisées et D(x, y) un score,
si bien que la boucle d'entraînement, la pénalité de gradient, la pénalité de plausibilité (B), la tête
auxiliaire (C), la sélection, la génération et le post-traitement sont inchangés. Seule l'architecture change :
le vecteur est rangé ligne par ligne dans la matrice 8×8 de ``src.data.encode8x8`` ; les cases de remplissage
(au-delà des variables) valent 0 à l'entrée du critique et sont ignorées en sortie du générateur.
Implémentation originale, d'après Radford et al. (DCGAN, 2016) pour la forme des couches et Gulrajani et al.
(2017) pour la pénalité de gradient ; pas de normalisation par lot dans le critique (incompatible avec la GP).
"""
from __future__ import annotations

import torch
from torch import nn

from src.data.encode8x8 import SIDE
from src.models.conditioning import ClassEmbedding


def to_grid(x: torch.Tensor, n_features: int) -> torch.Tensor:
    """(B, d) -> (B, 1, 8, 8), cases de remplissage à 0 (même rangement que ``encode8x8.to_matrix``)."""
    pad = x.new_zeros(x.size(0), SIDE * SIDE - n_features)
    return torch.cat([x, pad], dim=1).view(-1, 1, SIDE, SIDE)


def conv_body(in_ch: int, channels: list[int]) -> nn.Sequential:
    """8×8 -> 8×8 -> 4×4 -> 2×2, puis mise à plat."""
    c0, c1, c2 = channels
    return nn.Sequential(
        nn.Conv2d(in_ch, c0, 3, padding=1), nn.LeakyReLU(0.2),
        nn.Conv2d(c0, c1, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        nn.Conv2d(c1, c2, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
        nn.Flatten())


class ConvGenerator(nn.Module):
    """G(bruit, classe) -> matrice 8×8 -> vecteur des variables (cases de remplissage ignorées)."""

    def __init__(self, n_features: int, n_classes: int, z_dim: int, emb_dim: int, channels: list[int]) -> None:
        super().__init__()
        if n_features > SIDE * SIDE:
            raise ValueError(f"{n_features} variables > {SIDE * SIDE} cases")
        self.z_dim, self.n_features, self.c0 = z_dim, n_features, channels[0]
        c0, c1, c2 = channels
        self.emb = ClassEmbedding(n_classes, emb_dim)
        self.fc = nn.Linear(z_dim + emb_dim, c0 * 2 * 2)
        self.net = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(c0, c1, 4, stride=2, padding=1), nn.LeakyReLU(0.2),  # 2×2 -> 4×4
            nn.ConvTranspose2d(c1, c2, 4, stride=2, padding=1), nn.LeakyReLU(0.2),  # 4×4 -> 8×8
            nn.Conv2d(c2, 1, 3, padding=1))                                          # une valeur par case

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.fc(torch.cat([z, self.emb(y)], dim=1)).view(-1, self.c0, 2, 2)
        return self.net(h).flatten(1)[:, :self.n_features]


class ConvCritic(nn.Module):
    """D(x, classe) -> score réel. La classe entre comme une seconde carte 8×8 (plongement projeté).

    ``aux_classes`` > 0 ajoute la tête auxiliaire de la variante C, elle aussi convolutive et sans accès à
    l'étiquette (même rôle que le classifieur distinct de ``wgan_gp_mlp.Critic``).
    """

    def __init__(self, n_features: int, n_classes: int, emb_dim: int, channels: list[int],
                 aux_classes: int = 0) -> None:
        super().__init__()
        self.n_features = n_features
        flat = channels[2] * 2 * 2
        self.emb = ClassEmbedding(n_classes, emb_dim)
        self.emb_map = nn.Linear(emb_dim, SIDE * SIDE)
        self.body = conv_body(2, channels)
        self.head = nn.Linear(flat, 1)
        self.aux = nn.Linear(flat, aux_classes) if aux_classes else None
        self.aux_body = conv_body(1, channels) if aux_classes else None

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        e = self.emb_map(self.emb(y)).view(-1, 1, SIDE, SIDE)
        return self.head(self.body(torch.cat([to_grid(x, self.n_features), e], dim=1))).squeeze(1)

    def classify(self, x: torch.Tensor) -> torch.Tensor:
        """Logits de la tête auxiliaire (sans accès à l'étiquette)."""
        assert self.aux is not None and self.aux_body is not None
        return self.aux(self.aux_body(to_grid(x, self.n_features)))
