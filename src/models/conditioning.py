"""Conditionnement par classe : embedding appris et échantillonneurs d'étiquettes/lignes réelles."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class ClassEmbedding(nn.Module):
    """Embedding dense d'une étiquette de classe."""

    def __init__(self, n_classes: int, dim: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_classes, dim)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """(n,) entiers -> (n, dim)."""
        return self.emb(y)


class RowSampler:
    """Tire des mini-lots de lignes réelles (Z, y) sur le GPU.

    mode="empirical" : tirage uniforme des lignes (les labels suivent la distribution empirique) — variante A/B.
    mode="balanced"  : classe tirée uniformément puis ligne uniforme dans la classe — conditionnement renforcé (C).
    """

    def __init__(self, Z: np.ndarray, y: np.ndarray, n_classes: int, device: torch.device, mode: str,
                 generator: torch.Generator) -> None:
        self.Z = torch.as_tensor(Z, dtype=torch.float32, device=device)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.long, device=device)
        self.n_classes, self.mode, self.g, self.device = n_classes, mode, generator, device
        # Tirage équilibré vectorisé : index triés par classe, début et effectif de chaque classe
        order = torch.argsort(self.y, stable=True)
        counts = torch.bincount(self.y, minlength=n_classes)
        self.order, self.counts = order, counts
        self.starts = torch.cumsum(counts, 0) - counts
        self.present = torch.nonzero(counts > 0).flatten()

    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Renvoie (Z_batch, y_batch)."""
        if self.mode == "empirical":
            idx = torch.randint(0, len(self.y), (n,), device=self.device, generator=self.g)
            return self.Z[idx], self.y[idx]
        if self.mode == "balanced":
            cls = self.present[torch.randint(0, len(self.present), (n,), device=self.device, generator=self.g)]
            u = torch.rand(n, device=self.device, generator=self.g)
            off = torch.minimum((u * self.counts[cls]).long(), self.counts[cls] - 1)
            idx = self.order[self.starts[cls] + off]
            return self.Z[idx], self.y[idx]
        raise ValueError(f"mode inconnu : {self.mode}")
