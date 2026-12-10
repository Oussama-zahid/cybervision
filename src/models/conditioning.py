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
        self.y = torch.as_tensor(y, dtype=torch.long, device=device)
        self.n_classes, self.mode, self.g, self.device = n_classes, mode, generator, device
        self.by_class = [torch.nonzero(self.y == c).flatten() for c in range(n_classes)]
        self.present = torch.tensor([c for c in range(n_classes) if len(self.by_class[c]) > 0], device=device)

    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Renvoie (Z_batch, y_batch)."""
        if self.mode == "empirical":
            idx = torch.randint(0, len(self.y), (n,), device=self.device, generator=self.g)
            return self.Z[idx], self.y[idx]
        if self.mode == "balanced":
            cls = self.present[torch.randint(0, len(self.present), (n,), device=self.device, generator=self.g)]
            idx = torch.empty(n, dtype=torch.long, device=self.device)
            for c in cls.unique():
                m = cls == c
                pool = self.by_class[int(c)]
                idx[m] = pool[torch.randint(0, len(pool), (int(m.sum()),), device=self.device, generator=self.g)]
            return self.Z[idx], self.y[idx]
        raise ValueError(f"mode inconnu : {self.mode}")
