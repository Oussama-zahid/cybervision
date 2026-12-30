"""Boucle d'entraînement WGAN-GP conditionnel (variantes A, B, C) avec checkpoints et reprise automatique.

- A : WGAN-GP conditionnel standard (lignes réelles tirées uniformément).
- B : A + λ_plaus × pénalité de plausibilité sur les échantillons générés (perte du générateur).
- C : B ou A + conditionnement renforcé (tirage équilibré des classes et/ou tête auxiliaire AC-GAN).
Logs : runs/gan/<run>/log.csv (pertes critique/générateur, W estimée, GP, pénalité, perte aux.).
"""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.constraints.penalty import PlausibilityPenalty
from src.models.conditioning import RowSampler
from src.models.wgan_gp_conv import ConvCritic, ConvGenerator
from src.models.wgan_gp_mlp import Critic, Generator, gradient_penalty


def build_models(cfg: dict[str, Any], n_features: int, n_classes: int) -> tuple[Generator, Critic]:
    """Instancie G et D selon la configuration (``model.arch`` : ``mlp`` par défaut, ou ``conv`` sur la 8×8)."""
    m = cfg["model"]
    aux = n_classes if cfg.get("aux", {}).get("weight", 0) > 0 else 0
    if m.get("arch", "mlp") == "conv":
        G = ConvGenerator(n_features, n_classes, m["z_dim"], m["emb_dim"], m["g_channels"])
        D = ConvCritic(n_features, n_classes, m["emb_dim"], m["d_channels"], aux_classes=aux)
        return G, D
    G = Generator(n_features, n_classes, m["z_dim"], m["emb_dim"], m["g_hidden"])
    D = Critic(n_features, n_classes, m["emb_dim"], m["d_hidden"], aux_classes=aux)
    return G, D


def _save_state(path: Path, it: int, G, D, oG, oD, gen: torch.Generator) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"iter": it, "G": G.state_dict(), "D": D.state_dict(), "oG": oG.state_dict(),
                "oD": oD.state_dict(), "rng_cuda": gen.get_state(), "rng_cpu": torch.get_rng_state()}, tmp)
    tmp.replace(path)  # écriture atomique : une session interrompue ne corrompt pas le checkpoint


def train_gan(cfg: dict[str, Any], Z: np.ndarray, y: np.ndarray, n_classes: int, run_dir: Path,
              penalty: PlausibilityPenalty | None = None, device: str | None = None) -> dict[str, Any]:
    """Entraîne (ou reprend) un WGAN-GP ; sauvegarde des instantanés du générateur pour la sélection."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr, seed = cfg["train"], int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    snaps = run_dir / "snapshots"
    snaps.mkdir(exist_ok=True)

    G, D = build_models(cfg, Z.shape[1], n_classes)
    G, D = G.to(dev), D.to(dev)
    betas = tuple(tr["betas"])
    oG = torch.optim.Adam(G.parameters(), lr=tr["lr_g"], betas=betas)
    oD = torch.optim.Adam(D.parameters(), lr=tr["lr_d"], betas=betas)
    sampler = RowSampler(Z, y, n_classes, dev, tr["sampler"], gen)
    lam_p = float(cfg.get("plaus", {}).get("lambda", 0.0))
    w_aux = float(cfg.get("aux", {}).get("weight", 0.0))
    if penalty is not None:
        penalty = penalty.to(dev)

    state_path = run_dir / "state.pt"
    start = 0
    if state_path.exists():  # reprise automatique
        st = torch.load(state_path, map_location=dev, weights_only=False)
        G.load_state_dict(st["G"]); D.load_state_dict(st["D"])
        oG.load_state_dict(st["oG"]); oD.load_state_dict(st["oD"])
        gen.set_state(st["rng_cuda"]); torch.set_rng_state(st["rng_cpu"])
        start = int(st["iter"])
        print(f"reprise à l'itération {start}", flush=True)

    log_path = run_dir / "log.csv"
    fields = ["iter", "loss_D", "loss_G", "w_est", "gp", "plaus", "aux_D", "aux_G", "sec"]
    if start == 0 or not log_path.exists():
        with open(log_path, "w", newline="") as fh:
            csv.writer(fh).writerow(fields)
    B, zdim, t0 = tr["batch"], cfg["model"]["z_dim"], time.time()
    acc: dict[str, list[float]] = {k: [] for k in fields[1:-1]}

    for it in range(start + 1, tr["iters"] + 1):
        for _ in range(tr["n_critic"]):
            real, yb = sampler.sample(B)
            with torch.no_grad():
                fake = G(torch.randn(B, zdim, device=dev, generator=gen), yb)
            d_real, d_fake = D(real, yb), D(fake, yb)
            gp = gradient_penalty(D, real, fake, yb)
            loss_D = d_fake.mean() - d_real.mean() + tr["gp_lambda"] * gp
            aux_D = torch.zeros((), device=dev)
            if w_aux > 0:  # tête auxiliaire entraînée sur les lignes réelles uniquement
                aux_D = F.cross_entropy(D.classify(real), yb)
                loss_D = loss_D + w_aux * aux_D
            oD.zero_grad(set_to_none=True)
            loss_D.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), tr["grad_clip"])
            oD.step()

        _, yg = sampler.sample(B)
        fake = G(torch.randn(B, zdim, device=dev, generator=gen), yg)
        loss_G = -D(fake, yg).mean()
        plaus = penalty(fake) if (penalty is not None) else torch.zeros((), device=dev)
        aux_G = F.cross_entropy(D.classify(fake), yg) if w_aux > 0 else torch.zeros((), device=dev)
        total_G = loss_G + lam_p * plaus + w_aux * aux_G
        if not (torch.isfinite(total_G) and torch.isfinite(loss_D)):
            raise FloatingPointError(f"perte non finie à l'itération {it} (G={float(total_G)}, D={float(loss_D)})")
        oG.zero_grad(set_to_none=True)
        total_G.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), tr["grad_clip"])
        oG.step()

        for k, v in [("loss_D", loss_D), ("loss_G", loss_G), ("w_est", d_real.mean() - d_fake.mean()),
                     ("gp", gp), ("plaus", plaus), ("aux_D", aux_D), ("aux_G", aux_G)]:
            acc[k].append(float(v.detach()))
        if it % tr["log_every"] == 0:
            with open(log_path, "a", newline="") as fh:
                csv.writer(fh).writerow([it] + [np.mean(acc[k]) for k in fields[1:-1]] + [round(time.time() - t0, 1)])
            acc = {k: [] for k in fields[1:-1]}
        if it % tr["snapshot_every"] == 0:
            torch.save(G.state_dict(), snaps / f"G_{it:06d}.pt")
        if it % tr["ckpt_every"] == 0 or it == tr["iters"]:
            _save_state(state_path, it, G, D, oG, oD, gen)
    return {"seconds": time.time() - t0, "iters": tr["iters"], "device": str(dev)}


@torch.no_grad()
def generate(G: Generator, counts: dict[int, int], z_dim: int, seed: int, device: str = "cpu",
             batch: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Génère ``counts[c]`` échantillons (espace normalisé) pour chaque classe c."""
    G = G.to(device).eval()
    g = torch.Generator(device=device).manual_seed(seed)
    Zs, ys = [], []
    for c, n in counts.items():
        for s in range(0, n, batch):
            m = min(batch, n - s)
            yb = torch.full((m,), c, dtype=torch.long, device=device)
            Zs.append(G(torch.randn(m, z_dim, device=device, generator=g), yb).cpu().numpy())
            ys.append(np.full(m, c, dtype=np.int64))
    return np.concatenate(Zs).astype(np.float32), np.concatenate(ys)
