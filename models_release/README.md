# Poids des générateurs — CyberVision Gen

12 générateurs WGAN-GP conditionnels (perceptrons multicouches), un par run, chacun à l'**instantané retenu sur la
validation** (règle de Borda : F1 macro de validation et fidélité de validation ; jamais le test).

| Fichier | Rôle |
|---|---|
| `A_N50`, `B_N50_l10`, `C_N50`, `A_N200`, `B_N200_l0.1`, `C_N200` | générateurs livrés (données de `data/synthetic/`) |
| `B_N50_l0.1`, `B_N50_l1`, `B_N200_l1`, `B_N200_l10` | balayage de λ de la variante B (λ retenu sur la validation) |
| `C_N50_noaux`, `C_N50_nobal` | ablations de C (sans tête auxiliaire ; sans tirage équilibré) |

`manifest.json` donne pour chaque fichier : variante, régime, itération retenue, rôle, configuration complète et
SHA256. Les fichiers sont des copies identiques de `runs/gan/<run>/G_selected.pt` (`scripts/21_release_models.py`).

## Contenu

`state_dict` PyTorch du **générateur seul** (la critique et l'état d'optimisation ne sont pas publiés). Entrée : bruit
gaussien de dimension 64 et identifiant de classe ; sortie : 53 variables **normalisées** (transformation inverse :
`data/processed/transformer.json`, puis post-traitement `src/eval/postprocess.py`).

## Chargement

```python
import torch
from src.models.train import build_models, generate
from src.utils import load_run_config

cfg = load_run_config("configs/gan/C_N50.yaml")
G, _ = build_models(cfg, n_features=53, n_classes=11)
G.load_state_dict(torch.load("models_release/C_N50_G_selected.pt", map_location="cpu"))
Z, y = generate(G, {6: 100}, cfg["model"]["z_dim"], seed=0)   # 100 flux « DoS Slowhttptest » (espace normalisé)
```

Pour des fichiers en unités brutes, post-traités et identiques aux données livrées :
`python scripts/10_generate_synthetic.py --run C_N50`.
