"""Tableaux bilingues (fr / en) du rapport et de l'article IEEE.

Chaque valeur est lue dans results/ ou configs/ (ou dans le code, pour un paramètre par défaut) au moment de la
génération : aucun chiffre n'est saisi à la main, seuls les libellés sont traduits.
Utilisé par scripts/25_build_docs.py (directive « ::: table NOM [option=valeur ...] »).
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from src.utils import ROOT, load_config

RES = ROOT / "results"
REG = {"reduced_N50": "N = 50", "reduced_N200": "N = 200"}
MOD = {"rf": "RF", "lgbm": "LightGBM", "mlp": "MLP"}
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


@dataclass
class Table:
    """Tableau prêt à être mis en page (cellules déjà formatées)."""
    caption: str
    header: list[str]
    rows: list[list[str]]
    note: str = ""
    source: str = ""
    align: str = ""  # l / c / r par colonne ; défaut : 1re colonne à gauche, les autres centrées
    bold: set[tuple[int, int]] = field(default_factory=set)
    rules: list[int] = field(default_factory=list)  # filet après ces lignes (séparation de blocs)

    def to_dict(self) -> dict:
        ncol = len(self.header)
        align = self.align or ("l" + "c" * (ncol - 1))
        # largeur utile : la plus longue cellule, ou le plus long mot de l'en-tête (l'en-tête peut passer à la ligne)
        lens = [max([max(map(len, self.header[j].split()), default=1)] + [len(r[j]) for r in self.rows])
                for j in range(ncol)]
        return {"caption": self.caption, "header": self.header, "rows": self.rows, "note": self.note,
                "source": self.source, "align": align, "bold": sorted(self.bold), "rules": self.rules,
                "weights": [min(max(n, 4), 34) for n in lens]}


class F:
    """Formatage des nombres selon la langue (virgule décimale en français, point en anglais)."""

    def __init__(self, lang: str) -> None:
        self.lang = lang

    def t(self, fr: str, en: str) -> str:
        return fr if self.lang == "fr" else en

    def n(self, x: float, nd: int = 3) -> str:
        if pd.isna(x):
            return "—"
        s = f"{x:.{nd}f}"
        return (s if self.lang == "en" else s.replace(".", ",")).replace("-", "−")

    def s(self, x: float, nd: int = 3) -> str:
        s = f"{x:+.{nd}f}"
        return (s if self.lang == "en" else s.replace(".", ",")).replace("-", "−")

    def i(self, x: float) -> str:
        s = f"{int(round(x)):,}"
        return s if self.lang == "en" else s.replace(",", "\xa0")

    def g(self, x: float) -> str:
        """Nombre court sans zéros inutiles (0,1 ; 10 ; 2·10⁻⁴)."""
        if x != 0 and (abs(x) < 1e-2 or abs(x) >= 1e5):
            m, e = f"{x:.0e}".split("e")
            m = "" if m == "1" else m + ("·" if self.lang == "fr" else "×")
            return f"{m}10{str(int(e)).translate(SUP)}"
        s = f"{x:g}"
        return s if self.lang == "en" else s.replace(".", ",")

    def ci(self, m: float, lo: float, hi: float, nd: int = 3) -> str:
        sep = " ; " if self.lang == "fr" else ", "
        return f"{self.n(m, nd)} [{self.n(lo, nd)}{sep}{self.n(hi, nd)}]"

    def aug(self, a: str) -> str:
        return {"none": self.t("réel seul", "real only"), "smote": "SMOTE"}.get(a, a)


def _csv(rel: str) -> pd.DataFrame:
    return pd.read_csv(RES / rel)


def _json(rel: str) -> dict:
    return json.loads((RES / rel).read_text(encoding="utf-8"))


def _default_arg(path, func: str, arg: str):
    """Valeur par défaut d'un argument, lue dans le source (sans importer le module ni ses dépendances)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func)
    args = fn.args.args[len(fn.args.args) - len(fn.args.defaults):]
    return next(ast.literal_eval(d) for a, d in zip(args, fn.args.defaults) if a.arg == arg)


def _cleaning() -> pd.DataFrame:
    rep = (RES / "cleaning_report.md").read_text(encoding="utf-8").splitlines()
    rows = [line for line in rep if line.startswith("|")]
    df = pd.DataFrame([[c.strip() for c in r.strip("|").split("|")] for r in rows[2:]],
                      columns=[c.strip() for c in rows[0].strip("|").split("|")])
    return df


# ---------------------------------------------------------------------------------------------------- données
def t_data(f: F, compact: str = "") -> Table:
    df = _cleaning()
    rare = load_config()["reduced"]["rare_classes"]
    num = ["avant", "après nettoyage", "après sous-échant.", "train", "val", "test"]
    if compact:
        num = ["après nettoyage", "train", "val", "test"]
    head = {"avant": f.t("Brut", "Raw"), "après nettoyage": f.t("Après nettoyage", "Cleaned"),
            "après sous-échant.": f.t("Après sous-échant.", "Subsampled"), "train": "Train",
            "val": "Validation", "test": "Test"}
    ns = load_config()["reduced"]["n_per_class"]                      # [200, 50]
    n_lo, n_hi = min(ns), max(ns)
    pct = lambda n, tr: f"{f.n(100 * n / tr, 1)}\xa0%"                # noqa: E731
    rows, shares = [], []
    for _, r in df.iterrows():
        red = (f"{n_lo} / {n_hi}" if r["Label"] in rare else
               (f.t("exclue", "excluded") if r["après nettoyage"] == "0" else f.t("toutes", "all")))
        row = [r["Label"], *[f.i(int(r[c])) for c in num], red]
        if not compact:  # part du train complet que représente le train réduit (le « vrai » pourcentage)
            tr = int(r["train"])
            if r["Label"] in rare:
                row.append(f"{pct(n_lo, tr)} / {pct(n_hi, tr)}")
                shares.append(100 * n_lo / tr)
            else:
                row.append("—" if tr == 0 else "100\xa0%")
        rows.append(row)
    rows.append([f.t("Total", "Total"), *[f.i(df[c].astype(int).sum()) for c in num], ""] + ([""] * (not compact)))
    last = len(rows) - 1
    note = f.t(f"Train réduit : nombre d'exemples par classe rare dans les régimes N = {n_lo} / N = {n_hi}.",
               f"Reduced train: examples per rare class in the N = {n_lo} / N = {n_hi} regimes.")
    header = [f.t("Classe", "Class"), *[head[c] for c in num], f.t("Train réduit", "Reduced train")]
    if not compact:
        header.append(f.t("Part du train", "Share of train"))
        note += f.t(f" Part du train : ce que représente le train réduit dans le train complet de la classe. Un "
                    f"effectif fixe donne des pourcentages inégaux (de {f.n(min(shares), 1)} à {f.n(max(shares), 1)} % "
                    f"pour N = {n_lo}) mais le même nombre d'exemples à chaque classe ; un régime en pourcentage "
                    f"aurait l'inverse, et un plancher fausserait le pourcentage des classes les plus rares.",
                    f" Share of train: what the reduced train represents in the class's full train. A fixed count "
                    f"gives unequal percentages ({f.n(min(shares), 1)} to {f.n(max(shares), 1)} % for N = {n_lo}) but "
                    f"the same number of examples for every class; a percentage regime would do the opposite, and a "
                    f"floor would distort the percentage of the rarest classes.")
    return Table(f.t("Effectifs par classe (nombre de flux) aux étapes de la préparation",
                     "Number of flows per class at each preparation step"),
                 header, rows, note=note, source="results/cleaning_report.md, configs/data.yaml",
                 align="l" + "r" * len(num) + "c" + ("c" * (not compact)),
                 bold={(last, j) for j in range(len(header))}, rules=[last - 1])


def t_dedup(f: F) -> Table:
    df = _csv("dedup_policies.csv")
    d = _json("dedup_policies.json")
    c0, c1, c2 = "lignes valides", "politique 1 (ambigus supprimés)", "politique 2 (première occurrence)"
    sgn = lambda x: "0" if x == 0 else ("+" if x > 0 else "−") + f.i(abs(x))  # noqa: E731
    rows = [[r.Label, f.i(r[c0]), f.i(r[c1]), f.i(r[c2]), sgn(r[c2] - r[c1])] for _, r in df.iterrows()]
    rows.append([f.t("Total", "Total"), f.i(df[c0].sum()), f.i(df[c1].sum()), f.i(df[c2].sum()),
                 sgn(df[c2].sum() - df[c1].sum())])
    last = len(rows) - 1
    ps = d["portscan"]
    first = ", ".join(f"{k} : {f.i(v)}" if f.lang == "fr" else f"{k}: {f.i(v)}"
                      for k, v in ps["groups_first_label"].items())
    return Table(f.t("Effectifs après dédoublonnage selon la politique appliquée aux flux ambigus",
                     "Number of flows after deduplication under each policy for ambiguous flows"),
                 [f.t("Classe", "Class"), f.t("Lignes valides", "Valid rows"),
                  f.t("Politique 1 : ambigus supprimés", "Policy 1: ambiguous removed"),
                  f.t("Politique 2 : première occurrence", "Policy 2: first occurrence"),
                  f.t("Écart (2 − 1)", "Difference (2 − 1)")], rows,
                 note=f.t(f"Flux ambigus : mêmes variables, étiquettes différentes ({f.i(d['ambiguous_groups'])} "
                          f"groupes, {f.i(d['ambiguous_rows'])} lignes). Groupes contenant PortScan : "
                          f"{f.i(ps['groups_with_portscan'])} ; étiquette du premier flux — {first}. La politique 1 "
                          f"est celle de toutes les expériences.",
                          f"Ambiguous flows: same features, different labels ({f.i(d['ambiguous_groups'])} groups, "
                          f"{f.i(d['ambiguous_rows'])} rows). Groups containing PortScan: "
                          f"{f.i(ps['groups_with_portscan'])}; label of the first flow — {first}. Policy 1 is used "
                          f"in every experiment."),
                 source="results/dedup_policies.csv, results/dedup_policies.json (scripts/28_dedup_policies.py)",
                 align="lrrrr", bold={(last, j) for j in range(5)}, rules=[last - 1])


KIND = {"nonneg": ("Non-négativité", "Non-negativity"), "integer": ("Intégralité", "Integrality"),
        "order": ("Ordre", "Order"), "equality": ("Égalité comptable", "Accounting equality"),
        "binary": ("Binaire", "Binary"), "in_set": ("Ensemble de valeurs", "Set membership"),
        "bound": ("Borne", "Bound")}
EXAMPLE = {"nonneg": ("Flow Duration ≥ 0", "Flow Duration ≥ 0"),
           "integer": ("Total Fwd Packets entier", "Total Fwd Packets is an integer"),
           "order": ("Fwd Packet Length Min ≤ Mean ≤ Max", "Fwd Packet Length Min ≤ Mean ≤ Max"),
           "equality": ("Flow Bytes/s = octets × 10⁶ / Flow Duration", "Flow Bytes/s = bytes × 10⁶ / Flow Duration"),
           "binary": ("FIN Flag Count ∈ {0, 1}", "FIN Flag Count ∈ {0, 1}"),
           "in_set": ("Protocol ∈ {0, 6, 17}", "Protocol ∈ {0, 6, 17}"),
           "bound": ("Total Fwd Packets ≥ 1", "Total Fwd Packets ≥ 1")}


def t_constraints(f: F) -> Table:
    c = _csv("constraints_catalog.csv")
    g = c.groupby("kind").kept.agg(["size", "sum"])
    rows = [[f.t(*KIND[k]), f.i(g.loc[k, "size"]), f.i(g.loc[k, "sum"]), f.t(*EXAMPLE[k])] for k in KIND]
    rows.append(["Total", f.i(len(c)), f.i(int(c.kept.sum())), ""])
    last = len(rows) - 1
    return Table(f.t("Catalogue de contraintes de plausibilité", "Catalogue of plausibility constraints"),
                 ["Type", f.t("Candidates", "Candidates"), f.t("Conservées", "Kept"), f.t("Exemple", "Example")],
                 rows, note=f.t("Conservée : respectée par le réel à ≥ 0,999 globalement et ≥ 0,99 dans chaque classe.",
                                "Kept: satisfied by real data at ≥ 0.999 overall and ≥ 0.99 in every class."),
                 source="results/constraints_catalog.csv", align="lccl",
                 bold={(last, j) for j in range(4)}, rules=[last - 1])


# ---------------------------------------------------------------------------------------- configuration
def t_hparams_gan(f: F) -> Table:
    base = load_config("configs/gan/base.yaml")
    m, tr = base["model"], base["train"]
    lam = _json("gan/lambda_choice.json")
    grid = load_config("configs/gan/sweep_B.yaml")["lambdas"]
    cc = load_config("configs/gan/C_N50.yaml")
    cv = load_config("configs/gan/Cconv_N50.yaml")["model"]
    gc, dc = cv["g_channels"], cv["d_channels"]
    ALL = "A, B, C, Cconv"
    hid = lambda h: f"{h[0]} × {len(h)}"  # noqa: E731
    sep = " ; " if f.lang == "fr" else "; "
    rows = [
        [f.t("Bruit z (dimension)", "Noise z (dimension)"), f.i(m["z_dim"]), ALL],
        [f.t("Embedding de classe (dimension)", "Class embedding (dimension)"), f.i(m["emb_dim"]), ALL],
        [f.t("Générateur : couches cachées", "Generator: hidden layers"),
         f"{hid(m['g_hidden'])}, LeakyReLU({f.g(0.2)})" + f.t(", sortie linéaire", ", linear output"), "A, B, C"],
        [f.t("Critique : couches cachées", "Critic: hidden layers"),
         f"{hid(m['d_hidden'])}, LeakyReLU({f.g(0.2)})" + f.t(", sans normalisation", ", no normalization"), "A, B, C"],
        [f.t("Générateur convolutif (matrice 8×8)", "Convolutional generator (8×8 matrix)"),
         f.t(f"dense → {gc[0]}×2×2 ; ConvT 4×4 → {gc[1]}×4×4 ; ConvT 4×4 → {gc[2]}×8×8 ; conv 3×3 → 1×8×8, "
             "cases de remplissage ignorées",
             f"dense → {gc[0]}×2×2; ConvT 4×4 → {gc[1]}×4×4; ConvT 4×4 → {gc[2]}×8×8; conv 3×3 → 1×8×8, "
             "padding cells ignored"), "Cconv"],
        [f.t("Critique convolutif (matrice 8×8)", "Convolutional critic (8×8 matrix)"),
         f.t(f"flux + carte de classe (2 canaux) → conv 3×3 ({dc[0]}) → conv 4×4/2 ({dc[1]}) → conv 4×4/2 "
             f"({dc[2]}) → linéaire ; tête AC-GAN convolutive",
             f"flow + class map (2 channels) → conv 3×3 ({dc[0]}) → conv 4×4/2 ({dc[1]}) → conv 4×4/2 "
             f"({dc[2]}) → linear; convolutional AC-GAN head"), "Cconv"],
        [f.t("Itérations du générateur", "Generator iterations"), f.i(tr["iters"]), ALL],
        [f.t("Taille de lot", "Batch size"), f.i(tr["batch"]), ALL],
        [f.t("Pas de critique par pas de G", "Critic steps per G step"), f.i(tr["n_critic"]), ALL],
        [f.t("Pénalité de gradient λ~GP~", "Gradient penalty λ~GP~"), f.g(tr["gp_lambda"]), ALL],
        [f.t("Optimiseur", "Optimizer"),
         f"Adam, lr = {f.g(tr['lr_g'])}, β = ({f.g(tr['betas'][0])}{', ' if f.lang == 'en' else ' ; '}"
         f"{f.g(tr['betas'][1])})", ALL],
        [f.t("Écrêtage de la norme du gradient", "Gradient-norm clipping"), f.g(tr["grad_clip"]), ALL],
        [f.t("Précision", "Precision"), "float32", ALL],
        [f.t("Instantanés candidats (sélection)", "Candidate snapshots (selection)"),
         f.t(f"{f.i(tr['iters'] // tr['snapshot_every'])}, un tous les {f.i(tr['snapshot_every'])} pas",
             f"{f.i(tr['iters'] // tr['snapshot_every'])}, one every {f.i(tr['snapshot_every'])} steps"), ALL],
        [f.t("Tirage des lignes réelles", "Real-row sampling"),
         f.t("empirique (A, B) ; équilibré par classe (C, Cconv)", "empirical (A, B); class-balanced (C, Cconv)"), ALL],
        [f.t("Pénalité de plausibilité λ", "Plausibility penalty λ"),
         f.t("grille {", "grid {") + sep.join(f.g(x) for x in grid) + "}" + f.t(" ; retenu : ", "; chosen: ")
         + f"{f.g(lam['reduced_N50']['lambda'])} (N = 50), {f.g(lam['reduced_N200']['lambda'])} (N = 200)", "B, C, Cconv"],
        [f.t("Poids de la tête AC-GAN", "AC-GAN head weight"), f.g(cc["aux"]["weight"]), "C, Cconv"],
        [f.t("Graine", "Seed"), f.i(base["seed"]), ALL],
    ]
    return Table(f.t("Hyperparamètres des générateurs (budget identique pour A, B, C et Cconv)",
                     "Generator hyperparameters (identical budget for A, B, C and Cconv)"),
                 [f.t("Paramètre", "Parameter"), f.t("Valeur", "Value"), f.t("Variantes", "Variants")], rows,
                 source="configs/gan/base.yaml, configs/gan/Cconv_N50.yaml, configs/gan/sweep_B.yaml, "
                        "results/gan/lambda_choice.json",
                 align="llc")


def t_hparams_clf(f: F) -> Table:
    b = load_config("configs/baselines.yaml")
    lg, mp, rf = b["classifiers"]["lgbm"], b["classifiers"]["mlp"], b["classifiers"]["rf"]
    n_rf_sel = _default_arg(ROOT / "src" / "eval" / "selection.py", "val_utility", "n_estimators")
    sep = " ; " if f.lang == "fr" else "; "
    rows = [
        ["LightGBM", f.t("évaluation (utilité)", "evaluation (utility)"),
         f.t(f"{lg['n_estimators']} arbres, taux d'apprentissage {f.g(lg['learning_rate'])}, {lg['num_leaves']} feuilles, "
             f"min_child_samples {lg['min_child_samples']}, min_sum_hessian_in_leaf {f.g(lg['min_sum_hessian_in_leaf'])}, "
             f"reg_lambda {f.g(lg['reg_lambda'])}",
             f"{lg['n_estimators']} trees, learning rate {f.g(lg['learning_rate'])}, {lg['num_leaves']} leaves, "
             f"min_child_samples {lg['min_child_samples']}, min_sum_hessian_in_leaf {f.g(lg['min_sum_hessian_in_leaf'])}, "
             f"reg_lambda {f.g(lg['reg_lambda'])}")],
        ["MLP", f.t("évaluation (utilité)", "evaluation (utility)"),
         f.t(f"couches {tuple(mp['hidden_layer_sizes'])}, alpha {f.g(mp['alpha'])}, lot {mp['batch_size']}, "
             f"lr {f.g(mp['learning_rate_init'])}, ≤ {mp['max_iter']} époques, arrêt précoce "
             f"(validation interne {f.g(100 * mp['validation_fraction'])} %, patience {mp['n_iter_no_change']})",
             f"layers {tuple(mp['hidden_layer_sizes'])}, alpha {f.g(mp['alpha'])}, batch {mp['batch_size']}, "
             f"lr {f.g(mp['learning_rate_init'])}, ≤ {mp['max_iter']} epochs, early stopping "
             f"(internal validation {f.g(100 * mp['validation_fraction'])}%, patience {mp['n_iter_no_change']})")],
        [f.t("Forêt aléatoire", "Random forest"), f.t("baselines", "baselines"),
         f.t(f"{rf['n_estimators']} arbres, max_features = {rf['max_features']}",
             f"{rf['n_estimators']} trees, max_features = {rf['max_features']}")],
        [f.t("Forêt aléatoire", "Random forest"), f.t("sélection du checkpoint (validation)",
                                                      "checkpoint selection (validation)"),
         f.t(f"{n_rf_sel} arbres, paramètres par défaut", f"{n_rf_sel} trees, default parameters")],
        ["SMOTE", f.t("référence d'augmentation", "augmentation baseline"),
         f.t(f"k = {b['smote']['k_neighbors']} voisins, par classe rare, espace normalisé",
             f"k = {b['smote']['k_neighbors']} neighbours, per rare class, normalized space")],
        [f.t("Protocole", "Protocol"), f.t("toutes les méthodes", "all methods"),
         f.t("graines {", "seeds {") + ", ".join(map(str, b["seeds"])) + "}" + sep
         + f.t("ratios r ∈ {", "ratios r ∈ {") + ", ".join(map(str, b["ratios"])) + "}" + sep
         + f.t(f"bootstrap {f.i(b['bootstrap']['n'])} rééchantillons, α = {f.g(b['bootstrap']['alpha'])}",
               f"bootstrap {f.i(b['bootstrap']['n'])} resamples, α = {f.g(b['bootstrap']['alpha'])}")],
    ]
    return Table(f.t("Classifieurs d'évaluation et protocole (hyperparamètres fixés a priori)",
                     "Evaluation classifiers and protocol (hyperparameters fixed a priori)"),
                 [f.t("Modèle", "Model"), f.t("Rôle", "Role"), f.t("Hyperparamètres", "Hyperparameters")], rows,
                 source="configs/baselines.yaml, src/eval/selection.py", align="lll")


def t_env(f: F) -> Table:
    e = _json("environment.json")
    rows = [[f.t("Système d'exploitation", "Operating system"), e["os"]],
            [f.t("Processeur", "CPU"), f.t(f"{e['cpu']} ({e['cpu_cores']} cœurs, {e['cpu_threads']} threads)",
                                           f"{e['cpu']} ({e['cpu_cores']} cores, {e['cpu_threads']} threads)")],
            [f.t("Mémoire vive", "RAM"), f"{f.g(e['ram_gb'])} " + f.t("Go", "GB")],
            [f.t("GPU local (régime N = 50)", "Local GPU (N = 50 regime)"),
             f"{e['gpu']} ({f.g(e['gpu_memory_gb'])} {f.t('Go', 'GB')}), CUDA {e['cuda_torch']}"],
            [f.t("GPU distant (régime N = 200)", "Remote GPU (N = 200 regime)"),
             e["remote_gpu"].split(" (")[0] + f.t(" (notebook Kaggle privé)", " (private Kaggle notebook)")],
            ["Python", e["python"]]]
    rows += [[f.t("Bibliothèque", "Library") if i == 0 else "", f"{k} {v}"]
             for i, (k, v) in enumerate(e["packages"].items())]
    return Table(f.t("Environnement matériel et logiciel", "Hardware and software environment"),
                 [f.t("Élément", "Item"), f.t("Valeur", "Value")], rows,
                 source="results/environment.json (scripts/23_environment.py)", align="ll")


def t_compute(f: F) -> Table:
    c = _csv("compute.csv")
    c["used"] = ~c["utilisé"].astype(str).str.startswith("non")
    use = {"GPU local RTX A2000": ("entraînement des GAN, régime N = 50 (y compris Cconv)",
                                   "GAN training, N = 50 regime (including Cconv)"),
           "Kaggle Tesla T4": ("entraînement des GAN, régime N = 200", "GAN training, N = 200 regime"),
           "CPU local": ("grilles d'utilité (baselines, principale, ablation convolutive)",
                         "utility grids (baselines, main, convolutional ablation)")}
    rows = []
    for p, (fr_, en_) in use.items():
        d = c[c.poste == p]
        rows.append([p, f.t(fr_, en_), f.i(d[d.used].secondes.sum()), f.i(d[~d.used].secondes.sum())])
    return Table(f.t("Temps de calcul (secondes)", "Compute time (seconds)"),
                 [f.t("Machine", "Machine"), f.t("Usage", "Use"), f.t("Retenu", "Used"),
                  f.t("Non retenu", "Discarded")], rows,
                 note=f.t("Non retenu : exécutions Kaggle refaites (bundle obsolète, contrôle d'empreinte du code).",
                          "Discarded: Kaggle runs that were redone (stale bundle, code-fingerprint check)."),
                 source="results/compute.csv", align="llrr")


def t_baselines(f: F) -> Table:
    s = _csv("utility/baselines/summary.csv")
    rows, rules = [], []
    for reg in REG:
        for k, mod in enumerate(MOD):
            d = s[(s.regime == reg) & (s.model == mod)]
            row = [REG[reg] if k == 0 else "", MOD[mod]]
            for aug, ratio in (("none", 0), ("smote", 1), ("smote", 4)):
                r = d[(d.augmenter == aug) & (d.ratio == ratio)].iloc[0]
                row.append(f.ci(r.f1_macro_mean, r.f1_macro_ci_lo, r.f1_macro_ci_hi))
            rows.append(row)
        rules.append(len(rows) - 1)
    return Table(f.t("Baselines : F1 macro test des trois classifieurs, moyenne de 3 graines [IC 95 % bootstrap]",
                     "Baselines: macro F1 of the three classifiers on the real test set, mean of 3 seeds [95% "
                     "bootstrap CI]"),
                 [f.t("Régime", "Regime"), f.t("Classifieur", "Classifier"), f.t("Réel seul", "Real only"),
                  "+ SMOTE r = 1", "+ SMOTE r = 4"], rows, rules=rules[:-1],
                 source="results/utility/baselines/summary.csv", align="llccc")


# ------------------------------------------------------------------------------------------- générateurs
def _chosen() -> dict[str, str]:
    lam = _json("gan/lambda_choice.json")
    return {reg: v["chosen_run"] for reg, v in lam.items()}


def t_gan(f: F) -> Table:
    g = _csv("gan/summary.csv")
    chosen = set(_chosen().values())
    g["_n200"] = g.run.str.contains("N200")
    g = g.sort_values(["_n200", "run"])
    rows = []
    for _, r in g.iterrows():
        rows.append([r.run + (" *" if r.run in chosen else ""), REG[r.regime], f.g(r.lambda_plaus),
                     f.i(r.selected_iter), f.n(r.val_f1_macro), f.n(r.val_recall_rare), f.n(r.val_ks_rare),
                     f.n(r.val_w1_rare), f.n(r.active_train_seconds / 60, 1),
                     "Kaggle T4" if r._n200 else "RTX A2000"])
    n50 = int((~g._n200).sum())
    return Table(f.t("Générateurs entraînés : checkpoint retenu et métriques de validation",
                     "Trained generators: selected checkpoint and validation metrics"),
                 ["Run", f.t("Régime", "Regime"), "λ", f.t("Itér. retenue", "Sel. iter."), "F1 val",
                  f.t("Rappel rares val", "Rare recall val"), "KS val", "W1 val",
                  f.t("Temps actif (min)", "Active time (min)"), f.t("Machine", "Machine")], rows,
                 note=f.t("* λ retenu sur la validation. C_N50_noaux / C_N50_nobal : ablations de C (sans tête "
                          "AC-GAN / sans tirage équilibré). Cconv_N50 : C avec générateur et critique convolutifs sur "
                          "la matrice 8×8. KS et W1 : synthétique contre validation réelle, classes rares.",
                          "* λ chosen on validation. C_N50_noaux / C_N50_nobal: ablations of C (no AC-GAN head / "
                          "no balanced sampling). Cconv_N50: C with a convolutional generator and critic on the 8×8 "
                          "matrix. KS and W1: synthetic vs real validation, rare classes."),
                 source="results/gan/summary.csv, results/gan/lambda_choice.json", rules=[n50 - 1])


# ---------------------------------------------------------------------------------------------- benchmark
def _gen_run(regime: str, variant: str) -> str:
    gens = load_config("configs/utility.yaml")["generators"][regime]
    run = gens[variant]
    return _chosen()[regime] if run == "auto" else run


def t_bench(f: F) -> Table:
    u, fid, mem = _csv("utility/main/summary.csv"), _csv("fidelity/summary.csv"), _csv("memorization/summary.csv")
    g = _csv("gan/summary.csv").set_index("run")
    rows, bold, rules = [], set(), []
    for reg in REG:
        start = len(rows)
        for aug in ("none", "smote", "A", "B", "C"):
            ratio = 0 if aug == "none" else 4
            cell = [REG[reg] if aug == "none" else "", f.aug(aug)]
            for mod in ("lgbm", "mlp"):
                r = u[(u.regime == reg) & (u.model == mod) & (u.augmenter == aug) & (u.ratio == ratio)].iloc[0]
                cell.append(f.n(r.f1_macro_mean))
            v = "real_reduced" if aug == "none" else aug
            fr_ = fid[(fid.reference == "heldout") & (fid.regime == reg) & (fid.variant == v)].iloc[0]
            cell += [f.n(fr_.ks_rare), f.n(fr_.w1_rare), f.n(fr_.disc_auc),
                     f.n(fr_["viol_after:rows_any[order]"], 2), f.n(fr_["viol_after:rows_any[equality]"], 2)]
            mr = mem[(mem.regime == reg) & (mem.variant == aug)]
            cell.append(f.n(mr.iloc[0].dcr_ratio_median, 1) if len(mr) else "—")
            cell.append(f.n(g.loc[_gen_run(reg, aug), "active_train_seconds"] / 60, 0)
                        if aug in ("A", "B", "C") else "—")
            rows.append(cell)
        blk = rows[start:]
        for j in (2, 3):  # meilleur F1 du régime
            best = max(float(c[j].replace(",", ".").replace("−", "-")) for c in blk)
            bold |= {(start + i, j) for i, c in enumerate(blk) if float(c[j].replace(",", ".").replace("−", "-")) == best}
        rules.append(len(rows) - 1)
    return Table(f.t("Benchmark des cinq méthodes dans les mêmes conditions (même partition, mêmes classifieurs, "
                     "même quantité ajoutée r = 4, même budget d'entraînement des GAN)",
                     "Benchmark of the five methods under identical conditions (same split, same classifiers, "
                     "same added quantity r = 4, same GAN training budget)"),
                 [f.t("Régime", "Regime"), f.t("Méthode", "Method"), "F1 LightGBM ↑", "F1 MLP ↑", "KS ↓", "W1 ↓",
                  f.t("AUC discr. ↓", "Discr. AUC ↓"), f.t("Viol. ordre ↓", "Order viol. ↓"),
                  f.t("Viol. égalité ↓", "Equality viol. ↓"), f.t("DCR / réel", "DCR / real"),
                  f.t("Entraîn. (min)", "Training (min)")],
                 rows, bold=bold, rules=rules[:-1],
                 note=f.t("F1 macro test (11 classes, moyenne de 3 graines) ; KS, W1, AUC du discriminateur et "
                          "violations (part des lignes, après post-traitement) contre le réel jamais vu, r = 1 ; "
                          "DCR / réel : DCR médiane des lignes ajoutées rapportée à celle du réel jamais vu (r = 4). "
                          "Réel seul : fidélité du train réduit lui-même (plancher). Temps actif d'entraînement du run "
                          "retenu (N = 50 : RTX A2000 ; N = 200 : Tesla T4) ; SMOTE ne s'entraîne pas.",
                          "Macro F1 on the real test set (11 classes, mean of 3 seeds); KS, W1, discriminator AUC "
                          "and violations (share of rows, after post-processing) against unseen real data, r = 1; "
                          "DCR / real: median DCR of the added rows divided by that of unseen real rows (r = 4). "
                          "Real only: fidelity of the reduced train itself (floor). Active training time of the "
                          "selected run (N = 50: RTX A2000; N = 200: Tesla T4); SMOTE needs no training."),
                 source="results/utility/main/summary.csv, results/fidelity/summary.csv, "
                        "results/memorization/summary.csv, results/gan/summary.csv",
                 align="llccccccccc")


def t_utility(f: F) -> Table:
    s = _csv("utility/main/summary.csv")
    rows, rules = [], []
    for reg in REG:
        for aug in ("none", "smote", "A", "B", "C"):
            row = [REG[reg] if aug == "none" else "", f.aug(aug)]
            for mod in ("lgbm", "mlp"):
                for ratio in (1, 4):
                    r = s[(s.regime == reg) & (s.model == mod) & (s.augmenter == aug)
                          & (s.ratio == (0 if aug == "none" else ratio))].iloc[0]
                    row.append("" if aug == "none" and ratio == 4 else
                               f.ci(r.f1_macro_mean, r.f1_macro_ci_lo, r.f1_macro_ci_hi))
            rows.append(row)
        rules.append(len(rows) - 1)
    return Table(f.t("Utilité : F1 macro test, moyenne de 3 graines [IC 95 % bootstrap]",
                     "Utility: macro F1 on the real test set, mean of 3 seeds [95% bootstrap CI]"),
                 [f.t("Régime", "Regime"), f.t("Augmentation", "Augmentation"), "LightGBM r = 1", "LightGBM r = 4",
                  "MLP r = 1", "MLP r = 4"], rows, rules=rules[:-1],
                 note=f.t("Réel seul : sans ajout (colonne r = 1).", "Real only: no added rows (r = 1 column)."),
                 source="results/utility/main/summary.csv", align="llcccc")


def t_paired(f: F, regime: str = "") -> Table:
    p = _csv("utility/main/paired.csv")
    if regime:
        p = p[p.regime == {"N50": "reduced_N50", "N200": "reduced_N200"}[regime]]
    sep = " ; " if f.lang == "fr" else ", "
    rows = [[REG[r.regime], MOD[r.model], str(int(r.ratio)), f"{f.aug(r.a)} − {f.aug(r.b)}",
             f"{f.s(r.f1_macro_diff, 4)} [{f.s(r.f1_macro_ci_lo, 4)}{sep}{f.s(r.f1_macro_ci_hi, 4)}]",
             f.n(r.f1_macro_p_holm), f.s(r.recall_rare_diff, 4)] for r in p.itertuples()]
    return Table(f.t("Comparaisons appariées (test réel, bootstrap apparié, correction de Holm sur les 48 tests)",
                     "Paired comparisons (real test set, paired bootstrap, Holm correction over the 48 tests)"),
                 [f.t("Régime", "Regime"), f.t("Modèle", "Model"), "r", f.t("Comparaison", "Comparison"),
                  f.t("Δ F1 macro [IC 95 %]", "Δ macro F1 [95% CI]"), "p Holm",
                  f.t("Δ rappel rares", "Δ rare recall")], rows,
                 source="results/utility/main/paired.csv (scripts/13_compare.py)", align="lccllcc")


def t_recall(f: F) -> Table:
    s = _csv("utility/main/summary.csv")
    rare = load_config()["reduced"]["rare_classes"]
    rows, rules = [], []
    for reg, mod in (("reduced_N50", "mlp"), ("reduced_N50", "lgbm"), ("reduced_N200", "lgbm"), ("reduced_N200", "mlp")):
        for aug in ("none", "smote", "A", "B", "C"):
            r = s[(s.regime == reg) & (s.model == mod) & (s.augmenter == aug) & (s.ratio == (0 if aug == "none" else 4))]
            rows.append([REG[reg] if aug == "none" else "", MOD[mod] if aug == "none" else "", f.aug(aug),
                         *[f.n(r.iloc[0][f"recall[{c}]"], 2) for c in rare]])
        rules.append(len(rows) - 1)
    short = {"DoS GoldenEye": "GoldenEye", "FTP-Patator": "FTP-Pat.", "DoS slowloris": "slowloris",
             "DoS Slowhttptest": "Slowhttp.", "SSH-Patator": "SSH-Pat.", "PortScan": "PortScan", "Bot": "Bot",
             "Web Attack": "Web Att."}
    return Table(f.t("Rappel test par classe rare (r = 4, moyenne de 3 graines)",
                     "Test recall per rare class (r = 4, mean of 3 seeds)"),
                 [f.t("Régime", "Regime"), f.t("Modèle", "Model"), f.t("Augm.", "Augm."), *[short[c] for c in rare]],
                 rows, rules=rules[:-1], source="results/utility/main/summary.csv", align="lll" + "c" * len(rare))


def t_fidelity(f: F, ref: str = "heldout") -> Table:
    fs, fr_runs = _csv("fidelity/summary.csv"), _csv("fidelity/fidelity_runs.csv")
    vb = fr_runs.groupby(["regime", "reference", "variant"]).mean(numeric_only=True)
    lab = {"real_reduced": f.t("réel réduit (plancher)", "reduced real (floor)"), "smote": "SMOTE", "A": "A",
           "B": "B", "C": "C"}
    rows, rules = [], []
    for reg in REG:
        for v in lab:
            r = fs[(fs.reference == ref) & (fs.regime == reg) & (fs.variant == v)].iloc[0]
            b = vb.loc[(reg, ref, v)]
            before = b.get("viol_before:rows_any[order]")
            rows.append([REG[reg] if v == "real_reduced" else "", lab[v], f.n(r.ks_rare), f.n(r.w1_rare),
                         f.n(r.corr_frob_rare, 2), f.n(r.disc_auc),
                         ("" if pd.isna(before) else f"{f.n(before, 2)} → ") + f.n(b["viol_after:rows_any[order]"], 2),
                         f.n(b["viol_after:rows_any[equality]"], 2)])
        rules.append(len(rows) - 1)
    refname = f.t("réel jamais vu", "unseen real") if ref == "heldout" else "test"
    return Table(f.t(f"Fidélité et plausibilité des classes rares (référence : {refname}, r = 1, 3 graines)",
                     f"Fidelity and plausibility of the rare classes (reference: {refname}, r = 1, 3 seeds)"),
                 [f.t("Régime", "Regime"), f.t("Données", "Data"), "KS ↓", "W1 ↓", "‖Δcorr‖~F~ ↓",
                  f.t("AUC discr. ↓", "Discr. AUC ↓"), f.t("Ordre : avant → après PP", "Order: before → after PP"),
                  f.t("Égalité après PP", "Equality after PP")], rows, rules=rules[:-1],
                 note=f.t("Violations : part des lignes violant au moins une contrainte du type ; le réel en viole 0. "
                          "PP : post-traitement commun.",
                          "Violations: share of rows violating at least one constraint of the type; real data "
                          "violate none. PP: common post-processing."),
                 source="results/fidelity/summary.csv, results/fidelity/fidelity_runs.csv", align="llcccccc")


def t_plaus(f: F) -> Table:
    """Régime principal N50 : violations par type de contrainte, avant -> après la projection (post-traitement)."""
    kept = _csv("constraints_catalog.csv")
    n = kept[kept.kept.astype(str) == "True"].groupby("kind").size()
    vals: dict[str, pd.Series] = {}
    for rel, variants in (("fidelity/fidelity_runs.csv", ["smote", "A", "B", "C"]),
                          ("fidelity_conv/fidelity_runs.csv", ["Cconv"])):
        r = _csv(rel)
        m = r[(r.reference == "heldout") & (r.regime == "reduced_N50")].groupby("variant").mean(numeric_only=True)
        vals.update({v: m.loc[v] for v in variants})
    kinds = [("nonneg", "Positivité", "Non-negativity"), ("bound", "Borne inférieure", "Lower bound"),
             ("integer", "Intégralité", "Integrality"), ("binary", "Binaires", "Binary"),
             ("in_set", "Modalités", "Categories"), ("order", "Ordre", "Order"), ("equality", "Égalité", "Equality"),
             ("all", "Au moins une", "At least one")]
    rows = []
    for k, fr_, en in kinds:
        row = [f.t(fr_, en), str(int(n.sum() if k == "all" else n[k]))]
        row += [f"{f.n(s[f'viol_before:rows_any[{k}]'], 2)} → {f.n(s[f'viol_after:rows_any[{k}]'], 2)}"
                for s in vals.values()]
        rows.append(row)
    return Table(f.t("Plausibilité à N = 50 : part des lignes violant au moins une contrainte de chaque type, "
                     "avant → après la projection (r = 1, 3 graines)",
                     "Plausibility at N = 50: share of rows violating at least one constraint of each type, "
                     "before → after projection (r = 1, 3 seeds)"),
                 [f.t("Type de contrainte", "Constraint type"), f.t("Nombre", "Count"),
                  *[f.aug(v) for v in vals]], rows, rules=[4, 6],
                 note=f.t("Projection : post-traitement commun (section [[sec:pp]]), qui ne traite que les "
                          "contraintes à une variable. Avant projection, même les valeurs nulles du réel ressortent "
                          "très légèrement négatives après un aller-retour par la transformation (précision float32) : "
                          "ces contraintes n'ont de sens qu'après projection. Le train réduit réel ne viole aucune de "
                          "ces contraintes.",
                          "Projection: common post-processing, which only handles single-variable constraints. "
                          "Before projection, even the zero values of real data come out very slightly negative after "
                          "a round trip through the transformation (float32 precision): these constraints are only "
                          "meaningful after projection. The real reduced train violates none of these constraints."),
                 source="results/fidelity/fidelity_runs.csv, results/fidelity_conv/fidelity_runs.csv, "
                        "results/constraints_catalog.csv", align="lc" + "c" * len(vals))


def t_conv(f: F) -> Table:
    """Ablation d'architecture à N = 50 : C (perceptrons) contre Cconv (convolutifs sur la matrice 8×8)."""
    g = _csv("gan/summary.csv").set_index("run")
    u = _csv("utility/conv/summary.csv")
    fid, fruns = _csv("fidelity_conv/summary.csv"), _csv("fidelity_conv/fidelity_runs.csv")
    mem = _csv("memorization_conv/summary.csv")
    gens = load_config("configs/utility_conv.yaml")["generators"]["reduced_N50"]
    reg, cols = "reduced_N50", ("C", "Cconv")
    vb = fruns[(fruns.reference == "heldout") & (fruns.regime == reg)].groupby("variant").mean(numeric_only=True)

    def run(v: str) -> pd.Series:
        return g.loc[_gen_run(reg, v) if v in ("A", "B", "C") else gens[v]]

    def util(v: str, mod: str, ratio: int) -> str:
        r = u[(u.regime == reg) & (u.model == mod) & (u.augmenter == v) & (u.ratio == ratio)].iloc[0]
        return f.ci(r.f1_macro_mean, r.f1_macro_ci_lo, r.f1_macro_ci_hi)

    def fi(v: str) -> pd.Series:
        return fid[(fid.reference == "heldout") & (fid.regime == reg) & (fid.variant == v)].iloc[0]

    def me(v: str) -> pd.Series:
        return mem[(mem.regime == reg) & (mem.variant == v)].iloc[0]

    spec = [
        (f.t("Paramètres de G / de D", "Parameters of G / D"),
         lambda v: f"{f.i(run(v).n_params_G)} / {f.i(run(v).n_params_D)}"),
        (f.t("Temps actif d'entraînement (min)", "Active training time (min)"),
         lambda v: f.n(run(v).active_train_seconds / 60, 0)),
        (f.t("Itération retenue (validation)", "Selected iteration (validation)"), lambda v: f.i(run(v).selected_iter)),
        ("KS val ↓", lambda v: f.n(run(v).val_ks_rare)), ("W1 val ↓", lambda v: f.n(run(v).val_w1_rare)),
        ("F1 val ↑", lambda v: f.n(run(v).val_f1_macro)),
        (f.t("F1 test LightGBM r = 1", "Test F1 LightGBM r = 1"), lambda v: util(v, "lgbm", 1)),
        (f.t("F1 test LightGBM r = 4", "Test F1 LightGBM r = 4"), lambda v: util(v, "lgbm", 4)),
        (f.t("F1 test MLP r = 1", "Test F1 MLP r = 1"), lambda v: util(v, "mlp", 1)),
        (f.t("F1 test MLP r = 4", "Test F1 MLP r = 4"), lambda v: util(v, "mlp", 4)),
        ("KS ↓", lambda v: f.n(fi(v).ks_rare)), ("W1 ↓", lambda v: f.n(fi(v).w1_rare)),
        (f.t("AUC du discriminateur ↓", "Discriminator AUC ↓"), lambda v: f.n(fi(v).disc_auc)),
        (f.t("Viol. ordre : avant → après", "Order viol.: before → after"),
         lambda v: f"{f.n(vb.loc[v]['viol_before:rows_any[order]'], 2)} → "
                   f"{f.n(vb.loc[v]['viol_after:rows_any[order]'], 2)}"),
        (f.t("Viol. égalité après", "Equality viol. after"),
         lambda v: f.n(vb.loc[v]["viol_after:rows_any[equality]"], 2)),
        (f.t("DCR médiane / réel jamais vu", "Median DCR / unseen real"), lambda v: f.n(me(v).dcr_ratio_median, 1)),
        (f.t("Quasi-doublons ; doublons exacts (train / test)", "Near-dup.; exact dup. (train / test)"),
         lambda v: f"{f.n(me(v).near_dup_rate_syn)} ; {f.i(me(v).exact_in_full_train)} / {f.i(me(v).exact_in_test)}"
         if f.lang == "fr" else
         f"{f.n(me(v).near_dup_rate_syn)}; {f.i(me(v).exact_in_full_train)} / {f.i(me(v).exact_in_test)}"),
    ]
    rows = [[lab, *[fn(v) for v in cols]] for lab, fn in spec]
    return Table(f.t("Ablation d'architecture à N = 50 : C (perceptrons multicouches) contre Cconv (convolutifs sur "
                     "la matrice 8×8), mêmes ingrédients et même budget",
                     "Architecture ablation at N = 50: C (multilayer perceptrons) vs Cconv (convolutional on the "
                     "8×8 matrix), same ingredients and same budget"),
                 [f.t("Indicateur", "Indicator"), f.t("C (MLP)", "C (MLP)"), f.t("Cconv (convolutif)", "Cconv (conv.)")],
                 rows, rules=[1, 5, 9, 14],
                 note=f.t("Validation : instantané retenu (KS, W1 : classes rares). Test : F1 macro, moyenne de 3 graines "
                          "[IC 95 % bootstrap]. Fidélité et plausibilité : contre le réel jamais vu, r = 1 ; "
                          "mémorisation : r = 4. Une graine par générateur.",
                          "Validation: selected snapshot (KS, W1: rare classes). Test: macro F1, mean of 3 seeds "
                          "[95% bootstrap CI]. Fidelity and plausibility: against unseen real data, r = 1; "
                          "memorization: r = 4. One seed per generator."),
                 source="results/gan/summary.csv, results/utility/conv/summary.csv, results/fidelity_conv/, "
                        "results/memorization_conv/summary.csv", align="lcc")


def t_conv_paired(f: F) -> Table:
    """Famille de tests séparée de l'ablation convolutive (Holm sur ces seules comparaisons)."""
    p = _csv("utility/conv/paired.csv")
    sep = " ; " if f.lang == "fr" else ", "
    rows = [[MOD[r.model], str(int(r.ratio)), f"{f.aug(r.a)} − {f.aug(r.b)}",
             f"{f.s(r.f1_macro_diff, 4)} [{f.s(r.f1_macro_ci_lo, 4)}{sep}{f.s(r.f1_macro_ci_hi, 4)}]",
             f.n(r.f1_macro_p_holm), f.s(r.recall_rare_diff, 4)] for r in p.itertuples()]
    bold = {(i, 4) for i, r in enumerate(p.itertuples()) if r.f1_macro_p_holm < 0.05}
    return Table(f.t(f"Ablation convolutive à N = 50 : comparaisons appariées (famille séparée, Holm sur les {len(p)} "
                     "tests)",
                     f"Convolutional ablation at N = 50: paired comparisons (separate family, Holm over the {len(p)} "
                     "tests)"),
                 [f.t("Modèle", "Model"), "r", f.t("Comparaison", "Comparison"),
                  f.t("Δ F1 macro [IC 95 %]", "Δ macro F1 [95% CI]"), "p Holm",
                  f.t("Δ rappel rares", "Δ rare recall")], rows, bold=bold,
                 note=f.t("En gras : p Holm < 0,05. Ces tests ne modifient pas la famille principale (annexe A).",
                          "Bold: Holm p < 0.05. These tests leave the main family (appendix A) unchanged."),
                 source="results/utility/conv/paired.csv (scripts/13_compare.py --config configs/utility_conv.yaml)",
                 align="lclccc")


def t_memo(f: F) -> Table:
    m = _csv("memorization/summary.csv")
    taus = _json("memorization/thresholds.json")
    rows, rules = [], []
    for i, r in enumerate(m.itertuples()):
        rows.append([REG[r.regime] if i in (0, 4) else "", f.aug(r.variant), f.n(r.dcr_median_syn, 4),
                     f.n(r.dcr_median_ref, 4), f.n(r.dcr_ratio_median, 2), f.n(r.near_dup_rate_syn),
                     f.n(r.near_dup_rate_ref), f"{f.n(r.exact_in_full_train)} / {f.n(r.exact_in_test)}"])
    rules = [3]
    tau = " ; ".join(f"{REG[k]} : {v['tau']:.2e}" for k, v in taus.items())
    tau = tau.replace(".", ",") if f.lang == "fr" else tau.replace(" : ", ": ").replace(" ; ", "; ")
    return Table(f.t("Mémorisation : DCR intra-classe vers le train réduit (r = 4, 3 graines)",
                     "Memorization: within-class DCR to the reduced train (r = 4, 3 seeds)"),
                 [f.t("Régime", "Regime"), f.t("Données", "Data"), f.t("DCR méd. synth.", "Median DCR synth."),
                  f.t("DCR méd. réel jamais vu", "Median DCR unseen real"), f.t("Rapport", "Ratio"),
                  f.t("Quasi-doublons synth.", "Near-dup. synth."), f.t("Quasi-doublons réel", "Near-dup. real"),
                  f.t("Doublons exacts (train / test)", "Exact dup. (train / test)")], rows, rules=rules,
                 note=f.t(f"Seuil τ de quasi-doublon = quantile 5 % des DCR de validation ({tau}).",
                          f"Near-duplicate threshold τ = 5% quantile of validation DCRs ({tau})."),
                 source="results/memorization/summary.csv, results/memorization/thresholds.json", align="llcccccc")


def t_robust(f: F) -> Table:
    st = _csv("robustness/paired_stability.csv")
    sep = " ; " if f.lang == "fr" else ", "
    rows = [[MOD[r.model], str(int(r.ratio)), f"{f.aug(r.a)} − {f.aug(r.b)}", f.s(r.f1_macro_diff),
             f.n(r.f1_macro_p_holm), f"{f.s(r.diff_min)}{sep}{f.s(r.diff_max)}",
             f.t("oui", "yes") if r.sign_stable else f.t("non", "no")] for r in st.itertuples()]
    bold = {(i, 6) for i, r in enumerate(st.itertuples()) if r.sign_stable}
    return Table(f.t("N = 50 : écarts de F1 macro sous un décalage de ± 1 ulp (float32) des lignes ajoutées",
                     "N = 50: macro-F1 differences under a ± 1 ulp (float32) shift of the added rows"),
                 [f.t("Modèle", "Model"), "r", f.t("Comparaison", "Comparison"), f.t("Δ F1 grille", "Δ F1 grid"),
                  "p Holm", f.t("Δ min ; max (± 1 ulp)", "Δ min, max (± 1 ulp)"),
                  f.t("Signe stable", "Stable sign")], rows, bold=bold,
                 note=f.t("Δ min ; max : sur toutes les combinaisons de versions (telle quelle, +1 ulp, −1 ulp) "
                          "des deux méthodes comparées (moyenne de 3 graines).",
                          "Δ min, max: over all combinations of versions (as is, +1 ulp, −1 ulp) of the two "
                          "compared methods (mean of 3 seeds)."),
                 source="results/robustness/paired_stability.csv (scripts/20_robustness.py)", align="lclcccc")


TABLES: dict[str, Callable[..., Table]] = {
    "data": t_data, "dedup": t_dedup, "constraints": t_constraints, "hparams_gan": t_hparams_gan, "hparams_clf": t_hparams_clf,
    "env": t_env, "compute": t_compute, "baselines": t_baselines, "gan": t_gan, "bench": t_bench, "utility": t_utility, "paired": t_paired,
    "recall": t_recall, "fidelity": t_fidelity, "plaus": t_plaus, "memo": t_memo, "robust": t_robust,
    "conv": t_conv, "conv_paired": t_conv_paired,
}


def make(name: str, lang: str, **opts: str) -> Table:
    """Construit le tableau ``name`` dans la langue ``lang``."""
    return TABLES[name](F(lang), **opts)
