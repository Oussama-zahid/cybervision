"""Étape 27 — Présentation de soutenance (PowerPoint), chiffres lus dans results/.

Le texte des diapositives est écrit ci-dessous avec des références {{...}} (même syntaxe que les sources du rapport) :
elles sont résolues par scripts/17_build_article.py, et les nombres saisis à la main sont contrôlés par
scripts/18_check_numbers.py (la génération échoue si l'un d'eux est introuvable dans les résultats). Les données des
graphiques sont lues dans results/ (utilité, fidélité, ablation) et dans src/report/tables.py (effectifs, matériel).
La mise en page est faite par tools/slides/build_deck.js (pptxgenjs) ; PowerPoint exporte ensuite le PDF.
Usage : python scripts/27_build_slides.py [--no-pdf]
Sorties : report/soutenance.pptx, report/soutenance.pdf (notes de l'orateur dans le .pptx)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report.tables import make  # noqa: E402
from src.utils import ROOT  # noqa: E402

OUT = ROOT / "report" / "soutenance"
FIG = "results/figures"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A17, A18, B25 = load("17_build_article"), load("18_check_numbers"), load("25_build_docs")
B25.LANG = "fr"
CHECKED: list[str] = []  # tout texte saisi à la main passe par T() et sera contrôlé


def T(text: str) -> str:
    """Texte de diapositive : références {{...}} résolues depuis results/, typographie française."""
    CHECKED.append(text)
    return B25.typo(A17.build(text, "fr"))


def V(ref: str) -> float:
    """Valeur numérique d'une référence {{...}} (pour les graphiques)."""
    s = A17.build(ref, "fr")
    return float(s.replace("\xa0", "").replace(" ", "").replace(",", ".").replace("−", "-").rstrip("%"))


def fr(x: float, fmt: str) -> str:
    return format(x, fmt).replace("-", "−").replace(".", ",")


def num(cell: str) -> int:
    return int(re.sub(r"\D", "", cell))


# ------------------------------------------------------------------------------------------------ données
SUMMARY = pd.read_csv(ROOT / "results" / "utility" / "main" / "summary.csv")


def summ(regime: str, aug: str, model: str, col: str = "f1_macro_mean") -> float:
    ratio = 0 if aug == "none" else 4
    row = SUMMARY[(SUMMARY.regime == f"reduced_{regime}") & (SUMMARY.augmenter == aug) & (SUMMARY.ratio == ratio)
                  & (SUMMARY.model == model)]
    assert len(row) == 1, (regime, aug, model)
    return float(row[col].iloc[0])


def slides() -> list[dict]:
    S = []
    js = "results/robustness/summary.json"

    # 1 -------------------------------------------------------------------------------------------- titre
    S.append({"kind": "title", "kicker": "Fiche 11 · IA générative visuelle · Soutenance de projet",
              "title": "CyberVision Gen",
              "subtitle": "Synthèse de flux d'intrusion rares par WGAN-GP conditionnel sur CIC-IDS2017",
              "members": ["ZAHID Oussama", "ZITOUNI Ayoub", "KELLAL Saad"],
              "supervisor": "Encadrante : Mme Oumayma Ouedrhiri", "year": "Année universitaire 2026-2027",
              "notes": "ZAHID. Présenter le groupe et le sujet de la fiche 11. Annoncer la question du projet : des flux "
                       "réseau synthétiques produits par un GAN aident-ils à détecter les attaques rares ?"})

    # 2 -------------------------------------------------------------------------------------------- plan
    S.append({"kind": "agenda", "title": "Plan",
              "items": ["Contexte et problématique", "État de l'art", "Approche proposée", "Expérimentation",
                        "Benchmark et résultats", "Discussion, démonstration et conclusion"],
              "notes": "ZAHID. Le plan suit la structure du rapport : contexte, état de l'art, approche, "
                       "expérimentation, benchmark, discussion, puis une courte démonstration en direct."})

    # 3 -------------------------------------------------------------------------------------------- contexte
    data = make("data", "fr").to_dict()
    rows = [r for r in data["rows"] if r[0] != "Total"]
    rows.sort(key=lambda r: -num(r[1]))
    S.append({"kind": "context", "title": T("Les attaques les plus rares sont les plus mal apprises"),
              "chart": {"title": "Flux par classe dans les fichiers bruts de CIC-IDS2017 (échelle logarithmique)",
                        "labels": [r[0] for r in rows], "values": [num(r[1]) for r in rows]},
              "stats": [{"value": T("2 830 743"), "label": T("flux réseau dans les 8 fichiers CSV")},
                        {"value": T("8"), "label": T("classes d'attaque rares étudiées")},
                        {"value": T("N = 50 ou 200"), "label": T("exemples d'entraînement par classe rare : "
                                                                 "le cas « peu de données »")}],
              "notes": T("ZITOUNI. Un détecteur apprend très bien le trafic normal, qui compte des millions de flux, "
                         "et mal les attaques rares. L'idée : compléter les classes rares par des flux synthétiques. "
                         "On se place volontairement dans un cas difficile, avec 50 ou 200 exemples par classe rare.")})

    # 4 -------------------------------------------------------------------------------------------- questions
    S.append({"kind": "questions", "title": T("Quatre questions de recherche"),
              "cards": [{"tag": "Q1", "head": "Utilité", "text": T(
                  "Les flux synthétiques améliorent-ils la détection des classes rares sur un test réel, "
                  "face au réel seul et à SMOTE ?")},
                        {"tag": "Q2", "head": "Plausibilité", "text": T(
                            "Une pénalité fondée sur des contraintes physiques réduit-elle les flux impossibles, "
                            "et cela aide-t-il ?")},
                        {"tag": "Q3", "head": "Conditionnement", "text": T(
                            "Renforcer le conditionnement par classe améliore-t-il la fidélité, et quel ingrédient "
                            "compte ?")},
                        {"tag": "Q4", "head": "Risque", "text": T(
                            "Les générateurs recopient-ils leurs quelques exemples d'entraînement ?")}],
              "footer": T("**Contributions** : une pénalité de plausibilité différentiable · un benchmark de 5 méthodes "
                          "dans les mêmes conditions · une ablation · une étude de robustesse numérique"),
              "notes": T("ZITOUNI. Les quatre questions structurent tout le projet : utilité, plausibilité, "
                         "conditionnement et risque de mémorisation. On y répond une par une dans le benchmark.")})

    # 5 -------------------------------------------------------------------------------------------- état de l'art
    S.append({"kind": "sota", "title": T("État de l'art : cinq travaux de référence"),
              "cards": [
                  {"head": "CIC-IDS2017", "who": T("Sharafaldin et al. [1] ; Engelen et al. [2]"),
                   "idea": T("Jeu de référence ; défauts d'étiquetage et de calcul des flux"),
                   "take": T("Contraintes vérifiées sur le réel ; lecture de l'échec Bot")},
                  {"head": "SMOTE", "who": T("Chawla et al. [3]"),
                   "idea": T("Interpolation entre voisins de la même classe"),
                   "take": T("Référence d'augmentation, à quantité égale")},
                  {"head": "WGAN-GP", "who": T("[4], [5], [6], [7]"),
                   "idea": T("GAN conditionnel, distance de Wasserstein, pénalité de gradient"),
                   "take": T("Variante A")},
                  {"head": "AC-GAN", "who": T("Odena et al. [8]"),
                   "idea": T("Tête auxiliaire qui prédit la classe"),
                   "take": T("Ingrédient de la variante C")},
                  {"head": "CTGAN, table-GAN", "who": T("Xu et al. [9] ; Park et al. [10]"),
                   "idea": T("GAN tabulaires : tirage conditionnel, distance DCR"),
                   "take": T("Tirage équilibré de C ; mesure de mémorisation")}],
              "notes": T("ZITOUNI. Pour chaque travail : l'idée, et ce que nous en reprenons. CIC-IDS2017 et sa "
                         "critique par Engelen, SMOTE comme référence, la lignée GAN, WGAN, WGAN-GP pour la variante A, "
                         "AC-GAN et CTGAN pour la variante C, et la distance DCR pour la mémorisation.")})

    # 6 -------------------------------------------------------------------------------------------- chaîne
    S.append({"kind": "image_points", "title": T("Approche : des CSV bruts à l'évaluation"),
              "image": f"{FIG}/architecture_pipeline.png",
              "points": [{"head": "Partition temporelle figée", "text": T(
                  "Le test : les 30 % les plus récents de chaque fenêtre, sans fuite entre flux voisins")},
                         {"head": "Sélections sur la validation", "text": T(
                             "Checkpoint et poids λ : le test n'est jamais utilisé pour choisir")},
                         {"head": "Mêmes conditions pour tous", "text": T(
                             "Même quantité ajoutée, même post-traitement, mêmes classifieurs")}],
              "notes": T("ZAHID. La chaîne en trois rangées : préparation des données, génération, puis évaluation. "
                         "SMOTE suit le même chemin que les GAN, sans entraînement. Trois règles garantissent une "
                         "comparaison honnête.")})

    # 7 -------------------------------------------------------------------------------------------- architecture
    S.append({"kind": "image_points", "title": T("Trois variantes d'un WGAN-GP conditionnel"),
              "image": f"{FIG}/architecture_gan.png",
              "points": [{"tag": "A", "head": "WGAN-GP conditionnel", "text": T(
                  "G : bruit + classe → 53 variables ; critique sans normalisation ; pénalité de gradient")},
                         {"tag": "B", "head": "+ pénalité de plausibilité", "text": T(
                             "Résidus des {{count:results/constraints_catalog.csv|kept=True}} contraintes ajoutés à "
                             "la perte de G ; λ choisi sur la validation")},
                         {"tag": "C", "head": "+ conditionnement renforcé", "text": T(
                             "Tirage équilibré des classes et tête auxiliaire AC-GAN")}],
              "notes": T("ZAHID. Le générateur reçoit un bruit et la classe demandée, et produit les 53 variables d'un "
                         "flux. Le critique note la ressemblance avec le réel. B ajoute une pénalité calculée en unités "
                         "réelles ; C ajoute le tirage équilibré et la tête AC-GAN. En pointillés : les ajouts de B et C.")})

    # 8 -------------------------------------------------------------------------------------------- données
    S.append({"kind": "stats4", "title": T("Données : nettoyer, découper dans le temps, réduire"),
              "stats": [{"value": T("{{count:results/feature_selection.csv|status=retenue}} / "
                                    "{{count:results/feature_selection.csv|}}"),
                         "label": T("variables retenues (constantes et redondantes retirées), log1p puis "
                                    "standardisation")},
                        {"value": T("{{count:results/constraints_catalog.csv|kept=True}} / "
                                    "{{count:results/constraints_catalog.csv|}}"),
                         "label": T("contraintes de plausibilité conservées, car respectées par le réel")},
                        {"value": T("0,594 · 0,108 · 0,297"),
                         "label": T("fractions train · validation · test de la partition temporelle")},
                        {"value": T("8 × 8"),
                         "label": T("matrice par flux, le format « image » demandé par la fiche (11 cases vides)")}],
              "footer": T("Nettoyage : attaques web regroupées, Infiltration et Heartbleed exclues, doublons supprimés "
                          "(PortScan passe de 158 930 à 1 850 flux)"),
              "notes": T("ZITOUNI. Les transformations sont ajustées sur le seul train réduit. Les contraintes sont "
                         "écrites à la main puis gardées seulement si le réel les respecte. La matrice 8×8 répond à la "
                         "fiche, mais ne crée pas de vraie relation spatiale : d'où un générateur MLP.")})

    # 9 -------------------------------------------------------------------------------------------- environnement
    env = {r[0]: r[1] for r in make("env", "fr").to_dict()["rows"] if r[0]}
    libs = [r[1] for r in make("env", "fr").to_dict()["rows"] if r[0] in ("Bibliothèque", "")][:5]
    comp = make("compute", "fr").to_dict()["rows"]
    hp = make("hparams_gan", "fr").to_dict()["rows"]
    keep = ["Bruit z (dimension)", "Embedding de classe (dimension)", "Générateur : couches cachées",
            "Itérations du générateur", "Taille de lot", "Pas de critique par pas de G", "Pénalité de gradient λ~GP~",
            "Optimiseur", "Instantanés candidats (sélection)", "Pénalité de plausibilité λ"]
    S.append({"kind": "env_hp", "title": T("Matériel, logiciel et hyperparamètres"),
              "left_head": "Matériel et logiciel",
              "left": [f"**GPU local** (N\xa0=\xa050) : {env['GPU local (régime N = 50)']}",
                       f"**GPU distant** (N\xa0=\xa0200) : {env['GPU distant (régime N = 200)']}",
                       f"**CPU** : {env['Processeur']}",
                       f"**Python** {env['Python']} · " + " · ".join(libs),
                       "**Temps actif retenu** : " + " ; ".join(f"{r[2]}\xa0s ({r[0]})" for r in comp)],
              "table": {"header": ["Paramètre", "Valeur"],
                        "rows": [[r[0], r[1]] for r in hp if r[0] in keep]},
              "notes": T("ZITOUNI. Le régime N = 50 a été entraîné sur notre GPU, le régime N = 200 sur Kaggle en "
                         "notebook privé. Les trois variantes ont exactement le même budget : même architecture, même "
                         "nombre d'itérations, même taille de lot.")})

    # 10 ------------------------------------------------------------------------------------------- protocole
    S.append({"kind": "protocol", "title": T("Protocole : quatre axes, le test gardé pour la fin"),
              "rows": [{"head": "Utilité", "text": T(
                  "F1 macro (11 classes) et rappel des classes rares sur le test réel ; LightGBM et MLP, 3 graines ; "
                  "bootstrap apparié et correction de Holm sur {{count:results/utility/main/paired.csv|}} tests")},
                       {"head": "Fidélité", "text": T(
                           "KS, W1, écart des corrélations et AUC d'un discriminateur réel / synthétique, face à du "
                           "réel jamais vu")},
                       {"head": "Plausibilité", "text": T(
                           "Part des lignes qui violent au moins une contrainte d'ordre ou d'égalité")},
                       {"head": "Mémorisation", "text": T(
                           "Distance au plus proche flux d'entraînement (DCR), copies exactes et quasi-doublons")}],
              "callout": T("Règle : le test n'est jamais utilisé pour entraîner, choisir λ, un checkpoint ou un seuil."),
              "notes": T("KELLAL. L'utilité est la question principale, mais un flux utile peut être irréaliste ou "
                         "recopié : d'où les trois autres axes. Les comparaisons sont fixées à l'avance, et la "
                         "correction de Holm évite de trouver des effets par hasard.")})

    # 11 ------------------------------------------------------------------------------------------- benchmark
    meths = ["smote", "A", "B", "C"]
    names = {"none": "Réel seul", "smote": "SMOTE", "A": "A", "B": "B", "C": "C"}
    charts = []
    for reg in ("N50", "N200"):
        charts.append({"title": f"N\xa0=\xa0{reg[1:]}", "cats": [names[m] for m in meths],
                       "series": [{"name": lab, "values": [summ(reg, m, mod) - summ(reg, "none", mod) for m in meths]}
                                  for lab, mod in (("LightGBM", "lgbm"), ("MLP", "mlp"))]})
    base = {reg: {mod: fr(summ(reg, "none", mod), ".3f") for mod in ("lgbm", "mlp")} for reg in ("N50", "N200")}
    S.append({"kind": "chart_two", "title": T("Benchmark : à N = 50, SMOTE et C aident, A et B non"),
              "charts": charts,
              "caption": ("Écart de F1 macro par rapport au réel seul, sur le test réel (r\xa0=\xa04, moyenne de 3 "
                          "graines ; mêmes données, mêmes classifieurs, même budget pour A, B, C). Réel seul : "
                          f"{base['N50']['lgbm']} (LightGBM) et {base['N50']['mlp']} (MLP) à N\xa0=\xa050 ; "
                          f"{base['N200']['lgbm']} et {base['N200']['mlp']} à N\xa0=\xa0200. "
                          "Source : results/utility/main/summary.csv."),
              "notes": T("KELLAL. Chaque barre est le gain de F1 macro par rapport au réel seul. À N = 50, SMOTE et C "
                         "aident, A et B pas. À N = 200, les écarts sont faibles : avec 200 exemples, le détecteur a "
                         "déjà presque tout ce qu'il lui faut.")})

    # 12 ------------------------------------------------------------------------------------------- utilité
    cls = "DoS Slowhttptest"
    S.append({"kind": "chart_stats", "title": T("Utilité : C aide, sans battre SMOTE de façon fiable"),
              "chart": {"type": "column", "title": f"Rappel de {cls} sur le test réel (MLP, N\xa0=\xa050, r\xa0=\xa04)",
                        "cats": [names[m] for m in ["none", *meths]],
                        "series": [{"name": "Rappel", "values": [summ("N50", m, "mlp", f"recall[{cls}]")
                                                                for m in ["none", *meths]]}],
                        "fmt": "0.00", "min": 0, "max": 1, "unit": 0.25},
              "stats": [{"value": T("{{p:N50|mlp|4|C|none|f1_macro_diff|+.3f}}"),
                         "label": T("F1 macro, C − réel seul avec le MLP : significatif et stable")},
                        {"value": T("{{p:N50|lgbm|4|C|none|f1_macro_diff|+.3f}}"),
                         "label": T("même écart avec LightGBM : significatif, mais signe instable sous ± 1 ulp")},
                        {"value": T("{{p:N50|mlp|4|C|smote}}"),
                         "label": T("C − SMOTE (MLP) : avantage non établi")}],
              "notes": T("KELLAL. Le gain vient surtout de DoS Slowhttptest, presque jamais détectée avec le réel seul. "
                         "C et SMOTE la rattrapent ; A beaucoup moins. Face à SMOTE, aucun avantage robuste de C.")})

    # 13 ------------------------------------------------------------------------------------------- ablation
    abl = [("B (λ = 10)", "B_N50_l10"), ("C", "C_N50"), ("C sans tête AC-GAN", "C_N50_noaux"),
           ("C sans tirage équilibré", "C_N50_nobal")]
    S.append({"kind": "chart_stats", "title": T("Ablation : le gain de C vient du tirage équilibré"),
              "chart": {"type": "bar", "title": "KS de validation sur les classes rares (N\xa0=\xa050 ; plus bas = mieux)",
                        "cats": [T(a) for a, _ in abl],
                        "series": [{"name": "KS", "values": [V(f"{{{{g:{r}|val_ks_rare}}}}") for _, r in abl]}],
                        "fmt": "0.000", "min": 0},
              "stats": [{"value": T("{{g:B_N50_l10|val_ks_rare}} → {{g:C_N50|val_ks_rare}}"),
                         "label": T("KS de validation, de B à C")},
                        {"value": T("{{g:C_N50_noaux|val_ks_rare}}"),
                         "label": T("sans la tête AC-GAN : le gain reste")},
                        {"value": T("{{g:C_N50_nobal|val_ks_rare}}"),
                         "label": T("sans le tirage équilibré : retour au niveau de B")}],
              "notes": T("ZAHID. Deux entraînements supplémentaires retirent chacun un ingrédient de C. Sans tirage "
                         "équilibré, on retombe au niveau de B ; sans la tête AC-GAN, rien ne change. Ces mesures sont "
                         "faites sur la validation, pas sur le test.")})

    # 14 ------------------------------------------------------------------------------------------- fidélité
    S.append({"kind": "chart_stats", "title": T("Fidélité : des flux utiles, mais faciles à reconnaître"),
              "chart": {"type": "column", "title": "AUC d'un discriminateur réel / synthétique (0,5 = indiscernable)",
                        "cats": [names[m] for m in meths],
                        "series": [{"name": f"N\xa0=\xa0{reg[1:]}",
                                    "values": [V(f"{{{{f:heldout|{reg}|{m}|disc_auc}}}}") for m in meths]}
                                   for reg in ("N50", "N200")],
                        "fmt": "0.000", "min": 0, "max": 1.1, "unit": 0.25},
              "stats": [{"value": T("{{f:heldout|N50|C|ks_rare}}"),
                         "label": T("KS de C à N = 50, contre {{f:heldout|N50|A|ks_rare}} pour A et "
                                    "{{f:heldout|N50|smote|ks_rare}} pour SMOTE")},
                        {"value": T("{{f:heldout|N50|C|viol_after:rows_any[equality]|.2f}}"),
                         "label": T("part des lignes de C qui violent une égalité comptable (A et B : idem)")},
                        {"value": T("{{f:heldout|N50|B|viol_before:rows_any[order]|.2f}} → "
                                    "{{f:heldout|N50|B|viol_after:rows_any[order]|.2f}}"),
                         "label": T("violations d'ordre de B avant → après post-traitement (A : "
                                    "{{f:heldout|N50|A|viol_before:rows_any[order]|.2f}} → "
                                    "{{f:heldout|N50|A|viol_after:rows_any[order]|.2f}})")}],
              "notes": T("KELLAL. C est bien plus fidèle que A et B, mais moins que SMOTE. Surtout, un discriminateur "
                         "reconnaît presque parfaitement les flux des GAN, et les égalités comptables restent violées. "
                         "La pénalité de B réduit les violations d'ordre, sans gain d'utilité.")})

    # 15 ------------------------------------------------------------------------------------------- mémorisation
    S.append({"kind": "stats4", "title": T("Mémorisation : aucun générateur ne recopie ses exemples"),
              "stats": [{"value": T("0"), "label": T("copie exacte, contre le train réduit, le train complet et le test")},
                        {"value": T("0"), "label": T("quasi-doublon sous le seuil τ (réel jamais vu : "
                                                     "{{m:N50|A|near_dup_rate_ref|.3f}})")},
                        {"value": T("{{m:N50|A|dcr_ratio_median|.0f}}–{{m:N200|B|dcr_ratio_median|.0f}} ×"),
                         "label": T("DCR médiane de A et B rapportée au réel jamais vu : des flux hors de la "
                                    "variété réelle (C : {{m:N50|C|dcr_ratio_median|.1f}}–"
                                    "{{m:N200|C|dcr_ratio_median|.1f}} ×)")},
                        {"value": T("{{m:N200|smote|dcr_ratio_median}}–{{m:N50|smote|dcr_ratio_median}} ×"),
                         "label": T("SMOTE : plus proche du train que du réel frais, comme attendu d'une interpolation")}],
              "notes": T("KELLAL. Avec si peu d'exemples, le risque était que le GAN recopie ses 50 lignes. Ce n'est pas "
                         "le cas : aucune copie, aucun quasi-doublon. Les GAN produisent au contraire des flux loin du "
                         "réel ; c'est SMOTE qui reste le plus proche des données d'entraînement.")})

    # 16 ------------------------------------------------------------------------------------------- robustesse
    S.append({"kind": "image_points", "title": T(
        "Robustesse : {{json:" + js + "|paired_n50.sign_stable|int}} écarts sur "
        "{{json:" + js + "|paired_n50.n|int}} résistent à ± 1 ulp"),
              "image": f"{FIG}/robustness_stability.png",
              "points": [{"head": T("{{json:" + js + "|n_runs_shifted|int}} réentraînements"), "text": T(
                  "Lignes ajoutées décalées d'un ulp (float32) vers le haut, puis vers le bas")},
                         {"head": T("{{json:" + js + "|paired_n50.sign_stable|int}} écarts stables sur "
                                    "{{json:" + js + "|paired_n50.n|int}}"), "text": T(
                             "SMOTE − réel seul ; C − réel seul et C − B avec le MLP")},
                         {"head": T("{{json:" + js + "|paired_n50.significant_but_unstable|int}} sur "
                                    "{{json:" + js + "|paired_n50.significant_holm|int}}"), "text": T(
                             "écarts significatifs après Holm qui peuvent changer de signe, dont tous les C − SMOTE")}],
              "notes": T("ZAHID. Une mise à jour de pandas avait changé des valeurs au dernier bit, et un MLP ne "
                         "redonnait plus le même score. Nous avons donc refait chaque exécution avec les lignes ajoutées "
                         "décalées d'un ulp. En bleu, les conclusions qui tiennent ; nous ne retenons qu'elles.")})

    # 17 ------------------------------------------------------------------------------------------- discussion
    S.append({"kind": "columns3", "title": T("Discussion : ce qui marche, ce qui échoue, les limites"),
              "columns": [{"tag": "+", "head": "Ce qui marche", "items": [
                  T("C aide à N = 50, grâce au tirage équilibré"), T("Aucune mémorisation"),
                  T("B réduit les violations d'ordre")]},
                          {"tag": "−", "head": "Ce qui échoue", "items": [
                              T("Flux reconnus par un discriminateur"),
                              T("Égalités comptables violées : une pénalité moyenne ne suffit pas"),
                              T("Bot : rappel nul pour toutes les méthodes (glissement temporel, étiquettes [2])")]},
                          {"tag": "!", "head": "Limites", "items": [
                              T("Une seule graine par GAN"), T("Utilité instable à N = 50"),
                              T("Variante convolutive 8×8 non réalisée"),
                              T("Un jeu de données, deux classifieurs")]}],
              "notes": T("KELLAL. Le GAN n'est utile que s'il voit assez souvent les classes rares. Les égalités relient "
                         "des variables par des produits et des rapports : un réseau qui génère chaque variable "
                         "« presque juste » les casse. L'échec sur Bot vient des données de test elles-mêmes.")})

    # 18 ------------------------------------------------------------------------------------------- démo
    S.append({"kind": "demo", "title": T("Démonstration en direct"),
              "steps": [{"head": "Tests", "text": T("Tests automatiques du code")},
                        {"head": "Données", "text": T("Partition figée, régime N = 50")},
                        {"head": "Entraînement", "text": T("Variante C, entraînement court sur GPU")},
                        {"head": "Génération", "text": T("Post-traitement, KS, W1, violations")},
                        {"head": "Utilité", "text": T("LightGBM réentraîné : mêmes chiffres que le rapport")},
                        {"head": "Rapport", "text": T("Chaque nombre relu dans les résultats")}],
              "command": r".venv\Scripts\python scripts\demo.py --pause",
              "notes": T("ZAHID. Lancer la commande dans le terminal de VS Code, et appuyer sur Entrée entre les "
                         "étapes. À l'étape Utilité, la démo affiche « identiques à l'article : OUI ». En cas de "
                         "problème : ouvrir report/rapport.pdf.")})

    # 19 ------------------------------------------------------------------------------------------- conclusion
    S.append({"kind": "conclusion", "title": T("Conclusion et perspectives"),
              "left_head": "À retenir",
              "left": [T("Avec 50 exemples par classe rare, un WGAN-GP conditionnel n'aide que si son conditionnement "
                         "est renforcé (variante C)"),
                       T("Gain robuste face au réel seul avec le MLP, mais pas d'avantage établi sur SMOTE"),
                       T("Aucune mémorisation, mais des flux reconnaissables et des égalités violées")],
              "right_head": "Perspectives",
              "right": [T("Générer les variables dérivées par construction (débits, totaux)"),
                        T("Plusieurs graines par générateur ; variante convolutive 8×8"),
                        T("D'autres jeux de données et d'autres classifieurs")],
              "notes": T("ZAHID. Réponse courte aux quatre questions, puis les pistes. Pour un praticien, SMOTE reste "
                         "la référence la plus simple ; un GAN se justifie s'il apporte une propriété que SMOTE n'a "
                         "pas, comme une plausibilité garantie.")})

    # 20 ------------------------------------------------------------------------------------------- équipe
    S.append({"kind": "team", "title": T("Répartition du travail"),
              "members": [{"name": "ZAHID Oussama", "role": "Générateurs et entraînement", "items": [
                  T("Conception et entraînement de A, B et C (GPU local et Kaggle)"),
                  T("Choix de λ et des checkpoints sur la validation ; ablations"),
                  T("Données synthétiques, robustesse, dépôt et notebook")]},
                          {"name": "ZITOUNI Ayoub", "role": "Données", "items": [
                              T("Audit et nettoyage de CIC-IDS2017"),
                              T("Partition temporelle, régimes N50 et N200"),
                              T("Variables, matrice 8×8, contraintes, post-traitement")]},
                          {"name": "KELLAL Saad", "role": "Évaluation", "items": [
                              T("Protocole, baselines et grille d'utilité"),
                              T("Bootstrap apparié et correction de Holm"),
                              T("Fidélité, mémorisation, diagnostic Bot, figures")]}],
              "notes": T("Chaque membre résume sa partie en une phrase. La rédaction et la préparation de la "
                         "soutenance ont été faites ensemble.")})

    # 21 ------------------------------------------------------------------------------------------- fin
    S.append({"kind": "end", "title": "Merci de votre attention", "subtitle": "Questions ?",
              "members": "ZAHID Oussama · ZITOUNI Ayoub · KELLAL Saad",
              "notes": "Tous. Réponses prêtes : pourquoi le F1 macro (déséquilibre) ; pourquoi C ne bat pas SMOTE "
                       "(étude de robustesse) ; pourquoi un MLP et pas un CNN (la matrice 8×8 n'a pas de structure "
                       "spatiale) ; pourquoi l'échec sur Bot (test très différent du train)."})

    # 22 ------------------------------------------------------------------------------------------- références
    src = (ROOT / "report" / "rapport_src.md").read_text(encoding="utf-8")
    refs = re.search(r"^# Références \{-\}\s*$(.*?)^# ", src, flags=re.M | re.S).group(1)
    items = [re.sub(r"\*([^*]+)\*", r"\1", line.strip()) for line in refs.splitlines() if line.strip()]
    S.append({"kind": "refs", "title": "Références", "items": items,
              "notes": "Diapositive de réserve, à montrer si le jury demande une référence."})
    return S


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    deck = slides()
    sections = {0: "Introduction", 4: "État de l'art", 5: "Approche", 7: "Expérimentation", 10: "Benchmark",
                16: "Discussion et conclusion"}
    for i, d in enumerate(deck):
        if i in sections:
            d["section"] = sections[i]
        if "image" in d:
            d["size"] = list(Image.open(ROOT / d["image"]).size)
    missing, checked, refs = A18.check_source("\n\n".join(CHECKED), "fr")
    for m in missing:
        print(f"NON RETROUVÉ : {m[1]!r} — {m[2]}")
    if missing:
        sys.exit(f"{len(missing)} nombre(s) saisi(s) introuvable(s) dans le corpus restreint")
    jdir = ROOT / "runs" / "slides"
    jdir.mkdir(parents=True, exist_ok=True)
    jpath = jdir / "deck.json"
    jpath.write_text(json.dumps({"root": str(ROOT), "logo": "report/assets/emsi_logo.jpg",
                                "logo_size": list(Image.open(ROOT / "report/assets/emsi_logo.jpg").size), "slides": deck},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    pptx = OUT.with_suffix(".pptx")
    subprocess.run(["node", str(ROOT / "tools" / "slides" / "build_deck.js"), str(jpath), str(pptx)], check=True,
                   cwd=ROOT / "tools" / "slides")
    print(f"{len(deck)} diapositives ; {refs} références lues dans results/, {checked} nombres saisis contrôlés")
    if not args.no_pdf:
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            str(ROOT / "tools" / "slides" / "ppt_export.ps1"), str(pptx), str(OUT.with_suffix(".pdf"))],
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            sys.exit(f"PowerPoint : échec\n{r.stdout}\n{r.stderr}")
        print(f"{OUT.with_suffix('.pdf').relative_to(ROOT).as_posix()} ({r.stdout.strip()})")


if __name__ == "__main__":
    main()
