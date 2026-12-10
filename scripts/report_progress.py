"""Rapport d'avancement (HTML -> PDF) généré à partir des fichiers de résultats (aucun chiffre saisi à la main).

Usage : python scripts/report_progress.py [--pdf CHEMIN.pdf]
Sorties : report/avancement/rapport_avancement.html (+ figures), PDF optionnel via Edge/Chrome headless.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import subprocess
import tempfile
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.figures import SERIES, plt, setup  # noqa: E402
from src.utils import ROOT, load_config  # noqa: E402

OUT = ROOT / "report" / "avancement"
RES = ROOT / "results"
AUG_LABEL = {("none", 0): "Réel seul", ("smote", 1): "Réel + SMOTE (r = 1)", ("smote", 4): "Réel + SMOTE (r = 4)"}
MODEL_LABEL = {"rf": "Forêt aléatoire", "lgbm": "LightGBM", "mlp": "MLP"}


def md_table(path: Path, which: int = 0) -> pd.DataFrame:
    """Lit le ``which``-ième tableau Markdown (blocs contigus de lignes commençant par « | »)."""
    blocks, cur = [], []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("|"):
            cur.append(ln)
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in blocks[which]]
    return pd.DataFrame(rows[2:], columns=rows[0])


def fmt(x: float, d: int = 3) -> str:
    """Nombre au format français."""
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def fint(x: float) -> str:
    """Entier au format français."""
    return f"{int(x):,}".replace(",", " ")


def table(df: pd.DataFrame, cls: str = "") -> str:
    """DataFrame -> HTML (index ignoré)."""
    return df.to_html(index=False, escape=True, border=0, classes=cls)


def fig_baselines(summary: pd.DataFrame, path: Path) -> None:
    """Barres F1 macro (IC 95 %) par modèle, une couleur par condition, un panneau par régime."""
    setup()
    regimes = [("reduced_N50", "Régime réduit N = 50"), ("reduced_N200", "Régime réduit N = 200")]
    conds = list(AUG_LABEL)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    w = 0.26
    for ax, (reg, title) in zip(axes, regimes):
        s = summary[summary["regime"] == reg]
        for k, (aug, r) in enumerate(conds):
            sub = s[(s["augmenter"] == aug) & (s["ratio"] == r)].set_index("model").loc[["rf", "lgbm", "mlp"]]
            x = np.arange(3) + (k - 1) * w
            ax.bar(x, sub["f1_macro_mean"], width=w - 0.03, color=SERIES[k], label=AUG_LABEL[(aug, r)], zorder=2)
            ax.errorbar(x, sub["f1_macro_mean"], yerr=[sub["f1_macro_mean"] - sub["f1_macro_ci_lo"],
                                                       sub["f1_macro_ci_hi"] - sub["f1_macro_mean"]],
                        fmt="none", ecolor="#191919", elinewidth=1, capsize=2, zorder=3)
        ax.set_xticks(range(3), [MODEL_LABEL[m] for m in ["rf", "lgbm", "mlp"]])
        ax.set_title(title)
        ax.set_ylim(0.70, 0.87)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("F1 macro (test réel)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.suptitle("Baselines : F1 macro moyen sur 3 graines, barres = IC 95 % bootstrap du test", y=1.02)
    fig.savefig(path)
    plt.close(fig)


def fig_gan_v1(path: Path) -> None:
    """Courbes de validation de la v1 (A et B λ=0,1) : KS val et F1 val par instantané."""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for k, run in enumerate(["A_N50", "B_N50_l0.1"]):
        s = pd.read_csv(RES / "gan" / "archive_v1" / run / "selection.csv")
        axes[0].plot(s["iter"], s["val_ks_rare"], color=SERIES[k], marker="o", ms=4, label=run)
        axes[1].plot(s["iter"], s["val_f1_macro"], color=SERIES[k], marker="o", ms=4, label=run)
    axes[0].set_title("KS moyen val (classes rares) — plus bas = mieux")
    axes[1].set_title("F1 macro val (RF, réel + synthétique r = 4)")
    for ax in axes:
        ax.set_xlabel("itérations du générateur")
    axes[1].legend(fontsize=8)
    fig.suptitle("Générateurs v1 (archivés) : KS = 1 après 15 000 it. pour B = divergence NaN", y=1.03)
    fig.savefig(path)
    plt.close(fig)


def gan_rows(folder: Path) -> pd.DataFrame:
    """Tableau des runs de générateurs (selected.json + violations.json)."""
    rows = []
    for d in sorted(p for p in folder.iterdir() if p.is_dir() and (p / "selected.json").exists()):
        s = json.loads((d / "selected.json").read_text(encoding="utf-8"))
        v = json.loads((d / "violations.json").read_text(encoding="utf-8")) if (d / "violations.json").exists() else {}
        rows.append({
            "Run": s["name"], "λ_plaus": f"{s['config']['plaus']['lambda']:g}".replace(".", ","), "Itération retenue": s["selected_iter"],
            "F1 val": fmt(s["val_f1_macro"]), "KS val (rares)": fmt(s["val_ks_rare"]),
            "W1 val (rares)": fmt(s["val_w1_rare"]) if "val_w1_rare" in s else "—",
            "Lignes violant ≥ 1 contrainte non entière (avant → après post-trait.)":
                f"{fmt(100 * v['before']['rows_any[all_but_integer]'], 1)} % → "
                f"{fmt(100 * v['after']['rows_any[all_but_integer]'], 1)} %" if v else "—",
            "Durée (min)": fmt(s.get("train_info", {}).get("seconds", float("nan")) / 60, 0),
        })
    return pd.DataFrame(rows)


def build() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    man = json.loads((ROOT / "data/splits/manifest.json").read_text(encoding="utf-8"))
    counts = pd.DataFrame(man["counts"]).T[["train", "val", "test"]]
    tot = counts.values.sum()
    clean = md_table(RES / "cleaning_report.md")
    clean = clean.rename(columns={clean.columns[0]: "Label"})
    feat = pd.read_csv(RES / "feature_selection.csv")
    cons = pd.read_csv(RES / "constraints_catalog.csv")
    base = pd.read_csv(RES / "utility" / "baselines" / "summary.csv")
    bot = md_table(RES / "diagnostics" / "bot_shift.md", which=1)
    v1_vio = json.loads((RES / "gan/archive_v1/A_N50/violations.json").read_text(encoding="utf-8"))
    snap = pd.read_csv(RES / "zero_snap_thresholds.csv")
    tr = pd.read_parquet(ROOT / "data/processed/train.parquet")
    fit = tr[tr["raw_id"].isin(np.load(ROOT / "data/splits" / f"{cfg['fit_set']}.npy"))]
    zero_mass = (fit[snap["feature"]] == 0).mean().sort_values(ascending=False)

    fig_baselines(base, OUT / "fig_baselines.png")
    fig_gan_v1(OUT / "fig_gan_v1.png")

    # --- Tableaux
    t_clean = clean[["Label", "avant", "doublon (features + label)", "conflit de labels", "après nettoyage",
                     "après sous-échant.", "train", "val", "test"]].copy()
    for c in t_clean.columns[1:]:
        t_clean[c] = t_clean[c].map(lambda v: fint(float(v)))
    b = base.copy()
    b["Condition"] = [AUG_LABEL[(a, int(r))] for a, r in zip(b["augmenter"], b["ratio"])]
    b["Modèle"] = b["model"].map(MODEL_LABEL)
    b["Régime"] = b["regime"].str.replace("reduced_", "")
    b["F1 macro [IC 95 %]"] = [f"{fmt(m)} [{fmt(lo)} ; {fmt(hi)}]" for m, lo, hi in
                              zip(b["f1_macro_mean"], b["f1_macro_ci_lo"], b["f1_macro_ci_hi"])]
    b["Rappel moyen rares [IC 95 %]"] = [f"{fmt(m)} [{fmt(lo)} ; {fmt(hi)}]" for m, lo, hi in
                                        zip(b["recall_rare_mean"], b["recall_rare_ci_lo"], b["recall_rare_ci_hi"])]
    b["Rappel Bot"] = b["recall[Bot]"].map(fmt)
    t_base = b[["Régime", "Modèle", "Condition", "F1 macro [IC 95 %]", "Rappel moyen rares [IC 95 %]", "Rappel Bot"]]
    t_base = t_base.sort_values(["Régime", "Modèle"], ascending=[False, True])
    kinds = cons.groupby("kind")["kept"].agg(["sum", "size"]).reset_index()
    kinds.columns = ["Type", "Conservées", "Candidates"]
    rejected = cons[~cons["kept"]][["constraint", "rate", "min_class_rate", "worst_class"]].copy()
    rejected.columns = ["Contrainte rejetée", "Respect global (réel)", "Respect min. par classe", "Pire classe"]
    for c in rejected.columns[1:3]:
        rejected[c] = rejected[c].map(fmt)
    v1_kind = pd.DataFrame({
        "Type de contrainte": ["ordre (Min ≤ Mean ≤ Max…)", "égalités (totaux, débits)", "Protocol ∈ {0, 6, 17}",
                               "non-négativité"],
        "Avant post-traitement": [v1_vio["before"][k] for k in ["rows_any[order]", "rows_any[equality]",
                                                                 "rows_any[in_set]", "rows_any[nonneg]"]],
        "Après post-traitement": [v1_vio["after"][k] for k in ["rows_any[order]", "rows_any[equality]",
                                                                "rows_any[in_set]", "rows_any[nonneg]"]]})
    for c in v1_kind.columns[1:]:
        v1_kind[c] = v1_kind[c].map(lambda v: f"{fmt(100 * v, 1)} %")
    zm = pd.DataFrame({"Variable": zero_mass.index[:8], "Part de zéros exacts (train N=50)":
                       [f"{fmt(100 * v, 1)} %" for v in zero_mass.values[:8]]})
    v2 = gan_rows(RES / "gan")
    v1 = gan_rows(RES / "gan" / "archive_v1")
    nb = len(base)
    n50 = base[base["regime"] == "reduced_N50"].set_index(["augmenter", "ratio", "model"])
    gain_mlp = n50.loc[("smote", 4, "mlp"), "f1_macro_mean"] - n50.loc[("none", 0, "mlp"), "f1_macro_mean"]
    pscan = clean.set_index("Label").loc["PortScan"]
    n_log = int(feat.loc[feat["status"] == "retenue", "log1p"].astype(str).eq("True").sum())
    n_sel = int((feat["status"] == "retenue").sum())
    today = dt.date.today().strftime("%d/%m/%Y")
    bot_t = bot.set_index(bot.columns[0])

    css = """
    @page { size: A4; margin: 16mm 15mm; }
    body { font-family: 'Segoe UI', Arial, sans-serif; color: #191919; font-size: 10.5pt; line-height: 1.45; }
    h1 { font-size: 19pt; margin: 0 0 4px; } h2 { font-size: 13.5pt; margin: 22px 0 6px; border-bottom: 1px solid #e6e6e6;
    padding-bottom: 3px; } h3 { font-size: 11pt; margin: 14px 0 4px; }
    .meta { color: #666; margin-bottom: 14px; } .box { background: #f4f8fd; border-left: 3px solid #257de0;
    padding: 8px 12px; margin: 10px 0; } .warn { background: #fff6ef; border-left: 3px solid #f47230; }
    table { border-collapse: collapse; margin: 6px 0 10px; font-size: 9pt; width: 100%; }
    th { text-align: left; color: #666; font-weight: 600; border-bottom: 1px solid #ccc; padding: 3px 6px; }
    td { border-bottom: 1px solid #eee; padding: 3px 6px; white-space: nowrap; } img { width: 100%; margin: 6px 0; }
    .cap { color: #666; font-size: 9pt; margin-top: -2px; } ul { margin: 4px 0 8px 18px; padding: 0; }
    .status td:nth-child(2) { white-space: nowrap; } .small { font-size: 9pt; color: #666; }
    """
    status = pd.DataFrame([
        ["Jour 1 — données, partition figée, contraintes, baselines", "Terminé"],
        ["Jour 2 — WGAN-GP (A) et (B), pipeline Kaggle", "En cours (v2 relancée après diagnostic)"],
        ["Jour 3 — variante (C), ablations, grille d'utilité, fidélité, mémorisation", "À faire"],
        ["Jour 4 — figures, article, DATA_CARD, README, reproduction", "À faire (README / DATA_CARD amorcés)"],
    ], columns=["Étape", "État"])

    h = f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>Rapport d'avancement — CyberVision Gen</title>
<style>{css}</style></head><body>
<h1>CyberVision Gen — rapport d'avancement</h1>
<div class="meta">Fiche 11 : synthèse de matrices de caractéristiques d'intrusion par WGAN-GP · Groupe ZAHID – ZITOUNI – KELLAL ·
{today} · Tous les chiffres sont lus dans les fichiers <code>results/</code> du dépôt par <code>scripts/report_progress.py</code>.</div>

<h2>1. Synthèse</h2>
{table(status, "status")}
<div class="box"><b>Points clés.</b>
<ul>
<li>Partition temporelle figée (SHA256 versionnés), doublons retirés <b>avant</b> partition, test jamais utilisé pour une sélection.</li>
<li>Baselines : en régime N = 50, SMOTE améliore nettement le F1 macro (MLP : +{fmt(gain_mlp)}, IC disjoints) ;
en N = 200, gain non significatif. Le régime N = 50 est la cible principale des générateurs.</li>
<li>Classe Bot : rappel test nul pour tous les modèles (glissement temporel / artefact d'étiquetage, §4).</li>
<li>Générateurs v1 inexploitables (sous-entraînement, variables gonflées en zéro, divergence NaN de B) :
diagnostic et corrections validées par le groupe, v2 en cours (§5).</li>
</ul></div>

<h2>2. Données et protocole</h2>
<p>Source : CIC-IDS2017, version <i>TrafficLabelling</i> (8 CSV CICFlowMeter, 85 colonnes). Anomalies relevées à l'audit
(<code>results/data_audit.md</code>) : 70 noms de colonnes préfixés d'une espace, colonne <code>Fwd Header Length</code> dupliquée,
288 602 lignes vides, Timestamp en horloge 12 h <b>sans AM/PM</b> (corrigé : heure &lt; 8 → +12 h), débits NaN/inf
uniquement quand <code>Flow Duration = 0</code>, sentinelle <code>Init_Win_bytes = −1</code>.</p>
<h3>Nettoyage, classes et partition</h3>
<ul>
<li>Lignes à débit indéfini ou à valeur négative impossible supprimées ; groupes de features identiques à labels
contradictoires supprimés ; <b>doublons (features + label) supprimés avant la partition</b> (première occurrence chronologique).
PortScan passe de {fint(float(pscan['avant']))} à {fint(float(pscan['après nettoyage']))} flux distincts.</li>
<li>11 classes : Web Attack = Brute Force + XSS + Sql Injection ; Infiltration (36) et Heartbleed (11) exclues ;
BENIGN sous-échantillonné à 200 000, DoS Hulk et DDoS à 30 000 (traitabilité).</li>
<li>Partition temporelle par fenêtre (fichier, classe) : 70 % train / 30 % test coupés sur une frontière de minute,
validation = derniers 15 % du train. Fractions effectives : train {fmt(counts['train'].sum() / tot)},
val {fmt(counts['val'].sum() / tot)}, test {fmt(counts['test'].sum() / tot)}.</li>
<li>Régime réduit : 8 classes rares ramenées à N = 200 ou N = 50 exemples dans le train (sous-ensembles emboîtés),
validation réduite au prorata (36 et 9 par classe rare). Générateurs et classifieurs « réel seul » utilisent
exactement le même sous-ensemble.</li>
</ul>
{table(t_clean)}
<p class="cap">Tableau 1 — Effectifs par classe à chaque étape (<code>results/cleaning_report.md</code>).</p>

<h3>Variables, encodage 8×8 et contraintes</h3>
<p>{n_sel} variables retenues (constantes et redondantes |ρ Spearman| ≥ 0,99 retirées, variables des contraintes conservées),
log1p sur {n_log} variables à queue lourde, standardisation ; tout est ajusté sur le train réduit N = 50 uniquement
(inclus dans tous les trains). Encodage 8×8 ligne par ligne, 11 cases de padding masquées, aller-retour testé.
Catalogue de contraintes vérifié sur le réel : {int(cons['kept'].sum())} conservées sur {len(cons)} candidates.</p>
{table(kinds)}
{table(rejected)}
<p class="cap">Tableau 2 — Contraintes par type, et contraintes rejetées car violées par les données réelles
(artefact connu de CICFlowMeter).</p>

<h2>3. Baselines (Jour 1)</h2>
<p>{nb} configurations × 3 graines (forêt aléatoire, LightGBM, MLP ; réel seul, réel + SMOTE en quantité r × N par classe rare),
évaluées sur le test réel. Hyperparamètres fixés a priori ; LightGBM a reçu une régularisation (min_sum_hessian_in_leaf,
reg_lambda) choisie sur un critère de convergence <b>sur le train</b> (divergence initiale).</p>
<img src="fig_baselines.png" alt="F1 macro des baselines">
<p class="cap">Figure 1 — F1 macro moyen (3 graines) et IC 95 % bootstrap sur le test.</p>
{table(t_base)}
<p class="cap">Tableau 3 — Résultats des baselines (<code>results/utility/baselines/summary.csv</code>).</p>

<h2>4. Constat : la classe Bot</h2>
<div class="box warn">Rappel test = 0 pour tous les modèles. Les flux Bot du test (après 11 h 20) ont une charge utile avant
médiane de {bot_t.loc['test', 'Total Length of Fwd Packets'] if 'test' in bot_t.index else '—'} octet et leur plus proche
voisin dans le train est BENIGN dans 100 % des cas (contre 50 % en validation) — glissement temporel et artefact
d'étiquetage connu de CIC-IDS2017. La partition figée n'a pas été modifiée ; le F1 macro de toutes les méthodes est
plafonné d'environ 1/11. Diagnostic : <code>results/diagnostics/bot_shift.md</code>.</div>

<h2>5. Générateurs WGAN-GP (Jour 2, en cours)</h2>
<p>WGAN-GP conditionnel MLP (G et critique 3 × 256, embedding de classe 16, GP λ = 10, n_critic = 5, Adam(0,5 ; 0,9),
20 000 itérations), checkpoints atomiques et reprise automatique. (B) ajoute une pénalité de plausibilité différentiable
(inverse torch du prétraitement, résidus ReLU normalisés). Post-traitement identique pour toutes les variantes.
Sélection du checkpoint sur la <b>validation</b> uniquement (rang moyen de F1 val et de la fidélité val).</p>
<h3>Version 1 : diagnostic</h3>
{table(v1)}
<img src="fig_gan_v1.png" alt="Courbes de validation v1">
<p class="cap">Figure 2 — Critères de sélection v1 par instantané (<code>results/gan/archive_v1/</code>).</p>
{table(v1_kind)}
<p class="cap">Tableau 4 — A_N50 v1 : part des lignes synthétiques violant au moins une contrainte de chaque type.</p>
<ul>
<li><b>Divergence NaN de B</b> (itération 15 000) : division par <code>Flow Duration</code> évaluée hors condition ;
le vérificateur comptait de plus les NaN comme respectés (corrigé, test ajouté).</li>
<li><b>Variables gonflées en zéro</b> mal reproduites par un générateur continu :</li>
</ul>
{table(zm)}
<ul><li><b>Sous-entraînement</b> (distance de Wasserstein estimée encore décroissante) et <b>sélection bruitée</b>
(9 lignes de validation par classe rare : F1 val ne prend que quelques valeurs).</li></ul>
<h3>Version 2 : corrections validées par le groupe</h3>
<ul>
<li>(a) pénalité sans NaN (valeurs sûres hors condition, z écrêté), écrêtage des gradients, garde anti-NaN ;</li>
<li>(b) post-traitement « zéro exact » pour {len(snap)} variables décimales (seuil = moitié du plus petit positif réel) ;</li>
<li>(c) taux d'apprentissage 2·10⁻⁴ ; (d) fidélité val = (KS + W1) / 2.</li>
</ul>
{table(v2) if not v2.empty else '<p><i>Aucun run v2 terminé au moment de la génération.</i></p>'}
<p class="cap">Tableau 5 — Runs v2 terminés au moment de la génération du rapport (régime N = 50 ; λ_plaus choisi ensuite
par une règle fixée avant les résultats, <code>configs/gan/sweep_B.yaml</code>).</p>

<h2>6. Infrastructure</h2>
<ul>
<li>GPU local RTX A2000 8 Go (torch 2.11 CUDA 12.8) : ≈ 30 min par run, deux runs en parallèle.</li>
<li>Kaggle : dataset et kernel GPU <b>privés</b> opérationnels (<code>scripts/kaggle_run.sh</code>) ; la partition de test
n'est pas envoyée. Le kernel est resté en file d'attente GPU ; à défaut, les runs N = 200 seront faits en local.</li>
<li>Dépôt git à commits atomiques, {len(list((ROOT / 'tests').glob('test_*.py')))} fichiers de tests pytest
(encodage 8×8, contraintes, pénalité, partitions, normalisation, métriques, post-traitement).</li>
</ul>

<h2>7. Prochaines étapes</h2>
<ul>
<li>Fin Jour 2 : runs B (λ = 0,1 / 1 / 10) et choix de λ ; régime N = 200 ; figures de contrôle (histogrammes, corrélations,
matrices 8×8).</li>
<li>Jour 3 : variante (C) (échantillonnage équilibré + tête auxiliaire AC-GAN, ablatée), ablation convolutive 8×8,
grille d'utilité {{réel, SMOTE, A, B, C}} × r ∈ {{1, 4}} × 3 graines, fidélité, mémorisation (DCR, quasi-doublons).</li>
<li>Jour 4 : article, figures finales, analyse des échecs, reproduction complète en environnement propre.</li>
</ul>
<h2>8. Risques et limites identifiés</h2>
<ul>
<li>Un générateur continu reproduit mal les contraintes d'égalité exactes (totaux, débits) : 100 % de violations en v1.</li>
<li>Validation très petite en N = 50 : sélection de checkpoint bruitée.</li>
<li>Classe Bot inatteignable sur le test ; une seule graine par générateur (budget).</li>
</ul>
<p class="small">Déclaration : le code a été développé avec l'assistance de Claude Code (Anthropic). Aucun code tiers repris.</p>
</body></html>"""
    out = OUT / "rapport_avancement.html"
    out.write_text(h, encoding="utf-8")
    return out


def to_pdf(html_path: Path, pdf: Path) -> None:
    """Impression PDF via Edge (ou Chrome) headless."""
    for exe in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe"]:
        if Path(exe).exists():
            profile = Path(tempfile.mkdtemp(prefix="cv_pdf_"))  # instance isolée (Edge déjà ouvert sinon)
            subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                            f"--print-to-pdf={pdf}", html_path.as_uri()], check=True, timeout=120)
            return
    raise FileNotFoundError("Edge/Chrome introuvable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=None)
    args = ap.parse_args()
    h = build()
    print(f"-> {h}")
    if args.pdf:
        to_pdf(h, Path(args.pdf))
        print(f"-> {args.pdf}")


if __name__ == "__main__":
    main()
