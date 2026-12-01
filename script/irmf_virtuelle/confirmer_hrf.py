"""Confirmer la comparaison HRF–Butterworth sur les graines du pilote V4."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pilote import PILOTE, VARIANTES, comparer_reference, contraste, mesures, solver_archive
import commun as io
from dynamique import TARGETS, fc, feature_set
from observation import rejouer


PILOTE_IRMF = "20261130T153345129718Z"
OBSERVATIONS = ("butterworth", "hrf")
METRIQUES = {
    "rmse_fc": ("RMSE de la FC ↓", -1),
    "r_liens_fc": ("Corrélation des profils de FC ↑", 1),
    "erreur_10_cibles": ("Erreur sur les dix cibles ↓", -1),
    "erreur_fc_mediane": ("Écart absolu de FC médiane ↓", -1),
    "erreur_autocorrelation_lag1": ("Écart absolu d’autocorrélation à un TR ↓", -1),
    "erreur_contraste_vis": ("Écart absolu du contraste visuel ↓", -1),
    "erreur_contraste_sommot": ("Écart absolu du contraste somatomoteur ↓", -1),
}


def lire_table(path):
    with path.open(encoding="utf-8-sig", newline="") as flux:
        return list(csv.DictReader(flux))


def verifier_entrees(paths, manifest):
    for nom, path in paths.items():
        if io.digest(path) != manifest["inputs"][nom]["sha256"]:
            raise ValueError(f"L’entrée {nom} diffère du pilote IRMf : {path}")


def comparer_paires(rows, graines):
    series = {(row["variante"], int(row["graine"]), row["observation"]): row for row in rows}
    paires, synthese = [], []
    for variante in VARIANTES:
        for metrique, (_, sens) in METRIQUES.items():
            valeurs = []
            for graine in graines:
                bw, hrf = (series[variante, graine, obs] for obs in OBSERVATIONS)
                a, b = (float(row[metrique]) for row in (bw, hrf))
                delta = b - a
                valeurs.append((a, b, delta))
                paires.append([variante, graine, metrique, a, b, delta, int(sens * delta > 1e-12)])
            tableau = np.array(valeurs)
            moyenne_bw, moyenne_hrf, moyenne_delta = tableau.mean(axis=0)
            deltas = tableau[:, 2]
            synthese.append([
                variante, metrique, len(graines), moyenne_bw, moyenne_hrf, moyenne_delta,
                deltas.std(ddof=1) if len(graines) > 1 else None,
                int(np.sum(sens * deltas > 1e-12)), int(np.sum(np.abs(deltas) <= 1e-12)),
            ])
    return paires, synthese


def ajouter_erreurs(row, empirique):
    row.update(
        erreur_fc_mediane=abs(float(row["fc_mediane_r"]) - float(empirique["fc_mediane_r"])),
        erreur_autocorrelation_lag1=abs(float(row["autocorrelation_moyenne_lag1"])
                                       - float(empirique["autocorrelation_moyenne_lag1"])),
        erreur_contraste_vis=abs(float(row["ecart_contraste_vis"])),
        erreur_contraste_sommot=abs(float(row["ecart_contraste_sommot"])),
    )
    if not np.isfinite([float(row[k]) for k in METRIQUES]).all():
        raise ValueError(f"Une mesure de confirmation est non finie pour la graine {row['graine']}.")


def tracer_paires(out, paires):
    def draw(fig, ax):
        ax.remove()
        fig.set_size_inches(10.6, 5.8)
        axes = fig.subplots(2, 3, sharey="col")
        for i, (variante, label) in enumerate(VARIANTES.items()):
            for j, (metrique, (titre, _)) in enumerate(list(METRIQUES.items())[:3]):
                panel = axes[i, j]
                points = [(a, b) for v, _, m, a, b, _, _ in paires if (v, m) == (variante, metrique)]
                for point in points:
                    panel.plot([0, 1], point, "o-", color="#829397", alpha=0.62, linewidth=1.1, markersize=4)
                panel.plot([0, 1], np.mean(points, axis=0), "o-", color=io.MODEL_COLORS[variante], linewidth=2.5)
                panel.set(xticks=[0, 1], xticklabels=["Butterworth", "HRF"], xlim=(-0.3, 1.3))
                if not i:
                    panel.set_title(titre, fontsize=10)
                if not j:
                    panel.set_ylabel(label, fontweight="bold")
                panel.grid(axis="y", alpha=0.3)
        fig.suptitle("sub-0001 · essais appariés par graine\nLignes grises par graine · moyenne en couleur")
    io.figure(out, "comparaison_appariee", draw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilote-run", default=PILOTE_IRMF, help="RUN IRMf déjà terminé, sans suffixe sujet")
    parser.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()

    base = io.OUTPUT / "06_irmf_virtuelle"
    prefix = "_".join((io.token(args.pilote_run), *PILOTE))
    ancien = base / "01_pilote" / prefix
    manifeste_pilote = ancien / "manifest.json"
    pilote = io.read_json(manifeste_pilote)
    reg = pilote["configuration"]
    cfg, model = reg["pilote"], reg["modele"]
    if pilote["status"] != "complete" or tuple(cfg[k] for k in ("subject", "session", "version")) != PILOTE:
        raise ValueError("Fournir le run IRMf terminé de sub-0001/ses-1/V4.")

    cles = ("manifeste_source", "solveur", "statistiques_source", "cibles_source")
    sources = {k: Path(pilote["inputs"][k]["path"]) for k in cles}
    dossier = Path(__file__).resolve().parent
    verifier_entrees(dict(sources, observation=dossier / "observation.py", programme=dossier / "pilote.py"), pilote)
    if io.digest(dossier.parent / "dynamique.py") != pilote["code_sha256"]["dynamique.py"]:
        raise ValueError("Le calcul des cibles dynamiques diffère du pilote IRMf.")
    reference = io.read_json(sources["manifeste_source"])
    graines = sorted(reference["configuration"]["graines_validation"])
    reprises = sorted(reg["graines"])
    if (reference["status"] != "complete" or not reprises or not set(reprises) <= set(graines)
            or set(reg["variantes"]) != set(VARIANTES)):
        raise ValueError("Le pilote IRMf doit contenir les deux modèles et des graines du run source.")
    nouvelles = sorted(set(graines) - set(reprises))

    solveur = solver_archive(sources["solveur"].resolve(strict=True), reference)
    x, grid, n, _, noms, fichiers = io.load_inputs(cfg)
    if not np.array_equal(grid, np.arange(n)):
        raise ValueError("La confirmation attend la grille consécutive du pilote.")
    sc, sc_files = solveur.setup(cfg, model, noms)
    fichiers.update(sc_files)
    verifier_entrees(fichiers, pilote)
    tr = float(cfg["tr_seconds"])
    cibles = feature_set(x, grid, tr)[0]
    attendues = io.read_json(sources["cibles_source"])
    if not np.allclose(cibles, [attendues[k] for k in TARGETS], rtol=1e-6, atol=1e-8):
        raise ValueError("Les dix cibles empiriques diffèrent du run source.")
    liens = fc(x)[io.EDGE]
    contrastes = tuple(contraste(liens, noms, reseau) for reseau in ("Vis", "SomMot"))
    emp = dict(variante="empirique", graine=None, observation="V4", bruit_sigma=None,
               **mesures(x, grid, tr, noms, liens, cibles, contrastes))

    csv_pilote = ancien / "data/comparaison.csv"
    archive = lire_table(csv_pilote)
    empirique_archive = [row for row in archive if row["observation"] == "V4"]
    champs_empiriques = ("fc_mediane_r", "autocorrelation_moyenne_lag1", "contraste_vis", "contraste_sommot", *TARGETS)
    if len(empirique_archive) != 1 or not np.allclose(
        [emp[k] for k in champs_empiriques], [float(empirique_archive[0][k]) for k in champs_empiriques],
        rtol=1e-6, atol=1e-8,
    ):
        raise ValueError("La ligne empirique n’est pas celle du pilote IRMf.")
    rows = [row for row in archive if row["variante"] in VARIANTES and row["observation"] in OBSERVATIONS]
    paires_attendues = {(v, s, o) for v in VARIANTES for s in reprises for o in OBSERVATIONS}
    if len(rows) != len(paires_attendues) or {
        (row["variante"], int(row["graine"]), row["observation"]) for row in rows
    } != paires_attendues:
        raise ValueError("Mesures appariées manquantes ou dupliquées dans le pilote IRMf.")
    for row in rows:
        row["graine"] = int(row["graine"])

    historiques = {(float(row["amplitude"]), int(row["graine"])): row
                   for row in lire_table(sources["statistiques_source"]) if row["phase"] == "validation"}
    tau = float(reg["tau_G_s"])
    amplitudes = {"mfm": 0.0, "tmfm": float(reg["amplitude_tMFM"])}
    controles = {}
    for row in rows:
        if row["observation"] == "butterworth":
            modele, graine = row["variante"], row["graine"]
            m_bw = {k: float(row[k]) for k in ("rmse_fc", "erreur_10_cibles")}
            controles[f"{modele}_graine_{graine}"] = dict(
                provenance="pilote", **comparer_reference(None, m_bw, historiques, amplitudes[modele], graine, None))

    out = base / "02_confirmation_hrf" / io.run_dir(cfg, "", args.run).name
    parametres = dict(pilote=cfg, modele=model, reference=reg["reference"], hrf=reg["hrf"], tau_G_s=tau,
                      amplitudes=amplitudes, graines_reprises=reprises, graines_calculees=nouvelles)
    sources.update(fichiers, pilote=manifeste_pilote, mesures_pilote=csv_pilote,
                   observation=dossier / "observation.py", programme=Path(__file__).resolve(),
                   pilote_code=dossier / "pilote.py")
    print(out.resolve(), flush=True)
    with io.record(out, "Confirmation HRF–Butterworth · sub-0001 V4", parametres, sources) as data:
        for v, amp in amplitudes.items():
            params = dict(reg["reference"], theta=1 / tau, sigma_ou=amp * np.sqrt(2 / tau))
            for graine in nouvelles:
                print(f"{VARIANTES[v]} · graine {graine}", flush=True)
                bw, hrf, _ = rejouer(solveur.integrate, sc, cfg, model, params, n, graine)
                m_bw = mesures(bw, grid, tr, noms, liens, cibles, contrastes)
                controles[f"{v}_graine_{graine}"] = dict(
                    provenance="rejeu", **comparer_reference(bw, m_bw, historiques, amp, graine, None))
                rows.extend([
                    dict(variante=v, graine=graine, observation="butterworth", bruit_sigma=0, **m_bw),
                    dict(variante=v, graine=graine, observation="hrf", bruit_sigma=0,
                         **mesures(hrf, grid, tr, noms, liens, cibles, contrastes)),
                ])
        for row in [emp, *rows]:
            ajouter_erreurs(row, emp)
        paires, synthese = comparer_paires(rows, graines)
        ordre = {obs: i for i, obs in enumerate(OBSERVATIONS)}
        rows.sort(key=lambda row: (row["variante"], row["graine"], ordre[row["observation"]]))
        fields = list(emp)
        io.write_table(data / "comparaison.csv", fields, ([row[k] for k in fields] for row in [emp, *rows]))
        io.write_table(data / "deltas_par_graine.csv",
                       ["variante", "graine", "metrique", "butterworth", "hrf", "delta_hrf_moins_bw", "amelioree"],
                       paires)
        io.write_table(data / "synthese.csv",
                       ["variante", "metrique", "n_graines", "moyenne_bw", "moyenne_hrf", "delta_moyen",
                        "ecart_type_delta", "n_graines_ameliorees", "n_egalites"],
                       synthese)
        io.write_json(data / "controles.json", controles)
        tracer_paires(out, paires)
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
