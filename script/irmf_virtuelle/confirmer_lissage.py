"""Vérifier l’effet du lissage spatial à 4 mm sur le tMFM du pilote V4."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from confirmer_hrf import ajouter_erreurs, lire_table, verifier_entrees
from pilote import PILOTE, contraste, mesures, solver_archive
from dynamique import TARGETS, fc, feature_set
from observation import rejouer
from volume import Projection
import commun as io


PILOTE_LISSAGE = "20261201T095848627423Z"
CONFIRMATION_HRF = "20261130T155650281340Z"
GRAINE_VOLUMIQUE = 501
FWHM_MM = 4.0
RESEAUX = ("Vis", "SomMot")
MESURES = (
    ("rmse_fc", "RMSE de la FC ↓", -1),
    ("r_liens_fc", "Corrélation des profils de FC ↑", 1),
    ("erreur_10_cibles", "Erreur sur les dix cibles ↓", -1),
    ("erreur_vitesse_mediane", "Écart de vitesse médiane ↓", -1),
    ("erreur_contraste_vis", "Écart de contraste visuel ↓", -1),
    ("erreur_contraste_sommot", "Écart de contraste somatomoteur ↓", -1),
)


def matrice_lissage(projecteur, tr, dossier):
    """Projeter et relire les séries de base avec le code du pilote volumique."""
    identite = np.eye(len(projecteur.ids), dtype=np.float32)
    with TemporaryDirectory(prefix="base_lissage_", dir=dossier) as reper:
        path = Path(reper) / "base.nii.gz"
        projecteur.ecrire(path, identite, tr, fwhm=FWHM_MM)
        melange, _ = projecteur.extraire(path, len(identite), tr)
    if np.any(melange < 0) or not np.allclose(melange.sum(axis=0), 1.0, atol=2e-7, rtol=0):
        raise ValueError("Le lissage doit préserver un signal identique dans toutes les parcelles.")
    return melange


def simule_lissage(bold_hrf, melange):
    """Appliquer le mélange régional après le même arrondi float32 que le NIfTI."""
    return bold_hrf.astype(np.float32).astype(float) @ melange


def verifier_mesures(mesure, attendue, intitule):
    champs = ("rmse_fc", "r_liens_fc", "erreur_10_cibles", "contraste_vis", "contraste_sommot", *TARGETS)
    ecarts = {k: abs(mesure[k] - float(attendue[k])) for k in champs}
    for k in champs:
        if not np.isclose(mesure[k], float(attendue[k]), rtol=1e-6, atol=1e-8):
            raise ValueError(f"{intitule} : la mesure {k} diffère de la référence ({ecarts[k]:.3g}).")
    return max(ecarts.values())


def decomposition_fc(projection, lisse, noms, graine):
    i, j = io.EDGE
    labels = np.array([nom.split("_")[:3] for nom in noms])
    inter = labels[i, 1] != labels[j, 1]
    delta = (fc(lisse) - fc(projection))[i, j]
    rows = []
    for reseau in RESEAUX:
        membres = (labels[i, 2] == reseau) & (labels[j, 2] == reseau)
        intra_gain = float(delta[membres & ~inter].mean())
        inter_gain = float(delta[membres & inter].mean())
        rows.append([graine, reseau, intra_gain, inter_gain, inter_gain - intra_gain])
    return rows


def resumer(rows, graines):
    index = {(int(row["graine"]), row["observation"]): row for row in rows}
    par_graine, synthese = [], []
    for metrique, _, sens in MESURES:
        valeurs = np.array([[index[g, obs][metrique] for obs in ("projection", "lissage")] for g in graines])
        deltas = valeurs[:, 1] - valeurs[:, 0]
        ameliorees = sens * deltas > 1e-12
        par_graine.extend([g, metrique, a, b, d, int(ok)]
                          for g, (a, b), d, ok in zip(graines, valeurs, deltas, ameliorees))
        synthese.append([metrique, len(graines), *valeurs.mean(axis=0), deltas.mean(), deltas.std(ddof=1),
                         int(ameliorees.sum()), int((np.abs(deltas) <= 1e-12).sum())])
    return par_graine, synthese


def tracer_paires(out, paires):
    def draw(fig, ax):
        ax.remove()
        fig.set_size_inches(11.5, 6.3)
        for panel, (metrique, label, _) in zip(fig.subplots(2, 3).flat, MESURES):
            valeurs = []
            for graine, cle, proj, lisse, _, _ in paires:
                if cle == metrique:
                    p = (proj, lisse)
                    valeurs.append(p)
                    panel.plot([0, 1], p, "o-", color="#829397", linewidth=1.2, alpha=0.6)
            panel.plot([0, 1], np.mean(valeurs, axis=0), "o-", linewidth=2.5, color=io.MODEL_COLORS["tmfm"])
            panel.set(title=label, xticks=[0, 1], xticklabels=["Projection", "Lissage 4 mm"], xlim=(-0.3, 1.3))
            panel.title.set_fontsize(10)
            panel.grid(axis="y", alpha=0.25)
        fig.suptitle("tMFM V4 · lissage spatial apparié par graine\nLignes grises par graine · moyenne en couleur")
    io.figure(out, "comparaison_lissage", draw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lissage-run", default=PILOTE_LISSAGE, help="RUN du lissage volumique, sans suffixe sujet")
    parser.add_argument("--confirmation-run", default=CONFIRMATION_HRF, help="RUN de confirmation HRF, sans suffixe sujet")
    parser.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()

    base = io.OUTPUT / "06_irmf_virtuelle"
    pilote = base / "01_pilote" / "_".join((io.token(args.lissage_run), *PILOTE))
    confirmation = base / "02_confirmation_hrf" / "_".join((io.token(args.confirmation_run), *PILOTE))
    mp, mh = [io.read_json(dossier / "manifest.json") for dossier in (pilote, confirmation)]
    reg, conf = mp["configuration"], mh["configuration"]
    cfg, model = reg["pilote"], reg["modele"]
    if (mp["status"] != "complete" or mh["status"] != "complete"
            or tuple(cfg[k] for k in ("subject", "session", "version")) != PILOTE
            or any(reg[k] != conf[k] for k in ("pilote", "modele", "reference", "hrf", "tau_G_s"))
            or reg["amplitude_tMFM"] != conf["amplitudes"]["tmfm"]):
        raise ValueError("Les deux runs de référence doivent avoir la même configuration tMFM et HRF.")
    if (["lissage", FWHM_MM, 0.0] not in reg["volume_conditions"]
            or GRAINE_VOLUMIQUE not in reg["graines"] or "tmfm" not in reg["variantes"]):
        raise ValueError("Le pilote volumique doit contenir le tMFM graine 501 avec lissage seul à 4 mm.")

    cles = ("manifeste_source", "solveur", "cibles_source", "atlas", "lut")
    sources = {k: Path(mp["inputs"][k]["path"]) for k in cles}
    ici = Path(__file__).resolve().parent
    sources.update(observation=ici / "observation.py", volume=ici / "volume.py", programme=ici / "pilote.py")
    verifier_entrees(sources, mp)
    verifier_entrees({k: sources[k] for k in ("solveur", "manifeste_source", "cibles_source", "observation")}, mh)
    reference = io.read_json(sources["manifeste_source"])
    graines = sorted(reference["configuration"]["graines_validation"])
    if (reference["status"] != "complete" or len(set(graines)) < 2 or GRAINE_VOLUMIQUE not in graines
            or graines != sorted(conf["graines_reprises"] + conf["graines_calculees"])):
        raise ValueError("Les graines de confirmation ne correspondent pas au balayage source terminé.")
    code_dynamique = io.digest(ici.parent / "dynamique.py")
    if any(code_dynamique != m["code_sha256"]["dynamique.py"] for m in (mp, mh)):
        raise ValueError("Le code de calcul des cibles a changé depuis les runs sources.")

    solveur = solver_archive(sources["solveur"].resolve(strict=True), reference)
    x, grid, n, _, noms, fichiers = io.load_inputs(cfg)
    if not np.array_equal(grid, np.arange(n)):
        raise ValueError("La confirmation attend les volumes consécutifs du pilote.")
    sc, sc_files = solveur.setup(cfg, model, noms)
    fichiers.update(sc_files)
    for m in (mp, mh):
        verifier_entrees(fichiers, m)
    tr = float(cfg["tr_seconds"])
    cibles = feature_set(x, grid, tr)[0]
    attendues = io.read_json(sources["cibles_source"])
    np.testing.assert_allclose(cibles, [attendues[k] for k in TARGETS], rtol=1e-6, atol=1e-8)
    liens = fc(x)[io.EDGE]
    contrastes = tuple(contraste(liens, noms, reseau) for reseau in RESEAUX)

    table_p = pilote / "data/comparaison.csv"
    table_h = confirmation / "data/comparaison.csv"
    historique = {(int(row["graine"]), row["observation"]): row for row in lire_table(table_h)
                  if row["variante"] == "tmfm"}
    valeurs_p = {row["observation"]: row for row in lire_table(table_p)
                 if row["variante"] == "tmfm" and int(row["graine"]) == GRAINE_VOLUMIQUE}
    folder = pilote / f"data/tmfm_graine_{GRAINE_VOLUMIQUE}"
    exports = {k: folder / path for k, path in (
        ("hrf_501", "bold_hrf.npy"), ("projection_501", "bold_projection_reextrait.npy"),
        ("lissage_501", "bold_lissage_reextrait.npy"),
    )}
    emp = dict(graine=None, observation="V4", **mesures(x, grid, tr, noms, liens, cibles, contrastes))
    controles = {}
    rows = []
    decompositions = []
    projecteur = Projection.charger(sources["atlas"], sources["lut"], noms)
    tau = reg["tau_G_s"]
    params = dict(reg["reference"], theta=1 / tau, sigma_ou=reg["amplitude_tMFM"] * np.sqrt(2 / tau))
    out = base / "03_confirmation_lissage" / io.run_dir(cfg, "", args.run).name
    reglages = dict(pilote=cfg, modele=model, hrf=reg["hrf"], fwhm_mm=FWHM_MM,
                    graine_volumique=GRAINE_VOLUMIQUE, graines=graines, parametres=params,
                    ordre_parcelles=noms, matrice_axes=["parcelle_source", "parcelle_sortie"])
    sources.update(fichiers, pilote_volumique=pilote / "manifest.json", confirmation=confirmation / "manifest.json",
                   mesures_volumiques=table_p, mesures_hrf=table_h, script=Path(__file__).resolve(), **exports)
    print(out.resolve(), flush=True)
    with io.record(out, "Confirmation lissage 4 mm · tMFM pilote V4", reglages, sources) as data:
        melange = matrice_lissage(projecteur, tr, data)
        np.save(data / "matrice_lissage.npy", melange)
        for graine in graines:
            print(f"tMFM · graine {graine}", flush=True)
            ctrl = controles[str(graine)] = {}
            if graine == GRAINE_VOLUMIQUE:
                hrf = np.load(exports["hrf_501"], allow_pickle=False)
                proj = np.load(exports["projection_501"], allow_pickle=False)
                lisse = np.load(exports["lissage_501"], allow_pickle=False)
                reconstruit = simule_lissage(hrf, melange)
                np.testing.assert_allclose(reconstruit, lisse, rtol=1e-6, atol=2e-7)
                np.testing.assert_allclose(hrf.astype(np.float32), proj, rtol=0, atol=1e-8)
                ctrl["ecart_max_lissage_volumique"] = float(np.max(np.abs(reconstruit - lisse)))
                ctrl["provenance"] = "volumes_archives"
            else:
                bw, hrf, _ = rejouer(solveur.integrate, sc, cfg, model, params, n, graine)
                met_bw = mesures(bw, grid, tr, noms, liens, cibles, contrastes)
                ctrl["ecart_max_metriques_bw"] = verifier_mesures(
                    met_bw, historique[graine, "butterworth"], f"Butterworth graine {graine}")
                proj, lisse = hrf.astype(np.float32), simule_lissage(hrf, melange)
                ctrl["provenance"] = "matrice_de_lissage"
            met_hrf = mesures(hrf, grid, tr, noms, liens, cibles, contrastes)
            ctrl["ecart_max_metriques_hrf"] = verifier_mesures(
                met_hrf, historique[graine, "hrf"], f"HRF graine {graine}")
            for obs, signal in (("projection", proj), ("lissage", lisse)):
                # La version réextraite est en float64, y compris pour la projection directe.
                valeurs = mesures(signal.astype(float, copy=False), grid, tr, noms, liens, cibles, contrastes)
                if graine == GRAINE_VOLUMIQUE:
                    ctrl[f"ecart_max_metriques_{obs}"] = verifier_mesures(valeurs, valeurs_p[obs], obs)
                rows.append(dict(graine=graine, observation=obs, **valeurs))
            decompositions.extend(decomposition_fc(proj.astype(float), lisse, noms, graine))
        for row in [emp, *rows]:
            ajouter_erreurs(row, emp)
            row["erreur_vitesse_mediane"] = abs(row["nu_p50"] - emp["nu_p50"])
        paires, synthese = resumer(rows, graines)
        io.write_table(data / "comparaison.csv", list(emp), ([row[k] for k in emp] for row in [emp, *rows]))
        io.write_table(data / "deltas_par_graine.csv",
                       ["graine", "metrique", "projection", "lissage", "delta_lissage_moins_projection", "amelioree"],
                       paires)
        io.write_table(data / "synthese.csv",
                       ["metrique", "n_graines", "moyenne_projection", "moyenne_lissage", "delta_moyen",
                        "ecart_type_delta", "n_graines_ameliorees", "n_egalites"],
                       synthese)
        io.write_table(data / "decomposition_contrastes.csv",
                       ["graine", "reseau", "gain_fc_intra", "gain_fc_inter", "delta_contraste"],
                       decompositions)
        io.write_json(data / "controles.json", controles)
        tracer_paires(out, paires)
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
