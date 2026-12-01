"""Tester la pondération interhémisphérique du tMFM V4 à entrée totale constante."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

from confirmer_hrf import lire_table, verifier_entrees
from pilote import PILOTE, contraste, mesures, solver_archive
from dynamique import TARGETS, fc, feature_set
import commun as io


CONFIRMATION_HRF = "20261130T155650281340Z"
FACTEURS = (1.0, 1.25, 1.5, 2.0, 3.0)
METRIQUES = (
    "contraste_vis", "contraste_sommot",
    "erreur_contraste_vis", "erreur_contraste_sommot",
    "rmse_fc", "r_liens_fc", "erreur_10_cibles", "erreur_vitesse_mediane",
)


def masque_interhemispherique(noms):
    parties = [nom.split("_", 3) for nom in noms]
    if any(len(p) != 4 or p[0] != "7Networks" or p[1] not in ("LH", "RH") for p in parties):
        raise ValueError("Labels Schaefer 7 réseaux avec hémisphères LH/RH attendus.")
    hemispheres = np.array([p[1] for p in parties])
    return hemispheres[:, None] != hemispheres[None, :]


def ponderer(sc, inter, facteur):
    # c @ s : la ligne i contient les entrées reçues par la région i.
    total = sc.sum(axis=1, keepdims=True)
    pesee = sc * np.where(inter, facteur, 1.0)
    somme = pesee.sum(axis=1, keepdims=True)
    poids = pesee * np.divide(total, somme, out=np.ones_like(total), where=total > 0)
    if (not np.isfinite(poids).all() or not np.array_equal(sc > 0, poids > 0)
            or not np.allclose(poids.sum(axis=1), total[:, 0], rtol=1e-12, atol=0)):
        raise ValueError("La pondération doit préserver la somme de chaque ligne et les liens présents.")
    return np.ascontiguousarray(poids)


def resumer(observations, facteurs, graines):
    resume = []
    for facteur in facteurs:
        paires = [(observations[1.0, graine], observations[facteur, graine]) for graine in graines
                  if (facteur, graine) in observations]
        for metrique in METRIQUES:
            a, b = np.array([[ref[metrique], act[metrique]] for ref, act in paires]).reshape(-1, 2).T
            delta = b - a
            sens = 1 if metrique == "r_liens_fc" else -1
            n_ameliore = None if metrique.startswith("contraste_") else int(np.sum(sens * delta > 1e-12))
            resume.append([
                facteur, metrique, len(b), len(graines),
                a.mean() if len(a) else None, b.mean() if len(b) else None,
                delta.mean() if len(delta) else None, n_ameliore,
            ])
    return resume


def tracer(out, facteurs, graines, obs, resume, empirique):
    panneaux = (
        ("contraste_vis", "Visuel · FC inter − intra (r)"),
        ("contraste_sommot", "Somatomoteur · FC inter − intra (r)"),
        ("rmse_fc", "RMSE des liens FC (r) ↓"),
        ("erreur_10_cibles", "Erreur sur les dix cibles dynamiques ↓"),
    )
    moyennes = {(facteur, k): b if n == attendu else np.nan for facteur, k, n, attendu, _, b, _, _ in resume}

    def draw(fig, ax):
        ax.remove()
        fig.set_size_inches(9.5, 6.4)
        for panel, (k, titre) in zip(fig.subplots(2, 2).flat, panneaux):
            for graine in graines:
                valeurs = [obs.get((f, graine), {}).get(k, np.nan) for f in facteurs]
                panel.plot(facteurs, valeurs, "o-", color="#829397", alpha=0.55, markersize=3)
            panel.plot(facteurs, [moyennes[f, k] for f in facteurs], "o-", linewidth=2.1,
                       color=io.MODEL_COLORS["tmfm"], label=f"Moyenne des {len(graines)} graines")
            panel.axvline(1, color="0.5", linestyle=":", linewidth=1)
            panel.set(title=titre, xlabel="Facteur structurel interhémisphérique", xticks=facteurs)
            if k.startswith("contraste_"):
                panel.axhline(empirique[k], color="black", linestyle="--", linewidth=1, label="Empirique V4")
                panel.legend(fontsize=8, loc="best")
            panel.grid(axis="y", alpha=0.25)
        fig.suptitle("tMFM V4 · pondération interhémisphérique avec observation Butterworth")

    io.figure(out, "balayage_interhemispherique", draw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation-run", default=CONFIRMATION_HRF, help="RUN HRF–Butterworth sans suffixe sujet")
    parser.add_argument("--facteurs", nargs="+", type=float, default=FACTEURS, help="Facteurs ≥ 1, témoin 1 inclus")
    parser.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    facteurs = sorted({1.0, *args.facteurs})
    if len(facteurs) < 2 or not all(np.isfinite(f) and f >= 1 for f in facteurs):
        parser.error("Indiquer au moins un facteur fini strictement supérieur à 1.")

    hrf = io.OUTPUT / "06_irmf_virtuelle/02_confirmation_hrf" / "_".join((io.token(args.confirmation_run), *PILOTE))
    manifeste = hrf / "manifest.json"
    etat = io.read_json(manifeste)
    reg = etat["configuration"]
    cfg, model = reg["pilote"], reg["modele"]
    if etat["status"] != "complete" or tuple(cfg[k] for k in ("subject", "session", "version")) != PILOTE:
        raise ValueError("La confirmation HRF–Butterworth du pilote V4 doit être terminée.")

    fichiers = {k: Path(etat["inputs"][k]["path"]) for k in ("manifeste_source", "solveur", "cibles_source")}
    ici = Path(__file__).resolve().parent
    fichiers["pilote_code"] = ici / "pilote.py"
    verifier_entrees(fichiers, etat)
    if io.digest(ici.parent / "dynamique.py") != etat["code_sha256"]["dynamique.py"]:
        raise ValueError("Le calcul des cibles a changé depuis la confirmation.")
    ref = io.read_json(fichiers["manifeste_source"])
    graines = sorted(ref["configuration"]["graines_validation"])
    if ref["status"] != "complete" or graines != sorted(set(reg["graines_reprises"] + reg["graines_calculees"])):
        raise ValueError("Les graines de référence diffèrent de celles de la confirmation.")

    table_bw = hrf / "data/comparaison.csv"
    lignes_bw = [r for r in lire_table(table_bw) if r["variante"] == "tmfm" and r["observation"] == "butterworth"]
    historique = {int(r["graine"]): r for r in lignes_bw}
    if sorted(historique) != graines or len(lignes_bw) != len(graines):
        raise ValueError("Mesures Butterworth témoins manquantes ou dupliquées.")

    solveur = solver_archive(fichiers["solveur"].resolve(strict=True), ref)
    x, grid, n, _, noms, fichiers_pilote = io.load_inputs(cfg)
    sc, fichiers_sc = solveur.setup(cfg, model, noms)
    fichiers.update(fichiers_pilote, **fichiers_sc)
    verifier_entrees({**fichiers_pilote, **fichiers_sc}, etat)
    inter = masque_interhemispherique(noms)
    tr = float(cfg["tr_seconds"])
    cibles = feature_set(x, grid, tr)[0]
    archive = io.read_json(fichiers["cibles_source"])
    np.testing.assert_allclose(cibles, [archive[k] for k in TARGETS], rtol=1e-6, atol=1e-8)
    liens = fc(x)[io.EDGE]
    contrastes = tuple(contraste(liens, noms, nom) for nom in ("Vis", "SomMot"))
    empirique = mesures(x, grid, tr, noms, liens, cibles, contrastes)
    tau = reg["tau_G_s"]
    params = dict(reg["reference"], theta=1 / tau, sigma_ou=reg["amplitudes"]["tmfm"] * np.sqrt(2 / tau))

    out = io.stage_dir("12_evaluer_jumeaux") / "balayage_interhemispherique" / io.run_dir(cfg, "", args.run).name
    reglages = dict(pilote=cfg, modele=model, parametres=params, observation="butterworth",
                    facteurs_inter=facteurs, graines=graines, ordre_regions=noms,
                    intervention="Sur la SC injectée, pondérer les liens inter et rétablir les sommes de lignes.",
                    contraste="FC inter moins intra pour les liens au sein du même réseau.")
    fichiers.update(confirmation=manifeste, reference_butterworth=table_bw,
                    lecteur_confirmation=ici / "confirmer_hrf.py", programme=Path(__file__).resolve())

    print(out.resolve(), flush=True)
    observations, lignes_sc, controle = {}, [], {}
    with io.record(out, "Pondération interhémisphérique · tMFM du pilote V4", reglages, fichiers) as data:
        total_sc = sc.sum(axis=1)
        with (data / "simulations.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, ["facteur_inter", "graine", "statut", "detail", *empirique,
                                             "erreur_contraste_vis", "erreur_contraste_sommot", "erreur_vitesse_mediane"])
            writer.writeheader()
            for facteur in facteurs:
                poids = ponderer(sc, inter, facteur)
                inter_sc = (poids * inter).sum(axis=1)
                fraction = np.divide(inter_sc, total_sc, out=np.zeros_like(total_sc), where=total_sc > 0)
                lignes_sc.extend(zip([facteur] * len(noms), noms, total_sc, poids.sum(axis=1), fraction))
                for graine in graines:
                    info = dict(facteur_inter=facteur, graine=graine)
                    print(f"Facteur {facteur:g} · graine {graine}", flush=True)
                    try:
                        signal = solveur.simulate(poids, cfg, model, params, n, graine)[grid]
                        v = mesures(signal, grid, tr, noms, liens, cibles, contrastes)
                        v.update(erreur_contraste_vis=abs(v["ecart_contraste_vis"]),
                                 erreur_contraste_sommot=abs(v["ecart_contraste_sommot"]),
                                 erreur_vitesse_mediane=abs(v["nu_p50"] - empirique["nu_p50"]))
                        if not np.isfinite(np.array(list(v.values()), dtype=float)).all():
                            raise ValueError("Mesure non finie")
                    except ValueError as exc:
                        if facteur == 1 or not str(exc).startswith(("Intégration instable", "Corrélation indéfinie",
                                                                     "Mesure non finie")):
                            raise
                        writer.writerow(dict(info, statut="inexploitable", detail=str(exc)))
                    else:
                        if facteur == 1:
                            ancienne = np.array([float(historique[graine][k]) for k in empirique])
                            nouvelle = np.array([v[k] for k in empirique])
                            np.testing.assert_allclose(nouvelle, ancienne, rtol=1e-6, atol=1e-8,
                                                       err_msg=f"Témoin Butterworth, graine {graine}")
                            controle[str(graine)] = float(np.max(np.abs(nouvelle - ancienne)))
                        observations[facteur, graine] = v
                        writer.writerow(dict(info, statut="ok", **v))
                    stream.flush()

        resume = resumer(observations, facteurs, graines)
        io.write_table(data / "synthese.csv", [
            "facteur_inter", "metrique", "n_paires", "n_attendu", "moyenne_temoin_apparie",
            "moyenne_facteur", "delta_moyen", "n_graines_ameliorees",
        ], resume)
        io.write_table(data / "sc_par_region.csv", [
            "facteur_inter", "region_receptrice", "somme_initiale", "somme_ajustee", "fraction_inter",
        ], lignes_sc)
        io.write_json(data / "reference.json", dict(empirique=empirique, ecart_max_temoins_archives=controle))
        tracer(out, facteurs, graines, observations, resume, empirique)
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
