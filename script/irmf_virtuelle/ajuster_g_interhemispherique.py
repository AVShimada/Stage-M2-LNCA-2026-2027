"""Ajuster G du tMFM V4 à pondération interhémisphérique fixée, avec validation appariée."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from balayer_interhemispherique import masque_interhemispherique, ponderer
from confirmer_hrf import verifier_entrees
from pilote import PILOTE, contraste, mesures, solver_archive
from dynamique import TARGETS, fc, feature_set
import commun as io


SOURCE_RUN = "20261201T135825446581Z"
FACTEURS = (1.0, 2.0)
GRILLE_G = (0.65, 0.70, 0.725, 0.75, 0.775, 0.80, 0.85)
GRAINES_AJUSTEMENT = (701, 702, 703, 704, 705)
GRAINES_VALIDATION = (711, 712, 713, 714, 715)
MESURES = (
    "erreur_10_cibles", "erreur_chi", "erreur_nu", "rmse_fc", "r_liens_fc",
    "erreur_contraste_vis", "erreur_contraste_sommot", "fc_mediane_r",
)
PANNEAUX = (
    ("erreur_10_cibles", "Erreur sur les dix cibles"),
    ("rmse_fc", "RMSE des liens FC (r)"),
    ("erreur_chi", "Erreur sur la récurrence χ"),
    ("erreur_nu", "Erreur sur la vitesse ν"),
)


def decomposer_erreur(valeurs, cibles):
    deltas = np.array([valeurs[k] for k in TARGETS]) - cibles
    for groupe in ("chi", "nu"):
        masque = [k.startswith(groupe + "_") for k in TARGETS]
        valeurs[f"erreur_{groupe}"] = float(np.linalg.norm(deltas[masque]))
    return valeurs


def choisir_g(facteur, grille, reference, scores):
    comparables = [g for g in grille if scores[facteur, g]["complet"]]
    return min(comparables, key=lambda g: (scores[facteur, g]["erreur_10_cibles"], abs(g-reference), g))


def tracer(out, grille, reference, retenus, ajustement, validation, observations):
    couleurs = {1.0: io.MODEL_COLORS["mfm"], 2.0: io.MODEL_COLORS["tmfm"]}
    def grille_dessin(fig, ax):
        ax.remove()
        fig.set_size_inches(9.8, 6.4)
        for panel, (k, titre) in zip(fig.subplots(2, 2).flat, PANNEAUX):
            for f in FACTEURS:
                valeurs = [ajustement[f, g][k] if ajustement[f, g]["complet"] else np.nan for g in grille]
                panel.plot(grille, valeurs, "o-", color=couleurs[f], label=f"SC ×{f:g}")
                g = retenus[f]
                panel.scatter(g, ajustement[f, g][k], s=85, marker="s", facecolors="none",
                              edgecolors=couleurs[f], zorder=4)
            panel.axvline(reference, color="0.5", linestyle=":", linewidth=1)
            panel.set(title=titre, xlabel="Couplage global G")
            panel.grid(axis="y", alpha=0.25)
        fig.axes[0].legend(fontsize=8)
        fig.suptitle("Ajustement sur le pilote V4 · carrés autour des réglages retenus")

    def validation_dessin(fig, ax):
        ax.remove()
        fig.set_size_inches(10.3, 6.5)
        cles = tuple(validation)
        for panel, (k, titre) in zip(fig.subplots(2, 2).flat, PANNEAUX):
            for graine in GRAINES_VALIDATION:
                y = [observations.get((f, g, graine), {}).get(k, np.nan) for f, g in cles]
                panel.plot(range(len(cles)), y, "o-", color="#829397", alpha=0.45, markersize=3)
            y = [validation[f, g][k] if validation[f, g]["complet"] else np.nan for f, g in cles]
            panel.plot(range(len(cles)), y, "o-", linewidth=2.2, color="black")
            panel.set(title=titre, xticks=range(len(cles)),
                      xticklabels=[f"SC ×{f:g}\nG = {g:g}" for f, g in cles])
            panel.grid(axis="y", alpha=0.25)
        fig.suptitle("Validation appariée · lignes grises par graine · moyenne en noir")

    io.figure(out, "ajustement_G", grille_dessin)
    io.figure(out, "validation_G", validation_dessin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default=SOURCE_RUN, help="RUN du balayage interhémisphérique du pilote")
    parser.add_argument("--g", type=float, nargs="+", default=GRILLE_G, help="Valeurs de G à tester, témoin inclus")
    parser.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    if not all(np.isfinite(g) and g >= 0 for g in args.g):
        parser.error("Les valeurs de G doivent être finies et positives ou nulles.")

    base = io.stage_dir("12_evaluer_jumeaux")
    source = base / "balayage_interhemispherique" / "_".join((io.token(args.source_run), *PILOTE))
    manifeste = source / "manifest.json"
    etat = io.read_json(manifeste)
    reg = etat["configuration"]
    cfg, model, params = reg["pilote"], reg["modele"], reg["parametres"]
    if (etat["status"] != "complete" or tuple(cfg[k] for k in ("subject", "session", "version")) != PILOTE
            or reg["observation"] != "butterworth" or not set(FACTEURS) <= set(reg["facteurs_inter"])):
        raise ValueError("Il faut le balayage interhémisphérique terminé du pilote V4 avec ×1 et ×2.")
    reference = params["G"]
    grille = sorted(set(args.g) | {reference})
    if len(grille) < 2:
        parser.error("Indiquer au moins une valeur de G différente du témoin.")
    anciennes = set(reg["graines"])
    ajuste, valide = set(GRAINES_AJUSTEMENT), set(GRAINES_VALIDATION)
    if ajuste & valide or anciennes & (ajuste | valide):
        raise ValueError("Les graines d’ajustement, de validation et du balayage source doivent être distinctes.")

    fichiers = {k: Path(etat["inputs"][k]["path"]) for k in ("solveur", "manifeste_source", "cibles_source")}
    ici = Path(__file__).resolve().parent
    verifier_entrees(dict(fichiers, pilote_code=ici/"pilote.py", programme=ici/"balayer_interhemispherique.py"), etat)
    if io.digest(ici.parent/"dynamique.py") != etat["code_sha256"]["dynamique.py"]:
        raise ValueError("Le calcul des cibles a changé depuis le balayage source.")
    solveur = solver_archive(fichiers["solveur"].resolve(strict=True), io.read_json(fichiers["manifeste_source"]))
    x, grid, n, _, labels, entrees = io.load_inputs(cfg)
    sc, entrees_sc = solveur.setup(cfg, model, labels)
    fichiers.update(entrees, **entrees_sc)
    verifier_entrees({**entrees, **entrees_sc}, etat)
    tr = float(cfg["tr_seconds"])
    q = feature_set(x, grid, tr)[0]
    archive = io.read_json(fichiers["cibles_source"])
    np.testing.assert_allclose(q, [archive[k] for k in TARGETS], rtol=1e-6, atol=1e-8)
    liens = fc(x)[io.EDGE]
    contrastes = tuple(contraste(liens, labels, r) for r in ("Vis", "SomMot"))
    inter = masque_interhemispherique(labels)
    poids = {f: ponderer(sc, inter, f) for f in FACTEURS}

    out = io.stage_dir("11_ajuster_tmfm") / "G_interhemispherique" / io.run_dir(cfg, "", args.run).name
    config = dict(pilote=cfg, modele=model, parametres_temoins=params, observation="butterworth",
                  facteurs_inter=FACTEURS, grille_G=grille, graines_ajustement=GRAINES_AJUSTEMENT,
                  graines_validation=GRAINES_VALIDATION, critere="minimiser la moyenne de la norme des dix écarts",
                  norme_chi_nu="normes euclidiennes des cinq écarts de récurrence et de vitesse, par simulation")
    fichiers.update(balayage_interhemispherique=manifeste, ponderation=ici/"balayer_interhemispherique.py",
                    mesures=ici/"pilote.py", lecteur=ici/"confirmer_hrf.py", programme=Path(__file__).resolve())

    print(out.resolve(), flush=True)
    with io.record(out, "Ajustement de G · tMFM avec pondération interhémisphérique", config, fichiers) as data:
        observations = {}
        with (data/"simulations.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, ["phase", "facteur_inter", "G", "graine", "statut", "detail",
                                             *MESURES, "contraste_vis", "contraste_sommot", *TARGETS])
            writer.writeheader()

            def evaluer(facteur, g, graines, phase):
                valeurs = []
                for graine in graines:
                    info = dict(phase=phase, facteur_inter=facteur, G=g, graine=graine)
                    try:
                        signal = solveur.simulate(poids[facteur], cfg, model, dict(params, G=g), n, graine)[grid]
                        v = decomposer_erreur(mesures(signal, grid, tr, labels, liens, q, contrastes), q)
                        v.update(erreur_contraste_vis=abs(v["ecart_contraste_vis"]),
                                 erreur_contraste_sommot=abs(v["ecart_contraste_sommot"]))
                        scores = {k: v[k] for k in (*MESURES, "contraste_vis", "contraste_sommot", *TARGETS)}
                        if not np.isfinite(np.array(list(scores.values()), dtype=float)).all():
                            raise ValueError("Mesure non finie")
                    except ValueError as exc:
                        if g == reference or not str(exc).startswith(("Intégration instable", "Corrélation indéfinie",
                                                                      "Mesure non finie")):
                            raise
                        writer.writerow(dict(info, statut="inexploitable", detail=str(exc)))
                    else:
                        valeurs.append(scores)
                        if phase == "validation":
                            observations[facteur, g, graine] = scores
                        writer.writerow(dict(info, statut="ok", **scores))
                    stream.flush()
                message = f"{phase} · SC ×{facteur:g} · G={g:g} · {len(valeurs)}/{len(graines)} graines"
                print(message, flush=True)
                print(message, file=sys.__stdout__, flush=True)
                return dict(n_ok=len(valeurs), n_graines=len(graines), complet=len(valeurs)==len(graines),
                            **{k: mean(v[k] for v in valeurs) if valeurs else None for k in MESURES})

            ajustement = {(f, g): evaluer(f, g, GRAINES_AJUSTEMENT, "ajustement") for f in FACTEURS for g in grille}
            retenus = {f: choisir_g(f, grille, reference, ajustement) for f in FACTEURS}
            validation = {(f, g): evaluer(f, g, GRAINES_VALIDATION, "validation")
                          for f in FACTEURS for g in dict.fromkeys((reference, retenus[f]))}

        colonnes = ("n_ok", "n_graines", "complet", *MESURES)
        io.write_table(data/"grille.csv", ["phase", "facteur_inter", "G", *colonnes],
                       ([phase, f, g, *[ligne[k] for k in colonnes]]
                        for phase, tableau in (("ajustement", ajustement), ("validation", validation))
                        for (f, g), ligne in tableau.items()))
        comparaisons = [
            ("ajustement_x1", (1.0, reference), (1.0, retenus[1.0])),
            ("ajustement_x2", (2.0, reference), (2.0, retenus[2.0])),
            ("ponderation_G_temoin", (1.0, reference), (2.0, reference)),
            ("ponderation_G_ajustes", (1.0, retenus[1.0]), (2.0, retenus[2.0])),
        ]
        deltas = []
        for nom, a, b in comparaisons:
            paires = [(observations[(*a, graine)], observations[(*b, graine)]) for graine in GRAINES_VALIDATION
                      if (*a, graine) in observations and (*b, graine) in observations]
            for k in MESURES:
                ecarts = [apres[k] - avant[k] for avant, apres in paires]
                deltas.append([nom, *a, *b, k, len(paires), mean(ecarts) if ecarts else None])
        io.write_table(data/"deltas_validation.csv", [
            "comparaison", "facteur_A", "G_A", "facteur_B", "G_B", "metrique", "n_paires", "moyenne_B_moins_A",
        ], deltas)
        io.write_json(data/"resultat.json", {
            "reference_empirique": dict(contraste_vis=contrastes[0], contraste_sommot=contrastes[1],
                                        fc_mediane_r=float(np.median(liens))),
            "facteurs": {str(f): dict(G_temoin=reference, G_ajuste=retenus[f],
                                     choix_en_bord_de_grille=retenus[f] in (grille[0], grille[-1]),
                                     validation_temoin=validation[f, reference],
                                     validation_G_ajuste=validation[f, retenus[f]]) for f in FACTEURS},
        })
        tracer(out, grille, reference, retenus, ajustement, validation, observations)
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
