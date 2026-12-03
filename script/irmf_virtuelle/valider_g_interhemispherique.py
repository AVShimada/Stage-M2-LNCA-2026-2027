"""Tester le transfert du G ajusté sur les cinq sujets V4, avec SC ×1 et ×2."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from ajuster_g_interhemispherique import FACTEURS, decomposer_erreur
from balayer_interhemispherique import METRIQUES, masque_interhemispherique, ponderer
from confirmer_hrf import lire_table, verifier_entrees
from pilote import PILOTE, contraste, mesures, solver_archive
from valider_interhemispherique import ENTREES_SUJET, RESEAUX, ajouter_erreurs
from dynamique import TARGETS, fc, feature_set
import commun as io


VALIDATION_RUN = "20261201T140829069841Z"
AJUSTEMENT_RUN = "20261201T153314660359Z"
INDICATEURS = (*METRIQUES, "erreur_chi", "erreur_nu")
PANNEAUX = (
    ("rmse_fc", "RMSE des liens FC (r)"),
    ("erreur_10_cibles", "Erreur sur les dix cibles"),
    ("erreur_chi", "Erreur de récurrence χ"),
    ("erreur_nu", "Erreur de vitesse ν"),
    ("erreur_contraste_vis", "Écart au contraste visuel"),
    ("erreur_contraste_sommot", "Écart au contraste somatomoteur"),
)


def verifier_temoin(ligne, empirique, cibles):
    v = {k: float(ligne[k]) for k in (*METRIQUES, *TARGETS)}
    decomposer_erreur(v, cibles)
    controles = [np.hypot(v["erreur_chi"], v["erreur_nu"])]
    controles.extend(abs(v[k] - empirique[k]) for k in ("contraste_vis", "contraste_sommot", "nu_p50"))
    np.testing.assert_allclose(controles, [v[k] for k in (
        "erreur_10_cibles", "erreur_contraste_vis", "erreur_contraste_sommot", "erreur_vitesse_mediane",
    )], rtol=1e-6, atol=1e-8, err_msg=f"Témoin archivé {ligne['sujet']} · graine {ligne['graine']}")
    if not np.isfinite(list(v.values())).all():
        raise ValueError(f"Témoin non fini pour {ligne['sujet']} · graine {ligne['graine']}.")
    return v


def resumer(sujets, graines, conditions, obs):
    par_sujet = {}
    for sujet in sujets:
        for f, g in conditions:
            etats = [obs[sujet, f, g, s] for s in graines if (sujet, f, g, s) in obs]
            if len(etats) == len(graines):
                par_sujet[sujet, f, g] = {k: mean(v[k] for v in etats) for k in INDICATEURS}
    complets = [s for s in sujets if all((s, f, g) in par_sujet for f, g in conditions)]
    return par_sujet, complets


def tracer(out, sujets, conditions, par_sujet, complets):
    def draw(fig, ax):
        ax.remove()
        fig.set_size_inches(13, 7.6)
        indices = range(len(conditions))
        axes = fig.subplots(2, 3).flat
        for panel, (k, titre) in zip(axes, PANNEAUX):
            for sujet in sujets:
                valeurs = [par_sujet.get((sujet, f, g), {}).get(k, np.nan) for f, g in conditions]
                panel.plot(indices, valeurs, "o-", label=sujet, alpha=0.65)
            if complets:
                panel.plot(indices, [mean(par_sujet[s, f, g][k] for s in complets) for f, g in conditions],
                           "o-", color="black", linewidth=2.2, label=f"Moyenne ({len(complets)} sujets)")
            panel.set(title=titre, xticks=indices, xticklabels=[f"SC ×{f:g}\nG = {g:g}" for f, g in conditions])
            panel.grid(axis="y", alpha=0.25)
        fig.axes[2].legend(fontsize=7, ncol=2)
        fig.suptitle("Transfert du réglage G · tMFM V4 visite 1 · moyennes sur les graines par sujet")

    io.figure(out, "validation_G_cinq_sujets", draw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-run", default=VALIDATION_RUN)
    parser.add_argument("--ajustement-run", default=AJUSTEMENT_RUN, help="RUN du pilote sans suffixe sujet")
    parser.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()

    base = io.stage_dir("12_evaluer_jumeaux")
    archive = base/"validation_interhemispherique"/io.token(args.validation_run)
    ajustement = io.stage_dir("11_ajuster_tmfm")/"G_interhemispherique"/"_".join((io.token(args.ajustement_run), *PILOTE))
    sources = dict(validation=archive/"manifest.json", ajustement=ajustement/"manifest.json",
                   choix_G=ajustement/"data/resultat.json", simulations_G_temoin=archive/"data/simulations.csv",
                   cibles_empiriques=archive/"data/reference_empirique.csv")
    mv, ma = [io.read_json(sources[k]) for k in ("validation", "ajustement")]
    v, a = mv["configuration"], ma["configuration"]
    if (any(m["status"] != "complete" for m in (mv, ma))
            or any(r["observation"] != "butterworth" or not set(FACTEURS) <= set(r["facteurs_inter"]) for r in (v, a))
            or v["parametres"] != a["parametres_temoins"]
            or tuple(a["pilote"][k] for k in ("subject", "session", "version")) != PILOTE):
        raise ValueError("Il faut les deux runs terminés, avec les mêmes paramètres témoins Butterworth.")
    params = v["parametres"]
    g0 = params["G"]
    choix = io.read_json(sources["choix_G"])["facteurs"]
    retenus = [choix[str(f)] for f in FACTEURS]
    g1 = retenus[0]["G_ajuste"]
    if (g1 == g0 or g1 not in a["grille_G"]
            or any(r["G_temoin"] != g0 or r["G_ajuste"] != g1 or not r["validation_G_ajuste"]["complet"]
                   for r in retenus)):
        raise ValueError("L'expérience croisée attend un même G ajusté distinct du témoin pour ×1 et ×2.")
    conditions = [(f, g) for f in FACTEURS for g in (g0, g1)]

    ici = Path(__file__).resolve().parent
    inputs_communs = dict(solveur=Path(mv["inputs"]["solveur"]["path"]),
                         ponderation=ici/"balayer_interhemispherique.py", mesures=ici/"pilote.py")
    for m in (mv, ma):
        verifier_entrees(inputs_communs, m)
        if io.digest(ici.parent/"dynamique.py") != m["code_sha256"]["dynamique.py"]:
            raise ValueError("Le calcul des cibles a changé depuis un des runs sources.")
    balayage = Path(mv["inputs"]["balayage"]["path"])
    verifier_entrees({"balayage": balayage}, mv)
    verifier_entrees({"manifeste_source": balayage}, ma)
    m_base = io.read_json(balayage)
    cfg_base, model_base = m_base["configuration"]["pilote"], m_base["configuration"]["modele"]
    if (m_base["status"] != "complete" or a["modele"] != model_base
            or (cfg_base["session"], cfg_base["version"], cfg_base["censor_mode"]) != ("ses-1", "V4", "none")):
        raise ValueError("Le solveur doit reprendre le modèle historique et la visite 1 V4.")
    solveur = solver_archive(inputs_communs["solveur"].resolve(strict=True), m_base)
    sujets, graines = v["sujets"], v["graines"]
    if not sujets or not graines or len(set(sujets)) != len(sujets) or len(set(graines)) != len(graines):
        raise ValueError("Les sujets et les graines doivent être distincts.")
    lignes_emp = lire_table(sources["cibles_empiriques"])
    emp_archives = {r["sujet"]: r for r in lignes_emp}
    lignes = [r for r in lire_table(sources["simulations_G_temoin"]) if float(r["facteur_inter"]) in FACTEURS]
    temoins = {(r["sujet"], float(r["facteur_inter"]), int(r["graine"])): r for r in lignes}
    if (len(lignes_emp) != len(sujets) or set(emp_archives) != set(sujets) or len(temoins) != len(lignes)
            or set(temoins) != {(s, f, k) for s in sujets for f in FACTEURS for k in graines}
            or any(r["statut"] != "ok" for r in lignes)):
        raise ValueError("Les témoins ×1 et ×2 doivent être complets pour chaque sujet et graine.")
    sources.update(inputs_communs, manifeste_modele=balayage, decomposition=ici/"ajuster_g_interhemispherique.py",
                   programme=Path(__file__).resolve(), lecteur=ici/"confirmer_hrf.py",
                   erreurs=ici/"valider_interhemispherique.py")

    entrees = {s: {k: Path(mv["inputs"][f"{s}_{k}"]["path"]) for k in ENTREES_SUJET} for s in sujets}
    sources_sujets = {f"{s}_{k}": p for s, fichiers in entrees.items() for k, p in fichiers.items()}
    verifier_entrees(sources_sujets, mv)
    sources.update(sources_sujets)
    out = base/"validation_G_interhemispherique"/io.token(args.run)
    config = dict(sujets=sujets, graines=graines, conditions=conditions, parametres_temoins=params,
                  observation="butterworth", ordre_regions=v["ordre_regions"],
                  agregation="paires par graine, puis poids égal aux sujets complets sur les quatre conditions")
    print(out.resolve(), flush=True)

    obs = {}
    champs = (*INDICATEURS, *TARGETS)
    with io.record(out, "Transfert de G ajusté · validation interhémisphérique V4", config, sources) as data:
        with (data/"simulations.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, ["sujet", "facteur_inter", "G", "graine", "statut", "provenance",
                                             "detail", *champs])
            writer.writeheader()
            for sujet, fichiers in entrees.items():
                cfg = dict(cfg_base, subject=sujet, sc_weights=model_base["sc_model_weights"],
                           **{k: str(fichiers[k]) for k in ("bold", "sc", "labels_bold", "labels_sc")})
                model = dict(model_base, sc_model=str(fichiers["sc_model"]),
                             sc_model_labels=str(fichiers["sc_model_labels"]))
                x, grid, n, _, labels, _ = io.load_inputs(cfg)
                sc, _ = solveur.setup(cfg, model, labels)
                tr = cfg["tr_seconds"]
                liens, q = fc(x)[io.EDGE], feature_set(x, grid, tr)[0]
                contrasts = tuple(contraste(liens, labels, r) for r in RESEAUX)
                emp = dict(contraste_vis=contrasts[0], contraste_sommot=contrasts[1], **dict(zip(TARGETS, q)))
                np.testing.assert_allclose(list(emp.values()), [float(emp_archives[sujet][k]) for k in emp],
                                           rtol=1e-6, atol=1e-8, err_msg=f"Cibles empiriques · {sujet}")
                inter = masque_interhemispherique(labels)

                for f in FACTEURS:
                    c = ponderer(sc, inter, f)
                    for g in (g0, g1):
                        n_ok = 0
                        for graine in graines:
                            info = dict(sujet=sujet, facteur_inter=f, G=g, graine=graine,
                                        provenance="archive" if g == g0 else "rejeu")
                            if g == g0:
                                valeurs = verifier_temoin(temoins[sujet, f, graine], emp, q)
                            else:
                                try:
                                    signal = solveur.simulate(c, cfg, model, dict(params, G=g), n, graine)[grid]
                                    v_sim = mesures(signal, grid, tr, labels, liens, q, contrasts)
                                    valeurs = decomposer_erreur(ajouter_erreurs(v_sim, emp), q)
                                    if not np.isfinite(np.array([valeurs[k] for k in champs], dtype=float)).all():
                                        raise ValueError("Mesure non finie")
                                except ValueError as exc:
                                    if not str(exc).startswith(("Intégration instable", "Corrélation indéfinie",
                                                                "Mesure non finie")):
                                        raise
                                    writer.writerow(dict(info, statut="inexploitable", detail=str(exc)))
                                    stream.flush()
                                    continue
                            obs[sujet, f, g, graine] = valeurs
                            writer.writerow(dict(info, statut="ok", **{k: valeurs[k] for k in champs}))
                            stream.flush()
                            n_ok += 1
                        message = f"{sujet} · SC ×{f:g} · G={g:g} · {n_ok}/{len(graines)} graines exploitables"
                        print(message, flush=True)
                        print(message, file=sys.__stdout__, flush=True)

        par_sujet, complets = resumer(sujets, graines, conditions, obs)
        io.write_table(data/"par_sujet.csv", ["sujet", "facteur_inter", "G", *INDICATEURS],
                       ([s, f, g, *[v[k] for k in INDICATEURS]] for (s, f, g), v in par_sujet.items()))
        cas = (
            ("effet_G_x1", (1.0, g0), (1.0, g1)),
            ("effet_G_x2", (2.0, g0), (2.0, g1)),
            ("effet_SC_G_temoin", (1.0, g0), (2.0, g0)),
            ("effet_SC_G_ajuste", (1.0, g1), (2.0, g1)),
            ("candidat_contre_reference", (1.0, g0), (2.0, g1)),
        )
        synthese, paires = [], []
        for nom, a0, a1 in cas:
            for k in INDICATEURS:
                differences = []
                for sujet in sujets:
                    ancien, nouveau = (par_sujet.get((sujet, *pair)) for pair in (a0, a1))
                    if ancien is None or nouveau is None:
                        continue
                    delta = nouveau[k] - ancien[k]
                    paires.append([sujet, nom, k, ancien[k], nouveau[k], delta])
                    if sujet in complets:
                        differences.append((ancien[k], nouveau[k], delta))
                sens = 1 if k == "r_liens_fc" else -1
                n_ameliores = None if k.startswith("contraste_") else sum(sens*d > 1e-12 for _, _, d in differences)
                moyennes = [mean(c) for c in zip(*differences)] if differences else [None] * 3
                synthese.append([nom, k, len(complets), len(sujets), *moyennes, n_ameliores])
        io.write_table(data/"comparaisons_par_sujet.csv",
                       ["sujet", "comparaison", "metrique", "moyenne_A", "moyenne_B", "B_moins_A"], paires)
        io.write_table(data/"synthese_groupe.csv", ["comparaison", "metrique", "n_sujets_complets", "n_sujets_prevus",
                       "moyenne_A", "moyenne_B", "B_moins_A", "n_sujets_ameliores"], synthese)
        io.write_json(data/"resume.json", dict(G_temoin=g0, G_ajuste=g1, sujets_complets=complets,
                      sujets_prevus=sujets, n_temoins_archives=len(temoins),
                      n_rejeux_exploitables=len(obs)-len(temoins), n_rejeux_prevus=len(temoins)))
        tracer(out, sujets, conditions, par_sujet, complets)
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
