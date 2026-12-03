"""Inventorier les entrées V4, puis comparer deux réglages tMFM sur un lot indépendant."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import re
from statistics import mean
import sys

import numpy as np

from ajuster_g_interhemispherique import decomposer_erreur
from balayer_interhemispherique import masque_interhemispherique, ponderer
from confirmer_hrf import lire_table, verifier_entrees
from decrire_second_scan import read_population
from dynamique import TARGETS, fc, feature_set
from pilote import PILOTE, contraste, mesures, solver_archive
from valider_g_interhemispherique import INDICATEURS, tracer
from valider_interhemispherique import RESEAUX, ajouter_erreurs
import commun as io


TRANSFERT_RUN = "20261202T102112705278Z"
POPULATION_RUN = "20261124T160858261377Z"
GRAINES = (721, 722, 723, 724, 725)
GRAINE_LOT = 20261202
VISITES = ("ses-1", "ses-2")
NB_STRATES = 5


def base_inventaire():
    return io.OUTPUT / "05_imagerie_cohorte/00_inventaire_v4"


def lire_transfert(run):
    dossier = io.stage_dir("12_evaluer_jumeaux") / "validation_G_interhemispherique" / io.token(run)
    sources = {"transfert": dossier/"manifest.json", "resume_transfert": dossier/"data/resume.json"}
    etat = io.read_json(sources["transfert"])
    rec = io.read_json(sources["resume_transfert"])
    reg = etat["configuration"]
    g0, g1 = rec["G_temoin"], rec["G_ajuste"]
    conditions = ((1., g0), (2., g1))
    if (etat["status"] != "complete" or reg["observation"] != "butterworth"
            or reg["parametres_temoins"]["G"] != g0 or g0 == g1
            or any(list(c) not in reg["conditions"] for c in conditions)
            or rec["sujets_complets"] != reg["sujets"] or set(GRAINES) & set(reg["graines"])):
        raise ValueError("Le transfert source doit être terminé avec les deux conditions et tous les sujets.")
    inputs = {k: Path(etat["inputs"][k]["path"]) for k in ("solveur", "manifeste_modele")}
    ici = Path(__file__).resolve().parent
    inputs.update(ponderation=ici/"balayer_interhemispherique.py", mesures=ici/"pilote.py",
                  decomposition=ici/"ajuster_g_interhemispherique.py", erreurs=ici/"valider_interhemispherique.py",
                  programme=ici/"valider_g_interhemispherique.py")
    verifier_entrees(inputs, etat)
    if io.digest(ici.parent/"dynamique.py") != etat["code_sha256"]["dynamique.py"]:
        raise ValueError("Le calcul des cibles diffère du transfert source.")
    modele_source = io.read_json(inputs["manifeste_modele"])
    pilote, modele = [modele_source["configuration"][k] for k in ("pilote", "modele")]
    if (modele_source["status"] != "complete"
            or tuple(pilote[k] for k in ("subject", "session", "version")) != PILOTE
            or pilote["censor_mode"] != "none"):
        raise ValueError("Le modèle historique doit reprendre le pilote V4 sans censure.")
    solveur = solver_archive(inputs["solveur"].resolve(strict=True), modele_source)
    sources.update({f"code_{k}" if k == "programme" else k: p for k, p in inputs.items()})
    sources["programme"] = Path(__file__).resolve()
    return pilote, modele, reg, conditions, solveur, sources


def chemins(pilote, modele, sujet, visite):
    modeles = dict(bold=pilote["bold"], fc_z=pilote["fc_reference_z"],
                   sc_log=pilote["sc"], sc_sift2=modele["sc_model"])
    return {k: v.replace("sub-0001", sujet).replace("ses-1", visite) for k, v in modeles.items()}


def disponible(path):
    return path.is_file() and path.stat().st_size > 0


def entrees_sujet(pilote, modele, solveur, sujet, attendus=None):
    paths = chemins(pilote, modele, sujet, "ses-1")
    sc = paths["sc_sift2"]
    cfg = dict(pilote, subject=sujet, bold=paths["bold"],
               sc=sc, labels_sc=modele["sc_model_labels"], sc_weights=modele["sc_model_weights"])
    individuel = dict(modele, sc_model=sc)
    x, grid, n, _, labels, fichiers = io.load_inputs(cfg)
    c, sc_files = solveur.setup(cfg, individuel, labels)
    fichiers.update(sc_files)
    if attendus is not None:
        verifier_entrees({f"{sujet}_{k}": p for k, p in fichiers.items()}, attendus)
    q = feature_set(x, grid, cfg["tr_seconds"])[0]
    return cfg, individuel, x, grid, n, labels, c, q, fichiers


def lire_population(run):
    dossiers = {k: io.stage_dir(k)/io.token(run) for k in ("cohorte_metadonnees", "cohorte_tests_complets")}
    meta = dossiers["cohorte_metadonnees"]
    filtre = dossiers["cohorte_tests_complets"]
    sources = dict(manifeste_metadonnees=meta/"manifest.json", demographie=meta/"data/demographie.csv",
                   manifeste_cohorte=filtre/"manifest.json", cohorte=filtre/"data/second_scan_demographie.xlsx",
                   config_suivi=io.ROOT/"config/suivi.json")
    if any(io.read_json(sources[k])["status"] != "complete" for k in ("manifeste_metadonnees", "manifeste_cohorte")):
        raise ValueError("Les exports démographiques et la sélection cognitive doivent être terminés.")
    rows = lire_table(sources["demographie"])
    declarations = {(r["subject"], r["session"]): r for r in rows}
    if len(declarations) != len(rows):
        raise ValueError("Doublon sujet–visite dans les métadonnées.")
    filtres = read_population(sources["cohorte"], io.read_json(sources["config_suivi"]))[0]["ses-1"]
    return declarations, filtres, sources


def inventorier(args):
    pilote, modele, reg, _, solveur, sources = lire_transfert(args.transfert_run)
    declarations, filtres, population = lire_population(args.population_run)
    root = Path(pilote["dataset_root"]).resolve(strict=True)
    modalites = [root/k for k in ("FC", "SC")]
    if not all(p.is_dir() for p in modalites):
        raise FileNotFoundError(f"Arborescence FC/SC introuvable dans {root}.")
    sujets = {p.name for d in modalites for p in d.iterdir() if p.is_dir() and re.fullmatch(r"sub-\d+", p.name)}
    exclus = {pilote["subject"], *reg["sujets"]}
    sujets.update(s for s, _ in declarations)
    sujets.update(filtres)
    if not sujets:
        raise ValueError("Aucun sujet trouvé dans la population ni dans les dossiers FC et SC.")

    lignes, couples = [], set()
    for s in sorted(sujets):
        for visite in VISITES:
            paths = chemins(pilote, modele, s, visite)
            present = {k: int(disponible(root/p)) for k, p in paths.items()}
            if present["bold"] and present["sc_sift2"]:
                couples.add((s, visite))
            demo = declarations.get((s, visite), {})
            lignes.append(dict(sujet=s, session=visite, cohorte_cognitive=int(s in filtres),
                               deja_etudie=int(s in exclus), fc_declaree=demo.get("fc_declaree", ""),
                               sc_declaree=demo.get("sc_declaree", ""), **present,
                               **{f"chemin_{k}": p for k, p in paths.items()}))
    candidats = sorted((float(r["age"]), s) for s, r in filtres.items()
                       if s not in exclus and (s, "ses-1") in couples and r["age"] is not None
                       and np.isfinite(float(r["age"])))

    # Strates d'effectif proche, définies sur les âges des candidats qui ont les deux entrées.
    rng = np.random.default_rng(GRAINE_LOT)
    strates = np.array_split(np.arange(len(candidats)), NB_STRATES)
    selection, echecs = [], []
    for numero, indices in enumerate(strates, 1):
        retenus = 0
        for i in rng.permutation(indices):
            age, sujet = candidats[i]
            try:
                _, _, _, _, n, _, _, _, fichiers = entrees_sujet(pilote, modele, solveur, sujet)
            except (OSError, ValueError) as exc:
                echecs.append([sujet, numero, str(exc)])
                continue
            selection.append([sujet, "ses-1", age, numero, n])
            sources.update({f"{sujet}_{k}": p for k,p in fichiers.items()})
            retenus += 1
            if retenus == args.par_strate:
                break

    apparies = {s for s in sujets if all((s, v) in couples for v in VISITES)}
    resume = dict(
        n_sujets_inventories=len(sujets), n_cohorte_cognitive=len(filtres),
        n_bold_v4_par_visite={v: sum(row["bold"] for row in lignes if row["session"] == v) for v in VISITES},
        n_sc_sift2_par_visite={v: sum(row["sc_sift2"] for row in lignes if row["session"] == v) for v in VISITES},
        n_bold_v4_et_sc_sift2_par_visite={v: sum(j == v for _, j in couples) for v in VISITES},
        n_lignes_bold_et_sc_avec_fc_fisherz=sum(row["bold"] and row["fc_z"] and row["sc_sift2"] for row in lignes),
        n_sujets_bold_v4_et_sc_sift2_aux_deux_visites=len(apparies),
        n_cohorte_cognitive_bold_v4_et_sc_sift2_aux_deux_visites=len(apparies & set(filtres)),
        n_candidats_visite1=len(candidats), n_ecartes_par_controle=len(echecs),
        n_lot_prevu=NB_STRATES*args.par_strate, n_lot_retenu=len(selection),
    )
    out = base_inventaire()/io.token(args.run)
    sources.update(population)
    config = dict(transfert_run=args.transfert_run, population_run=args.population_run,
                  visites=list(VISITES), sujets_exclus=sorted(exclus), lot=[r[0] for r in selection],
                  par_strate=args.par_strate, graine_lot=GRAINE_LOT, choix="tirage par quintile d’âge",
                  ordre_regions=reg["ordre_regions"], tr_secondes=pilote["tr_seconds"])
    with io.record(out, "Inventaire V4 Schaefer 100 et lot indépendant", config, sources) as data:
        io.write_table(data/"disponibilite.csv", lignes[0].keys(), (r.values() for r in lignes))
        io.write_table(data/"lot.csv", ["sujet", "session", "age", "strate_age", "n_volumes"], selection)
        io.write_table(data/"controle_ecarts.csv", ["sujet", "strate_age", "cause"], echecs)
        io.write_json(data/"resume.json", resume)
    print(out.resolve(), flush=True)
    print(f"Lot : {len(selection)}/{resume['n_lot_prevu']} sujets. Appariés aux deux visites : {len(apparies)}.")


def valider(args):
    inventaire = base_inventaire()/io.token(args.inventaire_run)
    manifeste = inventaire/"manifest.json"
    etat = io.read_json(manifeste)
    reg = etat["configuration"]
    lot = inventaire/"data/lot.csv"
    selection = lire_table(lot)
    sujets = [row["sujet"] for row in selection]
    if (etat["status"] != "complete" or reg["lot"] != sujets or len(set(sujets)) != len(sujets)
            or len(sujets) != NB_STRATES*reg["par_strate"] or set(sujets) & set(reg["sujets_exclus"])):
        raise ValueError("Le lot indépendant doit être complet et identique au manifeste de l’inventaire.")
    pilote, modele, transfert, conditions, solveur, sources = lire_transfert(reg["transfert_run"])
    verifier_entrees(sources, etat)
    sources.update(inventaire=manifeste, lot=lot)
    for sujet in sujets:
        for k in ("bold", "sc", "labels_bold", "labels_sc", "sc_model", "sc_model_labels"):
            nom = f"{sujet}_{k}"
            sources[nom] = Path(etat["inputs"][nom]["path"])
    verifier_entrees({k: p for k, p in sources.items() if k.startswith("sub-")}, etat)
    params = transfert["parametres_temoins"]
    out = io.stage_dir("12_evaluer_jumeaux")/"validation_lot_v4"/io.token(args.run)
    config = dict(sujets=sujets, conditions=conditions, graines=GRAINES, parametres_temoins=params,
                  observation="butterworth", ordre_regions=reg["ordre_regions"],
                  agregation="paires par graine, puis poids égal aux sujets complets sur les deux conditions")
    print(out.resolve(), flush=True)
    champs = (*INDICATEURS, *TARGETS)
    with io.record(out, "Validation du tMFM · lot indépendant V4", config, sources) as data:
        par_sujet, complets = {}, []
        with (data/"simulations.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, ["sujet", "facteur_inter", "G", "graine", "statut", "detail", *champs])
            writer.writeheader()
            for row in selection:
                sujet = row["sujet"]
                cfg, model, x, grid, n, labels, c, q, _ = entrees_sujet(pilote, modele, solveur, sujet, etat)
                if n != int(row["n_volumes"]) or row["session"] != cfg["session"]:
                    raise ValueError(f"Entrée différente de l’inventaire : {sujet}")
                tr = cfg["tr_seconds"]
                inter, liens = masque_interhemispherique(labels), fc(x)[io.EDGE]
                contrasts = tuple(contraste(liens, labels, r) for r in RESEAUX)
                emp = dict(contraste_vis=contrasts[0], contraste_sommot=contrasts[1], **dict(zip(TARGETS, q)))
                for f, g in conditions:
                    poids, mesures_condition = ponderer(c, inter, f), []
                    for seed in GRAINES:
                        info = dict(sujet=sujet, facteur_inter=f, G=g, graine=seed)
                        try:
                            y = solveur.simulate(poids, cfg, model, dict(params, G=g), n, seed)[grid]
                            m = mesures(y, grid, tr, labels, liens, q, contrasts)
                            m = decomposer_erreur(ajouter_erreurs(m, emp), q)
                            select = {k: m[k] for k in champs}
                            if not np.isfinite(np.array(list(select.values()), dtype=float)).all():
                                raise ValueError("Mesure non finie")
                        except ValueError as exc:
                            if not str(exc).startswith(("Intégration instable", "Corrélation indéfinie",
                                                        "Mesure non finie")):
                                raise
                            writer.writerow(dict(info, statut="inexploitable", detail=str(exc)))
                        else:
                            mesures_condition.append(select)
                            writer.writerow(dict(info, statut="ok", **select))
                        stream.flush()
                    if len(mesures_condition) == len(GRAINES):
                        par_sujet[sujet, f, g] = {k: mean(v[k] for v in mesures_condition) for k in INDICATEURS}
                    message = f"{sujet} · SC ×{f:g} · G={g:g} · {len(mesures_condition)}/{len(GRAINES)} graines"
                    print(message, flush=True)
                    print(message, file=sys.__stdout__, flush=True)
                if all((sujet, *cond) in par_sujet for cond in conditions):
                    complets.append(sujet)

        io.write_table(data/"par_sujet.csv", ["sujet", "facteur_inter", "G", *INDICATEURS],
                       ([s, f, g, *[v[k] for k in INDICATEURS]] for (s, f, g), v in par_sujet.items()))
        ecarts_sujets, synthese = [], []
        for k in INDICATEURS:
            paires = [[par_sujet[s, *c][k] for c in conditions] for s in complets]
            deltas = [b-a for a,b in paires]
            ecarts_sujets.extend([s, k, a, b, d] for s, (a,b), d in zip(complets, paires, deltas))
            sens = 1 if k == "r_liens_fc" else -1
            moyennes = [mean(c) for c in zip(*paires)] + [mean(deltas)] if paires else [None]*3
            ameliores = None if k.startswith("contraste_") else sum(sens*d > 1e-12 for d in deltas)
            synthese.append([k, len(complets), len(sujets), *moyennes, ameliores])
        io.write_table(data/"comparaisons_par_sujet.csv",
                       ["sujet", "metrique", "moyenne_temoin", "moyenne_candidat", "candidat_moins_temoin"], ecarts_sujets)
        io.write_table(data/"synthese_groupe.csv", ["metrique", "n_sujets_complets", "n_sujets_prevus",
                       "moyenne_temoin", "moyenne_candidat", "candidat_moins_temoin", "n_sujets_ameliores"], synthese)
        io.write_json(data/"resume.json", dict(sujets_complets=complets, sujets_prevus=sujets))
        tracer(out, sujets, conditions, par_sujet, complets)
        figures = out/"figures"
        for extension in ("png", "pdf"):
            (figures/f"validation_G_cinq_sujets.{extension}").rename(figures/f"validation_lot_v4.{extension}")
    print(out.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sous = parser.add_subparsers(dest="etape", required=True)
    prep = sous.add_parser("inventorier")
    prep.add_argument("--population-run", default=POPULATION_RUN)
    prep.add_argument("--transfert-run", default=TRANSFERT_RUN)
    prep.add_argument("--par-strate", type=int, default=2)
    calcul = sous.add_parser("valider")
    calcul.add_argument("--inventaire-run", required=True)
    for commande in (prep, calcul):
        commande.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    if args.etape == "inventorier":
        if args.par_strate < 1:
            parser.error("--par-strate doit être au moins égal à 1.")
        inventorier(args)
    else:
        valider(args)


if __name__ == "__main__":
    main()
