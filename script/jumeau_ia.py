"""Prédire nu_p50 sur la visite 1 V4, avec validation imbriquée ou comparaison au tMFM."""

import argparse
import csv
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import sys

import numpy as np

import commun as io


VALIDATION_RUN = "20261202T103516872174Z"
CIBLE = "nu_p50"
GRAINE = 42
PLIS = 5
ALPHAS = (0.01, 0.1, 1, 10, 100, 1000, 10000)
ALPHAS_IMBRIQUES = (*ALPHAS, 100000, 1000000)
MOYENNE = "moyenne_entrainement"
MODELES = (("age_seul", slice(0, 1)), ("sc_seule", slice(1, None)), ("age_et_sc", slice(None)))


def lire_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def manifeste_termine(path):
    m = io.read_json(path)
    if m["status"] != "complete":
        raise ValueError(f"Run source incomplet : {path}")
    return m


def entree_historique(manifeste, nom):
    entree = manifeste["inputs"][nom]
    chemin = Path(entree["path"])
    if io.digest(chemin) != entree["sha256"]:
        raise ValueError(f"L’entrée historique a changé : {chemin}")
    return chemin


def lire_ages(path):
    ages = {}
    for row in lire_csv(path):
        if row["session"] != "ses-1":
            continue
        sujet = row["subject"]
        if sujet in ages:
            raise ValueError(f"Âge en double pour {sujet}, ses-1")
        try:
            age = float(row["age"])
        except (TypeError, ValueError):
            age = np.nan
        ages[sujet] = age
    return ages


def lire_simulations(path, config):
    sujets = config["sujets"]
    conditions = [tuple(c) for c in config["conditions"]]
    graines = config["graines"]
    attendues = set(product(sujets, conditions, graines))
    valeurs = {}
    for row in lire_csv(path):
        cle = (row["sujet"], (float(row["facteur_inter"]), float(row["G"])), int(row["graine"]))
        if cle not in attendues or cle in valeurs:
            raise ValueError(f"Simulation inattendue ou en double : {cle}")
        if row["statut"] != "ok":
            raise ValueError(f"Simulation non exploitable : {cle}")
        valeur, erreur = float(row[CIBLE]), float(row["erreur_vitesse_mediane"])
        if not (0 <= valeur <= 2 and 0 <= erreur <= 2):
            raise ValueError(f"Cible ou erreur invalide : {cle}")
        valeurs[cle] = (valeur, erreur)
    if set(valeurs) != attendues or not attendues:
        raise ValueError("Il manque des simulations pour le lot de validation.")
    noms = [f"tMFM_SCx{f:g}_G{g:g}" for f, g in conditions]
    valeurs = np.array([[[valeurs[s, c, seed] for seed in graines] for c in conditions] for s in sujets])
    return noms, valeurs


def schema_sc(pilote):
    noms = io.labels(io.source(pilote, "labels_bold"))
    parties = [nom.split("_", 3) for nom in noms]
    if any(len(p) != 4 or p[0] != "7Networks" or p[1] not in ("LH", "RH") for p in parties):
        raise ValueError("Labels Schaefer 7 réseaux avec hémisphères LH/RH attendus.")
    hemispheres = [p[1] for p in parties]
    inter = np.not_equal.outer(hemispheres, hemispheres)[io.EDGE]
    if not inter.any() or inter.all():
        raise ValueError("Les labels doivent identifier les deux hémisphères.")
    champs = [*(f"force_{nom}" for nom in noms), "sc_moyenne_inter", "sc_moyenne_intra"]
    return champs, inter


def caracteriser_sc(sc, inter):
    sc = np.log1p(sc)
    poids = sc[io.EDGE]
    return [*sc.sum(axis=1), poids[inter].mean(), poids[~inter].mean()]


def extraire_cohorte(data, inventaire, ages, pilote, modele, tr, reserve):
    from dynamique import TARGETS, feature_set

    champs_sc, inter = schema_sc(pilote)
    champs = ["age", *champs_sc]
    candidats = [r for r in lire_csv(inventaire)
                 if r["session"] == "ses-1" and r["bold"] == r["sc_sift2"] == "1"]
    ids = [r["sujet"] for r in candidats]
    if len(set(ids)) != len(ids) or set(reserve) - set(ids):
        raise ValueError("Inventaire avec doublons ou lot réservé absent en visite 1.")

    retenus, caracteristiques, cibles, volumes, exclusions = [], [], [], [], []
    for i, row in enumerate(candidats, 1):
        if i % 50 == 0:
            print(f"Inventaire : sujet {i}/{len(candidats)}", file=sys.__stdout__, flush=True)
        sujet = row["sujet"]
        age = ages.get(sujet, np.nan)
        if not np.isfinite(age) or age <= 0:
            exclusions.append((sujet, "âge indisponible"))
            continue
        cfg = dict(pilote, subject=sujet, bold=row["chemin_bold"], sc=row["chemin_sc_sift2"],
                   labels_sc=modele["sc_model_labels"], sc_weights=modele["sc_model_weights"])
        try:
            bold, grille, n, sc, _, _ = io.load_inputs(cfg)
            if np.any(sc < 0) or not sc.any():
                raise ValueError("SC SIFT2 attendue non nulle et non négative")
            cible = float(feature_set(bold, grille, tr)[0][TARGETS.index(CIBLE)])
        except (OSError, ValueError) as exc:
            exclusions.append((sujet, str(exc)))
            continue
        caracteristiques.append([age, *caracteriser_sc(sc, inter)])
        cibles.append(cible)
        volumes.append(n)
        retenus.append(sujet)

    io.write_table(data/"exclusions.csv", ["sujet", "cause"], exclusions)
    io.write_table(
        data/"cohorte_nu50.csv", ["sujet", "groupe", "n_volumes", CIBLE, *champs],
        ((s, "test" if s in reserve else "entrainement", n, y, *x)
         for s, n, y, x in zip(retenus, volumes, cibles, caracteristiques)),
    )
    manquants = set(reserve) - set(retenus)
    if manquants:
        raise ValueError(f"Sujets réservés indisponibles : {', '.join(sorted(manquants))}. Voir exclusions.csv.")
    indices = {s: i for i, s in enumerate(retenus)}
    return (np.asarray(caracteristiques), np.asarray(cibles),
            np.asarray([i for i, s in enumerate(retenus) if s not in reserve], dtype=int),
            np.asarray([indices[s] for s in reserve]), len(exclusions))


def predire_ridge(x, y, a_predire, alpha):
    centre, ecart = x.mean(axis=0), x.std(axis=0)
    ecart = np.where(ecart == 0, 1., ecart)
    z = (x - centre) / ecart
    moyenne = y.mean()
    coefficients = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - moyenne))
    return moyenne + ((a_predire - centre) / ecart) @ coefficients


def partitions_cv(indices):
    if len(indices) < PLIS:
        raise ValueError(f"Au moins {PLIS} sujets d’entraînement sont nécessaires.")
    plis = np.array_split(np.random.default_rng(GRAINE).permutation(indices), PLIS)
    return [(indices[~np.isin(indices, validation)], validation) for validation in plis]


def comparer_ia(x, y, train, test, grille=ALPHAS, modeles=MODELES):
    partitions = partitions_cv(train)
    predictions = {MOYENNE: np.full(len(test), y[train].mean())}
    alphas = {}
    for nom, colonnes in modeles:
        features = x[:, colonnes]
        erreurs = {}
        for alpha in grille:
            erreurs[alpha] = sum(
                np.sum((y[val] - predire_ridge(features[fit], y[fit], features[val], alpha)) ** 2)
                for fit, val in partitions
            )
        alpha = min(erreurs, key=erreurs.get)
        alphas[nom] = alpha
        predictions[nom] = predire_ridge(features[train], y[train], features[test], alpha)
    return predictions, alphas


def lire_cohorte_ia(path):
    lignes = lire_csv(path)
    if not lignes:
        raise ValueError("Table de cohorte vide.")
    forces = sorted(c for c in lignes[0] if c.startswith("force_"))
    champs = ["age", *forces, "sc_moyenne_inter", "sc_moyenne_intra"]
    if len(forces) != 100 or not {*champs, CIBLE, "sujet", "groupe"} <= lignes[0].keys():
        raise ValueError("Table attendue : cohorte_nu50.csv avec les 100 forces régionales.")
    ids = [r["sujet"] for r in lignes]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Il faut une ligne par sujet, y compris dans le lot réservé.")
    if {r["groupe"] for r in lignes} - {"test", "entrainement"}:
        raise ValueError("Groupe inconnu dans la table de cohorte.")
    train = sorted((r for r in lignes if r["groupe"] == "entrainement"), key=lambda r: r["sujet"])
    if len(train) - (len(train) + PLIS - 1) // PLIS < PLIS:
        raise ValueError("Effectif insuffisant pour les validations externe et interne.")
    x = np.array([[float(r[c]) for c in champs] for r in train])
    y = np.array([float(r[CIBLE]) for r in train])
    if not np.isfinite(x).all() or not np.all((0 <= y) & (y <= 2)):
        raise ValueError("Âge, SC ou nu_p50 invalide dans la cohorte d’entraînement.")
    return [r["sujet"] for r in train], x, y, len(lignes) - len(train)


def scores_ia(observe, predictions, reference=MOYENNE):
    mse_reference = np.mean((observe - predictions[reference])**2)
    scores = {}
    for nom, estime in predictions.items():
        erreur = observe - estime
        mse = np.mean(erreur**2)
        scores[nom] = dict(mae=float(np.abs(erreur).mean()), rmse=float(np.sqrt(mse)),
                           gain_mse_pct=float(100 * (1 - mse / mse_reference)) if mse_reference else None)
    return scores


def valider_imbriquee(cohorte, run):
    cohorte = cohorte.resolve(strict=True)
    sujets, x, y, n_reserves = lire_cohorte_ia(cohorte)
    out = io.stage_dir("12_evaluer_jumeaux")/"ai_twin_nu50/validation_imbriquee"/io.token(run)
    options = dict(cible=CIBLE, plis_externes=PLIS, plis_internes=PLIS,
                   graine=GRAINE, alphas=ALPHAS_IMBRIQUES, critere_interne="MSE")
    entrees = dict(cohorte=cohorte, programme=Path(__file__).resolve())
    with io.record(out, "Validation imbriquée de la prédiction de nu_p50", options, entrees) as data:
        oof = {nom: np.full(len(y), np.nan) for nom in (MOYENNE, *(n for n, _ in MODELES))}
        affectations = np.zeros(len(y), dtype=int)
        details = []
        for numero, (train, test) in enumerate(partitions_cv(np.arange(len(y))), start=1):
            predictions, alphas = comparer_ia(x, y, train, test, grille=ALPHAS_IMBRIQUES)
            for nom, valeurs in predictions.items():
                oof[nom][test] = valeurs
            affectations[test] = numero
            details.append(dict(pli=numero, n_train=len(train), n_test=len(test),
                                alpha_ridge=alphas, scores=scores_ia(y[test], predictions)))

        io.write_table(
            data/"predictions_hors_pli.csv", ["sujet", "pli", CIBLE, *(f"predit_{m}" for m in oof)],
            zip(sujets, affectations, y, *oof.values()),
        )
        io.write_json(data/"resume.json", dict(n_sujets=len(sujets), n_reserves=n_reserves,
                                             scores_hors_pli=scores_ia(y, oof), plis=details))
    print(out.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-run", default=VALIDATION_RUN, help="Run terminé de validation_lot_v4")
    parser.add_argument("--cohorte", type=Path, help="Table cohorte_nu50.csv pour la validation imbriquée")
    parser.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()

    if args.cohorte is not None:
        valider_imbriquee(args.cohorte, args.run)
        return

    base = io.stage_dir("12_evaluer_jumeaux")
    validation = base/"validation_lot_v4"/io.token(args.validation_run)
    manifeste = manifeste_termine(validation/"manifest.json")
    config = manifeste["configuration"]
    inv_path = entree_historique(manifeste, "inventaire")
    inventaire = manifeste_termine(inv_path)
    historique_path = entree_historique(manifeste, "manifeste_modele")
    historique = manifeste_termine(historique_path)["configuration"]
    pilote, modele = historique["pilote"], historique["modele"]
    tr = float(pilote["tr_seconds"])
    sujets = config["sujets"]
    if (pilote["version"] != "V4" or pilote["session"] != "ses-1" or pilote["censor_mode"] != "none"
            or tr != float(inventaire["configuration"]["tr_secondes"])
            or sujets != inventaire["configuration"]["lot"] or len(set(sujets)) != len(sujets)):
        raise ValueError("La validation doit utiliser le lot V4 de visite 1 avec le TR historique.")

    simulations = validation/"data/simulations.csv"
    noms_tmfm, sim = lire_simulations(simulations, config)
    disponibilite = inv_path.parent/"data/disponibilite.csv"
    demographie = entree_historique(inventaire, "demographie")
    entrees = dict(validation=validation/"manifest.json", inventaire=inv_path, simulations=simulations,
                   modele=historique_path, disponibilite=disponibilite, demographie=demographie,
                   programme=Path(__file__).resolve(), labels_bold=io.source(pilote, "labels_bold"),
                   labels_sc=io.source(dict(pilote, labels_sc=modele["sc_model_labels"]), "labels_sc"))
    out = base/"ai_twin_nu50"/io.token(args.run)
    options = dict(cible=CIBLE, session="ses-1", version="V4", tr_secondes=tr, sujets_test=sujets,
                   ordre_regions=config["ordre_regions"], graine=GRAINE, plis=PLIS, alphas=ALPHAS,
                   graines_tmfm=config["graines"], conditions_tmfm=config["conditions"])
    print(out.resolve(), flush=True)
    with io.record(out, "Prédiction de nu_p50 et comparaison au tMFM", options, entrees) as data:
        x, y, train, test, exclus = extraire_cohorte(
            data, disponibilite, lire_ages(demographie), pilote, modele, tr, sujets,
        )
        observe = y[test]
        if not np.allclose(np.abs(sim[..., 0] - observe[:, None, None]), sim[..., 1], rtol=1e-6, atol=1e-8):
            raise ValueError("Le nu_p50 empirique recalculé diffère du run tMFM.")
        predictions, alphas = comparer_ia(x, y, train, test)
        predictions.update(zip(noms_tmfm, sim[..., 0].mean(axis=2).T))

        scores, lignes = {}, []
        for nom, estime in predictions.items():
            residual = observe - estime
            scores[nom] = dict(mae=float(np.abs(residual).mean()), rmse=float(np.sqrt(np.mean(residual**2))))
            lignes.extend((s, nom, a, b, d) for s, a, b, d in zip(sujets, observe, estime, residual))
        io.write_table(data/"comparaison_nu50.csv", ["sujet", "modele", "observe", "predit", "observe_moins_predit"],
                       lignes)
        io.write_json(data/"resume.json", dict(n_entrainement=len(train), n_test=len(test), n_exclus=exclus,
                                             alpha_ridge=alphas, scores_test=scores))
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
