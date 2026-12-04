"""Mesurer la stabilité de nu_p50 en V4 et prédire sa valeur à la visite 2."""

import argparse
from collections import Counter
from datetime import date, datetime, timezone
import sys

import numpy as np
from scipy.stats import spearmanr

import commun as io
from dynamique import TARGETS, feature_set
from jumeau_ia import (
    ALPHAS_IMBRIQUES, CIBLE, GRAINE, MOYENNE, PLIS, caracteriser_sc, comparer_ia,
    entree_historique, lire_csv, manifeste_termine, partitions_cv, schema_sc, scores_ia,
)


SOURCE_RUN = "20261204T153312Z"
VISITES = ("ses-1", "ses-2")
PERSISTANCE = "persistance"
MODELES = (
    ("nu1_seul", slice(0, 1)),
    ("nu1_age_delai", slice(0, 3)),
    ("nu1_age_delai_sc", slice(None)),
)


def indexer(lignes, champ_sujet):
    resultat = {}
    for r in lignes:
        cle = (r[champ_sujet], r["session"])
        if cle in resultat:
            raise ValueError(f"Sujet et visite en double : {cle}")
        resultat[cle] = r
    return resultat


def age_visite(row):
    try:
        age = float(row.get("age", ""))
    except (TypeError, ValueError):
        return None
    return age if np.isfinite(age) and age > 0 else None


def delai_visites(demo1, demo2, age1, age2):
    d1, d2 = (r.get("date_scan") for r in (demo1, demo2))
    if d1 and d2:
        try:
            jours = (date.fromisoformat(d2) - date.fromisoformat(d1)).days
        except ValueError:
            return None, "dates_invalides"
        return (jours / 365.25, "dates_scan") if jours > 0 else (None, "ordre_dates_invalide")
    if age1 is not None and age2 is not None and age2 > age1:
        return age2 - age1, "difference_ages"
    return None, "indisponible"


def collecter_paires(dispo, demographie, pilote, modele, data):
    disponibles = {cle for cle, ligne in dispo.items() if ligne["bold"] == ligne["sc_sift2"] == "1"}
    candidats = sorted(s for s, v in disponibles if v == "ses-1" and (s, "ses-2") in disponibles)
    _, inter = schema_sc(pilote)
    tr = float(pilote["tr_seconds"])
    cible = TARGETS.index(CIBLE)
    paires, features, exclus = [], {}, []
    for i, sujet in enumerate(candidats, 1):
        if i % 25 == 0:
            print(f"Paires V4 : sujet {i}/{len(candidats)}", file=sys.__stdout__, flush=True)
        mesures = []
        for visite in VISITES:
            ligne = dispo[sujet, visite]
            cfg = dict(pilote, subject=sujet, session=visite, bold=ligne["chemin_bold"],
                       sc=ligne["chemin_sc_sift2"], labels_sc=modele["sc_model_labels"],
                       sc_weights=modele["sc_model_weights"])
            try:
                bold, grille, n, sc, _, _ = io.load_inputs(cfg)
                if np.any(sc < 0) or not sc.any():
                    raise ValueError("SC SIFT2 attendue non nulle et non négative")
                nu = float(feature_set(bold, grille, tr)[0][cible])
            except (OSError, ValueError) as exc:
                exclus.append((sujet, visite, str(exc)))
                break
            mesures.append((nu, n, sc))
        if len(mesures) != len(VISITES):
            continue
        (nu1, n1, sc1), (nu2, n2, _) = mesures
        demo1, demo2 = (demographie.get((sujet, v), {}) for v in VISITES)
        age1, age2 = age_visite(demo1), age_visite(demo2)
        delai, source = delai_visites(demo1, demo2, age1, age2)
        paires.append(dict(sujet=sujet, nu_p50_ses1=nu1, nu_p50_ses2=nu2, delta_nu_p50=nu2 - nu1,
                           n_volumes_ses1=n1, n_volumes_ses2=n2, age_ses1=age1, age_ses2=age2,
                           delai_annees=delai, source_delai=source))
        if age1 is not None and delai is not None:
            features[sujet] = [nu1, age1, delai, *caracteriser_sc(sc1, inter)]

    io.write_table(data/"exclusions.csv", ["sujet", "session", "cause"], exclus)
    if not paires:
        raise ValueError("Aucune paire V4 exploitable. Voir exclusions.csv.")
    io.write_table(data/"paires_nu50.csv", paires[0].keys(), (r.values() for r in paires))
    return paires, features, len(candidats)


def stabilite(out, paires):
    nu1, nu2 = np.array([(r["nu_p50_ses1"], r["nu_p50_ses2"]) for r in paires]).T
    delta = nu2 - nu1
    delais = np.array([r["delai_annees"] for r in paires], dtype=float)
    connus = np.isfinite(delais)
    rho = float(spearmanr(nu1, nu2).statistic) if np.ptp(nu1) and np.ptp(nu2) else None

    def tracer(fig, ax):
        ax.remove()
        fig.set_size_inches(10, 4.5)
        gauche, droite = fig.subplots(1, 2)
        lo = min(nu1.min(), nu2.min()) - 0.02
        hi = max(nu1.max(), nu2.max()) + 0.02
        gauche.plot([lo, hi], [lo, hi], "--", color="#6B7280", linewidth=1)
        gauche.scatter(nu1, nu2, color="#0072B2", s=18, alpha=.55, edgecolors="none")
        gauche.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal",
                   xlabel="ν₅₀ à la visite 1", ylabel="ν₅₀ à la visite 2", title=f"Paires V4 (n = {len(nu1)})")
        droite.axhline(0, linestyle="--", linewidth=1, color="#6B7280")
        droite.scatter(delais[connus], delta[connus], color="#0072B2", s=18, alpha=.55, edgecolors="none")
        droite.set(xlabel="Délai entre visites (années)", ylabel="ν₅₀ visite 2 − ν₅₀ visite 1",
                   title=f"Variation par délai (n = {connus.sum()})")
        if not connus.any():
            droite.text(.5, .5, "Délai indisponible", transform=droite.transAxes, ha="center")

    io.figure(out, "stabilite_nu50", tracer)
    return dict(rho_spearman=rho, mediane_delta=float(np.median(delta)),
                mediane_ecart_absolu=float(np.median(np.abs(delta))),
                mediane_delai_annees=float(np.median(delais[connus])) if connus.any() else None,
                sources_delai=dict(Counter(r["source_delai"] for r in paires)))


def valider(data, paires, features):
    utilisables = [r for r in paires if r["sujet"] in features]
    n = len(utilisables)
    if n - (n + PLIS - 1) // PLIS < PLIS:
        return dict(statut="effectif_insuffisant", n_sujets=n)
    sujets = [r["sujet"] for r in utilisables]
    x = np.array([features[s] for s in sujets])
    y = np.array([r["nu_p50_ses2"] for r in utilisables])
    oof = {PERSISTANCE: x[:, 0], MOYENNE: np.empty(n)}
    oof.update({nom: np.empty(n) for nom, _ in MODELES})
    affectations, details = np.zeros(n, dtype=int), []
    for numero, (train, test) in enumerate(partitions_cv(np.arange(n)), 1):
        predictions, alphas = comparer_ia(x, y, train, test, grille=ALPHAS_IMBRIQUES, modeles=MODELES)
        for nom, valeurs in predictions.items():
            oof[nom][test] = valeurs
        affectations[test] = numero
        predictions[PERSISTANCE] = x[test, 0]
        details.append(dict(pli=numero, n_train=len(train), n_test=len(test), alpha_ridge=alphas,
                            scores=scores_ia(y[test], predictions, reference=PERSISTANCE)))
    io.write_table(data/"predictions_hors_pli.csv",
                   ["sujet", "pli", "nu_p50_ses2", *(f"predit_{m}" for m in oof)],
                   zip(sujets, affectations, y, *oof.values()))
    return dict(statut="complete", n_sujets=n, reference=PERSISTANCE,
                scores_hors_pli=scores_ia(y, oof, reference=PERSISTANCE), plis=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default=SOURCE_RUN, help="Run terminé d’AI Twin à la visite 1.")
    parser.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    base = io.stage_dir("12_evaluer_jumeaux")/"ai_twin_nu50"
    source = base/io.token(args.source_run)/"manifest.json"
    historique = manifeste_termine(source)
    entrees = {k: entree_historique(historique, k)
               for k in ("inventaire", "disponibilite", "demographie", "modele", "labels_bold", "labels_sc")}
    inventaire = manifeste_termine(entrees["inventaire"])["configuration"]
    config = manifeste_termine(entrees["modele"])["configuration"]
    pilote, modele = config["pilote"], config["modele"]
    tr = float(pilote["tr_seconds"])
    if (pilote["version"] != "V4" or pilote["session"] != "ses-1" or pilote["censor_mode"] != "none"
            or tr != float(inventaire["tr_secondes"])):
        raise ValueError("La comparaison doit utiliser le BOLD V4 non censuré et le TR de l’inventaire.")
    out = base/"longitudinal"/io.token(args.run)
    entrees.update(run_source=source, programme=io.ROOT/"script/jumeau_ia_longitudinal.py")
    options = dict(cible=CIBLE, version="V4", visites=VISITES, tr_secondes=tr,
                   ordre_regions=inventaire["ordre_regions"], graine=GRAINE, plis_externes=PLIS,
                   plis_internes=PLIS, alphas=ALPHAS_IMBRIQUES, delai="dates_scan, sinon difference_ages")
    with io.record(out, "Stabilité longitudinale et prédiction de nu_p50", options, entrees) as data:
        dispo = indexer(lire_csv(entrees["disponibilite"]), "sujet")
        demographie = indexer(lire_csv(entrees["demographie"]), "subject")
        paires, features, n_inventaire = collecter_paires(dispo, demographie, pilote, modele, data)
        resultat = dict(n_paires_inventaire=n_inventaire, n_paires_valides=len(paires),
                        n_paires_ecartees=n_inventaire - len(paires), stabilite=stabilite(out, paires),
                        prediction=valider(data, paires, features))
        io.write_json(data/"resume.json", resultat)
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
