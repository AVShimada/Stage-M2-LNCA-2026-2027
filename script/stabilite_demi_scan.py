"""Comparer la stabilité des cibles de dFC au sein d’une visite et entre les visites V4."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

import commun as io
from dynamique import TARGETS, feature_set
from jumeau_ia import CIBLE, entree_historique, lire_csv, manifeste_termine
from jumeau_ia_longitudinal import VISITES, indexer


SOURCE_RUN = "20261204T154458Z"
COMPARAISONS = (
    ("intra_ses1", "Intra-visite 1", "ses1_a", "ses1_b"),
    ("intra_ses2", "Intra-visite 2", "ses2_a", "ses2_b"),
    ("inter_a", "Inter-visites · segment A", "ses1_a", "ses2_a"),
    ("inter_b", "Inter-visites · segment B", "ses1_b", "ses2_b"),
)


def calculer_segments(pair, dispo, pilote, modele, tr, cibles_demandees):
    sujet = pair["sujet"]
    n_attendus = [int(pair[f"n_volumes_ses{i}"]) for i in (1, 2)]
    longueur = min(n_attendus) // 2
    resultats = {c: dict(sujet=sujet, volumes_par_segment=longueur, secondes_par_segment=tr * longueur)
                 for c in cibles_demandees}
    if longueur < 1:
        raise ValueError("Volumes insuffisants pour deux segments.")
    for i, visite in enumerate(VISITES, 1):
        ligne = dispo[sujet, visite]
        cfg = dict(pilote, subject=sujet, session=visite, bold=ligne["chemin_bold"],
                   sc=ligne["chemin_sc_sift2"], labels_sc=modele["sc_model_labels"],
                   sc_weights=modele["sc_model_weights"])
        bold, grille, n, _, _, _ = io.load_inputs(cfg)
        if n != n_attendus[i - 1]:
            raise ValueError(f"{visite} : nombre de volumes différent du run longitudinal.")
        for j, segment in enumerate(("a", "b")):
            portion = slice(j * longueur, (j + 1) * longueur)
            valeurs, _, _, _, recurrences, vitesses, _ = feature_set(bold[portion], grille[portion], tr)
            valeurs = dict(zip(TARGETS, valeurs, strict=True))
            effectifs = {"chi": len(recurrences), "nu": len(vitesses)}
            for cible, ligne in resultats.items():
                ligne[f"valeur_ses{i}_{segment}"] = float(valeurs[cible])
                ligne[f"n_valeurs_ses{i}_{segment}"] = effectifs[cible.split("_")[0]]
    return resultats


def comparer(lignes):
    mesures, ecarts = {}, {}
    for nom, _, gauche, droite in COMPARAISONS:
        x, y = np.array([(r[f"valeur_{gauche}"], r[f"valeur_{droite}"]) for r in lignes]).T
        delta = y - x
        ecarts[nom] = np.abs(delta)
        rho = float(spearmanr(x, y).statistic) if np.ptp(x) and np.ptp(y) else None
        mesures[nom] = dict(rho_spearman=rho, mediane_delta=float(np.median(delta)),
                            mediane_ecart_absolu=float(np.median(ecarts[nom])))

    # Chaque sujet contribue une fois. Les segments de même position sont appariés entre visites.
    intra = (ecarts["intra_ses1"] + ecarts["intra_ses2"]) / 2
    inter = (ecarts["inter_a"] + ecarts["inter_b"]) / 2
    for ligne, i, j in zip(lignes, intra, inter):
        ligne.update(ecart_absolu_intra=float(i), ecart_absolu_inter=float(j),
                     ecart_inter_moins_intra=float(j - i))
    globales = dict(
        mediane_intra=float(np.median(intra)),
        mediane_inter=float(np.median(inter)),
        mediane_inter_moins_intra=float(np.median(inter - intra)),
        n_sujets_inter_superieur_intra=int(np.sum(inter > intra)),
    )
    return intra, inter, mesures, globales


def tracer(out, intra, inter, mesures):
    def dessiner(fig, ax):
        ax.remove()
        fig.set_size_inches(10.5, 4.5)
        gauche, droite = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.05, 1.15]})
        haut = max(float(intra.max()), float(inter.max()), .01) * 1.06
        gauche.plot([0, haut], [0, haut], "--", color="#6B7280", linewidth=1)
        gauche.scatter(intra, inter, color="#0072B2", s=18, alpha=.55, edgecolors="none")
        gauche.set(xlim=(0, haut), ylim=(0, haut), aspect="equal",
                    xlabel="Écart absolu intra-visite", ylabel="Écart absolu inter-visites",
                    title=f"Écarts par sujet (n = {len(intra)})")
        positions = np.arange(len(COMPARAISONS))
        droite.axvline(0, color="#9CA3AF", linewidth=1)
        for i, (nom, _, _, _) in enumerate(COMPARAISONS):
            rho = mesures[nom]["rho_spearman"]
            if rho is not None:
                couleur = "#0072B2" if nom.startswith("intra") else "#D55E00"
                droite.hlines(i, min(rho, 0), max(rho, 0), color=couleur, linewidth=2)
                droite.scatter(rho, i, color=couleur, s=30, zorder=3)
            else:
                droite.text(.03, i, "Indisponible", va="center")
        droite.set_yticks(positions, [label for _, label, _, _ in COMPARAISONS])
        droite.invert_yaxis()
        droite.set(xlim=(-1, 1), xlabel="ρ de Spearman", title="Stabilité du classement")

    io.figure(out, "stabilite_demi_scan", dessiner)


def tracer_classement(out, classement):
    def dessiner(fig, ax):
        ax.remove()
        fig.set_size_inches(11, 6)
        gauche, droite = fig.subplots(1, 2, sharey=True)
        positions = np.arange(len(classement))
        etiquettes = [r["cible"].replace("chi_", "χ ").replace("nu_", "ν ") for r in classement]
        for cote, couleur, label, offset in (("intra", "#0072B2", "Intra-visite", -.13),
                                             ("inter", "#D55E00", "Inter-visites", .13)):
            rho = np.array([r[f"rho_moyen_{cote}"] for r in classement], dtype=float)
            gauche.scatter(rho, positions + offset, color=couleur, s=38, label=label)
            droite.scatter([r[f"mediane_{cote}"] for r in classement], positions + offset,
                            color=couleur, s=38, label=label)
        gauche.set_yticks(positions, etiquettes)
        gauche.invert_yaxis()
        gauche.axvline(0, color="#9CA3AF", linewidth=1)
        gauche.set(xlim=(-1, 1), xlabel="Moyenne des deux ρ de Spearman", title="Stabilité du classement")
        droite.set(xlim=(0, None), xlabel="Médiane des écarts absolus par sujet", title="Écart de valeur")
        for panneau in (gauche, droite):
            panneau.grid(axis="y", alpha=.2)
        droite.legend(loc="best")

    io.figure(out, "stabilite_cibles", dessiner)


def exporter_cibles(out, data, par_cible):
    classement, resultats = [], {}
    for cible, lignes in par_cible.items():
        _, _, mesures, globales = comparer(lignes)
        rhos = {nom: m["rho_spearman"] for nom, m in mesures.items()}
        moyennes = {}
        for cote, noms in (("intra", ("intra_ses1", "intra_ses2")), ("inter", ("inter_a", "inter_b"))):
            a, b = (rhos[nom] for nom in noms)
            moyennes[f"rho_moyen_{cote}"] = None if a is None or b is None else (a + b) / 2
        classement.append(dict(cible=cible, **moyennes, **globales,
                               **{f"rho_{nom}": rho for nom, rho in rhos.items()}))
        resultats[cible] = dict(comparaisons=mesures, ecarts_apparies=globales)

    classement.sort(key=lambda r: (r["rho_moyen_intra"] is not None, r["rho_moyen_intra"]), reverse=True)
    io.write_table(data/"classement_cibles.csv", classement[0].keys(), (r.values() for r in classement))
    io.write_table(data/"demi_scans_cibles.csv", ["cible", *par_cible[CIBLE][0]],
                   ([cible, *r.values()] for cible, lignes in par_cible.items() for r in lignes))
    tracer_classement(out, classement)
    return resultats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default=SOURCE_RUN, help="Run longitudinal terminé.")
    parser.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--toutes-cibles", action="store_true", help="Analyser les dix percentiles de χ et de ν.")
    args = parser.parse_args()
    base = io.stage_dir("12_evaluer_jumeaux")/"ai_twin_nu50/longitudinal"
    source = base/io.token(args.source_run)
    historique = manifeste_termine(source/"manifest.json")
    entrees = {k: entree_historique(historique, k)
               for k in ("disponibilite", "modele", "labels_bold", "labels_sc")}
    entrees.update(run_source=source/"manifest.json", paires=source/"data/paires_nu50.csv",
                   programme=Path(__file__).resolve())
    config = manifeste_termine(entrees["modele"])["configuration"]
    pilote, modele = config["pilote"], config["modele"]
    tr = float(pilote["tr_seconds"])
    if (pilote["version"] != "V4" or pilote["censor_mode"] != "none"
            or tr != float(historique["configuration"]["tr_secondes"])):
        raise ValueError("BOLD V4 non censuré et TR du run longitudinal attendus.")
    paires = lire_csv(entrees["paires"])
    sujets = [r["sujet"] for r in paires]
    if not sujets or len(set(sujets)) != len(sujets):
        raise ValueError("Il faut une ligne par sujet dans paires_nu50.csv.")
    dispo = indexer(lire_csv(entrees["disponibilite"]), "sujet")
    cibles = TARGETS if args.toutes_cibles else [CIBLE]
    etape = "stabilite_cibles" if args.toutes_cibles else "stabilite_demi_scan"
    out = base/etape/io.token(args.run)
    options = dict(version="V4", visites=VISITES, tr_secondes=tr,
                   duree="min(n_volumes_ses1, n_volumes_ses2) // 2",
                   position="deux segments consécutifs à partir du premier volume",
                   inter="A à A et B à B")
    options.update({"cibles": cibles} if args.toutes_cibles else {"cible": CIBLE})
    print(out.resolve(), flush=True)
    with io.record(out, "Stabilité des cibles sur deux segments par visite", options, entrees) as data:
        par_cible, exclusions = {c: [] for c in cibles}, []
        for numero, pair in enumerate(paires, 1):
            if numero % 25 == 0:
                print(f"Demi-scans V4 : sujet {numero}/{len(paires)}", file=sys.__stdout__, flush=True)
            try:
                segments = calculer_segments(pair, dispo, pilote, modele, tr, cibles)
            except (OSError, ValueError, KeyError) as exc:
                exclusions.append((pair["sujet"], str(exc)))
                continue
            for cible, ligne in segments.items():
                par_cible[cible].append(ligne)
        io.write_table(data/"exclusions.csv", ["sujet", "cause"], exclusions)
        lignes = par_cible[CIBLE]
        if not lignes:
            raise ValueError("Aucune paire exploitable. Voir exclusions.csv.")
        resume = dict(
            n_paires_source=len(paires), n_paires_valides=len(lignes), n_paires_ecartees=len(exclusions),
            volumes_par_segment=sorted({r["volumes_par_segment"] for r in lignes}),
        )
        if args.toutes_cibles:
            resume["cibles"] = exporter_cibles(out, data, par_cible)
        else:
            intra, inter, mesures, globales = comparer(lignes)
            champs = [k.replace("n_valeurs_", "n_vitesses_").replace("valeur_", "nu_") for k in lignes[0]]
            io.write_table(data/"demi_scans_nu50.csv", champs, (r.values() for r in lignes))
            tracer(out, intra, inter, mesures)
            resume.update(comparaisons=mesures, ecarts_apparies=globales)
        io.write_json(data/"resume.json", resume)
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
