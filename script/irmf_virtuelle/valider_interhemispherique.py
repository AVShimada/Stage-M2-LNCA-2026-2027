"""Comparer les facteurs interhémisphériques 1, 2 et 3 sur les cinq sujets V4."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from balayer_interhemispherique import METRIQUES, masque_interhemispherique, ponderer, resumer
from confirmer_hrf import lire_table, verifier_entrees
from pilote import contraste, mesures, solver_archive
from dynamique import TARGETS, fc, feature_set
import commun as io


VALIDATION = "20261126T105236589681Z"
FC_RESEAUX = "20261127T084554843167Z"
FACTEURS = (1.0, 2.0, 3.0)
RESEAUX = ("Vis", "SomMot")
ENTREES_SUJET = ("bold", "sc", "labels_bold", "labels_sc", "sc_model", "sc_model_labels")
COLONNES_SYNTHESE = (
    "facteur_inter", "metrique", "moyenne_temoin", "moyenne_facteur", "delta_moyen",
)


def ajouter_erreurs(v, emp):
    for metrique in ("contraste_vis", "contraste_sommot"):
        v[f"erreur_{metrique}"] = abs(v[metrique] - emp[metrique])
    v["erreur_vitesse_mediane"] = abs(v["nu_p50"] - emp["nu_p50"])
    return v


def temoins_archives(chemin, historiques, labels, graines, liens, cibles, emp):
    with np.load(chemin, allow_pickle=False) as archive:
        if (archive["labels"].tolist() != labels or archive["seeds"].tolist() != graines
                or not np.array_equal(archive["roi_i"], io.EDGE[0])
                or not np.array_equal(archive["roi_j"], io.EDGE[1])):
            raise ValueError(f"Ordre des régions, des liens ou des graines incompatible : {chemin}")
        np.testing.assert_allclose(archive["empirical"], liens, rtol=1e-6, atol=1e-8, err_msg=str(chemin))
        serie = archive["tmfm"]
    if serie.shape != (len(graines), len(liens)) or not np.isfinite(serie).all():
        raise ValueError(f"FC tMFM archivée incomplète : {chemin}")

    temoins = {}
    for graine, aretes in zip(graines, serie):
        ligne = historiques[graine]
        q = np.array([float(ligne[k]) for k in TARGETS])
        verifiees = (
            np.sqrt(np.mean((aretes - liens)**2)), np.corrcoef(aretes, liens)[0, 1],
            np.median(aretes), np.linalg.norm(q - cibles),
        )
        historique = [float(ligne[k]) for k in ("rmse_fc", "r_liens_fc", "fc_mediane", "erreur_10_cibles")]
        np.testing.assert_allclose(verifiees, historique, rtol=1e-6, atol=1e-8,
                                   err_msg=f"{chemin.name}, graine {graine}")
        v = dict(rmse_fc=historique[0], r_liens_fc=historique[1], erreur_10_cibles=historique[3],
                 contraste_vis=contraste(aretes, labels, "Vis"),
                 contraste_sommot=contraste(aretes, labels, "SomMot"), **dict(zip(TARGETS, q)))
        temoins[1.0, graine] = ajouter_erreurs(v, emp)
    return temoins


def resumer_groupe(tables, complets):
    lignes = []
    for i, (f, k, *_) in enumerate(next(iter(tables.values()))):
        groupes = [tables[sujet][i] for sujet in complets]
        temoin, facteur, delta = [mean(row[j] for row in groupes) if groupes else None for j in (4, 5, 6)]
        sens = 1 if k == "r_liens_fc" else -1
        ameliore = None if k.startswith("contraste_") else sum(sens * row[6] > 1e-12 for row in groupes)
        lignes.append([f, k, temoin, facteur, delta, len(groupes), len(tables), ameliore])
    return lignes


def tracer(out, sujets, tables, groupe, empiriques, complets):
    panneaux = (
        ("contraste_vis", "Visuel · FC inter − intra (r)"),
        ("contraste_sommot", "Somatomoteur · FC inter − intra (r)"),
        ("rmse_fc", "RMSE des liens FC (r) ↓"),
        ("erreur_10_cibles", "Erreur sur les dix cibles dynamiques ↓"),
    )
    courbes = {s: {(f, k): b if n == attendu else np.nan for f, k, n, attendu, _, b, _, _ in tables[s]}
               for s in sujets}
    moyenne = {(f, k): b if b is not None else np.nan for f, k, _, b, *_ in groupe}

    def draw(fig, ax):
        ax.remove()
        fig.set_size_inches(10.2, 6.7)
        for panel, (k, titre) in zip(fig.subplots(2, 2).flat, panneaux):
            for sujet in sujets:
                panel.plot(FACTEURS, [courbes[sujet][f, k] for f in FACTEURS], "o-", label=sujet, alpha=0.65)
            if complets:
                panel.plot(FACTEURS, [moyenne[f, k] for f in FACTEURS], "o-", color="black", linewidth=2.3,
                           label=f"Moyenne ({len(complets)} sujets)")
                if k.startswith("contraste_"):
                    valeur = mean(empiriques[s][k] for s in complets)
                    panel.axhline(valeur, color="0.35", linestyle="--", label="Empirique V4 moyen")
            panel.set(title=titre, xlabel="Facteur structurel interhémisphérique", xticks=FACTEURS)
            panel.grid(axis="y", alpha=0.25)
            if k in ("contraste_vis", "contraste_sommot"):
                panel.legend(fontsize=7, ncol=2)
        fig.suptitle("tMFM V4 · visite 1 · moyennes sur les graines par sujet")

    io.figure(out, "validation_interhemispherique", draw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-run", default=VALIDATION)
    parser.add_argument("--fc-run", default=FC_RESEAUX)
    parser.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()

    base = io.stage_dir("12_evaluer_jumeaux")
    val = base / "validation_cinq_sujets" / io.token(args.validation_run)
    fc_src = base / "fc_par_reseau" / io.token(args.fc_run)
    fichiers = dict(validation=val/"manifest.json", selection=val/"data/selection.csv",
                    simulations=val/"data/simulations.csv", fc_reseaux=fc_src/"manifest.json")
    validation, fc_reseaux = [io.read_json(fichiers[k]) for k in ("validation", "fc_reseaux")]
    reglages = validation["configuration"]
    sujets, graines = reglages["sujets"], reglages["graines"]
    if (any(m["status"] != "complete" for m in (validation, fc_reseaux))
            or fc_reseaux["configuration"]["source_run"] != val.name
            or any(fc_reseaux["configuration"][k] != reglages[k]
                   for k in ("sujets", "graines", "reference", "amplitude", "tau_s"))):
        raise ValueError("Les archives de FC doivent provenir de la validation demandée.")
    if not sujets or not graines or len(set(sujets)) != len(sujets) or len(set(graines)) != len(graines):
        raise ValueError("Le manifeste doit fournir des sujets et des graines distincts.")

    fichiers.update({k: Path(validation["inputs"][k]["path"]) for k in ("balayage", "solveur")})
    verifier_entrees({k: fichiers[k] for k in ("balayage", "solveur")}, validation)
    verifier_entrees({k: fichiers[k] for k in ("validation", "selection", "simulations", "balayage", "solveur")},
                     fc_reseaux)
    ici = Path(__file__).resolve().parent
    dynamique = io.digest(ici.parent/"dynamique.py")
    if any(dynamique != m["code_sha256"]["dynamique.py"] for m in (validation, fc_reseaux)):
        raise ValueError("Le code de calcul des cibles diffère des analyses archivées.")
    balade = io.read_json(fichiers["balayage"])
    design = balade["configuration"]
    pilote, base_modele = design["pilote"], design["modele"]
    if (balade["status"] != "complete" or (pilote["session"], pilote["version"], pilote["censor_mode"])
            != ("ses-1", "V4", "none") or pilote["tr_seconds"] != reglages["tr_s"]):
        raise ValueError("Le balayage source doit utiliser les volumes V4 consécutifs de la visite 1.")
    solveur = solver_archive(fichiers["solveur"].resolve(strict=True), balade)
    selection = lire_table(fichiers["selection"])
    if [r["sujet"] for r in selection] != sujets:
        raise ValueError("Les sujets de la table de sélection diffèrent du manifeste.")
    historiques = [r for r in lire_table(fichiers["simulations"]) if r["modele"] == "tmfm"]
    historique = {(r["sujet"], int(r["graine"])): r for r in historiques}
    if len(historique) != len(historiques) or set(historique) != {(s, g) for s in sujets for g in graines}:
        raise ValueError("Les témoins tMFM doivent couvrir chaque paire sujet–graine.")

    prets = {}
    tr, tau = reglages["tr_s"], reglages["tau_s"]
    params = dict(reglages["reference"], theta=1/tau, sigma_ou=reglages["amplitude"] * np.sqrt(2/tau))
    for ligne in selection:
        sujet = io.token(ligne["sujet"])
        prefixe = sujet + "_"
        entrees = {k: Path(validation["inputs"][prefixe+k]["path"]) for k in ENTREES_SUJET}
        sources = {prefixe+k: v for k, v in entrees.items()}
        verifier_entrees(sources, validation)
        verifier_entrees({k: v for k, v in sources.items() if k in fc_reseaux["inputs"]}, fc_reseaux)
        arc_fc = fc_src/"data"/f"fc_{sujet}.npz"
        fichiers.update(sources, **{prefixe+"fc_archivee": arc_fc})
        cfg = dict(pilote, subject=sujet, sc_weights=base_modele["sc_model_weights"],
                   **{k: str(entrees[k]) for k in ("bold", "sc", "labels_bold", "labels_sc")})
        model = dict(base_modele, sc_model=str(entrees["sc_model"]), sc_model_labels=str(entrees["sc_model_labels"]))
        x, grid, n, _, labels, _ = io.load_inputs(cfg)
        if n != int(ligne["n_volumes"]):
            raise ValueError(f"Nombre de volumes différent de la validation : {sujet}")
        sc, _ = solveur.setup(cfg, model, labels)
        inter = masque_interhemispherique(labels)
        liens = fc(x)[io.EDGE]
        q = feature_set(x, grid, tr)[0]
        contrastes = tuple(contraste(liens, labels, r) for r in RESEAUX)
        emp = dict(contraste_vis=contrastes[0], contraste_sommot=contrastes[1], **dict(zip(TARGETS, q)))
        anciens = temoins_archives(arc_fc, {g: historique[sujet, g] for g in graines}, labels, graines, liens, q, emp)
        prets[sujet] = (cfg, model, n, grid, labels, sc, inter, liens, q, contrastes, emp, anciens)

    out = base / "validation_interhemispherique" / io.token(args.run)
    config = dict(sujets=sujets, graines=graines, facteurs_inter=FACTEURS, parametres=params,
                  observation="butterworth", temoin="FC et cibles des mêmes graines archivées",
                  agregation="paires par graine, puis poids égal aux sujets complets pour les trois facteurs",
                  interventions="Sur la SC injectée. Sommes des lignes préservées.",
                  ordre_regions=reglages["ordre_regions"])
    fichiers.update(programme=Path(__file__).resolve(), ponderation=ici/"balayer_interhemispherique.py",
                    mesures=ici/"pilote.py", lecteur=ici/"confirmer_hrf.py")
    print(out.resolve(), flush=True)

    par_sujet, empiriques, complets, sc_stats = {}, {}, [], []
    with io.record(out, "Validation de la pondération interhémisphérique sur cinq sujets", config, fichiers) as data:
        with (data/"simulations.csv").open("x", encoding="utf-8", newline="") as stream:
            champs = (*METRIQUES, *TARGETS)
            writer = csv.DictWriter(stream, ["sujet", "facteur_inter", "graine", "statut", "provenance",
                                             "detail", *champs])
            writer.writeheader()
            for sujet, (cfg, model, n, grid, labels, sc, inter, liens, q, contrasts, emp, obs) in prets.items():
                empiriques[sujet] = emp
                totaux = sc.sum(axis=1)
                for f in FACTEURS:
                    c = ponderer(sc, inter, f)
                    r = (c * inter).sum(axis=1)
                    frac = np.divide(r, totaux, out=np.zeros_like(r), where=totaux > 0)
                    sc_stats.append([sujet, f, np.max(np.abs(c.sum(axis=1) - totaux)), np.median(frac)])
                    n_ok = 0
                    for g in graines:
                        info = dict(sujet=sujet, facteur_inter=f, graine=g,
                                    provenance="archive" if f == 1 else "rejeu")
                        try:
                            if f == 1:
                                v = obs[f, g]
                            else:
                                signal = solveur.simulate(c, cfg, model, params, n, g)[grid]
                                v = ajouter_erreurs(mesures(signal, grid, tr, labels, liens, q, contrasts), emp)
                            scores = {k: v[k] for k in champs}
                            if not np.isfinite(np.array(list(scores.values()), dtype=float)).all():
                                raise ValueError("Mesure non finie")
                        except ValueError as exc:
                            if f == 1 or not str(exc).startswith(("Intégration instable", "Corrélation indéfinie",
                                                                   "Mesure non finie")):
                                raise
                            writer.writerow(dict(info, statut="inexploitable", detail=str(exc)))
                        else:
                            obs[f, g] = v
                            writer.writerow(dict(info, statut="ok", **scores))
                            n_ok += 1
                        stream.flush()
                    message = f"{sujet} · facteur {f:g} · {n_ok}/{len(graines)} graines exploitables"
                    print(message, flush=True)
                    print(message, file=sys.__stdout__, flush=True)
                par_sujet[sujet] = resumer(obs, FACTEURS, graines)
                if len(obs) == len(FACTEURS) * len(graines):
                    complets.append(sujet)

        groupe = resumer_groupe(par_sujet, complets)
        cle = ("contraste_vis", "contraste_sommot", *TARGETS)
        io.write_table(data/"reference_empirique.csv", ["sujet", *cle],
                       ([s, *[emp[k] for k in cle]] for s, emp in empiriques.items()))
        io.write_table(data/"par_sujet.csv", ["sujet", *COLONNES_SYNTHESE[:2], "n_paires", "n_attendu",
                       *COLONNES_SYNTHESE[2:], "n_graines_ameliorees"],
                       ([s, *ligne] for s, lignes in par_sujet.items() for ligne in lignes))
        io.write_table(data/"synthese_groupe.csv", [*COLONNES_SYNTHESE, "n_sujets_complets", "n_sujets_prevus",
                       "n_sujets_ameliores"], groupe)
        io.write_table(data/"verification_sc.csv",
                       ["sujet", "facteur_inter", "ecart_max_somme_ligne", "fraction_inter_mediane"], sc_stats)
        io.write_json(data/"sujets_complets.json", dict(sujets_complets=complets, sujets_prevus=sujets))
        tracer(out, sujets, par_sujet, groupe, empiriques, complets)
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
