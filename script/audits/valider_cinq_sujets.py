"""Validation appariée MFM/tMFM sur cinq sujets avec second scan, à la visite 1."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
# Réutiliser exactement l'intégrateur livré avec le balayage pilote.
ARCHIVE = SCRIPTS / "audits/balayer_amplitude.pyz"
sys.path.insert(0, str(ARCHIVE))
import commun as io
from decrire_second_scan import read_population
from dynamique import TARGETS, fc, feature_set
from jumeau import setup, simulate
from rendu_pilote import fcd_ten_volumes

PERCENTILES = (10, 30, 50, 70, 90)
SEEDS = (601, 602, 603, 604, 605)
METRICS = ("erreur_10_cibles", "rmse_fc", "r_liens_fc", "fc_mediane", "fcd_pct_sup_05")


def subject_path(template, subject):
    if "sub-0001" not in template:
        raise ValueError(f"Chemin sans identifiant du pilote : {template}")
    return template.replace("sub-0001", subject)


def select(visits, pilot, model):
    ages = {s:float(row["age"]) for s,row in visits.items()
            if row["age"] is not None and np.isfinite(float(row["age"]))}
    root = Path(pilot["dataset_root"])
    eligible = {s for s in ages if s != pilot["subject"] and
                all((root / subject_path(path, s)).is_file() for path in (pilot["bold"], model["sc_model"]))}
    if len(eligible) < len(PERCENTILES):
        raise ValueError(f"Seulement {len(eligible)} sujets avec âge, BOLD V4 et SC SIFT2.")
    selected = []
    for p, age in zip(PERCENTILES, np.percentile(list(ages.values()), PERCENTILES)):
        s = min(eligible, key=lambda s:(abs(ages[s]-age), s))
        eligible.remove(s)
        selected.append(dict(sujet=s, percentile=p, age_cible=age, age_scan1=ages[s]))
    return selected


def observations(y, grid, tr):
    edges = fc(y)[io.EDGE]
    q = feature_set(y, grid, tr)[0]
    fcd = fcd_ten_volumes(y, grid)
    upper = fcd[np.triu_indices(len(fcd), 1)]
    return edges, q, float(100 * np.mean(upper > .5))


def paired_figure(out, rows):
    def draw(fig, ax):
        ax.remove()
        fig.set_size_inches(10, 5)
        left, right = fig.subplots(1, 2)
        for panel, key, title in [(left, METRICS[0], "Erreur sur les dix cibles"),
                                  (right, METRICS[1], "RMSE de la FC statique")]:
            for row in rows:
                panel.plot([0, 1], [row[key+"_fixe"], row[key+"_tmfm"]], "o-", label=row["sujet"])
            panel.set(xticks=[0,1], xticklabels=["MFM fixe","tMFM"], ylabel=title, xlim=(-.2,1.2))
        right.legend(title="Sujet", fontsize=8)
        fig.suptitle("Validation à la visite 1 · moyenne des cinq graines par sujet")
    io.figure(out, "comparaison_appariee", draw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohorte-run", default="20261124T160858261377Z")
    parser.add_argument("--pilote-run", default="20261126T091953613714Z")
    args = parser.parse_args()
    cohort = io.stage_dir("cohorte_tests_complets") / io.token(args.cohorte_run)
    sweep = io.stage_dir("11_ajuster_tmfm") / "amplitudes_G" / (io.token(args.pilote_run)+"_sub-0001_ses-1_V4")
    files = dict(cohorte=cohort/"manifest.json", population=cohort/"data/second_scan_demographie.xlsx",
                 suivi=io.ROOT/"config/suivi.json", balayage=sweep/"manifest.json", resultat=sweep/"data/resultat.json",
                 programme=Path(__file__).resolve(), solveur=ARCHIVE)
    state = io.read_json(files["balayage"])
    if any(s["status"] != "complete" for s in (state, io.read_json(files["cohorte"]))):
        raise ValueError("Une des deux analyses sources est incomplète.")
    if io.digest(ARCHIVE) != state["inputs"]["programme"]["sha256"]:
        raise ValueError("Le solveur livré diffère de l'archive du balayage source.")
    settings = state["configuration"]
    pilot, model, reference = settings["pilote"], settings["modele"], settings["reference"]
    amplitude = io.read_json(files["resultat"])["amplitude_retenue"]
    tau = settings["tau_s"]
    if (pilot["session"], pilot["version"], pilot["censor_mode"]) != ("ses-1","V4","none"):
        raise ValueError("Le pilote attendu est ses-1 / V4 avec volumes consécutifs.")
    visits = read_population(files["population"], io.read_json(files["suivi"]))[0]["ses-1"]
    if len(visits) != 409:
        raise ValueError(f"Cohorte attendue de 409 sujets ; {len(visits)} trouvés.")
    selected = select(visits, pilot, model)
    prepared = []
    for row in selected:
        s = row["sujet"]
        raw_sc = subject_path(model["sc_model"], s)
        cfg = dict(pilot, subject=s, bold=subject_path(pilot["bold"], s), sc=raw_sc,
                   labels_sc=model["sc_model_labels"], sc_weights=model["sc_model_weights"])
        individual = dict(model, sc_model=raw_sc)
        x, grid, n, _, labels, source_files = io.load_inputs(cfg)
        sc, sc_files = setup(cfg, individual, labels)
        for key, path in (source_files | sc_files).items():
            files[s+"_"+key] = path
        observed = observations(x, grid, cfg["tr_seconds"])
        row.update(n_volumes=n, fc_mediane_emp=float(np.median(observed[0])), fcd_pct_sup_05_emp=observed[2])
        prepared.append((cfg, individual, grid, sc, observed))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = io.stage_dir("12_evaluer_jumeaux") / "validation_cinq_sujets" / stamp
    config = dict(reference=reference, amplitude=amplitude, tau_s=tau, graines=SEEDS, percentiles=PERCENTILES,
                  tr_s=pilot["tr_seconds"], ordre_regions=pilot.get("roi_order_note"), sujets=[r["sujet"] for r in selected])
    print(out, flush=True)
    with io.record(out, "Validation appariée du jumeau sur cinq sujets V4", config, files) as data:
        io.write_table(data/"selection.csv", selected[0].keys(), [r.values() for r in selected])
        results = []
        with (data/"simulations.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ["sujet","modele","graine",*METRICS,*TARGETS])
            writer.writeheader()
            for row, (cfg, individual, grid, sc, obs) in zip(selected, prepared):
                summary = dict(row)
                emp, target, _ = obs
                for name, a in (("fixe",0.), ("tmfm",amplitude)):
                    params = dict(reference, theta=1/tau, sigma_ou=a*np.sqrt(2/tau))
                    metrics = []
                    for seed in SEEDS:
                        y = simulate(sc, cfg, individual, params, row["n_volumes"], seed)
                        edges, q, pct = observations(y[grid], grid, cfg["tr_seconds"])
                        r = np.corrcoef(edges, emp)[0,1] if np.ptp(edges) and np.ptp(emp) else np.nan
                        values = [np.linalg.norm(q-target), np.sqrt(np.mean((edges-emp)**2)), r, np.median(edges), pct]
                        metrics.append(values)
                        writer.writerow(dict(sujet=row["sujet"], modele=name, graine=seed,
                                             **dict(zip(METRICS, values)), **dict(zip(TARGETS,q))))
                        f.flush()
                    summary.update({key+"_"+name:v for key,v in zip(METRICS, np.mean(metrics, axis=0))})
                    print(f"{row['sujet']} · {name} · 5 graines terminées", file=sys.__stdout__, flush=True)
                for key in METRICS:
                    summary[key+"_delta"] = summary[key+"_tmfm"] - summary[key+"_fixe"]
                results.append(summary)
        io.write_table(data/"par_sujet.csv", results[0].keys(), [r.values() for r in results])
        paired_figure(out, results)
    print(out/"data/par_sujet.csv")


if __name__ == "__main__":
    main()
