"""Comparer les FC empiriques et simulées par paire de réseaux sur une validation terminée."""
import argparse
import csv
from datetime import datetime, timezone
from itertools import combinations_with_replacement
from pathlib import Path
import sys

import numpy as np

from valider_cinq_sujets import ARCHIVE, fc, io, setup, simulate


NETWORKS = ("Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default")
MODELS = ("fixe", "tmfm")
PAIRS = tuple(combinations_with_replacement(range(len(NETWORKS)), 2))


def block_masks(labels):
    region = []
    for label in labels:
        parts = label.split("_")
        if len(parts) < 4 or parts[0] != "7Networks" or parts[1] not in ("LH", "RH") or parts[2] not in NETWORKS:
            raise ValueError(f"Label Schaefer 100 / 7 réseaux inconnu : {label}")
        region.append(NETWORKS.index(parts[2]))
    lo, hi = np.sort(np.asarray(region)[np.array(io.EDGE)], axis=0)
    masks = [(lo == i) & (hi == j) for i, j in PAIRS]
    if not all(m.any() for m in masks) or not np.all(np.sum(masks, axis=0) == 1):
        raise ValueError("Les 28 blocs doivent partitionner les 4 950 liens.")
    return masks


def profile_r(x, y):
    if not np.ptp(x) or not np.ptp(y):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def verify_replay(y, empirical, previous, key):
    actual = [np.sqrt(np.mean((y - empirical)**2)), profile_r(y, empirical), np.median(y)]
    expected = [float(previous[k]) for k in ("rmse_fc", "r_liens_fc", "fc_mediane")]
    if not np.allclose(actual, expected, rtol=1e-6, atol=1e-8, equal_nan=True):
        raise ValueError(f"{key} : FC globale différente de la validation. Recalculé {actual}, attendu {expected}.")


def subject_blocks(subject, labels, empirical, simulations):
    rows = []
    global_bias = {m: (edges - empirical).mean() for m, edges in simulations.items()}
    for (i, j), mask in zip(PAIRS, block_masks(labels)):
        obs = empirical[mask]
        row = dict(sujet=subject, reseau_1=NETWORKS[i], reseau_2=NETWORKS[j], n_liens=int(mask.sum()),
                   fc_empirique=obs.mean())
        for model, edges in simulations.items():
            predicted = edges[:, mask]
            residual = predicted - obs
            row["fc_"+model] = predicted.mean()
            row["biais_"+model] = residual.mean()
            row["biais_centre_"+model] = residual.mean() - global_bias[model]
            # Une RMSE et un r spatial par graine avant de moyenner.
            row["rmse_"+model] = np.sqrt(np.mean(residual**2, axis=1)).mean()
            row["r_profil_"+model] = np.mean([profile_r(v, obs) for v in predicted])
        for measure in ("biais", "rmse", "r_profil"):
            row["delta_"+measure] = row[measure+"_tmfm"] - row[measure+"_fixe"]
        rows.append(row)
    return rows


def summarize(rows):
    group = []
    for i, j in PAIRS:
        a, b = NETWORKS[i], NETWORKS[j]
        block = [r for r in rows if (r["reseau_1"], r["reseau_2"]) == (a, b)]
        counts = {r["n_liens"] for r in block}
        if len(counts) != 1:
            raise ValueError(f"Nombre de liens différent entre sujets pour {a}/{b}.")
        result = dict(reseau_1=a, reseau_2=b, n_liens=counts.pop(), n_sujets=len(block))
        for key in block[0]:
            if key.startswith(("fc_", "biais_", "rmse_", "r_profil_", "delta_")):
                result[key] = np.mean([r[key] for r in block])
        result["n_sujets_biais_tmfm_negatif"] = sum(int(r["biais_tmfm"] < 0) for r in block)
        result["n_sujets_rmse_reduite"] = sum(int(r["delta_rmse"] < 0) for r in block)
        group.append(result)
    return group


def plot(out, rows, name, panels, diverging):
    matrices = []
    for key, _ in panels:
        m = np.empty((7, 7))
        for row in rows:
            i, j = NETWORKS.index(row["reseau_1"]), NETWORKS.index(row["reseau_2"])
            m[i, j] = m[j, i] = row[key]
        matrices.append(m)
    if diverging:
        high = max(float(np.max(np.abs(matrices))), 1e-8)
        low = -high
    else:
        low, high = np.min(matrices), np.max(matrices)
    def draw(fig, ax):
        ax.remove()
        fig.set_size_inches(4.6*len(panels), 4.8)
        axes = fig.subplots(1, len(panels))
        for axis, matrix, (_, title) in zip(axes, matrices, panels):
            im = axis.imshow(matrix, origin="upper", cmap="RdBu_r" if diverging else "turbo",
                             interpolation="nearest", vmin=low, vmax=high)
            axis.set_title(title)
            axis.set_xticks(range(7), NETWORKS, rotation=45, ha="right")
            axis.set_yticks(range(7), NETWORKS)
        fig.colorbar(im, ax=list(axes), shrink=.8, label="Simulée − empirique (r)" if diverging else "FC moyenne (Pearson r)")
        fig.suptitle("FC par réseau · visite 1 · moyenne des cinq sujets")
    io.figure(out, name, draw)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default="20261126T105236589681Z")
    args = parser.parse_args()
    evaluation = io.stage_dir("12_evaluer_jumeaux")
    src = evaluation / "validation_cinq_sujets" / io.token(args.source_run)
    files = dict(validation=src/"manifest.json", selection=src/"data/selection.csv",
                 simulations=src/"data/simulations.csv", programme=Path(__file__).resolve())
    state = io.read_json(files["validation"])
    if state["status"] != "complete":
        raise ValueError("Le run de validation doit être terminé.")
    settings = state["configuration"]
    subjects, seeds = settings["sujets"], settings["graines"]
    if len(subjects) != 5 or len(set(subjects)) != 5 or len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("Validation attendue sur cinq sujets et cinq graines distinctes.")
    wanted = ["balayage", "solveur"]
    for s in subjects:
        wanted.extend(s+"_"+key for key in ("bold","sc_model","labels_bold","sc_model_labels"))
    for key in wanted:
        info = state["inputs"][key]
        path = ARCHIVE if key == "solveur" else Path(info["path"])
        if io.digest(path) != info["sha256"]:
            raise ValueError(f"Fichier modifié depuis la validation : {key}")
        files[key] = path
    design = io.read_json(files["balayage"])["configuration"]
    selected = read_csv(files["selection"])
    if [r["sujet"] for r in selected] != subjects:
        raise ValueError("La sélection ne correspond pas au manifeste.")
    previous = read_csv(files["simulations"])
    lookup = {(r["sujet"], r["modele"], int(r["graine"])):r for r in previous}
    if len(previous) != len(lookup) or set(lookup) != {(s,m,k) for s in subjects for m in MODELS for k in seeds}:
        raise ValueError("Les 50 combinaisons sujet, modèle et graine sont nécessaires dans simulations.csv.")
    out = evaluation / "fc_par_reseau" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    config = dict(settings, source_run=src.name, reseaux=NETWORKS, biais="simulation moins empirique, Pearson r",
                  agregation="moyenne sur les cinq graines puis sur les cinq sujets, poids égaux")
    print(out, flush=True)
    rows = []
    with io.record(out, "FC intra- et inter-réseaux · validation à cinq sujets", config, files) as data:
        for selection in selected:
            s = selection["sujet"]
            raw = str(files[s+"_sc_model"])
            lab = str(files[s+"_sc_model_labels"])
            model = dict(design["modele"], sc_model=raw, sc_model_labels=lab)
            cfg = dict(design["pilote"], subject=s, bold=str(files[s+"_bold"]), sc=raw, labels_sc=lab,
                       sc_weights=model["sc_model_weights"], labels_bold=str(files[s+"_labels_bold"]))
            x, grid, n, _, labels, _ = io.load_inputs(cfg)
            if n != int(selection["n_volumes"]):
                raise ValueError(f"Durée de scan différente pour {s}.")
            sc, _ = setup(cfg, model, labels)
            empirical = fc(x)[io.EDGE]
            simulations = {}
            tau = settings["tau_s"]
            for m, a in zip(MODELS, (0., settings["amplitude"])):
                params = dict(settings["reference"], theta=1/tau, sigma_ou=a*np.sqrt(2/tau))
                edges = []
                for seed in seeds:
                    y = simulate(sc, cfg, model, params, n, seed)
                    simulated = fc(y[grid])[io.EDGE]
                    key = (s, m, seed)
                    verify_replay(simulated, empirical, lookup[key], key)
                    edges.append(simulated)
                simulations[m] = np.stack(edges)
                print(f"{s} · {m} · 5 graines vérifiées", file=sys.__stdout__, flush=True)
            np.savez_compressed(data/f"fc_{s}.npz", empirical=empirical, **simulations, seeds=seeds,
                                labels=labels, roi_i=io.EDGE[0], roi_j=io.EDGE[1])
            rows.extend(subject_blocks(s, labels, empirical, simulations))
        group = sorted(summarize(rows), key=lambda r: r["biais_tmfm"])
        for name, table in (("par_sujet", rows), ("par_reseau", group)):
            io.write_table(data/(name+".csv"), table[0].keys(), (r.values() for r in table))
        plot(out, group, "fc_par_reseau", [("fc_empirique","Empirique V4"), ("fc_fixe","MFM fixe"),
                                           ("fc_tmfm","tMFM")], False)
        plot(out, group, "biais_par_reseau", [("biais_fixe","MFM fixe − empirique"),
                                              ("biais_tmfm","tMFM − empirique")], True)
    print(out/"data/par_reseau.csv")


if __name__ == "__main__":
    main()
