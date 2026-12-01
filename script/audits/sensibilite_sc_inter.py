"""tMFM V4 : renforcer la SC interhémisphérique avant normalisation par colonne."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

from sc_hemispheres_reseaux import NETWORKS, SOLVER, checked_input, io, setup, write_rows
from valider_cinq_sujets import TARGETS, observations, simulate
from signal_global import project_global


FACTORS = (1., 1.5, 2.)
GLOBAL = ("rmse_fc", "erreur_10_cibles", "fcd_pct_sup_05")
STAGES = ("avant", "apres")


def masks_from_labels(labels):
    fields = [s.split("_") for s in labels]
    if len(fields) != 100 or any(len(f)<4 or f[0]!="7Networks" or f[1] not in ("LH","RH") for f in fields):
        raise ValueError("Labels Schaefer 100 / 7 réseaux attendus.")
    side = np.array([f[1] for f in fields])
    network = np.array([f[2] for f in fields])
    cross = side[:,None] != side[None,:]
    i, j = io.EDGE
    masks = {}
    for name in ("tous", *NETWORKS):
        inside = np.ones(len(i), dtype=bool) if name == "tous" else (network[i]==name) & (network[j]==name)
        masks[name] = (inside & ~cross[i,j], inside & cross[i,j])
        if not all(m.any() for m in masks[name]):
            raise ValueError(f"Paires insuffisantes pour {name}")
    return cross, masks


def perturb_sc(raw, cross, factor):
    modified = raw.copy()
    modified[cross] *= factor
    maxima = modified.max(axis=0)
    return modified, np.ascontiguousarray(modified / np.where(maxima > 0, maxima, 1.))


def structure(subject, factor, modified, injected, masks):
    rows = []
    for name, (intra, inter) in masks.items():
        row = dict(sujet=subject, facteur=factor, reseau=name, n_intra=int(intra.sum()), n_inter=int(inter.sum()))
        for key, matrix in (("brute_ponderee",modified), ("injectee",injected)):
            # Chaque paire de régions compte une fois, en moyennant SCij et SCji.
            edges = ((matrix + matrix.T)*.5)[io.EDGE]
            a, b = edges[intra].mean(), edges[inter].mean()
            row.update({key+"_intra":a, key+"_inter":b, key+"_ratio":b/a if a>0 else None})
        rows.append(row)
    return rows


def contrasts(edges, masks):
    matrix = np.eye(100)
    i, j = io.EDGE
    matrix[i,j] = matrix[j,i] = edges
    try:
        residual, _ = project_global(matrix)
    except ValueError as exc:
        if not str(exc).startswith("Variance régionale résiduelle nulle"):
            raise
        # La FC brute et les cibles restent mesurables pour cette graine.
        residual = np.full_like(matrix, np.nan)
    result = {}
    for stage, values in zip(STAGES, (edges, residual[i,j])):
        for name in NETWORKS:
            intra, inter = masks[name]
            result[name,stage] = values[inter].mean() - values[intra].mean()
    return result


def read_controls(path, subjects, seeds):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["modele"] == "tmfm"]
    controls = {(r["sujet"],int(r["graine"])):r for r in rows}
    if len(rows)!=len(controls) or set(controls)!={(s,k) for s in subjects for k in seeds}:
        raise ValueError("Contrôles tMFM manquants ou dupliqués.")
    return controls


def plot(out, subject_rows, safety_rows, subjects):
    def draw(fig, ax):
        ax.remove()
        fig.set_size_inches(10, 7)
        panels = fig.subplots(2,2,sharex=True,sharey=True)
        for name, axes in zip(NETWORKS, panels):
            for stage, panel in zip(STAGES, axes):
                for subject in subjects:
                    vals = [r[f"erreur_abs_{stage}"] for r in subject_rows if r["sujet"]==subject and r["reseau"]==name]
                    panel.plot(FACTORS, vals, "o-", label=subject)
                panel.set(title=f"{name} · {stage} régression", xticks=FACTORS)
        panels[0,0].legend(fontsize=8)
        fig.supxlabel("Facteur appliqué à la SC interhémisphérique")
        fig.supylabel("Erreur absolue de contraste inter − intra (Pearson r)")
    io.figure(out,"contraste_par_facteur",draw)
    def guards(fig, ax):
        ax.remove()
        fig.set_size_inches(12,4.4)
        for k, label, panel in zip(GLOBAL, ("RMSE de FC","Erreur sur les dix cibles","FCD > 0,5 (%)"), fig.subplots(1,3)):
            for subject in subjects:
                vals = [r[k] for r in safety_rows if r["sujet"]==subject]
                panel.plot(FACTORS, vals, "o-", label=subject)
            panel.set(title=label, xticks=FACTORS)
        fig.axes[0].legend(fontsize=8)
        fig.supxlabel("Facteur appliqué à la SC interhémisphérique")
    io.figure(out,"controles_globaux",guards)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-run", default="20261127T085642075394Z", help="Run sc_fc_hemispheres")
    args = ap.parse_args()
    base = io.stage_dir("12_evaluer_jumeaux")
    src = base/"sc_fc_hemispheres"/io.token(args.source_run)
    files = dict(manifeste=src/"manifest.json", programme=Path(__file__).resolve(),
                 projection=Path(__file__).with_name("signal_global.py").resolve())
    state = io.read_json(files["manifeste"])
    for key in ("fc_source", "balayage"):
        files[key] = checked_input(state,key)
    fc_state = io.read_json(files["fc_source"])
    sweep = io.read_json(files["balayage"])
    if any(r["status"]!="complete" for r in (state,fc_state,sweep)):
        raise ValueError("Les analyses sources doivent être terminées.")
    cfg = fc_state["configuration"]
    pilot, model = (sweep["configuration"][k] for k in ("pilote","modele"))
    if model["sc_normalization"]!="column_max" or (pilot["version"],pilot["session"])!=("V4","ses-1"):
        raise ValueError("Le run doit utiliser V4, ses-1 et column_max.")
    subjects, seeds = cfg["sujets"], cfg["graines"]
    if len(set(subjects))!=5 or len(subjects)!=5 or len(set(seeds))!=5 or len(seeds)!=5:
        raise ValueError("Validation attendue sur cinq sujets et cinq graines.")
    files["solveur"] = SOLVER
    if io.digest(SOLVER)!=state["inputs"]["solveur"]["sha256"]:
        raise ValueError("Solveur différent de celui du contrôle.")
    files["simulations_controle"] = checked_input(fc_state, "simulations")
    controls = read_controls(files["simulations_controle"], subjects, seeds)
    for s in subjects:
        for key in ("fc","sc_model","labels_bold","sc_model_labels"):
            files[s+"_"+key] = checked_input(state, s+"_"+key)
        files[s+"_bold"] = checked_input(fc_state, s+"_bold")
    tau = cfg["tau_s"]
    params = dict(cfg["reference"], theta=1/tau, sigma_ou=cfg["amplitude"]*np.sqrt(2/tau))
    config = dict(source_run=src.name, sujets=subjects, graines=seeds, facteurs=FACTORS, modele=model,
                  parametres=params, amplitude=cfg["amplitude"], tau_s=tau, ordre_regions=cfg["ordre_regions"],
                  critere_principal="Valeur absolue du contraste simulé moyen sur les graines moins le contraste empirique, avant régression.")
    out = base/"sensibilite_sc_inter"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    print(out, flush=True)
    structural, subject_rows, safety_rows, failures, missing_gsr = [], [], [], [], []
    with io.record(out, "Sensibilité du tMFM aux poids interhémisphériques", config, files) as data:
        with (data/"par_graine.csv").open("x", encoding="utf-8", newline="") as stream:
            columns = ["sujet","facteur","graine",*GLOBAL,*TARGETS,
                       *[f"{net}_{stage}" for net in NETWORKS for stage in STAGES]]
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            for s in subjects:
                p, lab = str(files[s+"_sc_model"]), str(files[s+"_sc_model_labels"])
                individual = dict(model, sc_model=p, sc_model_labels=lab)
                case = dict(pilot, subject=s, bold=str(files[s+"_bold"]), labels_bold=str(files[s+"_labels_bold"]),
                            sc=p, labels_sc=lab, sc_weights=model["sc_model_weights"])
                x, grid, n, raw, labels, _ = io.load_inputs(case)
                expected_sc, _ = setup(case, individual, labels)
                cross, masks = masks_from_labels(labels)
                obs, target, obs_pct = observations(x, grid, case["tr_seconds"])
                empirical = contrasts(obs, masks)
                with np.load(files[s+"_fc"], allow_pickle=False) as z:
                    if (z["labels"].tolist()!=labels or z["seeds"].tolist()!=seeds
                        or not all(np.array_equal(z[k],v) for k,v in zip(("roi_i","roi_j"),io.EDGE))
                        or not np.allclose(obs,z["empirical"],rtol=1e-7,atol=1e-9)):
                        raise ValueError(f"{s} : données différentes de la validation.")
                    cached = z["tmfm"]
                    if cached.shape != (len(seeds),len(obs)):
                        raise ValueError(f"{s} : FC de contrôle incomplètes.")
                for factor in FACTORS:
                    modified, sc = perturb_sc(raw, cross, factor)
                    if factor==1 and not np.array_equal(sc, expected_sc):
                        raise ValueError(f"{s} : SC ×1 différente de celle du solveur.")
                    structural.extend(structure(s, factor, modified, sc, masks))
                    records, matrices, valid_seeds = [], [], []
                    for idx, seed in enumerate(seeds):
                        if factor == 1:
                            old = controls[s,seed]
                            edges = cached[idx]
                            q = np.array([float(old[k]) for k in TARGETS])
                            pct = float(old["fcd_pct_sup_05"])
                        else:
                            try:
                                y = simulate(sc, case, individual, params, n, seed)
                                edges, q, pct = observations(y[grid], grid, case["tr_seconds"])
                            except ValueError as exc:
                                if not str(exc).startswith(("Intégration instable","Corrélation indéfinie")):
                                    raise
                                failures.append(dict(sujet=s,facteur=factor,graine=seed,motif=str(exc)))
                                continue
                        metrics = dict(rmse_fc=np.sqrt(np.mean((edges-obs)**2)),
                                       erreur_10_cibles=np.linalg.norm(q-target), fcd_pct_sup_05=pct)
                        if factor==1 and not all(np.isclose(metrics[k],float(old[k]),rtol=1e-6,atol=1e-8) for k in GLOBAL):
                            raise ValueError(f"{s}/{seed} : contrôle ×1 incompatible.")
                        delta = contrasts(edges, masks)
                        if not np.isfinite(delta[NETWORKS[0],"apres"]):
                            missing_gsr.append(dict(sujet=s, facteur=factor, graine=seed))
                        row = dict(sujet=s, facteur=factor, graine=seed, **metrics, **dict(zip(TARGETS,q)),
                                   **{f"{net}_{stage}":v for (net,stage),v in delta.items()})
                        writer.writerow(row)
                        stream.flush()
                        records.append(row)
                        matrices.append(edges)
                        valid_seeds.append(seed)
                    np.savez_compressed(data/f"{s}_x{factor:g}.npz", sc_injectee=sc, fc=np.array(matrices).reshape(-1,len(obs)),
                                        graines=valid_seeds, labels=labels, roi_i=io.EDGE[0], roi_j=io.EDGE[1])
                    # Garder les échecs visibles ; pas de comparaison sur un sous-ensemble favorable de graines.
                    def average(key):
                        return np.mean([r[key] for r in records]) if len(records)==len(seeds) else np.nan
                    key = dict(sujet=s,facteur=factor,n_graines_valides=len(records))
                    safety_rows.append(dict(**key, **{k:average(k) for k in GLOBAL}, fcd_pct_sup_05_emp=obs_pct))
                    for net in NETWORKS:
                        result = dict(**key, reseau=net)
                        for stage in STAGES:
                            sim = average(f"{net}_{stage}")
                            emp = empirical[net,stage]
                            result.update({f"simule_{stage}":sim, f"empirique_{stage}":emp, f"erreur_abs_{stage}":abs(sim-emp)})
                        subject_rows.append(result)
                    print(f"{s} ×{factor:g} · {len(records)}/{len(seeds)} graines",file=sys.__stdout__,flush=True)
        for table, keys in ((subject_rows, ("erreur_abs_avant","erreur_abs_apres")), (safety_rows, GLOBAL)):
            baseline = {(r["sujet"],r.get("reseau")):r for r in table if r["facteur"]==1}
            for row in table:
                control = baseline[row["sujet"], row.get("reseau")]
                for k in keys:
                    row[k+"_delta_x1"] = row[k]-control[k]
        write_rows(data/"sc_par_facteur.csv", structural)
        write_rows(data/"contrastes_par_sujet.csv", subject_rows)
        write_rows(data/"controles_globaux.csv", safety_rows)
        summary = []
        for factor in FACTORS:
            for net in NETWORKS:
                rows = [r for r in subject_rows if r["reseau"]==net and r["facteur"]==factor]
                row = dict(facteur=factor, reseau=net)
                for stage in STAGES:
                    changes = np.array([r[f"erreur_abs_{stage}_delta_x1"] for r in rows])
                    row[f"n_evaluables_{stage}"] = int(np.isfinite(changes).sum())
                    row[f"n_ameliores_{stage}"] = int((changes < 0).sum())
                    row[f"delta_erreur_moyen_{stage}"] = np.mean(changes)
                summary.append(row)
        write_rows(data/"resume_reseaux.csv", summary)
        io.write_json(data/"bilan.json", dict(n_controles_reutilises=len(controls), n_simulations_tentees=2*len(controls),
                                             n_simulations_reussies=2*len(controls)-len(failures), echecs=failures,
                                             regression_indefinie=missing_gsr))
        plot(out, subject_rows, safety_rows, subjects)
    print(out/"data/bilan.json",flush=True)


if __name__ == "__main__":
    main()
