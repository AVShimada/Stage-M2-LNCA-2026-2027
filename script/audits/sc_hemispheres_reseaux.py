"""Comparer SC et FC sur les mêmes liens intra- et interhémisphériques de Vis et SomMot."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
SOLVER = SCRIPTS / "audits/balayer_amplitude.pyz"
sys.path[:0] = [str(SOLVER), str(SCRIPTS)]
import commun as io
from jumeau import setup

NETWORKS = ("Vis", "SomMot")
SC = ("sc_brute", "sc_injectee")
FC = ("fc_empirique", "fc_fixe", "fc_tmfm")


def write_rows(path, rows):
    fields = list(rows[0])
    io.write_table(path, fields, ([r[k] for k in fields] for r in rows))


def checked_input(state, key):
    saved = state["inputs"][key]
    path = Path(saved["path"])
    if io.digest(path) != saved["sha256"]:
        raise ValueError(f"Entrée différente du run FC : {key}")
    return path


def compare_subject(subject, labels, raw, injected, archive, seeds):
    with np.load(archive, allow_pickle=False) as z:
        if z["labels"].tolist() != labels or z["seeds"].tolist() != seeds:
            raise ValueError(f"{subject} : ordre des régions ou graines différent.")
        i, j = io.EDGE
        if not np.array_equal(i, z["roi_i"]) or not np.array_equal(j, z["roi_j"]):
            raise ValueError(f"{subject} : indices des liens différents.")
        empirical, fixed, twin = (z[k] for k in ("empirical","fixe","tmfm"))
        if (empirical.shape != i.shape or fixed.shape != (len(seeds), len(i)) or twin.shape != fixed.shape
                or not all(np.isfinite(a).all() for a in (empirical, fixed, twin))):
            raise ValueError(f"{subject} : FC incomplètes.")
        fc = dict(zip(FC, (empirical, fixed.mean(axis=0), twin.mean(axis=0))))
    parts = [label.split("_") for label in labels]
    if any(len(p) < 4 or p[0] != "7Networks" or p[1] not in ("LH", "RH") for p in parts):
        raise ValueError("Labels Schaefer 7 réseaux attendus.")
    side = np.array([p[1] for p in parts])
    network = np.array([p[2] for p in parts])
    # La FC est symétrique. Garder les deux coefficients injectés et utiliser
    # leur moyenne uniquement pour résumer une paire non orientée.
    both = (injected[i,j] + injected[j,i]) / 2
    links, summary, contrasts = [], [], []
    for name in NETWORKS:
        inside = (network[i] == name) & (network[j] == name)
        groups = {}
        for kind, mask in (("intra", inside & (side[i] == side[j])), ("inter", inside & (side[i] != side[j]))):
            ix = np.flatnonzero(mask)
            if not len(ix):
                raise ValueError(f"{subject} : aucun lien {name}/{kind}.")
            weights = raw[i[ix], j[ix]]
            present = weights > 0
            row = dict(sujet=subject, reseau=name, hemispheres=kind, n_liens=len(ix),
                       n_liens_sc_non_nuls=int(present.sum()), fraction_sc_non_nulle=present.mean(),
                       sc_brute=weights.mean(), sc_injectee=both[ix].mean(),
                       sc_brute_non_nulle=weights[present].mean() if present.any() else None,
                       sc_injectee_non_nulle=both[ix][present].mean() if present.any() else None)
            row.update({k: v[ix].mean() for k,v in fc.items()})
            groups[kind] = row
            summary.append(row)
            for e in ix:
                u, v = i[e], j[e]
                links.append(dict(sujet=subject, reseau=name, hemispheres=kind, roi_i=labels[u], roi_j=labels[v],
                                  sc_brute=raw[u,v], sc_injectee_ij=injected[u,v], sc_injectee_ji=injected[v,u],
                                  sc_injectee=both[e], **{k: values[e] for k,values in fc.items()}))
        intra, inter = groups["intra"], groups["inter"]
        contrast = dict(sujet=subject, reseau=name)
        for k in SC:
            contrast[k+"_ratio"] = inter[k]/intra[k] if intra[k] > 0 else None
        for k in ("fraction_sc_non_nulle", *FC):
            contrast[k+"_delta"] = inter[k] - intra[k]
        contrast["ecart_contraste_tmfm_empirique"] = contrast["fc_tmfm_delta"] - contrast["fc_empirique_delta"]
        contrasts.append(contrast)
    return links, summary, contrasts


def plot(out, contrasts):
    def draw(fig, ax):
        ax.remove()
        fig.set_size_inches(10, 7)
        panels = fig.subplots(2, 2, sharey="col")
        for name, (left, right) in zip(NETWORKS, panels):
            rows = [r for r in contrasts if r["reseau"] == name]
            for row in rows:
                left.plot((0,1), [row[k+"_ratio"] for k in SC], "o-", label=row["sujet"])
                right.plot((0,1,2), [row[k+"_delta"] for k in FC], "o-")
            left.axhline(1, color="0.4", ls=":")
            right.axhline(0, color="0.4", ls=":")
            left.set(xticks=[0,1], xticklabels=["SIFT2 brute", "SC injectée"], ylabel=f"{name} · rapport inter / intra")
            right.set(xticks=[0,1,2], xticklabels=["Empirique", "MFM fixe", "tMFM"], ylabel="FC inter − intra (r)")
        panels[0,0].set_title("Poids structurels moyens, zéros inclus")
        panels[0,1].set_title("Contraste fonctionnel")
        panels[0,0].legend(fontsize=8, ncol=2)
        fig.suptitle("Liens au sein des réseaux visuel et somatomoteur · visite 1")
    io.figure(out, "contrastes_hemispheres", draw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default="20261127T084554843167Z")
    args = parser.parse_args()
    base = io.stage_dir("12_evaluer_jumeaux")
    src = base/"fc_par_reseau"/io.token(args.source_run)
    files = dict(fc_source=src/"manifest.json", programme=Path(__file__).resolve())
    state = io.read_json(files["fc_source"])
    if state["status"] != "complete":
        raise ValueError("Le run de FC par réseau doit être terminé.")
    settings = state["configuration"]
    files["balayage"] = checked_input(state, "balayage")
    files["solveur"] = SOLVER
    if io.digest(SOLVER) != state["inputs"]["solveur"]["sha256"]:
        raise ValueError("Archive du solveur différente de celle du run source.")
    design = io.read_json(files["balayage"])["configuration"]
    if design["modele"]["sc_normalization"] != "column_max":
        raise ValueError("Normalisation par maximum de colonne attendue pour ce contrôle.")
    subjects, seeds = settings["sujets"], settings["graines"]
    for s in subjects:
        files[s+"_fc"] = src/"data"/f"fc_{s}.npz"
        for key in ("labels_bold", "sc_model", "sc_model_labels"):
            files[s+"_"+key] = checked_input(state, s+"_"+key)
    config = dict(source_run=src.name, sujets=subjects, graines=seeds, reseaux=NETWORKS,
                  ordre_regions=settings["ordre_regions"], normalisation="column_max",
                  poids_par_paire="moyenne des deux coefficients injectés", contrastes="inter / intra (SC), inter − intra (FC)")
    out = base/"sc_fc_hemispheres"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    print(out, flush=True)
    with io.record(out, "SC brute et injectée sur les liens de FC visuels et somatomoteurs", config, files) as data:
        links, summary, contrasts = [], [], []
        for s in subjects:
            labels = io.labels(files[s+"_labels_bold"])
            p, lab = files[s+"_sc_model"], files[s+"_sc_model_labels"]
            raw = io.aligned_sc(p, lab, labels)
            model = dict(design["modele"], sc_model=str(p), sc_model_labels=str(lab))
            injected, _ = setup(design["pilote"], model, labels)
            rows, stats, delta = compare_subject(s, labels, raw, injected, files[s+"_fc"], seeds)
            links.extend(rows)
            summary.extend(stats)
            contrasts.extend(delta)
        write_rows(data/"par_lien.csv", links)
        write_rows(data/"par_sujet.csv", summary)
        write_rows(data/"contrastes.csv", contrasts)
        plot(out, contrasts)
    print(out/"data/contrastes.csv")


if __name__ == "__main__":
    main()
