"""Effet du signal global standardisé sur le contraste FC inter − intra."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from signal_global import io, project_global


NETWORKS = ("Vis", "SomMot")
MODELS = ("empirique", "fixe", "tmfm")
STAGES = ("avant", "apres")


def measure_archive(path, subject, seeds):
    rows = []
    with np.load(path, allow_pickle=False) as z:
        i, j = io.EDGE
        if (not np.array_equal(z["roi_i"], i) or not np.array_equal(z["roi_j"], j)
                or z["seeds"].tolist() != seeds):
            raise ValueError(f"Indices ou graines incompatibles : {subject}")
        parts = [name.split("_") for name in z["labels"].tolist()]
        if len(parts) != 100 or any(len(p)<4 or p[0]!="7Networks" or p[1] not in ("LH","RH") for p in parts):
            raise ValueError(f"Ordre Schaefer 100 attendu : {subject}")
        side = np.array([p[1] for p in parts])
        net = np.array([p[2] for p in parts])
        masks = {}
        for n in NETWORKS:
            within = (net[i] == n) & (net[j] == n)
            masks[n] = (within & (side[i] == side[j]), within & (side[i] != side[j]))
            if not all(mask.any() for mask in masks[n]):
                raise ValueError(f"Liens insuffisants pour {subject}/{n}")
        for model in MODELS:
            samples = z["empirical"][None,:] if model == "empirique" else z[model]
            keys = [None] if model == "empirique" else seeds
            if samples.shape != (len(keys), len(i)):
                raise ValueError(f"Dimensions FC incompatibles : {subject}/{model}")
            for seed, edges in zip(keys, samples):
                matrix = np.eye(100)
                matrix[i,j] = matrix[j,i] = edges
                residual, stats = project_global(matrix)
                for stage, values in zip(STAGES, (edges, residual[i,j])):
                    for network,(intra,inter) in masks.items():
                        a, b = values[intra].mean(), values[inter].mean()
                        rows.append(dict(sujet=subject, modele=model, graine=seed, reseau=network,
                                         traitement=stage, n_intra=int(intra.sum()), n_inter=int(inter.sum()),
                                         intra=a, inter=b, contraste=b-a, **stats))
    return rows


def summarize(rows, subjects, reference):
    summary = []
    for s in subjects:
        for net in NETWORKS:
            row = dict(sujet=s, reseau=net)
            for model in MODELS:
                for stage in STAGES:
                    samples = [v["contraste"] for v in rows if (v["sujet"], v["reseau"], v["modele"], v["traitement"])
                               == (s,net,model,stage)]
                    row[f"{model}_{stage}"] = np.mean(samples)
                if not np.isclose(row[f"{model}_avant"], float(reference[s,net][f"fc_{model}_delta"]), atol=1e-10, rtol=1e-9):
                    raise ValueError(f"Contraste initial différent du run source : {s}/{net}/{model}")
                if model != "empirique":
                    for stage in STAGES:
                        row[f"ecart_{model}_{stage}"] = row[f"{model}_{stage}"] - row[f"empirique_{stage}"]
            summary.append(row)
    return summary


def plot(out, summary):
    def draw(fig, ax):
        ax.remove()
        fig.set_size_inches(9.5, 6.8)
        panels = fig.subplots(2,2,sharex=True,sharey=True)
        for net, axes in zip(NETWORKS, panels):
            for model, title, panel in zip(("fixe","tmfm"), ("MFM fixe", "tMFM"), axes):
                for row in summary:
                    if row["reseau"] == net:
                        panel.plot([0,1], [row[f"ecart_{model}_{stage}"] for stage in STAGES], "o-", label=row["sujet"])
                panel.axhline(0, color="0.4", ls=":", lw=1)
                panel.set(title=f"{net} · {title}", xticks=[0,1], xticklabels=["Avant", "Après"], xlim=(-.15,1.15))
        panels[0,0].legend(fontsize=8, ncol=2)
        fig.supylabel("Écart de contraste simulé − empirique (Pearson r)")
        fig.suptitle("Contraste inter − intra avant et après régression du signal global")
    io.figure(out, "ecart_avant_apres", draw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default="20261127T085642075394Z")
    parser.add_argument("--racine-source", type=Path, default=io.OUTPUT, help="Racine contenant 03_jumeau")
    args = parser.parse_args()
    base = args.racine_source.resolve() / io.STAGE_PATHS["12_evaluer_jumeaux"]
    src = base/"sc_fc_hemispheres"/io.token(args.source_run)
    files = dict(manifeste=src/"manifest.json", contrastes=src/"data/contrastes.csv",
                 programme=Path(__file__).resolve(), projection=Path(__file__).with_name("signal_global.py").resolve())
    previous = io.read_json(files["manifeste"])
    if previous["status"] != "complete":
        raise ValueError("Le contrôle SC/FC source doit être terminé.")
    cfg = previous["configuration"]
    with files["contrastes"].open(encoding="utf-8-sig", newline="") as fh:
        reference = {(r["sujet"],r["reseau"]):r for r in csv.DictReader(fh)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = io.stage_dir("12_evaluer_jumeaux")/"signal_global_hemispheres"/stamp
    for s in cfg["sujets"]:
        files[s] = base/"fc_par_reseau"/io.token(cfg["source_run"])/"data"/f"fc_{s}.npz"
        if io.digest(files[s]) != previous["inputs"][s+"_fc"]["sha256"]:
            raise ValueError(f"Archive FC différente du contrôle source : {s}")
    settings = dict(source_run=src.name, sujets=cfg["sujets"], graines=cfg["graines"], ordre_regions=cfg["ordre_regions"],
                    signal_global="Moyenne des 100 séries centrées réduites. Projection indépendante par sujet et graine.")
    with io.record(out, "Signal global et contraste interhémisphérique de FC", settings, files) as data:
        rows = []
        for s in cfg["sujets"]:
            rows.extend(measure_archive(files[s], s, cfg["graines"]))
        subject = summarize(rows, cfg["sujets"], reference)
        group = []
        for net in NETWORKS:
            samples = [row for row in subject if row["reseau"] == net]
            record = dict(reseau=net, n_sujets=len(samples))
            for field in samples[0]:
                if field not in ("sujet","reseau"):
                    record[field] = np.mean([row[field] for row in samples])
            for model in ("fixe","tmfm"):
                record["n_ecarts_reduits_"+model] = sum(int(abs(r[f"ecart_{model}_apres"]) < abs(r[f"ecart_{model}_avant"])) for r in samples)
            group.append(record)
        for name, table in (("par_graine", rows), ("par_sujet", subject), ("par_reseau", group)):
            fields = list(table[0])
            io.write_table(data/(name+".csv"), fields, ([r[k] for k in fields] for r in table))
        plot(out, subject)
    print(out)


if __name__ == "__main__":
    main()
