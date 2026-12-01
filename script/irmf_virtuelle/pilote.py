"""Pilote 1000BRAINS : HRF régionale, projection Schaefer et IRMf virtuelle 4D."""

import argparse
import csv
from datetime import datetime, timezone
import importlib
import math
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import commun as io
from dynamique import TARGETS, fc, feature_set
from rendu_pilote import fc_display_limits, fcd_ten_volumes
from observation import DUREE_HRF_S, PASSE_BAS_TAUX_HZ, PAS_TAUX_S, hrf_canonique, rejouer
from volume import Projection


PILOTE = ("sub-0001", "ses-1", "V4")
SOURCE_RUN = "20261126T091953613714Z"
VARIANTES = {"mfm": "MFM fixe", "tmfm": "tMFM"}
ATLAS_CBIG = io.ROOT / "atlas/irmf_virtuelle"
STEM_CBIG = "Schaefer2018_100Parcels_7Networks_order"


def solver_archive(archive, manifeste):
    if io.digest(archive) != manifeste["inputs"]["programme"]["sha256"]:
        raise ValueError("Le solveur .pyz doit être celui du balayage source (empreinte SHA-256 différente).")
    sys.path.insert(0, str(archive))
    try:
        solveur = importlib.import_module("jumeau")
    finally:
        sys.path.pop(0)
    if not Path(solveur.__file__).is_relative_to(archive):
        raise RuntimeError("Le module jumeau doit provenir de l’archive vérifiée.")
    return solveur


def contraste(paires, noms, reseau=None):
    fields = np.array([nom.split("_")[:3] for nom in noms])
    i, j = io.EDGE
    inter = fields[i, 1] != fields[j, 1]
    selection = np.ones(len(i), dtype=bool) if reseau is None else (
        (fields[i, 2] == reseau) & (fields[j, 2] == reseau))
    return float(paires[selection & inter].mean() - paires[selection & ~inter].mean())


def mesures(signal, grid, tr, noms, empirique, cibles, contrastes_empiriques):
    liens = fc(signal)[io.EDGE]
    q = feature_set(signal, grid, tr)[0]
    difference = liens - empirique
    r = None if not np.ptp(liens) or not np.ptp(empirique) else float(np.corrcoef(liens, empirique)[0, 1])
    vis, sommot = [contraste(liens, noms, reseau) for reseau in ("Vis", "SomMot")]
    a, b = signal[:-1] - signal[:-1].mean(axis=0), signal[1:] - signal[1:].mean(axis=0)
    denom = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    lag1 = np.sum(a * b, axis=0)[denom > 0] / denom[denom > 0]
    return dict(
        rmse_fc=float(np.sqrt(np.mean(difference ** 2))),
        r_liens_fc=r,
        fc_mediane_r=float(np.median(liens)),
        erreur_10_cibles=float(np.linalg.norm(q - cibles)),
        contraste_vis=vis,
        contraste_sommot=sommot,
        ecart_contraste_vis=vis - contrastes_empiriques[0],
        ecart_contraste_sommot=sommot - contrastes_empiriques[1],
        autocorrelation_moyenne_lag1=float(lag1.mean()) if len(lag1) else None,
        **dict(zip(TARGETS, q.tolist())),
    )


def comparer_reference(bw, mesures_bw, historiques, amplitude, graine, export_bold):
    attendu = historiques[(amplitude, graine)]
    controle = {}
    for cle in ("rmse_fc", "erreur_10_cibles"):
        controle[f"ecart_{cle}"] = abs(mesures_bw[cle] - float(attendu[cle]))
        if not np.isclose(mesures_bw[cle], float(attendu[cle]), rtol=1e-6, atol=1e-8):
            raise ValueError(f"Le rejeu Butterworth diffère des mesures archivées : {cle} ({controle[f'ecart_{cle}']:.3g}).")
    if export_bold is not None:
        archive = np.load(export_bold, allow_pickle=False)
        if archive.shape != bw.shape or not np.allclose(bw, archive, rtol=1e-6, atol=1e-8):
            raise ValueError(f"Le BOLD Butterworth rejoué diffère des séries de référence : {export_bold}.")
        controle["ecart_bold_max"] = float(np.max(np.abs(bw - archive)))
    return controle


def tracer_matrices(out, prefix, signaux, grid, reference_z):
    from audits.comparer_jumeau import colorbar, fisher_z, image, subplot_row

    for nom, titre, matrices, limites, palette, axes, unites in (
        ("fc", "FC statique · échelle commune",
         [reference_z, *[fisher_z(fc(s)) for s in list(signaux.values())[1:]]],
         fc_display_limits(reference_z), "turbo", "Région", "z de Fisher"),
        ("fcd", "FCD · fenêtres de 10 volumes",
         [fcd_ten_volumes(s, grid) for s in signaux.values()], (0, 0.5), "jet", "Fenêtre", "Similarité"),
    ):
        def tracer(fig, ax):
            panels = subplot_row(fig, ax, len(matrices))
            fig.suptitle(titre)
            for panel, (nom_signal, matrice) in zip(panels, zip(signaux, matrices)):
                carte = image(panel, matrice, nom_signal, axes, palette, limites)
            colorbar(fig, panels, carte, matrices, limites, unites)
        io.figure(out, f"{prefix}_{nom}", tracer)


def tracer_spectres(out, prefix, signaux, tr):
    def tracer(fig, ax):
        for titre, signal in signaux.items():
            f, p = welch(signal, fs=1 / tr, axis=0, nperseg=min(len(signal), 128))
            dp = trapezoid(p, f, axis=0)
            actifs = dp > 0
            ax.plot(f, (p[:, actifs] / dp[actifs]).mean(axis=1), label=titre)
        ax.set(xlabel="Fréquence (Hz)", ylabel="Densité spectrale normalisée par région",
               title="BOLD régional · distribution de la puissance")
        ax.legend()
    io.figure(out, f"{prefix}_spectres", tracer)


def tracer_volume(out, nom, volume, projection, n):
    volume = nib.as_closest_canonical(nib.Nifti1Image(volume, projection.atlas.affine)).get_fdata()
    masque = nib.as_closest_canonical(projection.atlas).get_fdata() > 0
    coupes = [np.flatnonzero(np.any(masque, axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
    limite = max(float(np.percentile(np.abs(volume[masque]), 98)), np.finfo(float).eps)

    def tracer(fig, ax):
        ax.remove()
        panes = fig.subplots(1, 3)
        for i, (panel, coupe, label) in enumerate(zip(panes, coupes, ("Sagittale", "Coronale", "Axiale"))):
            k = int(coupe[len(coupe) // 2])
            mm = np.take(masque, k, axis=i).T
            xx = np.take(volume, k, axis=i).T
            carte = panel.imshow(np.ma.array(xx, mask=~mm), cmap="RdBu_r", vmin=-limite, vmax=limite,
                                  origin="lower", interpolation="nearest")
            panel.set_title(label)
            panel.set_axis_off()
        fig.suptitle(f"IRMf synthétique · volume {n // 2 + 1}/{n} (orientation RAS)")
        fig.colorbar(carte, ax=panes, shrink=0.7, label="Amplitude simulée")
    io.figure(out, nom, tracer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=ATLAS_CBIG / f"{STEM_CBIG}_FSLMNI152_2mm.nii.gz",
                        help="NIfTI volumique Schaefer 100 / 7 réseaux")
    parser.add_argument("--lut", type=Path, default=ATLAS_CBIG / f"{STEM_CBIG}.txt",
                        help="Table CBIG des identifiants et noms associée à ce NIfTI")
    parser.add_argument("--source-run", default=SOURCE_RUN, help="RUN du balayage amplitudes_G, sans suffixe sujet")
    parser.add_argument("--solveur", type=Path, default=io.ROOT / "script/audits/balayer_amplitude.pyz")
    parser.add_argument("--run", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--graines", type=int, nargs="+", default=[501])
    parser.add_argument("--variantes", choices=list(VARIANTES), nargs="+", default=list(VARIANTES))
    parser.add_argument("--fwhm-mm", type=float, default=0.0, help="Lissage seul, largeur gaussienne en mm")
    parser.add_argument("--bruit-relatif", type=float, default=0.0, help="Bruit seul, fraction de l’écart-type régional médian")
    args = parser.parse_args()
    if any(not math.isfinite(x) or x < 0 for x in (args.fwhm_mm, args.bruit_relatif)):
        parser.error("Le FWHM et le bruit doivent être finis et positifs ou nuls.")
    if len(set(args.graines)) != len(args.graines) or len(set(args.variantes)) != len(args.variantes):
        parser.error("Chaque graine et chaque variante doivent être indiquées une seule fois.")

    tag = "_".join((io.token(args.source_run), *PILOTE))
    parent = io.stage_dir("11_ajuster_tmfm") / "amplitudes_G" / tag
    manifest = parent / "manifest.json"
    state = io.read_json(manifest)
    design = state["configuration"]
    cfg, model = design["pilote"], design["modele"]
    if state["status"] != "complete" or tuple(cfg[k] for k in ("subject", "session", "version")) != PILOTE:
        parser.error("Fournir un balayage terminé pour sub-0001 / ses-1 / V4.")
    if not set(args.graines) <= set(design["graines_validation"]):
        parser.error("Choisir les graines de validation du balayage source.")

    archive = args.solveur.resolve(strict=True)
    solveur = solver_archive(archive, state)
    x, grid, n, _, noms, files = io.load_inputs(cfg)
    if not np.array_equal(grid, np.arange(n)):
        raise ValueError("Ce premier pilote volumique attend une grille complète de volumes consécutifs.")
    sc, sc_files = solveur.setup(cfg, model, noms)
    files.update(sc_files, fc_reference_z=io.source(cfg, "fc_reference_z"))
    files["cibles_source"] = Path(state["inputs"]["cibles"]["path"])
    for cle, path in files.items():
        cle_source = "cibles" if cle == "cibles_source" else cle
        if io.digest(path) != state["inputs"][cle_source]["sha256"]:
            raise ValueError(f"Entrée empirique ou SC modifiée depuis le balayage : {cle}")
    tr = float(cfg["tr_seconds"])
    cibles = feature_set(x, grid, tr)[0]
    cibles_source = io.read_json(files["cibles_source"])
    if not np.allclose(cibles, [cibles_source[k] for k in TARGETS]):
        raise ValueError("Les cibles empiriques recalculées diffèrent des cibles du balayage.")
    empirical = fc(x)[io.EDGE]
    contrasts = tuple(contraste(empirical, noms, reseau) for reseau in ("Vis", "SomMot"))
    reference_z = io.array_file(files["fc_reference_z"]).copy()
    np.fill_diagonal(reference_z, 0.0)

    atlas, lut = args.atlas.resolve(strict=True), args.lut.resolve(strict=True)
    projecteur = Projection.charger(atlas, lut, noms)
    resultat_path = parent / "data/resultat.json"
    amplitude = float(io.read_json(resultat_path)["amplitude_retenue"])
    tau = float(design["tau_s"])
    historiques_path = parent / "data/simulations.csv"
    with historiques_path.open(encoding="utf-8-sig", newline="") as flux:
        historiques = {(float(line["amplitude"]), int(line["graine"])): line
                       for line in csv.DictReader(flux) if line["phase"] == "validation"}
    exemples_path = parent / "data/exemples.json"
    exemples = {label: parent / "data" / f for f, label in io.read_json(exemples_path).items()}
    variants = [(v, amplitude if v == "tmfm" else 0.0) for v in args.variantes]
    references = {}
    for v, amp in variants:
        for s in args.graines:
            if (amp, s) not in historiques:
                raise ValueError(f"Mesures du rejeu de référence absentes : {v}, graine {s}.")
            label = "MFM fixe" if v == "mfm" else f"tMFM · A={amp:g}"
            fichier = exemples.get(label)
            if fichier is not None and fichier.name.startswith(f"bold_graine_{s}_"):
                references[v, s] = fichier

    volumes = [("projection", 0.0, 0.0)]
    if args.fwhm_mm:
        volumes.append(("lissage", args.fwhm_mm, 0.0))
    if args.bruit_relatif:
        volumes.append(("bruit", 0.0, args.bruit_relatif))
    out = io.OUTPUT / "06_irmf_virtuelle" / "01_pilote" / io.run_dir(cfg, "", args.run).name
    sources = dict(files, atlas=atlas, lut=lut, solveur=archive, manifeste_source=manifest, resultat=resultat_path,
                   statistiques_source=historiques_path, exemples_source=exemples_path, programme=Path(__file__).resolve(),
                   observation=Path(__file__).with_name("observation.py").resolve(),
                   volume=Path(__file__).with_name("volume.py").resolve())
    sources.update({f"bold_reference_{v}_{s}": path for (v, s), path in references.items()})
    reglages = dict(pilote=cfg, modele=model, reference=design["reference"], amplitude_tMFM=amplitude,
                    tau_G_s=tau, variantes=args.variantes, graines=args.graines, volume_conditions=volumes,
                    hrf=dict(pas_s=PAS_TAUX_S, duree_s=DUREE_HRF_S, gamma_shapes=[6, 16], ratio=6,
                             taux_antirepliement_hz=PASSE_BAS_TAUX_HZ, decimation="polyphase Kaiser"),
                    bruit_mesure="Gaussien i.i.d., graine composée [graine neuronale, 13071996]",
                    grille_atlas=dict(forme=projecteur.atlas.shape, affine=projecteur.atlas.affine.tolist()),
                    nibabel=nib.__version__)
    print(out.resolve(), flush=True)
    with io.record(out, "Pilote IRMf virtuelle · Schaefer 100", reglages, sources) as data:
        with (data / "projection_atlas.tsv").open("w", encoding="utf-8", newline="") as flux:
            table = csv.writer(flux, delimiter="\t")
            table.writerow(["colonne_bold_0", "nom", "id_voxel", "n_voxels"])
            table.writerows(zip(range(len(noms)), noms, projecteur.ids, projecteur.effectifs))
        hrf_t, hrf = hrf_canonique(PAS_TAUX_S)
        io.write_table(data / "hrf.csv", ["temps_s", "poids"], zip(hrf_t, hrf))
        io.write_json(data / "cibles_empiriques.json", dict(zip(TARGETS, cibles.tolist())))
        rows = [dict(variante="empirique", graine=None, observation="V4", bruit_sigma=None,
                     **mesures(x, grid, tr, noms, empirical, cibles, contrasts))]
        controles = {}
        for v, amp in variants:
            for graine in args.graines:
                prefix = f"{v}_graine_{graine}"
                print(f"Simulation appariée : {prefix}", flush=True)
                folder = data / prefix
                folder.mkdir()
                params = dict(design["reference"], theta=1 / tau, sigma_ou=amp * np.sqrt(2 / tau))
                bw, hrf_bold, trajectoires = rejouer(solveur.integrate, sc, cfg, model, params, n, graine)
                m_bw = mesures(bw, grid, tr, noms, empirical, cibles, contrasts)
                controles[prefix] = comparer_reference(bw, m_bw, historiques, amp, graine, references.get((v, graine)))
                np.savez_compressed(folder / "trajectoires_50ms.npz", **trajectoires)
                np.save(folder / "bold_butterworth.npy", bw)
                np.save(folder / "bold_hrf.npy", hrf_bold)
                rows.append(dict(variante=v, graine=graine, observation="butterworth", bruit_sigma=0, **m_bw))
                rows.append(dict(variante=v, graine=graine, observation="hrf", bruit_sigma=0,
                                 **mesures(hrf_bold, grid, tr, noms, empirical, cibles, contrasts)))
                figures = {"Empirique V4": x, "Butterworth": bw, "HRF régionale": hrf_bold}
                for condition, fwhm, bruit in volumes:
                    print(f"NIfTI : {prefix} · {condition}", flush=True)
                    path = folder / f"bold_{condition}.nii.gz"
                    sigma = projecteur.ecrire(path, hrf_bold, tr, fwhm=fwhm, bruit=bruit, graine=graine)
                    extrait, apercu = projecteur.extraire(path, n, tr)
                    if condition == "projection":
                        controles[prefix]["ecart_projection_max"] = float(np.max(np.abs(extrait - hrf_bold)))
                        if not np.allclose(extrait, hrf_bold, rtol=1e-6, atol=1e-7):
                            raise ValueError("La projection sans lissage ni bruit ne restitue pas les 100 séries.")
                        tracer_volume(out, f"{prefix}_coupes", apercu, projecteur, n)
                    else:
                        figures["Lissage seul" if fwhm else "Bruit seul"] = extrait
                    np.save(folder / f"bold_{condition}_reextrait.npy", extrait)
                    rows.append(dict(variante=v, graine=graine, observation=condition, bruit_sigma=sigma,
                                     **mesures(extrait, grid, tr, noms, empirical, cibles, contrasts)))
                tracer_matrices(out, prefix, figures, grid, reference_z)
                tracer_spectres(out, prefix, figures, tr)
                io.write_json(data / "controles.json", controles)
                io.write_table(data / "comparaison.csv", list(rows[0]), [row.values() for row in rows])
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
