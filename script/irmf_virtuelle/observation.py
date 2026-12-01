"""Rejouer le solveur du pilote et observer les mêmes trajectoires de deux façons."""

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt
from scipy.stats import gamma


PAS_TAUX_S = 0.05
PASSE_BAS_TAUX_HZ = 4.0
DUREE_HRF_S = 32.0
LOT_SOLVEUR = 4096


def hrf_canonique(pas):
    """Différence de deux gamma causales, normalisée à gain statique unitaire."""
    temps = np.arange(round(DUREE_HRF_S / pas) + 1) * pas
    noyau = gamma.pdf(temps, a=6) - gamma.pdf(temps, a=16) / 6
    return temps, noyau / noyau.sum()


def rejouer(integrate, sc, cfg, model, params, n_volumes, graine):
    """Réutiliser le noyau et le même découpage des tirages que jumeau.simulate."""
    dt, tr = model["dt_seconds"], cfg["tr_seconds"]
    pas_volume = round(tr / dt)
    pas_taux = round(PAS_TAUX_S / dt)
    transitoire = round(model["burn_seconds"] / dt)
    if model["global_signal_regression"] or model["observation_band_hz"]:
        raise ValueError("Le pilote de référence est attendu sans GSR ni filtre post-TR.")
    if (pas_taux < 1 or not np.isclose(pas_taux * dt, PAS_TAUX_S)
            or pas_volume % pas_taux or transitoire % pas_volume
            or transitoire * dt < DUREE_HRF_S):
        raise ValueError("La grille à 50 ms doit diviser le TR, avec un transitoire aligné d’au moins 32 s.")

    noms_fixes = ("tau_s", "gamma", "J_N", "I0", "w", "a", "b", "d")
    fixes = np.array([params.get(k, model["fixed"][k]) for k in noms_fixes], dtype=float)
    g = params["G"]
    parametres = np.array([g, params["sigma"], params["theta"], params["sigma_ou"]], dtype=float)
    if not np.isfinite(parametres).all() or (parametres < 0).any():
        raise ValueError("Paramètres G/OU non valides dans le run de référence.")
    plafond = float("inf") if model["ou_ceiling"] is None else float(model["ou_ceiling"])
    par_pas = model["neural_noise_convention"] == "per_step"
    rng = np.random.default_rng(graine)
    etat = np.full(len(sc), 0.1)
    filtre_bw = butter(4, model["lowpass_hz"], fs=1 / dt, output="sos")
    filtre_taux = butter(4, PASSE_BAS_TAUX_HZ, fs=1 / dt, output="sos")
    zi_bw = np.zeros((len(filtre_bw), 2, len(sc)))
    zi_taux = np.zeros((len(filtre_taux), 2, len(sc)))
    bw, bruts, antireplies, couplage = [], [], [], []
    n_pas = transitoire + n_volumes * pas_volume

    for debut in range(0, n_pas, LOT_SOLVEUR):
        taille = min(LOT_SOLVEUR, n_pas - debut)
        bruit = rng.standard_normal((taille, len(sc)))
        bruit_g = rng.standard_normal(taille)
        trace_g = np.empty(taille)
        taux, g = integrate(etat, g, bruit, bruit_g, sc, dt, fixes, parametres, plafond, par_pas, trace_g)
        bw_filtre, zi_bw = sosfilt(filtre_bw, taux, axis=0, zi=zi_bw)
        taux_filtre, zi_taux = sosfilt(filtre_taux, taux, axis=0, zi=zi_taux)
        indice = np.arange(debut, debut + taille) - transitoire
        au_tr = (indice >= 0) & (indice % pas_volume == 0)
        a_50ms = indice % pas_taux == 0
        bw.append(bw_filtre[au_tr])
        bruts.append(taux[a_50ms])
        antireplies.append(taux_filtre[a_50ms])
        couplage.append(trace_g[a_50ms])

    taux = np.concatenate(antireplies)
    coupure = transitoire // pas_taux
    _, hrf = hrf_canonique(PAS_TAUX_S)
    # Le centrage sur la moyenne du transitoire limite le remplissage artificiel
    # au début de la convolution. fftconvolve fournit une convolution causale.
    centrees = taux - taux[:coupure].mean(axis=0)
    convoluees = fftconvolve(centrees, hrf[:, None], axes=0)[:len(taux)]
    stride = pas_volume // pas_taux
    bold_hrf = resample_poly(convoluees, 1, stride, axis=0, padtype="edge")[transitoire // pas_volume:]
    bold_bw = np.concatenate(bw)
    forme = (n_volumes, len(sc))
    if bold_bw.shape != forme or bold_hrf.shape != forme:
        raise RuntimeError(f"Grilles BOLD incohérentes : {bold_bw.shape}, {bold_hrf.shape}, attendu {forme}.")
    return bold_bw, bold_hrf, dict(
        temps_s=(np.arange(len(taux)) - coupure) * PAS_TAUX_S,
        taux_bruts_echantillonnes_hz=np.concatenate(bruts),
        taux_avant_hrf_antireplies_hz=taux,
        G=np.concatenate(couplage),
    )
