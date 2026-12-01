"""Projection par parcelle, NIfTI 4D et réextraction avec une mémoire bornée."""

from dataclasses import dataclass
import gzip

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class Projection:
    atlas: nib.Nifti1Image
    masque: np.ndarray
    colonnes: np.ndarray
    ids: tuple
    effectifs: np.ndarray

    @classmethod
    def charger(cls, atlas_path, lut_path, noms):
        atlas = nib.load(atlas_path)
        donnees = np.asarray(atlas.dataobj)
        if (donnees.ndim != 3 or not np.isfinite(donnees).all()
                or not np.equal(donnees, np.rint(donnees)).all()):
            raise ValueError("L’atlas doit être une image 3D d’étiquettes entières.")
        correspondance = {}
        for ligne in lut_path.read_text(encoding="utf-8-sig").splitlines():
            champs = ligne.split("#", 1)[0].split()
            if champs and int(champs[0]) > 0:
                identifiant, nom = int(champs[0]), champs[1]
                if nom in correspondance or identifiant in correspondance.values():
                    raise ValueError("Identifiant ou nom de région en double dans la LUT.")
                correspondance[nom] = identifiant
        if set(correspondance) != set(noms):
            manquants = sorted(set(noms) - set(correspondance))
            raise ValueError(f"LUT et colonnes BOLD incompatibles. Labels BOLD absents de la LUT : {manquants}")
        ids = tuple(correspondance[nom] for nom in noms)
        if set(np.unique(donnees)) != {0, *ids}:
            raise ValueError("Les IDs du NIfTI doivent correspondre à la LUT plus le fond 0.")
        if atlas.header.get_xyzt_units()[0] != "mm" or not np.isfinite(atlas.affine).all():
            raise ValueError("L’atlas doit avoir une affine finie et une unité spatiale en mm.")
        masque = donnees != 0
        position = {identifiant: i for i, identifiant in enumerate(ids)}
        colonnes = np.array([position[int(v)] for v in donnees[masque]], dtype=np.intp)
        return cls(atlas, masque, colonnes, ids, np.bincount(colonnes, minlength=len(ids)))

    def ecrire(self, path, regional, tr, *, fwhm=0.0, bruit=0.0, graine=0):
        forme = self.masque.shape
        rng = np.random.default_rng([graine, 13071996])
        bruit_abs = float(bruit * np.median(regional.std(axis=0)))
        if bruit and not bruit_abs > 0:
            raise ValueError("Le signal régional est trop constant pour calibrer le bruit de mesure.")
        header = nib.Nifti1Image(np.empty((1, 1, 1), dtype=np.float32), self.atlas.affine).header
        header.set_data_shape((*forme, len(regional)))
        zooms = self.atlas.header.get_zooms()
        header.set_zooms((*zooms, tr))
        header.set_xyzt_units("mm", "sec")
        header.set_slope_inter(1.0, 0.0)
        header.set_data_offset(352)
        header["descrip"] = b"1000BRAINS - simulated parcel BOLD"
        if fwhm:
            sigma = fwhm / (np.sqrt(8 * np.log(2)) * np.asarray(zooms))
            support = gaussian_filter(self.masque.astype(np.float32), sigma, mode="constant")[self.masque]

        # L’écriture séquentielle évite d’allouer le NIfTI 4D complet en RAM.
        # NIfTI stocke x comme indice le plus rapide, puis y, z et t.
        with gzip.open(path, "wb", compresslevel=3) as flux:
            header.write_to(flux)
            flux.write(b"\0" * (int(header.get_data_offset()) - flux.tell()))
            volume = np.zeros(forme, dtype=header.get_data_dtype())
            for point in regional:
                volume[self.masque] = point[self.colonnes]
                if fwhm:
                    lisse = gaussian_filter(volume, sigma, mode="constant")
                    volume[self.masque] = lisse[self.masque] / support
                if bruit:
                    volume[self.masque] += bruit_abs * rng.standard_normal(len(self.colonnes))
                flux.write(volume.tobytes(order="F"))
        return bruit_abs

    def extraire(self, path, n, tr):
        """Relire le NIfTI exporté, volume après volume, dans l’ordre sur disque."""
        image = nib.load(path)
        if (image.shape != (*self.masque.shape, n)
                or image.header.get_xyzt_units() != ("mm", "sec")
                or not np.allclose(image.affine, self.atlas.affine)
                or not np.allclose(image.header.get_zooms(), (*self.atlas.header.get_zooms(), tr))):
            raise ValueError("Le NIfTI exporté ne correspond pas à la grille attendue.")
        proxy = image.dataobj
        volume_octets = int(np.prod(self.masque.shape)) * proxy.dtype.itemsize
        regional = np.empty((n, len(self.ids)), dtype=float)
        apercu = None
        with gzip.open(path, "rb") as flux:
            flux.seek(proxy.offset)
            for i in range(n):
                donnees = flux.read(volume_octets)
                if len(donnees) != volume_octets:
                    raise ValueError(f"NIfTI incomplet au volume {i}.")
                vol = np.frombuffer(donnees, dtype=proxy.dtype).reshape(self.masque.shape, order="F")
                valeurs = vol[self.masque] * proxy.slope + proxy.inter
                if not np.isfinite(valeurs).all() or np.any(vol[~self.masque] != 0):
                    raise ValueError(f"Signal non fini ou hors masque au volume {i}.")
                regional[i] = np.bincount(self.colonnes, weights=valeurs) / self.effectifs
                if i == n // 2:
                    apercu = vol
            if flux.read(1):
                raise ValueError("Le NIfTI contient plus de données que le nombre annoncé de volumes.")
        return regional, apercu
