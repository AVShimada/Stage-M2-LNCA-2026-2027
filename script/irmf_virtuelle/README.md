# Pilote IRMf virtuelle · 1000BRAINS

Ce pilote reprend `sub-0001/ses-1/V4` et le run d’amplitudes `20261126T091953613714Z`. Il observe les mêmes trajectoires de chaque jumeau avec le Butterworth du run d’origine puis avec une réponse hémodynamique causale. Il projette la branche HRF sur l’atlas public Schaefer 100 en FSL MNI152 à 2 mm. La géométrie est celle de l’atlas standard.

## Lancement sur le cluster

Déposer l’archive `maj_irmf_virtuelle.zip` dans la racine du projet. Le run historique, son solveur `script/audits/balayer_amplitude.pyz` et les fichiers d’entrée doivent être accessibles aux chemins du manifeste. Lancer dans une allocation de calcul.

```bash
cd /home/aurelio/Server/Aurelio_Stage_M2 &&
unzip -n maj_irmf_virtuelle.zip &&
"$HOME/.venvs/lnca-1000brains/bin/python" -m pip install -r env/requirements-irmf-virtuelle.txt &&
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$HOME/.venvs/lnca-1000brains/bin/python" script/irmf_virtuelle/pilote.py
```

Par défaut, le script calcule MFM et tMFM pour la graine 501, avec projection directe sans bruit ni lissage. Pour un essai de sensibilité, ajouter `--fwhm-mm 4 --bruit-relatif 0.05`. Cela produit, en plus de la projection directe, **un volume avec lissage seul et un volume avec bruit seul** pour chaque jumeau. Le lissage gaussien est normalisé dans le masque cortical. Le bruit d’observation est gaussien i.i.d. en espace et en temps. Son écart-type vaut ici 5 % de l’écart-type temporel médian des séries régionales HRF de la variante. Cette valeur sert d’hypothèse de test. Un nouveau lancement crée un dossier séparé.

Options disponibles via `--help`. `--variantes tmfm` limite le calcul à une variante. `--graines 501 502 503 504 505` utilise les cinq graines du même run de validation. `--source-run` permet de désigner un autre balayage d’amplitude terminé pour ce pilote, avec l’archive correspondante via `--solveur`.

## Lire les résultats

Les sorties se trouvent dans `output/06_irmf_virtuelle/01_pilote/<RUN>_sub-0001_ses-1_V4/`. Le manifeste identifie le solveur, l’atlas, la graine, les paramètres et les fichiers sources par SHA-256.

| Fichier ou dossier | Contenu |
|---|---|
| `data/controles.json` | Écarts du rejeu Butterworth contre les métriques et, pour la graine 501, les séries archivées. Écart de réextraction après projection directe. |
| `data/comparaison.csv` | Empirique et conditions simulées. RMSE de FC, corrélation des profils, dix cibles FCD/vitesse, contrastes inter moins intra-hémisphériques Vis/SomMot et autocorrélation moyenne au retard d’un TR. |
| `data/projection_atlas.tsv` | Correspondance entre les colonnes BOLD, les noms, les IDs voxels et le nombre de voxels par parcelle. |
| `data/<variante>_graine_<graine>/trajectoires_50ms.npz` | Taux neuronaux bruts échantillonnés à 50 ms, taux avec anti-repliement utilisés pour la HRF, G(t) et grille en secondes. Les temps négatifs correspondent au transitoire. |
| `data/<variante>_graine_<graine>/bold_projection.nii.gz` | Volume synthétique `91 × 109 × 91 × 296`, avec TR de 2 s et affine de l’atlas. Les séries réextraites sont enregistrées en `.npy`. |
| `figures/` | Comparaisons FC et FCD, spectres normalisés, coupes du NIfTI. La figure FCD utilise 10 volumes et le fitting historique des cibles conserve ses fenêtres à 60 s. |
| `logs/run.log` | Progression du rejeu et des exports. |

Le simulateur conserve son pas neuronal de 1 ms. La branche HRF travaille à 50 ms après passe-bas antirepliement à 4 Hz. La HRF est une différence de deux gamma inspirée de [SPM](https://github.com/spm/spm/blob/main/spm_hrf.m), normalisée en somme. Après convolution, la décimation au TR applique un filtre polyphasé. Le TR de 2 s, les volumes consécutifs et l’ordre SC/BOLD restent les hypothèses du manifeste historique. Les simulations et les extraits par sujet restent sur le cluster.
