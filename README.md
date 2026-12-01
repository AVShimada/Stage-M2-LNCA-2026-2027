# M2 Internship at LNCA · 1000BRAINS

This project studies how structural brain networks shape resting-state functional connectivity and its dynamics in the 1000BRAINS dataset. It uses the Schaefer atlas with 100 cortical parcels and seven networks to compare empirical fMRI with subject-specific mechanistic brain models.

## What the project covers

- **Cohort preparation.** Harmonize demographic and cognitive data, identify participants with a reported follow-up scan, and summarize the 409 participants with complete age-appropriate cognitive tests.
- **Empirical connectivity.** Compare V1 and V4 preprocessing on a pilot scan, then characterize structural connectivity (SC), static functional connectivity (FC), functional connectivity dynamics (FCD), and network organization.
- **Mechanistic twins.** Use individual structural connectomes to fit mean-field models with fixed or time-varying global coupling. Pilot and five-subject experiments examine how interhemispheric coupling affects static FC and its dynamics.
- **Virtual fMRI.** Compare Butterworth filtering with a hemodynamic response function, project simulated BOLD onto a standard atlas, and test the effects of spatial smoothing and measurement noise.

## Repository guide

| What you will find | Where to look |
|---|---|
| Analysis, simulation, and audit scripts | [script/](script/) |
| Run settings, atlas labels and coordinates, and environment notes | [config/](config/) · [atlas/](atlas/) · [env/](env/) |
| Analysis outputs, run documentation, and archived material | [output/](output/) · [archives/](archives/) |
| Lab notebook, reading list, and thesis materials | [cahier_labo.md](cahier_labo.md) · [article_scientifique/](article_scientifique/) · [memoire/](memoire/) |
| Full directory tree | [architecture_projet.txt](architecture_projet.txt) |

## Running the analyses

Analyses run on the lab's computing cluster. The 1000BRAINS inputs are kept in `1kBrains/`, which is excluded from Git. For setup, launch commands, and output locations, see the [1000BRAINS workflow](WORKFLOW_1000BRAINS.md).

Cohort-wide imaging and longitudinal comparisons between scan visits are future steps.
