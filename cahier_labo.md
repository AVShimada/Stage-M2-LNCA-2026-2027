## Monday and Tuesday, 16–17 November 2026

- Read the internship papers on resting-state dynamics, FCD and mechanistic brain twins (Deco et al., 2011; Hansen et al., 2015; Battaglia et al., 2020; Pathak and Battaglia, 2026).
- Attended two meetings and one class.

## Wednesday, 18 November

- Read the cluster’s Slurm documentation.
- Set up the project on the cluster, generated `architecture_projet.txt`, and connected the Git repository to GitHub.

## Thursday, 19 November

- Copied the 1000BRAINS dataset to the cluster and set up the workflow to reproduce the M1 analyses on one subject.
- Selected `sub-0001 / ses-1 / V4` with the Schaefer 100 atlas. Verified 296 BOLD volumes and checked the agreement between the supplied and recalculated static FC.

## Friday, 20 November

- Prepared the visit 1 cognitive CSVs and recovered the original 1000BRAINS metadata files from the cluster (`Demographic_data.csv`, `1000Brains_NP_VarOI_V1_Pseudo.xlsx`, and `cog_scores.mat`). Stored them in `1kBrains/metadonnees/`.
- Computed the V4 FCD with 30-volume windows (267 windows) and extracted the 10 empirical targets for fitting the mechanistic twin.
- Recomputed the V4 FCD with 10-volume windows and a one-volume step (287 windows) to match the M1 settings.
- Plotted the SIFT2 structural connectivity and the V1 and V4 static FC matrices. Used a shared colour scale to compare FC values.
- Compared V1 and V4 FCD on the same scan with identical window settings. The median similarity between non-overlapping windows was 0.1985 for V1 and 0.1440 for V4.

## Tuesday 24 November 2026

- Reorganized the workflow into population analyses, empirical pilot analyses, twin simulations and exports.
- Selected 409 of the 432 participants with a declared second scan. Excluded 23 participants with at least one missing age-appropriate cognitive test. The AKT was required only when applicable.
- Recomputed demographic and cognitive summaries. The cohort included 179 women and 230 men. Mean age at scan 1 was 61.3 years. The median interval estimated from age at each scan was 3.7 years (408 participants with both ages available).
- Ran the imaging workflow on sub-0001, session 1, using all 296 volumes and the Schaefer 100 atlas. Compared V1 and V4, then extracted empirical FC, FCD and the ten dynamic targets.

## Wednesday 25 November 2026

- Completed the pilot graph analyses, including distance, rich club and meta-connectivity modules.
- Calibrated the fixed MFM. Increasing G from 0.05 to 0.75 at sigma = 0.03 reduced mean validation error on the ten dynamic targets from 1.120 to 0.206 across five simulation seeds.
- Examined the static FC discrepancy. Median empirical FC was 0.012 in V1 and 0.388 in V4. After regressing the global signal from both series as a diagnostic, the V1–V4 FC RMSE fell from 0.392 to 0.086. The original denoising steps still need confirmation.

## Thursday 26 November 2026

- Tested time-varying global coupling on the pilot (sub-0001, visit 1, V4). The initial modulation produced near-perfect regional correlations. Tested ten amplitudes from 0 to 0.05 at τ = 10 s, with A = 0 as the fixed MFM reference.
- Selected A = 0.00003 on the fitting seeds. Across five new validation seeds, mean error on the ten dynamic targets fell from 0.224 to 0.191 and static FC RMSE from 0.382 to 0.283. Both improved on all five seeds. Median simulated FC remained below the empirical value (0.188 vs 0.388).
- Applied the same parameters to five additional participants at visit 1, using each participant’s SC, full scan duration and five paired seeds. Mean static FC RMSE fell from 0.417 to 0.319 (−23.6%), improving in all 25 pairs. Mean dynamic-target error fell from 0.283 to 0.271 (−4.3%), improving in 15 of 25 pairs and in the five-seed average for every participant.
- Retained A = 0.00003 as the reference for further testing. The tMFM brought overall FC levels closer to the empirical values, although mean edge-wise FC correlation fell from 0.269 to 0.247. For 10-volume FCD, 3.30–3.38% of simulated off-diagonal values exceeded 0.5, within the empirical range across participants (2.88–4.35%).

## Friday 27 November 2026

- Compared empirical, fixed-MFM and tMFM static FC across 7 within-network and 21 between-network blocks in the five validation participants. The tMFM reduced mean RMSE in all 28 blocks, with improvement in 138 of 140 subject–block comparisons. Mean edge-wise profile correlation decreased in 19 of 28 blocks.
- Within-network FC remained more strongly underestimated than between-network FC (mean bias −0.302 vs −0.197 in Pearson r). The largest residual deficits after correcting for each subject’s global bias were in the limbic–limbic, somatomotor–somatomotor and visual–somatomotor blocks.
- An exploratory hemisphere comparison showed a marked deficit in simulated cross-hemisphere visual and somatomotor FC. The next check is to compare the corresponding raw and normalized SC weights, using the M1 parcel order pending confirmation.

- Compared raw SIFT2 and model-input SC across the same visual and somatomotor links. In both networks, mean interhemispheric weights were lower than within-hemisphere weights for all five participants.
- Tested global signal regression and a first SC reweighting. Regression increased the visual and somatomotor contrast errors in all five participants. Doubling cross-hemisphere weights before column-max normalization reduced both errors in all five.

## Monday 30 November 2026

- Built the virtual fMRI pilot. Convolved the simulated firing rates with a causal hemodynamic response function (HRF), projected the regional BOLD onto the Schaefer 100 atlas in 2 mm MNI space, and verified that parcel averaging recovered the original regional series.
- Compared HRF and Butterworth observation on the same trajectories across five seeds for both models. For the tMFM, HRF reduced static FC RMSE from 0.283 to 0.252 and brought lag-one autocorrelation closer to the empirical value. Error on the ten dynamic targets rose from 0.191 to 0.456, so Butterworth remained the reference for fitting.

## Tuesday 1 December 2026

- Tested 4 mm spatial smoothing and independent voxel noise as separate conditions. Noise set to 5% of the median regional temporal standard deviation had little effect on the pilot seed after parcel averaging. Across five seeds, smoothing reduced tMFM FC RMSE from 0.252 to 0.241 and increased the visual and somatomotor contrast errors by strengthening within-hemisphere FC more than cross-hemisphere FC.
- Increased interhemispheric SC weights in the pilot while keeping the total incoming weight of each region constant. The ×2 setting gave the lowest mean dynamic-target error on the grid, and ×3 gave the lowest static FC RMSE.
- Compared ×1, ×2 and ×3 across the five visit 1 participants. Both reweightings reduced static FC RMSE and brought both contrasts closer to the empirical values in all five participants. Mean dynamic-target error was 0.2713, 0.2720 and 0.2751, respectively. It improved in two participants at each reweighting.
- Refit global coupling G on the pilot for ×1 and ×2. Both selected G = 0.70. On five separate validation seeds, lowering G from 0.75 improved the total dynamic error in four seeds for each weighting, driven by lower recurrence error. At G = 0.70, ×2 reduced FC RMSE from 0.2883 to 0.2802 relative to ×1, with nearly identical dynamic error (0.1930 vs 0.1929).


## Wednesday 2 December 2026

- Compared the two coupling values (G = 0.75 and 0.70) at both interhemispheric SC weights (×1 and ×2) in the five visit 1 participants. Doubling the weights reduced static FC RMSE and improved both interhemispheric contrasts in all five participants at each G. Changing G had little effect on mean error across the ten dynamic targets.
- Inventoried V4 BOLD and SIFT2 SC. Found 926 participants with both inputs at visit 1 and 311 with both inputs at both visits. Selected ten new visit 1 participants across five age strata and compared the two tMFM settings on five seeds each.
- In the ten-participant sample, SC ×2 with G = 0.70 improved static FC RMSE and the visual and somatomotor contrasts in all ten participants relative to SC ×1 with G = 0.75. Mean static FC RMSE fell from 0.2842 to 0.2817. Mean error across the ten dynamic targets rose from 0.2246 to 0.2282.

## Thursday 3 December 2026

- Built a ridge-based AI twin to predict median dFC speed (ν₅₀) from age, SIFT2 SC features, or both. Trained on 908 V4 visit 1 participants and compared predictions with the training mean and both tMFM settings on the ten reserved participants. All methods gave similar MAE, around 0.048.
- Worked on a poster for 4 weeks of internship.

## Friday 4 December 2026

- Ran nested cross-validation on the 908 training participants. Age alone gave the lowest error and reduced MSE by 0.53% relative to the training mean. Adding SC to age increased error relative to age alone.
- Analysed ν₅₀ across 311 paired visits. The Spearman correlation between visits was 0.33, and the median follow-up estimated from the recorded ages was 3.65 years. In 310 participants with follow-up estimates, using visit 1 ν₅₀ alone reduced cross-validated visit 2 MSE by 9.9% relative to the training mean. Adding age and follow-up interval brought the reduction to 10.2%. Adding SC increased error.
- Split each V4 scan into two 148-volume segments. The Spearman correlation for ν₅₀ was 0.41–0.42 within visits and 0.22–0.27 between visits at the same segment positions. Median absolute differences were 0.067 within visits and 0.078 between visits.
- Compared all ten χ and ν percentiles on the same segments. χ₅₀ best preserved participant ranks (mean Spearman ρ = 0.48 within visits and 0.28 between visits). χ₇₅ had smaller absolute differences, and ν₅₀ remained the reference speed measure. Selected these three targets as candidates for the next tMFM fitting comparison.
