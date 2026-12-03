# Verification record

Last updated: 3 December 2026.

## Completed

- Python compilation and Ruff checks (`ruff check src tests scripts`) passed.
- 42 automated tests (`pytest -q`) passed.
- Tests cover configuration, unit conversion, spatial extraction, ERA5-Land
  accumulation decoding, stable ocean masks, download retries, missing-data
  safeguards, target construction, sequence isolation, model refitting,
  calibration (point estimates and calendar-year-clustered 95% CIs across all
  learned models), event metrics (overlap, nominal pre-onset matching,
  false-alarm spells and durations, exact threshold handling), common-year
  joint seed-mean block-bootstrap intervals, Average Precision naming, grouped
  permutation importance, rolling folds, and figures.
- The complete 1981-2023 master and labelled datasets were built from the
  configured public products (`configs/default.yaml`).
- **Run-by-run provenance lineage (`outputs/metadata/**/experiment.json`):**
  - Primary holdout (`experiment.json`) and rolling-origin (`fold_1`..`fold_4`)
    runs trained at commit `611d0c2` (8 August 2026).
  - Streamflow and imbalance ablations (`no_streamflow`, `with_streamflow`,
    `imbalance_none`, `imbalance_pos_weight`, `imbalance_focal`,
    `imbalance_sampler`) trained at commit `b44de4e` (9 August 2026).
  - Predictor-lineage, seasonality-only, and hyperparameter-regime ablations
    (`configs/ablation_*.yaml`: `seasonality_only`, `no_era5_runoff`,
    `no_era5_soil`, `meteorological_only`, `era5_only`, `nasa_only`,
    `hp_regularized`, `hp_highcap`) executed on 3 December 2026 over the
    identical derived parquet/label inputs (metadata recorded base commit
    `45b2e98` prior to revision commit `b7a9c88`, matching published revision
    source SHA-256 digests).
- Threshold-sensitive diagnostics, event catalogs, common-year joint seed-mean
  bootstrap intervals (`event_uncertainty_summary.csv`), common-date seasonality
  checks (`seasonality_common_date_comparison.csv`), and calibration diagnostics
  across all seven learned models were regenerated from saved predictions via
  `scripts/regenerate_analysis.py --skip-importance --skip-paired --skip-figures`.
  `outputs/metadata/postprocessing.json` records SHA-256 checksums for all
  `configs/*.yaml`, derived parquet/label files, saved predictions, post-
  processing sources, and generated CSV tables.
- Tables consistently report Average Precision (AP), matching `average_precision_score`.
- Random Forest grouped permutation importance was generated on the late
  validation block with and without current GloFAS discharge (5 seeds, 10 repeats).
- The software is licensed under the MIT License (`LICENSE`). Prior public
  Zenodo software deposits correspond to GitHub tag `v1.0.0`
  (`f288a58`, `10.5281/zenodo.21901385`) and `v1.1.0` (`45b2e98`,
  `10.5281/zenodo.21906343`).
- The tracked release contains no CDS credentials, raw data, local environment,
  generated models, or machine-specific paths.

One NetCDF test emits a binary-compatibility warning in the current local
environment. The test passes, but final numerical runs should use a clean
environment created from `requirements.txt`.

## Remaining release decisions & scientific scope

- Tag the final post-revision GitHub release and link its Zenodo version DOI in
  `Section 2.13`, `Declarations (Code availability)`, and `Response_to_Reviewers`
  once archived;
- independently validate the GloFAS proxy against suitable gauge observations
  if such data become available (observed BWDB gauge records were not acquired in
  this project);
- maintain exact nominal calendar-date pre-onset terminology (`target_date - h <
  event_start`) without claiming real-time forecast data readiness or operational
  lead;
- retain the proxy-target limitation and regional ERA5-Land domain limitation
  (cosine-latitude box covering 1.70% of the equal-area mapped HydroBASINS
  catchment, `952,500.5 km²`, or `5.28%` box overlap with the polygon).

Run the automated release audit with:

```bash
python scripts/check_publication_readiness.py
```
