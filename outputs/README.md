# Generated outputs

The pipeline creates:

- `figures/`: PDF, EPS, 600-dpi PNG, and 600-dpi TIFF figures.
- `gis/`: study points and data-domain GeoJSON files.
- `metadata/`: provenance, thresholds, software versions, and experiment settings.
- `models/`: fitted scalers, classical estimators, and neural checkpoints.
- `predictions/`: date-aligned test predictions.
- `tables/`: detailed metrics, event performance, summaries, uncertainty
  intervals, paired comparisons, and grouped permutation importance.

`metadata/postprocessing.json` records SHA-256 digests for all `configs/*.yaml`
files, derived processed datasets (`master_daily.parquet`, `labeled_daily.parquet`,
`high_flow_labels.json`), source prediction parquet files, training-run Git
commits (`experiment_commit_lineage`), post-processing source files, and every
regenerated table (including `event_uncertainty_summary.csv` and
`seasonality_common_date_comparison.csv`) produced by
`scripts/regenerate_analysis.py`.

To verify or reproduce every artifact from public raw sources (`DATASETS.md`) on a
clean machine:
1. Retrieve ERA5-Land and GloFAS inputs via `scripts/download_*.py` and build
   the aligned dataset (`scripts/build_dataset.py --offline`,
   `scripts/create_high_flow_labels.py --target-source glofas_proxy`).
2. Run main training (`scripts/train_evaluate.py`), rolling-origin validation
   (`scripts/rolling_origin_validate.py`), and all `configs/ablation_*.yaml` and
   streamflow/imbalance CLI ablations.
3. Run `scripts/regenerate_analysis.py` and `scripts/check_publication_readiness.py`
   and compare output CSV and `postprocessing.json` digests against the archived
   manifest.

All default outputs evaluate a GloFAS-modelled high-flow proxy. They are not
evidence of gauge-validated flood occurrence or operational warning skill. The
configured ERA5-Land predictors are regional box averages rather than
full-upstream, catchment-weighted aggregates.

`metadata/postprocessing.json`, `tables/event_uncertainty_summary.csv`, and
`tables/seasonality_common_date_comparison.csv` (alongside this `outputs/README.md`
guide) are committed to the public `main` branch. Remaining generated figures,
large Parquet predictions, fitted model checkpoints, and intermediate CSV/ablation
folders stay ignored in `.gitignore` due to repository size limits and are
deterministically reproducible from public raw sources using the documented
pipeline commands and published SHA-256 verification digests.
