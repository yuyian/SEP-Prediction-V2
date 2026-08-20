# SEP-Prediction-V2

Enhanced operational prediction of solar energetic particle (SEP) events using multi-source solar drivers (active regions, flares, CMEs, proton flux, X-rays) and a stratified multi-task neural model (SEPNET-PRISM).

## Repository layout

```
SEP-Prediction-V2/
├── Pycode/                    # Python training & inference pipeline
├── Rcode/                       # R feature engineering & aggregation
├── Rcode/Dataset_Preprocessing/ # Raw → fused feature tables
├── Features-1986-2025/          # Raw and processed CSV feature stores
└── Data/                        # Model-ready tables (RData, rolling windows, outputs)
```

Large CSV/RData files are tracked with **Git LFS** where applicable. Files over GitHub’s 2 GB LFS limit (e.g. full GOES-XRS raw archives) should be kept locally or hosted externally; see `.gitignore`.

---

## External data: SEP event list (CLEAR Benchmark)

Ground-truth SEP event times used for labels (`OSEP_label`, `GSEP_label`, `Future_OSEP_label`, etc.) come from the **CLEAR Benchmark Dataset v1.0**, produced with [FetchSEP](https://github.com/ktindiana/fetchsep) for the CLEAR Space Weather Center of Excellence.

| Item | Detail |
|------|--------|
| **File** | `GOES_integral_PRIMARY.1986-02-03.2025-09-10_sep_events.csv` |
| **Source release** | [CLEAR Benchmark v1.0](https://github.com/ktindiana/fetchsep/releases/tag/CLEAR_Benchmark_v1.0) |
| **Place in repo** | Repository root (same directory as `README.md`) — required by `Rcode/Data_Aggregation.R` |
| **Coverage** | GOES integral primary instrument, 1986-02-03 through 2025-09-10 |
| **Used for** | Operational (10 pfu) and general (1e-06 pfu) SEP start/end times per 24 h window |

**Download:** open the [CLEAR Benchmark v1.0 release assets](https://github.com/ktindiana/fetchsep/releases/tag/CLEAR_Benchmark_v1.0), download the benchmark bundle, and copy `GOES_integral_PRIMARY.1986-02-03.2025-09-10_sep_events.csv` into the project root before running `Data_Aggregation.R`.

**Citation:** cite the CLEAR Benchmark / FetchSEP work when publishing results that use this catalogue (see the [fetchsep repository](https://github.com/ktindiana/fetchsep) for author guidance).

---

## End-to-end workflow

| Step | Component | Output |
|------|-----------|--------|
| 0 | [CLEAR Benchmark v1.0](https://github.com/ktindiana/fetchsep/releases/tag/CLEAR_Benchmark_v1.0) SEP list → repo root | `GOES_integral_PRIMARY.1986-02-03.2025-09-10_sep_events.csv` |
| 1 | `Pycode/fetch_solar_data.ipynb` | Raw CSVs under `Features-1986-2025/` |
| 2 | `Rcode/Dataset_Preprocessing/*.R` | Fused catalogues (SMHARP, CME, GOES flux, XRS, …) |
| 3 | `Rcode/All_features_RData.R` | `Data/All_features.RData` |
| 4 | `Rcode/Data_Aggregation.R` (needs SEP CSV at repo root) | `Data/rolling_combinded_seq_24hours.csv` |
| 5 | `Pycode/Main_Operational_SEP.py` | Trained MTM, metrics, prediction CSVs in `Data/` |
| (optional) | `Rcode/Feature_Importance.R` | `Data/Feature_imp2.csv` |

---

## Python (`Pycode/`)

### Main script (entry point)

| File | Role |
|------|------|
| **`Main_Operational_SEP.py`** | **Main conduct file.** End-to-end stratified operational SEP pipeline: loads `Data/rolling_combinded_seq_24hours.csv`, applies row filters and train/val/test splits, runs Optuna hyperparameter search, trains the MTM (LSTM hybrid) with optional tree-teacher guidance, calibrates classification thresholds, and writes prediction CSVs plus a run log under `Data/`. Configure runs via `PIPELINE_USER_CONFIG` at the top of the file or CLI flags (`--seed`, `--seed-sweep`, `--split-json`). |

**Example:**

```bash
cd Pycode
python Main_Operational_SEP.py
python Main_Operational_SEP.py --seed 42
python Main_Operational_SEP.py --seed-sweep 7,13,26,42,73
```

**Primary input:** `Data/rolling_combinded_seq_24hours.csv` (built by `Rcode/Data_Aggregation.R`).

---

### Helper modules

| File | Role |
|------|------|
| **`multitask_model.py`** | Core MTM implementation: LSTM architecture, multi-task loss (regression + classification per predictor prefix), training/evaluation loops, feature selection, threshold/temperature calibration, and metric reporting. |
| **`optuna_mtm_stratified.py`** | Optuna objective factory for MTM (`create_mtm_optuna_objective`): tunes hyperparameters on validation metrics only. |
| **`split_helpers.py`** | Stratified random train/test split and validation holdout inside the training pool (`split_train_test`, `split_fit_val`). |
| **`export_stratified_predictions.py`** | Formats and exports mopdel test predictions (calibrated vs uncalibrated class labels, multi-repeat long tables). |
| **`tree_teacher_guidance.py`** | Optional XGBoost / Random Forest “teacher” models for meta-features and distillation into the model; validation-only backend selection. |
| **`xgb_guidance_policy.py`** | Heuristic policy for when and how strongly to use tree-teacher guidance, based on fit/val diagnostics. |

`Main_Operational_SEP.py` imports these modules; you normally do not run them standalone.

---

### Solar data download

| File | Role |
|------|------|
| **`fetch_solar_data.ipynb`** | **Data acquisition notebook.** Downloads or queries upstream solar data and writes raw CSVs into `Features-1986-2025/` (paths configurable per function). Typical sources: |

- **SHARP** / **SMARP** — HMI active-region parameters (drms)
- **GOES flares** — HEK flare list (`flare_raw.csv`)
- **GOES XRS** — soft X-ray flux, multi-satellite (`goes_xrs_raw.csv`, per-satellite files)
- **GOES >10 MeV proton flux** — HAPI (`goes_10mev_flux_raw.csv`)
- **OMNI** — >10 MeV proton flux, 5-min (`omni_gt10_flux_5min_raw.csv`)
- **DONKI** / **CDAW** — CME catalogues (`donki_cme_raw.csv`, `cdaw_cme_raw.csv`)

Run cells for the time range you need, then run the R preprocessing scripts below.

**Dependencies (Python):** `torch`, `pandas`, `numpy`, `scikit-learn`, `optuna`, `xgboost`, `drms`, `sunpy`, `parfive`, `requests`, …

---

## R (`Rcode/`)

### Top-level scripts

| File | Description |
|------|-------------|
| **`All_features_RData.R`** | Loads fused feature CSVs from `Features-1986-2025/` (SMHARP, flares, CME, proton flux, XRS, SEP labels, etc.), harmonises timestamps and column types, and saves a single R workspace: **`Data/All_features.RData`**. |
| **`Data_Aggregation.R`** | Builds **24-hour rolling windows** from `All_features.RData` and the CLEAR SEP catalogue (`GOES_integral_PRIMARY.1986-02-03.2025-09-10_sep_events.csv` at repo root). Each row is one UTC day with past-24h summaries (min/max/mean) of drivers and next-24h SEP / flux targets (`OSEP_label`, `Future_OSEP_label`, …). Writes **`Data/rolling_combinded_seq_24hours.csv`** — the main input to the Python pipeline. |
| **`Feature_Importance.R`** | Exploratory analysis: repeated stratified 5-fold CV with a balanced Random Forest on `rolling_combinded_seq_24hours.csv` (future OSEP label), reporting mean decrease in accuracy (MDA). Outputs **`Data/Feature_imp2.csv`** and importance plots. |

Set `REPO_ROOT` at the top of each script if your clone is not at `~/pphd-files/SEP-Prediction-V2`.

---

### Dataset preprocessing (`Rcode/Dataset_Preprocessing/`)

Run after raw data are in `Features-1986-2025/`. Suggested order:

| Script | Description | Main output(s) |
|--------|-------------|----------------|
| **`GOES-Sats_Fusion.R`** | Stitches multi-satellite GOES **>10 MeV proton flux** and **XRS (0.1–0.8 nm)** onto a 5-minute grid using primary-instrument intervals from `GOES_Primary_Secondary_Status.csv`. | `GOES-ProtonFlux-Kathryn/Merged_ProtonFlux10.csv`, `GOES-XRS/Merged_XRays.csv` |
| **`XRay-rsb_Impute.R`** | Resamples raw GOES XRS to 5-minute means. | `XRS.csv` |
| **`GOES-HAPI-proton-flux_fusion.R`** | Fills gaps in merged GOES proton flux using HAPI archive values. | `GOESHAPI_ProtonFlux.csv` |
| **`OMNI-HAPI-proton-flux_fusion.R`** | Extends GOES-era HAPI flux backward in time using OMNI via a linear model on overlapping 5-min data. | `OMNIHAPI_ProtonFlux.csv` |
| **`CDAW_DONKI-fusion.R`** | Fuses CDAW and NASA DONKI CME catalogues: kNN imputation, 24 h event pairing, stepwise regression to predict DONKI parameters from CDAW where both exist. | `CDAWDONKI_CME.csv`, `CDAW_CME.csv` |
| **`sharp-smarp_fusion.R`** | Fuses SHARP (disk-centre) and SMARP (heliographic) active-region parameters: 96-minute window mapping, stepwise models, extended SMARP record back to 1986. | `SMHARP.csv` |

---

## Data directories

| Path | Contents |
|------|----------|
| *(repo root)* | `GOES_integral_PRIMARY.1986-02-03.2025-09-10_sep_events.csv` — SEP labels ([CLEAR Benchmark v1.0](https://github.com/ktindiana/fetchsep/releases/tag/CLEAR_Benchmark_v1.0)) |
| `Features-1986-2025/` | Raw downloads (`*_raw.csv`) and fused feature tables used by R |
| `Data/` | `All_features.RData`, `rolling_combinded_seq_24hours.csv`, model outputs, feature-importance CSVs, pipeline logs |

---

## Quick start (modeling)

1. Download `GOES_integral_PRIMARY.1986-02-03.2025-09-10_sep_events.csv` from [CLEAR Benchmark v1.0](https://github.com/ktindiana/fetchsep/releases/tag/CLEAR_Benchmark_v1.0) into the repo root.
2. Obtain or generate `Data/rolling_combinded_seq_24hours.csv` (R steps 1–4 above).
3. Edit `PIPELINE_USER_CONFIG` in `Main_Operational_SEP.py` (predictor prefixes, row filters, split fractions, seeds).
4. Run:

```bash
cd Pycode
python Main_Operational_SEP.py
```

5. Inspect `Data/*_stratified_*.csv` and `Data/*_analysis_pipeline_log.txt` for predictions and metrics.

---

## Citation & contact
**Yian Yu**, Yang Chen∗, Lulu Zhao, Kathryn Whitman, Ward Manchester, and Tamas Gombosi. (2026). Realtime forecasting of solar energetic particle event and proton flux 
using multi-source solar observations and multi-task deep learning. Scientific Report, https://doi.org/10.1038/s41598-026-66110-2

Contact: yianyu@umich.edu
