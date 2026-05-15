#!/usr/bin/env python3
"""
Stratified operational SEP pipeline: MTM (LSTM hybrid) with threshold + temperature calibration.
User knobs: PIPELINE_USER_CONFIG, or CLI --split-json / --seed / --seed-sweep.
Export CSV names: {PREDICTOR_PREFIXES tag}_{SPLIT_MODE}_{TEMPORAL_VAL_HOLDOUT}_stratified_<rest>.csv
Run log: stdout/stderr are also copied to Data/<tag>_<SPLIT_MODE>_<TEMPORAL_VAL_HOLDOUT>_<seed>_analysis_pipeline_log.txt
"""

import atexit
import subprocess
import sys
from pathlib import Path
_PYCODE = Path(__file__).resolve().parent
if str(_PYCODE) not in sys.path:
    sys.path.insert(0, str(_PYCODE))

from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import torch
import numpy as np
import optuna
from optuna_mtm_stratified import create_mtm_optuna_objective

base = Path(__file__).resolve().parent.parent
file = base / "Data" / "rolling_combinded_seq_24hours.csv"

df = pd.read_csv(file)

# Optional: df.columns, df.head(), df["window_begin"].min()
label_cols = [c for c in df.columns if c.endswith("_label")]
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

exclude = {  "Flare_num","DONKICME_num","CDAWCME_num", }

# =============================================================================
# Pipeline user config — edit here; optional CLI overrides when run as __main__
# =============================================================================
PIPELINE_USER_CONFIG = {
    "ROW_FILTER": {
        # "DONKICME_label": 1,
        "SHARP_label": 1,
        "Flare_label": 1,
    },
    "PREDICTOR_PREFIXES":("Flare_","ProtonFlux_","SHARP_"), # "DONKICME_", "SHARP_AR_","Flare_log_Strength_","ProtonFlux_", "XRSB_"
    "EXCLUDE_SHARP_AR_PREFIX": "SHARP_AR_",# "SHARP_AR_", None,
    # Stratified random train/test, then stratified val holdout inside train pool (see split_helpers.split_fit_val).
    "SPLIT_CFG": {
        "SPLIT_MODE": "random_iid",
        "RANDOM_TEST_FRAC": 0.20,
        "RANDOM_VAL_FRAC_OF_TRAIN": 0.25,
    },
    # Random seed for numpy/torch/python and Optuna (overridable with CLI --seed).
    "SEED": 42,
    # Multi-seed: non-empty list re-runs this script as subprocesses (one full train per seed), then exits.
    # Keep [] for a single in-process run using SEED above. Example multi-run: [7, 13, 26, 42, 73]
    "SEED_SWEEP": [7, 13, 26, 42, 73],
}


def _init_eval_and_split_from_cli():
    """Set SPLIT_CFG from PIPELINE_USER_CONFIG; apply argparse when __main__ (analysis split only)."""
    global SPLIT_CFG, GLOBAL_SEED, SEED_SWEEP, _SEED_SWEEP_CHILD, _CLI_SPLIT_JSON_PATH
    import json as _json

    SPLIT_CFG = dict(PIPELINE_USER_CONFIG["SPLIT_CFG"])
    GLOBAL_SEED = int(PIPELINE_USER_CONFIG.get("SEED", 42))
    _seed_sweep_cfg = PIPELINE_USER_CONFIG.get("SEED_SWEEP", [])
    SEED_SWEEP = [int(x) for x in _seed_sweep_cfg] if _seed_sweep_cfg else []
    _SEED_SWEEP_CHILD = False
    _CLI_SPLIT_JSON_PATH = None
    if __name__ != "__main__":
        return
    import argparse

    def _parse_seed_sweep(s: str):
        s = str(s).strip()
        if s == "":
            return []
        return [int(x.strip()) for x in s.split(",") if x.strip()]

    ap = argparse.ArgumentParser(description="Stratified operational SEP MTM pipeline (LSTM + calibration).")
    ap.add_argument(
        "--split-json",
        default=None,
        help="Optional JSON file merged into SPLIT_CFG (same keys as SPLIT_CFG dict).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=GLOBAL_SEED,
        help="Override random seed (default: PIPELINE_USER_CONFIG['SEED']).",
    )
    ap.add_argument(
        "--seed-sweep",
        type=str,
        default=",".join(str(s) for s in SEED_SWEEP) if SEED_SWEEP else "",
        help="Comma-separated seeds (e.g. 7,13,42). Empty: one run with --seed only. Non-empty: spawn one child per seed (parent exits after sweep).",
    )
    ap.add_argument(
        "--_seed-sweep-child",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = ap.parse_args()
    GLOBAL_SEED = int(args.seed)
    SEED_SWEEP = _parse_seed_sweep(args.seed_sweep)
    _SEED_SWEEP_CHILD = bool(args._seed_sweep_child)
    _CLI_SPLIT_JSON_PATH = str(args.split_json) if args.split_json else None
    if args.split_json:
        p = Path(args.split_json)
        SPLIT_CFG.update(_json.loads(p.read_text(encoding="utf-8")))


_init_eval_and_split_from_cli()


def _maybe_run_seed_sweep_then_exit():
    if __name__ != "__main__":
        return
    if _SEED_SWEEP_CHILD:
        return
    if not SEED_SWEEP:
        return
    import time as _time

    print(f"[seed_sweep] Running {len(SEED_SWEEP)} seeds: {SEED_SWEEP}")
    _base_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--seed-sweep", "",
        "--_seed-sweep-child",
    ]
    if _CLI_SPLIT_JSON_PATH:
        _base_cmd.extend(["--split-json", _CLI_SPLIT_JSON_PATH])

    _rows = []
    for _s in SEED_SWEEP:
        _cmd = [*_base_cmd, "--seed", str(int(_s))]
        print(f"\n[seed_sweep] >>> seed={_s} | cmd: {' '.join(_cmd)}")
        _t0 = _time.perf_counter()
        _rc = subprocess.run(_cmd).returncode
        _dt = _time.perf_counter() - _t0
        _rows.append({"seed": int(_s), "exit_code": int(_rc), "elapsed_sec": round(_dt, 2)})
        print(f"[seed_sweep] <<< seed={_s} done | exit_code={_rc} | elapsed_sec={_dt:.2f}")

    print("\n[seed_sweep] Summary")
    for _r in _rows:
        print(f"  seed={_r['seed']:>4d}  exit_code={_r['exit_code']}  elapsed_sec={_r['elapsed_sec']:.2f}")

    _all_ok = all(_r["exit_code"] == 0 for _r in _rows)
    raise SystemExit(0 if _all_ok else 1)


_maybe_run_seed_sweep_then_exit()

# Rows: SHARP + flare; predictors SHARP_* and Flare_*; operational SEP = Future_OSEP_label.
_row_mask = pd.Series(True, index=df.index)
for _col, _val in PIPELINE_USER_CONFIG["ROW_FILTER"].items():
    _row_mask &= df[_col] == _val
filtered_df = df.loc[_row_mask].copy()

_prefs = PIPELINE_USER_CONFIG["PREDICTOR_PREFIXES"]
_ar_pref = PIPELINE_USER_CONFIG.get("EXCLUDE_SHARP_AR_PREFIX") or ""
predictors = [
    col
    for col in filtered_df.columns
    if col.startswith(_prefs)
    and (not _ar_pref or not col.startswith(_ar_pref))
    and col not in label_cols
    and col not in exclude
]


def _predictor_prefixes_output_tag(prefixes: tuple) -> str:
    """Filesystem-safe stem from PREDICTOR_PREFIXES, e.g. SHARP_Flare_ProtonFlux_XRSB."""
    parts: list[str] = []
    for p in prefixes:
        s = str(p).rstrip("_")
        s2 = "".join(c if (c.isalnum() or c in "_-") else "_" for c in s).strip("_")
        while "__" in s2:
            s2 = s2.replace("__", "_")
        if s2:
            parts.append(s2)
    return "_".join(parts) if parts else "features"


STRATIFIED_EXPORT_TAG = _predictor_prefixes_output_tag(tuple(_prefs))


def _split_mode_slug() -> str:
    sm = str(SPLIT_CFG.get("SPLIT_MODE", "unknown"))
    sm_safe = "".join(c if (c.isalnum() or c in "_-") else "_" for c in sm).strip("_")
    while "__" in sm_safe:
        sm_safe = sm_safe.replace("__", "_")
    return sm_safe or "unknown"


def _temporal_val_holdout_slug() -> str:
    hv = str(SPLIT_CFG.get("TEMPORAL_VAL_HOLDOUT", "random"))
    hv_safe = "".join(c if (c.isalnum() or c in "_-") else "_" for c in hv).strip("_")
    while "__" in hv_safe:
        hv_safe = hv_safe.replace("__", "_")
    return hv_safe or "unknown"


def _seed_slug() -> str:
    return f"seed{int(GLOBAL_SEED)}"


class _TeeTextStream:
    __slots__ = ("_a", "_b")

    def __init__(self, a, b):
        self._a, self._b = a, b

    def write(self, data):
        self._a.write(data)
        self._b.write(data)
        self._a.flush()
        self._b.flush()

    def flush(self):
        self._a.flush()
        self._b.flush()

    def isatty(self):
        return self._a.isatty()

    def fileno(self):
        try:
            return self._a.fileno()
        except (AttributeError, OSError):
            return self._b.fileno()


_PIPELINE_LOG_FP = None
_ORIG_STDOUT = None
_ORIG_STDERR = None


def _stop_pipeline_run_log():
    global _PIPELINE_LOG_FP, _ORIG_STDOUT, _ORIG_STDERR
    if _PIPELINE_LOG_FP is None:
        return
    try:
        sys.stdout = _ORIG_STDOUT
        sys.stderr = _ORIG_STDERR
        _PIPELINE_LOG_FP.flush()
        _PIPELINE_LOG_FP.close()
    finally:
        _PIPELINE_LOG_FP = None


def _start_pipeline_run_log() -> Path:
    """Tee stdout/stderr to Data/<stem>_pipeline_log.txt (same stem style as exports)."""
    global _PIPELINE_LOG_FP, _ORIG_STDOUT, _ORIG_STDERR
    if _PIPELINE_LOG_FP is not None:
        return Path()
    log_dir = (base / "Data").resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{STRATIFIED_EXPORT_TAG}_{_split_mode_slug()}_{_temporal_val_holdout_slug()}_{_seed_slug()}_analysis"
    path = log_dir / f"{stem}_pipeline_log.txt"
    _PIPELINE_LOG_FP = open(path, "w", encoding="utf-8")
    _ORIG_STDOUT, _ORIG_STDERR = sys.stdout, sys.stderr
    sys.stdout = _TeeTextStream(_ORIG_STDOUT, _PIPELINE_LOG_FP)
    sys.stderr = _TeeTextStream(_ORIG_STDERR, _PIPELINE_LOG_FP)
    atexit.register(_stop_pipeline_run_log)
    print(f"[run log] Also saving stdout/stderr to: {path}", flush=True)
    return path


_PIPELINE_LOG_PATH = _start_pipeline_run_log()

# MTM sequence length (fixed for this pipeline). Calendar lags: gaps use nearest history in tolerance; missing → NaN → 0 in the net.
SEQ_LEN = 2
# Same cadence for train and test (single rolling table). Match your window spacing (e.g. 12 h).
SEQ_LAG_HOURS = 24.0
SEQ_LAG_TOLERANCE_HOURS = 3
SEQ_PAD_MISSING = "nan"  # "nan" | "zero"
y_reg_cols = []
y_reg_cols += [col for col in filtered_df.columns if "Future_log_ProtonFlux_max" in col]  # Future_log_ProtonFlux_max
y_reg_cols += [col for col in filtered_df.columns if "Future_log_XRSB_max" in col]

X = filtered_df[predictors]
y_reg = filtered_df[y_reg_cols]
y_cls = filtered_df[["Future_GSEP_label"]]
y_cls_op = filtered_df[["Future_OSEP_label"]]

window_begin = [col for col in filtered_df.columns if "window_begin" in col][0]
filtered_df.loc[:, window_begin] = pd.to_datetime(filtered_df[window_begin], format="mixed")
window_end = [col for col in filtered_df.columns if "window_end" in col][0]
filtered_df.loc[:, window_end] = pd.to_datetime(filtered_df[window_end], format="mixed")

# User-tunable label protocol (GSEP vs OSEP for MTM classification head).
LABEL_CFG = {
    "GSEP_FIT_OSEP_VALTHR": False,
    # Set True only for max-data experiments; False recommended for deployment-style eval (fit disjoint from val).
    "MTM_USE_FULL_TRAIN_POOL_FOR_FIT": False,
}

# Optuna TPE search on val (fixed for this entrypoint). Edit N_TRIALS / flags below to tune search; remove the study block to skip HPO.
OPTUNA_N_TRIALS = 20
OPTUNA_N_REPEATS = 1
OPTUNA_METRIC = "min_tss_hss"
OPTUNA_SEED = int(GLOBAL_SEED)
OPTUNA_SUGGEST_LOSS_SCALES = True
OPTUNA_SUGGEST_EXTENDED = False
OPTUNA_SUGGEST_EARLY_STOP_MODE = False
OPTUNA_SUGGEST_CALIBRATION = False
import random
import importlib
# Reproducibility: dropout + sampler order change the best val_skill epoch -> different weights -> test TSS/HSS can shift
# even though p=sigmoid(z/T) keeps the same ranking as z for any T>0 (ROC-AUC invariant to T for fixed logits).
random.seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)
torch.manual_seed(GLOBAL_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(GLOBAL_SEED)
# Make runs highly reproducible across executions.
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

# Split: random IID only (see PIPELINE_USER_CONFIG["SPLIT_CFG"]).
SPLIT_MODE = str(SPLIT_CFG["SPLIT_MODE"])
if str(SPLIT_MODE).lower() not in ("random_iid", "random", "iid"):
    raise ValueError("This script expects SPLIT_MODE='random_iid' (see split_helpers for the supported split API).")
RANDOM_TEST_FRAC = float(SPLIT_CFG["RANDOM_TEST_FRAC"])
RANDOM_VAL_FRAC_OF_TRAIN = float(SPLIT_CFG["RANDOM_VAL_FRAC_OF_TRAIN"])

import multitask_model as _mtm_mod
importlib.reload(_mtm_mod)  # pick up edits to Pycode/multitask_model.py without restarting the kernel
train_evaluate_MTM = _mtm_mod.train_evaluate_MTM
evaluate_model = _mtm_mod.evaluate_model
build_mtm_sequences = _mtm_mod.build_mtm_sequences
from split_helpers import split_train_test, split_fit_val

# Repeat count compromise: small ensemble of seeds.
n_repeats = 20

# Lists to collect MTM LSTM + calibration results (one entry per seed sweep child, if used).
all_res_train_lstm_cal = []
all_res_test_lstm_cal = []
all_cost_lstm = []

_split = split_train_test(
    X=X,
    y_reg=y_reg,
    y_cls_op=y_cls_op,
    y_cls=y_cls,
    filtered_df=filtered_df,
    random_test_frac=RANDOM_TEST_FRAC,
    rng_seed=GLOBAL_SEED,
)
_wcol = _split["wcol"]
X_train, X_test = _split["X_train"], _split["X_test"]
y_reg_train, y_reg_test = _split["y_reg_train"], _split["y_reg_test"]
y_cls_op_train, y_cls_op_test = _split["y_cls_op_train"], _split["y_cls_op_test"]
y_cls_train, y_cls_test = _split["y_cls_train"], _split["y_cls_test"]

print(
    f"Next: val = {100 * RANDOM_VAL_FRAC_OF_TRAIN:.0f}% of train pool, fit = the remainder."
)

# --- Validation for early stopping + probability threshold ---
# MinMaxScaler is fit on full X_train (training pool only); test is never used for min/max.
# MTM train rows: fit_seq (honest vs val holdout). Val = early stop / threshold / calibration.
_val_split = split_fit_val(
    X_train=X_train,
    y_cls_op_train=y_cls_op_train,
    rng_seed=GLOBAL_SEED,
    random_val_frac_of_train=RANDOM_VAL_FRAC_OF_TRAIN,
    min_val_pos_events=60,
    max_random_val_frac=0.50,
)
_fit_idx = _val_split["fit_idx"]
_val_idx = _val_split["val_idx"]
RANDOM_VAL_FRAC = float(_val_split["random_val_frac"])

# After any auto adjustment, build the final fit/val frames.

# Fixed fit-only training scope: models train on fit rows; threshold pool uses validation holdout.
X_fit = X_train.loc[_fit_idx]
X_val_time = X_train.loc[_val_idx]
y_reg_fit = y_reg_train.loc[_fit_idx]
y_reg_val = y_reg_train.loc[_val_idx]
y_cls_op_fit = y_cls_op_train.loc[_fit_idx]
y_cls_op_val = y_cls_op_train.loc[_val_idx]
_HOLDOUT_ON = True  # random IID split always uses stratified val holdout
X_thr_time = X_val_time
y_reg_thr = y_reg_val
y_cls_op_thr = y_cls_op_val
_THR_POOL_MODE = "val_holdout"
_thr_pool_label = "validation holdout (= val_seq; disjoint from fit)"
print(
    f"AUTO_THRESHOLD_POOL: mode={_THR_POOL_MODE} | holdout_on={_HOLDOUT_ON} | label={_thr_pool_label}"
)

if len(X_train) == 0:
    raise ValueError("Training pool X_train is empty after split. Check filters / split config.")
if len(X_test) == 0:
    raise ValueError(
        "Test pool X_test is empty. For random_iid, increase data size or lower RANDOM_TEST_FRAC in SPLIT_CFG."
    )

scaler_x = MinMaxScaler()
scaler_x.fit(X_train)
# Train/fit/val are subsets of X_train → transform in [0,1]. Test (and full X) can exceed [0,1] if OOD.
def _mm01(a):
    return np.clip(np.asarray(a, dtype=np.float64), 0.0, 1.0)


def _tabular_finite(a):
    arr = np.asarray(a, dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


X_train_scaled = _tabular_finite(scaler_x.transform(X_train))
X_fit_scaled = _tabular_finite(scaler_x.transform(X_fit))
X_val_scaled = _tabular_finite(scaler_x.transform(X_val_time))
X_thr_scaled = _tabular_finite(scaler_x.transform(X_thr_time))
X_test_scaled = _tabular_finite(_mm01(scaler_x.transform(X_test)))
y_reg_train_scaled = y_reg_train.to_numpy()
y_reg_fit_scaled = y_reg_fit.to_numpy()
y_reg_val_scaled = y_reg_val.to_numpy()
y_reg_thr_scaled = y_reg_thr.to_numpy()
y_reg_test_scaled = y_reg_test.to_numpy()

filtered_df_all = filtered_df
X_all_rows = X
y_reg_all = y_reg

# --- Tree teacher guidance (XGB + RF meta features, manual distill weight; matches prepare_tree_guidance defaults) ---
TREE_GUIDANCE_CFG = {
    "use_auto_xgb_guidance": False,
    "tree_teacher_backend": "both",
    "xgb_guidance_mode": "meta",
    "manual_distill_weight": 0.01,
    "distill_temperature": 2.0,
}

from tree_teacher_guidance import prepare_tree_guidance

_y_test_tree = np.nan_to_num(y_cls_op_test.values.ravel(), nan=0.0)
_tree_guid = prepare_tree_guidance(
    X=X_all_rows,
    X_fit_scaled=np.asarray(X_fit_scaled, dtype=np.float64),
    y_fit=y_cls_op_fit.values.ravel(),
    X_val_scaled=np.asarray(X_val_scaled, dtype=np.float64),
    y_val=y_cls_op_val.values.ravel(),
    X_test_scaled=np.asarray(X_test_scaled, dtype=np.float64),
    y_test=_y_test_tree,
    X_full_mm01=np.asarray(_mm01(scaler_x.transform(X_all_rows)), dtype=np.float64),
    rng_seed=GLOBAL_SEED,
    tree_teacher_backend=TREE_GUIDANCE_CFG["tree_teacher_backend"],
    use_auto_xgb_guidance=bool(TREE_GUIDANCE_CFG["use_auto_xgb_guidance"]),
    xgb_guidance_mode=str(TREE_GUIDANCE_CFG["xgb_guidance_mode"]),
    manual_distill_weight=float(TREE_GUIDANCE_CFG["manual_distill_weight"]),
    distill_temperature=float(TREE_GUIDANCE_CFG["distill_temperature"]),
)

_teacher_proba_all = _tree_guid.teacher_proba_all
_xgb_meta_proba_all = _tree_guid.xgb_meta_proba_all
_rf_meta_proba_all = _tree_guid.rf_meta_proba_all

USE_XGB_META_FEATURE = _tree_guid.use_xgb_meta_feature
USE_XGB_TEACHER_DISTILL = _tree_guid.use_xgb_teacher_distill
XGB_GUIDANCE_MODE = _tree_guid.xgb_guidance_mode
DISTILL_WEIGHT = _tree_guid.distill_weight
DISTILL_TEMPERATURE = _tree_guid.distill_temperature

# MTM inputs: calendar-time lags (SEQ_LAG_HOURS) so gaps after row filtering still get correct
# history; missing lags → SEQ_PAD_MISSING. Train and test share the same rolling cadence.
# Fit-only sequences use _hist_fit; val/test use full train or train|test history as below.

X_scaled_all = pd.DataFrame(
    _mm01(scaler_x.transform(X_all_rows)), index=X_all_rows.index, columns=X_all_rows.columns
)
if USE_XGB_META_FEATURE:
    # TREE_GUIDANCE_CFG uses tree_teacher_backend="both" → always attach XGB + RF meta channels.
    X_scaled_all = X_scaled_all.copy()
    X_scaled_all["xgb_meta_prob"] = _xgb_meta_proba_all.loc[X_scaled_all.index].astype(np.float64).to_numpy()
    X_scaled_all["rf_meta_prob"] = _rf_meta_proba_all.loc[X_scaled_all.index].astype(np.float64).to_numpy()
_order_all = filtered_df_all.loc[X_all_rows.index, _wcol].sort_values().index
_ts_all = pd.to_datetime(filtered_df_all.loc[X_all_rows.index, _wcol], utc=True)
_seq_kw = dict(
    time_series=_ts_all,
    lag_hours=float(SEQ_LAG_HOURS),
    lag_tolerance_hours=float(SEQ_LAG_TOLERANCE_HOURS),
    pad_missing=str(SEQ_PAD_MISSING),
)
# Sequence history: random IID val uses full train index for context; fit rows use full-train history for lags (split_helpers convention).
_hist_train = set(X_train.index)
_hist_fit = set(X_train.index)
_hist_all = set(X_train.index) | set(X_test.index)

# LABEL_CFG: default OSEP head on fit_idx; change LABEL_CFG above for GSEP fit or full-train MTM fit pool.
y_cls_for_mtm_fit = y_cls if LABEL_CFG.get("GSEP_FIT_OSEP_VALTHR", False) else y_cls_op
y_cls_for_eval = y_cls_op
if LABEL_CFG.get("MTM_USE_FULL_TRAIN_POOL_FOR_FIT", False):
    print(
        "WARNING: MTM_USE_FULL_TRAIN_POOL_FOR_FIT=True — val rows can appear in MTM windows; val early-stop is optimistic."
    )
    X_mtm_fit_np, y_reg_mtm_fit_np, y_cls_mtm_fit_np, mtm_fit_seq_ix = build_mtm_sequences(
        _order_all, X_scaled_all, y_reg_all, y_cls_for_mtm_fit, list(X_train.index), _hist_train, SEQ_LEN, return_target_ix=True, stride=1, **_seq_kw)
else:
    X_fit_np, y_reg_fit_np, y_cls_fit_np, fit_seq_ix = build_mtm_sequences(
        _order_all, X_scaled_all, y_reg_all, y_cls_for_mtm_fit, _fit_idx, _hist_fit, SEQ_LEN, return_target_ix=True, stride=1, **_seq_kw)
    X_mtm_fit_np, y_reg_mtm_fit_np, y_cls_mtm_fit_np, mtm_fit_seq_ix = X_fit_np, y_reg_fit_np, y_cls_fit_np, fit_seq_ix

X_val_np, y_reg_val_np, y_cls_val_np, val_seq_ix = build_mtm_sequences(
    _order_all, X_scaled_all, y_reg_all, y_cls_for_eval, _val_idx, _hist_train, SEQ_LEN, return_target_ix=True, stride=1, **_seq_kw)
X_train_np, y_reg_train_np, y_cls_train_np, train_seq_ix = build_mtm_sequences(
    _order_all, X_scaled_all, y_reg_all, y_cls_for_eval, list(X_train.index), _hist_train, SEQ_LEN, return_target_ix=True, stride=1, **_seq_kw)
X_test_np, y_reg_test_np, y_cls_test_np, test_seq_ix = build_mtm_sequences(
    _order_all, X_scaled_all, y_reg_all, y_cls_for_eval, list(X_test.index), _hist_all, SEQ_LEN, return_target_ix=True, stride=1, **_seq_kw)

X_train_fit_tensor = torch.tensor(X_mtm_fit_np, dtype=torch.float32).cpu()
X_val_tensor = torch.tensor(X_val_np, dtype=torch.float32).cpu()
X_train_tensor = torch.tensor(X_train_np, dtype=torch.float32).cpu()
X_test_tensor = torch.tensor(X_test_np, dtype=torch.float32).cpu()
X_thr_tensor = X_val_tensor

# --- Distillation targets (aligned to MTM sequences by target index) ---
y_teacher_train_tensor = torch.tensor(_teacher_proba_all.loc[train_seq_ix].to_numpy(), dtype=torch.float32).view(-1, 1).cpu()
y_teacher_val_tensor = torch.tensor(_teacher_proba_all.loc[val_seq_ix].to_numpy(), dtype=torch.float32).view(-1, 1).cpu()
y_teacher_test_tensor = torch.tensor(_teacher_proba_all.loc[test_seq_ix].to_numpy(), dtype=torch.float32).view(-1, 1).cpu()

y_reg_fit_tensor = torch.tensor(y_reg_mtm_fit_np, dtype=torch.float32).cpu()
y_reg_val_tensor = torch.tensor(y_reg_val_np, dtype=torch.float32).cpu()
y_reg_train_tensor = torch.tensor(y_reg_train_np, dtype=torch.float32).cpu()
y_reg_test_tensor = torch.tensor(y_reg_test_np, dtype=torch.float32).cpu()
y_cls_fit_tensor = torch.tensor(y_cls_mtm_fit_np, dtype=torch.float32).cpu()
y_cls_val_tensor = torch.tensor(y_cls_val_np, dtype=torch.float32).cpu()
y_cls_train_tensor = torch.tensor(y_cls_train_np, dtype=torch.float32).cpu()
y_cls_test_tensor = torch.tensor(y_cls_test_np, dtype=torch.float32).cpu()
y_reg_thr_tensor = y_reg_val_tensor
y_cls_thr_tensor = y_cls_val_tensor
fit_seq_ix = mtm_fit_seq_ix

if int(torch.unique(y_cls_val_tensor).numel()) < 2:
    raise ValueError("Validation sequence pool has <2 classes. Adjust split strategy.")

print(
    f"MTM batches: SEQ_LEN={SEQ_LEN} lag_h={SEQ_LAG_HOURS} (±{SEQ_LAG_TOLERANCE_HOURS} h) "
    f"feat={X_train_tensor.shape[-1]} fit={len(X_train_fit_tensor)} val={len(X_val_tensor)} "
    f"thr=val train_eval={len(X_train_tensor)} test={len(X_test_tensor)}"
)

# Fixed training hyperparameters.
lr = 2.2e-4
weight_decay = 6.5e-5
batch_size = 56
patiences = 72
lstm_dropout_prob = 0.18

feature_K = X_train_tensor.shape[-1]

# --- Shared: losses, threshold rule, calibration, early stopping (LSTM MTM) ---
# Losses / threshold / early-stop: MTM_LSTM_Methodology_and_Evaluation.Rmd §6–7, Appendix A.4.
_mtm_shared_kw = dict(
    train_sampler_mode="balanced",
    use_cls_pos_weight=True,
    pos_weight_multiplier=1.2,
    max_pos_weight=4.0,
    cls_loss_scale=1.8,
    reg_loss_scale=0.5,
    focal_scale=0.8,
    focal_gamma=1.5,
    focal_alpha_neg=0.25,
    focal_alpha_pos=0.75,
    cls_label_smoothing=0.0,
    init_cls_bias_from_prevalence=False,
    cls_num_hidden_layers=2,
    standardize_yreg=True,
    reg_loss_type="smooth_l1",
    smooth_l1_beta=1.0,
    threshold_metric="min_tss_hss",
    threshold_t_min=0.01,
    threshold_t_max=0.99,
    threshold_max_fpr=None,
    threshold_min_tpr=None,
    threshold_skill_max_fpr=None,
    calibrate_cls_temperature=False,
    calibrate_cls_t_hi=2.5,
    calibrate_cls_min_prob_std=0.10,
    early_stop_on="val_skill",
    early_stop_skill_metric="min_tss_hss",
    log_head_losses=False,
    repeat_min_val_reg_pred_std=0.05,
    reg_branch_lr_mult=2.5,
)

_mtm_kw_effective = dict(_mtm_shared_kw)

REPEAT_SELECTION_METRIC = str(_mtm_shared_kw["threshold_metric"])

def _val_skill_scalar(res, metric):
    t = float(res.get("tss", np.nan))
    h = float(res.get("hss", np.nan))
    if metric != "min_tss_hss":
        raise ValueError(f"Unsupported repeat-selection metric {metric!r} (pipeline uses min_tss_hss only).")
    return min(t, h) if np.isfinite(t) and np.isfinite(h) else np.nan

# Hybrid LSTM + tab MLP (fixed for SEQ_LEN=2); keys here override _mtm_shared_kw in _mtm_lstm_kw.
_lstm_struct_kw = dict(
    lstm_bidirectional=True,
    lstm_hidden_dim=64,
    nhead=4,
    num_transformer_layers=1,
    lstm_residual=False,
    sequence_pooling="last",
    transformer_dim=52,
    cls_hidden_dim=64,
    cls_transformer_dim=56,
    decouple_heads=True,
    freeze_reg_epochs=2,
    reg_ramp_epochs=8,
    input_dropout_p=0.10,
    hybrid_seq_trunk_dim=64,
    hybrid_tab_hidden_dim=80,
    hybrid_tab_num_layers=2,
    hybrid_fusion_dim=96,
    hybrid_cls_fusion_dim=56,
    cls_loss_scale=1.45,
    reg_loss_scale=0.80,
    reg_branch_lr_mult=2.45,
    early_stop_on="min_tss_hss",
    calibrate_cls_temperature=False,
    calibrate_cls_t_hi=2.5,
    threshold_skill_max_fpr=None,
)
print(f"MTM architecture: SEQ_LEN={SEQ_LEN} hybrid pooling={_lstm_struct_kw['sequence_pooling']}")

_mtm_lstm_kw = {**_mtm_kw_effective, **_lstm_struct_kw}

# --- MTM with LSTM ---
# Fixed scope: MTM trains on fit_seq only (disjoint from validation holdout).
_X_mtm_tr = X_train_fit_tensor
_yreg_mtm_tr = y_reg_fit_tensor
_ycls_mtm_tr = y_cls_fit_tensor
_yteach_mtm_tr = None if not USE_XGB_TEACHER_DISTILL else torch.tensor(_teacher_proba_all.loc[mtm_fit_seq_ix].to_numpy(), dtype=torch.float32).view(-1,1).cpu()

_teacher_n = (len(_yteach_mtm_tr) if _yteach_mtm_tr is not None else 0)
print(f"MTM train tensors: X={len(_X_mtm_tr)}, y_cls={len(_ycls_mtm_tr)}, teacher={_teacher_n}, distill_on={USE_XGB_TEACHER_DISTILL}")


_sampler = optuna.samplers.TPESampler(seed=int(OPTUNA_SEED))
_study = optuna.create_study(direction="maximize", sampler=_sampler)
_tensor_args = dict(
    Xtrain_tensor=_X_mtm_tr,
    yregtrain_tensor=_yreg_mtm_tr,
    yclstrain_tensor=_ycls_mtm_tr,
    Xval_tensor=X_val_tensor,
    yregval_tensor=y_reg_val_tensor,
    yclsval_tensor=y_cls_val_tensor,
    Xtest_tensor=X_test_tensor,
    yregtest_tensor=y_reg_test_tensor,
    yclstest_tensor=y_cls_test_tensor,
    X_threshold_tensor=X_thr_tensor,
    yreg_threshold_tensor=y_reg_thr_tensor,
    ycls_threshold_tensor=y_cls_thr_tensor,
)
_fixed_optuna = {
    **_mtm_lstm_kw,
    "device": device,
    "LSTMTransformer": True,
    "Hybrid": True,
    "threshold_select": True,
    "feature_K": feature_K,
    "dropout_prob": lstm_dropout_prob,
    "n_repeats": int(OPTUNA_N_REPEATS),
    "ycls_teacher_prob_train_tensor": _yteach_mtm_tr,
    "ycls_teacher_prob_val_tensor": (y_teacher_val_tensor if USE_XGB_TEACHER_DISTILL else None),
    "ycls_teacher_prob_test_tensor": (y_teacher_test_tensor if USE_XGB_TEACHER_DISTILL else None),
    "distill_weight": (DISTILL_WEIGHT if USE_XGB_TEACHER_DISTILL else 0.0),
    "distill_temperature": DISTILL_TEMPERATURE,
    "batch_size": batch_size,
    "lr": lr,
    "weight_decay": weight_decay,
    "patiences": patiences,
    "max_epochs": 3000,
    "max_norm": 1,
    "resultsOutput": False,
    "track_cost": True,
    "reg_var_names": y_reg_cols,
    "repeat_selection_metric": str(_mtm_shared_kw["threshold_metric"]),
    "supervised_test_eval": True,
}
_obj = create_mtm_optuna_objective(
    train_evaluate_MTM,
    tensor_args=_tensor_args,
    fixed_kwargs=_fixed_optuna,
    optimize_metric=str(OPTUNA_METRIC),
    n_repeats=int(OPTUNA_N_REPEATS),
    suggest_kw={
        "suggest_loss_scales": OPTUNA_SUGGEST_LOSS_SCALES,
        "suggest_extended": OPTUNA_SUGGEST_EXTENDED,
        "suggest_early_stop_mode": OPTUNA_SUGGEST_EARLY_STOP_MODE,
        "suggest_calibration": OPTUNA_SUGGEST_CALIBRATION,
    },
)
_study.optimize(_obj, n_trials=int(OPTUNA_N_TRIALS), show_progress_bar=True)
_bp = dict(_study.best_params)
lr = float(_bp.get("lr", lr))
weight_decay = float(_bp.get("weight_decay", weight_decay))
batch_size = int(_bp.get("batch_size", batch_size))
lstm_dropout_prob = float(_bp.get("dropout_prob", lstm_dropout_prob))
for _k in (
    "pos_weight_multiplier", "max_pos_weight", "focal_scale", "focal_gamma",
    "focal_alpha_neg", "focal_alpha_pos", "cls_loss_scale", "reg_loss_scale",
    "train_sampler_mode",
    "threshold_t_min", "threshold_t_max", "threshold_skill_max_fpr",
    "cls_label_smoothing", "reg_branch_lr_mult",
    "early_stop_on", "calibrate_cls_temperature",
):
    if _k in _bp:
        _mtm_shared_kw[_k] = _bp[_k]
_mtm_kw_effective = dict(_mtm_shared_kw)
_mtm_lstm_kw = {**_mtm_kw_effective, **_lstm_struct_kw}
print("[Optuna] best value:", _study.best_value, "| params:", _bp)


model_lstm, selector_lstm, thresholds_lstm, results_val_lstm, results_test_lstm, cost_lstm = train_evaluate_MTM(
    _X_mtm_tr, _yreg_mtm_tr, _ycls_mtm_tr,
    X_val_tensor, y_reg_val_tensor, y_cls_val_tensor,
    X_test_tensor, y_reg_test_tensor, y_cls_test_tensor,
    device=device, LSTMTransformer=True, Hybrid=True, threshold_select=True,
    feature_K=feature_K, dropout_prob=lstm_dropout_prob, n_repeats=n_repeats,
    ycls_teacher_prob_train_tensor=_yteach_mtm_tr,
    ycls_teacher_prob_val_tensor=(y_teacher_val_tensor if USE_XGB_TEACHER_DISTILL else None),
    ycls_teacher_prob_test_tensor=(y_teacher_test_tensor if USE_XGB_TEACHER_DISTILL else None),
    distill_weight=(DISTILL_WEIGHT if USE_XGB_TEACHER_DISTILL else 0.0),
    distill_temperature=DISTILL_TEMPERATURE,
    batch_size=batch_size, lr=lr, weight_decay=weight_decay, patiences=patiences,
    max_epochs=3000, max_norm=1, resultsOutput=False,
    track_cost=True, reg_var_names=y_reg_cols,
    collect_test_raw_outputs=True,
    collect_val_raw_outputs=True,
    collect_train_raw_outputs=True,
    supervised_test_eval=True,
    # Threshold pool: validation holdout.
    X_threshold_tensor=X_thr_tensor,
    yreg_threshold_tensor=y_reg_thr_tensor,
    ycls_threshold_tensor=y_cls_thr_tensor,
    repeat_selection_metric=str(_mtm_shared_kw["threshold_metric"]),
    **_mtm_lstm_kw)
_idx_lstm = int(cost_lstm["selected_repeat_idx"])
best_thresh_lstm = thresholds_lstm[_idx_lstm]
_rl = results_val_lstm[_idx_lstm]
print(
    f"Selected LSTM repeat idx={_idx_lstm} by median val skill "
    f"metric={REPEAT_SELECTION_METRIC} score={_val_skill_scalar(_rl, REPEAT_SELECTION_METRIC):.4f} "
    f"(TSS={_rl.get('tss', float('nan')):.4f} HSS={_rl.get('hss', float('nan')):.4f}) "
    f"[reg_gate eligible={cost_lstm.get('repeat_selection_n_eligible')}/{cost_lstm.get('repeat_selection_n_total')}, "
    f"fallback={cost_lstm.get('repeat_selection_used_fallback')}]"
)
_rt_lstm_sel = results_test_lstm[_idx_lstm]
_auc_v = float(_rl.get("rocauc", float("nan")))
_auc_t = float(_rt_lstm_sel.get("rocauc", float("nan")))
if np.isfinite(_auc_v) and np.isfinite(_auc_t) and (_auc_v - _auc_t) > 0.12:
    print(
        "[diag] Val–test AUC gap: val={:.3f}, test={:.3f}. Possible distribution shift; try stronger regularization.".format(
            _auc_v, _auc_t
        )
    )
print(f"\n[MTM LSTM][train][cal] dataset=X_train_tensor threshold={best_thresh_lstm:.4f}")
res_train_lstm_cal = evaluate_model(
    model_lstm, selector_lstm, X_train_tensor, y_reg_train_tensor, y_cls_train_tensor,
    device, threshold=best_thresh_lstm, reg_var_names=y_reg_cols,
)
print(f"\n[MTM LSTM][test][cal] dataset=X_test_tensor threshold={best_thresh_lstm:.4f} (from {_thr_pool_label})")
res_test_lstm_cal = results_test_lstm[_idx_lstm]
all_res_train_lstm_cal.append(res_train_lstm_cal)
all_res_test_lstm_cal.append(res_test_lstm_cal)
all_cost_lstm.append(cost_lstm)


# --- Configurable export (train / val / test) ---
# Run after the training cell. This cell lets you choose which splits/artifacts to export.
import importlib
from pathlib import Path
import pandas as pd

import multitask_model as _mtm
importlib.reload(_mtm)
from export_stratified_predictions import split_cal_uncal_cls_columns, mtm_repeats_long_to_dataframe

EXPORT_CFG = {
    # split selection
    "export_train": True,
    "export_val": True,
    "export_test": True,

    # family selection
    "export_mtm": True,
    "export_tabular": False,

    # mtm format selection
    "export_mtm_selected_repeat": True,
    "export_mtm_all_repeats_long": True,
    # requires collect_train_raw_outputs=True; rows align to fit_seq_ix (MTM gradient pool)

    # output directory
    "out_dir": str((base / "Data").resolve()),
}

def _on(k, d=False):
    return bool(EXPORT_CFG.get(k, d))

_out = Path(EXPORT_CFG["out_dir"]).expanduser().resolve()
_out.mkdir(parents=True, exist_ok=True)


def _stratified_export_csv(rest: str) -> Path:
    """rest = part after '<tag>_<split>_<holdout>_stratified_', e.g. 'test_predictions_mtm_selected_repeat.csv'."""
    return _out / f"{STRATIFIED_EXPORT_TAG}_{_split_mode_slug()}_{_temporal_val_holdout_slug()}_{_seed_slug()}_stratified_{rest}"


_meta = [_wcol] + [c for c in ("window_end",) if c in filtered_df.columns]
_filtered_for_attach_test = globals().get("filtered_df_all", filtered_df)

# ---------- MTM: selected repeat (wide) ----------
if _on("export_mtm") and _on("export_mtm_selected_repeat"):
    if _on("export_test"):
        _raw_lstm = _mtm.evaluate_model(
            model_lstm, selector_lstm, X_test_tensor, y_reg_test_tensor, y_cls_test_tensor,
            device, threshold=float(best_thresh_lstm), resultsOutput=True, reg_var_names=y_reg_cols,
            cls_temperature=float(getattr(model_lstm, "_cls_temperature", 1.0)),
        )
        df_mtm_test = _mtm.predictions_to_dataframe(
            _raw_lstm, test_seq_ix, reg_var_names=y_reg_cols, model_prefix="mtm_lstm",
            threshold_used=float(best_thresh_lstm),
        )
        df_mtm_test = _mtm.attach_filtered_columns(df_mtm_test, _filtered_for_attach_test, df_mtm_test.index, _meta)
        df_mtm_test = split_cal_uncal_cls_columns(df_mtm_test, ["mtm_lstm"])
        _p = _stratified_export_csv("test_predictions_mtm_selected_repeat.csv")
        df_mtm_test.to_csv(_p, index=True)
        print(f"Wrote {_p}  rows={len(df_mtm_test)}  cols={df_mtm_test.shape[1]}")

    if _on("export_val"):
        _raw_val_lstm = _mtm.evaluate_model(
            model_lstm, selector_lstm, X_val_tensor, y_reg_val_tensor, y_cls_val_tensor,
            device, threshold=float(best_thresh_lstm), resultsOutput=True, reg_var_names=y_reg_cols,
            cls_temperature=float(getattr(model_lstm, "_cls_temperature", 1.0)),
        )
        df_mtm_val = _mtm.predictions_to_dataframe(
            _raw_val_lstm, val_seq_ix, reg_var_names=y_reg_cols, model_prefix="mtm_lstm",
            threshold_used=float(best_thresh_lstm),
        )
        df_mtm_val = _mtm.attach_filtered_columns(df_mtm_val, filtered_df, df_mtm_val.index, _meta)
        df_mtm_val = split_cal_uncal_cls_columns(df_mtm_val, ["mtm_lstm"])
        _p = _stratified_export_csv("val_predictions_mtm_selected_repeat.csv")
        df_mtm_val.to_csv(_p, index=True)
        print(f"Wrote {_p}  rows={len(df_mtm_val)}  cols={df_mtm_val.shape[1]}")

    if _on("export_train"):
        _raw_train_lstm = _mtm.evaluate_model(
            model_lstm, selector_lstm, X_train_tensor, y_reg_train_tensor, y_cls_train_tensor,
            device, threshold=float(best_thresh_lstm), resultsOutput=True, reg_var_names=y_reg_cols,
            cls_temperature=float(getattr(model_lstm, "_cls_temperature", 1.0)),
        )
        df_mtm_train = _mtm.predictions_to_dataframe(
            _raw_train_lstm, train_seq_ix, reg_var_names=y_reg_cols, model_prefix="mtm_lstm",
            threshold_used=float(best_thresh_lstm),
        )
        df_mtm_train = _mtm.attach_filtered_columns(df_mtm_train, filtered_df, df_mtm_train.index, _meta)
        df_mtm_train = split_cal_uncal_cls_columns(df_mtm_train, ["mtm_lstm"])
        _p = _stratified_export_csv("train_predictions_mtm_selected_repeat.csv")
        df_mtm_train.to_csv(_p, index=True)
        print(f"Wrote {_p}  rows={len(df_mtm_train)}  cols={df_mtm_train.shape[1]}")

# ---------- MTM: all repeats (long) ----------
if _on("export_mtm") and _on("export_mtm_all_repeats_long"):
    if _on("export_test") and cost_lstm is not None and cost_lstm.get("test_raw_by_repeat"):
        _long = mtm_repeats_long_to_dataframe(cost_lstm["test_raw_by_repeat"], test_seq_ix, y_reg_cols, "mtm_lstm", int(cost_lstm["selected_repeat_idx"]), thresholds_lstm, filtered_df=_filtered_for_attach_test, meta_cols=_meta)
        _long = split_cal_uncal_cls_columns(_long, ["mtm_lstm"])
        _p = _stratified_export_csv("test_predictions_mtm_lstm_all_repeats_long.csv")
        _long.to_csv(_p, index=True)
        print(f"Wrote {_p}  rows={len(_long)}")

    if _on("export_val") and cost_lstm is not None and cost_lstm.get("val_raw_by_repeat"):
        _lv = mtm_repeats_long_to_dataframe(cost_lstm["val_raw_by_repeat"], val_seq_ix, y_reg_cols, "mtm_lstm", int(cost_lstm["selected_repeat_idx"]), thresholds_lstm, filtered_df=filtered_df, meta_cols=_meta)
        _lv = split_cal_uncal_cls_columns(_lv, ["mtm_lstm"])
        _p = _stratified_export_csv("val_predictions_mtm_lstm_all_repeats_long.csv")
        _lv.to_csv(_p, index=True)
        print(f"Wrote {_p}  rows={len(_lv)}")

    if _on("export_train") and cost_lstm is not None and cost_lstm.get("train_raw_by_repeat"):
        _ltr = mtm_repeats_long_to_dataframe(cost_lstm["train_raw_by_repeat"], fit_seq_ix, y_reg_cols, "mtm_lstm", int(cost_lstm["selected_repeat_idx"]), thresholds_lstm, filtered_df=filtered_df, meta_cols=_meta)
        _ltr = split_cal_uncal_cls_columns(_ltr, ["mtm_lstm"])
        _p = _stratified_export_csv("train_predictions_mtm_lstm_all_repeats_long.csv")
        _ltr.to_csv(_p, index=True)
        print(f"Wrote {_p}  rows={len(_ltr)}")

print("Export done with selection:", EXPORT_CFG)


# --- Model comparison: MTM LSTM with threshold + temperature calibration ---
from collections import defaultdict

try:
    n_runs = len(all_res_train_lstm_cal)
except NameError as e:
    raise RuntimeError("Run the training section first (defines result lists).") from e

if n_runs == 0:
    raise RuntimeError("Training lists are empty — run the script to completion.")


def _fmt_agg(arr):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return "nan"
    if arr.size == 1:
        return f"{float(np.nanmedian(arr)):.4f}"
    return f"{np.nanmedian(arr):.4f} ({np.nanmean(arr):.4f} ± {np.nanstd(arr):.4f})"


print("=== 1) Classification + joint MSE/R² — MTM LSTM (calibrated) ===")
print(
    f"Random IID split: test={100 * float(RANDOM_TEST_FRAC):.0f}% stratified, "
    f"val={100 * float(RANDOM_VAL_FRAC_OF_TRAIN):.0f}% of train pool."
)


def _cls_row(res, model_name, split, calibration):
    if res is None or "accuracy" not in res:
        return None
    return {
        "Model": model_name,
        "Split": split,
        "Calibration": calibration,
        "Accuracy": res["accuracy"],
        "AUC": res["rocauc"],
        "FPR": res["fpr"],
        "F1": res["f1"],
        "pod": res["pod"],
        "FAR": res["far"],
        "TSS": res["tss"],
        "HSS": res["hss"],
        "Precision": res["precision"],
        "Recall": res["recall"],
        "MSE_joint": res.get("mse", np.nan),
        "R2_joint": res.get("r2", np.nan),
    }

cls_run_rows = []
for run in range(n_runs):
    for res, model_name, split, cal in (
        (all_res_train_lstm_cal[run], "MTM LSTM", "train", "yes"),
        (all_res_test_lstm_cal[run], "MTM LSTM", "test", "yes"),
    ):
        row = _cls_row(res, model_name, split, cal)
        if row:
            cls_run_rows.append(row)

metric_keys = [
    "Accuracy", "AUC", "FPR", "F1", "pod", "FAR", "TSS", "HSS",
    "Precision", "Recall", "MSE_joint", "R2_joint",
]
cls_by_key = defaultdict(lambda: {k: [] for k in metric_keys})
for row in cls_run_rows:
    key = (row["Model"], row["Split"], row["Calibration"])
    for k in metric_keys:
        cls_by_key[key][k].append(row[k])

cls_agg_rows = []
for (model, split, cal), vals in cls_by_key.items():
    r = {"Model": model, "Split": split, "Calibration": cal}
    for k in metric_keys:
        r[k] = _fmt_agg(vals[k])
    cls_agg_rows.append(r)

if cls_agg_rows:
    print(pd.DataFrame(cls_agg_rows).to_string(max_rows=None, max_cols=None))
else:
    print("No classification rows collected.")

if cls_run_rows:
    print()
    print("=== 1b) Test split: median (IQR) across runs — MTM LSTM (calibrated) ===")

    def _median_iqr(model, split, cal, key):
        vals = [
            row[key]
            for row in cls_run_rows
            if row["Model"] == model and row["Split"] == split and row["Calibration"] == cal
        ]
        a = np.asarray(vals, dtype=float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return float("nan"), (float("nan"), float("nan"))
        return float(np.nanmedian(a)), (
            float(np.nanpercentile(a, 25)),
            float(np.nanpercentile(a, 75)),
        )

    _name = "MTM LSTM"
    auc_m, auc_q = _median_iqr(_name, "test", "yes", "AUC")
    tss_m, tss_q = _median_iqr(_name, "test", "yes", "TSS")
    hss_m, hss_q = _median_iqr(_name, "test", "yes", "HSS")
    print(
        f"  {_name:14s}  AUC {auc_m:.4f} [{auc_q[0]:.4f}, {auc_q[1]:.4f}]  "
        f"TSS {tss_m:.4f} [{tss_q[0]:.4f}, {tss_q[1]:.4f}]  "
        f"HSS {hss_m:.4f} [{hss_q[0]:.4f}, {hss_q[1]:.4f}]"
    )

print()
print("=== 2) Regression head (per target; MTM LSTM calibrated) ===")
reg_agg_rows = []
if not (y_reg_cols and len(y_reg_cols) > 0):
    print("y_reg_cols empty — add targets in feature-prep cell for per-target metrics.")
else:
    def _reg_metrics_to_rows(res, model_name, split, calibration):
        if res is None or "rmse_per_var" not in res or len(res.get("rmse_per_var", [])) == 0:
            return []
        names = res.get("reg_var_names", [f"var_{i}" for i in range(len(res["rmse_per_var"]))])
        rows = []
        for j in range(len(res["rmse_per_var"])):
            rows.append({
                "Model": model_name,
                "Target": names[j] if j < len(names) else f"var_{j}",
                "Split": split,
                "Calibration": calibration,
                "RMSE": res["rmse_per_var"][j],
                "MAE": res["mae_per_var"][j],
                "R2": res["r2_per_var"][j],
            })
        return rows

    reg_all_rows = []
    for run in range(n_runs):
        for res, model_name, split, cal in (
            (all_res_train_lstm_cal[run], "MTM LSTM", "train", "yes"),
            (all_res_test_lstm_cal[run], "MTM LSTM", "test", "yes"),
        ):
            reg_all_rows.extend(_reg_metrics_to_rows(res, model_name, split, cal))

    reg_by_key = defaultdict(lambda: {"RMSE": [], "MAE": [], "R2": []})
    for r in reg_all_rows:
        key = (r["Model"], r["Target"], r["Split"], r["Calibration"])
        reg_by_key[key]["RMSE"].append(r["RMSE"])
        reg_by_key[key]["MAE"].append(r["MAE"])
        reg_by_key[key]["R2"].append(r["R2"])

    for (model, target, split, cal), vals in reg_by_key.items():
        reg_agg_rows.append({
            "Model": model,
            "Target": target,
            "Split": split,
            "Calibration": cal,
            "RMSE": _fmt_agg(vals["RMSE"]),
            "MAE": _fmt_agg(vals["MAE"]),
            "R2": _fmt_agg(vals["R2"]),
        })

    if reg_agg_rows:
        print(pd.DataFrame(reg_agg_rows).to_string(max_rows=None, max_cols=None))
    else:
        print("No per-target regression metrics in MTM outputs.")

print()
print("=== 3) Computational cost (MTM LSTM) ===")
rows_cost = []
if all_cost_lstm:
    t = np.array([c["train_time_sec"] for c in all_cost_lstm])
    i = np.array([c.get("eval_test_time_sec") or 0 for c in all_cost_lstm])
    rows_cost.append({
        "Model": "MTM LSTM",
        "training_time_sec": _fmt_agg(t),
        "inference_time_sec": _fmt_agg(i),
        "gpu_peak_mb": all_cost_lstm[0].get("gpu_peak_mb"),
    })

if rows_cost:
    print(pd.DataFrame(rows_cost).to_string(max_rows=None, max_cols=None))
else:
    print("No cost dicts — run training cell.")

print()
print("=== 4) Test window only (calibrated MTM LSTM) ===")
if cls_agg_rows:
    cdf = pd.DataFrame(cls_agg_rows)
    tcls = cdf[(cdf["Split"] == "test") & (cdf["Model"] == "MTM LSTM")].drop(columns=["Split"]).sort_values(["Calibration", "Model"])
    if not tcls.empty:
        print(tcls.to_string(max_rows=None, max_cols=None))
if reg_agg_rows:
    rdf = pd.DataFrame(reg_agg_rows)
    tregr = rdf[(rdf["Split"] == "test") & (rdf["Model"] == "MTM LSTM")].drop(columns=["Split"]).sort_values(["Calibration", "Model", "Target"])
    if not tregr.empty:
        print(tregr.to_string(max_rows=None, max_cols=None))

print(f"[run log] Done. Full capture: {_PIPELINE_LOG_PATH}")
