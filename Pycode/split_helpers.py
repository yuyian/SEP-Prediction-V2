"""Stratified random train/test and train-pool validation holdout (IID pipeline)."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def detect_window_col(filtered_df: pd.DataFrame) -> str:
    """Return time column name (``window_start`` / ``window_begin`` style)."""
    wcol = next((c for c in filtered_df.columns if "window_start" in c.lower()), None)
    if wcol is None:
        hits = [c for c in filtered_df.columns if "window_begin" in c]
        if not hits:
            raise ValueError("No window_start / window_begin column found.")
        wcol = hits[0]
    return wcol


def split_train_test(
    X: pd.DataFrame,
    y_reg: pd.Series | pd.DataFrame,
    y_cls_op: pd.Series | pd.DataFrame,
    y_cls: pd.Series | pd.DataFrame,
    filtered_df: pd.DataFrame,
    *,
    random_test_frac: float,
    rng_seed: int,
):
    """
    Stratified (when possible) random train/test on row indices of ``X``.
    ``filtered_df`` supplies the window column for downstream use (MTM alignment).
    """
    wcol = detect_window_col(filtered_df)
    idx_all = np.array(X.index.tolist(), dtype=object)
    y_strat = y_cls_op.loc[idx_all].values.ravel().astype(int)
    strat = (
        y_strat
        if (len(np.unique(y_strat)) > 1 and int(np.bincount(y_strat).min()) >= 2)
        else None
    )
    tr_ix, te_ix = train_test_split(
        idx_all,
        test_size=float(random_test_frac),
        random_state=int(rng_seed),
        stratify=strat,
    )
    return {
        "wcol": wcol,
        "X_train": X.loc[tr_ix],
        "X_test": X.loc[te_ix],
        "y_reg_train": y_reg.loc[tr_ix],
        "y_reg_test": y_reg.loc[te_ix],
        "y_cls_op_train": y_cls_op.loc[tr_ix],
        "y_cls_op_test": y_cls_op.loc[te_ix],
        "y_cls_train": y_cls.loc[tr_ix],
        "y_cls_test": y_cls.loc[te_ix],
    }


def split_fit_val(
    X_train: pd.DataFrame,
    y_cls_op_train: pd.Series | pd.DataFrame,
    *,
    rng_seed: int,
    random_val_frac_of_train: float,
    min_val_pos_events: int = 60,
    max_random_val_frac: float = 0.50,
):
    """
    Stratified random validation holdout inside the training pool (groupby class, sample ``frac``).
    May increase ``frac`` up to ``max_random_val_frac`` so validation has at least ``min_val_pos_events`` positives.
    """
    tr_idx = X_train.index
    random_val_frac = float(random_val_frac_of_train)

    def _holdout(frac: float):
        y_bin = y_cls_op_train.loc[tr_idx].values.ravel().astype(int)
        tr_df = pd.DataFrame({"idx": tr_idx, "y": y_bin})
        val_idx = (
            tr_df.groupby("y", group_keys=False)
            .sample(frac=frac, random_state=rng_seed)["idx"]
            .tolist()
        )
        val_set = set(val_idx)
        fit_idx = [ix for ix in tr_idx if ix not in val_set]
        return fit_idx, val_idx

    def _count_pos(ix_list):
        return int(np.sum(y_cls_op_train.loc[ix_list].values.ravel().astype(int) == 1))

    fit_idx, val_idx = _holdout(random_val_frac)
    if len(fit_idx) == 0 or len(val_idx) == 0:
        raise ValueError(
            f"Empty fit or val in random holdout: fit n={len(fit_idx)}, val n={len(val_idx)}."
        )

    frac = random_val_frac
    npos = _count_pos(val_idx)
    for _ in range(20):
        if npos >= min_val_pos_events or frac >= max_random_val_frac:
            break
        frac = min(max_random_val_frac, frac + 0.05)
        fit_idx, val_idx = _holdout(frac)
        npos = _count_pos(val_idx)
    random_val_frac = min(frac, max_random_val_frac)

    return {
        "fit_idx": fit_idx,
        "val_idx": val_idx,
        "random_val_frac": random_val_frac,
        "use_random_val_holdout": True,
        "use_calendar_val_holdout": False,
        "val_period_start": None,
        "val_period_end_excl": None,
    }
