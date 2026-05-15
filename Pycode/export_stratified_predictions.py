"""Helpers to export MTM stratified predictions (used by ``Main_Operational_SEP``)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def split_cal_uncal_cls_columns(df: pd.DataFrame, prefixes: list[str]) -> pd.DataFrame:
    """Rename ``{p}_cls_pred`` → ``{p}_cls_pred_cal``; add ``{p}_cls_pred_uncal`` at prob ≥ 0.5."""
    out = df.copy()
    for p in prefixes:
        prob = f"{p}_cls_prob"
        pred = f"{p}_cls_pred"
        if pred not in out.columns or prob not in out.columns:
            continue
        out = out.rename(columns={pred: f"{p}_cls_pred_cal"})
        out[f"{p}_cls_pred_uncal"] = (out[prob].astype(float) >= 0.5).astype(int)
    return out


def mtm_repeats_long_to_dataframe(
    test_raw_by_repeat: list[dict[str, Any]],
    seq_ix,
    y_reg_cols: list[str],
    model_prefix: str,
    selected_repeat_idx: int,
    thresholds: list[float],
    *,
    filtered_df: pd.DataFrame | None = None,
    meta_cols: list[str] | None = None,
) -> pd.DataFrame:
    from multitask_model import attach_filtered_columns, predictions_to_dataframe

    parts: list[pd.DataFrame] = []
    for r, raw in enumerate(test_raw_by_repeat):
        thr = float(thresholds[r]) if r < len(thresholds) else float("nan")
        df = predictions_to_dataframe(
            raw,
            seq_ix,
            reg_var_names=y_reg_cols,
            model_prefix=model_prefix,
            threshold_used=thr,
        )
        df = df.copy()
        df.insert(0, "repeat_idx", int(r))
        df["is_selected_repeat"] = int(r == int(selected_repeat_idx))
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=0)
    if filtered_df is not None and meta_cols:
        out = attach_filtered_columns(out, filtered_df, out.index, meta_cols)
    return out
