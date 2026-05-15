"""
Tree teachers (XGB / RF) for meta-features and optional distillation; val-only model selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import xgboost as xgb
from xgb_guidance_policy import suggest_xgb_guidance_mode

TeacherBackend = Literal["xgb", "rf", "auto", "both"]


@dataclass
class TreeTeacherResult:
    """Per-row positive-class probabilities indexed like ``X``."""

    teacher_proba_all: pd.Series
    xgb_proba_all: pd.Series | None
    rf_proba_all: pd.Series | None
    backend_used: str
    blend_w_xgb: float
    auc_fit_xgb: float
    auc_val_xgb: float
    auc_fit_rf: float
    auc_val_rf: float
    auc_test_xgb: float
    auc_test_rf: float
    auc_fit_teacher: float
    auc_val_teacher: float
    auc_test_teacher: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TreeGuidanceResult:
    """Final teacher guidance settings + per-row probabilities."""

    teacher_proba_all: pd.Series
    xgb_meta_proba_all: pd.Series
    rf_meta_proba_all: pd.Series
    tree_result: TreeTeacherResult | None
    use_xgb_meta_feature: bool
    use_xgb_teacher_distill: bool
    xgb_guidance_mode: str
    distill_weight: float
    distill_temperature: float
    auc_fit: float
    auc_val: float
    auc_test: float


def _aucnan(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _proba1_on(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, 1].astype(np.float64)


def build_default_xgb_teacher(random_state: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        min_child_weight=6,
        gamma=1.0,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=random_state,
        eval_metric="logloss",
    )


def build_default_rf_teacher(random_state: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_leaf=1,
        random_state=random_state,
        n_jobs=-1,
    )


def optimal_blend_val_auc(
    p_xgb_val: np.ndarray,
    p_rf_val: np.ndarray,
    y_val: np.ndarray,
    n_grid: int = 11,
) -> tuple[float, float]:
    """Return (w_best, auc_best) for blend w*p_xgb + (1-w)*p_rf on validation."""
    y_val = np.asarray(y_val).ravel()
    if len(np.unique(y_val)) < 2:
        return 0.5, float("nan")
    p1 = np.asarray(p_xgb_val, dtype=np.float64).ravel()
    p2 = np.asarray(p_rf_val, dtype=np.float64).ravel()
    grid = np.linspace(0.0, 1.0, n_grid)
    best_w, best_auc = 0.5, -1.0
    for w in grid:
        p = w * p1 + (1.0 - w) * p2
        auc = float(roc_auc_score(y_val, p))
        if auc > best_auc:
            best_auc = auc
            best_w = float(w)
    return best_w, best_auc


def _pick_auto(
    auc_val_xgb: float,
    auc_fit_xgb: float,
    auc_val_rf: float,
    auc_fit_rf: float,
) -> Literal["xgb", "rf"]:
    """Higher val AUC wins; tie-break: lower fit–val gap; then RF (often smoother)."""
    gx = auc_fit_xgb - auc_val_xgb
    gr = auc_fit_rf - auc_val_rf
    if auc_val_xgb > auc_val_rf:
        return "xgb"
    if auc_val_rf > auc_val_xgb:
        return "rf"
    if gx < gr:
        return "xgb"
    if gr < gx:
        return "rf"
    return "rf"


def fit_tree_teachers(
    backend: TeacherBackend,
    *,
    X_fit_scaled: np.ndarray,
    y_fit: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    X_full_mm01: np.ndarray,
    index_full: pd.Index,
    random_state: int,
    xgb_model: xgb.XGBClassifier | None = None,
    rf_model: RandomForestClassifier | None = None,
    blend_grid: int = 11,
    auto_use_both_delta_auc: float = 0.01,
) -> TreeTeacherResult:
    """
    Fit teacher(s) on ``X_fit_scaled``, report AUCs, build index-aligned probability Series.

    ``X_full_mm01`` must be row-aligned with ``index_full`` (e.g. ``_mm01(scaler.transform(X))``).
    """
    y_fit = np.asarray(y_fit).ravel()
    y_val = np.asarray(y_val).ravel()
    y_test = np.asarray(y_test).ravel()

    xgb_m = xgb_model or build_default_xgb_teacher(random_state)
    rf_m = rf_model or build_default_rf_teacher(random_state)

    nan3 = float("nan")
    auc_fit_xgb = auc_val_xgb = auc_test_xgb = nan3
    auc_fit_rf = auc_val_rf = auc_test_rf = nan3
    p_xgb_full: np.ndarray | None = None
    p_rf_full: np.ndarray | None = None

    need_xgb = backend in ("xgb", "auto", "both")
    need_rf = backend in ("rf", "auto", "both")

    if need_xgb:
        xgb_m.fit(X_fit_scaled, y_fit)
        auc_fit_xgb = _aucnan(y_fit, _proba1_on(xgb_m, X_fit_scaled))
        auc_val_xgb = _aucnan(y_val, _proba1_on(xgb_m, X_val_scaled))
        auc_test_xgb = _aucnan(y_test, _proba1_on(xgb_m, X_test_scaled))
        p_xgb_full = _proba1_on(xgb_m, X_full_mm01)

    if need_rf:
        rf_m.fit(X_fit_scaled, y_fit)
        auc_fit_rf = _aucnan(y_fit, _proba1_on(rf_m, X_fit_scaled))
        auc_val_rf = _aucnan(y_val, _proba1_on(rf_m, X_val_scaled))
        auc_test_rf = _aucnan(y_test, _proba1_on(rf_m, X_test_scaled))
        p_rf_full = _proba1_on(rf_m, X_full_mm01)

    blend_w = 1.0
    used = backend
    extra: dict[str, Any] = {}

    if backend == "xgb":
        assert p_xgb_full is not None
        teacher_p = p_xgb_full
        s_xgb = pd.Series(p_xgb_full, index=index_full, dtype=np.float32)
        s_rf = None
        auc_fit_teacher = auc_fit_xgb
        auc_val_teacher = auc_val_xgb
        auc_test_teacher = auc_test_xgb

    elif backend == "rf":
        assert p_rf_full is not None
        teacher_p = p_rf_full
        s_xgb = None
        s_rf = pd.Series(p_rf_full, index=index_full, dtype=np.float32)
        auc_fit_teacher = auc_fit_rf
        auc_val_teacher = auc_val_rf
        auc_test_teacher = auc_test_rf

    elif backend == "auto":
        assert p_xgb_full is not None and p_rf_full is not None
        # If validation AUCs are close, prefer "both" to use complementary signals.
        auc_delta = abs(float(auc_val_xgb) - float(auc_val_rf))
        if auc_delta <= float(auto_use_both_delta_auc):
            used = "both"
            px_v = _proba1_on(xgb_m, X_val_scaled)
            pr_v = _proba1_on(rf_m, X_val_scaled)
            blend_w, blend_auc_val = optimal_blend_val_auc(px_v, pr_v, y_val, n_grid=blend_grid)
            extra["auto_pick"] = "both"
            extra["auto_both_triggered"] = True
            extra["auto_both_delta_auc"] = float(auc_delta)
            extra["auto_use_both_delta_auc"] = float(auto_use_both_delta_auc)
            extra["blend_w_xgb_val_opt"] = float(blend_w)
            extra["blend_auc_val"] = float(blend_auc_val)
            teacher_p = blend_w * p_xgb_full + (1.0 - blend_w) * p_rf_full
            s_xgb = pd.Series(p_xgb_full, index=index_full, dtype=np.float32)
            s_rf = pd.Series(p_rf_full, index=index_full, dtype=np.float32)
            p_fit_b = blend_w * _proba1_on(xgb_m, X_fit_scaled) + (1.0 - blend_w) * _proba1_on(rf_m, X_fit_scaled)
            auc_fit_teacher = _aucnan(y_fit, p_fit_b)
            auc_val_teacher = (
                float(blend_auc_val)
                if not np.isnan(blend_auc_val)
                else _aucnan(y_val, blend_w * px_v + (1.0 - blend_w) * pr_v)
            )
            p_te_t = blend_w * _proba1_on(xgb_m, X_test_scaled) + (1.0 - blend_w) * _proba1_on(rf_m, X_test_scaled)
            auc_test_teacher = _aucnan(y_test, p_te_t)
        else:
            winner = _pick_auto(auc_val_xgb, auc_fit_xgb, auc_val_rf, auc_fit_rf)
            extra["auto_pick"] = winner
            extra["auto_both_triggered"] = False
            extra["auto_both_delta_auc"] = float(auc_delta)
            extra["auto_use_both_delta_auc"] = float(auto_use_both_delta_auc)
            extra["auc_val_xgb"] = auc_val_xgb
            extra["auc_val_rf"] = auc_val_rf
            used = winner
            if winner == "xgb":
                teacher_p = p_xgb_full
                blend_w = 1.0
                s_xgb = pd.Series(p_xgb_full, index=index_full, dtype=np.float32)
                s_rf = pd.Series(p_rf_full, index=index_full, dtype=np.float32)
                auc_fit_teacher = auc_fit_xgb
                auc_val_teacher = auc_val_xgb
                auc_test_teacher = auc_test_xgb
            else:
                teacher_p = p_rf_full
                blend_w = 0.0
                s_xgb = pd.Series(p_xgb_full, index=index_full, dtype=np.float32)
                s_rf = pd.Series(p_rf_full, index=index_full, dtype=np.float32)
                auc_fit_teacher = auc_fit_rf
                auc_val_teacher = auc_val_rf
                auc_test_teacher = auc_test_rf

    else:  # both
        assert p_xgb_full is not None and p_rf_full is not None
        used = "both"
        px_v = _proba1_on(xgb_m, X_val_scaled)
        pr_v = _proba1_on(rf_m, X_val_scaled)
        blend_w, blend_auc_val = optimal_blend_val_auc(px_v, pr_v, y_val, n_grid=blend_grid)
        extra["blend_w_xgb_val_opt"] = blend_w
        extra["blend_auc_val"] = blend_auc_val
        teacher_p = blend_w * p_xgb_full + (1.0 - blend_w) * p_rf_full
        s_xgb = pd.Series(p_xgb_full, index=index_full, dtype=np.float32)
        s_rf = pd.Series(p_rf_full, index=index_full, dtype=np.float32)
        p_fit_b = blend_w * _proba1_on(xgb_m, X_fit_scaled) + (1.0 - blend_w) * _proba1_on(rf_m, X_fit_scaled)
        auc_fit_teacher = _aucnan(y_fit, p_fit_b)
        auc_val_teacher = float(blend_auc_val) if not np.isnan(blend_auc_val) else _aucnan(y_val, blend_w * px_v + (1.0 - blend_w) * pr_v)
        p_te_t = blend_w * _proba1_on(xgb_m, X_test_scaled) + (1.0 - blend_w) * _proba1_on(rf_m, X_test_scaled)
        auc_test_teacher = _aucnan(y_test, p_te_t)

    teacher_series = pd.Series(teacher_p, index=index_full, dtype=np.float32)

    # For external inference (e.g. another CSV / cadence) with matching scaled tabular columns.
    extra["xgb_fitted_model"] = xgb_m if need_xgb and p_xgb_full is not None else None
    extra["rf_fitted_model"] = rf_m if need_rf and p_rf_full is not None else None

    return TreeTeacherResult(
        teacher_proba_all=teacher_series,
        xgb_proba_all=s_xgb,
        rf_proba_all=s_rf,
        backend_used=str(used),
        blend_w_xgb=float(blend_w),
        auc_fit_xgb=auc_fit_xgb,
        auc_val_xgb=auc_val_xgb,
        auc_fit_rf=auc_fit_rf,
        auc_val_rf=auc_val_rf,
        auc_test_xgb=auc_test_xgb,
        auc_test_rf=auc_test_rf,
        auc_fit_teacher=float(auc_fit_teacher),
        auc_val_teacher=float(auc_val_teacher),
        auc_test_teacher=float(auc_test_teacher),
        extra=extra,
    )


def prepare_tree_guidance(
    *,
    X: pd.DataFrame,
    X_fit_scaled: np.ndarray,
    y_fit: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    X_full_mm01: np.ndarray,
    rng_seed: int,
    tree_teacher_backend: TeacherBackend = "auto",
    use_auto_xgb_guidance: bool = True,
    xgb_guidance_mode: str = "meta+distill",
    manual_distill_weight: float = 0.01,
    distill_temperature: float = 2.0,
    verbose: bool = False,
) -> TreeGuidanceResult:
    """
    Fit teachers, optional ``verbose`` diagnostics, auto policy, return per-row probabilities and switches.
    """
    teacher_proba_all = pd.Series(0.5, index=X.index, dtype=np.float32)
    xgb_meta_proba_all = pd.Series(0.5, index=X.index, dtype=np.float32)
    rf_meta_proba_all = pd.Series(0.5, index=X.index, dtype=np.float32)
    auc_fit = auc_val = auc_test = float("nan")
    tree_res: TreeTeacherResult | None = None

    if use_auto_xgb_guidance or ("meta" in xgb_guidance_mode) or ("distill" in xgb_guidance_mode):
        tree_res = fit_tree_teachers(
            tree_teacher_backend,
            X_fit_scaled=np.asarray(X_fit_scaled, dtype=np.float64),
            y_fit=np.asarray(y_fit).ravel(),
            X_val_scaled=np.asarray(X_val_scaled, dtype=np.float64),
            y_val=np.asarray(y_val).ravel(),
            X_test_scaled=np.asarray(X_test_scaled, dtype=np.float64),
            y_test=np.asarray(y_test).ravel(),
            X_full_mm01=np.asarray(X_full_mm01, dtype=np.float64),
            index_full=X.index,
            random_state=int(rng_seed),
        )
        teacher_proba_all = tree_res.teacher_proba_all.reindex(X.index).fillna(0.5).astype(np.float32)
        if tree_res.xgb_proba_all is not None:
            xgb_meta_proba_all = tree_res.xgb_proba_all.reindex(X.index).fillna(0.5).astype(np.float32)
        if tree_res.rf_proba_all is not None:
            rf_meta_proba_all = tree_res.rf_proba_all.reindex(X.index).fillna(0.5).astype(np.float32)

        auc_fit = float(tree_res.auc_fit_teacher)
        auc_val = float(tree_res.auc_val_teacher)
        auc_test = float(tree_res.auc_test_teacher)

        lines = [
            f"Tree teachers | backend={tree_teacher_backend!r} used={tree_res.backend_used!r} blend_w_xgb={tree_res.blend_w_xgb:.4f}",
            f"  XGB  AUC fit/val/test: {tree_res.auc_fit_xgb:.4f}, {tree_res.auc_val_xgb:.4f}, {tree_res.auc_test_xgb:.4f}",
        ]
        if str(tree_teacher_backend) in ("rf", "auto", "both"):
            lines.append(
                f"  RF   AUC fit/val/test: {tree_res.auc_fit_rf:.4f}, {tree_res.auc_val_rf:.4f}, {tree_res.auc_test_rf:.4f}"
            )
        lines.append(f"  -> chosen teacher AUC fit/val/test: {auc_fit:.4f}, {auc_val:.4f}, {auc_test:.4f}")
        if verbose:
            print("\n".join(lines))
            if tree_res.extra:
                print(f"  note: {tree_res.extra}")

        if use_auto_xgb_guidance:
            n_pos_fit = int(np.sum(np.asarray(y_fit).ravel() > 0))
            sug = suggest_xgb_guidance_mode(auc_fit, auc_val, len(X_fit_scaled), n_pos_fit)
            xgb_guidance_mode = sug.mode
            distill_weight = float(sug.distill_weight)
            distill_temperature = float(sug.distill_temperature)
            if verbose:
                print(f"[auto tree guidance] {sug.rationale}")
        else:
            distill_weight = manual_distill_weight if ("distill" in xgb_guidance_mode) else 0.0

        use_xgb_meta_feature = ("meta" in xgb_guidance_mode)
        use_xgb_teacher_distill = ("distill" in xgb_guidance_mode)
        if verbose:
            print(
                f"Tree guidance ready: teacher AUC(fit)={auc_fit:.4f}, AUC(val)={auc_val:.4f}, AUC(test)={auc_test:.4f}, mode={xgb_guidance_mode}"
            )
            print(
                f"  mode={xgb_guidance_mode} | meta={use_xgb_meta_feature} | distill={use_xgb_teacher_distill} | distill_weight={distill_weight:.4f} | T={distill_temperature:.2f}"
            )
        gap = float(auc_fit - auc_val)
        if verbose and (auc_fit > 0.99) and (gap > 0.05):
            if xgb_guidance_mode == "meta+distill":
                print("WARNING: teacher fit-val gap > 0.05 with meta+distill active; consider auto guidance or disabling distill.")
            elif xgb_guidance_mode == "meta":
                print("NOTE: teacher fit-val gap > 0.05; auto policy already disabled distill and kept meta only.")
            else:
                print("NOTE: teacher fit-val gap > 0.05; guidance is off.")
        elif verbose and (auc_fit > 0.99) and (gap > 0.04):
            print("NOTE: teacher fit-val gap is elevated; stronger regularization may help temporal generalization.")
    else:
        use_xgb_meta_feature = False
        use_xgb_teacher_distill = False
        distill_weight = 0.0
        if verbose:
            print("Tree guidance disabled (mode='off')")

    return TreeGuidanceResult(
        teacher_proba_all=teacher_proba_all,
        xgb_meta_proba_all=xgb_meta_proba_all,
        rf_meta_proba_all=rf_meta_proba_all,
        tree_result=tree_res,
        use_xgb_meta_feature=use_xgb_meta_feature,
        use_xgb_teacher_distill=use_xgb_teacher_distill,
        xgb_guidance_mode=str(xgb_guidance_mode),
        distill_weight=float(distill_weight),
        distill_temperature=float(distill_temperature),
        auc_fit=float(auc_fit),
        auc_val=float(auc_val),
        auc_test=float(auc_test),
    )


__all__ = [
    "TeacherBackend",
    "TreeGuidanceResult",
    "TreeTeacherResult",
    "build_default_rf_teacher",
    "build_default_xgb_teacher",
    "fit_tree_teachers",
    "optimal_blend_val_auc",
    "prepare_tree_guidance",
]
