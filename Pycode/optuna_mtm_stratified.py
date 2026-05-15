"""Optuna objectives for MTM: tune on validation metrics only (see ``create_mtm_optuna_objective``)."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import numpy as np
import optuna

from multitask_model import (
    pick_median_repeat_index_from_val_results,
    train_evaluate_MTM,
    _val_skill_scalar_from_eval_dict,
)


def val_metric_from_result(res: dict, metric: str) -> float:
    """Scalar from one validation ``evaluate_model`` dict."""
    if metric == "rocauc":
        return float(res.get("rocauc", np.nan))
    return float(_val_skill_scalar_from_eval_dict(res, metric))


def median_repeat_index_from_scores(scores: list) -> int:
    """Index of the median value among finite scores (matches 'median repeat' spirit)."""
    s = np.asarray(scores, dtype=float)
    ok = np.isfinite(s)
    if not np.any(ok):
        return 0
    idxs = np.where(ok)[0]
    order = idxs[np.argsort(s[ok])]
    return int(order[len(order) // 2])


def select_val_result_for_objective(
    results_val: list,
    *,
    optimize_metric: str,
    repeat_pick_metric: Optional[str],
) -> tuple[int, dict]:
    """Pick repeat index (median under ``repeat_pick_metric``) and return that validation result dict."""
    pick = repeat_pick_metric
    if pick is None:
        pick = optimize_metric if optimize_metric != "rocauc" else "rocauc"

    if pick == "rocauc":
        scores = [val_metric_from_result(r, "rocauc") for r in results_val]
        idx = median_repeat_index_from_scores(scores)
    else:
        idx, _ = pick_median_repeat_index_from_val_results(results_val, metric=pick)
    return idx, results_val[idx]


def suggest_mtm_hyperparams(
    trial: optuna.Trial,
    *,
    suggest_dropout: bool = True,
    suggest_batch: bool = True,
    suggest_imbalance: bool = True,
    suggest_loss_scales: bool = False,
    suggest_extended: bool = False,
    suggest_early_stop_mode: bool = False,
    suggest_calibration: bool = False,
) -> Dict[str, Any]:
    """Trial suggestions for MTM training knobs (lr, dropout, batch, imbalance, optional extended flags)."""
    h: Dict[str, Any] = {}

    h["lr"] = trial.suggest_float("lr", 1e-5, 5e-4, log=True)
    h["weight_decay"] = trial.suggest_float("weight_decay", 1e-7, 5e-4, log=True)

    if suggest_dropout:
        h["dropout_prob"] = trial.suggest_float("dropout_prob", 0.1, 0.45)

    if suggest_batch:
        h["batch_size"] = trial.suggest_categorical("batch_size", [32, 48, 64, 96, 128])

    if suggest_imbalance:
        h["pos_weight_multiplier"] = trial.suggest_float("pos_weight_multiplier", 0.8, 2.5)
        h["max_pos_weight"] = trial.suggest_float("max_pos_weight", 3.0, 12.0)
        h["focal_scale"] = trial.suggest_float("focal_scale", 0.5, 1.5)
        h["focal_gamma"] = trial.suggest_float("focal_gamma", 1.0, 3.0)
        h["focal_alpha_neg"] = trial.suggest_float("focal_alpha_neg", 0.1, 0.45)
        h["focal_alpha_pos"] = trial.suggest_float("focal_alpha_pos", 0.55, 0.95)
        if h["focal_alpha_pos"] <= h["focal_alpha_neg"]:
            h["focal_alpha_pos"] = h["focal_alpha_neg"] + 1e-3

    if suggest_loss_scales:
        h["cls_loss_scale"] = trial.suggest_float("cls_loss_scale", 0.9, 1.8)
        h["reg_loss_scale"] = trial.suggest_float("reg_loss_scale", 0.6, 2.0)

    if suggest_extended:
        h["train_sampler_mode"] = trial.suggest_categorical("train_sampler_mode", ["balanced", "shuffle"])
        h["threshold_t_min"] = trial.suggest_float("threshold_t_min", 0.03, 0.18)
        h["threshold_t_max"] = trial.suggest_float("threshold_t_max", 0.88, 0.99)
        if h["threshold_t_min"] >= h["threshold_t_max"]:
            h["threshold_t_max"] = min(0.999, float(h["threshold_t_min"]) + 0.08)
        # None = unconstrained FPR when optimizing threshold_metric on val
        h["threshold_skill_max_fpr"] = trial.suggest_categorical(
            "threshold_skill_max_fpr",
            [None, 0.15, 0.22, 0.28, 0.35],
        )
        h["cls_label_smoothing"] = trial.suggest_float("cls_label_smoothing", 0.0, 0.07)
        h["reg_branch_lr_mult"] = trial.suggest_float("reg_branch_lr_mult", 1.2, 3.5)

    if suggest_early_stop_mode:
        h["early_stop_on"] = trial.suggest_categorical("early_stop_on", ["val_skill", "val_auc"])

    if suggest_calibration:
        h["calibrate_cls_temperature"] = trial.suggest_categorical(
            "calibrate_cls_temperature", [False, True]
        )

    return h


def create_mtm_optuna_objective(
    train_evaluate_fn: Callable[..., Any],
    *,
    tensor_args: Dict[str, Any],
    fixed_kwargs: Dict[str, Any],
    optimize_metric: str = "min_tss_hss",
    repeat_pick_metric: Optional[str] = None,
    n_repeats: int = 1,
    suggest_kw: Optional[Dict[str, Any]] = None,
    prune_on_nonfinite: bool = True,
) -> Callable[[optuna.Trial], float]:
    """Return an objective that maximizes ``optimize_metric`` on validation (trial params merged into ``fixed_kwargs``)."""
    suggest_kw = dict(suggest_kw or {})

    def objective(trial: optuna.Trial) -> float:
        trial_hparams = suggest_mtm_hyperparams(trial, **suggest_kw)
        kw = dict(fixed_kwargs)
        kw.update(trial_hparams)
        kw["n_repeats"] = int(n_repeats)

        # Fast, quiet evaluation during search
        kw.setdefault("resultsOutput", False)
        kw.setdefault("track_cost", True)
        kw.setdefault("collect_test_raw_outputs", False)
        kw.setdefault("collect_val_raw_outputs", False)
        kw.setdefault("collect_train_raw_outputs", False)
        kw.setdefault("eval_verbose", False)

        try:
            _, _, _, results_val, _, _cost = train_evaluate_fn(**tensor_args, **kw)
        except Exception as e:
            raise optuna.TrialPruned() from e

        if not results_val:
            raise optuna.TrialPruned()

        rpick = repeat_pick_metric
        if rpick is None:
            if optimize_metric == "rocauc":
                rpick = "rocauc"
            else:
                rpick = kw.get("repeat_selection_metric") or kw.get("early_stop_skill_metric") or optimize_metric

        idx, res = select_val_result_for_objective(
            results_val,
            optimize_metric=optimize_metric,
            repeat_pick_metric=rpick,
        )
        score = val_metric_from_result(res, optimize_metric)

        trial.set_user_attr("selected_repeat_idx", int(idx))
        trial.set_user_attr("repeat_pick_metric_used", str(rpick))

        if prune_on_nonfinite and not np.isfinite(score):
            raise optuna.TrialPruned()
        return float(score)

    return objective


def run_study(
    *,
    tensor_args: Dict[str, Any],
    fixed_kwargs: Dict[str, Any],
    n_trials: int = 30,
    optimize_metric: str = "min_tss_hss",
    study_name: str = "mtm_hpo",
    storage: Optional[str] = None,
    n_repeats: int = 1,
    seed: int = 0,
    **objective_kw: Any,
) -> optuna.Study:
    """Convenience: create study and optimize. Same arguments as ``create_mtm_optuna_objective`` plus ``n_trials``."""
    objective = create_mtm_optuna_objective(
        train_evaluate_MTM,
        tensor_args=tensor_args,
        fixed_kwargs=fixed_kwargs,
        optimize_metric=optimize_metric,
        n_repeats=n_repeats,
        **objective_kw,
    )
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        storage=storage,
        sampler=sampler,
        load_if_exists=storage is not None,
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    return study
