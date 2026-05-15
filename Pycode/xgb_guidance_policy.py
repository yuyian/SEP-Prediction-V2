"""Heuristic tree-teacher guidance (meta / distill / off) from fit/val diagnostics only — not for test-driven selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

GuidanceMode = Literal["off", "meta", "distill", "meta+distill"]


@dataclass(frozen=True)
class GuidanceSuggestion:
    mode: GuidanceMode
    distill_weight: float
    distill_temperature: float
    rationale: str
    diagnostics: dict[str, Any]


def _adaptive_distill_weight(
    *,
    auc_val: float,
    gap: float,
    n_fit: int,
    n_pos_fit: int | None,
    base: float,
    n_low: float,
    n_pos_low: int,
    gap_soft: float,
) -> float:
    """Distill weight scaled by val AUC, fit–val gap, and sample size."""
    # Gap factor: 1 at gap=0, decreases linearly to 0 at gap_soft.
    g_fac = max(0.0, 1.0 - max(0.0, gap) / max(gap_soft, 1e-6))
    # Val AUC factor: 0 at 0.5, 1 at 1.0.
    v_fac = max(0.0, min(1.0, (auc_val - 0.5) / 0.5))
    # Sample size factors.
    n_fac = max(0.25, min(1.0, float(n_fit) / max(float(n_low), 1.0)))
    if n_pos_fit is None:
        p_fac = 1.0
    else:
        p_fac = max(0.25, min(1.0, float(n_pos_fit) / max(float(n_pos_low), 1.0)))
    w = float(base) * g_fac * v_fac * n_fac * p_fac
    return max(0.0, w)


def suggest_xgb_guidance_mode(
    auc_fit: float,
    auc_val: float,
    n_fit: int,
    n_pos_fit: int | None = None,
    *,
    tau_weak: float = 0.60,
    tau_gap_off: float = 0.2,
    tau_gap: float = 0.06,
    tau_gap_strict: float = 0.04,
    auc_fit_near_perfect: float = 0.99,
    auc_fit_extreme: float = 0.9995,
    tau_gap_extreme: float = 0.03,
    tau_gap_soft_distill: float = 0.08,
    n_low: float = 5000.0,
    n_pos_low: int = 80,
    distill_default: float = 0.02,
    distill_small: float = 0.003,
    temperature: float = 2.0,
) -> GuidanceSuggestion:
    """Return guidance mode and distill weight from teacher AUCs on fit/val and row counts (thresholds are tunable kwargs)."""
    auc_fit = float(auc_fit)
    auc_val = float(auc_val)
    gap = auc_fit - auc_val

    diag: dict[str, Any] = {
        "auc_fit": auc_fit,
        "auc_val": auc_val,
        "gap_fit_val": gap,
        "n_fit": int(n_fit),
        "n_pos_fit": None if n_pos_fit is None else int(n_pos_fit),
    }

    small_n = n_fit < n_low or (n_pos_fit is not None and n_pos_fit < n_pos_low)

    # 1) Weak teacher on val → avoid injecting / distilling
    if auc_val < tau_weak:
        return GuidanceSuggestion(
            mode="off",
            distill_weight=0.0,
            distill_temperature=temperature,
            rationale=f"AUC_val={auc_val:.4f} < tau_weak={tau_weak}: teacher weak on validation; use off (or re-tune tree with stronger regularization).",
            diagnostics=diag,
        )

    # 2) Severe fit–val gap → teacher memorization; meta column can still hurt generalization
    if gap > tau_gap_off:
        return GuidanceSuggestion(
            mode="off",
            distill_weight=0.0,
            distill_temperature=temperature,
            rationale=f"gap_fit_val={gap:.4f} > tau_gap_off={tau_gap_off}: severe teacher overfit; disable tree guidance.",
            diagnostics=diag,
        )

    # 2b) Saturated AUC on fit (e.g. RF interpolating tabular rows): distillation chases non-generalizing soft labels.
    if auc_fit >= 0.9995:
        return GuidanceSuggestion(
            mode="meta",
            distill_weight=0.0,
            distill_temperature=temperature,
            rationale=(
                f"AUC_fit={auc_fit:.4f} >= 0.9995: saturated teacher on fit; disable distill, keep meta feature only."
            ),
            diagnostics=diag,
        )

    # 3a) Extreme near-perfect fit AUC: even tiny gaps can hurt distill calibration
    if auc_fit >= auc_fit_extreme and gap > tau_gap_extreme:
        return GuidanceSuggestion(
            mode="meta",
            distill_weight=0.0,
            distill_temperature=temperature,
            rationale=(
                f"AUC_fit={auc_fit:.4f} >= {auc_fit_extreme} with gap={gap:.4f} > {tau_gap_extreme}: "
                "extremely sharp teacher; disable distill and keep meta only."
            ),
            diagnostics=diag,
        )

    # 3b) Near-perfect fit AUC: even small gaps imply memorization → no distill
    if auc_fit >= auc_fit_near_perfect and gap > tau_gap_strict:
        return GuidanceSuggestion(
            mode="meta",
            distill_weight=0.0,
            distill_temperature=temperature,
            rationale=f"AUC_fit={auc_fit:.4f} >= {auc_fit_near_perfect} and gap={gap:.4f} > {tau_gap_strict}: near-saturated teacher; disable distill.",
            diagnostics=diag,
        )

    # 3c) Clear overfit on fit vs val → distill matches bad soft targets; keep meta channel optional
    if gap > tau_gap:
        return GuidanceSuggestion(
            mode="meta",
            distill_weight=0.0,
            distill_temperature=temperature,
            rationale=f"gap_fit_val={gap:.4f} > tau_gap={tau_gap}: teacher overfits fit; disable distill, allow meta feature only.",
            diagnostics=diag,
        )

    # 4) Small sample: prefer meta; distill is usually unstable/noisy
    if small_n:
        return GuidanceSuggestion(
            mode="meta",
            distill_weight=0.0,
            distill_temperature=temperature,
            rationale=f"Small-n regime (n_fit={n_fit}, n_pos_fit={n_pos_fit}): prefer meta without distill; if you insist on distill, cap weight at distill_small in the notebook.",
            diagnostics=diag,
        )

    # 5) Healthy regime: meta+distill with adaptive weight (not fixed).
    # This keeps automatic behavior robust across changing feature subsets.
    w = _adaptive_distill_weight(
        auc_val=auc_val,
        gap=gap,
        n_fit=n_fit,
        n_pos_fit=n_pos_fit,
        base=distill_default,
        n_low=n_low,
        n_pos_low=n_pos_low,
        gap_soft=tau_gap_soft_distill,
    )
    # If adaptive weight is too tiny, prefer pure meta to avoid noisy extra term.
    if w < distill_small:
        return GuidanceSuggestion(
            mode="meta",
            distill_weight=0.0,
            distill_temperature=temperature,
            rationale=(
                f"Adaptive distill weight collapsed (w={w:.4f} < distill_small={distill_small}); "
                "use meta only."
            ),
            diagnostics={**diag, "adaptive_distill_weight": w},
        )

    return GuidanceSuggestion(
        mode="meta+distill",
        distill_weight=w,
        distill_temperature=temperature,
        rationale=(
            "Teacher shows adequate val AUC and moderate fit–val gap; "
            f"meta+distill with adaptive weight w={w:.4f}."
        ),
        diagnostics={**diag, "adaptive_distill_weight": w},
    )


__all__ = ["GuidanceSuggestion", "suggest_xgb_guidance_mode", "GuidanceMode"]
