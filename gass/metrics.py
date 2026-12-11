"""Performance metrics that follow the lecturer's feedback.

WS7 feedback on OCR metrics: precision/recall do not fit a predicted *number*, and a
prediction of 5.2 kg should not be scored the same as 5000 kg when the truth is 5 kg.
So we report *how* wrong a reading is, and we treat tare and year differently:

* tare (kg): what matters is the size of the error, because the filling station uses
  it to compute the gas mass -> coverage, mean absolute error, share within 0.1 kg.
* year: what matters is the decision it drives (certification still valid or not)
  -> coverage, exact-year accuracy, mean absolute error in years and accuracy of the
  pass/fail decision.

Coverage (how many bottles got a reading at all) is always reported next to the
error, so a method cannot look good by only answering easy bottles.
"""

from __future__ import annotations

import math
import statistics


def tare_metrics(pairs: list[tuple[float | None, float]]) -> dict:
    """pairs: (predicted tare or None, true tare) for bottles with a known true tare."""
    n = len(pairs)
    read = [(p, t) for p, t in pairs if p is not None]
    errors = [abs(p - t) for p, t in read]
    out = {"bottles": n, "read": len(read), "coverage": round(len(read) / n, 4) if n else None}
    if errors:
        out.update({
            "mae_kg": round(statistics.mean(errors), 3),
            "median_abs_error_kg": round(statistics.median(errors), 3),
            "rmse_kg": round(math.sqrt(statistics.mean(e * e for e in errors)), 3),
            "exact_0.1kg": round(sum(e < 0.05 for e in errors) / len(errors), 4),
            "within_0.2kg": round(sum(e <= 0.2 + 1e-9 for e in errors) / len(errors), 4),
            "gross_errors_over_1kg": sum(e > 1.0 for e in errors),
            # usable = read AND within 0.1 kg, over all bottles: one number for ranking
            "usable_rate": round(sum(e <= 0.1 + 1e-9 for e in errors) / n, 4),
        })
    return out


def year_metrics(pairs: list[tuple[int | None, int]], min_valid_year: int = 2025) -> dict:
    """pairs: (predicted year or None, true year). Decision: valid if year >= min_valid_year."""
    n = len(pairs)
    read = [(p, t) for p, t in pairs if p is not None]
    out = {"bottles": n, "read": len(read), "coverage": round(len(read) / n, 4) if n else None,
           "decision_rule": f"certified if year >= {min_valid_year}"}
    if read:
        errors = [abs(p - t) for p, t in read]
        decision_ok = [(p >= min_valid_year) == (t >= min_valid_year) for p, t in read]
        out.update({
            "exact": round(sum(e == 0 for e in errors) / len(read), 4),
            "mae_years": round(statistics.mean(errors), 3),
            "decision_accuracy": round(sum(decision_ok) / len(read), 4),
            "wrong_expired_decisions": sum(1 for (p, t), ok in zip(read, decision_ok) if not ok),
            "usable_rate": round(sum(e == 0 for e in errors) / n, 4),
        })
    return out


def tare_score(pairs: list[tuple[float | None, float]], tolerance_kg: float = 0.5) -> float:
    """Partial credit per bottle: 1 - |error| / tolerance (floored at 0); unread = 0.

    Truth 5.0 kg: reading 5.0 -> 1.0, 5.2 -> 0.6, 5000 -> 0.0. This scores *how* wrong
    a reading is, as asked in the WS7 feedback.
    """
    if not pairs:
        return 0.0
    return round(sum(0.0 if p is None else max(0.0, 1 - abs(p - t) / tolerance_kg) for p, t in pairs) / len(pairs), 4)


def year_score(pairs: list[tuple[int | None, int]], min_valid_year: int = 2025) -> float:
    """1 for the exact year, 0.5 for a wrong year with the right pass/fail decision, else 0."""
    if not pairs:
        return 0.0
    total = 0.0
    for p, t in pairs:
        if p is None:
            continue
        if p == t:
            total += 1.0
        elif (p >= min_valid_year) == (t >= min_valid_year):
            total += 0.5
    return round(total / len(pairs), 4)


def sync_score(one_to_one: int, n_truth: int, n_predicted: int) -> float:
    """Bottles matched exactly once, divided by max(truth, predicted): punishes misses and extras."""
    denominator = max(n_truth, n_predicted)
    return round(one_to_one / denominator, 4) if denominator else 0.0


RANKING_WEIGHTS = {"sync": 0.25, "visual_f2": 0.30, "tare": 0.25, "year": 0.20}


def ranking_score(parts: dict[str, float], weights: dict[str, float] = RANKING_WEIGHTS) -> float:
    """One number (0-100) to rank solutions; parts are the 0-1 component scores."""
    return round(100 * sum(weights[k] * parts.get(k, 0.0) for k in weights), 1)


def binary_metrics(pred: list[bool], truth: list[bool], beta: float = 2.0) -> dict:
    """NOK = positive class. F_beta weights recall higher (beta=2 or WS8 beta=3)."""
    tp = sum(p and t for p, t in zip(pred, truth))
    fp = sum(p and not t for p, t in zip(pred, truth))
    fn = sum(t and not p for p, t in zip(pred, truth))
    tn = sum(not p and not t for p, t in zip(pred, truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    b2 = beta * beta
    fbeta = (1 + b2) * precision * recall / (b2 * precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "nok_precision": round(precision, 4), "nok_recall": round(recall, 4),
            f"f{beta:g}": round(fbeta, 4),
            "false_alarm_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0,
            "accuracy": round((tp + tn) / len(pred), 4) if pred else None}


def ws8_tare_fill_metrics(
    fill_pairs: list[tuple[float | None, float]],
    total_bottles_presented: int,
    fallback_tare_kg: float = 10.5,
    overfill_threshold_kg: float = 0.5,
) -> dict:
    """WS8 metrics on all bottles sent to the filling station (AI_push_or_fill == 'fill').

    fill_pairs: (valid OCR tare or None, lector ground-truth tare) for fill bottles with
    a known lector tare. Unread bottles receive `fallback_tare_kg` before computing RMSE
    and dangerous overfill (+500 g).
    """
    n_fill = len(fill_pairs)
    n_ocr_read = sum(1 for p, _ in fill_pairs if p is not None)
    n_fallback = n_fill - n_ocr_read
    signed_errors = [(fallback_tare_kg if p is None else p) - t for p, t in fill_pairs]
    overfilled_count = sum(1 for diff in signed_errors if diff >= overfill_threshold_kg - 1e-9)
    overfilled_pct = round(100.0 * overfilled_count / total_bottles_presented, 4) if total_bottles_presented else 0.0
    if signed_errors:
        rmsdev_kg = math.sqrt(statistics.mean(e * e for e in signed_errors))
        rmsdev_g = rmsdev_kg * 1000.0
    else:
        rmsdev_kg = None
        rmsdev_g = None
    return {
        "total_bottles_presented": total_bottles_presented,
        "fill_bottles_evaluated": n_fill,
        "fill_bottles_ocr_read": n_ocr_read,
        "fill_bottles_fallback_used": n_fallback,
        "fallback_tare_kg": fallback_tare_kg,
        "ocr_coverage_fill_percent": round(100.0 * n_ocr_read / n_fill, 2) if n_fill else 0.0,
        "overfilled_count": overfilled_count,
        "overfilled_threshold_kg": overfill_threshold_kg,
        "overfilled_percent": overfilled_pct,
        "rmsdev_kg": round(rmsdev_kg, 4) if rmsdev_kg is not None else None,
        "rmsdev_g": round(rmsdev_g, 1) if rmsdev_g is not None else None,
    }
