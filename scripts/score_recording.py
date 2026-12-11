"""Combine the step reports of one recording into WS8 metrics and a ranking score (WS6/WS8).

Official WS8 metrics written to `metrics_report.json` (and included in `ranking_report.json`):
* Dangerously Overfilled (%): fill bottles where (AI_tarra - lector_tarra) >= +0.500 kg,
  divided by the total presented bottles in the recording (e.g. 154 for 13_44).
* Push F3: F_beta with beta=3 (positive class = NOK / push), plus precision and recall.
* RMSDEV Tarra (g & kg): RMSE over ALL bottles sent to fill (AI_push_or_fill == 'fill'),
  using a safe 10.5 kg fallback when OCR tare is missing or rejected by confidence/range filters.

    py scripts/score_recording.py --recording 13_44
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gass import RESULTS  # noqa: E402
from gass.ground_truth import load_ground_truth  # noqa: E402
from gass.metrics import (  # noqa: E402
    RANKING_WEIGHTS,
    binary_metrics,
    ranking_score,
    sync_score,
    ws8_tare_fill_metrics,
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _parse_float(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    try:
        num = float(text)
    except ValueError:
        return None
    return None if math.isnan(num) else num


def _format_push_f3(metrics: dict) -> dict:
    return {
        "precision": metrics["nok_precision"],
        "recall": metrics["nok_recall"],
        "f3": metrics["f3"],
        "tp": metrics["tp"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tn": metrics["tn"],
        "false_alarm_rate": metrics["false_alarm_rate"],
        "accuracy": metrics["accuracy"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", required=True)
    parser.add_argument("--min-year", type=int, default=2025, help="certification valid if year >= this")
    parser.add_argument("--min-tare-support", type=float, default=0.15,
                        help="discard OCR tare readings with vote support below this before fallback")
    parser.add_argument("--min-tare-kg", type=float, default=5.0, help="minimum physically valid tare (kg)")
    parser.add_argument("--max-tare-kg", type=float, default=20.0, help="maximum physically valid tare (kg)")
    parser.add_argument("--fallback-tare-kg", type=float, default=10.5,
                        help="safe fallback tare (kg) for fill bottles without a valid OCR tare reading")
    parser.add_argument("--overfill-threshold-kg", type=float, default=0.5,
                        help="dangerous overfill threshold in kg (+500 g)")
    parser.add_argument("--total-bottles", type=int, default=None,
                        help="override total presented bottles in the recording (default: ground-truth workbook count)")
    parser.add_argument("--use-mean-all", action="store_true",
                        help="recompute OK/NOK from mean_all >= threshold instead of saved decision column")
    parser.add_argument("--dir", type=Path, default=None)
    args = parser.parse_args()
    folder = args.dir or RESULTS / "pipeline" / args.recording

    try:
        gt_df = load_ground_truth(args.recording)
        gt = gt_df.set_index("id")
    except FileNotFoundError:
        gt_df = None
        gt = None

    sync = load(folder / "sync_report.json")
    main_mode = sync.get("main_mode", "robust")
    robust = sync.get("modes", {}).get(main_mode, {})
    n_truth = args.total_bottles or (int(len(gt_df)) if gt_df is not None else sync.get("ground_truth_bottles", 0))
    if "reference" in robust:
        one_to_one = robust["reference"]["one_to_one"]
        sync_source = "reference frames"
    else:
        colour = load(folder / "colour_check.json")
        one_to_one = colour.get("aligned", 0)
        sync_source = "colour alignment (upper bound: aligned pairs)"
    parts = {"sync": sync_score(one_to_one, n_truth, robust.get("bottles_found", 0))}
    classification = load(folder / "classification_report.json")
    parts["visual_f2"] = classification.get("vs_classification (visual ground truth)", {}).get("f2", 0.0)
    ocr = load(folder / "ocr_report.json")
    parts["tare"] = ocr.get("tare_score_partial_credit", 0.0)
    parts["year"] = ocr.get("year_score", 0.0)

    cls_rows_path = folder / "classification_per_bottle.csv"
    ocr_rows_path = folder / "ocr_predictions.csv"
    threshold = classification.get("threshold", 0.22)

    ws8_metrics: dict = {
        "recording": args.recording,
        "total_bottles_presented": n_truth,
        "decision_source": "mean_all >= threshold" if args.use_mean_all else "classification_per_bottle.csv decision",
        "ocr_filter": {
            "min_tare_support": args.min_tare_support,
            "tare_range_kg": [args.min_tare_kg, args.max_tare_kg],
            "fallback_tare_kg": args.fallback_tare_kg,
        },
    }

    report = {
        "recording": args.recording,
        "total_bottles_presented": n_truth,
        "weights": RANKING_WEIGHTS,
        "parts": parts,
        "sync_source": sync_source,
        "ranking_score": ranking_score(parts),
    }

    if cls_rows_path.is_file() and ocr_rows_path.is_file():
        with ocr_rows_path.open(newline="", encoding="utf-8") as handle:
            ocr_by_id = {r["bottle_id"]: r for r in csv.DictReader(handle)}

        pred_push_visual, truth_visual = [], []
        pred_push_status, truth_status = [], []
        fill_tare_pairs: list[tuple[float | None, float]] = []
        all_tare_pairs: list[tuple[float | None, float]] = []
        n_fill_total = 0
        n_push_total = 0

        with cls_rows_path.open(newline="", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                gt_id_f = _parse_float(r.get("gt_id"))
                gt_id = int(gt_id_f) if gt_id_f is not None else None
                # Skip placeholder/invalid workbook rows (e.g. year == 1900 filtered out of gt).
                if gt is not None and (gt_id is None or gt_id not in gt.index):
                    continue

                ocr_row = ocr_by_id.get(r["bottle_id"], {})
                year = _parse_float(ocr_row.get("year"))
                expired = year is not None and int(year) < args.min_year

                if args.use_mean_all and r.get("mean_all") not in (None, ""):
                    visual_nok = float(r["mean_all"]) >= threshold
                else:
                    visual_nok = r["decision"] == "NOK"

                ai_push = visual_nok or expired
                if ai_push:
                    n_push_total += 1
                else:
                    n_fill_total += 1

                gt_cls = gt.loc[gt_id, "classification"] if gt is not None else (r.get("gt_classification") or "").lower()
                gt_status = gt.loc[gt_id, "primagaz_status"] if gt is not None else (r.get("gt_primagaz_status") or "").upper()
                if gt_cls in ("ok", "nok"):
                    pred_push_visual.append(ai_push)
                    truth_visual.append(gt_cls == "nok")
                if gt_status in ("OK", "NOK"):
                    pred_push_status.append(ai_push)
                    truth_status.append(gt_status == "NOK")

                raw_tare = _parse_float(ocr_row.get("tare"))
                tare_support = _parse_float(ocr_row.get("tare_support")) or 0.0
                valid_tare = (
                    raw_tare
                    if (
                        raw_tare is not None
                        and tare_support >= args.min_tare_support
                        and args.min_tare_kg <= raw_tare <= args.max_tare_kg
                    )
                    else None
                )

                if gt is not None:
                    truth_row = gt.loc[gt_id]
                    lector_tarra = (
                        float(truth_row["tarra"])
                        if not math.isnan(truth_row["tarra"]) and not bool(truth_row["tarra_uncertain"])
                        else None
                    )
                else:
                    lector_tarra = _parse_float(ocr_row.get("gt_tarra"))

                if lector_tarra is not None:
                    all_tare_pairs.append((valid_tare, lector_tarra))
                    if not ai_push:
                        fill_tare_pairs.append((valid_tare, lector_tarra))

        push_visual_m = binary_metrics(pred_push_visual, truth_visual, beta=3.0)
        push_status_m = binary_metrics(pred_push_status, truth_status, beta=3.0)
        tare_fill_m = ws8_tare_fill_metrics(
            fill_tare_pairs,
            total_bottles_presented=n_truth,
            fallback_tare_kg=args.fallback_tare_kg,
            overfill_threshold_kg=args.overfill_threshold_kg,
        )
        all_ocr_read = sum(1 for p, _ in all_tare_pairs if p is not None)
        ocr_cov_all_pct = round(100.0 * all_ocr_read / len(all_tare_pairs), 2) if all_tare_pairs else 0.0

        ws8_metrics.update({
            "bottles_evaluated": n_push_total + n_fill_total,
            "ai_push_count": n_push_total,
            "ai_fill_count": n_fill_total,
            "dangerously_overfilled": {
                "overfilled_count": tare_fill_m["overfilled_count"],
                "overfilled_percent": tare_fill_m["overfilled_percent"],
                "total_bottles_presented": tare_fill_m["total_bottles_presented"],
                "fill_bottles_evaluated": tare_fill_m["fill_bottles_evaluated"],
                "threshold_kg": tare_fill_m["overfilled_threshold_kg"],
                "rule": f"(AI_tarra - lector_tarra) >= +{args.overfill_threshold_kg:.3f} kg on AI_push_or_fill == 'fill'",
            },
            "push_f3_vs_visual_gt": {
                "rule": f"push if visually NOK or read year < {args.min_year} (positive class = NOK, beta = 3)",
                **_format_push_f3(push_visual_m),
            },
            "push_f3_vs_primagaz_status": {
                "rule": f"push if visually NOK or read year < {args.min_year} vs Primagaz_status (positive class = NOK, beta = 3)",
                **_format_push_f3(push_status_m),
            },
            "rmsdev_tarra": {
                "rmsdev_g": tare_fill_m["rmsdev_g"],
                "rmsdev_kg": tare_fill_m["rmsdev_kg"],
                "ocr_coverage_fill_percent": tare_fill_m["ocr_coverage_fill_percent"],
                "ocr_coverage_all_percent": ocr_cov_all_pct,
                "fill_bottles_evaluated": tare_fill_m["fill_bottles_evaluated"],
                "fill_bottles_ocr_read": tare_fill_m["fill_bottles_ocr_read"],
                "fill_bottles_fallback_used": tare_fill_m["fill_bottles_fallback_used"],
                "fallback_tare_kg": tare_fill_m["fallback_tare_kg"],
                "all_bottles_with_lector_tarra": len(all_tare_pairs),
                "all_bottles_ocr_read_after_filter": all_ocr_read,
            },
        })

        report["final_decision_vs_primagaz_status"] = {
            "rule": f"push out if visually NOK or read year < {args.min_year}",
            **push_status_m,
        }
        report["ws8_metrics"] = ws8_metrics

    (folder / "metrics_report.json").write_text(json.dumps(ws8_metrics, indent=2), encoding="utf-8")
    (folder / "ranking_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(ws8_metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
