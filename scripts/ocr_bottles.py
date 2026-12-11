"""Step 5 of the pipeline (WS6): read tare weight and year from the bottle crops.

For every synchronised bottle, all its crops (several frames x 3 cameras, made by
extract_bottle_crops.py) are read with EasyOCR. Text segments on the same line are
joined before the regular expressions are applied (the print "10.8 KG-2034" is often
split into "10.8" / "KG" / "-2034"), and the candidates of all crops are combined
with a confidence-weighted vote (gass/ocr_parse.py).

Each bottle is then compared once with its own workbook row (mapping from the
synchroniser), using the metrics in gass/metrics.py: coverage, mean absolute error
in kg, share within 0.1 kg for tare; coverage, exact year, error in years and
pass/fail decision accuracy for the year.

    py scripts/ocr_bottles.py --recording 14_55
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path.home() / "Library/Python/3.11/lib/python/site-packages"))
from gass import RESULTS  # noqa: E402
from gass.ground_truth import load_ground_truth  # noqa: E402
from gass.gt_mapping import load_mapping  # noqa: E402
from gass.metrics import tare_metrics, tare_score, year_metrics, year_score  # noqa: E402
from gass.ocr_parse import parse_text, vote  # noqa: E402


def join_lines(segments: list[tuple]) -> list[tuple[str, float]]:
    """Group EasyOCR segments (box, text, conf) into lines and join them left-to-right."""
    items = []
    for box, text, conf in segments:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append({"y": sum(ys) / 4, "h": max(ys) - min(ys), "x": min(xs), "text": text, "conf": float(conf)})
    items.sort(key=lambda i: i["y"])
    lines: list[list[dict]] = []
    for item in items:
        if lines and abs(item["y"] - lines[-1][-1]["y"]) <= 0.7 * max(item["h"], lines[-1][-1]["h"], 1):
            lines[-1].append(item)
        else:
            lines.append([item])
    joined = []
    for line in lines:
        if len(line) < 2:
            continue
        line.sort(key=lambda i: i["x"])
        joined.append((" ".join(i["text"] for i in line), min(i["conf"] for i in line)))
    return joined


def enhance_luminance_clahe(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply clean local contrast enhancement (CLAHE on LAB luminance L-channel) without halo artifacts."""
    if image.ndim == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lum = lab[:, :, 0]
    else:
        lum = image
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(lum)


def slice_native_band(crop: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Slice the vertical collar/shoulder inkjet band directly on the native-resolution crop."""
    h = crop.shape[0]
    y0 = max(0, min(h - 1, int(h * band[0])))
    y1 = max(y0 + 1, min(h, int(h * band[1])))
    return crop[y0:y1]


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 polygon points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _quad_geometry(quad: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Return (center, width, height, angle_rad) for an ordered 4-point text quad."""
    ordered = _order_quad_points(quad)
    top_vec = ordered[1] - ordered[0]
    left_vec = ordered[3] - ordered[0]
    width = float(np.linalg.norm(top_vec))
    height = float(np.linalg.norm(left_vec))
    angle = math.atan2(float(top_vec[1]), float(top_vec[0]))
    center = ordered.mean(axis=0)
    return center, width, height, angle


def _merge_text_quads(quads: list[np.ndarray]) -> list[np.ndarray]:
    """Merge nearby horizontal or tilted text boxes on the same inkjet line into one unified oriented quad."""
    if len(quads) <= 1:
        return [_order_quad_points(q) for q in quads]

    items = []
    for q in quads:
        oq = _order_quad_points(q)
        c, w, h, ang = _quad_geometry(oq)
        items.append({"pts": oq, "c": c, "w": w, "h": h, "ang": ang})

    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            a, b = items[i], items[j]
            # Must have compatible orientation (within ~25 degrees) and similar text height.
            ang_diff = abs(a["ang"] - b["ang"])
            if ang_diff > math.pi:
                ang_diff = 2 * math.pi - ang_diff
            if ang_diff > math.radians(25.0):
                continue
            max_h = max(a["h"], b["h"], 1.0)
            min_h = min(a["h"], b["h"])
            if min_h < 0.35 * max_h:
                continue
            avg_ang = 0.5 * (a["ang"] + b["ang"])
            u = np.array([math.cos(avg_ang), math.sin(avg_ang)], dtype=np.float32)
            v = np.array([-math.sin(avg_ang), math.cos(avg_ang)], dtype=np.float32)
            delta = b["c"] - a["c"]
            perp_dist = abs(float(np.dot(delta, v)))
            para_gap = abs(float(np.dot(delta, u))) - 0.5 * (a["w"] + b["w"])
            # Same inkjet line: vertically aligned and horizontally within ~3 character heights.
            if perp_dist <= 0.75 * max_h and para_gap <= 3.2 * max_h:
                union(i, j)

    groups: dict[int, list[dict]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(items[i])

    merged_quads: list[np.ndarray] = []
    for grp in groups.values():
        if len(grp) == 1:
            merged_quads.append(grp[0]["pts"])
            continue
        # Project all cluster points onto the weighted average text axis (u, v) to build one clean oriented box.
        weights = np.array([g["w"] for g in grp], dtype=np.float32)
        avg_ang = float(np.average([g["ang"] for g in grp], weights=weights))
        u = np.array([math.cos(avg_ang), math.sin(avg_ang)], dtype=np.float32)
        v = np.array([-math.sin(avg_ang), math.cos(avg_ang)], dtype=np.float32)
        all_pts = np.vstack([g["pts"] for g in grp])
        us = all_pts @ u
        vs = all_pts @ v
        u0, u1 = float(us.min()), float(us.max())
        v0, v1 = float(vs.min()), float(vs.max())
        corners = np.array([
            u * u0 + v * v0,
            u * u1 + v * v0,
            u * u1 + v * v1,
            u * u0 + v * v1,
        ], dtype=np.float32)
        merged_quads.append(_order_quad_points(corners))
    return merged_quads


def _warp_native_quad(native_band: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    """Deskew and extract a text line polygon directly from the native-resolution band with generous line margins."""
    ordered = _order_quad_points(quad)
    top_vec = ordered[1] - ordered[0]
    left_vec = ordered[3] - ordered[0]
    width = float(np.linalg.norm(top_vec))
    height = float(np.linalg.norm(left_vec))
    if width < 14 or height < 8:
        return None
    u = top_vec / max(width, 1e-6)
    v = left_vec / max(height, 1e-6)
    # Generous horizontal margin along the inkjet line catches faint adjacent digits (e.g. '10.' before '5 KG').
    dx = max(24.0, 1.3 * height)
    dy = max(10.0, 0.35 * height)
    expanded = np.array([
        ordered[0] - u * dx - v * dy,
        ordered[1] + u * dx - v * dy,
        ordered[2] + u * dx + v * dy,
        ordered[3] - u * dx + v * dy,
    ], dtype=np.float32)
    out_w = max(24, int(round(width + 2 * dx)))
    out_h = max(16, int(round(height + 2 * dy)))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(expanded, dst)
    return cv2.warpPerspective(native_band, mat, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _prepare_roi_for_recognition(roi_bgr: np.ndarray, max_side: int, min_height: int = 56) -> np.ndarray:
    """Enhance local contrast (LAB luminance CLAHE) on a native text ROI; apply max_side ONLY after ROI cropping."""
    enhanced = enhance_luminance_clahe(roi_bgr, clip_limit=2.0)
    h, w = enhanced.shape[:2]
    if h < min_height:
        up = min_height / max(h, 1)
        enhanced = cv2.resize(enhanced, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        h, w = enhanced.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        enhanced = cv2.resize(enhanced, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return enhanced


def read_native_localized_rois(
    reader,
    native_band: np.ndarray,
    detect_max_side: int = 960,
    max_side: int = 960,
    rotation: bool = False,
) -> tuple[list[tuple], list[dict]]:
    """Two-stage coarse-to-fine OCR:
    1) Fast text localization (EasyOCR detect) on a CLAHE collar/shoulder band.
    2) Merge boxes into full oriented inkjet lines, warp/crop directly from the NATIVE-resolution
       band (zero prior downscale), enhance with LAB luminance CLAHE, and run OCR ONLY on those tight ROIs.
    """
    bh, bw = native_band.shape[:2]
    det_scale = min(1.0, detect_max_side / max(bh, bw))
    det_src = cv2.resize(native_band, None, fx=det_scale, fy=det_scale, interpolation=cv2.INTER_AREA) if det_scale < 1.0 else native_band
    det_img = enhance_luminance_clahe(det_src, clip_limit=2.0)

    horiz_lists, free_lists = reader.detect(
        det_img,
        min_size=12,
        text_threshold=0.55,
        low_text=0.30,
        link_threshold=0.35,
        mag_ratio=1.0,
        width_ths=0.9,
        ycenter_ths=0.6,
    )
    horiz_raw = horiz_lists[0] if horiz_lists else []
    free_raw = free_lists[0] if free_lists else []

    inv = 1.0 / det_scale
    max_text_h = 0.40 * bh
    candidate_quads: list[np.ndarray] = []
    for box in horiz_raw:
        x0, x1, y0, y1 = float(box[0]) * inv, float(box[1]) * inv, float(box[2]) * inv, float(box[3]) * inv
        if 8.0 <= (y1 - y0) <= max_text_h and (x1 - x0) >= 14.0:
            candidate_quads.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32))
    for poly in free_raw:
        quad_native = _order_quad_points(np.asarray(poly, dtype=np.float32) * inv)
        _, w_est, h_est, _ = _quad_geometry(quad_native)
        if 8.0 <= h_est <= max_text_h and w_est >= 14.0:
            candidate_quads.append(quad_native)

    merged_lines = _merge_text_quads(candidate_quads)

    segments: list[tuple] = []
    debug_rois: list[dict] = []
    rot_info = [15, 345] if rotation else None

    for line_quad in merged_lines:
        roi_bgr = _warp_native_quad(native_band, line_quad)
        if roi_bgr is None:
            continue
        roi_ready = _prepare_roi_for_recognition(roi_bgr, max_side=max_side)
        # Run readtext ONLY on this tiny localized native ROI strip (handles multi-word inkjet lines cleanly).
        rec = reader.readtext(roi_ready, rotation_info=rot_info, mag_ratio=1.0, width_ths=0.9, ycenter_ths=0.7)
        if not rec:
            rec = reader.recognize(roi_ready, detail=1, rotation_info=rot_info)
        rec = sorted(rec, key=lambda item: min(p[0] for p in item[0]))
        quad_list = [[float(p[0]), float(p[1])] for p in line_quad]
        line_texts = []
        line_confs = []
        for _, text, conf in rec:
            text_s = str(text).strip()
            if text_s:
                segments.append((quad_list, text_s, float(conf)))
                line_texts.append(text_s)
                line_confs.append(float(conf))
        if len(line_texts) >= 2:
            joined_line = " ".join(line_texts)
            min_conf = min(line_confs)
            segments.append((quad_list, joined_line, min_conf))
            debug_rois.append({"img": roi_ready, "text": joined_line, "conf": min_conf, "kind": "line"})
        elif len(line_texts) == 1:
            debug_rois.append({"img": roi_ready, "text": line_texts[0], "conf": line_confs[0], "kind": "line"})

    return segments, debug_rois


def _save_debug_roi(out_path: Path, roi_gray: np.ndarray, header: str) -> None:
    """Save a crisp visual debug image of the localized text ROI with a readable top banner."""
    vis = cv2.cvtColor(roi_gray, cv2.COLOR_GRAY2BGR) if roi_gray.ndim == 2 else roi_gray.copy()
    h, w = vis.shape[:2]
    target_w = max(w, 420)
    if target_w > w:
        pad_right = np.full((h, target_w - w, 3), 24, dtype=np.uint8)
        vis = np.hstack([vis, pad_right])
    banner = np.full((34, vis.shape[1], 3), 20, dtype=np.uint8)
    cv2.putText(banner, header[:72], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 140), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([banner, vis]), [cv2.IMWRITE_JPEG_QUALITY, 95])


def _select_camera_crops(cam_rows: list[dict], per_camera: int) -> list[dict]:
    """Select the sharpest, best-centered crops for a camera (preferring largest bbox area & middle slices)."""
    if not per_camera or len(cam_rows) <= per_camera:
        return cam_rows
    n = len(cam_rows)
    mid = (n - 1) / 2.0

    def _score(item: tuple[int, dict]) -> tuple[float, float]:
        idx, r = item
        try:
            area = (float(r["x2"]) - float(r["x1"])) * (float(r["y2"]) - float(r["y1"]))
        except (KeyError, ValueError):
            area = 0.0
        # Prefer centered visits (middle slices) and large bottle crops (avoid edge entry frames).
        centrality = 1.0 - abs(idx - mid) / max(mid, 1.0)
        return (area * (0.7 + 0.3 * centrality), centrality)

    ranked = sorted(enumerate(cam_rows), key=_score, reverse=True)
    return [r for _, r in ranked[:per_camera]]


def preprocess(crop, max_side: int, band: tuple[float, float] = (0.0, 1.0)):
    """Legacy whole-band preprocess: slice band natively, then limit size, luminance CLAHE."""
    band_crop = slice_native_band(crop, band)
    h, w = band_crop.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        band_crop = cv2.resize(band_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return enhance_luminance_clahe(band_crop, clip_limit=2.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", required=True)
    parser.add_argument("--dir", type=Path, default=None)
    parser.add_argument("--max-side", type=int, default=960,
                        help="max side applied ONLY after cropping the tight localized text ROI (default: 960)")
    parser.add_argument("--detect-max-side", type=int, default=960,
                        help="max side for fast Stage-1 text localization on the collar/shoulder band (default: 960)")
    parser.add_argument("--mag-ratio", type=float, default=1.0)
    parser.add_argument("--band", type=float, nargs=2, default=[0.18, 0.66],
                        help="vertical collar+shoulder band sliced at native resolution (cyan collar 20-35%%, black shoulder 34-63%%)")
    parser.add_argument("--no-localize", action="store_true",
                        help="disable Stage-1/Stage-2 native ROI text localization and run legacy whole-band readtext")
    parser.add_argument("--rotation", action="store_true",
                        help="also try +-15 degree recognition variants (4x slower, no clear gain on 14_55)")
    parser.add_argument("--per-camera", type=int, default=2,
                        help="crops per camera and bottle (0 = all); centered/largest crops chosen first")
    parser.add_argument("--cameras", nargs="+", default=None,
                        help="optional camera subset to read (e.g. front back_left); default: all cameras in crops_index.csv")
    parser.add_argument("--min-year", type=int, default=2025, help="certification valid if year >= this")
    parser.add_argument("--min-tare-support", type=float, default=0.15,
                        help="answer 'unread' when the winning tare has less vote support (default: 0.15)")
    parser.add_argument("--min-tare-kg", type=float, default=5.0, help="minimum physically valid tare (kg)")
    parser.add_argument("--max-tare-kg", type=float, default=20.0, help="maximum physically valid tare (kg)")
    parser.add_argument("--min-year-support", type=float, default=0.0,
                        help="answer 'unread' when the winning year has less vote support (tuned on 14_55)")
    parser.add_argument("--early-stop", action="store_true",
                        help="stop reading remaining crops of a bottle once tare and year reach --early-stop-support")
    parser.add_argument("--early-stop-support", type=float, default=0.35,
                        help="minimum vote support for both tare and year to trigger early stopping (default: 0.35)")
    parser.add_argument("--debug-rois-dir", default="debug_ocr_rois",
                        help="subfolder under results/pipeline/<rec>/ to save visual debug ROI crops (empty to disable)")
    parser.add_argument("--debug-rois-limit", type=int, default=10,
                        help="maximum number of visual debug ROI images to save (default: 10)")
    parser.add_argument("--limit-bottles", type=int, default=0, help="only the first N bottles (quick tests)")
    parser.add_argument("--out-suffix", default="", help="suffix for output files (experiments)")
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    folder = args.dir or RESULTS / "pipeline" / args.recording
    reader = None

    def get_reader():
        nonlocal reader
        if reader is None:
            import easyocr  # imported lazily so cached re-runs stay instant
            reader = easyocr.Reader(["en"], gpu=not args.no_gpu, download_enabled=True, verbose=False)
        return reader

    allowed_cameras = set(args.cameras) if args.cameras else None
    crops = defaultdict(list)
    with (folder / "crops_index.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if allowed_cameras is not None and row["camera"] not in allowed_cameras:
                continue
            crops[int(row["bottle_id"])].append(row)

    start = time.time()
    raw_rows, predictions = [], {}
    crops_processed = 0
    crops_skipped_early_stop = 0
    early_stopped_bottles = 0
    rois_localized_total = 0
    debug_saved = 0
    debug_dir = (folder / args.debug_rois_dir) if (args.debug_rois_dir and args.debug_rois_limit > 0) else None
    if debug_dir is not None and debug_dir.exists():
        shutil.rmtree(debug_dir)
    use_localize = not args.no_localize
    cache_tag = f"roi_v2_d{args.detect_max_side}" if use_localize else "band"
    bottle_ids = sorted(crops)[:args.limit_bottles] if args.limit_bottles else sorted(crops)
    for bottle_id in bottle_ids:
        readings = []
        rows = crops[bottle_id]
        if args.per_camera:
            by_cam = defaultdict(list)
            for row in rows:
                by_cam[row["camera"]].append(row)
            # Pick centered/largest crops per camera, then interleave cameras round-robin (360-degree coverage first).
            ordered = []
            cam_lists = [_select_camera_crops(cam_rows, args.per_camera) for cam_rows in by_cam.values()]
            for idx in range(args.per_camera):
                for cam_rows in cam_lists:
                    if idx < len(cam_rows):
                        ordered.append(cam_rows[idx])
            rows = ordered
        for crop_idx, row in enumerate(rows):
            # raw OCR output is cached per crop + settings, so the parser can be improved
            # and re-evaluated without running the (slow) OCR again
            cache = folder / "ocr_cache" / f"{row['path'].replace('/', '_').replace(chr(92), '_')}" \
                f"_{cache_tag}_{args.max_side}_{args.mag_ratio}_{args.band[0]}-{args.band[1]}_{int(args.rotation)}.json"
            debug_rois: list[dict] = []
            if cache.is_file():
                segments = json.loads(cache.read_text(encoding="utf-8"))
            else:
                band_rel = row.get("ocr_band_path")
                if band_rel and (folder / band_rel).is_file() and args.band == [0.18, 0.66]:
                    native_band = cv2.imread(str(folder / band_rel))
                else:
                    native_crop = cv2.imread(str(folder / row["path"]))
                    native_band = slice_native_band(native_crop, tuple(args.band))
                if use_localize:
                    segments, debug_rois = read_native_localized_rois(
                        get_reader(),
                        native_band,
                        detect_max_side=args.detect_max_side,
                        max_side=args.max_side,
                        rotation=args.rotation,
                    )
                    rois_localized_total += len(debug_rois)
                else:
                    image = preprocess(cv2.imread(str(folder / row["path"])), args.max_side, tuple(args.band))
                    segments = [([[float(x), float(y)] for x, y in box], text, float(conf)) for box, text, conf in
                                get_reader().readtext(image, rotation_info=[15, 345] if args.rotation else None,
                                                      mag_ratio=args.mag_ratio, width_ths=0.8, ycenter_ths=0.6)]
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(segments), encoding="utf-8")
            crops_processed += 1
            if debug_dir is not None and debug_saved < args.debug_rois_limit and debug_rois:
                for roi_idx, item in enumerate(debug_rois):
                    if debug_saved >= args.debug_rois_limit:
                        break
                    p_item = parse_text(item["text"])
                    if p_item["tare"] or p_item["year"]:
                        out_name = f"b{bottle_id:03d}_{row['camera']}_f{int(row['frame']):05d}_{item['kind']}_{roi_idx}.jpg"
                        hdr = f"b{bottle_id:03d} {row['camera']} ({item['kind']} c={item['conf']:.2f}): {item['text']}"
                        _save_debug_roi(debug_dir / out_name, item["img"], hdr)
                        debug_saved += 1
            texts = [(text, float(conf)) for _, text, conf in segments] + join_lines(segments)
            for text, conf in texts:
                parsed = parse_text(text)
                if parsed["tare"] or parsed["year"]:
                    readings.append({**parsed, "conf": conf})
                    raw_rows.append({"bottle_id": bottle_id, "camera": row["camera"], "frame": row["frame"],
                                     "text": text, "conf": round(conf, 3), "tare": parsed["tare"],
                                     "year": parsed["year"]})
            if args.early_stop and readings and crop_idx + 1 < len(rows):
                partial = vote(readings)
                tare_ok = (
                    partial["tare"] is not None
                    and args.min_tare_kg <= partial["tare"] <= args.max_tare_kg
                    and partial["tare_support"] >= args.early_stop_support
                )
                year_ok = partial["year"] is not None and partial["year_support"] >= args.early_stop_support
                if tare_ok and year_ok:
                    crops_skipped_early_stop += len(rows) - (crop_idx + 1)
                    early_stopped_bottles += 1
                    break
        result = vote(readings)
        if result["tare_support"] < args.min_tare_support or (
            result["tare"] is not None and not (args.min_tare_kg <= result["tare"] <= args.max_tare_kg)
        ):
            result["tare"] = None
        if result["year_support"] < args.min_year_support:
            result["year"] = None
        predictions[bottle_id] = result
        if bottle_id % 10 == 0:
            print(f"  bottle {bottle_id}: {predictions[bottle_id]} ({time.time() - start:.0f}s)", flush=True)

    with (folder / f"ocr_raw_readings{args.out_suffix}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["bottle_id", "camera", "frame", "text", "conf", "tare", "year"])
        writer.writeheader()
        writer.writerows(raw_rows)

    gt = load_ground_truth(args.recording).set_index("id")
    mapping, mapping_source = load_mapping(folder)
    tare_pairs, tare_pairs_scale, year_pairs, rows_out = [], [], [], []
    for bottle_id, pred in sorted(predictions.items()):
        gt_id = mapping.get(bottle_id)
        row = {"bottle_id": bottle_id, "gt_id": gt_id, **pred}
        if gt_id is not None and gt_id in gt.index:
            truth = gt.loc[gt_id]
            row.update(gt_tarra=truth["tarra"], gt_year=truth["year"], gt_pr_tare_kg=truth["pr_tare_kg"])
            if not math.isnan(truth["tarra"]) and not truth["tarra_uncertain"]:
                tare_pairs.append((pred["tare"], float(truth["tarra"])))
            if not math.isnan(truth["pr_tare_kg"]):
                tare_pairs_scale.append((pred["tare"], float(truth["pr_tare_kg"])))
            if not math.isnan(truth["year"]) and not truth["year_uncertain"]:
                year_pairs.append((pred["year"], int(truth["year"])))
        rows_out.append(row)

    with (folder / f"ocr_predictions{args.out_suffix}.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["bottle_id", "gt_id", "tare", "tare_support", "year", "year_support", "n_readings",
                  "gt_tarra", "gt_year", "gt_pr_tare_kg"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows_out)

    report = {
        "recording": args.recording,
        "engine": "EasyOCR (en) native-ROI detect+recognize + LAB-CLAHE + regex + weighted vote"
                  if use_localize else "EasyOCR (en) + regex + weighted vote",
        "settings": {"per_camera": args.per_camera, "cameras": args.cameras or "all",
                     "band": args.band, "max_side": args.max_side,
                     "detect_max_side": args.detect_max_side if use_localize else None,
                     "localize_rois": use_localize,
                     "mag_ratio": args.mag_ratio, "rotation": args.rotation,
                     "min_tare_support": args.min_tare_support,
                     "tare_range_kg": [args.min_tare_kg, args.max_tare_kg],
                     "min_year_support": args.min_year_support,
                     "early_stop": args.early_stop,
                     "early_stop_support": args.early_stop_support if args.early_stop else None},
        "compute": {
            "crops_processed": crops_processed,
            "rois_localized_total": rois_localized_total,
            "crops_skipped_early_stop": crops_skipped_early_stop,
            "early_stopped_bottles": early_stopped_bottles,
            "crops_saved_percent": round(
                100.0 * crops_skipped_early_stop / max(1, crops_processed + crops_skipped_early_stop), 2
            ),
            "debug_rois_saved": debug_saved,
        },
        "bottles": len(predictions), "mapping": mapping_source, "seconds": round(time.time() - start, 1),
        "tare_vs_lector_reading": tare_metrics(tare_pairs),
        "tare_vs_primagaz_scale": tare_metrics(tare_pairs_scale),
        "year": year_metrics(year_pairs, args.min_year),
        "tare_score_partial_credit": tare_score(tare_pairs),
        "year_score": year_score(year_pairs, args.min_year),
        "note": "Ground-truth values marked '?' or uncertain in the workbook are excluded.",
    }
    (folder / f"ocr_report{args.out_suffix}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
