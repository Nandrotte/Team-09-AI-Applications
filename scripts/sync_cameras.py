"""Step 2 of the pipeline: merge the per-camera tracks into one ID per bottle.

Reads `results/pipeline/<rec>/tracks_<camera>.csv` (from track_cameras.py), estimates
the frame offset of every camera against the front camera (or uses --offsets),
applies the lecturer's synchronisation rule (strict) and our robust variant, and
scores both against the ground truth:

* number of bottles vs. the workbook,
* per-bottle scores against the frame-level reference labels (when available).

Output: bottles_<mode>.csv, sync_report.json in the same folder.

    py scripts/sync_cameras.py --recording 14_55
    py scripts/sync_cameras.py --recording 14_55 --offsets back_left=35 back_right=5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gass import CAMERAS, RESULTS, video_path  # noqa: E402
from gass.colour import cyan_fraction  # noqa: E402
from gass.evaluation import evaluate_against_reference  # noqa: E402
from gass.ground_truth import load_ground_truth  # noqa: E402
from gass.reference_frames import load_reference_frames  # noqa: E402
from gass.sync import (build_combos, find_offset_peaks, load_biggest_boxes, read_bottles,  # noqa: E402
                       sync_robust, sync_strict, write_bottles)


def _sample_colour_agreement(
    recording: str,
    ref_cam: str,
    cam: str,
    ref_boxes: dict[int, tuple[int, tuple]],
    cam_boxes: dict[int, tuple[int, tuple]],
    offset: int,
    stride: int,
    max_samples: int = 30,
) -> float | None:
    """Measure cyan/black bottle-colour agreement between ref_cam and cam at a candidate offset.

    This disambiguates periodic 1-bottle-cycle peaks (~100 frames apart) where track purity alone
    can be similar even though the camera is looking at the previous/next bottle.
    """
    try:
        ref_vid = video_path(recording, ref_cam)
        cam_vid = video_path(recording, cam)
    except FileNotFoundError:
        return None
    # Pick one representative middle frame per ref track that also has a matched box in `cam`.
    by_track: dict[int, list[tuple[int, int]]] = {}
    for fr, (tid, _) in sorted(ref_boxes.items()):
        target = fr + offset
        matched_fr = target if target in cam_boxes else (target - 1 if stride > 1 and (target - 1) in cam_boxes else None)
        if matched_fr is not None:
            by_track.setdefault(tid, []).append((fr, matched_fr))
    reps = [pairs[len(pairs) // 2] for pairs in by_track.values() if len(pairs) >= 6]
    if not reps:
        return None
    step = max(1, len(reps) // max_samples)
    chosen = reps[::step][:max_samples]

    cap_ref = cv2.VideoCapture(str(ref_vid))
    cap_cam = cv2.VideoCapture(str(cam_vid))
    agree, compared = 0, 0
    try:
        for fr_ref, fr_cam in chosen:
            cap_ref.set(cv2.CAP_PROP_POS_FRAMES, fr_ref)
            ok1, img1 = cap_ref.read()
            cap_cam.set(cv2.CAP_PROP_POS_FRAMES, fr_cam)
            ok2, img2 = cap_cam.read()
            if not (ok1 and ok2):
                continue
            x1, y1, x2, y2 = (int(v) for v in ref_boxes[fr_ref][1])
            cx1, cy1, cx2, cy2 = (int(v) for v in cam_boxes[fr_cam][1])
            c1 = cyan_fraction(img1[max(0, y1):y2, max(0, x1):x2]) >= 0.25
            c2 = cyan_fraction(img2[max(0, cy1):cy2, max(0, cx1):cx2]) >= 0.25
            agree += int(c1 == c2)
            compared += 1
    finally:
        cap_ref.release()
        cap_cam.release()
    return round(agree / compared, 4) if compared else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recording", required=True)
    parser.add_argument("--cameras", nargs="+", default=list(CAMERAS), help="first = reference camera")
    parser.add_argument("--offsets", nargs="*", default=None,
                        help="camera=frames, e.g. back_left=35 (default: estimate automatically)")
    parser.add_argument("--k", type=int, default=6, help="consecutive samples needed for a new bottle")
    parser.add_argument("--min-area", type=float, default=0.08,
                        help="ignore boxes smaller than this fraction of the frame")
    parser.add_argument("--max-missing", type=int, default=1, help="robust mode: cameras allowed to miss")
    parser.add_argument("--main-mode", default="robust", choices=["strict", "robust"],
                        help="mode used by the next pipeline steps (default: robust)")
    parser.add_argument("--dir", type=Path, default=None)
    args = parser.parse_args()

    folder = args.dir or RESULTS / "pipeline" / args.recording
    meta = json.loads((folder / "tracks_meta.json").read_text(encoding="utf-8"))
    ref_cam = args.cameras[0]
    stride = meta[ref_cam]["stride"]
    fps = meta[ref_cam]["fps"]
    frame_area = meta[ref_cam]["width"] * meta[ref_cam]["height"]
    biggest = {c: load_biggest_boxes(folder / f"tracks_{c}.csv", args.min_area * frame_area) for c in args.cameras}

    offsets = {ref_cam: 0}
    offset_support = {}
    offset_colour_check = {}
    if args.offsets:
        offsets.update({k: int(v) for k, v in (item.split("=") for item in args.offsets)})
    else:
        for camera in args.cameras[1:]:
            peaks = find_offset_peaks(biggest[ref_cam], biggest[camera], stride=stride, min_separation=30, top_n=4)
            best_peak = peaks[0] if peaks else {"offset": 0, "score": 0.0, "purity": 0.0}
            if len(peaks) > 1:
                best_combined = -1.0
                for p in peaks:
                    col_acc = _sample_colour_agreement(
                        args.recording, ref_cam, camera, biggest[ref_cam], biggest[camera], p["offset"], stride
                    )
                    p["colour_agreement"] = col_acc
                    combined = p["score"] * (0.4 + 0.6 * col_acc) if col_acc is not None else p["score"]
                    p["combined_score"] = round(combined, 4)
                    if combined > best_combined:
                        best_combined = combined
                        best_peak = p
                offset_colour_check[camera] = peaks
            offsets[camera] = best_peak["offset"]
            offset_support[camera] = best_peak["score"]
    print("offsets (camera frame - reference frame):", offsets)
    if offset_colour_check:
        for cam, pks in offset_colour_check.items():
            summary = ", ".join(
                f"{p['offset']:+d} (ov_pur={p['score']:.3f}, col={p.get('colour_agreement')})" for p in pks
            )
            print(f"  {cam} peaks: {summary}")

    n_frames = min(meta[c]["frame_count"] - offsets.get(c, 0) for c in args.cameras)
    combos = build_combos(biggest, offsets, args.cameras, range(0, n_frames, stride), stride)

    gt = load_ground_truth(args.recording)
    try:
        reference = load_reference_frames(args.recording)
    except FileNotFoundError:
        reference = {}
    report = {"recording": args.recording, "main_mode": args.main_mode, "offsets": offsets, "offset_purity": offset_support,
              "offset_candidates": offset_colour_check,
              "k": args.k, "stride": stride, "min_area": args.min_area,
              "ground_truth_bottles": int(len(gt)), "reference_bottles": len(reference), "modes": {}}
    for mode in ("strict", "robust"):
        bottles = sync_strict(combos, args.k) if mode == "strict" else sync_robust(combos, args.k, args.max_missing)
        path = folder / f"bottles_{mode}.csv"
        write_bottles(path, bottles, args.cameras, offsets, fps)
        result = {"bottles_found": len(bottles), "count_error": len(bottles) - int(len(gt))}
        if reference:
            result["reference"] = evaluate_against_reference(read_bottles(path), reference)
            mapping = result["reference"].pop("mapping")
            if mode == args.main_mode:
                (folder / "bottle_to_gt_reference.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
        report["modes"][mode] = result
        ref = result.get("reference", {})
        print(f"{mode:6s}: {len(bottles)} bottles (ground truth {len(gt)})"
              + (f" | recall {ref['recall']} one-to-one {ref['one_to_one_rate']} exact-id {ref['exact_id_rate']}"
                 f" merged {len(ref['merged'])} split {len(ref['split_ids'])} false {len(ref['false_bottles'])}"
                 if ref else ""))
    (folder / "sync_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
