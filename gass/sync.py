"""Multi-camera synchronisation: one monotonically increasing ID per bottle.

Implements the lecturer's method (WS5 slides, "Synchronising 3 video's"):

    For each (sampled) frame, take the track id of the *biggest* bounding box in
    every camera and combine them, e.g. [3, 55, 23]. When the same combination is
    seen in K consecutive frames, a new bottle is found. [3, None, 23] does not
    count, and a track id that already belonged to an earlier bottle may not
    start a new bottle.

`strict` mode is exactly that rule. `robust` mode keeps the idea but tolerates the
failure modes we measured on the Primagaz videos:
* one camera may miss the bottle for a while (at most `max_missing` cameras None);
* a track that is fragmented in one camera (new track id, same bottle) is merged
  with the neighbouring segment when the other cameras keep the same track ids.

All cameras are put on one reference timeline first: camera frame = reference frame
+ offset[camera] (14_55: front 0, back_left +35, back_right +5).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

Combo = tuple  # one track id (or None) per camera


@dataclass
class Bottle:
    bottle_id: int
    start: int                      # reference frame of first supporting sample
    end: int                        # reference frame of last supporting sample
    tracks: dict = field(default_factory=dict)   # camera -> set of track ids
    frames: int = 0                 # number of supporting samples

    @property
    def middle(self) -> int:
        return (self.start + self.end) // 2


def load_biggest_boxes(csv_path: Path, min_area: float = 0.0) -> dict[int, tuple[int, tuple]]:
    """frame -> (track id, box) of the largest box in that frame."""
    best: dict[int, tuple[float, int, tuple]] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            box = tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2"))
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area < min_area:
                continue
            frame = int(row["frame"])
            if frame not in best or area > best[frame][0]:
                best[frame] = (area, int(row["track_id"]), box)
    return {frame: (track, box) for frame, (_, track, box) in best.items()}


def find_offset_peaks(
    ref: dict[int, tuple[int, tuple]],
    cam: dict[int, tuple[int, tuple]],
    search: int = 120,
    stride: int = 2,
    min_separation: int = 30,
    top_n: int = 4,
) -> list[dict]:
    """Return top distinct local-peak offset candidates scored by overlap-weighted track purity.

    Using full overlap (`total / len(ref_frames)` without clamping at 0.5) prevents periodic
    1-bottle-cycle aliasing (~100 frames) where a shifted offset has similar purity on fewer
    overlapping frames.
    """
    ref_frames = sorted(ref)
    n_ref = max(1, len(ref_frames))
    candidates = []
    for offset in range(-search, search + 1):
        pairs: dict[int, dict[int, int]] = {}
        total = 0
        for frame in ref_frames:
            target = frame + offset
            hit = cam.get(target) or cam.get(target - 1) if stride > 1 else cam.get(target)
            if hit is None:
                continue
            counts = pairs.setdefault(ref[frame][0], {})
            counts[hit[0]] = counts.get(hit[0], 0) + 1
            total += 1
        if total == 0:
            continue
        purity = sum(max(c.values()) for c in pairs.values()) / total
        overlap = total / n_ref
        score = purity * overlap
        candidates.append({
            "offset": offset,
            "score": round(score, 4),
            "purity": round(purity, 4),
            "overlap": round(overlap, 4),
            "total": total,
        })
    candidates.sort(key=lambda c: (c["score"], c["total"], -abs(c["offset"])), reverse=True)
    peaks: list[dict] = []
    for cand in candidates:
        if all(abs(cand["offset"] - p["offset"]) >= min_separation for p in peaks):
            peaks.append(cand)
            if len(peaks) >= top_n:
                break
    return peaks


def estimate_offset_purity(ref: dict[int, tuple[int, tuple]], cam: dict[int, tuple[int, tuple]],
                           search: int = 120, stride: int = 2) -> tuple[int, float]:
    """Offset (camera frame - reference frame) at which the biggest-box track ids of the
    two cameras agree best (overlap-weighted purity).
    """
    peaks = find_offset_peaks(ref, cam, search=search, stride=stride, top_n=1)
    if not peaks:
        return 0, 0.0
    return peaks[0]["offset"], peaks[0]["score"]


def build_combos(biggest: dict[str, dict], offsets: dict[str, int], cameras: list[str],
                 ref_frames: range, stride: int) -> list[tuple[int, Combo]]:
    """Combination of biggest-box track ids per reference frame.

    Camera frames are sampled with `stride`; when ref+offset is not sampled the
    nearest sampled frame (within stride) is used.
    """
    combos = []
    for ref in ref_frames:
        combo = []
        for camera in cameras:
            target = ref + offsets.get(camera, 0)
            hit = None
            for delta in sorted(range(-stride + 1, stride), key=abs):
                if target + delta in biggest[camera]:
                    hit = biggest[camera][target + delta][0]
                    break
            combo.append(hit)
        combos.append((ref, tuple(combo)))
    return combos


def sync_strict(combos: list[tuple[int, Combo]], k: int) -> list[Bottle]:
    bottles: list[Bottle] = []
    used: set[tuple[int, int]] = set()   # (camera index, track id) already assigned
    run_combo, run_len, run_start = None, 0, 0
    for ref, combo in combos:
        if combo == run_combo:
            run_len += 1
        else:
            run_combo, run_len, run_start = combo, 1, ref
        if None in combo:
            continue
        if bottles and bottles[-1].tracks and all(
                tid in bottles[-1].tracks.get(i, set()) for i, tid in enumerate(combo)):
            bottles[-1].end = ref           # still the same bottle
            bottles[-1].frames += 1
            continue
        if run_len == k:
            if any((i, tid) in used for i, tid in enumerate(combo)):
                continue                    # note 2: a track id may not start a second bottle
            bottle = Bottle(len(bottles) + 1, run_start, ref, {i: {tid} for i, tid in enumerate(combo)}, k)
            bottles.append(bottle)
            used.update((i, tid) for i, tid in enumerate(combo))
    return bottles


def sync_robust(combos: list[tuple[int, Combo]], k: int, max_missing: int = 1) -> list[Bottle]:
    n_cams = len(combos[0][1]) if combos else 0
    # 1) split the timeline into segments of compatible combinations
    segments: list[dict] = []
    current = None
    for ref, combo in combos:
        if sum(t is None for t in combo) > max_missing:
            current = None
            continue
        if current is not None and all(
                t is None or current["ids"][i] is None or current["ids"][i] == t
                for i, t in enumerate(combo)):
            current["end"] = ref
            current["frames"] += 1
            current["ids"] = [current["ids"][i] if t is None else t for i, t in enumerate(combo)]
            for i, t in enumerate(combo):
                if t is not None:
                    current["tracks"].setdefault(i, set()).add(t)
            continue
        current = {"start": ref, "end": ref, "frames": 1, "ids": list(combo),
                   "tracks": {i: {t} for i, t in enumerate(combo) if t is not None}}
        segments.append(current)
    segments = [s for s in segments if s["frames"] >= k]

    # 2) merge neighbouring segments that share a track id in a majority of the cameras
    merged: list[dict] = []
    for seg in segments:
        if merged:
            prev = merged[-1]
            shared = sum(bool(prev["tracks"].get(i, set()) & seg["tracks"].get(i, set())) for i in range(n_cams))
            if shared >= n_cams // 2 + 1:
                prev["end"] = seg["end"]
                prev["frames"] += seg["frames"]
                for i, ids in seg["tracks"].items():
                    prev["tracks"].setdefault(i, set()).update(ids)
                continue
        merged.append(seg)
    return [Bottle(n + 1, s["start"], s["end"], s["tracks"], s["frames"]) for n, s in enumerate(merged)]


def write_bottles(path: Path, bottles: list[Bottle], cameras: list[str], offsets: dict[str, int], fps: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bottle_id", "start_frame", "end_frame", "mid_frame", "start_s", "end_s", "samples",
                         *[f"tracks_{c}" for c in cameras], *[f"offset_{c}" for c in cameras]])
        for b in bottles:
            writer.writerow([b.bottle_id, b.start, b.end, b.middle, round(b.start / fps, 2), round(b.end / fps, 2),
                             b.frames, *[" ".join(map(str, sorted(b.tracks.get(i, set())))) for i in range(len(cameras))],
                             *[offsets.get(c, 0) for c in cameras]])


def read_bottles(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("bottle_id", "start_frame", "end_frame", "mid_frame", "samples"):
            row[key] = int(row[key])
    return rows
