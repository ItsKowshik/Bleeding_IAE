"""AP@tIoU for DBT-Bleed's predictions, computed from the same
{clip_path, gt, score} list their own test.py already builds -- meant to be
imported directly into test.py (see the small patch there) so both their
metrics and ours come from one evaluation run, not two.

clip_path parsing depends on the naming convention chosen when we built
their input CSVs (scripts/build_dbt_bleed_csvs.py):
    <frame_dir>/<video_id>_<start_frame:08d>_<end_frame:08d>
e.g. .../SBP01/SBP01_00000100_00000399
"""
import csv
import os
import re
import sys
from collections import defaultdict

ARCHIVE_SRC = os.path.join(os.path.dirname(__file__), "..", "archive_temporal_head_wip", "src")
sys.path.insert(0, ARCHIVE_SRC)

from kowshik_iae.metrics import mean_average_precision  # noqa: E402

FRAMES_CSV = "/storage/projects/vinkle/surg_iae/data/index/frames.csv"

CLIP_ID_RE = re.compile(r"([A-Za-z0-9]+)_(\d{8})_(\d{8})$")

_ground_truth_cache = None


def parse_clip_path(clip_path):
    """Returns (video_id, start_frame_pos, end_frame_pos) or raises."""
    basename = os.path.basename(clip_path)
    m = CLIP_ID_RE.search(basename)
    if not m:
        raise ValueError(f"clip_path does not match expected naming: {clip_path!r}")
    video_id, start_fid, end_fid = m.group(1), int(m.group(2)), int(m.group(3))
    return video_id, start_fid, end_fid


def _load_ground_truth_events():
    """dict video_id -> list of (start_frame_id, end_frame_id) bleeding
    events, in raw frame_id units (matching parse_clip_path's units, since
    our CSV builder used raw frame_id, not index position, for start/end)."""
    global _ground_truth_cache
    if _ground_truth_cache is not None:
        return _ground_truth_cache

    rows_by_video = defaultdict(list)
    with open(FRAMES_CSV) as f:
        for row in csv.DictReader(f):
            if row["center"] == "strasbourg":
                rows_by_video[row["video_id"]].append(row)
    for vid in rows_by_video:
        rows_by_video[vid].sort(key=lambda r: int(r["frame_id"]))

    events = {}
    for vid, rows in rows_by_video.items():
        video_events = []
        start = None
        for r in rows:
            fid = int(r["frame_id"])
            if int(r["bleeding"]) == 1 and start is None:
                start = fid
            if int(r["bleeding"]) == 0 and start is not None:
                video_events.append((float(start), float(fid)))  # end-exclusive-ish, consistent w/ rest of project
                start = None
        if start is not None:
            video_events.append((float(start), float(int(rows[-1]["frame_id"]) + 1)))
        events[vid] = video_events

    _ground_truth_cache = events
    return events


def compute_ap_tiou(predictions):
    """predictions: list of dict with 'clip_path', 'score' (gt not needed --
    ground truth comes from our own index, independent of their CSV's
    window-level gt label).

    Returns (per_threshold_dict, mean_ap, n_parsed, n_skipped).
    """
    ground_truth_events = _load_ground_truth_events()

    proposals = []  # (video_id, start, end, score)
    n_skipped = 0
    for p in predictions:
        try:
            video_id, start_fid, end_fid = parse_clip_path(p["clip_path"])
        except ValueError:
            n_skipped += 1
            continue
        proposals.append((video_id, float(start_fid), float(end_fid), float(p["score"])))

    videos_present = sorted(set(v for v, _, _, _ in proposals))
    ground_truth_subset = {v: ground_truth_events.get(v, []) for v in videos_present}

    per_thresh, mean_ap = mean_average_precision(proposals, ground_truth_subset)
    return per_thresh, mean_ap, len(proposals), n_skipped


if __name__ == "__main__":
    # standalone self-test with synthetic data, no checkpoint needed
    fake_predictions = [
        {"clip_path": "/x/SBP01/SBP01_00000001_00000300", "gt": 0, "score": 0.1},
        {"clip_path": "/x/SBP01/SBP01_00000201_00000500", "gt": 1, "score": 0.9},
        {"clip_path": "/x/SBP01/SBP01_00000401_00000700", "gt": 1, "score": 0.85},
        {"clip_path": "/x/SBP01/SBP01_00000601_00000900", "gt": 0, "score": 0.05},
    ]
    per_thresh, mean_ap, n_parsed, n_skipped = compute_ap_tiou(fake_predictions)
    print(f"parsed {n_parsed} proposals, skipped {n_skipped}")
    print(f"mean AP@tIoU: {mean_ap}")
    print(f"per-threshold: {per_thresh}")
    assert n_skipped == 0, "clip_path parsing broke on a well-formed synthetic path"
    print("SELF-TEST OK")
