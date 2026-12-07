"""Load cached DINOv3 features + ground-truth event intervals for one video.

Positions used throughout (0..T-1) are index positions in the cached
embedding array, which extract_features.py verified match frames.csv's
frame_id order exactly for each video -- so "time" here means seconds
since the video's first labelled frame (1fps, contiguous), not raw
Frame_id values.
"""
import csv
import json
import os
from collections import defaultdict

import numpy as np

FRAMES_CSV = "/storage/projects/vinkle/surg_iae/data/index/frames.csv"
SPLITS_JSON = "/storage/projects/vinkle/surg_iae/data/index/splits.json"
FEATURES_DIR = "/storage/projects/vinkle/surg_iae/code/kowshik/data/features/dinov3_vits16"
CLASS_NAMES = ("bleeding", "mechanical")


def load_splits(fold="0", center="strasbourg"):
    with open(SPLITS_JSON) as f:
        splits = json.load(f)
    return splits[fold][center]


def load_rows_by_video():
    rows_by_video = defaultdict(list)
    with open(FRAMES_CSV) as f:
        for row in csv.DictReader(f):
            if row["center"] == "strasbourg":
                rows_by_video[row["video_id"]].append(row)
    for vid in rows_by_video:
        rows_by_video[vid].sort(key=lambda r: int(r["frame_id"]))
    return rows_by_video


def events_from_rows(rows, class_names=CLASS_NAMES):
    """dict[class_name] -> list of (start_pos, end_pos) as index positions,
    end exclusive (i.e. covers positions [start_pos, end_pos))."""
    events = {c: [] for c in class_names}
    for c in class_names:
        start = None
        for i, r in enumerate(rows):
            v = int(r[c])
            if v == 1 and start is None:
                start = i
            if v == 0 and start is not None:
                events[c].append((float(start), float(i)))
                start = None
        if start is not None:
            events[c].append((float(start), float(len(rows))))
    return events


def load_features(video_id):
    data = np.load(os.path.join(FEATURES_DIR, f"{video_id}.npz"))
    return data["embedding"]  # (T, 384), already ordered by frame_id ascending
