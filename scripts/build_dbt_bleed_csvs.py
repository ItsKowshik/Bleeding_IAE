"""Build DBT-Bleed's expected CSV manifests (clip_path,num_frames,gt,
start_frame,end_frame) from our own official Strasbourg fold-0 splits, so
the train/val/test video boundary is identical to our own model's -- not a
different partition borrowed from their paper.

Windowing matches their own reported best config: 300-frame clips,
200-frame stride (README: "300 frames with an overlap of 100 frames").
gt = 1 if ANY frame in the window has bleeding==1 (their task is bleeding
vs non-bleeding only -- they don't address mechanical injury at all).

clip_path's filename component embeds both start and end frame indices
(not a real file -- their VideoCSVDataset only uses clip_path.parent to
find the real frame directory) so our own later evaluation script can
parse it back into (video, start, end) without needing a separate lookup.
"""
import csv
import os
import sys
from collections import defaultdict

ARCHIVE_SRC = os.path.join(os.path.dirname(__file__), "..", "archive_temporal_head_wip", "src")
sys.path.insert(0, ARCHIVE_SRC)

from kowshik_iae import data

FRAMES_ROOT = (
    "/storage/projects/vinkle/datasets_pt_models/MultiBypass140/datasets/MultiBypass140"
)
OUT_DIR = os.path.join(
    os.path.dirname(__file__), "..", "reference_repos", "DBT-Bleed",
    "dataset", "mby140_N=300_Stride=200",
)
WINDOW = 300
STRIDE = 200


def frame_dir_for_video(rows, video_id):
    """The real directory containing this video's jpgs, derived from any
    row's rel_path (e.g. StrasBypass70/frames/SBP01/SBP01_00003059.jpg)."""
    rel_path = rows[0]["rel_path"]
    return os.path.join(FRAMES_ROOT, os.path.dirname(rel_path))


def build_windows(rows, video_id, frame_dir):
    """rows sorted by frame_id ascending. Returns list of CSV row dicts."""
    out = []
    n = len(rows)
    for start in range(0, n, STRIDE):
        end = min(start + WINDOW, n)
        window_rows = rows[start:end]
        if not window_rows:
            continue
        start_fid = int(window_rows[0]["frame_id"])
        end_fid = int(window_rows[-1]["frame_id"])
        gt = 1 if any(int(r["bleeding"]) == 1 for r in window_rows) else 0

        # synthetic identifier -- not a real file, only used so our later
        # evaluation script can parse (video, start, end) back out
        clip_id = f"{video_id}_{start_fid:08d}_{end_fid:08d}"
        clip_path = os.path.join(frame_dir, clip_id)

        start_frame_name = f"{video_id}_{start_fid:08d}.jpg"
        end_frame_name = f"{video_id}_{end_fid:08d}.jpg"

        out.append({
            "clip_path": clip_path,
            "num_frames": len(window_rows),
            "gt": gt,
            "start_frame": start_frame_name,
            "end_frame": end_frame_name,
        })
        if end == n:
            break
    return out


def main():
    rows_by_video = data.load_rows_by_video()
    splits = data.load_splits()

    os.makedirs(OUT_DIR, exist_ok=True)

    for split_name in ("train", "val", "test"):
        videos = splits[split_name]
        all_rows = []
        total_pos = 0
        for vid in videos:
            rows = rows_by_video[vid]
            frame_dir = frame_dir_for_video(rows, vid)
            windows = build_windows(rows, vid, frame_dir)
            all_rows += windows
            total_pos += sum(w["gt"] for w in windows)

        out_path = os.path.join(OUT_DIR, f"{split_name}.csv")
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["clip_path", "num_frames", "gt", "start_frame", "end_frame"])
            writer.writeheader()
            writer.writerows(all_rows)

        print(f"{split_name}: {len(videos)} videos, {len(all_rows)} clips, "
              f"{total_pos} positive ({100*total_pos/max(len(all_rows),1):.1f}%)  -> {out_path}")

    print("BUILD DBT-BLEED CSVS OK")


if __name__ == "__main__":
    main()
