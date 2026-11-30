"""
Cut person crops from SoccerNet-Tracking ground truth for training the appearance (re-ID) model.

    python scripts/build_reid_dataset.py --split train --out data/cache/reid/train.npz
    python scripts/build_reid_dataset.py --split val   --out data/cache/reid/val.npz

train = training-folder clips except game 4 (SNMOT-060..077); val = game 4 (tuning only).
Each GT identity contributes up to --per_id crops spread over the clip; crops that overlap
another person heavily are skipped so the label is clean.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.soccernet import Sequence  # noqa: E402
from src.tracking.reid import CROP_H, CROP_W, crop_people  # noqa: E402

VAL = {f"SNMOT-{i:03d}" for i in range(60, 78)}


def iou_max(b: np.ndarray) -> np.ndarray:
    """Largest IoU of each box with any other box in the same frame."""
    x1, y1, x2, y2 = b.T
    ix = np.clip(np.minimum(x2[:, None], x2) - np.maximum(x1[:, None], x1), 0, None)
    iy = np.clip(np.minimum(y2[:, None], y2) - np.maximum(y1[:, None], y1), 0, None)
    inter = ix * iy
    area = (x2 - x1) * (y2 - y1)
    iou = inter / (area[:, None] + area - inter + 1e-9)
    np.fill_diagonal(iou, 0)
    return iou.max(1) if len(b) > 1 else np.zeros(len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_id", type=int, default=30)
    ap.add_argument("--max_overlap", type=float, default=0.3)
    ap.add_argument("--min_h", type=float, default=30)
    a = ap.parse_args()

    dirs = sorted(glob.glob("data/SoccerNet/tracking/train/SNMOT-*"))
    dirs = [d for d in dirs if (os.path.basename(d) in VAL) == (a.split == "val")]
    crops, pid, clip, key, frame = [], [], [], [], []
    next_pid = 0
    for ci, d in enumerate(dirs):
        seq = Sequence(d)
        g = seq.gt
        keep = np.isin(g["role"], ["player", "goalkeeper", "referee"])
        g = g[keep]
        ov = np.zeros(len(g))
        for f in np.unique(g["frame"]):
            m = g["frame"] == f
            ov[m] = iou_max(np.stack([g["x1"][m], g["y1"][m], g["x2"][m], g["y2"][m]], 1))
        ok = (ov <= a.max_overlap) & ((g["y2"] - g["y1"]) >= a.min_h)
        want = {}  # frame -> list of (row index)
        for tid in np.unique(g["id"]):
            rows = np.flatnonzero((g["id"] == tid) & ok)
            if len(rows) < 8:
                continue
            take = rows[np.linspace(0, len(rows) - 1, min(a.per_id, len(rows))).astype(int)]
            for r in take:
                want.setdefault(int(g["frame"][r]), []).append(r)
        ids = {tid: next_pid + i for i, tid in enumerate(np.unique(g["id"]))}
        next_pid += len(ids)
        for f, rows in sorted(want.items()):
            img = cv2.imread(seq.frame_paths[f - 1])
            boxes = np.stack([[g["x1"][r], g["y1"][r], g["x2"][r], g["y2"][r]] for r in rows])
            crops.append(crop_people(img, boxes))
            for r in rows:
                pid.append(ids[int(g["id"][r])]); clip.append(ci); frame.append(f)
                key.append(f"{g['role'][r]}:{g['team'][r]}")
        print(f"{seq.name}: {len(want)} frames, total crops {len(pid)}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, crops=np.concatenate(crops), pid=np.array(pid), clip=np.array(clip),
                        key=np.array(key), frame=np.array(frame), clips=np.array([os.path.basename(d) for d in dirs]))
    print(f"saved {len(pid)} crops of {len(set(pid))} people ({CROP_H}x{CROP_W}) to {a.out}")


if __name__ == "__main__":
    main()
