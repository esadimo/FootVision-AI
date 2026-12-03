#!/usr/bin/env python
"""
Cut 30-second clips from SoccerNet Ball Action Spotting games and convert their professional
labels into data/labels_bas/<clip>.json (same format as the web app's hand labels).

Clips are written as SoccerNet-Tracking-style sequences (img1/*.jpg + seqinfo.ini), upscaled
from 720p to 1920x1080 because the pipeline's calibration assumes 1080p frames.

    python scripts/prepare_bas_clips.py --games data/SoccerNet/spotting-ball-2024/games \
        --out data/SoccerNet/bas_clips --per_game 6
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import cv2

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.data.ball_actions import load_actions, select_windows, window_marks  # noqa: E402
from src.evaluation.event_labels import save_labels  # noqa: E402

SEQINFO = """[Sequence]
name={name}
imDir=img1
frameRate={fps:g}
seqLength={n}
imWidth=1920
imHeight=1080
imExt=.jpg
"""


def short_name(game_dir: str) -> str:
    teams = os.path.basename(game_dir.rstrip("/")).split(" - ")[1:]
    return "".join(re.sub(r"[^A-Za-z]", "", t)[:3].upper() for t in teams)


def cut(video: str, start: int, length: int, dst: str) -> int:
    os.makedirs(os.path.join(dst, "img1"), exist_ok=True)
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    n = 0
    while n < length:
        ok, img = cap.read()
        if not ok:
            break
        img = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        n += 1
        cv2.imwrite(os.path.join(dst, "img1", f"{n:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cap.release()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/SoccerNet/spotting-ball-2024/games")
    ap.add_argument("--out", default="data/SoccerNet/bas_clips")
    ap.add_argument("--labels", default="data/labels_bas")
    ap.add_argument("--per_game", type=int, default=6)
    ap.add_argument("--length", type=int, default=750)
    args = ap.parse_args()

    for lab in sorted(glob.glob(os.path.join(args.games, "**", "Labels-ball.json"), recursive=True)):
        gdir = os.path.dirname(lab)
        video = os.path.join(gdir, "720p.mp4")
        cap = cv2.VideoCapture(video)
        fps, total = cap.get(cv2.CAP_PROP_FPS) or 25.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        acts = load_actions(lab, fps)
        starts = select_windows(acts, total, args.length, count=args.per_game)
        print(f"{os.path.basename(gdir)}: {len(acts)} actions, windows at "
              f"{[f'{s / fps / 60:.1f}min' for s in starts]}")
        for s in starts:
            name = f"BAS-{short_name(gdir)}-{int(s / fps):04d}"
            dst = os.path.join(args.out, name)
            if not os.path.exists(os.path.join(dst, "seqinfo.ini")):
                n = cut(video, s, args.length, dst)
                with open(os.path.join(dst, "seqinfo.ini"), "w") as f:
                    f.write(SEQINFO.format(name=name, fps=fps, n=n))
            marks = window_marks(acts, s, args.length)
            save_labels(name, marks, args.length, fps, root=args.labels,
                        extra={"source": "SN-BAS-2024", "game": os.path.basename(gdir), "start_frame": s,
                               "teams": {"1": "home", "2": "away"}})
            print(f"  {name}: {sum(m['key'] == 'P' for m in marks)} passes, "
                  f"{sum(m['key'] in '12' for m in marks)} team marks")


if __name__ == "__main__":
    main()
