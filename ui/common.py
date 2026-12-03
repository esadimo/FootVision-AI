"""
Shared helpers for the FootVision web UI: finding clips and pipeline runs, background jobs,
and plain-language names for the evaluation metrics.

Background jobs run as detached processes (so a 10-minute analysis survives page reloads and
browser closes).  Each job lives in runs/ui_jobs/<id>/ with meta.json, log.txt and, once the
job ends, exit_code.
"""

from __future__ import annotations

import glob
import json
import os
import shlex
import subprocess
import sys
import time

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.data.soccernet import Sequence  # noqa: E402

PY = sys.executable
JOBS_DIR = os.path.join(ROOT, "runs", "ui_jobs")
CLIP_ROOTS = ["data/SoccerNet/tracking/train", "data/SoccerNet/tracking/test", "data/raw"]
VAL_GAME = {f"SNMOT-{i:03d}" for i in range(60, 78)}


def rel(p: str) -> str:
    return os.path.relpath(p, ROOT)


# ── clips (inputs) ────────────────────────────────────────────────────────────

def discover_clips() -> dict[str, str]:
    """Clip name → directory, for every folder with an img1/ frame directory."""
    out = {}
    for r in CLIP_ROOTS:
        for d in sorted(glob.glob(os.path.join(ROOT, r, "*"))):
            if os.path.isdir(os.path.join(d, "img1")):
                out[os.path.basename(d)] = d
    return out


def clip_label(name: str, path: str) -> str:
    if "/test/" in path:
        split = "test split"
    elif name in VAL_GAME:
        split = "validation game"
    elif "/train/" in path:
        split = "training games"
    else:
        split = "your video"
    gt = " · has ground truth" if os.path.exists(os.path.join(path, "gt", "gt.txt")) else ""
    return f"{name} ({split}{gt})"


def import_video(video_path: str, name: str, max_seconds: float | None = None) -> str:
    """Extract a video's frames into data/raw/<name>/img1 + seqinfo.ini so the pipeline can read it."""
    import cv2
    out = os.path.join(ROOT, "data", "raw", name)
    img = os.path.join(out, "img1")
    os.makedirs(img, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n, w, h = 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_seconds and n >= max_seconds * fps):
            break
        n += 1
        h, w = frame.shape[:2]
        cv2.imwrite(os.path.join(img, f"{n:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cap.release()
    with open(os.path.join(out, "seqinfo.ini"), "w") as f:
        f.write(f"[Sequence]\nname={name}\nimDir=img1\nframeRate={round(fps)}\nseqLength={n}\n"
                f"imWidth={w}\nimHeight={h}\nimExt=.jpg\n")
    return out


# ── runs (results/<run>/<clip>/) ────────────────────────────────────────────────────────────

def discover_runs() -> list[str]:
    """Output folders that contain at least one analysed clip (<run>/<clip>/summary.json)."""
    cands = [d for d in glob.glob(os.path.join(ROOT, "results", "*")) if os.path.isdir(d)]
    cands += [os.path.join(ROOT, "outputs")]
    cands += [d for d in glob.glob(os.path.join(ROOT, "runs", "tune", "*")) if os.path.isdir(d)]
    runs = [d for d in cands if glob.glob(os.path.join(d, "SNMOT-*", "summary.json")) or
            glob.glob(os.path.join(d, "*", "summary.json"))]
    return sorted(runs, key=lambda d: -os.path.getmtime(d))


def run_clips(run: str) -> list[str]:
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(run, "*", "summary.json")))


def discover_evaluations() -> list[str]:
    files = glob.glob(os.path.join(ROOT, "results", "*", "evaluation.csv"))
    files += glob.glob(os.path.join(ROOT, "runs", "tune", "*", "evaluation.csv"))
    return sorted(files, key=lambda f: -os.path.getmtime(f))


def load_csv(path: str) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path) if os.path.exists(path) else None
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return None


def load_json(path: str) -> dict | None:
    try:
        return json.load(open(path)) if os.path.exists(path) else None
    except (OSError, json.JSONDecodeError):
        return None


# ── background jobs ───────────────────────────────────────────────────────────

def start_job(title: str, commands: list[list[str]], meta: dict | None = None) -> str:
    """Run `commands` one after another in a detached shell; stops at the first failure."""
    os.makedirs(JOBS_DIR, exist_ok=True)
    jid = time.strftime("%Y%m%d-%H%M%S")
    d = os.path.join(JOBS_DIR, jid)
    os.makedirs(d, exist_ok=True)
    log, code = os.path.join(d, "log.txt"), os.path.join(d, "exit_code")
    chain = " && ".join(" ".join(shlex.quote(c) for c in cmd) for cmd in commands)
    script = f"cd {shlex.quote(ROOT)} && ({chain}) > {shlex.quote(log)} 2>&1; echo $? > {shlex.quote(code)}"
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    p = subprocess.Popen(["/bin/sh", "-c", script], env=env, start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    json.dump({"id": jid, "title": title, "pid": p.pid, "started": time.time(), "commands": commands,
               **(meta or {})}, open(os.path.join(d, "meta.json"), "w"), indent=2)
    return jid


def list_jobs() -> list[dict]:
    jobs = []
    for d in sorted(glob.glob(os.path.join(JOBS_DIR, "*")), reverse=True):
        m = load_json(os.path.join(d, "meta.json"))
        if m:
            jobs.append({**m, **job_status(m["id"])})
    return jobs


def job_status(jid: str) -> dict:
    d = os.path.join(JOBS_DIR, jid)
    code_f = os.path.join(d, "exit_code")
    if os.path.exists(code_f):
        try:
            code = int(open(code_f).read().strip() or "1")
        except ValueError:
            code = 1
        return {"state": "finished" if code == 0 else "failed", "exit_code": code}
    m = load_json(os.path.join(d, "meta.json")) or {}
    try:
        os.kill(int(m.get("pid", -1)), 0)
        return {"state": "running", "exit_code": None}
    except (OSError, ValueError):
        return {"state": "stopped", "exit_code": None}


def read_log(jid: str, tail: int = 400) -> str:
    p = os.path.join(JOBS_DIR, jid, "log.txt")
    if not os.path.exists(p):
        return ""
    lines = open(p, errors="replace").read().splitlines()
    return "\n".join(lines[-tail:])


def stop_job(jid: str):
    m = load_json(os.path.join(JOBS_DIR, jid, "meta.json")) or {}
    try:
        os.killpg(int(m["pid"]), 15)
    except (OSError, KeyError, ValueError):
        pass


STAGES = [("] detect", "Detecting players and ball"), ("] track", "Tracking players"),
          ("] calibrate", "Calibrating the camera (slowest step)"), ("] roles/teams", "Teams, roles and goalkeepers"),
          ("] ball", "Ball trajectory"), ("] analytics", "Possession, passes and statistics"),
          ("] done in", "Analysis finished"), ("phase 14", "Rendering the video"), ("evaluated", "Scoring against ground truth")]


def job_progress(log: str) -> tuple:
    """(fraction, label) from the pipeline log lines."""
    low = log.lower()
    last, label = -1, "Starting…"
    for k, (key, text) in enumerate(STAGES):
        if key.lower() in low:
            last, label = k, text
    return max(0.02, (last + 1) / len(STAGES)), label


# ── metrics in plain language ─────────────────────────────────────────────────

# column → (label, kind, higher_is_better); kind: pct | num | int
METRICS = {
    "trk_HOTA": ("Tracking quality (HOTA)", "num", True),
    "trk_IDF1": ("Identity kept (IDF1)", "num", True),
    "trk_IDSW": ("Identity switches per clip", "int", False),
    "team_acc": ("Team assignment", "pct", True),
    "role_goalkeeper_recall": ("Goalkeepers found", "pct", True),
    "role_goalkeeper_precision": ("Goalkeeper labels correct", "pct", True),
    "role_referee_recall": ("Referees found", "pct", True),
    "ball_recall@10": ("Ball found (within 10 px)", "pct", True),
    "ball_precision@10": ("Ball positions correct", "pct", True),
    "calib_height_ok": ("Calibration: players at right size", "pct", True),
    "calib_keeper_ok": ("Calibration: keepers near their goal", "pct", True),
    "possession_frame_acc": ("Possession: right team per frame", "pct", True),
    "possession_abs_err_pts": ("Possession % error", "pts", False),
    "pass_f1": ("Pass detection (F1)", "num", True),
    "turnover_f1": ("Turnover detection (F1)", "num", True),
    "distance_rel_err_median": ("Distance covered error", "pct", False),
    "label_possession_frame_acc": ("Possession vs your labels: right team", "pct", True),
    "label_possession_abs_err_pts": ("Possession % error vs your labels", "pts", False),
    "label_pass_f1": ("Passes vs your labels (F1)", "num", True),
    "label_turnover_f1": ("Turnovers vs your labels (F1)", "num", True),
}


def fmt(v, kind: str) -> str:
    if v is None or pd.isna(v):
        return "—"
    if kind == "pct":
        return f"{100 * v:.1f}%"
    if kind == "pts":
        return f"{v:.1f} pts"
    return f"{v:.0f}" if kind == "int" else f"{v:.3f}"


def browser_video(path: str) -> str | None:
    """Path of a browser-playable (H.264) version of `path`; older MPEG-4 Part 2 videos need web_copy()."""
    import cv2
    if not os.path.exists(path):
        return None
    v = cv2.VideoCapture(path)
    cc = int(v.get(cv2.CAP_PROP_FOURCC)); v.release()
    tag = "".join(chr((cc >> 8 * i) & 255) for i in range(4)).lower()
    if tag in ("avc1", "h264"):
        return path
    web = path[:-4] + "_web.mp4"
    return web if os.path.exists(web) and os.path.getmtime(web) >= os.path.getmtime(path) else None


def web_copy(path: str, progress=None) -> str:
    """Re-encode a video to H.264 next to the original (<name>_web.mp4)."""
    import cv2
    web = path[:-4] + "_web.mp4"
    v = cv2.VideoCapture(path)
    n = int(v.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = v.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(v.get(cv2.CAP_PROP_FRAME_WIDTH)), int(v.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(web, cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    k = 0
    while True:
        ok, f = v.read()
        if not ok:
            break
        out.write(f); k += 1
        if progress and k % 25 == 0:
            progress(min(1.0, k / n))
    v.release(); out.release()
    return web


LABEL_VIDEO_DIR = os.path.join(ROOT, "static", "label_videos")


def label_video(clip_dir: str, width: int = 960, progress=None) -> str:
    """Light H.264 copy of a clip's frames for the labelling player (static/label_videos/<clip>.mp4)."""
    import cv2
    name = os.path.basename(clip_dir)
    out_path = os.path.join(LABEL_VIDEO_DIR, f"{name}.mp4")
    if os.path.exists(out_path):
        return out_path
    os.makedirs(LABEL_VIDEO_DIR, exist_ok=True)
    frames = sorted(f for f in os.listdir(os.path.join(clip_dir, "img1")) if f.lower().endswith((".jpg", ".png")))
    seq = Sequence(clip_dir)
    first = cv2.imread(os.path.join(clip_dir, "img1", frames[0]))
    h = int(round(first.shape[0] * width / first.shape[1] / 2)) * 2
    tmp = out_path[:-4] + ".part.mp4"
    w = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"avc1"), seq.fps, (width, h))
    for k, f in enumerate(frames):
        w.write(cv2.resize(cv2.imread(os.path.join(clip_dir, "img1", f)), (width, h), interpolation=cv2.INTER_AREA))
        if progress and k % 25 == 0:
            progress(k / len(frames))
    w.release()
    os.replace(tmp, out_path)
    return out_path


def team_kit_samples(clip_dir: str, n: int = 4, run_tracks: pd.DataFrame | None = None) -> dict[str, list]:
    """
    A few RGB crops per team to show the labeller which kit is team 1 / team 2.
    Uses SoccerNet ground truth (left → 1, right → 2) when present, else a run's team A → 1, B → 2.
    """
    import cv2
    seq = Sequence(clip_dir)
    rows = []
    if seq.has_gt:
        g = pd.DataFrame(seq.gt)
        g = g[(g.role == "player") & g.team.isin(["left", "right"])]
        g = g.assign(t=g.team.map({"left": "1", "right": "2"}), track_id=g.id)
        rows = g
    elif run_tracks is not None and "team" in run_tracks:
        g = run_tracks[(run_tracks.role == "player") & run_tracks.team.isin(["A", "B"])]
        rows = g.assign(t=g.team.map({"A": "1", "B": "2"}))
    out = {"1": [], "2": []}
    if len(rows) == 0:
        return out
    rows = rows.assign(h=rows.y2 - rows.y1)
    for t, gt in rows.groupby("t"):
        ids = gt.groupby("track_id").h.median().sort_values(ascending=False).index[:n]
        for tid in ids:
            r = gt[gt.track_id == tid].sort_values("h").iloc[len(gt[gt.track_id == tid]) * 3 // 4]
            img = cv2.imread(seq.frame_paths[int(r.frame) - 1])
            c = img[int(max(0, r.y1)):int(r.y2), int(max(0, r.x1)):int(r.x2)]
            if c.size:
                out[t].append(cv2.cvtColor(cv2.resize(c, (60, 120)), cv2.COLOR_BGR2RGB))
    return out
