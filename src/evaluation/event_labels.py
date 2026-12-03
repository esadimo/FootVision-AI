"""
src.evaluation.event_labels — human labels for possession, passes and turnovers, and scoring against them.

SoccerNet-Tracking has no event labels, so these are made by hand on the web app's
"Label events" page and saved to data/labels/<clip>.json:

    {"clip": "SNMOT-062", "fps": 25, "n_frames": 750,
     "marks": [{"frame": 1, "key": "1"}, {"frame": 44, "key": "P"}, {"frame": 120, "key": "2"}, ...]}

Keys
    "1" / "2"  team 1 / team 2 has the ball from this frame on (also: wins it back, restarts play)
    "0"        nobody has the ball from this frame on (loose, contested in the air, out of play)
    "P"        completed pass by the team in possession, marked at the kick

Derived reference
    possession per frame: the last 1/2/0 mark at or before the frame
    turnovers: team 1 → team 2 (or back), even with a "0" stretch in between; at the new team's mark
    passes:    the "P" marks

The labeller's team 1 / 2 are matched to the pipeline's A / B by whichever mapping agrees on more
possession frames (the labeller names teams by kit; the pipeline's A/B naming is arbitrary).
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

LABEL_DIR = "data/labels"
KEYS = ("1", "2", "0", "P")


def label_path(clip: str, root: str = LABEL_DIR) -> str:
    return os.path.join(root, f"{clip}.json")


def load_labels(clip: str, root: str = LABEL_DIR) -> dict | None:
    p = label_path(clip, root)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def save_labels(clip: str, marks: list[dict], n_frames: int, fps: float = 25.0, root: str = LABEL_DIR,
                extra: dict | None = None) -> str:
    os.makedirs(root, exist_ok=True)
    clean = sorted(({"frame": int(m["frame"]), "key": str(m["key"])} for m in marks if str(m["key"]) in KEYS),
                   key=lambda m: (m["frame"], m["key"]))
    d = {"clip": clip, "fps": fps, "n_frames": int(n_frames), "marks": clean, **(extra or {})}
    p = label_path(clip, root)
    with open(p, "w") as f:
        json.dump(d, f, indent=1)
    return p


def possession_timeline(marks: list[dict], n_frames: int) -> np.ndarray:
    """Per frame (index 0 = frame 1): '1', '2' or '' (nobody / not labelled yet)."""
    out = np.full(n_frames, "", dtype=object)
    state, last = "", 1
    for m in sorted((m for m in marks if m["key"] in ("0", "1", "2")), key=lambda m: m["frame"]):
        f = int(np.clip(m["frame"], 1, n_frames))
        out[last - 1:f - 1] = state
        state, last = ("" if m["key"] == "0" else m["key"]), f
    out[last - 1:] = state
    return out


def label_events(marks: list[dict]) -> pd.DataFrame:
    """Passes (P marks) and turnovers (team changes) as frame, event_type, team."""
    rows, team = [], None
    for m in sorted(marks, key=lambda m: (m["frame"], m["key"] != "P")):
        k = m["key"]
        if k == "P":
            rows.append((int(m["frame"]), "Pass", team or ""))
        elif k in ("1", "2"):
            if team is not None and k != team:
                rows.append((int(m["frame"]), "Turnover", k))
            team = k
    return pd.DataFrame(rows, columns=["frame", "event_type", "team"])


def _match(pred_frames: np.ndarray, ref_frames: np.ndarray, tol: int) -> int:
    """
    Greedy one-to-one matching by time; returns the number of matches.  A prediction is a frame
    or a (first, last) pair, matched by its nearer end.
    """
    used, tp = set(), 0
    for f in sorted(pred_frames, key=lambda x: np.min(x)):
        best, bd = None, tol + 1
        for j, g in enumerate(ref_frames):
            d = int(np.min(np.abs(np.atleast_1d(f).astype(int) - int(g))))
            if j not in used and d <= tol and d < bd:
                best, bd = j, d
        if best is not None:
            used.add(best); tp += 1
    return tp


def _prf(tp: int, n_pred: int, n_ref: int) -> dict[str, float]:
    p = tp / n_pred if n_pred else (1.0 if not n_ref else 0.0)
    r = tp / n_ref if n_ref else (1.0 if not n_pred else np.nan)
    f = 2 * p * r / (p + r) if (p + r) and not np.isnan(r) else (np.nan if np.isnan(r) else 0.0)
    return {"precision": p, "recall": r, "f1": f, "n_pred": n_pred, "n_ref": n_ref}


def score_against_labels(labels: dict, possession: pd.DataFrame, events: pd.DataFrame, tol: int = 15) -> dict:
    """
    labels     : dict from load_labels
    possession : pipeline possession.csv (frame, possession in A/B/'')
    events     : pipeline events.csv (start_frame, end_frame, from_team, to_team, event_type)
    Passes are matched at the kick (pipeline start_frame), within ±tol frames.  A turnover is matched
    within ±tol of either the losing team's last touch (start_frame) or the winning team's first
    control (end_frame): labellers mark the change anywhere between the two.
    """
    n = int(labels.get("n_frames") or possession.frame.max())
    ref = possession_timeline(labels["marks"], n)
    pred = np.full(n, "", dtype=object)
    pv = possession.dropna(subset=["frame"])
    idx = pv.frame.astype(int).to_numpy() - 1
    ok = (idx >= 0) & (idx < n)
    pred[idx[ok]] = pv.possession.fillna("").astype(str).to_numpy()[ok]

    best = None
    for mapping in ({"A": "1", "B": "2"}, {"A": "2", "B": "1"}):
        p = np.array([mapping.get(x, "") for x in pred], dtype=object)
        both = (p != "") & (ref != "")
        agree = int((p[both] == ref[both]).sum())
        if best is None or agree > best[0]:
            best = (agree, mapping, p, both)
    _, mapping, p, both = best
    out = {"label_team_map": f"A={mapping['A']},B={mapping['B']}"}
    out["label_possession_frame_acc"] = float((p[both] == ref[both]).mean()) if both.any() else np.nan
    # share of team 1 among frames where a team has the ball, like possession_share
    def share(x):
        a, b = int((x == "1").sum()), int((x == "2").sum())
        return 100.0 * a / (a + b) if a + b else np.nan
    out["label_possession_1_ref"] = share(ref)
    out["label_possession_1_pred"] = share(p)
    out["label_possession_abs_err_pts"] = abs(out["label_possession_1_ref"] - out["label_possession_1_pred"])
    out["label_possession_coverage"] = float((ref != "").mean())

    lev = label_events(labels["marks"])
    ev = events if events is not None else pd.DataFrame(columns=["start_frame", "end_frame", "event_type"])
    pp = ev[ev.event_type == "Pass"].start_frame.to_numpy() if len(ev) else np.array([])
    pt = (list(ev[ev.event_type == "Turnover"][["start_frame", "end_frame"]].to_numpy()) if len(ev)
          else [])
    rp = lev[lev.event_type == "Pass"].frame.to_numpy()
    rt = lev[lev.event_type == "Turnover"].frame.to_numpy()
    for name, P, R in (("pass", pp, rp), ("turnover", pt, rt)):
        out.update({f"label_{name}_{k}": v for k, v in _prf(_match(P, R, tol), len(P), len(R)).items()})
    return out
