"""
src.data.ball_actions — professional event labels from SoccerNet Ball Action Spotting (SN-BAS-2024).

Each game is one full-match broadcast video (720p, 25 fps) with a Labels-ball.json:

    {"annotations": [{"gameTime": "1 - 00:01", "label": "PASS", "position": "840",
                      "team": "away", "visibility": "visible"}, ...]}

position is milliseconds into the video.  Every touch by a player is labelled (PASS, DRIVE,
HIGH PASS, HEADER, CROSS, SHOT, THROW IN, FREE KICK, PLAYER SUCCESSFUL TACKLE, BALL PLAYER BLOCK)
plus OUT and GOAL, each with the team of the player.

This module cuts 30-second windows of dense, live play and turns their actions into the same
marks the web app's "Label events" page writes (see src.evaluation.event_labels), so the pipeline
can be scored against professional labels exactly as against hand labels:

    "1" / "2"  home / away touches the ball and the team changes   (at the touch)
    "0"        OUT or GOAL                                         (ball out of play)
    "P"        PASS / HIGH PASS / CROSS whose next touch is by the same team  (at the kick)

BALL PLAYER BLOCK is a deflection, not control, so it never changes possession.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

TEAM_KEY = {"home": "1", "away": "2"}
CONTROL = {"PASS", "DRIVE", "HIGH PASS", "HEADER", "CROSS", "SHOT", "THROW IN", "FREE KICK",
           "PLAYER SUCCESSFUL TACKLE"}
PASSES = {"PASS", "HIGH PASS", "CROSS"}
DEAD = {"OUT", "GOAL"}


@dataclass
class Action:
    frame: int        # 0-indexed video frame
    label: str
    team: str         # "1" / "2"


def load_actions(path: str, fps: float = 25.0) -> list[Action]:
    with open(path) as f:
        ann = json.load(f)["annotations"]
    out = [Action(int(round(int(a["position"]) / 1000.0 * fps)), a["label"].upper(), TEAM_KEY.get(a.get("team", ""), ""))
           for a in ann]
    return sorted(out, key=lambda a: a.frame)


def select_windows(actions: list[Action], n_frames: int, length: int = 750, max_gap: int = 150,
                   lead: int = 25, count: int = 6) -> list[int]:
    """
    Start frames of up to `count` non-overlapping windows of `length` frames, spread over the match,
    in which consecutive actions are never more than `max_gap` frames apart (live play, no replays or
    stoppages).  Each window starts `lead` frames before an action.
    """
    fr = np.array([a.frame for a in actions])
    cands = []
    for f0 in fr:
        s = int(f0) - lead
        if s < 0 or s + length > n_frames:
            continue
        inside = fr[(fr >= s) & (fr < s + length)]
        gaps = np.diff(np.concatenate([[s], inside, [s + length]]))
        if len(inside) >= 8 and gaps.max() <= max_gap:
            cands.append(s)
    if not cands:
        return []
    # spread: take the candidate nearest to each of `count` evenly spaced targets
    chosen: list[int] = []
    for t in np.linspace(cands[0], cands[-1], count):
        for s in sorted(cands, key=lambda c: abs(c - t)):
            if all(abs(s - c) >= length for c in chosen):
                chosen.append(s)
                break
    return sorted(chosen)


def window_marks(actions: list[Action], start: int, length: int = 750) -> list[dict]:
    """Label-page marks (1-indexed frames within the window) for actions in [start, start+length)."""
    def state_before(f: int) -> str:
        st = ""
        for a in actions:
            if a.frame >= f:
                break
            if a.label in DEAD:
                st = "0"
            elif a.label in CONTROL and a.team:
                st = a.team
        return st

    marks: list[dict] = []
    st = state_before(start)
    if st:
        marks.append({"frame": 1, "key": st})
    win = [a for a in actions if start <= a.frame < start + length]
    later = [a for a in actions if a.frame >= start]
    for a in win:
        fr = a.frame - start + 1
        if a.label in DEAD:
            if st != "0":
                marks.append({"frame": fr, "key": "0"})
            st = "0"
            continue
        if a.label not in CONTROL or not a.team:
            continue
        if a.team != st:
            marks.append({"frame": fr, "key": a.team})
            st = a.team
        if a.label in PASSES:
            nxt = next((b for b in later if b.frame > a.frame and (b.label in CONTROL or b.label in DEAD)), None)
            if nxt is not None and nxt.label in CONTROL and nxt.team == a.team:
                marks.append({"frame": fr, "key": "P"})
    return marks
