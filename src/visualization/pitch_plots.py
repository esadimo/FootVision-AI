"""
src.visualization.pitch_plots — EA FC-style minimap: a top-down pitch with its run-off area,
blended onto the broadcast frame.

The pitch is drawn with a strip of `runoff` metres around it (darker green), so linesmen, players
taking throw-ins and anyone just off the pitch appear where they are instead of being pinned to
the touchline.  Positions further out are clamped to the edge of that strip.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.calibration.pitch_model import (
    CENTER_CIRCLE_RADIUS,
    GOAL_AREA_DEPTH,
    GOAL_AREA_WIDTH,
    GOAL_WIDTH,
    PENALTY_BOX_DEPTH,
    PENALTY_BOX_WIDTH,
    PENALTY_SPOT_DIST,
    PITCH_LENGTH,
    PITCH_WIDTH,
)

RUNOFF_M = 6.0
PANEL = (24, 26, 24)
RUNOFF = (40, 74, 44)
GRASS = (52, 112, 60)
GRASS_STRIPE = (58, 122, 66)
LINE = (232, 236, 232)
REFEREE = (30, 30, 30)


def distinct_colour(colour, avoid, fallback=REFEREE, min_dist: float = 90.0):
    """`colour` unless it is too close (BGR distance) to any colour in `avoid`; then `fallback`."""
    c = np.array(colour, float)
    if any(np.linalg.norm(c - np.array(a, float)) < min_dist for a in avoid):
        return tuple(int(v) for v in fallback)
    return tuple(int(v) for v in colour)


def vivid(colour, min_s: float = 0.65, min_v: float = 0.8) -> tuple[int, int, int]:
    """A kit's median colour is often dull (shirt mixed with shorts, shadow); for display, raise the
    saturation and brightness of coloured kits (white / black / grey kits are left alone)."""
    hsv = cv2.cvtColor(np.uint8([[colour]]), cv2.COLOR_BGR2HSV)[0, 0].astype(float)
    if hsv[1] >= 0.15 * 255:
        hsv[1] = max(hsv[1], min_s * 255); hsv[2] = max(hsv[2], min_v * 255)
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0])


def minimap_size(width: int, pitch_len: float = PITCH_LENGTH, pitch_wid: float = PITCH_WIDTH,
                 runoff: float = RUNOFF_M) -> tuple[int, int]:
    return width, int(round(width * (pitch_wid + 2 * runoff) / (pitch_len + 2 * runoff)))


def draw_minimap(img: np.ndarray, people: list[dict], ball: tuple[float, float] | None = None,
                 x0: int = 0, y0: int = 0, width: int = 480, pitch_len: float = PITCH_LENGTH,
                 pitch_wid: float = PITCH_WIDTH, runoff: float = RUNOFF_M, alpha: float = 0.85,
                 ss: int = 2) -> tuple[int, int, int, int]:
    """
    Blend the minimap onto `img` in place with its top-left corner at (x0, y0).
    people: dicts with pitch_x, pitch_y (metres), colour (BGR), and optionally ring (BGR outline,
            e.g. for goalkeepers / the player on the ball) and big (bool).
    ball  : (x, y) in metres, or None.
    Returns the panel rectangle (x0, y0, x1, y1).
    """
    L, W, R = pitch_len, pitch_wid, runoff
    w, h = minimap_size(width, L, W, R)
    S = width * ss / (L + 2 * R)                       # canvas pixels per metre (supersampled)
    cv = np.full((h * ss, w * ss, 3), PANEL, np.uint8)

    def p(x, y):
        x = min(max(x, -R + 0.8), L + R - 0.8); y = min(max(y, -R + 0.8), W + R - 0.8)
        return int(round((x + R) * S)), int(round((y + R) * S))

    lt = max(1, int(round(1.0 * ss)))
    cv2.rectangle(cv, p(-R, -R), p(L + R, W + R), RUNOFF, -1)
    # mowing stripes
    n = 12
    for i in range(n):
        cv2.rectangle(cv, p(L * i / n, 0), p(L * (i + 1) / n, W), GRASS if i % 2 else GRASS_STRIPE, -1)
    line = lambda a, b: cv2.line(cv, p(*a), p(*b), LINE, lt, cv2.LINE_AA)
    rect = lambda a, b: cv2.rectangle(cv, p(*a), p(*b), LINE, lt, cv2.LINE_AA)
    rect((0, 0), (L, W))
    line((L / 2, 0), (L / 2, W))
    cv2.circle(cv, p(L / 2, W / 2), int(CENTER_CIRCLE_RADIUS * S), LINE, lt, cv2.LINE_AA)
    cv2.circle(cv, p(L / 2, W / 2), max(2, ss + 1), LINE, -1, cv2.LINE_AA)
    for side in (0, 1):
        gx = 0 if side == 0 else L
        sgn = 1 if side == 0 else -1
        rect((gx, (W - PENALTY_BOX_WIDTH) / 2), (gx + sgn * PENALTY_BOX_DEPTH, (W + PENALTY_BOX_WIDTH) / 2))
        rect((gx, (W - GOAL_AREA_WIDTH) / 2), (gx + sgn * GOAL_AREA_DEPTH, (W + GOAL_AREA_WIDTH) / 2))
        spot = (gx + sgn * PENALTY_SPOT_DIST, W / 2)
        cv2.circle(cv, p(*spot), max(2, ss + 1), LINE, -1, cv2.LINE_AA)
        # penalty arc: the part of the 9.15 m circle around the spot outside the box
        half = np.degrees(np.arccos((PENALTY_BOX_DEPTH - PENALTY_SPOT_DIST) / CENTER_CIRCLE_RADIUS))
        start = -half if side == 0 else 180 - half
        cv2.ellipse(cv, p(*spot), (int(CENTER_CIRCLE_RADIUS * S),) * 2, 0, start, start + 2 * half, LINE, lt, cv2.LINE_AA)
        # goal, drawn behind the line
        rect((gx, (W - GOAL_WIDTH) / 2), (gx - sgn * 1.5, (W + GOAL_WIDTH) / 2))
    for cx, cy, a0 in ((0, 0, 0), (L, 0, 90), (L, W, 180), (0, W, 270)):
        cv2.ellipse(cv, p(cx, cy), (int(S),) * 2, 0, a0, a0 + 90, LINE, lt, cv2.LINE_AA)

    r = int(round(max(6.0, 1.6 * S / ss) * ss))
    for q in sorted(people, key=lambda q: q.get("big", False)):
        x, y = q.get("pitch_x"), q.get("pitch_y")
        if x is None or y is None or not (np.isfinite(x) and np.isfinite(y)):
            continue
        c = p(x, y)
        rr = int(r * 1.15) if q.get("big") else r
        cv2.circle(cv, c, rr + ss, q.get("ring", (20, 20, 20)), -1, cv2.LINE_AA)
        cv2.circle(cv, c, rr, tuple(int(v) for v in q["colour"]), -1, cv2.LINE_AA)
    if ball is not None and all(np.isfinite(ball)):
        c = p(*ball)
        cv2.circle(cv, c, int(r * 0.6) + ss, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(cv, c, int(r * 0.6), (255, 255, 255), -1, cv2.LINE_AA)

    small = cv2.resize(cv, (w, h), interpolation=cv2.INTER_AREA)
    H, Wd = img.shape[:2]
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, Wd), min(y0 + h, H)
    if xb <= xa or yb <= ya:
        return x0, y0, x0 + w, y0 + h
    roi = img[ya:yb, xa:xb]
    src = small[ya - y0:yb - y0, xa - x0:xb - x0]
    img[ya:yb, xa:xb] = cv2.addWeighted(src, alpha, roi, 1 - alpha, 0)
    return x0, y0, x0 + w, y0 + h
