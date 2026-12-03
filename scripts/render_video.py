"""
Render the annotated broadcast video for an analysed clip: boxes and IDs by team, ball, an
EA FC-style minimap (pitch with its run-off area), possession bar, pass / turnover events and team
shape.  People with role 'other' (substitutes warming up, staff) get a thin grey box and are left
off the minimap.

Reads the files src/pipeline/run.py writes to --output_dir (<seq>_phase9_pitch_coords.csv,
_phase10_ball.csv, _phase11_possession.csv, _phase12_events.csv, _phase13_team_metrics.csv) and
writes <seq>_phase14_ultimate.mp4 (file names kept so existing runs and the web app still work).

Usage:
    python scripts/render_video.py --seq_dir data/SoccerNet/tracking/train/SNMOT-062 --output_dir outputs
"""

import argparse
import csv
import os
import sys
import time
from collections import defaultdict, deque

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import cv2
import numpy as np

from src.calibration.homography import get_homography_for_frame, load_homography, project_point
from src.visualization.overlays import close_all_windows, show_frame
from src.visualization.pitch_plots import distinct_colour, draw_minimap, minimap_size, vivid

FPS = 25.0

# Fallback colors (used only when no kit profile JSON is found)
_DEFAULT_COLORS = {
    "Team A":    (200, 130, 130),
    "Team B":    (80, 200, 80),
    "GK Team A": (0,   140, 255),   # Orange
    "GK Team B": (255, 200,   0),   # Cyan-blue
    "Referee":   (0, 215, 255),
    "Staff/GK":  (128, 128, 128),
    "Unknown":   (140, 140, 140),
}

def load_kit_colors(profile_path: str) -> dict:
    """Load discovered kit colors from phase8 kit profile JSON. Falls back to defaults."""
    import json
    if os.path.exists(profile_path):
        with open(profile_path) as f:
            data = json.load(f)
        raw = data.get("team_colors_bgr", {})
        colors = {k: tuple(v) for k, v in raw.items()}
        print(f"  [Phase 14] Kit colors loaded from profile: {profile_path}")
        return colors
    print(f"  [Phase 14] Kit profile not found ({profile_path}), using default colors.")
    return dict(_DEFAULT_COLORS)

# ─── Data Loaders ─────────────────────────────────────────────────────────────
def load_phase9(path):
    data = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            data[int(row['frame_number'])].append({
                'track_id': int(row['track_id']),
                'team': row['team_label'],
                'bbox': (float(row['bbox_x1']), float(row['bbox_y1']), float(row['bbox_x2']), float(row['bbox_y2'])),
                'foot': (float(row['foot_x_px']), float(row['foot_y_px'])),
                'pitch': (float(row['pitch_x_m']), float(row['pitch_y_m']))
            })
    return data

def load_phase10(path):
    data = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if int(row['ball_detected']) == 1:
                data[int(row['frame_number'])] = (float(row['x_center']), float(row['y_center']))
    return data

def load_phase11(path):
    data = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            data[int(row['frame_number'])] = {
                'poss_team': row['possession_team'],
                'closest_id': int(row['closest_player_id']),
                'dist_m': float(row['closest_distance_m']),
                'pct_A': float(row['team_A_pct']),
                'pct_B': float(row['team_B_pct'])
            }
    return data

def load_phase12(path):
    # Returns active events per frame
    events = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            end_f = int(row['end_frame'])
            # Show event popup for 40 frames (~1.5s) after pass completion
            for i in range(end_f, end_f + 40):
                events[i].append(row)
    return events

def load_phase13(path):
    """Team width / depth per frame; a value is None when that team has too few visible players."""
    def num(v):
        return float(v) if v not in ("", None) else None
    data = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            data[int(row['frame_number'])] = {
                'A_w': num(row['Team A_width_m']), 'A_d': num(row['Team A_depth_m']),
                'B_w': num(row['Team B_width_m']), 'B_d': num(row['Team B_depth_m'])
            }
    return data


# ─── Drawing Components ───────────────────────────────────────────────────────
def draw_transparent_overlay(frame, x, y, w, h, color, alpha=0.6):
    sub_img = frame[y:y+h, x:x+w]
    rect = np.full(sub_img.shape, color, dtype=np.uint8)
    frame[y:y+h, x:x+w] = cv2.addWeighted(sub_img, 1 - alpha, rect, alpha, 0)

def render_dashboard(frame, f_num, p8, p10, p11, p12, p13, ball_trail, H, kit_colors, dims=(105.0, 68.0)):
    h, w = frame.shape[:2]
    out = frame.copy()

    TEAM_A_COLOR = kit_colors.get("Team A",    (200, 130, 130))
    TEAM_B_COLOR = kit_colors.get("Team B",    (80, 200, 80))
    GKA_COLOR    = kit_colors.get("GK Team A", (0,   140, 255))   # Orange
    GKB_COLOR    = kit_colors.get("GK Team B", (255, 200,   0))   # Cyan-blue
    REF_COLOR    = distinct_colour(kit_colors.get("Referee", (0, 215, 255)), [TEAM_A_COLOR, TEAM_B_COLOR])
    STAFF_COLOR  = kit_colors.get("Staff/GK",  (128, 128, 128))

    # 1. Player Bboxes (Phase 8)
    for p in p8:
        team = p['team']
        if team == "Other":       # substitutes warming up, staff: seen, but not part of the game
            x1, y1, x2, y2 = map(int, p['bbox'])
            cv2.rectangle(out, (x1, y1), (x2, y2), (110, 110, 110), 1)
            continue
        if team == "Team A":
            color = TEAM_A_COLOR
        elif team == "Team B":
            color = TEAM_B_COLOR
        elif team == "GK Team A":
            color = GKA_COLOR
        elif team == "GK Team B":
            color = GKB_COLOR
        elif team == "Referee":
            color = REF_COLOR
        else:
            color = STAFF_COLOR
        x1, y1, x2, y2 = map(int, p['bbox'])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        # ID tag
        tag = f"#{p['track_id']}"
        cv2.rectangle(out, (x1, max(0, y1-20)), (x1+40, y1), color, cv2.FILLED)
        cv2.putText(out, tag, (x1+2, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1, cv2.LINE_AA)

    # 2. Possession Connection (Phase 11)
    if p10 and p11['closest_id'] != -1:
        closest = next((x for x in p8 if x['track_id'] == p11['closest_id']), None)
        if closest:
            c_color = (0, 255, 0) if p11['dist_m'] <= 2.5 else (0, 0, 255)
            thick = 2 if p11['dist_m'] <= 2.5 else 1
            bx, by = map(int, p10)
            px, py = map(int, closest['foot'])
            cv2.line(out, (bx, by), (px, py), c_color, thick, cv2.LINE_AA)
            cv2.putText(out, f"{p11['dist_m']:.1f}m", ((bx+px)//2, (by+py)//2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c_color, 2, cv2.LINE_AA)

    # 3. Ball Tracking (Phase 10)
    if p10 is not None and len(ball_trail) > 1:
        for i in range(1, len(ball_trail)):
            f_prev, pt_prev = ball_trail[i-1]
            f_curr, pt_curr = ball_trail[i]

            # Only connect if consecutive frames and physical distance < 60px per frame
            if f_curr - f_prev == 1:
                dist_px = np.hypot(pt_curr[0] - pt_prev[0], pt_curr[1] - pt_prev[1])
                if dist_px < 60.0:
                    # Clean comet tail
                    thickness = max(1, int(3 * (i / len(ball_trail))))
                    cv2.line(out, tuple(map(int, pt_prev)), tuple(map(int, pt_curr)), (0, 140, 255), thickness, cv2.LINE_AA)

    if p10:
        bx, by = map(int, p10)
        cv2.circle(out, (bx, by), 10, (0, 215, 255), 2, cv2.LINE_AA)
        cv2.circle(out, (bx, by), 2, (255, 255, 255), -1)

    # 4. Top HUD Banner (Phase 11 & 13)
    draw_transparent_overlay(out, 0, 0, w, 60, (0,0,0), alpha=0.7)

    cv2.putText(out, f"MATCH DASHBOARD  |  Frame {f_num}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

    # Possession Stats
    p_text = f"POSSESSION: TEAM A {p11['pct_A']:.1f}%  |  TEAM B {p11['pct_B']:.1f}%"
    cv2.putText(out, p_text, (400, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

    # Team Metrics
    if p13:
        def shape(t):
            w, d = p13[f'{t}_w'], p13[f'{t}_d']
            return f"Width {w:.1f}m, Depth {d:.1f}m" if w is not None and d is not None else "n/a"
        m_text = f"TEAM A: {shape('A')}   |   TEAM B: {shape('B')}"
        cv2.putText(out, m_text, (950, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)

    mw, mh = minimap_size(int(w * 0.18), *dims)
    mx0, my0 = 16, h - mh - 22                          # bottom-left corner, above the possession bar

    # 5. Event Popups (Phase 12)
    if p12:
        evt = p12[0]
        text = (f"COMPLETED PASS: {evt['from_team']} #{evt['from_player']} -> #{evt['to_player']}"
                if evt['event_type'] == "Pass"
                else f"TURNOVER! {evt['to_team']} #{evt['to_player']} intercepted")
        if evt['event_type'] == "Pass" and evt['from_team'] == "Team A":
            bg = TEAM_A_COLOR
        elif evt['event_type'] == "Pass":
            bg = TEAM_B_COLOR
        else:
            bg = (0, 0, 255)

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        ex = (w - tw) // 2
        ey = h - 50                                     # bottom centre, clear of the minimap
        cv2.rectangle(out, (ex - 15, ey - th - 15), (ex + tw + 15, ey + 15), bg, cv2.FILLED)
        cv2.rectangle(out, (ex - 15, ey - th - 15), (ex + tw + 15, ey + 15), (255,255,255), 2)
        cv2.putText(out, text, (ex, ey), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)

    # 7. Minimap (EA FC style): bottom-left corner, pitch with its run-off area
    va, vb = vivid(TEAM_A_COLOR), vivid(TEAM_B_COLOR)
    team_col = {"Team A": va, "Team B": vb, "GK Team A": va, "GK Team B": vb,
                "Referee": distinct_colour(REF_COLOR, [va, vb])}
    on_ball = p11['closest_id'] if p11['closest_id'] != -1 and p11['dist_m'] <= 2.5 else None
    dots = []
    for p in p8:
        if p['team'] not in team_col:
            continue                                   # 'Other' and unassigned people are not drawn
        d = {'pitch_x': p['pitch'][0], 'pitch_y': p['pitch'][1], 'colour': team_col[p['team']]}
        if p['team'].startswith("GK"):
            d['ring'] = (255, 255, 255)
        if p['team'] == "Referee":
            d['ring'] = (0, 215, 255)
        if p['track_id'] == on_ball:
            d['ring'] = (255, 255, 255); d['big'] = True
        dots.append(d)
    ball_m = project_point(H, *p10) if (p10 and H is not None) else None
    x0, y0, x1, y1 = draw_minimap(out, dots, ball_m, mx0, my0, mw, *dims)
    cv2.rectangle(out, (x0, y0), (x1, y1), (200, 200, 200), 1)

    # 8. Timeline Bar
    bar_h = 10
    cv2.rectangle(out, (0, h - bar_h), (w, h), (50, 50, 50), cv2.FILLED)
    pct_a = p11['pct_A'] / 100.0 if (p11['pct_A'] + p11['pct_B']) > 0 else 0.5
    sep_x = int(w * pct_a)
    if sep_x > 0:
        cv2.rectangle(out, (0, h - bar_h), (sep_x, h), TEAM_A_COLOR, cv2.FILLED)
    if sep_x < w:
        cv2.rectangle(out, (sep_x, h - bar_h), (w, h), TEAM_B_COLOR, cv2.FILLED)

    return out




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_dir",    default="data/raw/SNMOT-062")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--no_viewer",  action="store_true")
    args = parser.parse_args()

    seq = os.path.basename(args.seq_dir)
    img_dir = os.path.join(args.seq_dir, "img1")
    frames = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png'))])

    print("\n  Phase 14 -- Generating Ultimate Dashboard Video")
    print(f"  Sequence: {seq}")

    # Load kit colors from phase8 profile (fully generalized)
    kit_colors = load_kit_colors(os.path.join(args.output_dir, f"{seq}_kit_profile.json"))
    import json
    summ = os.path.join(args.output_dir, seq, "summary.json")
    dims = tuple(json.load(open(summ)).get("pitch_dims") or (105.0, 68.0)) if os.path.exists(summ) else (105.0, 68.0)

    # Load all data
    d8  = load_phase9(os.path.join(args.output_dir, f"{seq}_phase9_pitch_coords.csv"))
    d10 = load_phase10(os.path.join(args.output_dir, f"{seq}_phase10_ball.csv"))
    d11 = load_phase11(os.path.join(args.output_dir, f"{seq}_phase11_possession.csv"))
    d12 = load_phase12(os.path.join(args.output_dir, f"{seq}_phase12_events.csv"))
    d13 = load_phase13(os.path.join(args.output_dir, f"{seq}_phase13_team_metrics.csv"))

    # per-sequence calibration (new pipeline) first; legacy shared file only as fallback
    h_file = os.path.join(args.output_dir, f"{seq}_homography.json")
    if not os.path.exists(h_file):
        h_file = os.path.join(args.output_dir, "homography_keyframes.json")
    if not os.path.exists(h_file):
        h_file = os.path.join(args.output_dir, "homography.npy")
    calib = load_homography(h_file)

    first = cv2.imread(os.path.join(img_dir, frames[0]))
    fh, fw = first.shape[:2]

    out_path = os.path.join(args.output_dir, f"{seq}_phase14_ultimate.mp4")
    # H.264 plays in browsers (the web UI) and QuickTime; fall back to MPEG-4 Part 2 if unavailable
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"avc1"), FPS, (fw, fh))
    if not writer.isOpened():
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (fw, fh))

    ball_trail = deque(maxlen=12)
    t0 = time.time()

    for fi, fname in enumerate(frames):
        fnum = fi + 1
        frame = cv2.imread(os.path.join(img_dir, fname))

        H = get_homography_for_frame(calib, fi, fw, fh)

        p10 = d10.get(fnum, None)
        if p10 is not None:
            ball_trail.append((fnum, p10))
        else:
            ball_trail.clear()

        p8  = d8.get(fnum, [])
        p11 = d11.get(fnum, {'poss_team': 'None', 'closest_id': -1, 'dist_m': 99, 'pct_A': 50, 'pct_B': 50})
        p12 = d12.get(fnum, [])
        p13 = d13.get(fnum, None)

        final_frame = render_dashboard(frame, fnum, p8, p10, p11, p12, p13, ball_trail, H, kit_colors, dims)
        writer.write(final_frame)

        if not args.no_viewer:
            show_frame(final_frame, "FootVision AI Ultimate Dashboard")

        if fnum % 50 == 0 or fnum == len(frames):
            el = time.time() - t0
            fps = fnum / el if el > 0 else 0
            eta = (len(frames) - fnum) / fps if fps > 0 else 0
            print(f"  Frame {fnum}/{len(frames)} | {fps:.1f} FPS | ETA {eta:.0f}s")

    writer.release()
    close_all_windows()
    print(f"\n  [Success] Ultimate Video saved to: {out_path}\n")



if __name__ == "__main__":
    main()
