"""
src.pipeline.roles_teams — role (player / goalkeeper / referee / other) and team per track.

Roles: confidence-weighted vote of the fine-tuned detector's class over the whole
track (a referee mis-detected as a player for a few frames does not flip).

Teams: outfield-player tracks are clustered into two kits (src.teams.team_clusterer).
Goalkeepers wear a third kit, so they cannot be clustered with their team; each
goalkeeper is assigned to the team whose players' median pitch-x is on the same
side of the halfway line as him (the team he defends for).

Goalkeepers: the detector rarely predicts the goalkeeper class (≈7 % recall on
SoccerNet game 4), but a keeper is easy to recognise from context — his kit
matches neither team (team clustering leaves him unassigned) and he stays near
his own goal.  `refine_goalkeepers` promotes such tracks, at most one keeper at a
time per goal.

Officials: the referee is found first (well inside the pitch, in neither team's kit) and his
kit decides who at the touchline is a linesman; everyone else there wearing neither team's
kit (substitutes warming up in bibs, staff, ball kids) gets role 'other' and is left out of
teams, analytics and the drawings (`assign_officials`).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from src.teams.team_clusterer import assign_teams, extract_features

ROLE_NAMES = {0: "player", 1: "goalkeeper", 2: "referee"}


def track_roles(tracks: pd.DataFrame) -> dict[int, str]:
    out = {}
    for tid, g in tracks.groupby("track_id"):
        w = g.groupby("cls").conf.sum()
        out[int(tid)] = ROLE_NAMES.get(int(w.idxmax()), "player")
    return out


def demote_goalkeepers(tracks: pd.DataFrame, roles: dict[int, str], pitch_len: float = 105.0,
                       max_goal_m: float = 35.0, min_frames: int = 10, max_overlap: int = 5) -> dict[int, str]:
    """
    A goal has one keeper at a time.  When a team's outfield kit resembles a keeper kit (e.g. yellow
    shirts, SN-BAS Middlesbrough–Preston) the detector calls half the players 'goalkeeper' and they
    would be left out of team clustering.  Detector-voted keepers are demoted to 'player' when
    (a) their median position is more than `max_goal_m` from both goal lines, or (b) per half they
    overlap in time with a keeper closer to that goal (closest first; tracks shorter than
    `min_frames` cannot claim a slot).
    """
    if "pitch_x" not in tracks or tracks.pitch_x.isna().all():
        return roles
    roles = dict(roles)
    cand = {0: [], 1: []}
    for tid, g in tracks.groupby("track_id"):
        tid = int(tid)
        if roles.get(tid) != "goalkeeper":
            continue
        mx = float(np.nanmedian(g.pitch_x))
        if np.isnan(mx):
            continue
        d = min(mx, pitch_len - mx)
        if d > max_goal_m:
            roles[tid] = "player"
            continue
        cand[0 if mx < pitch_len / 2 else 1].append((d, -len(g), tid, int(g.frame.min()), int(g.frame.max())))
    for cs in cand.values():
        taken = []
        for _, negn, tid, a, b in sorted(cs):
            free = all(min(b, e) - max(a, s) + 1 <= max_overlap for s, e in taken)
            if free and -negn >= min_frames:
                taken.append((a, b))
            elif not free:
                roles[tid] = "player"
    return roles


def refine_goalkeepers(tracks: pd.DataFrame, roles: dict[int, str], team_of: dict[int, str],
                      pitch_len: float = 105.0, pitch_wid: float = 68.0, goal_zone_m: float = 25.0,
                      min_frames: int = 10, max_overlap: int = 5, min_gk_share: float = 0.3,
                      kit_dist: dict[int, float] | None = None, kit_outlier: float = 2.0,
                      team_kit: float = 1.0) -> dict[int, str]:
    """
    Promote 'player' tracks to goalkeeper when they (a) wear neither team's kit (no team
    assigned, or kit_dist — distance to the nearest team kit centroid in units of the teams'
    typical spread — ≥ kit_outlier) or were often detected as goalkeeper, and (b) stay within
    `goal_zone_m` of a goal line, inside the pitch.  On game 4, keepers sit at ≥ 2.8 spreads
    and outfield players near goal at ≤ 1.0, while team clustering only leaves a track
    unassigned beyond 3 spreads.  Per goal, candidates are taken greedily by evidence and
    must not overlap in time with an already chosen keeper (one keeper per goal at a time).
    Returns the updated roles dict.
    """
    if "pitch_x" not in tracks or tracks.pitch_x.isna().all():
        return roles
    roles = dict(roles)
    cand = {0: [], 1: []}   # side 0 = goal at x=0, side 1 = goal at x=L
    for tid, g in tracks.groupby("track_id"):
        tid = int(tid)
        if roles.get(tid) != "player" or len(g) < min_frames:
            continue
        mx, my = float(np.nanmedian(g.pitch_x)), float(np.nanmedian(g.pitch_y)) if "pitch_y" in g else pitch_wid / 2
        if np.isnan(mx) or not (-2 <= mx <= pitch_len + 2) or abs(my - pitch_wid / 2) > 25:
            continue
        side = 0 if mx < pitch_len / 2 else 1
        if min(mx, pitch_len - mx) > goal_zone_m:
            continue
        w = g.groupby("cls").conf.sum()
        gk_share = float(w.get(1, 0.0) / max(w.sum(), 1e-9))
        if kit_dist is not None and tid in kit_dist:
            no_team = kit_dist[tid] >= kit_outlier
            if kit_dist[tid] <= team_kit:
                continue          # clearly a team's kit: a defender, whatever the detector says
        else:
            no_team = team_of.get(tid, "") == ""
        if not (no_team or gk_share >= min_gk_share):
            continue
        score = len(g) * (no_team + gk_share)
        cand[side].append((score, tid, int(g.frame.min()), int(g.frame.max())))
    # Detector-voted goalkeeper tracks are kept but do not block a slot: they are often short
    # fragments of the same keeper whose main track was voted 'player'.
    taken = {0: [], 1: []}
    for side, cs in cand.items():
        for _, tid, a, b in sorted(cs, reverse=True):
            if all(min(b, e) - max(a, s) + 1 <= max_overlap for s, e in taken[side]):
                roles[tid] = "goalkeeper"
                taken[side].append((a, b))
    return roles


def assign_officials(tracks: pd.DataFrame, roles: dict[int, str], team_of: dict[int, str],
                     feat: dict[int, np.ndarray] | None, spread: float, kit_dist: dict[int, float] | None,
                     pitch_len: float = 105.0, pitch_wid: float = 68.0, min_frames: int = 10,
                     inner_m: float = 5.0, ref_kit: float = 1.0, min_kit: float = 1.5, band_m: float = 4.0,
                     sure_r: float = 0.5, far_r: float = 0.8, det_sure: float = 0.9, det_keep: float = 0.3,
                     cand_kit: float = 1.25,
                     max_overlap: int = 5) -> dict[int, str]:
    """
    Officials, and the people around the pitch who are not part of the game.

    1. Main referee: tracks that stay well inside the pitch (≥ inner_m from the lines, outside the
       penalty areas) in neither team's kit.  The longest wins; their mean kit is the official kit.
    2. On the pitch, a team-less track in a clearly distinct kit (kit_dist ≥ min_kit), outside the
       penalty areas, is an official (as before).
    3. Touchline (median within band_m of a touchline, or beyond it): candidates are the detector's
       referees (or tracks it calls 'referee' in ≥ det_keep of frames) and team-less tracks whose kit
       is clearly unlike both teams (kit_dist ≥ cand_kit).  Kit likeness r = distance to the official
       kit / distance to the nearest team kit.  When some candidate is clearly in the official kit
       (r ≤ sure_r) the kit decides: those, and team-less candidates with ≥ det_keep detector votes,
       are officials (linesmen, fourth official); the others with r ≥ far_r are 'other' (bibs, staff).
       Otherwise only one person per overlapping group on a touchline stays an official (a linesman
       is alone, substitutes warm up in groups); more than band_m beyond the line it is promoted
       only if its kit is closer to the official kit than to a team's (r < 1).  The rest → 'other'.
    A track the detector calls 'referee' in ≥ det_sure of its frames (≥ 1 s) is never demoted and is
    preferred as the main referee; kit alone demotes only tracks it calls 'referee' in < det_keep of
    frames (team kits close to the referee's make the kit ratio ambiguous).
    A team-kit track at the touchline stays a player (throw-in).  Kit distances are in units of
    the teams' kit spread; `feat` maps track → mean kit feature.
    """
    if "pitch_x" not in tracks or tracks.pitch_x.isna().all():
        return roles
    roles = dict(roles)
    L, W = pitch_len, pitch_wid
    kd = kit_dist or {}
    st = {}
    for tid, g in tracks.groupby("track_id"):
        tid = int(tid)
        if roles.get(tid) == "goalkeeper":
            continue
        x, y = g.pitch_x.to_numpy(float), g.pitch_y.to_numpy(float)
        ok = ~np.isnan(x) & ~np.isnan(y)
        if not ok.any():
            continue
        x, y = x[ok], y[ok]
        inner = np.minimum(np.minimum(x, L - x), np.minimum(y, W - y)) >= inner_m
        w = g.groupby("cls").conf.sum()
        mx, my = float(np.median(x)), float(np.median(y))
        if abs(my - W / 2) > W / 2 + 25 or not (-25 <= mx <= L + 25):
            continue                                   # position is a calibration failure: leave it
        st[tid] = dict(n=len(g), frames=set(g.frame.astype(int)), box=g.set_index("frame")[["x1", "y1", "x2", "y2"]],
                       mx=mx, my=my,
                       line=min(abs(my), abs(my - W)), outside=my < 0 or my > W,
                       inner=float(inner.mean()), central=min(mx, L - mx) >= 16.5,
                       det_ref=float(w.get(2, 0.0) / max(w.sum(), 1e-9)))
    have_feat = feat is not None and spread > 0

    def same_person(t, u, shared):
        a = st[t]["box"].loc[sorted(shared)].to_numpy(float); b = st[u]["box"].loc[sorted(shared)].to_numpy(float)
        iw = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
        ih = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
        area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
        return float(np.median(iw * ih / np.maximum(area(a) + area(b) - iw * ih, 1e-9))) >= 0.3

    def free(t, taken):
        """Shares at most max_overlap frames with every track in `taken`, unless the two tracks are
        one person tracked twice (boxes on top of each other)."""
        for u in taken:
            shared = st[t]["frames"] & st[u]["frames"]
            if len(shared) > max_overlap and not same_person(t, u, shared):
                return False
        return True

    # 1. main referee → official kit
    sure_det = {t for t, s in st.items() if s["det_ref"] >= det_sure and s["n"] >= 25}
    cand = [t for t, s in st.items() if s["n"] >= min_frames and s["inner"] >= 0.8
            and roles.get(t) in ("player", "referee")
            and ((s["central"] and (team_of.get(t, "") == "" or (s["det_ref"] >= 0.5 and kd.get(t, 0.0) >= ref_kit)))
                 or t in sure_det)]
    cand.sort(key=lambda t: -st[t]["n"] * (2 if t in sure_det else 1))
    official = None
    if cand:
        main = cand[0]
        roles[main] = "referee"
        if have_feat and main in feat:
            official = feat[main]

    def d_off(t):
        if official is None or not have_feat or t not in feat:
            return np.inf
        return float(np.linalg.norm(feat[t] - official) / spread)

    # touchline people; positions far beyond the line are not trusted to mean 'bench' (near the image
    # edge the calibration can be several metres off), so they are judged like the rest
    touch = {t for t, s in st.items() if s["line"] <= band_m or s["outside"]}
    # 2. on the pitch
    for t, s in st.items():
        if t in touch or roles.get(t) != "player" or team_of.get(t, "") != "" or s["n"] < 25:
            continue
        if kit_dist is not None and kd.get(t, np.inf) < min_kit:
            continue
        in_box = min(s["mx"], L - s["mx"]) < 16.5 and abs(s["my"] - W / 2) < 20.16
        if -3 <= s["mx"] <= L + 3 and not in_box:
            roles[t] = "referee"

    # 3. touchline.  Kit likeness r = distance to the official kit / distance to the nearest team kit
    # (relative, so it survives the clip-to-clip change of kit-feature scale).
    def r_off(t):
        d, k = d_off(t), kd.get(t, np.nan)
        return d / k if np.isfinite(d) and k and np.isfinite(k) else np.inf

    # candidates: the detector's referees, and team-less tracks in a kit clearly unlike both teams
    # (a team-less track close to a team kit is usually a player seen in close-up or blurred)
    cands = [t for t in touch if roles.get(t) == "referee" or st[t]["det_ref"] >= det_keep
             or (team_of.get(t, "") == "" and kd.get(t, np.inf) >= cand_kit)]
    sure = {t for t in cands if r_off(t) <= sure_r}
    if sure:
        # the referee's kit is recognisable in this clip: it alone decides
        for t in cands:
            if t in sure or t in sure_det or (st[t]["det_ref"] >= det_keep and team_of.get(t, "") == ""):
                roles[t] = "referee"
            elif st[t]["det_ref"] >= det_keep:
                continue                               # team kit with some referee votes: leave it
            elif r_off(t) >= far_r:
                roles[t] = "other"
        return roles
    # kit not decisive: a linesman is alone on his stretch of touchline, substitutes and staff stand
    # in groups — per touchline keep the most official-looking of any overlapping group.
    def cost(t):
        return st[t]["line"] - st[t]["det_ref"] + 0.5 * min(r_off(t), 3.0)
    for side in (0, 1):
        taken = []
        for t in sorted([t for t in cands if (st[t]["my"] < W / 2) == (side == 0)], key=lambda t: (cost(t), -st[t]["n"])):
            if free(t, taken):
                taken.append(t)
                if roles.get(t) != "referee" and team_of.get(t, "") == "" and st[t]["n"] >= 25 \
                        and -3 <= st[t]["mx"] <= L + 3 and kd.get(t, np.inf) >= min_kit \
                        and (official is None or st[t]["line"] <= band_m or r_off(t) < 1.0):
                    # distinct kit and alone; far beyond the line (shaky positions, close-ups) the kit
                    # must also be closer to the official kit than to a team's
                    roles[t] = "referee"
            elif t not in sure_det:
                roles[t] = "other"
    return roles


def goalkeeper_teams(tracks: pd.DataFrame, roles: dict[int, str], team_of: dict[int, str],
                     pitch_len: float = 105.0) -> dict[int, str]:
    """
    Each goalkeeper gets the team that defends his goal: the team whose outfield players'
    positions (all detections, so long tracks weigh more than fragments) have the lower
    median pitch-x defends the goal at x = 0.
    """
    team_of = dict(team_of)
    if "pitch_x" not in tracks:
        return team_of
    t = tracks[["track_id", "pitch_x"]].dropna()
    tm = t.track_id.map(lambda x: team_of.get(int(x), "") if roles.get(int(x)) == "player" else "")
    side = {k: float(t.pitch_x[tm == k].median()) for k in ("A", "B") if (tm == k).any()}
    if len(side) < 2:
        return team_of
    left, right = min(side, key=side.get), max(side, key=side.get)
    for tid, g in t.groupby("track_id"):
        if roles.get(int(tid)) == "goalkeeper":
            team_of[int(tid)] = left if g.pitch_x.median() < pitch_len / 2 else right
    return team_of


def assign_roles_and_teams(tracks: pd.DataFrame, read_frame: Callable[[int], np.ndarray],
                           pitch_len: float = 105.0, max_per_track: int = 40,
                           pitch_wid: float = 68.0, return_model: bool = False,
                           merge_back: float = 0.66, officials: bool = True):
    """
    tracks: frame, track_id, x1..y2, conf, cls (+ pitch_x for goalkeeper side assignment).
    Returns tracks with added columns role, team ('A'/'B'/'' ) and team_margin.
    """
    roles = demote_goalkeepers(tracks, track_roles(tracks), pitch_len)
    feats = extract_features(read_frame, tracks, max_per_track=max_per_track)
    players = {t for t, r in roles.items() if r == "player"}
    teams, model = assign_teams(feats, player_tracks=players, return_model=True, merge_back=merge_back)
    team_of = {t: v["team"] for t, v in teams.items() if roles.get(t) == "player"}
    margin = {t: v["margin"] for t, v in teams.items()}
    kit_dist = None
    if model is not None and len(feats):
        mf = feats.groupby("track_id").feat.apply(lambda v: np.mean(np.stack(v.values), 0))
        kit_dist = {int(t): float(min(np.linalg.norm(f - model["A"]), np.linalg.norm(f - model["B"]))
                                  / max(model["spread"], 1e-9)) for t, f in mf.items()}
    roles = refine_goalkeepers(tracks, roles, team_of, pitch_len, pitch_wid, kit_dist=kit_dist)
    if officials:
        mean_feat = ({int(t): f for t, f in mf.items()} if model is not None and len(feats) else None)
        roles = assign_officials(tracks, roles, team_of, mean_feat, model["spread"] if model else 0.0, kit_dist,
                                 pitch_len, pitch_wid)
    # held-out kit clusters that turned out not to be officials or keepers go back to their team
    for t, v in teams.items():
        if v.get("held_out") and roles.get(t) == "player" and team_of.get(t, "") == "":
            team_of[t] = v["nearest"]
    team_of = {t: v for t, v in team_of.items() if roles.get(t) == "player"}

    team_of = goalkeeper_teams(tracks, roles, team_of, pitch_len)
    out = tracks.copy()
    out["role"] = out.track_id.map(roles).fillna("player")
    out["team"] = out.track_id.map(team_of).fillna("")
    out["team_margin"] = out.track_id.map(margin)
    return (out, model) if return_model else out
