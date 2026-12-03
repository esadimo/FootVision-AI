"""Label events: mark possession and passes by hand, then score the pipeline against your labels."""

import os

import numpy as np
import pandas as pd
import streamlit as st

from src.data.soccernet import Sequence
from src.evaluation.event_labels import load_labels, save_labels, score_against_labels
from ui.common import (
    LABEL_VIDEO_DIR,
    clip_label,
    discover_clips,
    discover_runs,
    label_video,
    load_csv,
    rel,
    run_clips,
    team_kit_samples,
)
from ui.components import event_labeler as _labeler

TEAM_COL = {"1": "#2a78d6", "2": "#eb6834"}

st.title("Label events")
st.caption("SoccerNet has no labels for possession or passes. Mark them here while watching a clip; "
           "the pipeline is then scored against what you saw. Labels are saved to `data/labels/`.")

clips = discover_clips()
labelled = {c for c in clips if load_labels(c)}
c1, c2 = st.columns([3, 1])
clip = c1.selectbox("Clip", list(clips), format_func=lambda c: ("✓ " if c in labelled else "") + clip_label(c, clips[c]),
                    index=list(clips).index("SNMOT-116") if "SNMOT-116" in clips else 0,
                    help="✓ = already labelled. Test-split clips (SNMOT-116 and up) give the fairest scores.")
c2.metric("Clips labelled", len(labelled))
src = clips[clip]
seq = Sequence(src)

with st.expander("How to label", expanded=not labelled):
    st.markdown("""
- **1 / 2** — from this moment *team 1 / team 2 has the ball*: a player controls it (dribbling, receiving,
  shielding, taking a throw-in or free kick). Mark it when the first touch happens.
- **0** — *nobody has the ball*: it is loose, a 50/50 header, a clearance nobody controls, or out of play.
- **P** — a *completed pass*: mark the moment of the kick, only when a team-mate receives it.
  While a pass travels between team-mates, the team keeps the ball — don't press 0.
- A turnover is simply a change from 1 to 2 (or back); you don't mark it separately.
- Start by pressing 1 or 2 (or 0) on frame 1 so the whole clip is covered.
- Arrow keys step one frame, **[ ]** change speed. Labelling a 30 s clip takes about 5 minutes at half speed.
""")

# which kit is team 1 / team 2
runs_with = [r for r in discover_runs() if clip in run_clips(r)]
kits = team_kit_samples(src, run_tracks=load_csv(os.path.join(runs_with[0], clip, "tracks.csv")) if runs_with else None)
k1, k2 = st.columns(2)
for col, t in ((k1, "1"), (k2, "2")):
    col.markdown(f"<span style='color:{TEAM_COL[t]};font-weight:600'>■ Team {t}</span> (key **{t}**)",
                 unsafe_allow_html=True)
    if kits[t]:
        col.image(np.hstack(kits[t]), width=60 * len(kits[t]))
    else:
        col.caption("No kit samples (no ground truth or analysed run for this clip).")

# player
mp4 = os.path.join(LABEL_VIDEO_DIR, f"{clip}.mp4")
if not os.path.exists(mp4):
    bar = st.progress(0.0, text="Preparing the video for labelling (once per clip)…")
    label_video(src, progress=lambda f: bar.progress(f, text="Preparing the video for labelling (once per clip)…"))
    bar.empty()
saved = load_labels(clip) or {}
val = _labeler(clip=clip, video_url=f"/app/static/label_videos/{clip}.mp4", fps=seq.fps, n_frames=seq.n_frames,
               marks=saved.get("marks", []), team_names={"1": "Team 1", "2": "Team 2"},
               team_colors=TEAM_COL, key=f"labeler_{clip}", default=None)
if val and val.get("clip") == clip and val.get("nonce") != st.session_state.get(f"saved_nonce_{clip}"):
    st.session_state[f"saved_nonce_{clip}"] = val["nonce"]
    p = save_labels(clip, val["marks"], seq.n_frames, seq.fps)
    st.session_state["label_toast"] = f"Saved {len(val['marks'])} marks to {rel(p)}"
    st.rerun()
if "label_toast" in st.session_state:
    st.toast(st.session_state.pop("label_toast"))

# score
st.subheader("Pipeline vs your labels")
if not saved or not saved.get("marks"):
    st.info("Save some labels to see how the pipeline compares.")
else:
    rows = []
    for r in runs_with:
        poss, ev = load_csv(os.path.join(r, clip, "possession.csv")), load_csv(os.path.join(r, clip, "events.csv"))
        if poss is None:
            continue
        s = score_against_labels(saved, poss, ev if ev is not None else pd.DataFrame(
            columns=["start_frame", "end_frame", "event_type"]))
        rows.append({"Results folder": rel(r),
                     "Possession: right team per frame": 100 * s["label_possession_frame_acc"],
                     "Possession % error (pts)": s["label_possession_abs_err_pts"],
                     "Passes found": f"{s['label_pass_n_pred'] and round(s['label_pass_precision'] * s['label_pass_n_pred'])}"
                                     f" of {s['label_pass_n_ref']}",
                     "Pass F1": s["label_pass_f1"], "Turnover F1": s["label_turnover_f1"],
                     "Labelled share of clip": 100 * s["label_possession_coverage"]})
    if not rows:
        st.info("This clip hasn't been analysed yet. Run it on **Analyse a clip**, then come back.")
    else:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, column_config={
            "Possession: right team per frame": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
            "Labelled share of clip": st.column_config.NumberColumn(format="%.0f%%"),
            "Possession % error (pts)": st.column_config.NumberColumn(format="%.1f"),
            "Pass F1": st.column_config.NumberColumn(format="%.2f"),
            "Turnover F1": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Passes match within ±15 frames of your kick mark; turnovers within ±15 frames of the losing "
                   "team's last touch or the winning team's first control. Scores over all labelled clips appear "
                   "on **Accuracy**.")
