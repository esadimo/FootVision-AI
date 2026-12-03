#!/usr/bin/env python
"""
Score pipeline runs against event labels only (no tracking ground truth needed) — for clips
labelled by hand (data/labels) or converted from professional labels (data/labels_bas).

    python scripts/score_labels.py --runs results/bas_v1 --labels data/labels_bas
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.evaluation.event_labels import label_events, load_labels, score_against_labels  # noqa: E402


def score_run(runs: str, labels_dir: str) -> pd.DataFrame:
    rows = []
    for lp in sorted(glob.glob(os.path.join(labels_dir, "*.json"))):
        clip = os.path.splitext(os.path.basename(lp))[0]
        d = os.path.join(runs, clip)
        if not os.path.exists(os.path.join(d, "possession.csv")):
            continue
        lab = load_labels(clip, labels_dir)
        poss = pd.read_csv(os.path.join(d, "possession.csv")).fillna({"possession": ""})
        ev_path = os.path.join(d, "events.csv")
        ev = pd.read_csv(ev_path) if os.path.getsize(ev_path) > 0 else None
        r = {"clip": clip, **score_against_labels(lab, poss, ev)}
        lev = label_events(lab["marks"])
        r["n_pass_pred"] = int((ev.event_type == "Pass").sum()) if ev is not None and len(ev) else 0
        r["n_pass_ref"] = int((lev.event_type == "Pass").sum())
        r["n_turn_pred"] = int((ev.event_type == "Turnover").sum()) if ev is not None and len(ev) else 0
        r["n_turn_ref"] = int((lev.event_type == "Turnover").sum())
        rows.append(r)
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> dict:
    def f1(tp_key):
        tp = (df[f"label_{tp_key}_recall"] * df[f"n_{tp_key[:4]}_ref"]).sum()
        n_pred, n_ref = df[f"n_{tp_key[:4]}_pred"].sum(), df[f"n_{tp_key[:4]}_ref"].sum()
        prec, rec = tp / max(n_pred, 1), tp / max(n_ref, 1)
        return prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)
    out = {"clips": len(df),
           "possession_frame_acc": df.label_possession_frame_acc.mean(),
           "possession_abs_err_pts": df.label_possession_abs_err_pts.mean()}
    for k in ("pass", "turnover"):
        p, r, f = f1(k)
        out.update({f"{k}_precision": p, f"{k}_recall": r, f"{k}_f1": f})
    out["pass_per_clip_pred/ref"] = f"{df.n_pass_pred.mean():.1f}/{df.n_pass_ref.mean():.1f}"
    out["turn_per_clip_pred/ref"] = f"{df.n_turn_pred.mean():.1f}/{df.n_turn_ref.mean():.1f}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--labels", default="data/labels_bas")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    df = score_run(a.runs, a.labels)
    if df.empty:
        print("no scored clips")
        return
    pd.set_option("display.width", 200)
    cols = ["clip", "label_possession_frame_acc", "label_possession_abs_err_pts", "label_pass_f1",
            "label_turnover_f1", "n_pass_pred", "n_pass_ref", "n_turn_pred", "n_turn_ref"]
    print(df[cols].round(2).to_string(index=False))
    print()
    for k, v in summary(df).items():
        print(f"  {k:28s} {v:.3f}" if isinstance(v, (float, np.floating)) else f"  {k:28s} {v}")
    df.to_csv(a.out or os.path.join(a.runs, "label_scores.csv"), index=False)


if __name__ == "__main__":
    main()
