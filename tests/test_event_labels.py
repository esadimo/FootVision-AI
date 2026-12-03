import numpy as np
import pandas as pd

from src.evaluation.event_labels import (
    label_events,
    load_labels,
    possession_timeline,
    save_labels,
    score_against_labels,
)

MARKS = [{"frame": 1, "key": "1"}, {"frame": 20, "key": "P"}, {"frame": 50, "key": "0"},
         {"frame": 60, "key": "2"}, {"frame": 80, "key": "P"}, {"frame": 90, "key": "1"}]


def test_possession_timeline_and_events():
    t = possession_timeline(MARKS, 100)
    assert t[0] == "1" and t[48] == "1" and t[49] == "" and t[59] == "2" and t[89] == "1" and t[99] == "1"
    ev = label_events(MARKS)
    assert list(ev.event_type) == ["Pass", "Turnover", "Pass", "Turnover"]
    assert list(ev.frame) == [20, 60, 80, 90]          # turnover through a dead-ball stretch still counts
    assert list(ev.team) == ["1", "2", "2", "1"]


def test_score_maps_team_names_and_matches_events_with_tolerance(tmp_path):
    lab = {"n_frames": 100, "marks": MARKS}
    # pipeline calls team 1 "B"; possession slightly late; one pass found 5 frames late, one missed
    poss = pd.DataFrame({"frame": np.arange(1, 101)})
    poss["possession"] = np.where(poss.frame < 55, "B", np.where(poss.frame < 92, "A", "B"))
    ev = pd.DataFrame({"start_frame": [25, 70], "end_frame": [40, 62], "event_type": ["Pass", "Turnover"],
                       "from_team": ["B", "B"], "to_team": ["B", "A"]})
    s = score_against_labels(lab, poss, ev)
    assert s["label_team_map"] == "A=2,B=1"
    assert s["label_possession_frame_acc"] > 0.9
    assert s["label_pass_n_ref"] == 2 and s["label_pass_precision"] == 1.0 and s["label_pass_recall"] == 0.5
    assert s["label_turnover_n_ref"] == 2 and s["label_turnover_precision"] == 1.0
    save_labels("X", MARKS + [{"frame": 5, "key": "bad"}], 100, root=str(tmp_path))
    assert len(load_labels("X", root=str(tmp_path))["marks"]) == len(MARKS)
