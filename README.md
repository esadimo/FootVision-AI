# FootVision AI

[![CI](https://github.com/esadimo/FootVision-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/esadimo/FootVision-AI/actions/workflows/ci.yml)

> Automated football match analysis from recorded video.

## 🎥 Demo

![FootVision AI Demo](outputs/footvision_preview.gif)

▶️ [Watch the full output video](outputs/SNMOT-062_phase14_ultimate.mp4)

## Project Overview

FootVision AI is a computer-vision pipeline that watches a recorded football match and automatically produces match statistics — player tracking, team separation, pitch mapping, possession estimation, and visualizations.

See [SPEC.md](SPEC.md) for the precise scope of Version 1.

### How it works

```mermaid
flowchart TB
    video["<b>Video clip</b><br/><small>OpenCV, SoccerNet</small>"]
    models["<b>Trained models</b><br/><small>PyTorch on Apple GPU (MPS)</small>"]

    subgraph pipeline["Pipeline · Python, NumPy, pandas"]
        direction LR
        detect["<b>Detect</b><br/><small>YOLO26s, Ultralytics</small>"]
        track["<b>Track</b><br/><small>BoT-SORT + re-ID</small>"]
        calib["<b>Calibrate</b><br/><small>OpenCV, SciPy</small>"]
        teams["<b>Roles, teams</b><br/><small>HSV + k-means</small>"]
        stitch["<b>Stitch</b><br/><small>Re-ID embeddings</small>"]
        ball["<b>Ball path</b><br/><small>DP + zoomed YOLO</small>"]
        analytics["<b>Analytics</b><br/><small>Kalman smoother</small>"]
        detect --> track --> calib --> teams --> stitch --> ball --> analytics
    end

    results["<b>Results per clip</b><br/><small>CSV, JSON, MP4</small>"]
    webapp["<b>Web app</b><br/><small>Streamlit, Plotly, JS</small>"]
    evaluation["<b>Evaluation</b><br/><small>TrackEval, SciPy</small>"]
    gt["<b>Ground truth</b><br/><small>SoccerNet + your labels</small>"]

    video --> detect
    models --> detect
    models --> track
    analytics --> results
    results --> webapp
    results --> evaluation
    gt --> evaluation
    evaluation --> webapp
    webapp -. "Label events" .-> gt
    webapp -. "Analyse starts a run" .-> detect

    classDef stage fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef app fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class detect,track,calib,teams,stitch,ball,analytics stage
    class webapp,evaluation app
```

---

## Accurate pipeline (v2)

The phase-by-phase scripts (below) were replaced by a single-pass pipeline in `src/pipeline/`
that is measured against SoccerNet-Tracking ground truth. The original runner is kept as
`scripts/run_pipeline_legacy.py`.

```
detect (cached) → track (BoT-SORT + player re-ID) → PTZ camera calibration → pitch coordinates
  → roles & teams → split tracks whose kit changes team → tracklet stitching (re-ID, gaps up to 30 s) → roles & teams
  → ball trajectory (+ zoomed second detection pass) → smoothing → control / possession / passes → player & team statistics
```

### Accuracy on the SoccerNet test split (49 clips, never used for training or tuning)

| Metric | Original pipeline | v2 |
|---|---|---|
| Tracking HOTA | 0.44 | **0.70** |
| IDF1 (identity kept) | 0.49 | **0.86** |
| ID switches per 30 s clip | 141 | **33** |
| Team assignment | 82% | **98.2%** |
| Goalkeeper precision / recall | 27% / — | **93% / 90%** |
| Ball within 10 px | 46% | **77%** |
| Calibration: players projected at the right height (±25%) | — | **94%** |
| Distance covered, median error | — | **4.8%** |
| Pass F1 / turnover F1 | — | 0.66 / 0.56 |

Possession and passes have no human labels in SoccerNet; they are scored against the same
analytics run on ground-truth players and ball, so the numbers measure how much upstream errors
distort them. For real event accuracy, label clips on the web app's **Label events** page:
`scripts/evaluate_pipeline.py` then adds `label_*` scores (possession per frame, pass and turnover F1
within ±15 frames) for every labelled clip.

Turnovers: a contested ball used to read as a string of turnovers (4.5 per 30 s clip vs 1.7 in the
hand labels). A change of team now counts only if the new team keeps the ball ≥ 30 frames and
controls it ≥ 4 frames (`EventParams.min_spell` / `min_touch`, tuned on the first 9 labelled clips):
2.0 turnovers per clip, turnover F1 vs labels 0.31 → 0.42, possession per frame 81.5% → 83.7%.
On 7 later-labelled clips of game 4 (not used for tuning) the rule also helps: possession per frame
95.9% → 97.8%, pass F1 0.67 → 0.73, turnover F1 0.20 → 0.33. A labelled turnover matches a predicted
one within ±15 frames of either the losing team's last touch or the winning team's first control.

**Professional labels.** SoccerNet Ball Action Spotting (SN-BAS-2024, gated on Hugging Face; 3 English
Championship games with every touch labelled by team) gives an independent check.
`scripts/prepare_bas_clips.py` cuts 6 × 30 s windows of live play per game (upscaled 720p → 1080p) and
converts the actions into `data/labels_bas/` (a team's touch sets possession, OUT/GOAL ends it, a
PASS/HIGH PASS/CROSS whose next touch is by the same team is a pass; blocks don't change possession).
`scripts/score_labels.py --runs results/bas_v2` scores any run against those labels; none of the 18
clips was used for tuning.

These labels exposed two faults. In Middlesbrough–Preston the detector called Preston's yellow outfield
shirts "goalkeeper" (up to 9 at once), so they were left out of team clustering and every player ended up
in one team; detector keepers more than 35 m from goal, or overlapping a keeper nearer the same goal, are
now players (`roles_teams.demote_goalkeepers`), and a track whose kit is within one spread of a team
centroid is never promoted to keeper. Headers and throw-ins were rarely credited (4 of 13 and 1 of 5)
because control needed the ball in the lower half of a box; a ball higher up now counts when its image
path turns by ≥ 50° there (`EventParams.air_kink_deg`).

| SN-BAS clips (18) | possession / frame | share error | pass F1 | turnover F1 |
|---|---|---|---|---|
| before | 85.6% | 10.8 pts | 0.79 | 0.27 |
| keeper fix | 88.6% | 9.5 pts | 0.78 | 0.29 |
| + headers | 87.5% | — | 0.77 | 0.35 |

On the hand-labelled SoccerNet clips the same changes (runs `test_v8`, `val_v3` vs `test_v7`, `val_v2`)
leave tracking, teams and ball detection unchanged; goalkeeper recall moves 0.90 → 0.89, precision
0.92 → 0.92, referee precision 0.98 → 0.96. Against the hand labels:

| hand labels | possession / frame | pass F1 | turnover F1 |
|---|---|---|---|
| test (9 clips), before → after | 84.5% → 84.5% | 0.63 → 0.64 | 0.49 → 0.49 |
| val (7 clips), before → after | 97.8% → 97.8% | 0.73 → 0.73 | 0.33 → 0.53 |

(The ground-truth-tracking possession in `evaluation.csv` uses the same control rule, so it moves with it
and is not a fair before/after.)

The pipeline now credits 87% of labelled touches to the right team. Most turnovers still missed are
losing touches it doesn't see (a kick with the ball off the ground, a ball not detected) or label timing:
SN-BAS has no "reception" class, so a turnover is labelled at the new team's next action, which can be
seconds after it won the ball.

**Missed passes.** A per-pass diagnostic (every labelled pass: was the passer seen, the receiver, the
ball?) found two fixable faults. Short passes between teammates 4–6 m apart were thrown away as
"one player re-identified", because the ball sits inside both players' control zones and moves < 3 m
between the two control episodes; the check now also uses the passer–receiver distance (an ID swap is
< 2 m). And a pass rolling straight past a third player's feet counted as his touch — often an
opponent, so the pass became two turnovers; a control episode of ≤ 6 frames is now dropped when the ball
keeps a straight, fast path through it (`EventParams.fly_len`, no turn ≥ 35°, ≥ 4 px per frame). Filling
ball gaps (longer interpolation, re-tuned trajectory costs, extrapolating the path into the gap) did not
help: the remaining gaps are mostly a long ball out of shot.

| offline, all labelled clips | possession / frame | pass F1 | turnover F1 |
|---|---|---|---|
| SN-BAS (18), before → after | 87.5% → 89.2% | 0.77 → 0.79 | 0.35 → 0.39 |
| test (9), before → after | 84.5% → 87.7% | 0.64 → 0.71 | 0.49 → 0.50 |
| val (7), before → after | 97.7% → 98.8% | 0.76 → 0.80 | 0.40 → 0.67 |

Full re-runs (`bas_v3`, `val_v4`, `test_v9`) reproduce these numbers exactly; tracking, roles, teams and
ball detection on the test split are unchanged from `test_v8`.

Referees whose kit the detector never saw in training (e.g. the black kits of test game SNMOT-187…200)
are recovered from kit colour: a kit cluster that sits apart from both teams stays out of them, and such
tracks on the pitch, outside the penalty areas, become officials (test referee recall 76% → 97%).

**Officials vs. people around the pitch.** That rule also turned substitutes warming up in bibs, coaching
staff and ball kids on the touchline into "referees" (or put them in a team). SoccerNet does not
annotate them, so referee precision never showed it; `role_*_unannotated_tracks` in the evaluation now
counts referee / player tracks that match no annotated person. `roles_teams.assign_officials` finds the
referee first (well inside the pitch, in neither team's kit) and compares everyone at the touchline with
his kit, relative to the team kits. Where that is decisive (e.g. a light-blue referee kit vs. yellow bibs)
the kit alone picks the linesmen; otherwise a linesman is the one official-looking person on his stretch
of touchline, while substitutes and staff stand in groups. Everyone else there gets role `other`: left
out of teams, possession, player stats and the minimap, drawn with a thin grey box in the video, and kept
from being stitched onto players. Re-assigning roles on the saved tracks of all 74 clips: on the 49
test clips referee recall 0.951 → 0.953 and precision 0.961 → 0.966, with goalkeeper / player recall and
team accuracy unchanged; unannotated referee / player tracks fall from 8 / 35 to 5 / 23 (validation:
unchanged scores). On the 18 BAS clips 19 tracks become `other`; every changed track was checked by eye
(warm-up groups and staff → `other`, missed flag linesmen → referee). Not yet caught: a substitute whose
bib clusters with a team kit, and a manager standing alone in the technical area.

**Minimap.** The video's 2D pitch is an EA FC-style minimap in the bottom-left corner: pitch with a 6 m
run-off strip (linesmen and throw-ins appear off the pitch instead of pinned to the line), team kit
colours, referees in a colour distinct from both teams, the ball in white and the player on the ball
enlarged. The Match page's pitch view shows the same run-off strip.

### Data

Download SoccerNet-Tracking with `uv run python scripts/download_soccernet.py` (`train.zip`, `test.zip`) and extract into
`data/SoccerNet/tracking/{train,test}/SNMOT-*`. Game 4 (`SNMOT-060`…`077`, train folder) is the
validation game: the detector is never trained on it and all tuning happens on it.

### Run on one sequence

```bash
python scripts/run_pipeline.py --seq_dir data/SoccerNet/tracking/train/SNMOT-062 --video
```

Writes `outputs/<seq>/` (`tracks.csv`, `ball.csv`, `possession.csv`, `events.csv`,
`player_stats.csv`, `team_metrics.csv`, `calibration.json`, `summary.json`), the legacy
`outputs/<seq>_phase*.csv` files used by the dashboard and, with `--video`, the broadcast video.
Calibration is automatic; `--homography` accepts an optional hand-picked first-frame homography.

### Detector

```bash
python scripts/prepare_yolo_dataset.py --src data/SoccerNet/tracking/train --out data/yolo_soccernet
python scripts/train_detector.py --model models/detection/yolo26s.pt --imgsz 1280 --epochs 4
```

Best weights go to `models/detection/fv_yolo26s_1280.pt` (classes: player, goalkeeper, referee,
ball). Validation mAP peaks around epoch 3; later epochs overfit.

### Player re-identification

Kit colour separates teams but not teammates, so a small appearance model tells individual players
apart (`src/tracking/reid.py`). It reuses the detector's backbone and is trained on ground-truth
crops with negatives from the same clip (mostly teammates in the same kit). BoT-SORT uses it while
tracking, and stitching uses it to rejoin a player after up to 30 s off screen.

```bash
python scripts/build_reid_dataset.py --split train --out data/cache/reid/train.npz
python scripts/build_reid_dataset.py --split val   --out data/cache/reid/val.npz
python scripts/train_reid.py --steps 4000          # ~10 min on Apple silicon
```

Weights go to `models/tracking/reid_yolo26s.pt`; without them the pipeline falls back to kit colour.
On game 4 crops it ranks the right player first 93% of the time (66% before training).

### Evaluate and tune

```bash
# cache detections once (detection is ~95% of the compute)
python scripts/cache_detections.py --model models/detection/fv_yolo26s_1280.pt --tag ft1280 \
    --seqs "data/SoccerNet/tracking/test/SNMOT-*" --device mps
# full run + scores for many clips
python scripts/run_suite.py --seqs "data/SoccerNet/tracking/test/SNMOT-*" --out results/test --workers 3
# rerun game 4 with config overrides (reuses cached detections and calibration, ~4 min)
python scripts/tune_val.py --out runs/tune/my_try --set tracker.match_thresh=0.9 events.max_hold=50
# calibration stress test with overlays
python scripts/check_calibration.py --out runs/calib_check data/SoccerNet/tracking/test/SNMOT-116
# lint + unit tests (also run by GitHub Actions on every push)
uv run ruff check .
uv run pytest
```

`--set` takes dotted keys into `PipelineConfig` (`src/pipeline/run.py`). Tune on game 4 only and
score the test split once at the end.

---

## Setup

Requires macOS (Apple silicon, uses the GPU through PyTorch MPS), Linux or Windows, and
[uv](https://docs.astral.sh/uv/). Dependencies are declared in `pyproject.toml` and pinned in
`uv.lock`, so everyone gets the same versions.

```bash
git clone https://github.com/esadimo/FootVision-AI.git
cd FootVision-AI
uv sync                 # creates .venv with Python 3.12 and the exact locked versions
uv run pytest           # check the install
```

On an NVIDIA machine, replace PyTorch with its CUDA build afterwards (the `uv pip install` command for
your CUDA version is on [pytorch.org](https://pytorch.org/get-started/locally/)) and pass
`--device cuda` to the scripts. SoccerNet data needs the SoccerNet NDA:
`uv run python scripts/download_soccernet.py` (see [Data](#data)).

---

## Project Structure

```
FootVision-AI/
├── app.py, ui/            # Streamlit web app (pages + the event-labelling component)
├── src/                   # the pipeline (import package `src`)
│   ├── data/              #   SoccerNet sequence loader
│   ├── pipeline/          #   detect + track, roles and teams, end-to-end run
│   ├── calibration/       #   PTZ camera model, pitch lines, self-repair
│   ├── tracking/          #   re-ID, stitching, ball trajectory
│   ├── teams/             #   kit-colour team clustering, track splitting
│   ├── analytics/         #   possession, passes, turnovers, player and team stats
│   ├── evaluation/        #   ground-truth metrics and hand-label scoring
│   └── visualization/     #   drawing for the annotated video
├── scripts/               # command-line tools: run, evaluate, tune, train, render video
├── tests/                 # unit tests (pytest)
├── data/labels/           # hand-labelled events (committed); other data/ is not committed
├── models/                # trained weights (not committed)
├── results/               # pipeline runs: results/<run>/<clip>/ (not committed)
├── outputs/               # demo video and GIF shown above
├── runs/                  # training, tuning and job logs (not committed)
├── pyproject.toml, uv.lock
└── .github/workflows/     # CI: ruff + pytest on every push
```

---

## Development Philosophy

For every component, answer:

1. What is the input?
2. What is the output?
3. What assumptions does it make?
4. What are its likely failure cases?
5. How will I measure its quality?

Build one understandable component at a time, verify its output, then connect it to the next.

---

## Milestone Roadmap

| # | Milestone | Status | Output Deliverable |
|---|---|---|---|
| 0 | Project specification | ✅ | [SPEC.md](SPEC.md) |
| 1 | Development environment & structure | ✅ | Core repo, config schema, modules |
| 2 | Video fundamentals | ✅ | Metadata inspection, frame extraction, `SNMOT-062_annotated.mp4` |
| 3 | Manual bounding-box exercise | ✅ | Coordinate math, `outputs/phase3_manual_bbox.jpg` |
| 4 | Pretrained person detector | ✅ | YOLOv8n inference, multi-threshold study |
| 5 | Detection evaluation | ✅ | MOT IoU matching: 82.9% Precision, 82.3% Recall |
| 6 | Short-video detection | ✅ | Full sequence: 13,183 detections @ 9.4 FPS, CSV |
| 7 | Player tracking | ✅ | ByteTrack IDs, trajectory trails, CSV, 7.9 FPS |
| 8 | Team classification | ✅ | CIE-LAB K-Means + outlier rejection (Ref/GK), temporal voting |
| 9 | Pitch calibration & 2D minimap | ✅ | Homography projection, EA FC-style minimap with run-off area, pitch coords CSV |
| 10 | Ball detection & tracking | ✅ | Dedicated ball pipeline & missing state tracking |
| 11 | Possession estimation | ✅ | Ball-to-player proximity & team possession timeline |
| 12 | Pass detection | ✅ | Completed passes, turnovers, pass network arrows |
| 13 | Player & team statistics | ✅ | Visible distance, team width/depth, heatmaps |
| 14 | Interactive Dashboard | ✅ | Streamlit match dashboard |
| 15 | Accuracy overhaul | ✅ | Ground-truth evaluation, fine-tuned detector, PTZ calibration, tuned tracking — see [Accurate pipeline (v2)](#accurate-pipeline-v2) |

---

## Web app

Double-click **`FootVision.command`** in Finder: the app opens in your browser (close the Terminal window
that appears to stop it). Or run `.venv/bin/streamlit run app.py`.

| Page | What you can do |
|---|---|
| **Match** | Watch the annotated video, scrub player and ball positions on a 2D pitch, see possession per second, passes, turnovers and player statistics for any analysed clip |
| **Analyse a clip** | Pick a SoccerNet clip or upload your own video, run the whole pipeline with one button, follow live progress; optionally render the video and score against ground truth |
| **Accuracy** | Scores against SoccerNet ground truth in plain language; compare two runs side by side; sort clips to find the weakest |
| **Calibration** | Scrub through a clip with the projected pitch drawn on each frame, per-frame calibration confidence and zoom |
| **Label events** | Watch a clip and mark possession (keys 1 / 2 / 0) and completed passes (P); labels go to `data/labels/<clip>.json` and every analysed run of that clip is scored against them |

Analyses run in the background (`runs/ui_jobs/`), so they keep going if you switch pages or close the tab.
Results go to `results/ui/` by default.
