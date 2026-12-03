"""
src.calibration — camera calibration (image ↔ pitch).

pitch_model  : pitch template (lines and landmarks in metres).
line_tracker : pitch-line detection and line-based homography refinement.
camera_model : PTZ camera model, automatic calibration, self-check and repair.
homography   : load / project with saved homographies (used by the video renderer).
"""
