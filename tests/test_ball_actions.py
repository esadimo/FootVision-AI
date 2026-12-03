from src.data.ball_actions import Action, select_windows, window_marks


def test_window_marks_convert_professional_actions():
    acts = [Action(90, "PASS", "1"),             # before the window: team 1 has the ball at start
            Action(110, "PASS", "1"),            # completed (next touch team 1)
            Action(130, "DRIVE", "1"),
            Action(150, "PASS", "1"),            # intercepted (next touch team 2) → not a pass
            Action(160, "BALL PLAYER BLOCK", "2"),  # deflection: no possession change
            Action(170, "DRIVE", "2"),
            Action(190, "HIGH PASS", "2"),       # goes out → not a pass
            Action(200, "OUT", "2"),
            Action(240, "THROW IN", "1")]
    m = window_marks(acts, start=100, length=200)
    assert m == [{"frame": 1, "key": "1"}, {"frame": 11, "key": "P"},
                 {"frame": 71, "key": "2"}, {"frame": 101, "key": "0"}, {"frame": 141, "key": "1"}]


def test_select_windows_skips_stoppages():
    acts = [Action(f, "PASS", "1") for f in range(0, 1000, 40)] + \
           [Action(f, "PASS", "1") for f in range(2000, 3000, 40)]
    starts = select_windows(acts, 3000, length=500, max_gap=100, lead=10, count=2)
    assert len(starts) == 2
    for s in starts:                                    # never spans the 1000→2000 gap
        assert s + 500 <= 1000 or s >= 2000 - 10
