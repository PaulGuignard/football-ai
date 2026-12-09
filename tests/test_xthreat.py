"""Tests for expected threat, on tiny made-up games where xT can be worked out by hand."""

import numpy as np
import pandas as pd
import pytest

from football_ai.xthreat import fit_expected_threat, zone

# Two zones far apart: A deep in our own half, B in front of the opponent's goal
A = (10.0, 10.0)
B = (115.0, 40.0)


def actions(*rows):
    """A DataFrame of actions from (type, start, end, success, is_goal) tuples."""
    return pd.DataFrame([
        {"type": t, "x": s[0], "y": s[1], "end_x": e[0], "end_y": e[1],
         "success": ok, "is_goal": goal}
        for t, s, e, ok, goal in rows
    ])


def passes(n, start, end, success=True):
    return [("pass", start, end, success, False)] * n


def shots(n, goals, spot):
    return [("shot", spot, spot, i < goals, i < goals) for i in range(n)]


def test_zones_cover_the_pitch_and_its_edges():
    rows, cols = zone(pd.Series([0.0, 120.0, 59.9]), pd.Series([0.0, 80.0, 40.0]))

    assert rows.tolist() == [0, 11, 6]
    assert cols.tolist() == [0, 15, 7]


def test_a_zone_where_teams_only_shoot_is_worth_its_goal_rate():
    model = fit_expected_threat(actions(*shots(10, 3, B)))

    assert model.at([B[0]], [B[1]])[0] == pytest.approx(0.3)


def test_a_zone_is_worth_what_its_moves_lead_to():
    # From A the ball always reaches B, and from B half the shots go in
    model = fit_expected_threat(actions(*passes(10, A, B), *shots(10, 5, B)))

    assert model.at([A[0]], [A[1]])[0] == pytest.approx(0.5)


def test_moves_that_fail_lead_nowhere():
    # Half the passes from A are lost, so A is worth half as much
    model = fit_expected_threat(
        actions(*passes(10, A, B), *passes(10, A, B, success=False), *shots(10, 5, B))
    )

    assert model.at([A[0]], [A[1]])[0] == pytest.approx(0.25)


def test_only_successful_moves_get_a_value():
    model = fit_expected_threat(actions(*passes(10, A, B), *shots(10, 5, B)))
    rated = model.rate(actions(
        ("pass", A, B, True, False),
        ("pass", A, B, False, False),
        ("carry", B, A, True, False),
        ("shot", B, B, True, True),
        ("clearance", A, A, None, False),
    ))

    assert rated[0] == pytest.approx(0.0)          # A and B are both worth 0.5 here
    assert np.isnan(rated[1]) and np.isnan(rated[3]) and np.isnan(rated[4])
    assert rated[2] == pytest.approx(0.0)


def test_moving_the_ball_towards_goal_gains_threat():
    # A only gets there half the time, so going from A to B gains xT
    model = fit_expected_threat(
        actions(*passes(10, A, B), *passes(10, A, B, success=False), *shots(10, 5, B))
    )
    gained = model.rate(actions(("pass", A, B, True, False)))[0]

    assert gained == pytest.approx(0.5 - 0.25)


def test_the_computation_settles():
    model = fit_expected_threat(actions(*passes(10, A, B), *shots(10, 5, B)))

    assert model.iterations < 200