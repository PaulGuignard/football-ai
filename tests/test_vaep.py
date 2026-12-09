"""Tests for the VAEP game states and action values, on short made-up sequences."""

import numpy as np
import pandas as pd
import pytest

from football_ai.vaep import action_values, game_state_features, train_vaep


def sequence(*rows):
    """Actions of match 1, half 1, from (team, type, x, y, end_x, end_y, success, is_goal)."""
    frame = pd.DataFrame(rows, columns=["team", "type", "x", "y", "end_x", "end_y",
                                        "success", "is_goal"])
    frame["match_id"], frame["period"] = 1, 1
    frame["n"] = range(1, len(frame) + 1)
    frame["minute"], frame["second"] = 0, frame["n"] * 2
    return frame


def test_the_other_teams_actions_are_turned_round():
    actions = sequence(
        ("Home", "pass", 30.0, 20.0, 50.0, 20.0, True, False),
        ("Away", "interception", 70.0, 60.0, 70.0, 60.0, True, False),
    )
    features = game_state_features(actions)

    # Seen by Away, Home's pass from (30, 20) to (50, 20) went from (90, 60) to (70, 60)
    assert features.loc[1, "x_1"] == 90.0 and features.loc[1, "y_1"] == 60.0
    assert features.loc[1, "end_x_1"] == 70.0
    assert features.loc[1, "same_team_1"] == 0.0


def test_the_first_action_of_a_half_has_nothing_before_it():
    features = game_state_features(sequence(("Home", "pass", 60.0, 40.0, 70.0, 40.0, True, False)))

    assert np.isnan(features.loc[0, "x_1"]) and np.isnan(features.loc[0, "same_team_1"])


def test_the_score_is_seen_from_each_team():
    actions = sequence(
        ("Home", "shot", 110.0, 40.0, 120.0, 40.0, True, True),
        ("Away", "pass", 60.0, 40.0, 70.0, 40.0, True, False),
        ("Home", "pass", 60.0, 40.0, 70.0, 40.0, True, False),
    )
    features = game_state_features(actions)

    assert features["goal_difference"].tolist() == [0, -1, 1]


def test_value_is_the_change_in_both_chances():
    actions = sequence(
        ("Home", "pass", 50.0, 40.0, 80.0, 40.0, True, False),
        ("Home", "pass", 80.0, 40.0, 105.0, 40.0, True, False),
    )
    probabilities = pd.DataFrame({"p_scores": [0.02, 0.10], "p_concedes": [0.01, 0.005]})
    values = action_values(actions, probabilities)

    # The second pass raised scoring by 0.08 and lowered conceding by 0.005
    assert values.loc[1, "offensive_value"] == pytest.approx(0.08)
    assert values.loc[1, "defensive_value"] == pytest.approx(0.005)
    assert values.loc[1, "vaep_value"] == pytest.approx(0.085)
    # Nothing before the first action, so it is compared with zero
    assert values.loc[0, "vaep_value"] == pytest.approx(0.02 - 0.01)


def test_after_a_change_of_team_the_chances_swap_sides():
    actions = sequence(
        ("Home", "shot", 105.0, 40.0, 120.0, 40.0, False, False),
        ("Away", "keeper_save", 2.0, 40.0, 2.0, 40.0, True, False),
    )
    # After the shot Home still had a 30% chance to score, so Away a 30% chance to concede
    probabilities = pd.DataFrame({"p_scores": [0.30, 0.01], "p_concedes": [0.0, 0.02]})
    values = action_values(actions, probabilities)

    # The save brought Away's danger from 0.30 down to 0.02
    assert values.loc[1, "defensive_value"] == pytest.approx(0.28)


def test_after_a_goal_the_next_action_starts_from_zero():
    actions = sequence(
        ("Home", "shot", 110.0, 40.0, 120.0, 40.0, True, True),
        ("Away", "pass", 60.0, 40.0, 65.0, 40.0, True, False),
    )
    probabilities = pd.DataFrame({"p_scores": [0.95, 0.01], "p_concedes": [0.0, 0.01]})
    values = action_values(actions, probabilities)

    assert values.loc[1, "vaep_value"] == pytest.approx(0.0)


def test_the_models_learn_that_moving_closer_to_goal_helps():
    rng = np.random.default_rng(0)
    n = 3000
    start = rng.uniform(0, 120, n)
    end = np.clip(start + rng.uniform(-20, 30, n), 0, 120)
    actions = pd.DataFrame({
        "match_id": np.arange(n) // 100, "period": 1, "n": np.arange(n), "minute": 0,
        "second": np.arange(n) % 60, "team": "Home", "type": "pass", "x": start, "y": 40.0,
        "end_x": end, "end_y": 40.0, "success": True, "is_goal": False,
        # Passes that end near goal are often followed by a goal
        "scores": rng.random(n) < 0.2 * (end / 120) ** 4,
        "concedes": rng.random(n) < 0.01,
    })
    model = train_vaep(actions, game_state_features(actions))

    # The same pass twice, once ending 10 yards from goal and once 90 yards away
    two = game_state_features(actions).iloc[[0, 0]].copy()
    two["end_x"], two["end_to_goal"] = [110.0, 30.0], [10.0, 90.0]
    p = model.probabilities(two)["p_scores"]
    assert p.iloc[0] > p.iloc[1]