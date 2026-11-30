"""Tests for the actions table, on short hand-made sequences of events."""

import duckdb
import pytest

from football_ai.features import SCHEMA_PATH, build_actions


@pytest.fixture
def con():
    """An empty in-memory database with the project schema and one match."""
    con = duckdb.connect()
    con.execute(SCHEMA_PATH.read_text())
    con.execute("INSERT INTO matches (match_id, competition) VALUES (1, 'Test League')")
    yield con
    con.close()


def add_event(con, index, type_, team="Home", period=1, x=60.0, y=40.0, **extra):
    """Insert one event of match 1; event_index gives the order."""
    values = {
        "match_id": 1, "event_id": f"e{period}_{index}", "event_index": index,
        "period": period, "type": type_, "team": team, "x": x, "y": y, **extra,
    }
    columns = ", ".join(values)
    placeholders = ", ".join("?" for _ in values)
    con.execute(f"INSERT INTO events ({columns}) VALUES ({placeholders})", list(values.values()))


def labels(con):
    """The (type, scores, concedes) of every action, in match order."""
    return con.execute("SELECT type, scores, concedes FROM actions ORDER BY n").fetchall()


def test_only_on_ball_actions_are_kept_and_renamed(con):
    for i, type_ in enumerate(["Pass", "Ball Receipt*", "Carry", "Pressure", "Dribble",
                               "Interception", "Clearance", "Foul Committed", "Miscontrol",
                               "Duel", "Goal Keeper", "Ball Recovery"]):
        add_event(con, i, type_)

    # Receipts, pressures and recoveries aren't SPADL actions, and duels and
    # keeper events can't be told apart in our table
    assert build_actions(con) == 7
    assert [t for t, _, _ in labels(con)] == [
        "pass", "carry", "dribble", "interception", "clearance", "foul", "bad_touch"
    ]


def test_the_action_and_the_nine_after_it_get_the_goal(con):
    # 11 passes, then a goal: passes 2 to 11 are within 10 actions of it
    for i in range(11):
        add_event(con, i, "Pass")
    add_event(con, 11, "Shot", shot_outcome="Goal", shot_type="Open Play")
    build_actions(con)

    scores = [s for _, s, _ in labels(con)]
    assert scores == [False, False] + [True] * 10


def test_the_other_team_concedes(con):
    add_event(con, 0, "Pass", team="Away")
    add_event(con, 1, "Shot", team="Home", shot_outcome="Goal", shot_type="Open Play")
    build_actions(con)

    assert labels(con) == [("pass", False, True), ("shot", True, False)]


def test_a_goal_after_half_time_counts_for_nothing_before_it(con):
    add_event(con, 0, "Pass", period=1)
    add_event(con, 0, "Shot", period=2, shot_outcome="Goal", shot_type="Open Play")
    build_actions(con)

    assert labels(con) == [("pass", False, False), ("shot", True, False)]


def test_penalties_are_neither_actions_nor_goals(con):
    add_event(con, 0, "Pass")
    add_event(con, 1, "Shot", shot_outcome="Goal", shot_type="Penalty")

    assert build_actions(con) == 1
    assert labels(con) == [("pass", False, False)]


def test_success_and_end_of_each_action(con):
    add_event(con, 0, "Pass", pass_end_x=80.0, pass_end_y=30.0)
    add_event(con, 1, "Pass", pass_outcome="Incomplete", pass_end_x=90.0, pass_end_y=30.0)
    add_event(con, 2, "Carry", carry_end_x=70.0, carry_end_y=45.0)
    add_event(con, 3, "Dribble", dribble_outcome="Incomplete")
    add_event(con, 4, "Clearance")
    build_actions(con)

    rows = con.execute("SELECT type, success, end_x, end_y FROM actions ORDER BY n").fetchall()
    assert rows == [
        ("pass", True, 80.0, 30.0),
        ("pass", False, 90.0, 30.0),
        ("carry", True, 70.0, 45.0),
        ("dribble", False, 60.0, 40.0),     # a dribble ends where it starts
        ("clearance", None, 60.0, 40.0),    # no outcome in our table
    ]