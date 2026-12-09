"""Expected threat (xT), Karun Singh's zone-based value of moving the ball.

The pitch is cut into a grid of zones. With the ball in a zone, a team either
shoots or moves the ball on. xT(zone) is the chance it ends up scoring:

    xT(z) = shoot(z) * goal(z) + move(z) * sum over z' of T(z -> z') * xT(z')

shoot(z) and move(z) are how often a team in z shoots or moves the ball,
goal(z) is how often a shot from z goes in, and T(z -> z') is how often a
move from z reaches z'. xT appears on both sides, so it is computed by
starting from zero and applying the formula again until it stops changing.

A successful pass or carry is then worth xT(where it ends) - xT(where it
starts). Everything is counted from the actions table, where every action is
seen from its own team, attacking towards x = 120.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Singh's grid: 16 zones along the pitch, 12 across, each 7.5 x 6.7 yards
LENGTH, WIDTH = 16, 12
PITCH_X, PITCH_Y = 120.0, 80.0
# Moves are passes and carries, as in Singh's model. A dribble past an
# opponent starts and ends in the same spot, so it can't move the ball
MOVES = ("pass", "carry")


@dataclass
class ExpectedThreat:
    """The fitted grid: xT, and the probabilities it was built from (WIDTH x LENGTH)."""

    xt: np.ndarray
    shoot: np.ndarray
    move: np.ndarray
    goal: np.ndarray
    iterations: int

    def at(self, x: pd.Series, y: pd.Series) -> np.ndarray:
        """xT of the zones these points fall in."""
        rows, cols = zone(x, y)
        return self.xt[rows, cols]

    def rate(self, actions: pd.DataFrame) -> pd.Series:
        """The value of each action: xT gained by successful moves, NaN for the rest.

        Failed passes and every other type of action get no value: xT only
        knows where the ball goes, not what losing it costs.
        """
        gained = self.at(actions["end_x"], actions["end_y"]) - self.at(actions["x"], actions["y"])
        rated = actions["type"].isin(MOVES) & actions["success"].eq(True)
        return pd.Series(np.where(rated, gained, np.nan), index=actions.index, name="xt_value")


def zone(x: pd.Series, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Row (across) and column (along) of the zone each point falls in."""
    cols = np.clip((np.asarray(x, dtype=float) / PITCH_X * LENGTH).astype(int), 0, LENGTH - 1)
    rows = np.clip((np.asarray(y, dtype=float) / PITCH_Y * WIDTH).astype(int), 0, WIDTH - 1)
    return rows, cols


def counts_by_zone(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """How many points fall in each zone, as a WIDTH x LENGTH grid."""
    grid = np.zeros((WIDTH, LENGTH))
    np.add.at(grid, (rows, cols), 1)
    return grid


def fit_expected_threat(
    actions: pd.DataFrame, tolerance: float = 1e-6, max_iterations: int = 200
) -> ExpectedThreat:
    """Count shots, goals and moves zone by zone, then solve for xT.

    Failed moves count as moves (the team tried to move the ball on) but lead
    nowhere, which is what makes zones where the ball is often lost worth less.
    """
    shots = actions[actions["type"] == "shot"]
    moves = actions[actions["type"].isin(MOVES)]
    done = moves[moves["success"].eq(True)]

    n_shots = counts_by_zone(*zone(shots["x"], shots["y"]))
    n_goals = counts_by_zone(*zone(shots.loc[shots["is_goal"], "x"], shots.loc[shots["is_goal"], "y"]))
    n_moves = counts_by_zone(*zone(moves["x"], moves["y"]))
    total = n_shots + n_moves

    # Zones with no action at all keep every probability at zero
    with np.errstate(divide="ignore", invalid="ignore"):
        shoot = np.where(total > 0, n_shots / total, 0.0)
        move = np.where(total > 0, n_moves / total, 0.0)
        goal = np.where(n_shots > 0, n_goals / n_shots, 0.0)

    # T[z, z']: share of the moves started in z (failed ones included) that
    # reached z'. Zones are numbered row * LENGTH + col
    start_rows, start_cols = zone(done["x"], done["y"])
    end_rows, end_cols = zone(done["end_x"], done["end_y"])
    transitions = np.zeros((WIDTH * LENGTH, WIDTH * LENGTH))
    np.add.at(transitions, (start_rows * LENGTH + start_cols, end_rows * LENGTH + end_cols), 1)
    started = n_moves.reshape(-1, 1)
    transitions = np.divide(transitions, started, out=np.zeros_like(transitions), where=started > 0)

    xt = np.zeros((WIDTH, LENGTH))
    for iteration in range(1, max_iterations + 1):
        reached = (transitions @ xt.reshape(-1)).reshape(WIDTH, LENGTH)
        updated = shoot * goal + move * reached
        change = np.abs(updated - xt).max()
        xt = updated
        if change < tolerance:
            break
    return ExpectedThreat(xt=xt, shoot=shoot, move=move, goal=goal, iterations=iteration)