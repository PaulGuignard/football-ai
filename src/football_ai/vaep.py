"""Action values in the VAEP way: how much each action changes the chances to
score and to concede.

Two models look at the game state, which is the action itself and the two
before it, and give

    P(score)   the chance the team of the action scores within 10 actions
    P(concede) the chance it concedes within 10 actions

An action's value is how much it raises the first and lowers the second,
compared with the game state just before it. Method from Decroos et al.,
"Actions Speak Louder than Goals" (KDD 2019).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ACTION_TYPES = ["pass", "carry", "dribble", "shot", "tackle", "interception", "clearance",
                "keeper_save", "keeper_claim", "keeper_punch", "foul", "bad_touch"]
# The action itself, then the one before, then the one before that
PREVIOUS = 2
LABELS = ["scores", "concedes"]
GOAL = (120.0, 40.0)


def _describe(actions: pd.DataFrame, flip: pd.Series, suffix: str) -> dict[str, pd.Series]:
    """Where an action starts and ends, how far and in which direction it goes.

    Every action is stored from the point of view of its own team. When it
    belongs to the other team (flip), it is turned round so that all the
    actions of a game state are seen by the same team, attacking towards
    x = 120.
    """
    x = actions["x"].where(~flip, 120 - actions["x"])
    y = actions["y"].where(~flip, 80 - actions["y"])
    end_x = actions["end_x"].where(~flip, 120 - actions["end_x"])
    end_y = actions["end_y"].where(~flip, 80 - actions["end_y"])
    return {
        f"type{suffix}": pd.Categorical(actions["type"], categories=ACTION_TYPES),
        f"success{suffix}": actions["success"].astype("float64"),
        f"x{suffix}": x,
        f"y{suffix}": y,
        f"end_x{suffix}": end_x,
        f"end_y{suffix}": end_y,
        f"dx{suffix}": end_x - x,
        f"dy{suffix}": end_y - y,
        f"start_to_goal{suffix}": np.hypot(GOAL[0] - x, GOAL[1] - y),
        f"end_to_goal{suffix}": np.hypot(GOAL[0] - end_x, GOAL[1] - end_y),
    }


def game_state_features(actions: pd.DataFrame) -> pd.DataFrame:
    """One row per action: the action, the 2 before it, the score and the clock.

    actions must be sorted by match and n. An earlier action from the other
    half of the match doesn't count: its columns are left empty (NaN), which
    the trees handle on their own.
    """
    halves = actions.groupby(["match_id", "period"], sort=False)
    clock = actions["minute"] * 60 + actions["second"]
    columns = _describe(actions, pd.Series(False, index=actions.index), "")

    for k in range(1, PREVIOUS + 1):
        before = halves[["team", "type", "success", "x", "y", "end_x", "end_y"]].shift(k)
        before_clock = halves["minute"].shift(k) * 60 + halves["second"].shift(k)
        same_team = before["team"] == actions["team"]
        # Don't flip what isn't there
        flip = ~same_team & before["team"].notna()
        columns.update(_describe(before, flip, f"_{k}"))
        columns[f"same_team_{k}"] = same_team.astype("float64").where(before["team"].notna())
        columns[f"seconds_since_{k}"] = clock - before_clock

    # The score before the action, from the point of view of its team
    goals = actions["is_goal"].astype(int)
    team_goals = actions.assign(g=goals).groupby(["match_id", "team"])["g"].cumsum() - goals
    match_goals = actions.assign(g=goals).groupby("match_id")["g"].cumsum() - goals
    columns["goals_for"] = team_goals
    columns["goals_against"] = match_goals - team_goals
    columns["goal_difference"] = 2 * team_goals - match_goals
    columns["minute"] = actions["minute"]
    return pd.DataFrame(columns, index=actions.index)


def build_model(seed: int = 42, **settings) -> HistGradientBoostingClassifier:
    """Gradient boosting that reads the action types as categories."""
    return HistGradientBoostingClassifier(
        categorical_features="from_dtype", random_state=seed, **settings
    )


@dataclass
class VAEP:
    """The two fitted models, one per label."""

    scores: HistGradientBoostingClassifier
    concedes: HistGradientBoostingClassifier

    def probabilities(self, features: pd.DataFrame) -> pd.DataFrame:
        """P(score) and P(concede) for each game state."""
        return pd.DataFrame({
            "p_scores": self.scores.predict_proba(features)[:, 1],
            "p_concedes": self.concedes.predict_proba(features)[:, 1],
        }, index=features.index)


def train_vaep(actions: pd.DataFrame, features: pd.DataFrame, seed: int = 42, **settings) -> VAEP:
    """Fit one model for scoring and one for conceding, on the same game states."""
    fitted = {
        label: build_model(seed, **settings).fit(features, actions[label].astype(int))
        for label in LABELS
    }
    return VAEP(**fitted)


def action_values(actions: pd.DataFrame, probabilities: pd.DataFrame) -> pd.DataFrame:
    """The value of each action: what it adds to scoring, minus what it adds to conceding.

    Each action is compared with the game state just before it, seen from the
    same team: if the previous action was the other team's, its chance to
    score is our chance to concede and the other way round. After a goal, at
    kick-off, and at the start of each half, the state before counts as zero.
    """
    halves = actions.groupby(["match_id", "period"], sort=False)
    before = probabilities.groupby([actions["match_id"], actions["period"]], sort=False).shift(1)
    same_team = halves["team"].shift(1) == actions["team"]
    prev_scores = before["p_scores"].where(same_team, before["p_concedes"])
    prev_concedes = before["p_concedes"].where(same_team, before["p_scores"])

    after_goal = halves["is_goal"].shift(1).eq(True)
    prev_scores = prev_scores.where(~after_goal, 0.0).fillna(0.0)
    prev_concedes = prev_concedes.where(~after_goal, 0.0).fillna(0.0)

    offensive = probabilities["p_scores"] - prev_scores
    defensive = -(probabilities["p_concedes"] - prev_concedes)
    return pd.DataFrame({
        "offensive_value": offensive,
        "defensive_value": defensive,
        "vaep_value": offensive + defensive,
    }, index=actions.index)


def evaluate_labels(actions: pd.DataFrame, probabilities: pd.DataFrame) -> pd.DataFrame:
    """Log loss, Brier score and AUC of each model on these actions."""
    rows = {}
    for label in LABELS:
        truth, predicted = actions[label].astype(int), probabilities[f"p_{label}"]
        rows[label] = {
            "log_loss": log_loss(truth, predicted, labels=[0, 1]),
            "brier": brier_score_loss(truth, predicted),
            "auc": roc_auc_score(truth, predicted),
            "rate": truth.mean(),
            "predicted_rate": predicted.mean(),
        }
    return pd.DataFrame(rows).T