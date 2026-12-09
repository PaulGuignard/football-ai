"""Train the action value models (VAEP) and check them on the test matches.

Two gradient boosting models with scikit-learn's default settings, one for
the chance to score within 10 actions and one for the chance to concede.
Both are scored on the 304 test matches against the average rate, and the
scoring one against expected threat, which only knows where the ball is.
Then a few checks that the values make football sense.

Usage:
    uv run python scripts/18_train_vaep.py
Output:
    score tables and checks in the terminal, one run in MLflow
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from football_ai.tracking import log_vaep_run, use_experiment
from football_ai.vaep import (
    action_values,
    evaluate_labels,
    game_state_features,
    train_vaep,
)
from football_ai.xg import split_by_match
from football_ai.xthreat import fit_expected_threat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "football.duckdb"
VALUED = ["pass", "carry", "dribble"]


def main() -> None:
    """Train both models, score them and print the football checks."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        actions = con.sql("SELECT * FROM actions ORDER BY match_id, n").df()
    features = game_state_features(actions)
    train_set, test_set = split_by_match(actions)

    model = train_vaep(train_set, features.loc[train_set.index])
    probabilities = model.probabilities(features.loc[test_set.index])
    scores = evaluate_labels(test_set, probabilities)

    # The numbers to beat: always the training average, and xT for scoring
    references = {
        f"{label}_baseline_log_loss": log_loss(
            test_set[label], np.full(len(test_set), train_set[label].mean())
        )
        for label in ("scores", "concedes")
    }
    xt = fit_expected_threat(train_set)
    references["xt_auc"] = roc_auc_score(test_set["scores"], xt.at(test_set["x"], test_set["y"]))

    print(f"Test set: {len(test_set):,} actions from {test_set['match_id'].nunique()} matches")
    print(scores.round(5).to_string())
    print(pd.Series(references).round(5).to_string())
    print(f"Trees kept by early stopping: {model.scores.n_iter_} (scores), "
          f"{model.concedes.n_iter_} (concedes)")

    use_experiment("action-values")
    log_vaep_run("vaep, default settings", model, {"settings": "default"}, scores, references,
                 {"train_actions": len(train_set), "test_actions": len(test_set),
                  "train_matches": train_set["match_id"].nunique(),
                  "test_matches": test_set["match_id"].nunique()})

    rated = test_set.join(action_values(test_set, probabilities))
    print("\nMean value per type of action:")
    print(rated.groupby("type")[["offensive_value", "defensive_value", "vaep_value"]]
          .mean().round(4).to_string())
    print("\nSuccessful or not:")
    print(rated[rated["type"].isin(VALUED + ["shot"])]
          .groupby(["type", "success"])["vaep_value"].agg(["count", "mean"]).round(4).to_string())

    # Ranked on offensive value only. The defensive part of a pass mostly
    # rewards keepers for kicking the ball away from their own goal.
    by_player = rated[rated["type"].isin(VALUED)].groupby(["player", "team"])
    print("\nMost danger created by passes, carries and dribbles in the test matches:")
    print(by_player["offensive_value"].sum().sort_values(ascending=False).head(15).round(2)
          .to_string())
    print("\nMost defensive value from the same actions, for comparison:")
    print(by_player["defensive_value"].sum().sort_values(ascending=False).head(5).round(2)
          .to_string())


if __name__ == "__main__":
    main()