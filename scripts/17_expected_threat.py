"""Fit expected threat (xT) on the training matches and draw its grid.

xT is the reference the action value models will be compared with. It is
fitted on the same training matches as everything else, so the test matches
stay unseen. The players list at the end is only a sanity check: the names at
the top should be players known for moving the ball forward.

Usage:
    uv run python scripts/17_expected_threat.py
Output:
    a summary in the terminal, docs/figures/xt_grid.png
"""

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from mplsoccer import Pitch

from football_ai.xg import split_by_match
from football_ai.xthreat import LENGTH, WIDTH, fit_expected_threat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "football.duckdb"
FIGURE_PATH = PROJECT_ROOT / "docs" / "figures" / "xt_grid.png"

GREENS = LinearSegmentedColormap.from_list("greens", ["#eef5ec", "#9fcb98", "#3f8f4a", "#16401f"])


def draw_grid(xt: np.ndarray, path: Path) -> None:
    """The xT of every zone on a full pitch, attacking left to right."""
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#fcfcfb", line_color="#8a8a86",
                  linewidth=1, line_zorder=2)
    fig, ax = pitch.draw(figsize=(12, 8.5))
    fig.set_facecolor("#fcfcfb")
    # bin_statistic only gives the grid layout here, the values are xT's
    grid = pitch.bin_statistic([60], [40], statistic="count", bins=(LENGTH, WIDTH))
    grid["statistic"] = xt
    # A square-root scale, or every zone but the few in front of goal looks the same
    norm = plt.matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=xt.max())
    pitch.heatmap(grid, ax=ax, cmap=GREENS, norm=norm, edgecolor="#fcfcfb", linewidth=1)
    # Each zone keeps its number, in white where the green gets dark
    for value, cx, cy in zip(xt.ravel(), grid["cx"].ravel(), grid["cy"].ravel(), strict=True):
        ax.text(cx, cy, f"{value:.3f}", ha="center", va="center", fontsize=7,
                color="#fcfcfb" if norm(value) > 0.6 else "#1f1f1d", zorder=3)
    ax.set_title("Expected threat: the chance of scoring with the ball in each zone",
                 fontsize=14, color="#1f1f1d", pad=8)
    ax.text(60, 83, "Attacking left to right. Fitted on 1,213 training matches of the 2015/16 "
            "Premier League, La Liga, Serie A and Ligue 1. Data: StatsBomb open data.",
            ha="center", va="top", fontsize=9, color="#5f5f5b")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        actions = con.sql("SELECT * FROM actions ORDER BY match_id, n").df()
    train_set, _ = split_by_match(actions)

    model = fit_expected_threat(train_set)
    print(f"Fitted on {len(train_set):,} actions from {train_set['match_id'].nunique()} matches, "
          f"converged after {model.iterations} rounds")
    print(f"xT ranges from {model.xt.min():.4f} to {model.xt.max():.3f}")
    row, col = np.unravel_index(model.xt.argmax(), model.xt.shape)
    print(f"Highest in the zone {col * 7.5:.1f} to {(col + 1) * 7.5:.1f} yards along, "
          f"{row * 80 / WIDTH:.1f} to {(row + 1) * 80 / WIDTH:.1f} across")

    rated = train_set.assign(xt_value=model.rate(train_set))
    print("\nValue of the successful passes and carries:")
    print(rated.groupby("type")["xt_value"].agg(["count", "mean", "sum"])
          .dropna().round(4).to_string())

    print("\nMost xT added in the training matches (sanity check):")
    top = (rated.groupby(["player", "team"])["xt_value"].sum()
           .sort_values(ascending=False).head(10).round(2))
    print(top.to_string())

    draw_grid(model.xt, FIGURE_PATH)
    print(f"\nSaved {FIGURE_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()