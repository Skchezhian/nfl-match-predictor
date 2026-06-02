"""
Feature Engineering for NFL Match Prediction
============================================
Builds predictive features from raw game data using rolling statistics.

Key idea: instead of using season-average stats (which leak future information),
we use rolling windows of the last N games to predict the next game.
This mirrors how a real bettor or analyst would have information available.

Features engineered:
  - Rolling win rate (last 5 games)
  - Rolling points scored / allowed per game
  - Rolling yards gained / allowed per game
  - Rolling turnover differential
  - Home/away indicator
  - Head-to-head historical win rate
  - Rest days between games
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def compute_rolling_team_stats(games_df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    For each game, compute rolling stats for both home and away teams
    using only games PRIOR to the current game (no data leakage).

    Args:
        games_df: raw game DataFrame from scraper
        window:   number of previous games to average over
    Returns:
        DataFrame with one row per game, engineered features
    """
    df = games_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Build a per-team game history (each game appears twice: once as home, once as away)
    records = []
    for _, row in df.iterrows():
        if pd.isna(row["home_score"]) or pd.isna(row["away_score"]):
            continue
        records.append({
            "game_idx":    row.name,
            "date":        row["date"],
            "team":        row["home_team"],
            "opponent":    row["away_team"],
            "is_home":     1,
            "points_for":  row["home_score"],
            "points_against": row["away_score"],
            "won":         int(row["home_score"] > row["away_score"]),
        })
        records.append({
            "game_idx":    row.name,
            "date":        row["date"],
            "team":        row["away_team"],
            "opponent":    row["home_team"],
            "is_home":     0,
            "points_for":  row["away_score"],
            "points_against": row["home_score"],
            "won":         int(row["away_score"] > row["home_score"]),
        })

    history = pd.DataFrame(records).sort_values(["team", "date"])

    def rolling_stats(group):
        group = group.copy()
        group["roll_win_rate"]    = group["won"].shift(1).rolling(window, min_periods=1).mean()
        group["roll_pts_for"]     = group["points_for"].shift(1).rolling(window, min_periods=1).mean()
        group["roll_pts_against"] = group["points_against"].shift(1).rolling(window, min_periods=1).mean()
        group["roll_pt_diff"]     = group["roll_pts_for"] - group["roll_pts_against"]
        group["games_played"]     = group["won"].shift(1).expanding().count()
        group["season_win_rate"]  = group["won"].shift(1).expanding().mean()
        return group

    history = history.groupby("team", group_keys=False).apply(rolling_stats)

    # Merge rolling stats back into games df
    home_stats = history[history["is_home"] == 1].set_index("game_idx")
    away_stats = history[history["is_home"] == 0].set_index("game_idx")

    feature_cols = ["roll_win_rate", "roll_pts_for", "roll_pts_against",
                    "roll_pt_diff", "season_win_rate"]

    for col in feature_cols:
        df[f"home_{col}"] = df.index.map(home_stats[col])
        df[f"away_{col}"] = df.index.map(away_stats[col])

    # Differential features (home - away)
    for col in feature_cols:
        df[f"diff_{col}"] = df[f"home_{col}"] - df[f"away_{col}"]

    # Rest days (approximate from date gaps)
    df["rest_days_home"] = _compute_rest_days(df, team_col="home_team")
    df["rest_days_away"] = _compute_rest_days(df, team_col="away_team")
    df["rest_advantage"] = df["rest_days_home"] - df["rest_days_away"]

    # Head-to-head win rate
    df["h2h_home_win_rate"] = _compute_h2h(df)

    # Target
    df["home_won"] = (df["home_score"] > df["away_score"]).astype(int)

    df = df.dropna(subset=[f"home_{c}" for c in feature_cols])
    logger.info(f"Feature engineering complete: {len(df)} games, {len(df.columns)} columns")
    return df


def _compute_rest_days(df: pd.DataFrame, team_col: str) -> pd.Series:
    """Compute days since last game for each team."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    result = pd.Series(index=df.index, dtype=float)

    last_game = {}
    for idx, row in df.iterrows():
        team = row[team_col]
        if team in last_game:
            result[idx] = (row["date"] - last_game[team]).days
        else:
            result[idx] = 7.0  # default: assume normal weekly schedule
        last_game[team] = row["date"]
    return result


def _compute_h2h(df: pd.DataFrame) -> pd.Series:
    """Rolling head-to-head home win rate for each matchup."""
    result = pd.Series(index=df.index, dtype=float)
    h2h_records = {}

    for idx, row in df.iterrows():
        key = (row["home_team"], row["away_team"])
        if key in h2h_records and len(h2h_records[key]) > 0:
            result[idx] = np.mean(h2h_records[key])
        else:
            result[idx] = 0.5  # no prior history: 50/50

        # Update after computing (avoid leakage)
        if key not in h2h_records:
            h2h_records[key] = []
        if not pd.isna(row.get("home_score")) and not pd.isna(row.get("away_score")):
            h2h_records[key].append(int(row["home_score"] > row["away_score"]))

    return result


def get_feature_columns() -> list[str]:
    """Return the canonical list of feature columns used by the model."""
    return [
        "home_roll_win_rate", "away_roll_win_rate", "diff_roll_win_rate",
        "home_roll_pts_for", "away_roll_pts_for", "diff_roll_pts_for",
        "home_roll_pts_against", "away_roll_pts_against", "diff_roll_pts_against",
        "home_roll_pt_diff", "away_roll_pt_diff", "diff_roll_pt_diff",
        "home_season_win_rate", "away_season_win_rate", "diff_season_win_rate",
        "rest_days_home", "rest_days_away", "rest_advantage",
        "h2h_home_win_rate",
    ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raw_path = Path("data/raw/nfl_games.csv")

    if raw_path.exists():
        games = pd.read_csv(raw_path)
        featured = compute_rolling_team_stats(games)
        out = Path("data/processed/nfl_features.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        featured.to_csv(out, index=False)
        print(f"Saved to {out}")
        print(featured[get_feature_columns() + ["home_won"]].describe())
    else:
        print(f"Raw data not found at {raw_path}. Run scrapers/nfl_scraper.py first.")
