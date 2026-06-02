"""
NFL Game Winner Predictor — Inference Script
============================================
Predict the winner of an upcoming NFL game given team names.

Usage:
    python predict.py --home "Kansas City Chiefs" --away "Buffalo Bills"
    python predict.py --home "Philadelphia Eagles" --away "Dallas Cowboys" --week 12
"""

import argparse
import joblib
import numpy as np
import pandas as pd
from pathlib import Path


def load_model():
    model_path = Path("models/logistic_regression.pkl")
    feat_path  = Path("models/feature_cols.pkl")

    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Run `python models/train.py` first."
        )
    model      = joblib.load(model_path)
    feat_cols  = joblib.load(feat_path)
    return model, feat_cols


def get_team_rolling_stats(team: str, processed_path: str = "data/processed/nfl_features.csv") -> dict:
    """
    Look up the most recent rolling stats for a given team from processed data.
    Falls back to league-average if team not found.
    """
    path = Path(processed_path)
    if not path.exists():
        return _default_stats()

    df = pd.read_csv(path)

    # Find most recent game for this team as home
    home_games = df[df["home_team"] == team].tail(5)
    away_games = df[df["away_team"] == team].tail(5)

    if not home_games.empty:
        row = home_games.iloc[-1]
        return {
            "roll_win_rate":    row.get("home_roll_win_rate", 0.5),
            "roll_pts_for":     row.get("home_roll_pts_for", 24.0),
            "roll_pts_against": row.get("home_roll_pts_against", 24.0),
            "roll_pt_diff":     row.get("home_roll_pt_diff", 0.0),
            "season_win_rate":  row.get("home_season_win_rate", 0.5),
        }
    elif not away_games.empty:
        row = away_games.iloc[-1]
        return {
            "roll_win_rate":    row.get("away_roll_win_rate", 0.5),
            "roll_pts_for":     row.get("away_roll_pts_for", 24.0),
            "roll_pts_against": row.get("away_roll_pts_against", 24.0),
            "roll_pt_diff":     row.get("away_roll_pt_diff", 0.0),
            "season_win_rate":  row.get("away_season_win_rate", 0.5),
        }
    return _default_stats()


def _default_stats() -> dict:
    return {
        "roll_win_rate": 0.5, "roll_pts_for": 24.0,
        "roll_pts_against": 24.0, "roll_pt_diff": 0.0,
        "season_win_rate": 0.5,
    }


def build_feature_vector(home_team: str, away_team: str,
                         rest_home: float = 7.0, rest_away: float = 7.0) -> np.ndarray:
    """Construct feature vector for a matchup."""
    h = get_team_rolling_stats(home_team)
    a = get_team_rolling_stats(away_team)

    features = {
        "home_roll_win_rate":    h["roll_win_rate"],
        "away_roll_win_rate":    a["roll_win_rate"],
        "diff_roll_win_rate":    h["roll_win_rate"]    - a["roll_win_rate"],
        "home_roll_pts_for":     h["roll_pts_for"],
        "away_roll_pts_for":     a["roll_pts_for"],
        "diff_roll_pts_for":     h["roll_pts_for"]     - a["roll_pts_for"],
        "home_roll_pts_against": h["roll_pts_against"],
        "away_roll_pts_against": a["roll_pts_against"],
        "diff_roll_pts_against": h["roll_pts_against"] - a["roll_pts_against"],
        "home_roll_pt_diff":     h["roll_pt_diff"],
        "away_roll_pt_diff":     a["roll_pt_diff"],
        "diff_roll_pt_diff":     h["roll_pt_diff"]     - a["roll_pt_diff"],
        "home_season_win_rate":  h["season_win_rate"],
        "away_season_win_rate":  a["season_win_rate"],
        "diff_season_win_rate":  h["season_win_rate"]  - a["season_win_rate"],
        "rest_days_home":        rest_home,
        "rest_days_away":        rest_away,
        "rest_advantage":        rest_home - rest_away,
        "h2h_home_win_rate":     0.5,
    }
    return np.array(list(features.values())).reshape(1, -1)


def predict(home_team: str, away_team: str,
            rest_home: float = 7.0, rest_away: float = 7.0) -> dict:
    """
    Predict the winner of an NFL game.

    Returns:
        dict with predicted_winner, home_win_prob, away_win_prob, confidence
    """
    model, _ = load_model()
    X = build_feature_vector(home_team, away_team, rest_home, rest_away)

    prob_home_win = model.predict_proba(X)[0][1]
    prob_away_win = 1 - prob_home_win
    predicted_winner = home_team if prob_home_win >= 0.5 else away_team
    confidence = max(prob_home_win, prob_away_win)

    return {
        "home_team":       home_team,
        "away_team":       away_team,
        "predicted_winner": predicted_winner,
        "home_win_prob":   round(prob_home_win, 3),
        "away_win_prob":   round(prob_away_win, 3),
        "confidence":      round(confidence, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict NFL game winner")
    parser.add_argument("--home", required=True, help="Home team name")
    parser.add_argument("--away", required=True, help="Away team name")
    parser.add_argument("--rest-home", type=float, default=7.0,
                        help="Rest days for home team")
    parser.add_argument("--rest-away", type=float, default=7.0,
                        help="Rest days for away team")
    args = parser.parse_args()

    result = predict(args.home, args.away, args.rest_home, args.rest_away)

    print(f"\n{'='*45}")
    print(f"  NFL GAME PREDICTION")
    print(f"{'='*45}")
    print(f"  {result['home_team']} (Home)  vs  {result['away_team']} (Away)")
    print(f"  Predicted Winner:  {result['predicted_winner']}")
    print(f"  Home Win Prob:     {result['home_win_prob']:.1%}")
    print(f"  Away Win Prob:     {result['away_win_prob']:.1%}")
    print(f"  Model Confidence:  {result['confidence']:.1%}")
    print(f"{'='*45}\n")
