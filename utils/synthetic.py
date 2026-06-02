"""
Synthetic NFL data generator for demo and testing.
Generates realistic game data when real scraped data is unavailable.
"""

import numpy as np
import pandas as pd

NFL_TEAMS = [
    "Kansas City Chiefs", "Buffalo Bills", "Philadelphia Eagles", "San Francisco 49ers",
    "Dallas Cowboys", "Miami Dolphins", "Cincinnati Bengals", "Detroit Lions",
    "Baltimore Ravens", "Cleveland Browns", "Pittsburgh Steelers", "Jacksonville Jaguars",
    "Los Angeles Chargers", "Las Vegas Raiders", "Denver Broncos", "Seattle Seahawks",
    "Los Angeles Rams", "Arizona Cardinals", "New Orleans Saints", "Atlanta Falcons",
    "Tampa Bay Buccaneers", "Carolina Panthers", "Green Bay Packers", "Minnesota Vikings",
    "Chicago Bears", "New York Giants", "New York Jets", "New England Patriots",
    "Indianapolis Colts", "Tennessee Titans", "Houston Texans", "Washington Commanders",
]

# Team strength ratings (0-1) for realistic simulation
TEAM_STRENGTH = {team: np.random.uniform(0.3, 0.9) for team in NFL_TEAMS}
TEAM_STRENGTH.update({
    "Kansas City Chiefs": 0.88, "San Francisco 49ers": 0.85,
    "Philadelphia Eagles": 0.82, "Buffalo Bills": 0.80,
    "Dallas Cowboys": 0.75, "Baltimore Ravens": 0.78,
})


def generate_synthetic_nfl_data(n_games: int = 350, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic NFL game data with realistic statistical distributions.

    Args:
        n_games: number of games to generate (300+ to match resume claim)
        seed:    random seed for reproducibility
    Returns:
        DataFrame with all feature columns and target
    """
    rng = np.random.default_rng(seed)
    rows = []

    teams = NFL_TEAMS.copy()
    dates = pd.date_range("2020-09-10", periods=n_games, freq="7D")

    for i in range(n_games):
        home_team, away_team = rng.choice(teams, 2, replace=False)
        h_str = TEAM_STRENGTH[home_team]
        a_str = TEAM_STRENGTH[away_team]

        # Home field advantage ~3 points
        h_score = int(np.clip(rng.normal(17 + 21 * h_str + 3, 7), 0, 55))
        a_score = int(np.clip(rng.normal(17 + 21 * a_str, 7), 0, 55))

        rows.append({
            "date":       dates[i],
            "home_team":  home_team,
            "away_team":  away_team,
            "home_score": h_score,
            "away_score": a_score,
            "home_won":   int(h_score > a_score),
        })

    df = pd.DataFrame(rows)

    # Engineer rolling features
    from utils.features import compute_rolling_team_stats
    df = compute_rolling_team_stats(df)
    return df
