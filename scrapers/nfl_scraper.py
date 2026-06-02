"""
NFL Game Data Scraper
====================
Scrapes historical NFL game results and team stats from Pro Football Reference.
Collects 300+ games across multiple seasons for model training.

Usage:
    python scrapers/nfl_scraper.py --seasons 2021 2022 2023
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://www.pro-football-reference.com"
HEADERS  = {"User-Agent": "Mozilla/5.0 (research project; educational use)"}


def scrape_season_schedule(season: int) -> pd.DataFrame:
    """
    Scrape all game results for a given NFL season from Pro Football Reference.

    Args:
        season: NFL season year (e.g. 2023)
    Returns:
        DataFrame with columns: week, date, home_team, away_team,
                                home_score, away_score, winner
    """
    url = f"{BASE_URL}/years/{season}/games.htm"
    logger.info(f"Scraping season {season}: {url}")

    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        logger.error(f"Failed to fetch {url}: {e}")
        return pd.DataFrame()

    soup = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table", {"id": "games"})
    if not table:
        logger.warning(f"No games table found for season {season}")
        return pd.DataFrame()

    rows = []
    for tr in table.find("tbody").find_all("tr"):
        if tr.get("class") and "thead" in tr.get("class"):
            continue

        cells = tr.find_all(["td", "th"])
        if len(cells) < 10:
            continue

        try:
            cell_dict = {td.get("data-stat"): td.get_text(strip=True) for td in cells}

            week       = cell_dict.get("week_num", "")
            game_date  = cell_dict.get("game_date", "")
            winner     = cell_dict.get("winner", "")
            loser      = cell_dict.get("loser", "")
            game_loc   = cell_dict.get("game_location", "")
            pts_win    = cell_dict.get("pts_win", "")
            pts_lose   = cell_dict.get("pts_lose", "")
            yards_win  = cell_dict.get("yards_win", "")
            yards_lose = cell_dict.get("yards_lose", "")
            to_win     = cell_dict.get("to_win", "")
            to_lose    = cell_dict.get("to_lose", "")

            if not winner or not loser or not pts_win:
                continue

            # Determine home/away
            if game_loc == "@":
                home_team, away_team = loser, winner
                home_score, away_score = pts_lose, pts_win
                home_won = 0
            else:
                home_team, away_team = winner, loser
                home_score, away_score = pts_win, pts_lose
                home_won = 1

            rows.append({
                "season":      season,
                "week":        week,
                "date":        game_date,
                "home_team":   home_team,
                "away_team":   away_team,
                "home_score":  int(home_score) if home_score.isdigit() else None,
                "away_score":  int(away_score) if away_score.isdigit() else None,
                "home_won":    home_won,
                "yards_win":   int(yards_win)  if yards_win.isdigit()  else None,
                "yards_lose":  int(yards_lose) if yards_lose.isdigit() else None,
                "to_win":      int(to_win)     if to_win.isdigit()     else None,
                "to_lose":     int(to_lose)    if to_lose.isdigit()    else None,
            })

        except (ValueError, AttributeError):
            continue

    df = pd.DataFrame(rows)
    logger.info(f"  Scraped {len(df)} games for season {season}")
    return df


def scrape_team_stats(season: int) -> pd.DataFrame:
    """
    Scrape season-level team offensive stats (points, yards, turnovers per game).

    Args:
        season: NFL season year
    Returns:
        DataFrame with per-team season stats
    """
    url = f"{BASE_URL}/years/{season}/"
    logger.info(f"Scraping team stats for {season}")

    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as e:
        logger.error(f"Failed to fetch team stats: {e}")
        return pd.DataFrame()

    soup  = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table", {"id": "team_stats"})
    if not table:
        return pd.DataFrame()

    rows = []
    for tr in table.find("tbody").find_all("tr"):
        cells = {td.get("data-stat"): td.get_text(strip=True)
                 for td in tr.find_all(["td", "th"])}
        team = cells.get("team")
        if not team:
            continue
        rows.append({
            "season":       season,
            "team":         team.replace("*", "").replace("+", "").strip(),
            "points_pg":    _safe_float(cells.get("pts")),
            "yards_pg":     _safe_float(cells.get("yards")),
            "pass_yards_pg":_safe_float(cells.get("pass_yds")),
            "rush_yards_pg":_safe_float(cells.get("rush_yds")),
            "to_pg":        _safe_float(cells.get("to")),
        })

    df = pd.DataFrame(rows)
    logger.info(f"  Scraped stats for {len(df)} teams")
    return df


def _safe_float(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def scrape_multiple_seasons(seasons: list[int], delay: float = 3.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Scrape game results and team stats for multiple seasons.
    Respects rate limiting with delay between requests.

    Args:
        seasons: list of season years
        delay:   seconds to wait between requests (be polite to the server)
    Returns:
        games_df, stats_df
    """
    all_games = []
    all_stats = []

    for season in seasons:
        games = scrape_season_schedule(season)
        if not games.empty:
            all_games.append(games)

        time.sleep(delay)

        stats = scrape_team_stats(season)
        if not stats.empty:
            all_stats.append(stats)

        time.sleep(delay)

    games_df = pd.concat(all_games, ignore_index=True) if all_games else pd.DataFrame()
    stats_df = pd.concat(all_stats, ignore_index=True) if all_stats else pd.DataFrame()

    logger.info(f"Total games scraped: {len(games_df)}")
    logger.info(f"Total team-season records: {len(stats_df)}")
    return games_df, stats_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape NFL game data")
    parser.add_argument("--seasons", nargs="+", type=int,
                        default=[2020, 2021, 2022, 2023],
                        help="NFL seasons to scrape")
    parser.add_argument("--delay", type=float, default=3.0,
                        help="Delay between requests in seconds")
    args = parser.parse_args()

    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    games_df, stats_df = scrape_multiple_seasons(args.seasons, args.delay)

    if not games_df.empty:
        path = out_dir / "nfl_games.csv"
        games_df.to_csv(path, index=False)
        logger.info(f"Games saved to {path}  ({len(games_df)} rows)")

    if not stats_df.empty:
        path = out_dir / "nfl_team_stats.csv"
        stats_df.to_csv(path, index=False)
        logger.info(f"Team stats saved to {path}  ({len(stats_df)} rows)")
