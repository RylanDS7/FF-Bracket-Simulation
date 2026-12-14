"""Build matchup ratios from the scraped data.

Reads data/<season>/points_allowed.csv and players_weekly.csv and writes:

  team_avg_allowed.csv     one row per NFL team: average fantasy points that team's defense
                           conceded per game to each position (QB, RB, WR, TE, K, DST), plus
                           games counted
  player_game_ratios.csv   one row per player per game: the player's points, the opponent's
                           average points conceded to that position, and the ratio of the two

All points are full PPR.

ratio = player's points in the game / opponent's average points conceded to that position.
E.g. if SEA concedes 15 pts/game to RBs and Gibbs scores 30 against them, his ratio is 2.0.

The average is the total for the whole position group (all RBs a team faced in a game added
together), so a team's lead RB will usually be near 1 and a backup well below it.

For D/ST, "conceded" means what opposing D/STs scored against that team's offense.

Usage:
  python scraper/build_ratios.py                   # latest season in data/
  python scraper/build_ratios.py --season 2026
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
POSITIONS = ["QB", "RB", "WR", "TE", "K", "DST"]


def latest_season(data_dir: Path) -> int:
    seasons = sorted(int(p.name) for p in data_dir.iterdir() if p.name.isdigit())
    if not seasons:
        sys.exit(f"No season folders in {data_dir}; run fetch_nfl_data.py first.")
    return seasons[-1]


def team_averages(allowed: pd.DataFrame) -> pd.DataFrame:
    value_cols = [f"{pos}_ppr" for pos in POSITIONS]
    avg = allowed.groupby("defense")[value_cols].mean()
    avg.insert(0, "games", allowed.groupby("defense").size())
    return avg.reset_index().rename(columns={"defense": "team"}).round(2)


def player_ratios(weekly: pd.DataFrame, avg: pd.DataFrame) -> pd.DataFrame:
    # Long form of the averages: one row per (team, position).
    long = avg.melt(id_vars=["team", "games"], var_name="col", value_name="opp_avg_ppr")
    long["position"] = long.col.str.removesuffix("_ppr")
    long = long.rename(columns={"team": "opponent_team"})[["opponent_team", "position", "opp_avg_ppr"]]

    cols = ["player_id", "player", "position", "pos_rank", "team", "opponent_team", "week",
            "game_id", "pts_ppr"]
    df = weekly[cols].merge(long, on=["opponent_team", "position"], how="left")
    # A non-positive average can't give a meaningful ratio (possible for D/ST).
    df["ratio_ppr"] = np.where(df.opp_avg_ppr > 0, df.pts_ppr / df.opp_avg_ppr, np.nan)

    df["position"] = pd.Categorical(df.position, POSITIONS)
    df = df.sort_values(["position", "pos_rank", "week"]).reset_index(drop=True)
    return df.round({"opp_avg_ppr": 2, "ratio_ppr": 3})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()

    season = args.season or latest_season(args.data)
    folder = args.data / str(season)
    allowed = pd.read_csv(folder / "points_allowed.csv")
    weekly = pd.read_csv(folder / "players_weekly.csv")

    avg = team_averages(allowed)
    ratios = player_ratios(weekly, avg)

    missing = ratios[ratios.opp_avg_ppr.isna()]
    if len(missing):
        print(f"WARNING: {len(missing)} player-games have no opponent average "
              f"(e.g. {missing.iloc[0].player} week {missing.iloc[0].week})", file=sys.stderr)

    avg.to_csv(folder / "team_avg_allowed.csv", index=False)
    ratios.to_csv(folder / "player_game_ratios.csv", index=False)
    print(f"Wrote {len(avg)} teams to {folder / 'team_avg_allowed.csv'}")
    print(f"Wrote {len(ratios)} player-games to {folder / 'player_game_ratios.csv'}")


if __name__ == "__main__":
    main()
