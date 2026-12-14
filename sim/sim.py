"""Fantasy football playoff bracket simulation (weeks 15-17)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

rng = np.random.default_rng()


def latest_season(data_dir: Path = DATA_DIR) -> int:
    seasons = sorted(int(p.name) for p in data_dir.iterdir() if p.name.isdigit())
    if not seasons:
        sys.exit(f"No season folders in {data_dir}; run the scripts in scraper/ first.")
    return seasons[-1]


def load_data(season: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (player_ratio_stats, team_avg_allowed) for a season (default: latest)."""
    folder = DATA_DIR / str(season or latest_season())
    player_stats = pd.read_csv(folder / "player_ratio_stats.csv")
    team_avg = pd.read_csv(folder / "team_avg_allowed.csv")
    return player_stats, team_avg


def predict_performace(player, opponent):
    pos = player_stats.loc[player_stats['player'] == player, 'position'].iloc[0]
    ratio_mean = player_stats.loc[player_stats['player'] == player, 'ratio_mean'].iloc[0]
    ratio_std = player_stats.loc[player_stats['player'] == player, 'ratio_std'].iloc[0]

    opponent_performace = team_avg.loc[team_avg['team'] == opponent, pos+'_ppr'].iloc[0]

    ratio_predicted = rng.normal(loc=ratio_mean, scale=ratio_std)
    pts_predicted = opponent_performace * ratio_predicted

    return pts_predicted


if __name__ == "__main__":
    player_stats, team_avg = load_data()
    print(player_stats)
    print(team_avg)
    pts = predict_performace('Joe Burrow', 'TEN')
    print(pts)
