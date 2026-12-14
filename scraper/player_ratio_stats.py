"""Summarise each player's matchup ratios.

Reads data/<season>/player_game_ratios.csv (from build_ratios.py) and writes
player_ratio_stats.csv: one row per player with the mean and standard deviation of their
per-game ratio_ppr, plus games counted, min and max.

Only games the player actually played are used: byes and missed games have no row in
player_game_ratios.csv, so they never count as zeros. A game they played and scored 0 in
does count.

ratio_std is the sample standard deviation (n - 1). It is blank for players with one game.

Usage:
  python scraper/player_ratio_stats.py             # latest season in data/
  python scraper/player_ratio_stats.py --season 2026
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
POSITIONS = ["QB", "RB", "WR", "TE", "K", "DST"]


def latest_season(data_dir: Path) -> int:
    seasons = sorted(int(p.name) for p in data_dir.iterdir() if p.name.isdigit())
    if not seasons:
        sys.exit(f"No season folders in {data_dir}; run fetch_nfl_data.py first.")
    return seasons[-1]


def ratio_stats(ratios: pd.DataFrame) -> pd.DataFrame:
    played = ratios.dropna(subset=["ratio_ppr"]).sort_values("week")
    stats = (played.groupby("player_id")
             .agg(player=("player", "first"), position=("position", "first"),
                  pos_rank=("pos_rank", "first"), team=("team", "last"),
                  games=("ratio_ppr", "size"), ratio_mean=("ratio_ppr", "mean"),
                  ratio_std=("ratio_ppr", "std"), ratio_min=("ratio_ppr", "min"),
                  ratio_max=("ratio_ppr", "max"), pts_mean=("pts_ppr", "mean"))
             .reset_index())
    stats["position"] = pd.Categorical(stats.position, POSITIONS)
    stats = stats.sort_values(["position", "pos_rank"]).reset_index(drop=True)
    return stats.round({"ratio_mean": 3, "ratio_std": 3, "ratio_min": 3, "ratio_max": 3,
                        "pts_mean": 2})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()

    season = args.season or latest_season(args.data)
    folder = args.data / str(season)
    src = folder / "player_game_ratios.csv"
    if not src.exists():
        sys.exit(f"{src} not found; run build_ratios.py first.")

    stats = ratio_stats(pd.read_csv(src))
    out = folder / "player_ratio_stats.csv"
    stats.to_csv(out, index=False)
    print(f"Wrote {len(stats)} players to {out}")


if __name__ == "__main__":
    main()
