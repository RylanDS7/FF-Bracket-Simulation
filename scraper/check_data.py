"""Plot weekly fantasy points for the top players at each position, as a data check.

For each position it writes one PNG of small multiples: one panel per player, a bar per
week. Weeks without stats are marked BYE (team had no game), DNP (team played, player has
no stats) or TBD (game not played yet). The dashed line is the player's average over the games they played.

It also prints a short report of suspicious data: duplicate player-weeks, players with
DNP weeks, and per-week row counts.

Usage:
  python scraper/check_data.py                     # current season, top 12 per position, PPR
  python scraper/check_data.py --top 20 --scoring half_ppr --season 2026
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
POSITIONS = ["QB", "RB", "WR", "TE", "K", "DST"]

BAR = "#257de0"
NEG_BAR = "#ec4647"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
MISSING = "#9c9c9c"


def latest_season(data_dir: Path) -> int:
    seasons = sorted(int(p.name) for p in data_dir.iterdir() if p.name.isdigit())
    if not seasons:
        sys.exit(f"No season folders in {data_dir}; run fetch_nfl_data.py first.")
    return seasons[-1]


def team_game_weeks(sched: pd.DataFrame) -> dict[str, set[int]]:
    weeks: dict[str, set[int]] = {}
    for _, g in sched.iterrows():
        for t in (g.home_team, g.away_team):
            weeks.setdefault(t, set()).add(int(g.week))
    return weeks


def team_on_week(rows_p: pd.DataFrame, week: int) -> str:
    """Team a player was on in a week they have no stats: the team from their most recent
    earlier game, else their next game (handles mid-season trades)."""
    before = rows_p[rows_p.index < week]
    return (before if len(before) else rows_p).team.iloc[-1 if len(before) else 0]


def plot_position(pos: str, df: pd.DataFrame, weeks: list[int], team_weeks: dict[str, set[int]],
                  scheduled: dict[str, set[int]], pts_col: str, scoring: str, season: int, out: Path) -> None:
    players = (df[["player_id", "player", "pos_rank"]].drop_duplicates("player_id")
               .sort_values("pos_rank"))
    n = len(players)
    cols = 4 if n > 6 else max(n, 1)
    rows = math.ceil(n / cols)
    ymax = max(df[pts_col].max(), 1) * 1.12
    ymin = min(df[pts_col].min(), 0) * 1.12

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 2.5 + 0.8),
                             sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor("white")
    for ax in axes.flat[n:]:
        ax.set_visible(False)

    for ax, (_, p) in zip(axes.flat, players.iterrows()):
        rows_p = df[df.player_id == p.player_id].set_index("week")
        team = rows_p.team.iloc[-1]
        pts = rows_p[pts_col].reindex(weeks)
        colors = [NEG_BAR if v < 0 else BAR for v in pts.fillna(0)]
        ax.bar(weeks, pts.fillna(0), width=0.72, color=colors, zorder=2)
        for w in weeks:
            if pts[w] == 0:
                ax.text(w, ymax * 0.02, "0", ha="center", va="bottom", fontsize=7,
                        color=INK_2, zorder=3)
            if pd.isna(pts[w]):
                t = team_on_week(rows_p, w)
                if w not in scheduled.get(t, set()):
                    label = "BYE"
                elif w not in team_weeks.get(t, set()):
                    label = "TBD"
                else:
                    label = "DNP"
                ax.text(w, ymax * 0.02, label, rotation=90, ha="center", va="bottom",
                        fontsize=6.5, color=MISSING, zorder=3)
        avg = rows_p[pts_col].mean()
        ax.axhline(avg, color=INK_2, lw=1, ls=(0, (3, 2)), zorder=3)
        ax.set_title(f"#{p.pos_rank} {p.player} ({team})", loc="left", fontsize=9,
                     color=INK, pad=14)
        ax.text(0, 1.02, f"{rows_p[pts_col].sum():.1f} pts · {avg:.1f} avg · "
                f"{len(rows_p)} games", transform=ax.transAxes, fontsize=7.5, color=INK_2)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(weeks)
        ax.tick_params(labelsize=7, colors=INK_2, length=0)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.axhline(0, color=INK_2, lw=0.8, zorder=3)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Week", fontsize=8, color=INK_2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Fantasy pts", fontsize=8, color=INK_2)

    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.15 / h, f"{season} {pos}: weekly fantasy points, top {n} "
             f"({scoring.replace('_', ' ')})", ha="left", va="top", fontsize=12, color=INK)
    fig.text(0.01, 1 - 0.42 / h, "Dashed line = average per game played. BYE = team idle, "
             "DNP = team played without them, TBD = game not played yet.",
             ha="left", va="top", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / h))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def report(weekly: pd.DataFrame, top: pd.DataFrame, team_weeks: dict[str, set[int]],
           weeks: list[int], pts_col: str) -> None:
    print("\n=== Data check ===")
    dupes = weekly[weekly.duplicated(["player_id", "week"], keep=False)]
    print(f"Duplicate player-weeks: {len(dupes)}")
    if len(dupes):
        print(dupes[["player", "position", "week", "game_id"]].to_string(index=False))

    per_week = weekly.groupby("week").size().reindex(weeks, fill_value=0)
    print("Rows per week:", " ".join(f"W{w}:{c}" for w, c in per_week.items()))

    print("\nPlotted players with DNP weeks (team played, no stats):")
    any_dnp = False
    for _, p in top.drop_duplicates("player_id").iterrows():
        rows_p = top[top.player_id == p.player_id].set_index("week").sort_index()
        team = rows_p.team.iloc[-1]
        dnp = sorted(w for w in weeks if w not in rows_p.index
                     and w in team_weeks.get(team_on_week(rows_p, w), set()))
        if dnp:
            any_dnp = True
            print(f"  {p.position:<3} #{p.pos_rank:<3} {p.player:<26} {team:<4} weeks {dnp}")
    if not any_dnp:
        print("  none")

    print(f"\nLowest single-game {pts_col} by position (plotted players):")
    for pos in POSITIONS:
        sub = top[top.position == pos]
        if len(sub):
            r = sub.loc[sub[pts_col].idxmin()]
            print(f"  {pos:<3} {r[pts_col]:>6.1f}  {r.player} week {r.week}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int)
    ap.add_argument("--top", type=int, default=12, help="players per position to plot")
    ap.add_argument("--scoring", default="ppr", choices=["ppr", "half_ppr", "std"])
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    args = ap.parse_args()

    season = args.season or latest_season(args.data)
    folder = args.data / str(season)
    weekly = pd.read_csv(folder / "players_weekly.csv")
    sched = pd.read_csv(folder / "schedule.csv")
    meta = json.loads((folder / "metadata.json").read_text())
    weeks = meta["weeks"]
    pts_col = f"pts_{args.scoring}"

    # Rank by the chosen scoring so --scoring changes who counts as "top".
    totals = weekly.groupby(["player_id", "position"])[pts_col].sum().reset_index()
    totals["pos_rank"] = (totals.groupby("position")[pts_col]
                          .rank(method="first", ascending=False).astype(int))
    weekly = weekly.drop(columns="pos_rank").merge(totals[["player_id", "pos_rank"]], on="player_id")
    top = weekly[weekly.pos_rank <= args.top]

    played = sched[sched.week.isin(weeks) & sched.completed]
    team_weeks = team_game_weeks(played)
    scheduled = team_game_weeks(sched[sched.week.isin(weeks)])

    out_dir = folder / "plots"
    out_dir.mkdir(exist_ok=True)
    for pos in POSITIONS:
        sub = top[top.position == pos]
        if sub.empty:
            continue
        path = out_dir / f"weekly_{pos}_{args.scoring}.png"
        plot_position(pos, sub, weeks, team_weeks, scheduled, pts_col, args.scoring, season, path)
        print(f"Wrote {path}")

    report(weekly, top, team_weeks, weeks, pts_col)


if __name__ == "__main__":
    main()
