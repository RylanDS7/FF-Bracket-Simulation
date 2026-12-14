"""Fetch per-game NFL fantasy data for the current season from nflverse.

Outputs (in data/<season>/):
  players_weekly.csv    one row per player per game, for the top players at each position
                        (top 75 RB/WR/TE, top 40 QB/K/DST, ranked by total fantasy points)
  points_allowed.csv    one row per defense per game: fantasy points that defense allowed
                        to each opposing position (QB, RB, WR, TE, K, DST)
  schedule.csv          every regular-season game for the season (incl. weeks 15-17),
                        with scores where played
  metadata.json         season, weeks covered, scoring rules, row counts, source URLs

Usage:
  python scraper/fetch_nfl_data.py                 # current season, weeks 1-14, PPR ranking
  python scraper/fetch_nfl_data.py --season 2026 --weeks 1-14 --rank-by half_ppr
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
PLAYER_URL = NFLVERSE + "/stats_player/stats_player_week_{season}.csv"
TEAM_URL = NFLVERSE + "/stats_team/stats_team_week_{season}.csv"
SCHEDULE_URL = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"

TOP_N = {"QB": 40, "RB": 75, "WR": 75, "TE": 75, "K": 40, "DST": 40}
SCORING_COLS = ["pts_std", "pts_half_ppr", "pts_ppr"]

# Kicker scoring (ESPN-style)
K_RULES = {
    "pat_made": 1, "pat_missed": -1,
    "fg_0_39": 3, "fg_40_49": 4, "fg_50_plus": 5, "fg_missed": -1,
}
# D/ST scoring (ESPN-style)
DST_RULES = {
    "sack": 1, "int": 2, "fum_rec": 2, "td": 6, "safety": 2, "blocked_kick": 2,
    # points allowed tiers: (max points allowed inclusive, fantasy points)
    "pa_tiers": [(0, 5), (6, 4), (13, 3), (17, 1), (27, 0), (34, -1), (45, -3), (999, -5)],
}
# Note: offensive skill-position scoring is nflverse's: 0.04/pass yd, 4/pass TD, -2/INT,
# 0.1/rush+rec yd, 6/TD, 2/2pt, -2/fumble lost; PPR adds 1/rec, half PPR 0.5/rec.


def current_season(today: dt.date | None = None) -> int:
    today = today or dt.date.today()
    return today.year if today.month >= 8 else today.year - 1


def parse_weeks(text: str) -> list[int]:
    weeks: set[int] = set()
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            weeks.update(range(int(a), int(b) + 1))
        else:
            weeks.add(int(part))
    return sorted(weeks)


def fetch_csv(url: str) -> pd.DataFrame:
    print(f"  downloading {url}", file=sys.stderr)
    req = urllib.request.Request(url, headers={"User-Agent": "ff-bracket-sim/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return pd.read_csv(io.BytesIO(resp.read()), low_memory=False)


def load_schedule(season: int) -> pd.DataFrame:
    games = fetch_csv(SCHEDULE_URL)
    games = games[(games.season == season) & (games.game_type == "REG")]
    cols = ["game_id", "week", "gameday", "gametime", "away_team", "home_team",
            "away_score", "home_score", "spread_line", "total_line", "roof"]
    sched = games[cols].copy()
    sched["completed"] = sched.home_score.notna() & sched.away_score.notna()
    return sched.sort_values(["week", "gameday", "gametime", "game_id"]).reset_index(drop=True)


def skill_player_rows(stats: pd.DataFrame) -> pd.DataFrame:
    df = stats[stats.position.isin(["QB", "RB", "WR", "TE"])].copy()
    df["pts_std"] = df.fantasy_points
    df["pts_ppr"] = df.fantasy_points_ppr
    df["pts_half_ppr"] = (df.pts_std + df.pts_ppr) / 2
    keep = ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
            "carries", "rushing_yards", "rushing_tds", "targets", "receptions",
            "receiving_yards", "receiving_tds", "fumbles_lost_total"]
    df["player"] = df.player_display_name
    return df[["player_id", "player", "position", "team", "opponent_team", "week", "game_id"]
              + keep + SCORING_COLS]


def kicker_rows(stats: pd.DataFrame) -> pd.DataFrame:
    df = stats[stats.position == "K"].copy()
    f = lambda c: df[c].fillna(0)
    fg_0_39 = f("fg_made_0_19") + f("fg_made_20_29") + f("fg_made_30_39")
    fg_40_49 = f("fg_made_40_49")
    fg_50 = f("fg_made_50_59") + f("fg_made_60_")
    pts = (K_RULES["pat_made"] * f("pat_made") + K_RULES["pat_missed"] * f("pat_missed")
           + K_RULES["fg_0_39"] * fg_0_39 + K_RULES["fg_40_49"] * fg_40_49
           + K_RULES["fg_50_plus"] * fg_50 + K_RULES["fg_missed"] * f("fg_missed"))
    for c in SCORING_COLS:
        df[c] = pts
    df["player"] = df.player_display_name
    return df[["player_id", "player", "position", "team", "opponent_team", "week", "game_id",
               "fg_made", "fg_att", "fg_long", "pat_made", "pat_att"] + SCORING_COLS]


def points_allowed_score(pa: float) -> int:
    for cap, pts in DST_RULES["pa_tiers"]:
        if pa <= cap:
            return pts
    return DST_RULES["pa_tiers"][-1][1]


def dst_rows(team: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Team defense/special teams scoring. Takeaways come from the opponent's offensive
    turnovers (more reliable than nflverse's team-level fumble_recovery_opp)."""
    t = team.copy().fillna(0)
    opp = t[["game_id", "team", "passing_interceptions", "fumbles_lost_total"]].rename(
        columns={"team": "opponent_team", "passing_interceptions": "int",
                 "fumbles_lost_total": "fum_rec"})
    t = t.merge(opp, on=["game_id", "opponent_team"], how="left")

    long = pd.concat([
        sched.assign(team=sched.home_team, pa=sched.away_score),
        sched.assign(team=sched.away_team, pa=sched.home_score),
    ])[["game_id", "team", "pa"]]
    t = t.merge(long, on=["game_id", "team"], how="left")

    t["sacks"] = t.def_sacks
    t["tds"] = t.def_tds + t.special_teams_tds
    t["safeties"] = t.def_safeties
    t["blocked_kicks"] = t.def_fg_blocks + t.def_punt_blocks + t.def_pat_blocks
    pts = (DST_RULES["sack"] * t.sacks + DST_RULES["int"] * t["int"]
           + DST_RULES["fum_rec"] * t.fum_rec + DST_RULES["td"] * t.tds
           + DST_RULES["safety"] * t.safeties + DST_RULES["blocked_kick"] * t.blocked_kicks
           + t.pa.map(points_allowed_score))
    for c in SCORING_COLS:
        t[c] = pts
    t["player_id"] = "DST_" + t.team
    t["player"] = t.team + " D/ST"
    t["position"] = "DST"
    t = t.rename(columns={"pa": "points_allowed"})
    return t[["player_id", "player", "position", "team", "opponent_team", "week", "game_id",
              "sacks", "int", "fum_rec", "tds", "safeties", "blocked_kicks", "points_allowed"]
             + SCORING_COLS]


def build_points_allowed(all_rows: pd.DataFrame) -> pd.DataFrame:
    """Sum every player's fantasy points by (game, defense faced, position)."""
    g = (all_rows.groupby(["game_id", "week", "opponent_team", "team", "position"])[SCORING_COLS]
         .sum().reset_index()
         .rename(columns={"opponent_team": "defense", "team": "offense"}))
    wide = g.pivot_table(index=["game_id", "week", "defense", "offense"], columns="position",
                         values=SCORING_COLS, fill_value=0.0)
    wide.columns = [f"{pos}_{col.removeprefix('pts_')}" for col, pos in wide.columns]
    order = [f"{pos}_{s}" for s in ["ppr", "half_ppr", "std"]
             for pos in ["QB", "RB", "WR", "TE", "K", "DST"] if f"{pos}_{s}" in wide.columns]
    return wide[order].reset_index().sort_values(["week", "defense"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int, default=current_season())
    ap.add_argument("--weeks", default="1-14", help="e.g. 1-14 or 1,2,5-8")
    ap.add_argument("--rank-by", default="ppr", choices=["ppr", "half_ppr", "std"],
                    help="scoring used to pick the top-N players per position")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    args = ap.parse_args()
    weeks = parse_weeks(args.weeks)
    rank_col = f"pts_{args.rank_by}"

    print(f"Fetching {args.season} season, weeks {weeks[0]}-{weeks[-1]}", file=sys.stderr)
    sched = load_schedule(args.season)
    players = fetch_csv(PLAYER_URL.format(season=args.season))
    team = fetch_csv(TEAM_URL.format(season=args.season))

    players = players[(players.season_type == "REG") & players.week.isin(weeks)]
    team = team[(team.season_type == "REG") & team.week.isin(weeks)]

    in_range = sched[sched.week.isin(weeks)]
    pending = in_range[~in_range.completed]
    missing_stats = set(in_range[in_range.completed].game_id) - set(team.game_id)
    if len(pending):
        print(f"  WARNING: {len(pending)} game(s) in range not yet played: "
              f"{', '.join(pending.game_id)}", file=sys.stderr)
    if missing_stats:
        print(f"  WARNING: played but no stats published yet: {', '.join(sorted(missing_stats))}",
              file=sys.stderr)

    all_rows = pd.concat([skill_player_rows(players), kicker_rows(players),
                          dst_rows(team, sched)], ignore_index=True)

    totals = (all_rows.groupby(["player_id", "position"])
              .agg(season_pts=(rank_col, "sum"), games_played=("game_id", "nunique"))
              .reset_index())
    totals["pos_rank"] = (totals.groupby("position").season_pts
                          .rank(method="first", ascending=False).astype(int))
    top = totals[totals.pos_rank <= totals.position.map(TOP_N)]
    weekly = all_rows.merge(top[["player_id", "pos_rank", "season_pts", "games_played"]],
                            on="player_id")
    weekly["position"] = pd.Categorical(weekly.position, list(TOP_N))
    weekly = weekly.sort_values(["position", "pos_rank", "week"]).reset_index(drop=True)
    for c in SCORING_COLS + ["season_pts"]:
        weekly[c] = weekly[c].round(2)

    allowed = build_points_allowed(all_rows).round(2)

    out = args.out / str(args.season)
    out.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(out / "players_weekly.csv", index=False)
    allowed.to_csv(out / "points_allowed.csv", index=False)
    sched.to_csv(out / "schedule.csv", index=False)
    meta = {
        "season": args.season,
        "weeks": weeks,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "ranked_by": args.rank_by,
        "top_n": TOP_N,
        "games_pending": list(pending.game_id),
        "players_per_position": weekly.groupby("position", observed=True).player_id.nunique().to_dict(),
        "rows": {"players_weekly": len(weekly), "points_allowed": len(allowed), "schedule": len(sched)},
        "scoring": {
            "offense": "nflverse: 0.04/pass yd, 4/pass TD, -2/INT, 0.1/rush+rec yd, 6/TD, "
                       "2/2pt, -2/fumble lost; half PPR +0.5/rec, PPR +1/rec",
            "kicker": K_RULES,
            "dst": {**DST_RULES, "pa_tiers": [list(x) for x in DST_RULES["pa_tiers"]]},
        },
        "sources": [PLAYER_URL.format(season=args.season), TEAM_URL.format(season=args.season),
                    SCHEDULE_URL],
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {len(weekly)} player-game rows, {len(allowed)} defense-game rows to {out}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
