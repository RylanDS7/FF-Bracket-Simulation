# FF-Bracket-Simulation

Simulates a 6-team fantasy football playoff bracket over NFL weeks 15-17.

## Data scraper

```
python scraper/fetch_nfl_data.py                      # current season, weeks 1-14
python scraper/fetch_nfl_data.py --season 2026 --weeks 1-14 --rank-by half_ppr
```

Needs Python 3.10+ and pandas. Data comes from [nflverse](https://github.com/nflverse/nflverse-data)
(weekly player and team stats, plus the schedule) and is written to `data/<season>/`:

| File | One row per | Contents |
|---|---|---|
| `players_weekly.csv` | player per game | Top 75 RB/WR/TE and top 40 QB/K/DST by season fantasy points. Stat line plus `pts_std`, `pts_half_ppr`, `pts_ppr`, with `pos_rank`, `season_pts`, `games_played` |
| `points_allowed.csv` | team per game | Fantasy points a team's defense gave up to each opposing position (`QB_ppr`, `RB_ppr`, ..., and `_half_ppr` / `_std` versions). `DST_*` is what the opposing D/ST scored against this team's offense |
| `schedule.csv` | game | All regular-season games, including weeks 15-17, with scores, spread and total |
| `metadata.json` | — | Weeks covered, scoring rules, pending games, sources |

Scoring: offense uses nflverse's standard rules (PPR/half PPR add 1/0.5 per catch). Kickers and
D/ST are ESPN-style: FG 3/4/5 by distance (0-39/40-49/50+), PAT 1, misses -1; D/ST sack 1,
INT 2, fumble recovery 2, TD 6, safety 2, blocked kick 2, plus a points-allowed tier
(0 → 5 down to 46+ → -5). D/ST has no yards-allowed component.

Points allowed are summed over **all** players, not only the top-N, so they are complete.
Rerun the scraper after Monday night games to pick up the latest week.

## Data check

```
python scraper/check_data.py                       # top 12 per position, PPR
python scraper/check_data.py --top 75 --scoring half_ppr
```

Writes one chart per position to `data/<season>/plots/` (ignored by git). Each chart has a panel
per player with a bar for each week, marked BYE, DNP (team played without them) or TBD (not
played yet). The script also prints a report of duplicate rows, rows per week and DNP weeks.
