# FF-Bracket-Simulation

Simulates a 6-team fantasy football playoff bracket over NFL weeks 15-17.

## Data scraper

```
python scraper/fetch_nfl_data.py                      # current season, weeks 1-14
python scraper/fetch_nfl_data.py --season 2026 --weeks 1-14
```

Needs Python 3.10+ and pandas. Data comes from [nflverse](https://github.com/nflverse/nflverse-data)
(weekly player and team stats, plus the schedule) and is written to `data/<season>/`:

| File | One row per | Contents |
|---|---|---|
| `players_weekly.csv` | player per game | Top 75 RB/WR/TE and top 40 QB/K/DST by season fantasy points, plus every player rostered in `sim/config.in`. Stat line plus `pts_ppr`, with `pos_rank`, `season_pts`, `games_played` |
| `points_allowed.csv` | team per game | Fantasy points a team's defense gave up to each opposing position (`QB_ppr`, `RB_ppr`, ...). `DST_ppr` is what the opposing D/ST scored against this team's offense |
| `schedule.csv` | game | All regular-season games, including weeks 15-17, with scores, spread and total |
| `metadata.json` | — | Weeks covered, scoring rules, pending games, sources |

Scoring is full PPR throughout. Offense uses nflverse's rules plus 1 point per catch. Kickers and
D/ST are ESPN-style: FG 3/4/5 by distance (0-39/40-49/50+), PAT 1, misses -1; D/ST sack 1,
INT 2, fumble recovery 2, TD 6, safety 2, blocked kick 2, plus a points-allowed tier
(0 → 5 down to 46+ → -5). D/ST has no yards-allowed component.

Points allowed are summed over **all** players, not only the top-N, so they are complete.
Rerun the scraper after Monday night games to pick up the latest week.

## Data check

```
python scraper/check_data.py                       # top 12 per position
python scraper/check_data.py --top 75
```

Writes one chart per position to `data/<season>/plots/` (ignored by git). Each chart has a panel
per player with a bar for each week, marked BYE, DNP (team played without them) or TBD (not
played yet). The script also prints a report of duplicate rows, rows per week and DNP weeks.

## Matchup ratios

```
python scraper/build_ratios.py
```

Reads the scraped files and writes two more to `data/<season>/`:

| File | One row per | Contents |
|---|---|---|
| `team_avg_allowed.csv` | team | Average fantasy points the team's defense conceded per game to each position (`QB_ppr`, `RB_ppr`, ...), and `games` counted |
| `player_game_ratios.csv` | player per game | The player's points, `opp_avg_ppr` (the opponent's average conceded to that position) and `ratio_ppr` = points / `opp_avg_ppr` |

The averages are for the whole position group (every RB a defense faced in a game, added
together). So a ratio of 1 means one player matched what the defense usually gives up to the
entire position. QB, K and D/ST ratios average about 1, since one player takes nearly all
the points. RB, WR and TE ratios average about 0.5, 0.35 and 0.5: the top player at each is
often near 1, and depth players are well below.

## Player ratio stats

```
python scraper/player_ratio_stats.py
```

Reads `player_game_ratios.csv` and writes `player_ratio_stats.csv`: one row per player with
`games`, `ratio_mean`, `ratio_std` (sample standard deviation), `ratio_min`, `ratio_max` and
`pts_mean`. Only games the player played are counted; byes and missed games are left out
rather than treated as zeros. `ratio_std` is blank for a player with only one game.

Run order: `fetch_nfl_data.py` → `build_ratios.py` → `player_ratio_stats.py`.
