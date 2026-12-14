"""Fantasy football playoff bracket simulation (weeks 15-17)."""

from __future__ import annotations

import configparser
import datetime as dt
import logging
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CONFIG_PATH = Path(__file__).resolve().parent / "config.in"
LOG_DIR = Path(__file__).resolve().parent / "logs"
NUM_TEAMS = 6

rng = np.random.default_rng()


def latest_season(data_dir: Path = DATA_DIR) -> int:
    seasons = sorted(int(p.name) for p in data_dir.iterdir() if p.name.isdigit())
    if not seasons:
        sys.exit(f"No season folders in {data_dir}; run the scripts in scraper/ first.")
    return seasons[-1]


def load_data(season: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (player_ratio_stats, team_avg_allowed, schedule) for a season (default: latest)."""
    folder = DATA_DIR / str(season or latest_season())
    player_stats = pd.read_csv(folder / "player_ratio_stats.csv")
    team_avg = pd.read_csv(folder / "team_avg_allowed.csv")
    schedule = pd.read_csv(folder / "schedule.csv")
    return player_stats, team_avg, schedule


def load_config(player_stats: pd.DataFrame, path: Path = CONFIG_PATH) -> list[dict]:
    """Read the fantasy teams from config.in, sorted by seed.

    Returns a list of {"name": str, "seed": int, "players": list[str]}. Exits with every
    problem listed if the file has the wrong number of teams, bad or repeated seeds, or
    players that are unknown or on more than one team.
    """
    parser = configparser.ConfigParser(interpolation=None)
    if not parser.read(path, encoding="utf-8"):
        sys.exit(f"Config file not found: {path}")

    known = set(player_stats["player"])
    errors: list[str] = []
    teams: list[dict] = []
    owner: dict[str, str] = {}

    if len(parser.sections()) != NUM_TEAMS:
        errors.append(f"expected {NUM_TEAMS} teams, found {len(parser.sections())}")

    for name in parser.sections():
        section = parser[name]
        try:
            seed = section.getint("seed")
        except ValueError:
            seed = None
        if seed is None or not 1 <= seed <= NUM_TEAMS:
            errors.append(f"[{name}] seed must be a whole number from 1 to {NUM_TEAMS}")

        players = [line.strip() for line in section.get("players", "").splitlines() if line.strip()]
        if not players:
            errors.append(f"[{name}] has no players")
        for player in players:
            if player not in known:
                errors.append(f"[{name}] unknown player: {player!r}")
            if player in owner:
                errors.append(f"[{name}] {player!r} is also on [{owner[player]}]")
            owner.setdefault(player, name)

        teams.append({"name": name, "seed": seed, "players": players})

    seeds = [t["seed"] for t in teams if t["seed"] is not None]
    for seed in sorted({s for s in seeds if seeds.count(s) > 1}):
        errors.append(f"seed {seed} is used by more than one team")

    if errors:
        sys.exit(f"Problems in {path.name}:\n  " + "\n  ".join(errors))
    return sorted(teams, key=lambda t: t["seed"])


def predict_performace(player: str, opponent: str, player_stats: pd.DataFrame,
                       team_avg: pd.DataFrame) -> float:
    pos = player_stats.loc[player_stats['player'] == player, 'position'].iloc[0]
    ratio_mean = player_stats.loc[player_stats['player'] == player, 'ratio_mean'].iloc[0]
    ratio_std = player_stats.loc[player_stats['player'] == player, 'ratio_std'].iloc[0]

    opponent_performace = team_avg.loc[team_avg['team'] == opponent, pos+'_ppr'].iloc[0]

    while(True):
        ratio_predicted = rng.normal(loc=ratio_mean, scale=ratio_std)
        pts_predicted = opponent_performace * ratio_predicted

        # only allow defenses to predict negative points
        if pos == 'DST' or pts_predicted > 0: 
            break

    return pts_predicted


# Starting lineup slots and the positions that can fill each one. FLEX comes after the
# fixed RB/WR/TE slots so it takes the best player left over.
LINEUP_SLOTS = [
    ("QB", {"QB"}),
    ("RB", {"RB"}),
    ("RB", {"RB"}),
    ("WR", {"WR"}),
    ("WR", {"WR"}),
    ("TE", {"TE"}),
    ("FLEX", {"RB", "WR", "TE"}),
    ("DST", {"DST"}),
    ("K", {"K"}),
]


def find_opponent(nfl_team: str, week: int, schedule: pd.DataFrame) -> str | None:
    """The NFL team `nfl_team` plays in `week`, or None on a bye."""
    game = schedule[(schedule.week == week)
                    & ((schedule.home_team == nfl_team) | (schedule.away_team == nfl_team))]
    if game.empty:
        return None
    g = game.iloc[0]
    return g.away_team if g.home_team == nfl_team else g.home_team


def project_players(players: list[str], week: int, player_stats: pd.DataFrame,
                    team_avg: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Projected points for each player in `week`: mean ratio x opponent's average conceded
    to that position. A player on a bye is projected 0 with opponent "BYE"."""
    stats = player_stats.set_index("player")
    avg = team_avg.set_index("team")
    rows = []
    for player in players:
        pos = stats.at[player, "position"]
        nfl_team = stats.at[player, "team"]
        opponent = find_opponent(nfl_team, week, schedule)
        if opponent is None:
            projection = 0.0
        else:
            projection = stats.at[player, "ratio_mean"] * avg.at[opponent, f"{pos}_ppr"]
        rows.append({"player": player, "position": pos, "team": nfl_team,
                     "opponent": opponent or "BYE", "projection": projection})
    return pd.DataFrame(rows)


def best_lineup(players: list[str], week: int, player_stats: pd.DataFrame,
                team_avg: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """Pick the highest-projected starting lineup from a full roster for `week`.

    Uses only each player's mean ratio and the opponent's average conceded (no randomness).
    Returns one row per slot in LINEUP_SLOTS order: slot, player, position, team, opponent,
    projection. A slot no rostered player can fill is left empty with a projection of 0.
    """
    proj = project_players(players, week, player_stats, team_avg, schedule)
    proj = proj.sort_values("projection", ascending=False)
    used: set[str] = set()
    lineup = []
    for slot, eligible in LINEUP_SLOTS:
        options = proj[proj.position.isin(eligible) & ~proj.player.isin(used)]
        if options.empty:
            lineup.append({"slot": slot, "player": None, "position": None, "team": None,
                           "opponent": None, "projection": 0.0})
            continue
        pick = options.iloc[0]
        used.add(pick.player)
        lineup.append({"slot": slot, **pick.to_dict()})
    return pd.DataFrame(lineup)


def simulate_game(seed1, seed2, week: int, player_stats: pd.DataFrame,
                team_avg: pd.DataFrame, schedule: pd.DataFrame, teams: list[dict]):
    lineup1 = best_lineup(teams[seed1 - 1]['players'], week, player_stats, team_avg, schedule)
    lineup2 = best_lineup(teams[seed2 - 1]['players'], week, player_stats, team_avg, schedule)

    stats = player_stats.set_index("player")
    avg = team_avg.set_index("team")

    score1 = 0
    for player in lineup1.player:
        nfl_team = stats.at[player, "team"]
        opponent = find_opponent(nfl_team, week, schedule)
        if opponent is None:
            projection = 0.0
        else:
            projection = predict_performace(player, opponent, player_stats, team_avg)
        score1 += projection

    score2 = 0
    for player in lineup2.player:
        nfl_team = stats.at[player, "team"]
        opponent = find_opponent(nfl_team, week, schedule)
        if opponent is None:
            projection = 0.0
        else:
            projection = predict_performace(player, opponent, player_stats, team_avg)
        score2 += projection

    return score1 > score2 # true if team 1 wins


def simulate_playoffs(player_stats: pd.DataFrame, team_avg: pd.DataFrame, 
                      schedule: pd.DataFrame, teams: list[dict]):
    # week 15

    if simulate_game(4, 5, 15, player_stats, team_avg, schedule, teams):
        semi1 = 4
        consol3 = 5
    else:
        semi1 = 5
        consol3 = 4

    if simulate_game(3, 6, 15, player_stats, team_avg, schedule, teams):
        semi2 = 3
        consol4 = 6
    else:
        semi2 = 6
        consol4 = 3

    # week 16
    
    if simulate_game(1, semi1, 16, player_stats, team_avg, schedule, teams):
        final1 = 1
        consol1 = semi1
    else:
        final1 = semi1
        consol1 = 1

    if simulate_game(2, semi2, 16, player_stats, team_avg, schedule, teams):
        final2 = 2
        consol2 = semi2
    else:
        final2 = semi2
        consol2 = 2

    # week 17
    
    final_standings = {}

    if simulate_game(final1, final2, 17, player_stats, team_avg, schedule, teams):
        final_standings[1] = teams[final1-1]['name']
        final_standings[2] = teams[final2-1]['name']
    else:
        final_standings[1] = teams[final2-1]['name']
        final_standings[2] = teams[final1-1]['name']

    if simulate_game(consol1, consol2, 17, player_stats, team_avg, schedule, teams):
        final_standings[3] = teams[consol1-1]['name']
        final_standings[4] = teams[consol2-1]['name']
    else:
        final_standings[3] = teams[consol2-1]['name']
        final_standings[4] = teams[consol1-1]['name']

    if simulate_game(consol3, consol4, 17, player_stats, team_avg, schedule, teams):
        final_standings[5] = teams[consol3-1]['name']
        final_standings[6] = teams[consol4-1]['name']
    else:
        final_standings[5] = teams[consol4-1]['name']
        final_standings[6] = teams[consol3-1]['name']

    return final_standings


def make_placement_logger(log_path: Path) -> logging.Logger:
    """A logger that writes plain lines (no timestamps or levels) to `log_path`."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"placements.{log_path}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def monte_carlo_simulate(N, player_stats: pd.DataFrame, team_avg: pd.DataFrame, 
                      schedule: pd.DataFrame, teams: list[dict],
                      log_path: Path | None = None):
    """Run the playoffs N times and count how often each team finishes in each place.

    Every simulation's final standings are logged to a .txt file, one line per simulation:
    the simulation number followed by the team names in 1st-6th place, comma-separated.
    The file defaults to sim/logs/placements_<date>_<time>.txt.

    Returns a DataFrame with one row per team (in seed order) and one column per place
    (1-6) holding the number of simulations that team finished there.
    """
    if log_path is None:
        log_path = LOG_DIR / f"placements_{dt.datetime.now():%Y%m%d_%H%M%S}.txt"
    logger = make_placement_logger(log_path)
    logger.info(f"# {N} simulations, started {dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    logger.info("# seeds: " + ", ".join(f"{t['seed']}={t['name']}" for t in teams))
    logger.info("sim," + ",".join(f"place_{p}" for p in range(1, NUM_TEAMS + 1)))

    print(f"Running simulation {N} times")
    places = range(1, NUM_TEAMS + 1)
    placements = {team['name']: {place: 0 for place in places} for team in teams}

    for i in tqdm(range(N), desc="Simulating", unit="sim"):
        standings = simulate_playoffs(player_stats, team_avg, schedule, teams)
        for place, name in standings.items():
            placements[name][place] += 1
        logger.info(f"{i + 1}," + ",".join(standings[p] for p in sorted(standings)))
    close_logger(logger)

    counts = pd.DataFrame.from_dict(placements, orient="index")
    counts.index.name = "team"
    counts.columns.name = "place"

    probs = (counts / N * 100).round(1)
    probs = probs.sort_values(by=1, ascending=False)

    print("\nFinish probability (%) by place:")
    print(probs.to_string())

    print("\nProbability to win the league:")
    for team, pct in probs[1].items():
        print(f"{team}: {pct:.1f}%")

    return counts


if __name__ == "__main__":
    player_stats, team_avg, schedule = load_data()
    teams = load_config(player_stats)

    N = 10000
    monte_carlo_simulate(N, player_stats, team_avg, schedule, teams)
