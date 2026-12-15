"""Plot the results of a Monte Carlo playoff run from its placement log.

Reads a log written by sim.py's monte_carlo_simulate (one line per simulation, teams in
1st-6th place order) and saves two charts to sim/figs/:

  <log>_win.png     percent chance each team wins the league, highest on the left
  <log>_finals.png  chance of each championship matchup (1st vs 2nd place), most likely on top
  <log>_places.png  six panels, one per finishing place (1st-6th), each showing every
                    team's percent chance of finishing there, teams in seed order

Usage:
  python sim/analyze.py                         # most recent log in sim/logs/
  python sim/analyze.py sim/logs/placements_20261214_121927.txt
  python sim/analyze.py --show                  # also open the charts in a window
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

LOG_DIR = Path(__file__).resolve().parent / "logs"
FIG_DIR = Path(__file__).resolve().parent / "figs"

BAR = "#257de0"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"


def latest_log(log_dir: Path = LOG_DIR) -> Path:
    logs = sorted(log_dir.glob("placements_*.txt"), key=lambda p: p.stat().st_mtime)
    if not logs:
        sys.exit(f"No placement logs in {log_dir}; run sim.py first.")
    return logs[-1]


def read_log(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Return (placements, teams in seed order). placements has one row per simulation
    and columns place_1 ... place_6 holding team names."""
    seeds: dict[int, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            if line.startswith("# seeds:"):
                for item in line.removeprefix("# seeds:").split(","):
                    seed, name = item.strip().split("=", 1)
                    seeds[int(seed)] = name
    placements = pd.read_csv(path, comment="#")
    if placements.empty:
        sys.exit(f"{path} has no simulations in it.")
    if seeds:
        order = [seeds[s] for s in sorted(seeds)]
    else:  # older logs without a seeds line: fall back to alphabetical
        order = sorted(pd.unique(placements.filter(like="place_").values.ravel()))
    return placements, order


def place_percentages(placements: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    """Percent of simulations each team finished in each place: rows teams, columns 1-6."""
    place_cols = [c for c in placements.columns if c.startswith("place_")]
    pct = pd.DataFrame({int(c.removeprefix("place_")):
                        placements[c].value_counts(normalize=True) * 100
                        for c in place_cols})
    return pct.reindex(teams).fillna(0.0)


def style_axis(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)


def label_bars(ax, bars, values, fontsize=9) -> None:
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.1f}%",
                ha="center", va="bottom", fontsize=fontsize, color=INK)


def plot_win(pct: pd.DataFrame, n: int, out: Path) -> None:
    import matplotlib.pyplot as plt

    win = pct[1].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(win.index, win.values, width=0.6, color=BAR, zorder=2)
    label_bars(ax, bars, win.values)
    ax.set_ylim(0, max(win.max() * 1.15, 1))
    ax.set_ylabel("Chance to win (%)", color=INK_2, fontsize=9)
    style_axis(ax)
    ax.set_title(f"Chance to win the league ({n:,} simulations)", loc="left",
                 fontsize=12, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def plot_places(pct: pd.DataFrame, n: int, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    ymax = max(pct.values.max() * 1.18, 1)
    ordinal = {1: "1st", 2: "2nd", 3: "3rd"}
    for place, ax in zip(pct.columns, axes.flat):
        bars = ax.bar(pct.index, pct[place].values, width=0.6, color=BAR, zorder=2)
        label_bars(ax, bars, pct[place].values, fontsize=8)
        ax.set_ylim(0, ymax)
        ax.set_title(f"{ordinal.get(place, f'{place}th')} place", loc="left",
                     fontsize=10, color=INK)
        ax.tick_params(axis="x", labelrotation=30)
        style_axis(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Chance (%)", color=INK_2, fontsize=9)
    fig.suptitle(f"Chance of each finishing place ({n:,} simulations)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def final_matchups(placements: pd.DataFrame, teams: list[str]) -> pd.Series:
    """Percent of simulations each championship matchup happened, most likely first.
    A matchup is the 1st- and 2nd-place teams, written higher seed first ("A vs B")."""
    seed = {name: i for i, name in enumerate(teams)}
    matchups = [" vs ".join(sorted(pair, key=seed.get))
                for pair in zip(placements.place_1, placements.place_2)]
    return pd.Series(matchups).value_counts(normalize=True) * 100


def plot_finals(finals: pd.Series, n: int, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(finals) + 1.4))
    bars = ax.barh(finals.index[::-1], finals.values[::-1], height=0.6, color=BAR, zorder=2)
    for bar, v in zip(bars, finals.values[::-1]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {v:.1f}%",
                ha="left", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, finals.max() * 1.15)
    ax.set_xlabel("Chance (%)", color=INK_2, fontsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(INK_2)
    ax.set_title(f"Chance of each championship matchup ({n:,} simulations)", loc="left",
                 fontsize=12, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", type=Path, help="placement log (default: most recent)")
    ap.add_argument("--show", action="store_true", help="open the charts in a window too")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log = args.log or latest_log()
    placements, teams = read_log(log)
    pct = place_percentages(placements, teams)
    n = len(placements)
    print(f"Read {n:,} simulations from {log}")
    print(pct.round(1).to_string())

    FIG_DIR.mkdir(exist_ok=True)
    win_out = FIG_DIR / f"{log.stem}_win.png"
    places_out = FIG_DIR / f"{log.stem}_places.png"
    plot_win(pct, n, win_out)
    plot_places(pct, n, places_out)
    finals = final_matchups(placements, teams)
    finals_out = FIG_DIR / f"{log.stem}_finals.png"
    plot_finals(finals, n, finals_out)
    print("\nChampionship matchups (%):")
    print(finals.round(1).to_string())
    print(f"Saved {win_out}\nSaved {places_out}\nSaved {finals_out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
