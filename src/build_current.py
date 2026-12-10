"""Build the app's upcoming games: every star's chance inputs for games 10-14 days after the data was downloaded.

    python src/get_current.py raw/current      # this season's NBA.com data (once; about a minute)
    python src/build_current.py raw/current    # writes data/upcoming_games.csv (no names)

This season is treated exactly like the seasons the model learned from: the same star rows (one per star per team
game, assigned by team stint), the same schedule features, and the same build_table code. The only difference is
the cutoff: each game's inputs use every result before the download day (nothing after it is known), so a game 10
days out has 10-day-old inputs. The window was decided on the validation season (model.ipynb, "How far ahead";
results/lead_time.csv): fresher inputs than the 14 days it learned from did not hurt the model, so none are thrown
away, but with 17- and 21-day-old inputs its edge over the combined rule fell under the model card's 5% bar.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURES, build_table  # noqa: E402

WINDOW = (10, 14)          # days after the download, chosen on validation (see the docstring)


def team_rows_from_logs(logs):
    """Played games, one row per team per game, in the same form as data/team_games.csv."""
    t = (logs[["SEASON", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "WL"]]
         .drop_duplicates(["TEAM_ID", "GAME_ID"]).copy())
    t["GAME_DATE"] = pd.to_datetime(t.GAME_DATE).dt.normalize()
    return t[t.GAME_ID.str.startswith("002")]


def future_rows_from_schedule(sched, season, as_of, played_ids):
    """Regular-season games not played yet, one row per team, with NBA.com's MATCHUP wording
    ("HOME vs. AWAY" / "AWAY @ HOME"; a neutral site gets "@" on both sides, as NBA.com's logs do)."""
    rows = []
    for day in sched["leagueSchedule"]["gameDates"]:
        for g in day["games"]:
            gid = str(g["gameId"])
            if not gid.startswith("002") or gid in played_ids:
                continue
            date = pd.Timestamp(str(g.get("gameDateEst") or day["gameDate"])[:10])
            if date < pd.Timestamp(as_of):
                continue                                   # postponed or not final yet before the download day
            h, a = g["homeTeam"], g["awayTeam"]
            if not h.get("teamId") or not a.get("teamId"):
                continue                                   # NBA Cup knockout slots not set yet
            neutral = bool(g.get("isNeutral", False))
            hc, ac = h["teamTricode"], a["teamTricode"]
            rows.append([season, int(h["teamId"]), hc, gid, date, f"{hc} @ {ac}" if neutral else f"{hc} vs. {ac}", None])
            rows.append([season, int(a["teamId"]), ac, gid, date, f"{ac} @ {hc}", None])
    return pd.DataFrame(rows, columns=["SEASON", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "WL"])


def star_rows(logs, team_games, stars, rosters, season, as_of):
    """One row per star per team game, by team stint, the way src/build_star_games.py builds past seasons:
    the first stint starts at the season's start, the last runs to its end, and games between a star's last game
    for one team and his first for the next are left out. A star on no roster now is left out (released or
    retired: his team is unknown). A star on a roster who hasn't played this season counts for that team from the
    season's start (hurt since then); one who has played, but not yet for his current team, counts for it from the
    download day on, since the gap between his last game and the move can't be assigned to either team."""
    apps = logs[logs.PLAYER_ID.isin(stars) & logs.GAME_ID.str.startswith("002")].copy()
    apps["GAME_DATE"] = pd.to_datetime(apps.GAME_DATE).dt.normalize()
    roster = rosters.drop_duplicates("PLAYER_ID").set_index("PLAYER_ID").TEAM_ID
    out = []
    for pid in stars:
        g = apps[apps.PLAYER_ID == pid].sort_values("GAME_DATE")
        stints = [(gg.TEAM_ID.iloc[0], gg.GAME_DATE.min(), gg.GAME_DATE.max())
                  for _, gg in g.groupby((g.TEAM_ID != g.TEAM_ID.shift()).cumsum())]
        now = roster.get(pid)
        if now is None:
            continue                                       # on no roster now: released or retired, team unknown
        if not stints:
            stints = [(now, pd.Timestamp.min, pd.Timestamp.max)]
        elif stints[-1][0] != now:
            stints.append((now, pd.Timestamp(as_of), pd.Timestamp.max))
        for i, (tid, first, last) in enumerate(stints):
            start = pd.Timestamp.min if i == 0 else first
            end = pd.Timestamp.max if i == len(stints) - 1 else last
            tg = team_games[(team_games.TEAM_ID == tid) & (team_games.GAME_DATE >= start) & (team_games.GAME_DATE <= end)]
            out.append(tg.assign(PLAYER_ID=pid))
    cols = ["SEASON", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "WL", "HOME",
            "PLAYER_ID", "MIN", "APPEARED", "PLAYED_10"]
    if not out:
        return pd.DataFrame(columns=cols)
    rows = pd.concat(out, ignore_index=True)
    rows["HOME"] = rows.MATCHUP.str.contains(" vs. ").astype(int)
    rows = rows.merge(apps[["PLAYER_ID", "GAME_ID", "MIN"]], on=["PLAYER_ID", "GAME_ID"], how="left")
    rows["APPEARED"] = rows.MIN.notna().astype(int)  # games not played yet count as 0, but no cutoff ever reaches them
    rows["PLAYED_10"] = (rows.MIN.fillna(0) >= 10).astype(int)
    return rows[cols]


def upcoming(star_games, team_games, star_rank, cur_star_games, cur_team_games, cur_rank, as_of, fill):
    """build_table over every season plus this one, then this season's games in the window."""
    sg = pd.concat([star_games, cur_star_games.assign(GAME_DATE=cur_star_games.GAME_DATE.dt.strftime("%Y-%m-%d"))],
                   ignore_index=True)
    tg = pd.concat([team_games, cur_team_games.assign(GAME_DATE=cur_team_games.GAME_DATE.dt.strftime("%Y-%m-%d"))],
                   ignore_index=True)
    d = build_table(sg, tg, fill=fill["RATE"], fill_min=fill["LAST_MIN"],
                    rank=pd.concat([star_rank, cur_rank], ignore_index=True), as_of=as_of, days=0)
    season = cur_star_games.SEASON.iloc[0]
    days = (d.GAME_DATE - pd.Timestamp(as_of)).dt.days
    return d[(d.SEASON == season) & days.between(*WINDOW)].assign(AS_OF=pd.Timestamp(as_of).strftime("%Y-%m-%d"),
                                                                   DAYS_OUT=days)


if __name__ == "__main__":
    import joblib
    RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "raw/current")
    as_of = (RAW / "as_of.txt").read_text().strip()
    logs = pd.read_csv(RAW / "player_gamelogs.csv", dtype={"GAME_ID": str})
    sched = json.loads((RAW / "schedule.json").read_text())
    rosters = pd.read_csv(RAW / "rosters.csv")
    rank_next = pd.read_csv("data/next_season_stars.csv")
    season = rank_next.SEASON.iloc[0]
    assert (logs.SEASON == season).all(), "the game logs are for another season"

    played = team_rows_from_logs(logs)
    played = played[played.GAME_DATE < pd.Timestamp(as_of)]           # results known before the download day
    future = future_rows_from_schedule(sched, season, as_of, set(played.GAME_ID))
    cur_tg = pd.concat([played, future], ignore_index=True).sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"])
    cur_sg = star_rows(logs[pd.to_datetime(logs.GAME_DATE) < pd.Timestamp(as_of)], cur_tg,
                       list(rank_next.PLAYER_ID), rosters, season, as_of)

    bundle = joblib.load("model.joblib")
    star_rank = pd.read_csv("data/star_rank.csv")
    up = upcoming(pd.read_csv("data/star_games.csv", dtype={"GAME_ID": str}),
                  pd.read_csv("data/team_games.csv", dtype={"GAME_ID": str}),
                  star_rank, cur_sg, cur_tg, rank_next, as_of, bundle["fill"])
    # was he a star last season? (HAS_LAST = 0 can mean he wasn't one yet, or was one and missed the whole season)
    up["STAR_LAST_SEASON"] = up.PLAYER_ID.isin(star_rank[star_rank.SEASON == star_rank.SEASON.max()].PLAYER_ID).astype(int)
    keep = ["AS_OF", "SEASON", "GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "MATCHUP", "ARENA", "PLAYER_ID",
            "HONORS", "TOP", "N", "DAYS_OUT", "STAR_LAST_SEASON"] + FEATURES
    up = up[keep].sort_values(["GAME_DATE", "GAME_ID", "TEAM_ABBREVIATION", "TOP"], ascending=[True, True, True, False])
    up.assign(GAME_DATE=up.GAME_DATE.dt.strftime("%Y-%m-%d")).to_csv("data/upcoming_games.csv", index=False)
    ranges = pd.read_csv("results/train_ranges.csv", index_col=0)       # what the model for upcoming games has seen
    outside = [f"{f} ({int(((up[f] < ranges.loc[f, 'min']) | (up[f] > ranges.loc[f, 'max'])).sum())} rows)"
               for f in FEATURES if ((up[f] < ranges.loc[f, "min"]) | (up[f] > ranges.loc[f, "max"])).any()]
    print("every input is inside the range the model was trained on" if not outside else
          "WARNING, inputs outside the trained range: " + ", ".join(outside))
    print(f"data as of {as_of}: {len(played) // 2:,} games played, {len(future) // 2:,} still to play; "
          f"{up.GAME_ID.nunique()} games {WINDOW[0]}-{WINDOW[1]} days out with a star, "
          f"{up.PLAYER_ID.nunique()} stars on {up[up.TOP == 1].TEAM_ABBREVIATION.nunique()} teams "
          f"-> data/upcoming_games.csv")
