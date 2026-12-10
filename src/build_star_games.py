"""Build the StarWatch dataset: one row per star player per scheduled team game.

    python src/build_star_games.py raw data/star_games.csv

Writes data/star_games.csv, data/team_games.csv, data/star_rank.csv and data/next_season_stars.csv (no names).

Steps:
1. Load player game logs (only players who appeared are in the file -> missed games are invisible).
2. Rebuild every team's schedule from the logs (each team-game has at least one player row).
3. Define stars like the NBA Player Participation Policy: All-Star or All-NBA in any of the
   3 prior seasons.
4. For each star-season, assign every team game to the team he belonged to on that date,
   then mark whether he appeared at all (APPEARED, the target) and whether he played 10+ minutes
   (PLAYED_10, an alternative target that was checked and not used).
"""
import sys
import pandas as pd
import numpy as np

DATA = sys.argv[1] if len(sys.argv) > 1 else "raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/star_games.csv"

logs = pd.read_csv(f"{DATA}/player_gamelogs.csv", dtype={"GAME_ID": str})
logs["GAME_DATE"] = pd.to_datetime(logs["GAME_DATE"])
awards = pd.read_csv(f"{DATA}/star_awards.csv")

# --- 2. team schedules -------------------------------------------------------
sched = (logs[["SEASON", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "WL"]]
         .drop_duplicates(["TEAM_ID", "GAME_ID"]).sort_values(["TEAM_ID", "GAME_DATE"]))
sched["HOME"] = sched["MATCHUP"].str.contains(" vs. ").astype(int)

# --- 3. stars ----------------------------------------------------------------
awards["SEASON_START"] = awards["SEASON"].str[:4].astype(int)
honored = awards[awards["DESCRIPTION"].isin(["NBA All-Star", "All-NBA"])]
seasons = sorted(logs["SEASON"].unique())
star_rows = []
for s in seasons:
    y = int(s[:4])
    ids = honored[(honored.SEASON_START >= y - 3) & (honored.SEASON_START <= y - 1)]["PERSON_ID"].unique()
    star_rows += [(s, pid) for pid in ids]
stars = pd.DataFrame(star_rows, columns=["SEASON", "PLAYER_ID"])

# --- 4. star x team-game rows -----------------------------------------------
apps = logs.merge(stars, on=["SEASON", "PLAYER_ID"])
out = []
for (s, pid), g in apps.groupby(["SEASON", "PLAYER_ID"]):
    g = g.sort_values("GAME_DATE")
    # team stints in order of appearance
    stints = []
    for tid, gg in g.groupby((g["TEAM_ID"] != g["TEAM_ID"].shift()).cumsum()):
        stints.append((gg["TEAM_ID"].iloc[0], gg["GAME_DATE"].min(), gg["GAME_DATE"].max()))
    # Trade dates are not in the data. Games between a star's last appearance for one team
    # and his first appearance for the next can't be assigned to either team, so they are
    # dropped. First stint starts at season start; last stint runs to season end.
    for i, (tid, first, last) in enumerate(stints):
        start = pd.Timestamp.min if i == 0 else first
        end = pd.Timestamp.max if i == len(stints) - 1 else last
        tg = sched[(sched.SEASON == s) & (sched.TEAM_ID == tid) &
                   (sched.GAME_DATE >= start) & (sched.GAME_DATE <= end)]
        out.append(tg.assign(PLAYER_ID=pid))
rows = pd.concat(out, ignore_index=True)

# --- 5. roster moves the logs cannot see ------------------------------------------
# A star who joined a team before his first appearance, or left after his last one, without
# appearing for the other team, would otherwise get fake "sat" rows for games he was not on the
# roster for. These six cases were found by audit and checked against public transaction dates
# (the dates are in the comments below and in verification.md). Rows outside them are dropped.
#   (PLAYER_ID, SEASON, TEAM, on roster from, on roster until)
ROSTER_FIXES = [
    (2546,   "2018-19", "HOU", None,         "2019-01-21"),  # traded away 2019-01-22, never played again that season
    (2546,   "2019-20", "POR", "2019-11-19", None),          # signed 2019-11-19 after a year out of the league
    (202689, "2022-23", "DAL", "2022-11-29", "2023-01-05"),  # signed 2022-11-29, waived 2023-01-06
    (202738, "2019-20", "WAS", None,         "2020-02-05"),  # traded at deadline 2020-02-06, then waived
    (201935, "2023-24", "LAC", "2023-10-31", None),          # traded in 2023-10-31
    (203076, "2025-26", "DAL", None,         "2026-02-03"),  # traded away 2026-02-04, did not play for new team
]
for pid, season, team, start, end in ROSTER_FIXES:
    m = (rows.PLAYER_ID == pid) & (rows.SEASON == season) & (rows.TEAM_ABBREVIATION == team)
    off = pd.Series(False, index=rows.index)
    if start: off |= rows.GAME_DATE < pd.Timestamp(start)
    if end:   off |= rows.GAME_DATE > pd.Timestamp(end)
    print(f"roster fix {pid} {season} {team}: dropped {int((m & off).sum())} rows")
    rows = rows[~(m & off)]
played = apps[["PLAYER_ID", "GAME_ID", "MIN"]]
rows = rows.merge(played, on=["PLAYER_ID", "GAME_ID"], how="left")
rows["APPEARED"] = rows["MIN"].notna().astype(int)
rows["PLAYED_10"] = (rows["MIN"].fillna(0) >= 10).astype(int)
# no names are written: the course's data rule bans any column that identifies a real person
rows = rows.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)
rows.to_csv(OUT, index=False)
print(f"wrote {len(rows):,} rows to {OUT}")

# one row per team per game: the schedules every feature is built from
team_out = str(OUT).replace("star_games.csv", "team_games.csv")
tg = sched.drop(columns="HOME").sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"])
tg.assign(GAME_DATE=tg.GAME_DATE.dt.strftime("%Y-%m-%d")).to_csv(team_out, index=False)
print(f"wrote {len(tg):,} team-games to {team_out}")

# --- 6. who is each team's biggest star? -------------------------------------------
# Used only to pick one star per team in the app and to report results for those stars (not a model input).
# HONORS = All-Star + All-NBA selections in the 3 seasons before this one (the league's own verdict, and the
# same window that makes him a star). LAST_PRA = points + rebounds + assists per game last season, across every
# team he played for; it breaks ties. Both are known before the season starts. No names.
sel = honored.drop_duplicates(["PERSON_ID", "SEASON_START", "DESCRIPTION"])
logs["PRA"] = logs["PTS"] + logs["REB"] + logs["AST"]
pra = logs.groupby(["PLAYER_ID", "SEASON"])["PRA"].mean().to_dict()
prev = {s: seasons[i - 1] for i, s in enumerate(seasons) if i}
rank = stars.copy()
y = rank.SEASON.str[:4].astype(int)
rank["HONORS"] = [int(((sel.PERSON_ID == p) & sel.SEASON_START.between(yy - 3, yy - 1)).sum())
                  for p, yy in zip(rank.PLAYER_ID, y)]
rank["LAST_PRA"] = [round(float(pra.get((p, prev.get(s)), np.nan)), 2) for p, s in zip(rank.PLAYER_ID, rank.SEASON)]
rank_out = str(OUT).replace("star_games.csv", "star_rank.csv")
rank.sort_values(["SEASON", "PLAYER_ID"]).to_csv(rank_out, index=False)
print(f"wrote {len(rank):,} star-seasons to {rank_out}")

# --- 7. the season after the data: who the stars are going into it ----------------
# Stars = All-Star or All-NBA in the last 3 seasons of data, with the same HONORS and LAST_PRA as star_rank.csv.
# Their current teams come from this season's rosters (src/build_current.py), so offseason moves are counted.
last = seasons[-1]
nxt = f"{int(last[:4]) + 1}-{str(int(last[:4]) + 2)[2:]}"
ny = int(nxt[:4])
sel_ids = sel[sel.SEASON_START.between(ny - 3, ny - 1)]
nx = sel_ids.groupby("PERSON_ID").size().rename("HONORS").reset_index().rename(columns={"PERSON_ID": "PLAYER_ID"})
nx["LAST_PRA"] = [round(float(pra.get((p, last), np.nan)), 2) for p in nx.PLAYER_ID]
nx.insert(0, "SEASON", nxt)
nx_out = str(OUT).replace("star_games.csv", "next_season_stars.csv")
nx.sort_values("PLAYER_ID").to_csv(nx_out, index=False)
print(f"wrote {len(nx)} {nxt} stars to {nx_out}")
