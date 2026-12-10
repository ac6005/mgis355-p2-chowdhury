"""Download this season's NBA.com data for the app's "game coming up" tab (a one-time snapshot, not a live feed).

    pip install nba_api pandas
    python src/get_current.py raw/current            # a fresh download (run it again to move the games forward)
    python src/get_current.py raw/current --resume   # finish a download that stopped partway, keeping what it got

Writes three raw files (not committed; the game log has player names):
  - player_gamelogs.csv : every player's regular-season games so far this season (PlayerGameLogs)
  - schedule.json       : the full season schedule, played and upcoming games, with arenas (NBA.com's schedule file)
  - rosters.csv         : each team's current roster, player and team IDs only (CommonTeamRoster)
and as_of.txt, the day the game logs were downloaded (--resume keeps it, so a download finished on a later day
keeps the date of its results). src/build_current.py turns them into data/upcoming_games.csv (no names).
Takes about a minute. NBA.com's terms limit use to non-commercial purposes with credit; this is a class project.
"""
import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from nba_api.stats.endpoints import commonteamroster, playergamelogs
from nba_api.stats.static import teams

SEASON = "2026-27"
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
RESUME = "--resume" in sys.argv
OUT = Path(ARGS[0] if ARGS else "raw/current")
OUT.mkdir(parents=True, exist_ok=True)
PAUSE = 0.7


def get(call, tries=4):
    for i in range(tries):
        try:
            return call()
        except Exception as e:                                    # timeouts happen; back off and retry
            print(f"  retry {i + 1}: {e}")
            time.sleep(5 * (i + 1))
    raise RuntimeError("request kept failing")


# 1. this season's game logs so far
if not (RESUME and (OUT / "player_gamelogs.csv").exists()):
    logs = get(lambda: playergamelogs.PlayerGameLogs(season_nullable=SEASON,
                                                     season_type_nullable="Regular Season").get_data_frames()[0])
    logs.insert(0, "SEASON", SEASON)
    logs = logs.drop(columns=[c for c in logs.columns if c.endswith("_RANK")], errors="ignore")
    logs.to_csv(OUT / "player_gamelogs.csv", index=False)
    (OUT / "as_of.txt").write_text(date.today().isoformat())   # the snapshot's date = the day the results were downloaded
if not (OUT / "as_of.txt").exists():                            # logs from an older run of this script
    (OUT / "as_of.txt").write_text(date.fromtimestamp((OUT / "player_gamelogs.csv").stat().st_mtime).isoformat())
as_of = (OUT / "as_of.txt").read_text().strip()
logs = pd.read_csv(OUT / "player_gamelogs.csv")
print(f"game logs: {len(logs):,} player-game rows, last game {logs.GAME_DATE.max()}")


# 2. the full schedule (played and upcoming games, with arenas and neutral-site flags)
def schedule_from_stats():
    from nba_api.stats.endpoints import scheduleleaguev2
    return scheduleleaguev2.ScheduleLeagueV2(league_id="00", season=SEASON).get_dict()


def schedule_from_cdn():
    url = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                             "Chrome/131.0 Safari/537.36", "Referer": "https://www.nba.com/",
               "Origin": "https://www.nba.com", "Accept": "application/json"}
    r = requests.get(url, headers=headers, timeout=30)
    r.raise_for_status()
    return r.json()


if not (RESUME and (OUT / "schedule.json").exists()):
    sched = None
    for source in (schedule_from_stats, schedule_from_cdn):
        try:
            sched = source()
            if sched["leagueSchedule"]["gameDates"]:
                break
        except Exception as e:
            print(f"  schedule from {source.__name__} failed: {e!r}")
            sched = None
    if sched is None:
        raise SystemExit("Could not download the schedule from NBA.com. Copy this message to Claude.")
    (OUT / "schedule.json").write_text(json.dumps(sched))
sched = json.loads((OUT / "schedule.json").read_text())
print(f"schedule: season {sched['leagueSchedule']['seasonYear']}, {len(sched['leagueSchedule']['gameDates'])} dates")

# 3. current rosters (IDs only), so stars traded or signed since last season count for their new team
rows = []
for t in teams.get_teams():
    r = get(lambda: commonteamroster.CommonTeamRoster(team_id=t["id"], season=SEASON).get_data_frames()[0])
    rows.append(pd.DataFrame({"TEAM_ID": t["id"], "TEAM_ABBREVIATION": t["abbreviation"], "PLAYER_ID": r.PLAYER_ID}))
    time.sleep(PAUSE)
pd.concat(rows, ignore_index=True).to_csv(OUT / "rosters.csv", index=False)
print(f"rosters: {sum(len(r) for r in rows)} players on 30 teams")

print(f"done: data as of {as_of}")
