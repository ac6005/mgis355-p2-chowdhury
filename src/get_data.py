"""Download the raw NBA.com stats files StarWatch is built from.

Uses nba_api (https://github.com/swar/nba_api), an open-source Python client for the public
stats.nba.com endpoints. Two endpoints:
  - PlayerGameLogs : every player's regular-season game log, 2014-15 to 2025-26
  - PlayerAwards   : each player's award history (we keep All-Star and All-NBA only)

Run once from the repo root:
    pip install nba_api pandas
    python src/get_data.py raw

It writes raw/player_gamelogs.csv and raw/star_awards.csv. These raw files contain player
names, so they are NOT committed (see .gitignore). Everything in data/ is built from them
by src/build_star_games.py and has no names.

The awards step makes about 1,600 requests with a pause between each, so it takes ~20-30 minutes.
NBA.com's terms limit use to non-commercial purposes with credit; this is a class project.
"""
import sys
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import playerawards, playergamelogs

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "raw")
OUT.mkdir(exist_ok=True)
SEASONS = [f"{y}-{str(y + 1)[2:]}" for y in range(2014, 2026)]   # 2014-15 ... 2025-26
PAUSE = 0.7                                                       # be polite to the server


def get(call, tries=4):
    for i in range(tries):
        try:
            return call()
        except Exception as e:                                    # timeouts happen; back off and retry
            print(f"  retry {i + 1}: {e}")
            time.sleep(5 * (i + 1))
    raise RuntimeError("request kept failing")


# 1. game logs, one season at a time
logs = []
for s in SEASONS:
    df = get(lambda: playergamelogs.PlayerGameLogs(season_nullable=s,
                                                   season_type_nullable="Regular Season").get_data_frames()[0])
    df.insert(0, "SEASON", s)
    logs.append(df)
    print(f"{s}: {len(df):,} player-game rows")
    time.sleep(PAUSE)
logs = pd.concat(logs, ignore_index=True)
logs = logs.drop(columns=[c for c in logs.columns if c.endswith("_RANK")], errors="ignore")
logs.to_csv(OUT / "player_gamelogs.csv", index=False)

# 2. awards for every player who appears in the logs; keep All-Star and All-NBA
keep = {"NBA All-Star", "All-NBA"}
rows = []
ids = sorted(logs.PLAYER_ID.unique())
for i, pid in enumerate(ids, 1):
    a = get(lambda: playerawards.PlayerAwards(player_id=pid).get_data_frames()[0])
    if len(a):
        rows.append(a[a.DESCRIPTION.isin(keep)])
    if i % 100 == 0:
        print(f"awards: {i}/{len(ids)} players")
    time.sleep(PAUSE)
awards = pd.concat(rows, ignore_index=True)
awards = awards[["PERSON_ID", "FIRST_NAME", "LAST_NAME", "DESCRIPTION", "ALL_NBA_TEAM_NUMBER", "SEASON"]]
awards.to_csv(OUT / "star_awards.csv", index=False)
print(f"done: {len(logs):,} game-log rows, {len(awards):,} award rows for {awards.PERSON_ID.nunique()} players")
