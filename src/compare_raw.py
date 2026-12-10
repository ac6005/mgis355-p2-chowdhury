"""Check a fresh download against the files the project was built from.

    python src/compare_raw.py raw ~/Downloads

Compares the columns StarWatch uses. Prints what matches and what differs.
"""
import sys
from pathlib import Path
import pandas as pd

new, old = Path(sys.argv[1]), Path(sys.argv[2]).expanduser()
cols = ["SEASON", "PLAYER_ID", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "WL", "MIN"]
a = pd.read_csv(old / "player_gamelogs.csv", usecols=cols, dtype={"GAME_ID": str})
b = pd.read_csv(new / "player_gamelogs.csv", usecols=cols, dtype={"GAME_ID": str})
for df in (a, b):
    df["GAME_ID"] = df.GAME_ID.str.zfill(10)
    df["GAME_DATE"] = pd.to_datetime(df.GAME_DATE).dt.date
key = ["PLAYER_ID", "GAME_ID"]
m = a.merge(b, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
print(f"game logs: old {len(a):,} rows, new {len(b):,} rows")
print(f"  only in old: {(m._merge == 'left_only').sum():,}  only in new: {(m._merge == 'right_only').sum():,}")
both = m[m._merge == "both"]
print(f"  minutes differ on {(both.MIN_old.round() != both.MIN_new.round()).sum():,} shared rows")

aw_cols = ["PERSON_ID", "DESCRIPTION", "SEASON"]
x = pd.read_csv(old / "star_awards.csv", usecols=aw_cols).drop_duplicates()
y = pd.read_csv(new / "star_awards.csv", usecols=aw_cols).drop_duplicates()
mm = x.merge(y, how="outer", indicator=True)
print(f"awards: old {len(x)}, new {len(y)}, only in old {(mm._merge == 'left_only').sum()}, "
      f"only in new {(mm._merge == 'right_only').sum()}")
def stars(aw):
    aw = aw.assign(Y=aw.SEASON.str[:4].astype(int))
    out = set()
    for y in range(2014, 2026):
        ids = aw[(aw.Y >= y - 3) & (aw.Y <= y - 1)].PERSON_ID.unique()
        out |= {(y, i) for i in ids}
    return out
s_old, s_new = stars(x), stars(y)
print(f"star-seasons under the 3-prior-seasons rule: old {len(s_old)}, new {len(s_new)}, "
      f"same: {s_old == s_new}")
print("If game logs and star-seasons both match, data/star_games.csv rebuilds identically.")
