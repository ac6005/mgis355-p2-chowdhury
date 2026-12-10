"""Leakage test, two parts. Run from the repo root: python src/leak_test.py
1. The 14-day cutoff: flip every outcome from a game's cutoff day on (the star's games and every team result).
   No feature of that game may change.
2. Upcoming games, built the way the app builds them (every result before the download day: days=0, as_of):
   pretend the data was downloaded on a past day, flip every outcome from that day on, and check that no feature
   of any later game in that season changes."""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from features import build_table, FEATURES
raw = pd.read_csv('data/team_games.csv', dtype={'GAME_ID': str}, parse_dates=['GAME_DATE'])
sg = pd.read_csv('data/star_games.csv', dtype={'GAME_ID': str}, parse_dates=['GAME_DATE'])
FILL, FILL_MIN = 0.2, 33.0
base = build_table(sg, raw, fill=FILL, fill_min=FILL_MIN).set_index(['PLAYER_ID', 'GAME_ID'])
rng = np.random.default_rng(1); bad = 0
picks = sg.sample(40, random_state=3)
for _, r in picks.iterrows():
    cut = r.GAME_DATE - pd.Timedelta(days=14)
    s2 = sg.copy(); raw2 = raw.copy()
    m = (s2.PLAYER_ID == r.PLAYER_ID) & (s2.SEASON == r.SEASON) & (s2.GAME_DATE >= cut)
    s2.loc[m, 'APPEARED'] = 1 - s2.loc[m, 'APPEARED']                      # flip his outcomes from cutoff day on
    w = raw2.GAME_DATE >= cut
    raw2.loc[w, 'WL'] = raw2.loc[w, 'WL'].map({'W': 'L', 'L': 'W'})       # flip every result from cutoff day on
    new = build_table(s2, raw2, fill=FILL, fill_min=FILL_MIN).set_index(['PLAYER_ID', 'GAME_ID'])
    a = base.loc[(r.PLAYER_ID, r.GAME_ID), FEATURES].astype(float); b = new.loc[(r.PLAYER_ID, r.GAME_ID), FEATURES].astype(float)
    if not np.allclose(a, b): bad += 1; print('CHANGED', r.PLAYER_ID, r.GAME_ID, list(a.index[~np.isclose(a, b)]))
print(f'perturbation test: {40-bad}/40 rows unchanged when the future (from the cutoff day on) is flipped')

# 2. upcoming games: nothing on or after the download day (as_of) may reach any game's inputs
bad2 = checked = 0
for as_of in ["2017-12-10", "2020-01-15", "2022-11-20", "2024-02-01", "2025-12-10"]:
    a = pd.Timestamp(as_of)
    base2 = build_table(sg, raw, fill=FILL, fill_min=FILL_MIN, as_of=as_of, days=0).set_index(['PLAYER_ID', 'GAME_ID'])
    s2 = sg.copy(); raw2 = raw.copy()
    s2.loc[s2.GAME_DATE >= a, 'APPEARED'] = 1 - s2.loc[s2.GAME_DATE >= a, 'APPEARED']
    raw2.loc[raw2.GAME_DATE >= a, 'WL'] = raw2.loc[raw2.GAME_DATE >= a, 'WL'].map({'W': 'L', 'L': 'W'})
    new2 = build_table(s2, raw2, fill=FILL, fill_min=FILL_MIN, as_of=as_of, days=0).set_index(['PLAYER_ID', 'GAME_ID'])
    season = base2.loc[base2.GAME_DATE >= a].sort_values('GAME_DATE').SEASON.iloc[0]   # the season being played
    later = base2.index[(base2.GAME_DATE >= a) & (base2.SEASON == season)]
    diff = ~np.isclose(base2.loc[later, FEATURES].astype(float), new2.loc[later, FEATURES].astype(float)).all(axis=1)
    checked += len(later); bad2 += int(diff.sum())
    print(f'download day {as_of}: {len(later):,} later star-games in {season}, {int(diff.sum())} changed')
print(f'download-day test: {checked - bad2:,}/{checked:,} later star-games unchanged when everything from the download day on is flipped')
