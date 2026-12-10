"""Exploratory: replay the test seasons one week at a time.

For each star and each week, take his team's real home games 14-21 days ahead. Every feature is
recomputed as of the buying day (history before that day, win % before that day; schedule facts are known), so
nothing from after the buying day is used. Returns one row per decision.
"""
import numpy as np
import pandas as pd


def replay(d, team_games, model, features, fill, seasons):
    tg = team_games.copy()
    tg["GAME_DATE"] = pd.to_datetime(tg.GAME_DATE)
    tg["W"] = (tg.WL == "W").astype(int)
    wins = {k: (g.GAME_DATE.values, g.W.values) for k, g in tg.sort_values("GAME_DATE").groupby(["SEASON", "TEAM_ID"])}

    def wp(season, team, day):
        if (season, team) not in wins:
            return 0.5
        dt, w = wins[(season, team)]
        i = np.searchsorted(dt, np.datetime64(day), side="left")
        return w[:i].mean() if i >= 5 else 0.5

    rows = []
    sub = d[d.SEASON.isin(seasons)].copy()
    sub["GAME_DATE"] = pd.to_datetime(sub.GAME_DATE)
    for (season, pid), g in sub.groupby(["SEASON", "PLAYER_ID"]):
        g = g.sort_values("GAME_DATE")
        dates, sat = g.GAME_DATE.values, g.SAT.values
        for day in pd.date_range(g.GAME_DATE.min() - pd.Timedelta(days=14), g.GAME_DATE.max(), freq="7D"):
            cand = g[(g.HOME == 1) & (g.GAME_DATE >= day + pd.Timedelta(days=14)) & (g.GAME_DATE < day + pd.Timedelta(days=21))]
            if len(cand) < 2:
                continue
            k = np.searchsorted(dates, np.datetime64(day), side="left")
            past = sat[:k]
            streak = 0
            for v in past[::-1]:
                if v == 1:
                    streak += 1
                else:
                    break
            f = cand[features].copy()
            f["MISSED"], f["STREAK"], f["RATE"] = past.sum(), streak, (past.mean() if k else fill)
            f["TEAM_WP"] = [wp(season, t, day) for t in cand.TEAM_ID]
            f["OPP_WP"] = [wp(season, o, day) for o in cand.OPP_ID]
            p = model.predict_proba(f[features])[:, 1]
            y = cand.SAT.values
            rows.append(dict(season=season, player=pid, day=day, options=len(cand), out_now=streak > 0,
                             random_pick_sat=y.mean(), model_pick_sat=y[np.argmin(p)], model_worst_sat=y[np.argmax(p)],
                             risk_of_best=p.min(), risk_gap=p.max() - p.min()))
    return pd.DataFrame(rows)
