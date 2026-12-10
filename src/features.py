"""StarWatch features. In training, every feature uses only what was known CUTOFF_DAYS before tip-off
(games strictly before the cutoff day, plus the published schedule). For games that have not happened yet
(src/build_current.py), the app uses every result before the download day (days=0, as_of = the download day):
nothing on or after that day is known.

One row = one star x one scheduled team game. Target SAT = 1 if the star did not play at all.
"""
import numpy as np
import pandas as pd

CUTOFF_DAYS = 14
TRAIN_END, VAL_SEASON = "2021-22", "2022-23"   # test = 2023-24 onward

# Arena locations (lat, lon) for the travel feature. Approximate city centers are enough.
ARENA = {
    "ATL": (33.757, -84.396), "BOS": (42.366, -71.062), "CLE": (41.496, -81.688), "NOP": (29.949, -90.082),
    "CHI": (41.881, -87.674), "DAL": (32.790, -96.810), "DEN": (39.749, -105.008), "GSW": (37.768, -122.388),
    "HOU": (29.751, -95.362), "LAC": (34.043, -118.267), "LAL": (34.043, -118.267), "MIA": (25.781, -80.187),
    "MIL": (43.045, -87.917), "MIN": (44.980, -93.276), "BKN": (40.683, -73.975), "NYK": (40.751, -73.994),
    "ORL": (28.539, -81.384), "IND": (39.764, -86.156), "PHI": (39.901, -75.172), "PHX": (33.446, -112.071),
    "POR": (45.532, -122.667), "SAC": (38.580, -121.500), "SAS": (29.427, -98.438), "OKC": (35.463, -97.515),
    "TOR": (43.643, -79.379), "UTA": (40.768, -111.901), "MEM": (35.138, -90.051), "WAS": (38.898, -77.021),
    "DET": (42.341, -83.055), "CHA": (35.225, -80.839),
}

FEATURES = [
    "RATE", "MISSED", "STREAK", "LAST_RATE", "HAS_LAST", "LAST_MIN",  # star's own history
    "HOME", "REST", "B2B", "G7", "TRAVEL_MI", "GNUM", "MONTH",     # schedule
    "TEAM_WP", "OPP_WP",                                           # team strength at cutoff
]


def haversine(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 3959 * 2 * np.arcsin(np.sqrt(h))


def team_schedule(raw):
    """raw = one row per team per game: SEASON, TEAM_ID, TEAM_ABBREVIATION, GAME_ID, GAME_DATE, MATCHUP, WL
    (data/team_games.csv, or the raw player logs, which hold the same columns)."""
    s = (raw.drop_duplicates(["TEAM_ID", "GAME_ID"])
            [["SEASON", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MATCHUP", "WL"]]
            .sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True))
    s["IS_HOME"] = s.MATCHUP.str.contains(" vs. ")
    g = s.groupby(["SEASON", "TEAM_ID"])
    s["REST"] = g.GAME_DATE.diff().dt.days.fillna(7).clip(upper=7)
    s["GNUM"] = g.cumcount() + 1
    s["G7"] = g.GAME_DATE.transform(lambda d: d.apply(lambda x: ((d >= x - pd.Timedelta(days=7)) & (d < x)).sum()))
    # arena of each game = home team's arena
    home_abbr = s[s.IS_HOME].set_index("GAME_ID").TEAM_ABBREVIATION
    s["ARENA"] = s.GAME_ID.map(home_abbr)          # NaN for the few neutral-site games (Mexico City, Paris, ...)
    bubble = (s.SEASON == "2019-20") & (s.GAME_DATE >= "2020-07-01")
    s.loc[bubble, "ARENA"] = "ORL"                 # 2020 restart games were all played near Orlando
    s["PREV_ARENA"] = s.groupby(["SEASON", "TEAM_ID"]).ARENA.shift()

    def place(a, own):                             # neutral site: measured as if at the team's own arena
        return ARENA[a] if isinstance(a, str) else ARENA[own]
    s["TRAVEL_MI"] = [0.0 if pd.isna(p) else haversine(ARENA[p], place(a, t))   # first game, or after a neutral site: 0
                      for p, a, t in zip(s.PREV_ARENA, s.ARENA, s.TEAM_ABBREVIATION)]
    # opponent
    o = s[["GAME_ID", "TEAM_ID"]].merge(s[["GAME_ID", "TEAM_ID"]], on="GAME_ID")
    o = o[o.TEAM_ID_x != o.TEAM_ID_y].rename(columns={"TEAM_ID_x": "TEAM_ID", "TEAM_ID_y": "OPP_ID"})
    return s.merge(o, on=["GAME_ID", "TEAM_ID"], how="left")


def cutoffs(dates, days=CUTOFF_DAYS, as_of=None):
    """The cutoff day for each game: days before tip-off, but never later than as_of."""
    c = dates - np.timedelta64(days, "D")
    return c if as_of is None else np.minimum(c, np.datetime64(pd.Timestamp(as_of), "ns"))


def add_team_wp(d, sched, days=CUTOFF_DAYS, as_of=None):
    sched = sched.assign(W=(sched.WL == "W").astype(int), KEY=sched.SEASON + "_" + sched.TEAM_ID.astype(str))
    grp = {k: (v.GAME_DATE.values, v.W.values) for k, v in sched.sort_values("GAME_DATE").groupby("KEY")}

    def wp(season, team, cut):
        k = f"{season}_{team}"
        if k not in grp:
            return 0.5
        dt, w = grp[k]
        i = np.searchsorted(dt, cut, side="left")
        return w[:i].mean() if i >= 5 else 0.5       # fewer than 5 games: call it .500

    cut = cutoffs(d.GAME_DATE.values, days, as_of)
    d["TEAM_WP"] = [wp(s, t, x) for s, t, x in zip(d.SEASON, d.TEAM_ID, cut)]
    d["OPP_WP"] = [wp(s, t, x) for s, t, x in zip(d.SEASON, d.OPP_ID, cut)]
    return d


def star_history(gr, days=CUTOFF_DAYS, as_of=None):
    dt, s = gr.GAME_DATE.values, gr.SAT.values
    cut = cutoffs(dt, days, as_of)
    miss, n, streak = [], [], []
    for i in range(len(gr)):
        k = np.searchsorted(dt, cut[i], side="left")   # games strictly before the cutoff day
        miss.append(s[:k].sum()); n.append(k)
        c = 0
        for j in range(k - 1, -1, -1):
            if s[j] == 1: c += 1
            else: break
        streak.append(c)
    return pd.DataFrame({"MISSED": miss, "N": n, "STREAK": streak}, index=gr.index)


def build_table(star_games, team_games, fill=None, fill_min=None, rank=None, as_of=None, days=CUTOFF_DAYS):
    """fill = value used when a star has no history yet; defaults to the training-period sit rate.
    fill_min = minutes used when he has no last season; defaults to the training-period average.
    rank = data/star_rank.csv (selections and last-season points + rebounds + assists), used to flag
    each team's biggest star; without it the flag falls back to last-season minutes.
    as_of = the download date, for a season still being played (src/build_current.py); None for past seasons.
    days = how many days before tip-off the inputs are taken (14 in training; the app's upcoming games use 0 with as_of,
    i.e. every result before the download day)."""
    d = star_games.copy()
    d["GAME_DATE"] = pd.to_datetime(d.GAME_DATE)
    d["SAT"] = 1 - d.APPEARED
    team_games = team_games.copy()
    team_games["GAME_DATE"] = pd.to_datetime(team_games.GAME_DATE)
    sched = team_schedule(team_games)
    d = d.merge(sched[["TEAM_ID", "GAME_ID", "REST", "G7", "GNUM", "TRAVEL_MI", "OPP_ID", "ARENA"]],
                on=["TEAM_ID", "GAME_ID"], how="left")      # ARENA = home team's arena; blank for neutral-site games
    d["B2B"] = (d.REST == 1).astype(int)
    d["MONTH"] = d.GAME_DATE.dt.month
    d = d.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)
    hist = d.groupby(["PLAYER_ID", "SEASON"], group_keys=False)[["GAME_DATE", "SAT"]].apply(star_history, days=days, as_of=as_of)
    d = d.join(hist)
    avg = d[d.SEASON <= TRAIN_END].SAT.mean() if fill is None else fill   # training-period average only
    d["RATE"] = np.where(d.N >= 1, d.MISSED / d.N.clip(lower=1), avg)
    seasons = sorted(d.SEASON.unique()); prev = {s: seasons[i - 1] for i, s in enumerate(seasons) if i}
    last = d.groupby(["PLAYER_ID", "SEASON"]).SAT.mean()
    d["LAST_RATE"] = [last.get((p, prev.get(s)), np.nan) for p, s in zip(d.PLAYER_ID, d.SEASON)]
    d["HAS_LAST"] = d.LAST_RATE.notna().astype(int)
    d["LAST_RATE"] = d.LAST_RATE.fillna(avg)
    # his role last season: minutes per game in the games he played, across every team he played for that season.
    # A star who switched teams keeps last season's minutes but is counted for the team he plays for now.
    mpg = d[d.SAT == 0].groupby(["PLAYER_ID", "SEASON"]).MIN.mean()
    d["LAST_MIN"] = [mpg.get((p, prev.get(s)), np.nan) for p, s in zip(d.PLAYER_ID, d.SEASON)]
    avg_min = d[d.SEASON <= TRAIN_END].LAST_MIN.mean() if fill_min is None else fill_min
    d["LAST_MIN"] = d.LAST_MIN.fillna(avg_min)
    # biggest star in each team-game (not a model input; picks one star per team for the app and the results
    # reported for the stars fans most want to see): most All-Star + All-NBA selections in the 3 seasons before
    # this one; ties go to more points + rebounds + assists per game last season, then the lower player ID.
    if rank is not None:
        d = d.merge(rank[["SEASON", "PLAYER_ID", "HONORS", "LAST_PRA"]], on=["SEASON", "PLAYER_ID"], how="left")
        d["LAST_PRA_SORT"] = d.LAST_PRA.fillna(-1)
        keys = ["GAME_ID", "TEAM_ID", "HONORS", "LAST_PRA_SORT", "PLAYER_ID"]
        order = d.sort_values(keys, ascending=[True, True, False, False, True])
    else:
        order = d.sort_values(["GAME_ID", "TEAM_ID", "LAST_MIN", "PLAYER_ID"], ascending=[True, True, False, True])
    d["TOP"] = 0
    d.loc[order.groupby(["GAME_ID", "TEAM_ID"]).head(1).index, "TOP"] = 1
    d = add_team_wp(d, sched, days=days, as_of=as_of)
    return d


def training_fills(d):
    """The values build_table fills in when a star has no history yet: the sit rate and last-season minutes of the
    training seasons. Saved with the model so the app fills in exactly what the model saw."""
    t = d[d.SEASON <= TRAIN_END]
    return {"RATE": float(t.SAT.mean()), "LAST_MIN": float(t.loc[t.HAS_LAST == 1, "LAST_MIN"].mean())}


def split(d):
    return (d[d.SEASON <= TRAIN_END], d[d.SEASON == VAL_SEASON], d[d.SEASON > VAL_SEASON])
