"""Helpers used only by app.py (kept out of the notebook so the verification can use a different route)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent

def load_bundle():
    return joblib.load(ROOT / "model.joblib")


def load_tables():
    # round_trip: read every input back exactly as the notebook saved it, so live scores match the notebook's
    preds = pd.read_csv(ROOT / "results" / "test_predictions.csv", dtype={"GAME_ID": str}, parse_dates=["GAME_DATE"],
                        float_precision="round_trip")
    ranges = pd.read_csv(ROOT / "results" / "train_ranges.csv", index_col=0)
    return preds, ranges


def predict(bundle, feats: dict, which="model") -> float:
    """which = "model" (the tested model, for past games) or "deploy_model" (retrained on every season, for
    games that have not happened yet)."""
    return float(bundle[which].predict_proba(pd.DataFrame([feats])[bundle["features"]])[0, 1])


def pct(p):
    """The chance as a whole percent, rounded down, so the number shown always agrees with the verdict: at a 20% warning
    level, 19.6% shows as 19% (good bet), never as 20% next to "Good bet"."""
    return f"{int(np.floor(100 * p + 1e-9))}%"


def counts(y, warn):
    y = np.asarray(y); warn = np.asarray(warn, dtype=bool)
    return dict(n=len(y), played_no_warn=int((~warn & (y == 0)).sum()), false_alarm=int((warn & (y == 0)).sum()),
                missed=int((~warn & (y == 1)).sum()), caught=int((warn & (y == 1)).sum()))


def fan_rule(df, a, b):
    """The combined rule tuned on validation in model.ipynb: skip if he is out now, has missed >= a, or b2b and missed >= b."""
    return (df.STREAK.values > 0) | (df.RATE.values >= a) | ((df.B2B.values == 1) & (df.RATE.values >= b))


MODEL_ROW = "StarWatch model"


def teams_in(matchup):
    """The two teams in a game, from NBA.com's MATCHUP text ("BOS vs. NYK" or "BOS @ NYK")."""
    return set(matchup.replace(" vs. ", " @ ").split(" @ "))


def compare(games, cutoff, fa_cost, miss_cost, fan):
    """Model vs simple rules on test games at the chosen warning level, per 100 games."""
    y = games.SAT.values
    options = {
        "Always buy": np.zeros(len(y), bool),
        "Always skip": np.ones(len(y), bool),
        "Still-out rule: skip if he is out right now": games.STREAK.values > 0,
        "Miss-rate rule: skip if his miss rate so far is above the warning level": games.RATE.values >= cutoff,
        "Combined rule: skip if he is out, has missed 15%+ of games, or it's a back-to-back": fan_rule(games, *fan),
        MODEL_ROW: games.P_SIT.values >= cutoff,
    }
    rows = []
    for name, warn in options.items():
        c = counts(y, warn)
        rows.append({"Approach": name,
                     "Bought, then he sat (per 100 games)": round(100 * c["missed"] / c["n"], 1),
                     "Skipped, and he played (per 100)": round(100 * c["false_alarm"] / c["n"], 1),
                     "Cost per 100 games": round(100 * (c["missed"] * miss_cost + c["false_alarm"] * fa_cost) / c["n"], 1)})
    return pd.DataFrame(rows)


def load_lead():
    """The model's edge over the combined rule by how many days old the inputs are (model.ipynb, "How far ahead"):
    (test seasons, validation season), each indexed by days. None if the file is missing."""
    f = ROOT / "results" / "lead_time.csv"
    if not f.exists():
        return None
    t = pd.read_csv(f)
    return tuple(t[t.seasons.str.startswith(s)].set_index("days_before").vs_combined_rule for s in ("test", "validation"))


def load_summary():
    import json
    return json.load(open(ROOT / "results" / "buy_or_wait_summary.json"))


def similar_games(preds, p, width=0.05):
    near = preds[(preds.P_SIT >= p - width) & (preds.P_SIT <= p + width)]
    return (len(near), float(near.SAT.mean())) if len(near) >= 30 else None


def surprise_auc(preds):
    s = preds[preds.STREAK == 0]
    return len(s), float(s.SAT.mean()), roc_auc_score(s.SAT, s.P_SIT), roc_auc_score(s.SAT, s.RATE)


TEAM_NAMES = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets", "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons", "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans", "NYK": "New York Knicks",
    "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs", "TOR": "Toronto Raptors",
    "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}


def plain_facts(r):
    """Two or three plain sentences about what was known at the cutoff. Facts only, no claims about causes."""
    facts = []
    if r.STREAK > 0:
        facts.append(f"He had missed the last {int(r.STREAK)} game{'s' if r.STREAK > 1 else ''} in a row.")
    elif r.MISSED == 0:
        facts.append("He hadn't missed a game this season.")
    else:
        facts.append(f"He was playing, but had missed {int(r.MISSED)} "
                     f"game{'s' if r.MISSED > 1 else ''} this season ({r.RATE:.0%} of his team's games).")
    if r.B2B == 1:
        facts.append("His team plays the night before this game.")
    if r.MONTH in (3, 4) and r.TEAM_WP < 0.45:
        facts.append("It's late in the season and his team had been losing more than it won.")
    elif r.MONTH in (3, 4):
        facts.append("It's late in the season, when stars sit more often.")
    if len(facts) == 1 and r.REST >= 2 and r.STREAK == 0:
        off = int(r.REST) - 1
        facts.append(f"His team has {off if r.REST < 7 else '6 or more'} day{'s' if off != 1 else ''} off before the game.")
    return facts


# ---------------------------------------------------------------- upcoming games
def load_upcoming():
    """Games 10-14 days after this season's data was downloaded, with every star's 15 inputs, built by
    src/build_current.py with the same code as training (no names). None if it hasn't been built."""
    f = ROOT / "data" / "upcoming_games.csv"
    if not f.exists():
        return None
    up = pd.read_csv(f, dtype={"GAME_ID": str}, parse_dates=["GAME_DATE", "AS_OF"], float_precision="round_trip")
    return up if len(up) else None         # empty after the regular season ends: treated as not loaded
