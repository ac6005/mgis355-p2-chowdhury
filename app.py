"""StarWatch — buying a ticket to see an NBA star? Check how likely he is to sit out, about two weeks ahead."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from app_helpers import (MODEL_ROW, TEAM_NAMES, compare, counts, load_bundle, load_lead, load_summary, load_tables,
                         load_upcoming, pct, plain_facts, predict, similar_games, surprise_auc, teams_in)

st.set_page_config(page_title="StarWatch", page_icon="🏀", layout="centered")


@st.cache_resource
def get_bundle():
    return load_bundle()          # trained in model.ipynb; never retrained here


bundle = get_bundle()


@st.cache_data
def get_tables():
    preds, ranges = load_tables()
    # every chance about a past game comes from the tested model, scored here from the 15 inputs
    preds["P_SIT"] = bundle["model"].predict_proba(preds[bundle["features"]])[:, 1]
    return preds, ranges


preds, ranges = get_tables()
summary = load_summary()
FAN = bundle["fan_rule"]
cutoff = st.session_state.get("cutoff", int(round(100 * bundle["cutoff"]))) / 100
TEAMS = sorted(TEAM_NAMES, key=TEAM_NAMES.get)


def verdict(box, p):
    if p >= cutoff:
        box.warning("⚠️ **Risky.** There's a real chance he won't play. Consider skipping this game, "
                    "or wait for the team's injury report the day before.")
    else:
        box.success("✅ **Good bet.** He'll most likely play. Go ahead and buy.")


def similar_caption(p):
    sim = similar_games(preds, p)
    if sim:
        st.caption(f"In {sim[0]:,} past games the tested model never saw where it gave a similar chance, the star sat "
                   f"out {sim[1]:.0%} of the time.")


# ------------------------------------------------------------------ the one question
st.title("🏀 StarWatch")
st.markdown("### Buying a ticket to see an NBA star? StarWatch tells you how likely he is to sit out, so you can decide whether to buy that game or skip it.")
st.caption("Built for fans buying about two weeks ahead, for stars named All-Star or All-NBA in the last three "
           "seasons. It uses only what's known about two weeks before the game: no injury report, nothing later.")

upcoming, past = st.tabs(["🔮 Check a game coming up", "📜 Past games: how it did"])

# ------------------------------------------------------------------ the service: a game that hasn't happened yet
def team_label(t):
    name = TEAM_NAMES.get(t, t)
    return f"**{name}' biggest star**" if name.endswith("s") else f"**{name}'s biggest star**"


def game_label(r, team):
    """The game as a fan would find it: date, visitor at home team (or a neutral site)."""
    other = (teams_in(r.MATCHUP) - {team}).pop()
    if pd.isna(r.ARENA):
        return f"{r.GAME_DATE:%a %b %d, %Y} · {TEAM_NAMES[team]} vs. {TEAM_NAMES[other]} (neutral site)"
    away = other if r.ARENA == team else team
    return f"{r.GAME_DATE:%a %b %d, %Y} · {TEAM_NAMES[away]} at {TEAM_NAMES[r.ARENA]}"


def cards_in_order(rows, picked):
    """Home team's star first; at a neutral site, the picked team's star first, matching the game's label."""
    return rows.assign(_picked=rows.TEAM_ABBREVIATION == picked).sort_values(["HOME", "_picked"], ascending=False,
                                                                             kind="stable")


def side(r):
    return "neutral site" if pd.isna(r.ARENA) else ("home team" if r.HOME == 1 else "visiting team")


with upcoming:
    up = load_upcoming()
    if up is None:
        st.info("No upcoming games are loaded: either this season's data hasn't been downloaded yet, or there are no "
                "regular-season games 10 to 14 days after the last download. Run `python src/get_current.py "
                "raw/current` and `python src/build_current.py raw/current` (see the README).")
    else:
        as_of = up.AS_OF.iloc[0]
        st.markdown("Pick a team and one of its games. StarWatch works out the rest from NBA.com: this season's "
                    "results, last season, and the schedule. You don't type anything.")
        options = sorted({t for m in up.MATCHUP for t in teams_in(m)}, key=TEAM_NAMES.get)
        a, b = st.columns([2, 3])
        team = a.selectbox("Team", options, format_func=TEAM_NAMES.get, key="u_team",
                           help="Teams with a game 10 to 14 days after the data was downloaded where at least one "
                                "team has an All-Star or All-NBA player from the last three seasons.")
        mine = up[up.MATCHUP.map(lambda m: team in teams_in(m))].drop_duplicates("GAME_ID")
        labels = [game_label(r, team) for r in mine.itertuples()]
        pick = b.selectbox("Game", labels, key="u_game",
                           help="Games 10 to 14 days after the data was downloaded: the range where StarWatch was "
                                "tested to beat a simple rule of thumb.")
        game = mine.iloc[labels.index(pick)]
        if pd.Timestamp.today().normalize() > up.GAME_DATE.min():
            st.caption(f"This data was downloaded {as_of:%b %d, %Y}, so some of these games may already have been "
                       "played. Refreshing the data (see the README) moves the list forward.")
        stars = cards_in_order(up[(up.GAME_ID == game.GAME_ID) & (up.TOP == 1)], team)
        for r in stars.itertuples():
            p = predict(bundle, {f: getattr(r, f) for f in bundle["features"]}, "deploy_model")
            with st.container(border=True):
                st.markdown(f"{team_label(r.TEAM_ABBREVIATION)} ({side(r)})")
                st.caption(f"{int(r.HONORS)} All-Star/All-NBA selection{'s' if r.HONORS != 1 else ''} in the "
                           "last three seasons")
                big, words = st.columns([1, 3])
                big.metric("Chance he sits out", pct(p))
                verdict(words, p)
                if r.HAS_LAST == 1:
                    last = (f"Last season he missed {r.LAST_RATE:.0%} of his team's games and played "
                            f"{r.LAST_MIN:.0f} minutes a game.")
                elif getattr(r, "STAR_LAST_SEASON", 0) == 1:     # older files lack the column
                    last = "He was a star last season but didn't play, so StarWatch uses a typical star's last season."
                else:
                    last = "He wasn't a star last season, so StarWatch uses a typical star's last season."
                out = (r.GAME_DATE - as_of).days                            # days from the download to the game
                now = "His team hadn't played yet." if r.N == 0 else " ".join(plain_facts(r))
                st.markdown(f"**What StarWatch knows (results before {as_of:%b %d}, {out} days before this game):** "
                            + last + " " + now)
                similar_caption(p)
                if any(not ranges.loc[f, "min"] <= getattr(r, f) <= ranges.loc[f, "max"] for f in bundle["features"]):
                    st.caption("One of this game's inputs is outside the range StarWatch learned from, so trust this "
                               "chance less.")
                if r.N > 0 and r.MISSED == r.N:
                    st.caption("He hadn't played this season by then. StarWatch learned only from stars who played "
                               "at least once that season, so after a long absence the real chance may be higher.")
        others = teams_in(game.MATCHUP) - set(stars.TEAM_ABBREVIATION)
        for t in others:
            st.caption(f"The {TEAM_NAMES[t]} have no All-Star or All-NBA player from the last three seasons, so they "
                       "have no star by the NBA's definition, and StarWatch only rates stars.")
        st.caption(f"Based on NBA.com data downloaded {as_of:%b %d, %Y}: every result of this season before that day, "
                   "last season, and the schedule, never anything later. Chances come from the same model retrained on "
                   "every season through "
                   f"{bundle['trained_on']['deploy_model'][-7:]}; the **Past games** tab shows the version trained only "
                   "through 2022-23, scored on games it never saw. Check the team's injury report the day before the "
                   "game: it beats any model once it's out.")

# ------------------------------------------------------------------ the proof: real games, prediction vs what happened
with past:
    st.markdown("Pick a real game from the last three seasons. StarWatch never saw these games while it was being "
                "built, so you can compare what it said two weeks before with what actually happened.")
    c1, c2, c3 = st.columns([1, 2, 3])
    season = c1.selectbox("Season", sorted(preds.SEASON.unique(), reverse=True))
    in_season = preds[preds.SEASON == season]
    teams = sorted(in_season.ARENA.dropna().unique(), key=lambda t: TEAM_NAMES.get(t, t))
    home_team = c2.selectbox("Home team", teams, format_func=lambda t: TEAM_NAMES.get(t, t))
    neutral = in_season.ARENA.isna() & in_season.MATCHUP.map(lambda m: home_team in teams_in(m))
    at = in_season[(in_season.ARENA == home_team) | neutral].sort_values("GAME_DATE")   # neutral sites: both teams
    games = at.drop_duplicates("GAME_ID")

    def past_label(r):
        other = (teams_in(r.MATCHUP) - {home_team}).pop()
        if pd.isna(r.ARENA):
            return f"{r.GAME_DATE:%a %b %d, %Y} · {TEAM_NAMES[home_team]} vs. {TEAM_NAMES[other]} (neutral site)"
        return f"{r.GAME_DATE:%a %b %d, %Y} · {TEAM_NAMES[other]} at {TEAM_NAMES[home_team]}"

    labels = [past_label(r) for r in games.itertuples()]
    pick = c3.selectbox("Game", labels)
    gid = games.iloc[labels.index(pick)].GAME_ID
    stars = cards_in_order(at[(at.GAME_ID == gid) & (at.TOP == 1)], home_team)

    st.markdown("#### The biggest star on each team")
    st.caption("For each team, the star with the most All-Star and All-NBA selections in the last three seasons (ties go "
               "to more points + rebounds + assists per game last season). Players appear by team, not by name: the "
               "course's data rule doesn't allow names.")
    for r in stars.itertuples():
        with st.container(border=True):
            st.markdown(f"{team_label(r.TEAM_ABBREVIATION)} ({side(r)})")
            st.caption(f"{int(r.HONORS)} All-Star/All-NBA selection{'s' if r.HONORS != 1 else ''} in the last three "
                       "seasons")
            # the saved model scores this game live from its 15 inputs (known two weeks before)
            p_sit = predict(bundle, {f: getattr(r, f) for f in bundle["features"]})
            big, words = st.columns([1, 3])
            big.metric("Chance he sits out", pct(p_sit))
            verdict(words, p_sit)
            st.markdown("**What we knew two weeks before:** " + " ".join(plain_facts(r)))
            said_risky, sat = p_sit >= cutoff, r.SAT == 1
            outcome = "He sat out." if sat else "He played."
            if said_risky == sat:
                st.markdown(f"**What happened:** {outcome} ✅ StarWatch was right.")
            else:
                st.markdown(f"**What happened:** {outcome} ❌ StarWatch was wrong this time.")

    st.divider()
    st.markdown("#### How good is StarWatch, across every past game?")
    st.markdown("**How careful should it be?** Lower = warns more often, so you rarely buy a game he misses, but you "
                "skip more games he'd have played. This setting applies to both tabs.")
    st.slider("Warn me when the chance he sits is at least (%)", 5, 60, int(round(100 * bundle["cutoff"])), 1,
              key="cutoff")
    cutoff = st.session_state["cutoff"] / 100
    FA, MISS = 1.0, (1 - cutoff) / cutoff
    table = compare(preds, cutoff, FA, MISS, FAN)
    m = table[table.Approach == MODEL_ROW].iloc[0]
    rule = table[table.Approach != MODEL_ROW].sort_values("Cost per 100 games").iloc[0]
    buy_all = table[table.Approach == "Always buy"].iloc[0]
    diff = 1 - m["Cost per 100 games"] / rule["Cost per 100 games"]
    plain = {"Always buy": "Just buy every game",
             "Always skip": "Skip every game",
             "Still-out rule": "Rule of thumb: skip if he's hurt right now",
             "Miss-rate rule": "Rule of thumb: skip if he's missed a lot this season",
             "Combined rule": "Rule of thumb: skip if he's hurt, missing lots of games, or it's a back-to-back",
             MODEL_ROW: "StarWatch"}
    rule_words = plain[rule.Approach.split(":")[0]].replace("Rule of thumb: ", "").lower()
    st.markdown(f"Tested on every scheduled game of every star in three seasons the model never saw: **{len(preds):,} "
                f"in all**. Out of every 100, a fan who buys them all pays for **{buy_all['Bought, then he sat (per 100 games)']:.0f}** "
                f"that the star sits out. With StarWatch at {cutoff:.0%}, that drops to "
                f"**{m['Bought, then he sat (per 100 games)']:.0f}**, while the fan skips "
                f"**{m['Skipped, and he played (per 100)']:.0f}** games he played. Counting a wasted ticket as "
                f"{MISS:.1f}× as costly as a skipped game, that's **{abs(diff):.0%} "
                f"{'fewer' if diff >= 0 else 'more'} costly mistakes** than the best simple approach "
                f"({rule_words}).")
    top_tab = compare(preds[preds.TOP == 1], cutoff, FA, MISS, FAN)
    tm = top_tab[top_tab.Approach == MODEL_ROW].iloc[0]
    trule = top_tab[top_tab.Approach != MODEL_ROW].sort_values("Cost per 100 games").iloc[0]
    tdiff = 1 - tm["Cost per 100 games"] / trule["Cost per 100 games"]
    st.markdown(f"For just **the biggest star on each team** ({int((preds.TOP == 1).sum()):,} games), the games shown "
                f"above: **{abs(tdiff):.0%} {'fewer' if tdiff >= 0 else 'more'} costly mistakes** than the best simple "
                f"approach ({plain[trule.Approach.split(':')[0]].replace('Rule of thumb: ', '').lower()}).")
    rows = [buy_all, rule, m]
    show = pd.DataFrame({"Approach": [plain[x.Approach.split(":")[0]] for x in rows],
                         "Wasted tickets (out of 100 games)": [x["Bought, then he sat (per 100 games)"] for x in rows],
                         "Games skipped for nothing (out of 100)": [x["Skipped, and he played (per 100)"] for x in rows],
                         f"Cost of the mistakes per 100 games (skipped game = 1, wasted ticket = {MISS:.1f})":
                             [x["Cost per 100 games"] for x in rows]})
    st.dataframe(show, hide_index=True, width="stretch")
    c = counts(preds.SAT.values, preds.P_SIT.values >= cutoff)
    st.markdown("**Every past game, sorted by what StarWatch said and what happened:**")
    st.table(pd.DataFrame({"StarWatch said buy": [f"{c['played_no_warn']:,} ✅ right", f"{c['missed']:,} ❌ wasted ticket"],
                           "StarWatch said risky": [f"{c['false_alarm']:,} ❌ skipped for nothing",
                                                    f"{c['caught']:,} ✅ right"]},
                          index=["He played", "He sat out"]))
    st.caption(f"Default {bundle['cutoff']:.0%}: a wasted ticket (you paid and he wasn't there, and prices drop 4–22% "
               "when a star is announced out) is treated as about 4× worse than skipping a game you could have "
               "enjoyed. That's the builder's judgment, not a measured number.")

# ------------------------------------------------------------------ limits (required view)
st.divider()
with st.expander("⚠️ What StarWatch can't do"):
    n_s, rate_s, auc_s, auc_b = surprise_auc(preds)
    lead = load_lead()
    healthy = compare(preds[preds.STREAK == 0], cutoff, 1.0, (1 - cutoff) / cutoff, FAN).set_index("Approach")
    h_gain = 1 - healthy.loc[MODEL_ROW, "Cost per 100 games"] / healthy.drop(MODEL_ROW)["Cost per 100 games"].min()
    by_season = preds.groupby("SEASON").agg(sat=("SAT", "mean"), expected=("P_SIT", "mean"))
    last = by_season.iloc[-1]
    st.markdown(
        f"- **It's a chance, not a promise.** Even at a low chance, stars sometimes sit.\n"
        f"- **Where it helps most:** stars who look healthy two weeks out ({n_s:,} past games), where it makes "
        f"{abs(h_gain):.0%} {'fewer' if h_gain >= 0 else 'more'} costly mistakes than the best simple rule. If a "
        "star is already injured, \"skip it\" is about as good, and you don't need an app for that.\n"
        f"- **Its weakest spot:** surprise absences of healthy stars are hard to see coming. It ranks them "
        f"{auc_s:.2f} on a 0–1 scale, where a coin flip is 0.50 and his miss rate alone is {auc_b:.2f}.\n"
        f"- **It can't pick the safer of two nearby games:** its \"safest\" pick sat {summary['model_pick_sat']:.0%} "
        f"of the time vs {summary['random_pick_sat']:.0%} for a random pick.\n"
        f"- **Stars have been sitting more:** {', '.join(f'{v:.0%}' for v in by_season.sat)} of games in the last "
        f"three seasons. In {by_season.index[-1]} the tested model expected {last.expected:.0%} and stars sat "
        f"{last.sat:.0%}, so chances can run a few points low if that continues. Upcoming games use the model "
        "retrained on every season; in a backtest, retraining kept results about the same but couldn't foresee the jump.\n"
        + (f"- **It's a snapshot, refreshed by hand:** upcoming games come from NBA.com data downloaded "
           f"{up.AS_OF.iloc[0]:%b %d, %Y}. The builder refreshes it (two commands re-download the season and rebuild "
           "the inputs with the same code) before it's used. A real product would refresh daily from a licensed data "
           "feed, since NBA.com's terms bar a regularly updated database; the model would stay the same.\n"
           if up is not None else "")
        + (f"- **One star per team:** StarWatch covers each team's biggest star by the NBA's definition (All-Star or "
           f"All-NBA in the last three seasons): {up[up.TOP == 1].TEAM_ABBREVIATION.nunique()} of the "
           f"{len({t for m_ in up.MATCHUP for t in teams_in(m_)})} teams in the games listed. "
           "A team with no such player gets no card, since the model learned only from stars. A team's "
           "second or third star gets no card either, and a player who becomes an All-Star this season counts from "
           "next season.\n" if up is not None else "")
        + (f"- **How far ahead:** the record above uses results from exactly two weeks before each game. Tested the "
           f"same way, with results 10 days old it made {lead[0].loc[10]:.0%} fewer costly mistakes than the combined "
           f"rule of thumb, at 14 days {lead[0].loc[14]:.0%}, but with 3-week-old results only {lead[0].loc[21]:.0%} "
           f"(and {lead[1].loc[21]:.0%} on the 2022-23 season, where the choice was made). So the upcoming tab lists "
           "only games 10 to 14 days after the download.\n"
           if lead is not None else "")
        + "- **It doesn't know:** injury news, national TV games (since 2023-24, teams must make healthy stars "
        "available for those), or ticket prices.\n"
        "- **Don't use it for:** betting, fantasy, a player's health, playoff games, a star who has missed every game "
        "so far this season, or the day of the game — by then the official injury report is better.\n"
        f"- **What it learned from:** the record on the Past games tab comes from a model trained on regular-season "
        f"games {bundle['trained_on']['model'][:18]} ({bundle['stars']['model']} All-Star or All-NBA players); upcoming "
        f"games use the same recipe retrained on {bundle['trained_on']['deploy_model']} ({bundle['stars']['deploy_model']} "
        "players).")
    fmt = {"RATE": "{:.0%}", "STREAK": "{:.0f}", "REST": "{:.0f}", "TEAM_WP": "{:.0%}", "LAST_MIN": "{:.1f}"}
    shown = pd.DataFrame({new: [fmt[f].format(ranges.loc[f, old]) for f in fmt]
                          for old, new in [("min", "lowest"), ("max", "highest")]},
                         index=["Share of games missed this season", "Games missed in a row",
                                "Days since his team's last game (1 = back-to-back)", "Team win %",
                                "His minutes per game last season"])
    st.caption("Range of situations the model for upcoming games has seen (every season of data):")
    st.table(shown)
st.caption("Data: NBA.com statistics, used for a non-commercial class project. Not affiliated with the NBA.")
