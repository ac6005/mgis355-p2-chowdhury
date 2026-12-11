# StarWatch

**Buying a ticket to see an NBA star? StarWatch gives the chance he sits out that game, about two weeks ahead, so you can buy it or skip it.**

The app has two tabs: **Check a game coming up** (pick a team and one of its real upcoming games; StarWatch works
out every input from NBA.com data, so the fan types nothing) and **Past games: how it did**
(real games from three seasons the model never saw, with its prediction next to what happened, and its overall record).

- **App:** https://starwatch-ayman-chowdhury.streamlit.app
- **Video:** uploaded to MyCourses with the submission
- **Repository:** https://github.com/ac6005/mgis355-p2-chowdhury
- MGIS 355 Business Intelligence, Project 2 — Ayman Chowdhury, RIT

**About the "game coming up" tab:** it uses a snapshot of this season's NBA.com data, downloaded December 10, 2026,
and lists games 10 to 14 days after that (December 20–23). The data is refreshed by hand, not live, because NBA.com's
terms bar a regularly updated database; the page shows the download date. If you open it after those games, some
will already have been played (the app says so). Refreshing is two commands and a push (see below); the model
doesn't change. It isn't automated on purpose: a scheduled download would break NBA.com's terms, and NBA.com blocks
cloud servers, so a real product would use a licensed daily data feed instead. The "Past games" tab, with the model's
tested record and the threshold slider, doesn't depend on the snapshot and never goes out of date.

| File | What it is |
|---|---|
| `app.py` | Streamlit app: upcoming-game check + past-game proof (loads `model.joblib`, never retrains) |
| `model.ipynb` | Load → check → split → baselines → two models → test once → retrain check for next season → how far ahead → the alternatives to each decision → week-by-week replay → save → verification |
| `model.joblib` | Two copies of one recipe: the tested gradient-boosting model (trained 2014-15 to 2022-23, used for past games and every reported score) and the same recipe retrained on all 12 seasons (used only for upcoming games), plus the features, cutoff, fill-in values and costs |
| `model_card.md`, `data.md`, `verification.md`, `disclosure.md` | The write-ups |
| `data/` | `star_games.csv`, `team_games.csv`, `star_rank.csv` and `next_season_stars.csv` (the seasons the model learned from), and `upcoming_games.csv` (this season's games 10–14 days after the data was downloaded, with all 15 inputs), built from NBA.com data, no names |
| `results/` | Test-season games with their 15 inputs, and result tables saved by the notebook, including how the model does with inputs 10 to 21 days old (used by the app) |
| `src/` | Feature code, data build, download scripts (past seasons and this season), leakage test, week-by-week replay, app helpers |

**Run it:**
```
pip install -r requirements.txt
pip install notebook              # to open the notebook (not needed by the app)
jupyter notebook model.ipynb      # Run All: rebuilds model.joblib and results/ from data/
streamlit run app.py
python src/leak_test.py           # optional: the timing/leakage test (about 4 minutes)
```
On Streamlit Community Cloud, choose Python 3.12 when deploying (`scikit-learn` is pinned to the version
`model.joblib` was saved with).

**Refresh this season's games (about a minute; do it before recording the video so the games are about two weeks
away):**
```
pip install nba_api
python src/get_current.py raw/current      # this season's game logs, schedule and rosters (raw/ is not committed)
python src/build_current.py raw/current    # rebuilds data/upcoming_games.csv; commit and push it
```

**Rebuild data/ from NBA.com (optional, ~30 minutes):**
```
pip install nba_api
python src/get_data.py raw                                # downloads raw/ (has names, not committed)
python src/build_star_games.py raw data/star_games.csv    # writes the four name-free files in data/
python src/compare_raw.py raw <folder with the original raw files>
```

Data: NBA.com. Non-commercial class project; not for betting or fantasy use.
