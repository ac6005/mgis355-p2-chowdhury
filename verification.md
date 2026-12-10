# Verification log

## Two numbers the app shows, traced a different way
Both are recomputed in the last section of `model.ipynb` without using the app's code (`src/app_helpers.py`). The app
loads `model.joblib` and scores every test game from its 15 inputs (stored in `results/test_predictions.csv`), then
counts with its own helpers.

| Number in the app ("How good is StarWatch?" section, 20% level) | App shows | Traced route | Traced result | Match |
|---|---|---|---|---|
| Test star-games where the star sat (the "Just buy every game" row: wasted tickets) | 24.9 per 100 | Straight from `data/star_games.csv`: all games in 2023-24 to 2025-26, `1 - APPEARED`. No features, no model. | 24.9% of 11,181 | Yes |
| StarWatch: wasted tickets | 8.6 per 100 | Reload `model.joblib` from disk, predict the test rows again, count with `pd.crosstab` at the saved cutoff. | 8.6 per 100 | Yes |

## Leakage check
**Suspect feature:** `STREAK`, games missed in a row at the 14-day mark. It is the closest thing to "he's already out,"
so if anything is leaking, it would be this.

| Refit on train + validation, test seasons | AUC | Cost |
|---|---|---|
| All features | 0.733 | 6,420 |
| Without STREAK | 0.709 | 6,788 |
| Without STREAK, RATE and MISSED (all of this season's history) | 0.624 | 8,096 |

**What the drop means:** the score falls when the star's history is removed, so the model leans on it. A drop alone
doesn't prove leakage, so I tested the timing directly: `src/leak_test.py` takes 40 random games, flips every one of
that star's outcomes and every team's win/loss **from the cutoff day on**, rebuilds the features, and checks that the
game's features don't move. **40 / 40 unchanged** (rerun after last-season minutes was added, after the final audit, and after upcoming games were added: still 40 / 40). A second part builds upcoming games exactly the way the app
does (every result before the download day): it pretends the data was downloaded on five past days, flips every
outcome and result from that day on, and checks every later game of that season: **9,926 / 9,926 star-games
unchanged**. With the download-day limit removed, 2,309 of 2,351 later games would change, so the test can catch a leak. The history features use only games before the cutoff day, which a
fan deciding two weeks out can see, so this is real signal, not leakage.

## Other checks
- **Fake sits from roster moves (found by audit, fixed).** Six star-seasons counted games for a team the player wasn't
  on. Checked against public transaction dates (a January 2019 trade, a November 2019 signing, a November 2022 signing
  and January 2023 waiver, a February 2020 deadline trade, an October 2023 trade, a February 2026 trade). 170 rows
  removed, all of them fake "sat" labels. See `data.md`, problem 2.
- **Cutoff-day boundary (found by audit, fixed).** A game played *on* the 14-days-out date first counted as known. A fan
  deciding that morning wouldn't know it, so features now use games strictly before the cutoff day.
- **2020 bubble travel (fixed).** Restart games were measured as if played in home arenas.
- **Spot check against public totals:** two star-seasons, 82 team games each, appeared in 39 and 29 — both match
  published games-played totals.
- **Same numbers twice, and from scratch:** `model.ipynb` was run top to bottom twice, and once more in a clean copy
  with no saved model or results; every printed number and every saved results file were identical. Repeated after
  the final audit (with the retrained model in section 6): identical again, and both saved models give identical
  predictions.
- **The cutoff:** on validation only, the cheapest cutoff for the model is 0.15, near the 0.20 the costs imply,
  which suggests the probabilities are roughly honest. Test deciles: predicted 7% → actual 12%, predicted 73% → actual 72%.
- **A fair baseline:** given its own best cutoff on validation (0.07), the miss-rate baseline costs 7,234 on test; the
  model is still 11.3% cheaper (`model.ipynb`, "The decisions: what the alternative would have done").
- **A combined rule, tuned fairly.** An earlier hand-made version of this rule, picked while looking at test results,
  made the model look only ~6% better — but choosing a rule on the test set flatters the rule. In the
  notebook the rule's two thresholds are tuned on 2022-23 only (skip if out, missed ≥15%, or any back-to-back), then
  scored once on test: cost 7,062, the best simple approach. The model is 9.1% cheaper (95% range 4–14%).
- **"Always wait" baseline (added late).** It was missing from the first version. At 4:1 the model beats it clearly
  (6,420 vs 8,395); at 8:1 always skip is cheaper (8,582 vs 8,395), so the model card no longer claims it wins at every ratio.
  (Now called "always skip.")
- **Checking the decision against outside evidence.** An earlier version framed it as "buy now or wait." Resale data
  shows prices fall in the final week (StubHub tickets average 32% less on game day than a week before; FinanceBuzz,
  ~2 million sales), so for a fan who can wait, waiting answers itself. The decision became **buy or skip** for fans
  who buy ahead: two weeks out is when planners commit, and prices peak about three weeks out, so a wasted ticket
  costs close to the most then.
- **Which games, tested on past seasons only.** Each of 2016-17 to 2022-23 was predicted by a model trained on the
  seasons before it. Home games alone gave the model its smallest edge (0.8%); all games gave more (3.1%); games where
  the star was healthy two weeks out gave the most (6.0%). When the star was already out, "skip if he's out" did as well. So the app covers every star in a game, home or visiting, and says plainly when a current absence is driving
  the estimate. On the test seasons: healthy-star games 9.5% below the best rule; already-out games about equal. (These past-season
  tests were run before last-season minutes was added.)
- **Which lead time to build the model for, tested on validation only.** With the model trained and scored at each
  lead time (`model.ipynb`, "The decisions: what the alternative would have done"), AUC on 2022-23 is 0.734 at 7
  days, 0.680 at 14 and 0.653 at 21. Closer is more accurate, and at three weeks the edge over the best simple rule
  is small even for a model built for it (2.5%, vs 5.8% at 14 days and 5.3% at 7). 14 days was kept: it is when fans
  who plan ahead buy. (An earlier note here gave the AUCs from before last-season minutes was added, 0.734, 0.675
  and 0.643, and said the edge was similar at every lead time; rechecked in the last pass, that holds for 7 and 14
  days but not 21.) What this means for the app's upcoming games is under "How far ahead" in the systematic review
  below.
- **Last-season minutes, and one star per team (decided on validation only).** Fans can't tell stars apart by ID
  number, and in the test seasons a team with a star had two or more in 59% of its games (6,205 team-games). So the
  app shows the **biggest star on each team**:
  the one with the most All-Star + All-NBA selections in the three previous seasons, ties going to more points +
  rebounds + assists per game last season (see the next check for why). Two choices were tested on 2022-23:

  | Validation 2022-23 | Cost |
  |---|---|
  | All stars, without last-season minutes | 2,429 |
  | All stars, with last-season minutes (kept) | 2,341 |
  | Biggest stars only, model trained on all stars | 1,288 |
  | Biggest stars only, model trained on biggest stars only | 1,326 |
  | Biggest stars only, combined rule | 1,370 |

  Minutes was added (3.6% lower cost) and the model still trains on every star (training on the biggest stars alone
  throws away 43% of the rows and did worse, under both the earlier minutes-based and the final definition of biggest star). **On the test seasons the minutes did not help:** 6,420 with it vs 6,369
  without, a difference well inside the resampling range. I kept the version chosen on validation: switching back
  because of the test score would let the test set pick the model. A star who switched teams keeps last season's
  minutes (across every team he played for) and counts for his current team: 55 star-seasons began on a new team
  and 36 had a mid-season trade. Biggest stars on test: 6,205 games, sit rate 27.4%, cost 3,668 vs 3,902 for the
  combined rule (6.0% lower, 95% range −1% to 12%: for these stars alone the gain is not certain).
- **How "biggest star" is defined (checked against the league's own verdict).** The first version used minutes per
  game last season. Two problems: our star table only has a player's games from seasons when he was already a star, so
  first-year stars had no real minutes (an average was filled in; in the test seasons this decided 216 team-games), and
  minutes don't measure fame. Test: in team-games where two stars differ in All-Star + All-NBA selections over the
  previous three seasons (3,392 in the test seasons), how often does each stat pick the more-selected star? Minutes
  last season 57%, points per game 67%, points + rebounds + assists 81%. The final rule uses the selections themselves
  (the league's and fans' verdict, the same window that makes him a star; tied in only 11% of multi-star team-games),
  with points + rebounds + assists from the full raw game log as the tiebreak. It is known before the season and never
  changes during it. It was chosen before its results were seen; the biggest-star gain then fell from 8.8% (minutes
  version) to 6.0%, and it was kept. It is not a model input: the model, its predictions and every other number are
  unchanged. Rebuilding from the raw files reproduces all four files in `data/` byte for byte (same MD5).
- **Testing my own recommendation.** The app first promised to rank a fan's options. A week-by-week replay of the
  test seasons (last section of `model.ipynb`, exploratory) showed that picking the model's safest nearby game barely beats a random pick
  (22.4% vs 24.6% sat), so the app no longer claims to pick between games, and the limit is stated in the app.
- **Train on home games only?** Worse on home test games (AUC 0.739, cost 3,185 vs 0.742, 3,116), so the model trains
  on all games with home/away as a feature (tested before last-season minutes was added).
- **App scores live from the saved model.** The app re-predicts every test game with `model.joblib` when it opens.
  Against the probabilities saved by the notebook: all 11,181 identical. (A first check found 5 that differed by up
  to 1.1 points, with no verdict changed at 20%: pandas' default CSV reader can misread the last digit of a number.
  The app now reads its files with `float_precision="round_trip"`, so it scores exactly the inputs the notebook saved;
  the same holds for the upcoming games, checked against the build in memory: 117 of 117 identical.)
- **App bug found and fixed:** when the slider moved far enough that a rule other than the combined rule was the best
  simple approach (for example 35%), the computed sentence disappeared and only a fragment showed. Now the sentence
  always shows and names whichever approach is best at that setting.
- **Upcoming games are built by the training code (replaces the typed-in form).** The first "game coming up" tab
  made the fan type this season's facts (games missed, missed in a row, team record, days off) and filled three
  inputs with typical values. Now `src/get_current.py` downloads this season's NBA.com game logs, schedule and
  rosters once, and `src/build_current.py` builds every star's rows and all 15 inputs with the same stint rules as
  `src/build_star_games.py` and the same `build_table` code as training. The fan only picks a team and a game. The
  one change: for a game that hasn't happened yet, each input uses every result before the download day (`as_of`,
  with `days=0`, in `src/features.py`), since nothing after the download is known, and only games 10 to 14 days
  after the download are listed (see "How far ahead" in the systematic review below for why). Results after the download count only
  once the data is refreshed; the model itself is not retrained during a season. The refresh is by hand (two
  commands, then a push): the app never calls NBA.com while it runs, and its "What StarWatch can't do" panel says
  so, with the download date. A real product would need a licensed data feed refreshed daily, since NBA.com's
  terms bar a regularly updated database.
  Checks: (1) with `as_of` unset, or set after every past game, the 37,794-row training table is unchanged, cell for
  cell. (2) A rehearsal pretended the data was downloaded on December 10, 2025 and rebuilt 2025-26 from what was
  known that day. All 99 star-games 10 to 14 days out matched the training pipeline run on the full season with the
  same cutoff (every result before December 10), on all 15 inputs and the biggest-star flag; none missing, none
  extra.
  Stars count for their current team from this season's rosters, so trades and signings since last season are
  included. **The real download (December 10, 2026):** 342 games played and 888 still to play; 37 games 10 to 14
  days out have a star (of the 38 scheduled then; the other has none; none fall on December 24), 117 star-games
  for 46 stars on 27 teams, with every team playing at least once.
  8 stars are on a different team than in their last game of 2025-26, which the old form would have got wrong.
  Every input is inside the ranges the model was trained on (the build prints a warning otherwise, and the app adds
  a note to any card with an input outside them; forced in a test, since none occurs). The first build, run both on
  the Mac and here, gave the same values (travel miles differed in the 13th decimal, from different numpy versions). Stars have missed 27.0% of their
  games so far this season and more are out right now, so these chances run higher than past Decembers (average
  0.30 for the biggest stars vs 0.25 for December 20-24 of the test seasons); that is the data, not a bug.
  One card per team: 27 of 30 teams have a star by the NBA's definition (12 have one, 12 two, 2 three, 1 four);
  the app shows each team's biggest and says so in its limits panel, along with the three teams without one.
  If the list is empty (no regular-season games 10 to 14 days after a download, e.g. late in the season), the app
  shows a message instead of failing; tested with an empty file.
  Roster edge cases, forced on purpose since none occurs in the December 10 data: a star on no roster gets no card; a star
  traded who hasn't played for his new team counts for it from the download day, with the gap games dropped as
  in training; a star hurt all season counts for his team from the season's start and gets the missed-every-game
  note. The December 10 file was unchanged by these fixes.
- **The card's retrain rule fired, so upcoming games use a retrained model (final audit).** The card says to retrain
  if stars' sit rate in a season leaves 20–30%. On the test seasons stars sat 21.6%, 23.4% and 30.5%, while the
  tested model expected 23.3%, 22.5% and 27.2% on average. Before retraining for real, a backtest (`model.ipynb`,
  section 6) refit the same recipe on every season before the one being scored:

  | Season scored | Model | AUC | Cost | Below combined rule | Expected | Sat |
  |---|---|---|---|---|---|---|
  | 2024-25 | Tested (trained to 2022-23) | 0.731 | 2,196 | 11.3% | 22.5% | 23.4% |
  | 2024-25 | Retrained to 2023-24 | 0.733 | 2,189 | 11.6% | 23.0% | 23.4% |
  | 2025-26 | Tested (trained to 2022-23) | 0.730 | 2,105 | 6.4% | 27.2% | 30.5% |
  | 2025-26 | Retrained to 2024-25 | 0.734 | 2,108 | 6.2% | 27.3% | 30.5% |

  Retraining kept results about the same and did not foresee the 2025-26 jump. The same recipe (features, settings,
  fill-in values, cutoff) was then refit on all 12 seasons (37,794 star-games, 93 stars) and saved next to the tested
  model in `model.joblib`. The app uses it only for upcoming games. Every number about past games, in the app and on
  the model card, still comes from the tested model, scored on the test seasons once; that test is unchanged.
- **Exact fill-in values (found in final audit, fixed).** When a star has no history (no team games yet this season,
  or no games as a star last season), the inputs use the training-period averages (sit rate 21.73%, last-season minutes
  32.85 a game). The app had them typed in rounded. Checked over a grid of inputs: for biggest stars with no last
  season on record, 336 of 1,728 situations got a chance up to 5.5 points off with the rounded minutes (no
  verdict changed at 20%); nothing else changed. The exact values are now saved in `model.joblib` and the app reads
  them from there, so it fills in exactly what the model saw in training.
- **Neutral-site games (found in final audit, fixed).** From 2024-25 on, NBA.com lists games at a neutral site
  (international games and the NBA Cup semifinals in Las Vegas: 10 games in the test seasons) with no home team. The
  Past games tab lists games by home team, so each of these showed up under both teams with only one star. The saved
  test predictions now carry each game's arena (blank at a neutral site); neutral games are listed under both teams
  as "A vs. B (neutral site)" and show both biggest stars. Checked every past game: 3,611 games in the three test
  seasons, 3,621 listings (the 10 neutral games appear twice), and every listing shows exactly that game's biggest
  stars. Before 2024-25, NBA.com lists such games (a few a season) with a home team, so they count as that team's home
  games, travel included.
- **Smaller fixes in the final audit.** The "How good" table now shows the cost per 100 games next to the counts, so
  the claimed saving can be read off the table. The upcoming card no longer shows the star's NBA ID number. Unused
  code was removed from `src/app_helpers.py`, and the build script's notes were corrected (one described the target
  wrongly; one pointed to a file that doesn't exist). "Days of rest" in the app now reads "days since his team's last
  game (1 = back-to-back)", matching how the input is counted. The app's "late in the season, when stars sit more often" was checked on all 12 seasons
  (stars sat 29.2% of March–April games vs 20.6% of October–February games). The next-season star file is no longer
  rounded. The notebook stops if the chosen model isn't the one the card names, and its note on the combined rule now
  says what the tuning picked (any back-to-back). A star who has missed every game so far gets a note (the training data leaves out
  star-seasons with no games, so the real chance may be higher). The test count is described as "every scheduled game
  of every star" (11,181 star-games in 3,611 games), not "games".
- **Package versions (found in final audit, fixed).** `model.joblib` was saved with numpy 2 and refers to
  `numpy._core`, which numpy 1.x doesn't have. `requirements.txt` allowed numpy 1.26, so a machine that already had
  it would pass the install and then fail to load the model. The floors are now numpy 2.0, pandas 2.2.2 (the first
  release built for numpy 2) and joblib 1.4 (what scikit-learn 1.9.1 requires); scikit-learn stays pinned at 1.9.1.
- **App, tested on every case:** 3,621 runs, one for every past-game listing (3,611 games in the three test seasons,
  the 10 neutral-site games under both teams), each paired with one of the 74 team-and-game choices on the upcoming
  tab (every choice about 49 times) and one of nine warning levels from 5% to 60%. Each run checked the page against
  values computed separately from the data and the saved models: which cards appear and in what order, each chance,
  each verdict at that warning level, "what happened" and whether StarWatch was right, the game's label, the dated
  "what StarWatch knows" line and its last-season sentence, and the note for a team with no star. **0 problems.**
  Also: 100 random runs (40 with the clock set to January 2027 for the "may already have been played" note), an empty
  upcoming file (the app shows a message instead), an upcoming file built before the newer columns existed, a missing
  lead-time table, and an input forced outside the trained range (the card adds its note). Never "nan", "None" or a
  player ID on the page. These runs use a stand-in for Streamlit that records what the app prints; the app itself was
  also run on the Mac in real Streamlit (before the last round of wording changes). The notebook was rerun after these changes: every earlier printed number,
  `model.joblib` and every earlier results file are unchanged.

## Systematic review (December 10): every part checked against a fixed list
Instead of looking for problems one at a time, every file was read end to end against the training logic, every
number in the write-ups was checked against the notebook's output, every brief requirement was matched to where it
is met, and the app was tested on every case (above). What it found, all fixed:
- **How far ahead (the biggest finding).** Every number on the "How good" tab uses inputs from exactly 14 days
  before each game, but the upcoming tab listed games 10 to 21 days after the download, and for games 10 to 13 days
  out it held back results it had already downloaded. `model.ipynb` ("How far ahead") now scores the model with
  inputs 10, 14, 17 and 21 days old. Decided on validation (2022-23, the model trained on the training seasons):
  6.5%, 5.8%, 2.5% and 1.4% below the combined rule on all games; 9.0%, 7.5%, 2.5% and 1.6% on healthy-star games,
  the model card's own measure (biggest stars 5.2%, 6.0%, 0.9%, -1.6%). Only 10 and 14 days clear the card's 5% bar. Reported on the test seasons (the tested model): 9.9%, 9.1%, 7.0% and 5.1% (biggest
  stars 7.7%, 6.0%, 4.1%, 2.6%), and the average predicted chance stays within 1.5 points of the real sit rate at
  every age. So the app now lists only games 10 to 14 days after the download and uses every result before the
  download day: every card it shows is covered by the tested record, and its limits panel gives these numbers.
- **A wrong sentence on three biggest-star cards (December 10 data).** "He wasn't a star last season" also showed for stars
  who were stars last season but missed the whole season (no games means no rows, so no last-season record). The
  model's inputs were right (a typical star's last season, exactly as in training); only the words were wrong. The
  upcoming file now carries `STAR_LAST_SEASON`, and the card says "He was a star last season but didn't play."
- **The upcoming card's facts were in the present tense,** though they describe an earlier day. The card now says
  which: "What StarWatch knows (results before Dec 10, 12 days before this game)", with the facts in the past tense.
- **Exact scores:** the app's CSV reading could misread the last digit of a number (5 test games off by up to 1.1
  points, no verdict changed at 20%). Fixed with `float_precision="round_trip"` (see "App scores live").
- **Neutral-site card order:** at a neutral site both stars are "away", so their order was arbitrary and could be the
  reverse of the game's label (5 of 3,621 test runs). Cards now follow the label, picked team first.
- **A resumed download could carry the wrong date.** `get_current.py --resume` finished on a later day would have
  stamped that day on the earlier results, shifting every cutoff. The date is now written with the game logs.
- **The leakage test now covers upcoming games,** built exactly the way the app builds them (part two above), and `build_current.py` now warns if any
  upcoming input falls outside the range the model was trained on (none on December 10).
- **Out-of-date words:** two docs still said "a date outside the star list's season is refused" (a check of the old
  typed-in form) and listed "run the app on the Mac" as to do; the diagram still said "answers"; `data.md` said the data "is not updated" though this season's snapshot is refreshed by hand; a code
  comment said travel to a neutral site is 0 (it is measured as if at the team's own arena); "has a last season"
  now reads "played as a star last season". `data.md` now also says plainly that players appear only as NBA.com's
  public ID numbers.

## Final pass (December 10): the rubric line by line, and every quoted number traced to the notebook
- **Numbers that had no home in the notebook.** Several "what the alternative would have done" numbers on the model
  card and in the video plan had been computed in side checks only, so the notebook could not reproduce them. It now
  has a section, "The decisions: what the alternative would have done", that prints each one: the under-10-minutes
  target (134 of 37,794 games flip, 23.0% → 23.4%), a 7- or 21-day lead time (AUC 0.734 and 0.653 vs 0.680 on
  validation), the test cost without last-season minutes (6,369 vs 6,420), the
  random split (AUC 0.776 vs 0.733), the 0.5 cutoff (cost 7,889, wasted tickets 16.8 per 100) and the fair miss-rate
  baseline (7,234). A new cell under "Where it is weakest" prints healthy-star games by season (11.9%, 13.0%, 8.0%
  below the combined rule) and how often healthy stars sat in risky games vs good bets (27.2% vs 14.0%). Every one
  matched the number already written down.
- **One sentence in this log was wrong** (the lead-time note under "Other checks"; corrected there).
- **Words that the 10-to-14-day change had left behind:** the app's first screen said it uses "only what's known two
  weeks before the game" (upcoming games use results up to the download day, 10 to 14 days before; now "about two
  weeks"), and the notebook's note above the lead-time table still described the 10-to-21-day list.
- **"27 of 30 teams right now"** in the limits panel was counted from the teams in the listed games, which would
  undercount in a week when a team with a star has no game listed; it now reads "27 of the 30 teams in the games
  listed".
- **Inputs outside the trained range.** The fan can only pick real games, and the build already warned, but the app
  itself said nothing. A card with any input outside the range the model learned from now says so.

- **Run in real Streamlit (December 10, final version):** both tabs and the limits panel render, with no errors and
  no "nan". One display problem showed up there: the chance was rounded to the nearest percent, so a star at 19.6%
  showed "20%" next to "Good bet" while the app says Risky means 20% or higher (100 of the 6,205 biggest-star cards
  at the default). The chance is now shown rounded down (19.6% shows as 19%), so the number and the verdict agree
  at every slider level for every past and upcoming card (checked: 0 disagreements). No verdict or count changed.

- **Run on a second machine (a Mac with an Apple chip, December 10).** `model.ipynb` was run top to bottom there.
  Every results table came out identical to this copy (same MD5), and the tested model's predictions are identical.
  The model retrained for upcoming games gives identical chances on every upcoming game; on past games (which it is
  never used for) it differs by at most 1.3 points, because travel miles differ in the 13th decimal between numpy
  builds and that can move a split point. The saved `model.joblib` is the one every check in this log was run on.

## Not verified
- The 4:1 cost ratio is my judgment. The ticket-price drop behind it is from Kaplan (2022), not my data.
- Whether a fresh download matches the original files: run `src/get_data.py` then `src/compare_raw.py` (see `data.md`).
