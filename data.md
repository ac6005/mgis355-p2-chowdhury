# Data note (Option A, real data)

## Source and how it was obtained
- **Source:** NBA.com statistics (stats.nba.com), two endpoints: `PlayerGameLogs` (every player's regular-season games,
  2014-15 to 2025-26) and `PlayerAwards` (All-Star and All-NBA selections).
- **How:** the original files were downloaded on November 15, 2026. `src/get_data.py` re-downloads them with
  [nba_api](https://github.com/swar/nba_api), an open-source Python client for those endpoints, and
  `src/compare_raw.py` checks a fresh download against the originals (not yet run on a fresh download; listed under
  "Not verified" in `verification.md`).
- **No personal information:** players appear only as NBA.com's public player ID numbers, kept as the key that links
  a star's games; there are no names, contact details or anything else about a person, and the app never shows an ID.
- **Raw files are not in the repo:** they contain player names. `src/build_star_games.py` turns them into the four
  name-free files below.

## Terms of use
NBA.com's Terms of Use (section 9, "NBA Statistics") allow NBA statistics for "legitimate news reporting or private,
non-commercial purposes" with prominent attribution to NBA.com, and bar use with gambling, fantasy games or commercial
products, or in a regularly updated statistics database without consent. Section 1 bars public or commercial use of site
materials without permission. This is a non-commercial class project: the data credits NBA.com, the past seasons are
fixed, this season's snapshot is refreshed only by hand (not a regularly updated database), and the app says not to use
it for betting or fantasy. A public app and repository are a gray area under section 1, so the repository holds only derived, name-free statistics and the app credits NBA.com. **Data: NBA.com.**

## Files
| File | Rows | Columns |
|---|---|---|
| `data/star_games.csv` | 37,794 (one star × one scheduled team game) | SEASON, TEAM_ID, TEAM_ABBREVIATION, GAME_ID, GAME_DATE, MATCHUP, WL, HOME, PLAYER_ID, MIN, APPEARED, PLAYED_10 |
| `data/team_games.csv` | 28,878 (one team × one game) | SEASON, TEAM_ID, TEAM_ABBREVIATION, GAME_ID, GAME_DATE, MATCHUP, WL |
| `data/star_rank.csv` | 500 (one star × one season) | SEASON, PLAYER_ID, HONORS (All-Star + All-NBA selections in the 3 previous seasons), LAST_PRA (points + rebounds + assists per game last season, any team; blank if he didn't play or it was before 2014-15). Used only to pick each team's biggest star in the app, not as a model input |
| `data/next_season_stars.csv` | 46 (one star going into 2026-27) | SEASON, PLAYER_ID, HONORS, LAST_PRA: the 2026-27 stars, with the same selection count and tiebreak as `star_rank.csv` |
| `data/upcoming_games.csv` | 117 (one star × one game 10–14 days after the download; 37 games) | AS_OF, SEASON, GAME_ID, GAME_DATE, TEAM_ABBREVIATION, MATCHUP, ARENA, PLAYER_ID, HONORS, TOP, N (his team games before the download day), DAYS_OUT (days from the download to the game), STAR_LAST_SEASON (1 if he was a star last season, so the app can say why he has no last-season record) and the 15 model inputs. Feeds the app's "game coming up" tab; built by `src/build_current.py` |

Raw game log: 307,144 player-game rows, 1,632 players. Awards: 730 rows for 100 players. Stars: 93 players,
476 star-seasons, Oct 28 2014 to Apr 12 2026. Target `SAT = 1 - APPEARED`; sit rate 23.0%.

## This season, for the app's upcoming games
- **Source:** the same NBA.com stats site: `PlayerGameLogs` for 2026-27 so far, `CommonTeamRoster` for each team's
  current roster (player and team IDs only), and NBA.com's season schedule (played and upcoming games, arenas,
  neutral sites). Downloaded once with `src/get_current.py` on **December 10, 2026**: 342 games played, 888 still
  to play.
- **Not a live feed and not training data.** It is a one-time snapshot, refreshed by hand (README), so the app never
  calls NBA.com while it runs; that keeps the app working on a cloud server NBA.com may block, and keeps clear of the
  terms' ban on a regularly updated database. These games were never used to train, choose or test the model.
- **Built like the past seasons:** `src/build_current.py` gives each star a row for every game of his team by the
  same stint rules, takes his current team from the rosters (8 stars moved since last season), and computes the 15
  inputs with `build_table`, using every result before the download day (nothing after it is known). Only games
  10 to 14 days after the download are listed: with older inputs the model's edge over a simple rule fell under the
  model card's 5% bar on the validation season (`model.ipynb`, "How far ahead").
- Raw files (`raw/current/`, game log with names) are not committed.

## Three problems the file hid, and what I did
1. **Missed games have no row at all.** The game log only lists games a player played, so the outcome I want to predict
   is invisible. *Fix:* rebuilt every team's schedule from the logs and gave each star a row for every game his team
   played while he was on its roster; no row in the log means he sat.
2. **Roster moves have no dates.** The file shows where a player played, not when he was traded, signed or waived.
   (a) Games between a star's last game for one team and his first for the next are dropped, because they can't be
   assigned to either team. (b) Worse, a star who joined a team before he first played for it, or left after his last
   game without playing for the new team, got fake "sat" rows for games he was not on the roster for. An audit found six
   such cases; I checked each against the public transaction date and dropped the rows outside it (170 rows, all fake
   sits, listed in `src/build_star_games.py`). This changed the checkpoint numbers from 37,964 rows / 23.4% to
   37,794 / 23.0%.
3. **Stars who missed a whole season are missing.** No games played means no rows. Of 500 star-seasons the award rule
   expects, 24 are absent: 12 are retirements (correctly absent) and 12 are season-long injuries or holdouts, three of
   them in the 2025-26 test season. These are the most extreme sits, so the sit rate is slightly understated, and the
   app says not to use it for a star who has missed every game so far that season (and adds a note when one has).
   The season after, such a star has no last season on record, so the model uses a typical star's last season, in
   training and in the app alike; the app says he was a star but didn't play (three biggest stars in the December 10 download).

## Smaller things checked
- Regular season only: every game ID starts with `002` (no preseason, play-in or playoffs).
- 82 games per team in full seasons; 2019-20 (64–75, stopped by COVID) and 2020-21 (72) are short.
- 88 games of the 2020 restart were all played near Orlando; travel is measured to Orlando for those.
- 10 neutral-site games in 2024-25 and 2025-26 (Mexico City, Paris and similar, and the NBA Cup semifinals in Las
  Vegas) list no home team; both teams count as away, and the app lists each under both teams. Earlier seasons list
  such games with a home team.
- One star row has 0 minutes listed (he played seconds); it counts as played.
- Two star-seasons have 83 rows: the two teams had played different numbers of games at the trade. That is correct.
- 2020-21 and 2021-22 had COVID postponements, so the schedule as played differs a little from the one published two
  weeks earlier. Likewise, since 2023-24 two games per team each December are set only once NBA Cup group play ends.
  Not fixable from this data; noted as a limit.
