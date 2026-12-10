# AI Disclosure

**AI used:** Claude

## What AI did

Claude wrote the code for the project. It built the dataset from NBA.com game logs, wrote the code that calculates the 15 inputs I chose for the model, and wrote the notebook, the Streamlit app, and the scripts that pull this season's games. It ran the checks I asked for, including a test to make sure the model never uses future data, a test of the app across every past game, and a clean rebuild from scratch to confirm the numbers matched. It also looked up outside details like player trade dates and ticket-price research, and wrote the first drafts of the model card, data note, and verification log.

## What I did

I made the five main decisions the project is built around:

- Who it is for and the decision: a fan deciding whether to buy or skip a game about two weeks ahead, with one row per star per game.
- The target: whether the star misses the entire game.
- The timing: predicting 14 days out using only what is known at that point, with no injury report.
- The test setup: splitting by season instead of at random, and requiring the model to beat the best simple rule of thumb rather than a weak baseline.
- The cost of mistakes: treating a wasted ticket as about 4x worse than skipping a game the star plays, which sets the warning cutoff at 20%.

Claude tested the other options for each of these and measured what would change. I checked the work against the assignment brief, tested the app on my computer, deployed it live, and put together the final submission and video.

## Where I overrode it

- The first version of the "game coming up" tab made fans type in missed games, team record, and days off. I pushed back because a regular fan wouldn't know those numbers and the data already had them. Now the fan only picks a team and a game, and the app fills in the rest.
- It built that tab on a one-time download of this season's data without mentioning that the numbers wouldn't update on their own. I had it show the download date in the app, warn when listed games have already been played, and explain that the data is updated by hand.

## Where it was wrong

The app originally listed upcoming games up to three weeks away, even though the model had only been tested at two weeks out. A full review showed that three weeks out, the model barely beat a simple rule of thumb. The app now only lists games 10 to 14 days away, where testing shows it actually works.
