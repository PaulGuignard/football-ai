# football-ai

[![CI](https://github.com/PaulGuignard/football-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/PaulGuignard/football-ai/actions/workflows/ci.yml)

**Who really creates danger on a football pitch?** Goals and assists only
reward the last touch. This project gives a value to every pass, carry and
dribble according to how much it raises the chances of scoring and then
uses those values to evaluate players beyond the usual stats.

**Status.** Work in progress. The data pipeline, the exploration and the
expected goals (xG) models are done, including a version that knows where the
keeper and the defenders stand and a neural network tried against it. Every
experiment is tracked in MLflow. A demo lets you drag a shooter and the
players around him on a pitch and get the xG back from an API running in
Docker. A first version of the value of every action is done, with expected
threat as a reference and VAEP. A scouting assistant now answers questions
about players in plain language with RAG over their Wikipedia pages, and it
cites its sources. Turning it into an agent that also queries the action
values comes next.

![Dragging the players on the pitch and ticking options, the xG updates each time](docs/figures/demo.gif)

## What's done so far

- **Data.** StatsBomb open data for four complete 2015/16 seasons of the
  Premier League, La Liga, Serie A and Ligue 1. That makes 1,517 matches and
  5.3 million events loaded into a DuckDB database by an idempotent
  pipeline that can be stopped and re-run without creating duplicates.
- **Exploration in SQL.** 37,481 shots studied in `sql/explore/` with a few
  findings along the way.
  - Only 1 shot in 10 ends up in the net.
  - Headers seem to score more than foot shots overall but less at every
    distance where they are taken up to 18 yards. It is a case of Simpson's
    paradox with distance as the confounder.
  - The shot angle adds information that distance alone doesn't give.
  - Shots from counter-attacks score 15.5% of the time against about 10% for
    the others even though they are taken from about the same distance.

  ![Where shots are taken and how often they score](docs/figures/shot_map.png)

  *The left map shows where the 37,481 shots of the four leagues were taken
  from and the right one shows how often each zone scores. Goals come from a
  much smaller area than shots.*
- **xG models.** A logistic regression and gradient boosting built first on
  eight simple inputs and then on the players' positions too, all tested on
  304 matches they never saw in training.

  | | Log loss ↓ | AUC ↑ |
  |---|---|---|
  | Naive baseline (same xG for every shot) | 0.317 | 0.500 |
  | Logistic regression | 0.264 | 0.788 |
  | Gradient boosting, default settings | 0.263 | 0.791 |
  | Gradient boosting, tuned | 0.261 | 0.796 |
  | Logistic regression with player positions | 0.257 | 0.804 |
  | Gradient boosting with player positions | 0.253 | 0.812 |
  | **Same with a distance constraint, served by the API** | **0.253** | **0.813** |
  | Deep Sets neural network on raw positions | 0.258 | 0.801 |
  | StatsBomb xG (professional model) | 0.250 | 0.818 |

  The logistic regression closes about 80% of the gap between the baseline
  and StatsBomb and its probabilities are well calibrated. Its coefficients
  confirm that pressure lowers the chances once distance is accounted for.
  They also hold one surprise because direct free kicks score 2 to 4 times
  more than open-play shots taken from the same distance.
  Gradient boosting tuned by cross-validation on whole matches does better
  on almost every fold but by too little to matter. The gain is about 0.001
  of log loss. With these inputs the limit is the data and not the model.
- **Players' positions.** StatsBomb's freeze frames show where everyone stands
  when the shot is taken. Four inputs computed from them in SQL count the
  defenders between the ball and the goal, measure the space around the
  shooter and say where the keeper is. They lower the log loss eight to nine
  times more than tuning did. The boosting with these inputs closes 96% of
  the gap between the baseline and StatsBomb on the test matches.

  ![Calibration with freeze frames](docs/figures/xg_calibration_v2.png)
- **A neural network on the raw positions.** A Deep Sets network in PyTorch
  reads every visible player as they are, in any order and in any number. It
  finds on its own most of what the four hand-built inputs bring and draws
  level with the logistic regression that uses them, but the boosting beats
  it on every fold. With 37,000 shots the inputs built from knowing the game
  still win, so the boosting stays the xG model of the project.
- **An xG that stays logical.** The demo showed a free kick worth more from
  54 yards than from 30 because a few long ones went in. A monotonic
  constraint now keeps the xG from rising with distance at no measurable
  cost, and two bugs that made scores differ from one machine to another
  were fixed along the way.
- **Experiment tracking with MLflow.** Every run keeps its settings, its
  scores and the trained model. Settings are chosen by cross-validation and
  the test set is only used once.
- **A demo behind an API.** The model is served by FastAPI in Docker and a
  Streamlit app draws the pitch in the browser, so the shirts follow the
  mouse and the xG updates when one is dropped. Options that never go
  together in the data, like a header from 50 yards, are ruled out. The
  inputs computed in Python for the API match the ones computed in SQL for
  training on all 37,481 shots, and a test checks it on every pull request.
- **The value of every action, a first version.** The 2.97 million actions
  of the four seasons are kept in order, with tackles, interceptions and
  the keeper's saves as context. Expected threat gives a first reference
  from where the ball is. VAEP then learns the chance of scoring and of
  conceding within the next ten actions with gradient boosting and values
  each action by how much it changes them.

  | Chance of scoring, on the test matches | Log loss ↓ | AUC ↑ |
  |---|---|---|
  | Average rate | 0.0558 | 0.500 |
  | Expected threat | | 0.763 |
  | VAEP | 0.0442 | 0.815 |

  Ranked on the danger they create with passes, carries and dribbles, the
  top players of the test matches include Di María, Salah, Mahrez and
  Joaquín. The models still run with default settings and the defensive
  part of the value is not reliable yet, as the project log explains.

  ![Expected threat of each zone of the pitch](docs/figures/xt_grid.png)
- **A scouting assistant with RAG.** The English Wikipedia pages of the
  players are linked to the StatsBomb names with checks on the name, the
  word footballer and the club, which finds a page for 99% of the 2,182
  players. They are cut into 30,579 passages and embedded with a
  multilingual model that runs on a laptop. A question finds the closest
  passages by meaning and by keywords (BM25) together, then an LLM answers
  from those passages only and cites them. Asked about something the pages
  don't say, it says so instead of making it up.

  The search was measured on 30 questions with known answers, as the share
  of questions with a right player in the first five passages.

  | Search | Right player in the first 5 | Questions in French |
  |---|---|---|
  | By meaning (embeddings) | 73% | 60% |
  | By keywords (BM25) | 53% | 30% |
  | Hybrid | 80% | 50% |
  | **Hybrid with the question translated, used by the assistant** | **90%** | **80%** |

  Questions in French are first translated into English by the LLM. Code
  then checks that the translation adds no player's name, so the LLM can't
  slip its own guess into the search.

Every step, decision and result is written up in the
[project log](docs/project_log.md).

## Roadmap

1. ~~**Expected goals (xG) model** giving the probability that a shot
   becomes a goal with a logistic regression and then gradient boosting.~~
   Done.
2. ~~**Experiment tracking** with MLflow and tuning by cross-validation.~~
   Done.
3. ~~**xG with the players' positions** to know where the keeper and the
   defenders stand when the shot is taken, with inputs built by hand and
   with a neural network on the raw positions.~~ Done.
4. ~~**Demo.** An app where you place a shot on a pitch and get its xG back
   from an API built with FastAPI and Docker.~~ Done.
5. **Action values.** The chance of scoring before and after each action.
   A first version with expected threat and VAEP is done. Tuning, ratings
   per 90 minutes and a transformer on longer sequences come later.
6. **Scouting assistant.** Ask questions about players in plain language.
   RAG over the players' Wikipedia pages with sourced answers is done and
   evaluated, in English and in French. An agent that also queries the
   action values and a chat page in the demo come next.

## Stack

Python, SQL (DuckDB), pandas, scikit-learn, PyTorch, MLflow, FastAPI,
Docker, Streamlit, matplotlib / mplsoccer, pytest, GitHub Actions, uv and
Git. For the assistant, sentence-transformers for the embeddings, BM25 for
the keyword search and an LLM on Groq called through the OpenAI client.

## Project structure

```
src/football_ai/    reusable code: features, xG and action value models, the assistant, MLflow tracking, the API
app/                the Streamlit demo and its pitch component
models/             the trained xG model served by the API
evaluation/         the questions used to measure the assistant's search
tests/              pytest tests, run on every pull request
scripts/            data loading, exploration, training and evaluation
sql/schema.sql      database schema
sql/features/       the tables the models learn from
sql/explore/        exploration queries
docs/               project log and figures
```

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                     # install the environment
uv run python scripts/04_load_events.py     # load the data (~25 min)
uv run python scripts/11_load_freeze_frames.py   # load the players' positions (~20 min)
uv run python -m football_ai.features       # build the features tables
uv run python scripts/07_evaluate_xg.py     # train and compare the xG models
uv run python scripts/10_tune_boosting.py   # tune the boosting, log runs in MLflow
uv run python scripts/12_compare_feature_sets.py   # with and without positions
uv run python scripts/13_compare_deep_sets.py      # the neural network
uv run python scripts/16_monotonic_xg.py    # the distance constraint
uv run python scripts/17_expected_threat.py # expected threat
uv run python scripts/18_train_vaep.py      # the action values
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs
uv run pytest                               # run the tests
```

The assistant needs a free API key from [Groq](https://console.groq.com),
written as `GROQ_API_KEY=...` in a `.env` file at the root of the project.

```bash
uv run python scripts/19_fetch_player_pages.py    # the players' Wikipedia pages (~30 min)
uv run python scripts/20_index_player_pages.py    # passages and embeddings (~45 min on a laptop)
uv run python scripts/21_ask.py "Which goalkeepers are good at saving penalties?"
uv run python scripts/22_evaluate_retrieval.py    # measure the search
```

The demo needs neither the data nor the scripts above since the trained
model is in `models/`. With [Docker](https://docs.docker.com/get-docker/):

```bash
docker compose up --build    # then open http://localhost:8501
```

## Data

Data provided by [StatsBomb](https://statsbomb.com) through its
[open data](https://github.com/statsbomb/open-data) repository. The 2015/16
seasons are used to show the method and the same pipeline could run on more
recent data.

The assistant reads the players' pages from
[Wikipedia](https://en.wikipedia.org), whose text is available under the
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) licence. The
pages are downloaded into the local database and are not stored in this
repository. Every answer links to the pages it comes from.