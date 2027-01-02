# Multi-Agent Investigation Game

An open-world suspect interview. You are the suspect; the investigator, Dana Whitfield, is a model.

> This is the `v2-judge` branch: V2 of the game. V1, the original pipeline, is on `main`; the plain version that V2 has to beat is on `baseline`. Both are still in here and still play: `ENGINE=v1` or `ENGINE=baseline`.

## How V2 works

```
your answer ──> JUDGE ──> code ──> DANA ──> her next question            2 calls, 8 times
                a form    points,    picks a direction,
                          potential,  writes the question
                          directions

the last answer ──> THE PLACES ANSWER ──> JUDGE ──> code ──> ending      2 calls, once
                    restaurant, Ravi...    reads them
```

An accusation is split into the things that have to be shown. In the restaurant case: they **spent** it, it was **personal**, they **knew** and hid it. Each starts weak, medium or strong, depending on how much somebody innocent would have to explain.

| Who | Sees | Does |
|---|---|---|
| Judge | the file, the charges, the interview, what is on record | fills in one form per answer. No points, no advice |
| Code | the form | checks every quote, counts, works out which directions are open |
| Dana | what the judge reads, where each charge stands in words, her directions | picks one and writes the question |
| The places | only what each of them knows | answer once, after the interview |

Nobody in the room sees what the places know.

| Strength | Points | What an innocent person would need | What answers it |
|---|---|---|---|
| weak | 30 | to have forgotten, or not looked | an ordinary reason |
| medium | 60 | something particular to have happened | telling what happened |
| strong | 85 | several odd things at once | something that can be checked |
| certain | 100 | nothing is left | |

80 is enough. An account that holds takes a charge down a step. To hold it has to say what happened as a fact, fit the evidence, and not clash with itself; the judge answers those three and the code puts them together. Words that close the last innocent explanation take a charge up a step and bring down the account it stood on. Strength is worked out from the start every time, so a story that collapses gives back what it won. Only a record can lower a strong charge.

**Now** is where it would end this minute. **Potential** is where it ends if everything they disputed is a lie. Between them they tell Dana where to ask: what the records will settle does not need a question.

Lies, dodged questions and nonsense cost 5, 10, 15, then 20, on every charge. A lie proves nothing by itself: it costs the story it held up, and the penalty. What raises a charge is the new evidence that broke it.

| Shown | Ending |
|---|---|
| not both of the acts (spent, personal) | walks free |
| both acts, not the knowing | policy violation |
| all three | arrested |

| File | What it does |
|---|---|
| `v2/case.py` | reads the `"v2"` block of a case file |
| `v2/brief.py` | the one text the judge and Dana share |
| `v2/judge.py` | the form, and what the code accepts from it |
| `v2/board.py` | points, potential, penalty, endings, her directions |
| `v2/dana.py` | the investigator |
| `v2/records.py` | the places, the last reading, the report |
| `v2/engine.py` | the game loop |
| `v2/page.py` | V2 behind the page that is there now |

### Writing a case

Add a `"v2"` block: the accusation in one sentence, the charges with the facts behind them and their starting strength, and for each place a few sentences on what it knows. End with a closing sentence such as "There is no explanation for this charge other than what is written here": it answers everything you did not think of. `restaurant_case.json` has one; `overtime_case.json` does not yet.

```bash
python play_v2.py            # in the terminal, with the judge, the points and her directions on show
python play_v2.py --quiet    # as a player sees it
python tests/test_v2.py      # offline, no key needed
```

### Checking it

| | What it tells you | How |
|---|---|---|
| The rules | points, penalty, directions and endings come out right. The model's answers are written by hand, so this says nothing about a model | `python tests/test_v2.py` |
| The judge | 22 answers whose right form is known: right charge, right effect, does the account hold | `python playtests/judge_exam.py gemini-3.5-flash-lite 3` |
| Dana and the whole game | read it: does each question rest on their words, put two things side by side that do not fit, get somewhere; does the ending match the records | `python play_v2.py` |

On 2 January 2027 the judge's exam gave 92% on Gemini 3.5 Flash-Lite (58 of 63, before the last change of wording) and 70% on Nemotron 3.5 Super (62 of 88, over several wordings). Nemotron is a backup for the judge, not a first choice. Three whole games are in `playtests/results/2027-01-02_v2/`.

## Comparing detectives

The main test is whole games. A strong model plays the suspect, five questions a game, and another one judges without knowing which engine it reads.

```bash
git worktree add ../challenger challenger
python playtests/duel.py new out/run1 baseline challenger      # deals five suspects to each engine
python playtests/suspects.py out/run1                          # one role file per game, for whoever plays it
python playtests/duel.py serve baseline out/run1 &
python playtests/duel.py serve challenger out/run1 &
python playtests/judge.py brief out/run1                       # once all games are over
python playtests/judge.py report out/run1                      # once the judges have written their marks
```

The judge marks, after every answer, how well the suspect could still pass for innocent (10 to 0). What the interview takes off that mark is the result. Every question also gets a mark out of 5 and a label: follows, connects, jumps, repeats, no question.

`moments.py` and `run_moments.py` are a quick alarm: moments from games Ege played, where she only says the next line again. The engines run on one model, set with `TEST_MODEL`.

## Run

```bash
pip install -r requirements.txt
python server.py        # http://127.0.0.1:8000
python play_v2.py       # V2 in the terminal; play.py is the baseline
python tests/test_v2.py          # offline, no key needed
```

A `.env` with `GOOGLE_API_KEY` is enough. `NVIDIA_API_KEY` adds a free backup (Qwen 4, then Nemotron) for when Gemini's daily quota is gone.

| Setting | Default | |
|---|---|---|
| `GAME_PROVIDER` | `gemini` | `nvidia` is free too; `deepseek` is paid and only used if you set it |
| `GAME_TALK_MODELS`, `GAME_WORK_MODELS` | see `interview/llm.py` | comma-separated, best first |
| `CASE_FILE` | `case_files/restaurant_case.json` | |
| `ENGINE` | `v2` | `baseline` or `v1` run the older ones |

Every interview is saved to `interview_logs/`, turn by turn.

## Deploy (Render)

`render.yaml` defines the service. On Render: **New → Blueprint**, pick this
repo, and set `GOOGLE_API_KEY` when prompted. It runs one uvicorn process on
`server.py` — keep it at one instance, since game sessions live in that
process's memory. The free plan sleeps when idle, which ends any interview in
progress.
