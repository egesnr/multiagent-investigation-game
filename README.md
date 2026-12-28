# Multi-Agent Investigation Game

An open-world suspect interview. You are the suspect; the investigator, Dana Whitfield, is a model.

> This is the `baseline` branch: the plainest version that plays. Its only job is to be the line that cleverer versions have to beat. The engine that used to have this name, with a record keeper and notes, is on the `challenger` branch. The original pipeline is still here, untouched: `ENGINE=v1 python server.py`.

## How a turn works

```
your answer ──┬──> Dana     case file + policy + goal + the interview as a chat ──> her next question
              └──> scorer   what did this answer do? ──> points, decided in code
```

Two model calls, side by side. Dana gets the brief in `interview/brief.py`: what she holds, the rules of the game and its goal. The same file is on the `challenger` branch, so engines differ in how they work and never in what they know. Then she is told to ask her next question. It has no advice on how to think or what to ask, and she sees no notes and no points.

| File | What it does |
|---|---|
| `interview/brief.py` | what every investigator is told, the same in all engines |
| `interview/dana.py` | the investigator, one plain prompt |
| `interview/score.py` | the scorer, every point value, the ending |
| `interview/engine.py` | the game loop |
| `interview/case.py` | reads any case file |
| `interview/llm.py` | which models are asked, in which order |

## Points

| | yellow (suspicion) | red (settled, stays) |
|---|---|---|
| an explanation the records can check | 20 | 60 if they prove it false |
| two things that cannot both be true | 10 | 25 once she raised it and it stayed unexplained |
| admitting the act or a broken rule | | 20, then 10 for each one more |
| admitting you meant to keep it or hide it | | 80 |
| refusing to answer | | 15 |
| abuse or threats | | 15 |

80 red ends it as fraud, never before your third answer.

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
python play.py          # or in the terminal
python tests/test_interview.py   # offline, no key needed
```

A `.env` with `GOOGLE_API_KEY` is enough. `NVIDIA_API_KEY` adds a free backup (Qwen 4, then Nemotron) for when Gemini's daily quota is gone.

| Setting | Default | |
|---|---|---|
| `GAME_PROVIDER` | `gemini` | `nvidia` is free too; `deepseek` is paid and only used if you set it |
| `GAME_TALK_MODELS`, `GAME_WORK_MODELS` | see `interview/llm.py` | comma-separated, best first |
| `CASE_FILE` | `case_files/restaurant_case.json` | |
| `ENGINE` | `baseline` | `v1` runs the original pipeline |

Every interview is saved to `interview_logs/`, turn by turn.

## Deploy (Render)

`render.yaml` defines the service. On Render: **New → Blueprint**, pick this
repo, and set `GOOGLE_API_KEY` when prompted. It runs one uvicorn process on
`server.py` — keep it at one instance, since game sessions live in that
process's memory. The free plan sleeps when idle, which ends any interview in
progress.
