# Multi-Agent Investigation Game

An open-world suspect interview. You are the suspect; the investigator, Dana Whitfield, is a model.

> This is the `baseline` branch: the plainest version that plays. Its only job is to be the line that cleverer versions have to beat. The engine that used to have this name, with a record keeper and notes, is on the `challenger` branch. The original pipeline is still here, untouched: `ENGINE=v1 python server.py`.

## How a turn works

```
your answer ──┬──> Dana     case file + policy + goal + the interview as a chat ──> her next question
              └──> scorer   what did this answer do? ──> points, decided in code
```

Two model calls, side by side. Dana's prompt says what she holds and that she should ask her next question. It has no advice on how to think or what to ask, and she sees no notes and no points.

| File | What it does |
|---|---|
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

`playtests/` puts `baseline`, `challenger` and `main` through the same thing, on the same model.

- `moments.py`, `run_moments.py`: moments from games Ege played. Everything up to the moment stays as it was, she only gets to say the next line again, three times.
- `table.py`: live games, dealt as A, B and C so the player does not know who is who. The player holds facts, not lines, so a different order of questions does not break the game.

The other two engines are read from worktrees next to this folder:

```bash
git worktree add ../challenger challenger
git worktree add --detach ../main_engine main
python playtests/run_moments.py challenger out 3
```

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
