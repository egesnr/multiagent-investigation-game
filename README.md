# Multi-Agent Investigation Game

An open-world suspect interview. You are the suspect; the investigator, Dana Whitfield, is a model.

> This is the `baseline` branch. The room is run by the `interview/` package. The original pipeline is still here, untouched: `ENGINE=v1 python server.py`.

## How a turn works

```
your answer ──┬──> Dana           file + policy + the whole conversation + her notes so far
              │                   she prepares (sets your answer beside everything before it), then speaks
              │
              └──> record keeper  sets the new answer beside each earlier answer and each item
                     │            in the file; what cannot both be true becomes a note
                     ├─> second look   does the note read the words correctly?
                     ├─> raised?       did Dana put an open point to you, did you explain it?
                     └─> points, decided in code → board, meter, and Dana's notes for the next turn

after the last question ──> the records are opened → yellow turns red or comes off → ending
```

The two sides run at the same time, so you wait for the slower one, not for both. Dana sees the notes but never the points; you see the points.

| File | What it does |
|---|---|
| `interview/dana.py` | her one prompt: prepare, then speak |
| `interview/record.py` | the record keeper, its checks, and every point value |
| `interview/verdict.py` | admissions, the records check, the ending |
| `interview/engine.py` | the game loop |
| `interview/case.py` | reads any case file |
| `interview/llm.py` | which models are asked, in which order |

Whatever costs you a lot is a question of its own to the model, never one more item on a list: whether a point was really raised, whether you really took a claim back, whether you really admitted intent, whether a record really proves you wrong.

## Points

| | yellow (suspicion) | red (settled, stays) |
|---|---|---|
| an explanation the records can check | 24 or 12 | 60 or 30 if they prove it false |
| something that does not fit | 12 or 6 | 30 or 15 once she raised it and you could not explain it |
| giving no account when asked | | 0, 15, 25, 40 |
| admitting you meant to keep it, or kept quiet so nobody would find out | | 80 |
| abuse or threats | | 15 |

80 red ends it as fraud, never before your third answer. Yellow never convicts: at the end it turns red or comes off. Below 80 the ending is a broken rule, or nothing at all if your account held.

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

Every interview is saved to `interview_logs/`, with what was put on the record and what was dropped, turn by turn.

## Deploy (Render)

`render.yaml` defines the service. On Render: **New → Blueprint**, pick this
repo, and set `GOOGLE_API_KEY` when prompted. It runs one uvicorn process on
`server.py` — keep it at one instance, since game sessions live in that
process's memory. The free plan sleeps when idle, which ends any interview in
progress.
