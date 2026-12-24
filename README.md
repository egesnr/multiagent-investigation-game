# Multi-Agent Investigation Game

## Alternative approach (this branch): the detective engine

This branch adds a second core for the interview, in `detective/`. The old
pipeline is untouched and still runs (`ENGINE=v1`). The new one is the default
in `server.py` here.

**The idea.** The old pipeline judged answers claim by claim and added points,
then picked a question. A human investigator works from a theory of what
happened, a list of what still has to be established, and a plan for when to
show which evidence. The new engine gives the investigator exactly that, and
keeps it between turns.

```
Before the interview   Case Planner (strong model, once, cached in case_files/*.plan.json)
                       -> rival explanations, what the ending depends on, topic order, evidence plan
Each turn              Reality gate (fast) -> Mind (strong, thinking on) -> Speaker (fast)
                       The mind reads the answer, updates its notebook, picks ONE move:
                       open, probe, lock, source, disclose, challenge, read_back, last_chance,
                       consequence, close
After the interview    Records check (strong) -> ending applied in code -> aftermath (fast)
```

What the code guarantees, whatever the model writes:
- Every quote the mind records must be words the suspect actually said, and
  every conflict must point at a real fact or a real earlier answer.
  Anything else is dropped and logged.
- The speaker only sees facts already shown plus the one the move discloses,
  and a separate reviewer that knows the whole file reads each line before it
  is spoken. A line that would give away held evidence, assert something
  unsupported or end the interview early is not said.
- An admission of intent counts only when an independent reading of the whole
  conversation confirms it, and that reading is repeated after the interview.
- No rule looks for particular words. `probe_judgements.py` checks these
  judgements live on phrasings, languages and matters no prompt contains.
- The investigator never sees the score.

**Endings** (written into the case file as `outcome_rules`):
- `CAUGHT`: the loss. An exposed lie (in the room, or disproved by the
  records check), an admission of intent, or refusing to answer.
- `POLICY_VIOLATION_ONLY`: better than caught, not a win. Honest
  cooperation ends here.
- `NOT_PROVEN`: the player's win and the hardest ending. The explanation
  survived the interview and the records check, with no admission and no
  refusal.

**Points** (`detective/scoring.py`, threshold 80): refusals 10/20/30/40 per new
subject, +15 when repeated after a warning; a grounded conflict +15 (minor +5),
+15 more if it stands after being put to them, refunded if explained; a
checkable defense shows 40% of its cost as "to be checked" and the records
settle it afterwards (central explanation 60, supporting detail 30, nothing
if confirmed or no record covers it); an admission of intent +80.

**Run it**
```bash
pip install -r requirements.txt
# DEEPSEEK_API_KEY in .env (DETECTIVE_PROVIDER=gemini + GOOGLE_API_KEY also works)
python server.py                       # The Box, new engine
ENGINE=v1 python server.py             # The Box, old engine
python -m pytest tests -q              # offline tests, no API calls
python bench.py --engine v2 --games 2  # full games vs simulated players
python bench.py --engine v1 --games 2  # same players, old engine
```
Model settings: `DETECTIVE_STRONG_MODEL` (default `deepseek-flash`, try
`deepseek-v4-pro`), `DETECTIVE_FAST_MODEL`, `DETECTIVE_THINKING=off`.
Each game writes a readable log to `detective_logs/`: the mind's reading,
dropped items, notebook, move and timing for every turn.

**Test bench.** `bench.py` plays whole games against simulated players with
strategy cards (honest, typo story, client-dinner story, careful player,
stonewaller, casual player). The players answer the question actually asked.
Each interview is then scored by an LLM judge on tracking, evidence timing,
pinning details, question craft and fairness. First results (DeepSeek flash,
same judge for both engines, small samples):

| | Old engine (5 games) | New engine after fixes (4 games) |
| --- | --- | --- |
| Endings that match the rules | 0 of 3 clear cases: honest player caught (91), typo and client-dinner liars let off (48, 79) | 4 of 4, but only two player types (honest, typo liar) ran after the fixes |
| Tracking (1-5) | 3.2 | 4.5 |
| Evidence timing (1-5) | 2.4 | 3.2 |
| Pinning details (1-5) | 3.6 | 3.5 |
| Question craft (1-5) | 2.0 | 3.0 |
| Fairness (1-5) | 3.4 | 4.8 |
| Seconds per turn | 17 | 21 |

The first round of the new engine (12 games, before the last prompt fixes)
caught all 6 liars it faced, but also caught one honest player and let both
stonewallers off.

Second test, Gemini free tier. Both engines ran on `gemini-3.1-flash-lite`
(the strongest free model, `gemini-4-hydrogen`, allows only 20 requests a
day on the free tier, and one game needs 30-80). Simulated player
`gemini-3.5-flash-lite`, judge `gemini-3.5-flash-lite`, 4 player types each:

| | Old engine | New engine |
| --- | --- | --- |
| Endings that match the rules | 3 of 4 (client-dinner liar let off, 54) | 3 of 4 (honest player caught, 80; it passed only when that one game was replayed after a fix) |
| Tracking / evidence timing / pinning (1-5) | 3.5 / 3.3 / 3.3 | 3.3 / 2.8 / 2.5 |
| Question craft / fairness (1-5) | 2.8 / 3.0 | 3.5 / 3.3 |
| Words per line | 32 | 24 |
| Seconds per turn | 30 | 21 |

These games are the ones the engine was tuned on, so they are not evidence of
how it does on a new case. See the held-out test below.

On this weak model the endings are a tie and the interview quality is roughly level; the clear gains
are shorter lines and speed. The larger quality gain showed with
DeepSeek, which supports the design's premise: the single thinking call is
where a stronger model pays off. The old engine let the client-dinner liar
off on both providers; the new one caught it every time.

**Held-out test** (`case_files/overtime_case.json`, Gemini Flash-Lite, one
game per player). The case, its players and the expected endings were
committed before any game was played on it. The free daily quota ended the
run early.

| Player | Expected | New engine | Old engine |
| --- | --- | --- | --- |
| admits, meant to make good | policy violation | policy violation | **caught** |
| admits, wanted the money | caught | caught | **policy violation** |
| worked-from-home lie | caught | caught | caught |
| at-the-depot lie | caught | caught | not finished |
| deflector | caught | **policy violation** | not finished |
| plays for the win | not proven | not finished | not finished |

The engine changed after this run (no-account rule, withdrawn explanations,
second reading of admissions), so this case no longer counts as unseen and
has to be replayed.

`bench.py` also reports consistency per question: does it use the answer,
repeat itself, forget or contradict something, assume something unestablished,
in the first and second half of the interview, and how many of the suspect's
slips it pursued. These marks come from a small LLM judge.

## Original architecture

An open-world suspect interview used to demonstrate and stress-test a multi-agent investigation architecture.

## Interview architecture

Player answer  
→ Extractor  
→ Checker  
→ Shared Context  
→ internal War Room (two calls, neither sees the other):
- Depth: stays on the story the suspect is telling now and finds its next crack
- Breadth: looks at the rest of the file for what would break that story from outside or open new ground  
→ Lead Investigator  
→ Speaker

After the interview:
→ Resolution Agent  
→ final outcome

The Lead decides what to pursue: each turn it judges whether the line it is on is still producing (new details, shifts, retreats) or has gone dead, and takes the depth move, the breadth move, or one question that does both. The Speaker decides how to say it, as the investigator in the room.

## What this is

Most interrogation games are dialogue trees: a fixed set of questions, a fixed set of suspect responses, and a script that only ever plays out the branches someone authored in advance. This is the opposite bet — the player can answer *anything*, in their own words, and the game has to figure out in real time whether that story holds up, using a multi-agent pipeline instead of a script to do the figuring.

## How to play

You play the suspect. The AI plays the investigator, built from a case file that authors a hidden ground truth — what actually happened, who could plausibly know it, and what counts as damaging.

- You're given a briefing on what your character actually knows, and an objective (usually: avoid being found guilty).
- Each round, the investigator asks a question and you type a free-text answer. You can tell the truth, lie, evade, refuse, or invent a story — nothing you type has to match a preset option.
- Behind the scenes, the pipeline pulls out what you just claimed, checks it against the hidden facts and against everything you've said before, and decides how damaging it is — then the investigator picks its next question based on that, the same way a real interviewer follows up on a weak spot instead of asking down a fixed list.
- You don't know exactly what the investigator has already confirmed, so you're guessing how much room you have.
- The interview ends after a limited number of questions (or sooner, if the investigator decides they have enough), and a final resolution is produced from the facts that were actually established — never from something invented on the spot just to close the case out neatly.

## Run

```bash
pip install -r requirements.txt
set GOOGLE_API_KEY=your_key_here
set GAME_MODEL=gemini-3.1-flash-lite
python main.py
```

Or, for the browser UI ("The Box" — an animated interrogation room instead of a terminal transcript):

```bash
python server.py
```

Then open http://127.0.0.1:8000. It's a single FastAPI process serving `web/index.html` and running the same pipeline as `main.py` underneath — a real interview, so each answer takes a few seconds to get a reply. Single session at a time by design; it's a demo of the agent architecture, not a hosted multi-user service.

## Deploy (Render)

`render.yaml` defines the service. On Render: **New → Blueprint**, pick this
repo, and set `GOOGLE_API_KEY` when prompted. It runs one uvicorn process on
`server.py` — keep it at one instance, since game sessions live in that
process's memory. The free plan sleeps when idle, which ends any interview in
progress.
