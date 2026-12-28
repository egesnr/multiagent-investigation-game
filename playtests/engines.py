"""
The three detectives behind one function: next_line(lines) -> what she says.

  baseline     this branch: one plain call
  challenger   the `challenger` branch: she prepares, a record keeper takes notes
  main         the original pipeline: extractor, checker, war room, lead, speaker

The lines so far are fixed. Whatever an engine keeps for itself (notes, claims,
boards) it builds up from those lines, answer by answer, as it would in a game.
All of them run on the same model. One process holds one engine.
"""

from __future__ import annotations

import contextlib
import copy
import fcntl
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

MODEL = os.environ.get("TEST_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
MAX_QUESTIONS = int(os.environ.get("TEST_QUESTIONS", "8"))      # the opening counts as the first


def _streamed(create, kw: dict, first: float, total: float):
    """Read as a stream, so a call that is stuck in the host's queue can really
    be dropped instead of holding its place there."""
    started, text, usage = time.time(), [], None
    stream = create(stream=True, stream_options={"include_usage": True}, **{**kw, "timeout": first})
    try:
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                text.append(chunk.choices[0].delta.content)
            usage = chunk.usage or usage
            if time.time() - started > total:
                raise TimeoutError(f"cut off after {total}s")
    finally:
        stream.close()
    message = SimpleNamespace(content="".join(text))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                           usage=usage or SimpleNamespace(prompt_tokens=0, completion_tokens=0))


def pace(client, slots: int = 3) -> None:
    """All processes together keep at most `slots` calls open: the free tier
    refuses the fourth, whatever the limit per minute says."""
    if getattr(client, "paced", False):         # the client is shared by every case
        return
    client.paced = True
    inner = client.chat.completions.create

    rest = Path(f"/tmp/rest_{os.environ.get('TEST_KEY', 'nvidia')}")

    def create(**kw):
        if "TEST_TEMPERATURE" in os.environ:        # otherwise the host's own default
            kw["temperature"] = float(os.environ["TEST_TEMPERATURE"])
        for i in range(40):
            with _slot(slots):
                # A refused call counts against the limit too, so after a
                # refusal everybody waits, not only the one who was refused.
                while rest.exists() and time.time() - rest.stat().st_mtime < 10:
                    time.sleep(0.5)
                started = time.time()
                try:
                    r = _streamed(inner, kw, first=45, total=170)
                    with open("/tmp/calls.log", "a") as log:
                        log.write(f"{os.getpid()} {time.time() - started:.1f}s {r.usage.prompt_tokens} in {r.usage.completion_tokens} out\n")
                    return r
                except Exception as exc:  # noqa: BLE001 - refusals and stuck calls are waited out
                    with open("/tmp/calls.log", "a") as log:
                        log.write(f"{os.getpid()} {time.time() - started:.1f}s {type(exc).__name__} {str(exc)[:80]}\n")
                    if i == 39:
                        raise
                    rest.touch()
            time.sleep(random.random())
    client.chat.completions.create = create


@contextlib.contextmanager
def _slot(slots: int):
    while True:
        for i in random.sample(range(slots), slots):
            f = open(f"/tmp/slot_{os.environ.get("TEST_KEY", "nvidia")}_{i}", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            with f:
                yield
            return
        time.sleep(0.2)


class Package:
    """baseline and challenger: both are an `interview` package."""

    def __init__(self, root: Path, case_file: str):
        sys.path.insert(0, str(root))
        from interview import dana, llm
        from interview.case import Case
        llm.models = lambda kind: [("nvidia", MODEL)]
        if os.environ.get("TEST_BASE_URL"):         # the same model from another host, when one quota is gone
            llm.NVIDIA.update(base_url=os.environ["TEST_BASE_URL"], key=os.environ["TEST_KEY"])
        pace(llm._client("nvidia"))
        self.dana, self.case, self.notes = dana, Case(str(root / case_file)), {}
        self.lock = threading.Lock()
        try:
            from interview import record
            from interview.engine import Game
            self.record, self.Game = record, Game
        except ImportError:
            self.record = None

    def _record(self, lines: list[dict]):
        """The record keeper's notes on every answer but the newest."""
        return self.read(lines[:-2]).result() if len(lines) > 2 else self.record.Record()

    def read(self, lines: list[dict]) -> Future:
        """The notes including the last answer here. Asked for as soon as that
        answer is in, as in the real game, so the next turn finds them ready."""
        key = json.dumps(lines)
        with self.lock:
            if key in self.notes:
                return self.notes[key]
            self.notes[key] = done = Future()

        def work():
            try:
                game = self.Game(self.case.path, log=False)
                game.record = self._record(lines)
                done.set_result(game._read(lines, len(lines) // 2)[0])
            except Exception as exc:  # noqa: BLE001
                done.set_exception(exc)
        threading.Thread(target=work, daemon=True).start()
        return done

    def next_line(self, lines: list[dict]) -> str:
        left = MAX_QUESTIONS - sum(1 for l in lines if l["who"] == "suspect") + 1
        if self.record is None:
            return self.dana.speak(self.case, lines, left)[0]
        if left > MAX_QUESTIONS - 5 + 1:         # nobody reads the notes on the last answer of a test
            self.read(lines)
        return self.dana.speak(self.case, lines, left, self._record(lines))[0].say


class Main:
    def __init__(self, root: Path, case_file: str):
        os.environ["GAME_PROVIDER"] = "gemini"      # only picks the prompts; the calls go below
        os.chdir(root)
        sys.path.insert(0, str(root))
        import agents
        import main
        from langchain_core.runnables import RunnableLambda
        from models import GameState, RealityGateResult
        from openai import OpenAI
        client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=os.environ["NVIDIA_API_KEY"], max_retries=0)
        pace(client)

        class Model:
            def __init__(self, temperature):
                self.temperature = temperature

            def with_structured_output(self, schema, **_):
                def call(prompt):
                    roles = {"human": "user", "ai": "assistant"}
                    msgs = [{"role": roles.get(m.type, m.type), "content": m.content} for m in prompt.to_messages()]
                    msgs.append({"role": "user", "content": "Reply with one JSON object only, matching this JSON schema:\n"
                                 + json.dumps(schema.model_json_schema())})
                    last = None
                    for _ in range(4):
                        r = client.chat.completions.create(model=MODEL, messages=msgs, max_tokens=9000,
                                                           temperature=self.temperature, timeout=120)
                        text = r.choices[0].message.content or ""
                        try:
                            return schema.model_validate(json.JSONDecoder(strict=False).raw_decode(text[text.index("{"):])[0])
                        except ValueError as exc:
                            last = exc
                    raise RuntimeError(f"{schema.__name__}: {last}")
                return RunnableLambda(call)

        agents.get_llm = lambda temperature=0, *a, **k: Model(temperature)
        # The gate rewrote the suspect's words on another model once. Nobody
        # tries to leave the room here, so the words go through as they are.
        main.run_reality_gate = lambda state, answer: RealityGateResult(analysis_text=answer, actions=[], blocked_message=None)
        main._append_debug_log = lambda *a, **k: None
        self.main, self.GameState, self.case, self.states = main, GameState, main.load_case(str(root / case_file)), {}

    def next_line(self, lines: list[dict]) -> str:
        state = copy.deepcopy(self._state(lines[:-1]))
        state, said = self.main.run_turn(state, lines[-2]["text"], lines[-1]["text"])
        self.states[json.dumps(lines + [{"who": "investigator", "text": said}])] = state     # a live game goes on from here
        return said

    def _state(self, lines: list[dict]):
        """The game as it stands when the last of these questions is on the table."""
        if len(lines) < 2:
            return self.GameState(case=self.case)
        key = json.dumps(lines)
        if key not in self.states:
            state = copy.deepcopy(self._state(lines[:-2]))
            state, _ = self.main.run_turn(state, lines[-3]["text"], lines[-2]["text"])
            # What was really asked next, instead of what it would have asked.
            state.transcript[-1] = {"role": "investigator", "text": lines[-1]["text"]}
            self.states[key] = state
        return self.states[key]


def load(name: str, case_file: str = "case_files/restaurant_case.json"):
    here = Path(__file__).resolve().parent.parent
    from dotenv import load_dotenv
    load_dotenv(here / ".env")
    root = {"baseline": here, "challenger": Path(os.environ.get("CHALLENGER_DIR", here.parent / "challenger")),
            "main": Path(os.environ.get("MAIN_DIR", here.parent / "main_engine"))}[name]
    return (Main if name == "main" else Package)(root, case_file)
