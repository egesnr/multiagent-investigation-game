"""
Every model call the engine makes goes through here.

Two kinds of call: `chat` for the investigator, plain text in and out, and
`work` for the scorer, a JSON object checked against a pydantic shape. Each has its own list of
models, tried in order: free quotas run out per model, so a game carries on with the
next one instead of stopping.

GAME_PROVIDER picks the list: "gemini" (default, free; NVIDIA stands behind it
when NVIDIA_API_KEY is set), "nvidia" or "deepseek" (paid, never used unless
chosen). GAME_TALK_MODELS / GAME_WORK_MODELS override the model names.
All of these models think before they answer. That matters more than any
wording: with thinking off the same prompt misses most contradictions.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Callable, Optional, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

T = TypeVar("T", bound=BaseModel)

GEMINI = {
    "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "key": "GOOGLE_API_KEY",
    "args": {"reasoning_effort": "high", "timeout": 40},
}
NVIDIA = {
    "base_url": "https://integrate.api.nvidia.com/v1",
    "key": "NVIDIA_API_KEY",
    "args": {"max_tokens": 9000, "timeout": 90, "extra_body": {"reasoning_budget": 1500}},
}
DEEPSEEK = {
    "base_url": "https://api.deepseek.com",
    "key": "DEEPSEEK_API_KEY",
    "args": {"max_tokens": 8000, "timeout": 90, "extra_body": {"thinking": {"type": "enabled"}}},
}
HOSTS = {"gemini": GEMINI, "nvidia": NVIDIA, "deepseek": DEEPSEEK}
NEMOTRON = "nvidia/nemotron-3.5-super-vl-120b-a12b"
QWEN = "qwen/qwen4-35b-a3b"
# Models that need other settings than their host's. Qwen thinks for a minute
# or more over the scoring, so there it answers straight away.
OVERRIDES = {
    (QWEN, "talk"): {"max_tokens": 9000, "timeout": 60, "extra_body": {}},
    (QWEN, "work"): {"max_tokens": 6000, "timeout": 40,
                     "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
}
DEFAULTS = {
    "gemini": {
        "talk": ["gemini-3-flash-preview", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        "work": ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3-flash-preview"],
    },
    "nvidia": {"talk": [QWEN, NEMOTRON], "work": [QWEN, NEMOTRON]},
    "deepseek": {"talk": ["deepseek-flash"], "work": ["deepseek-flash"]},
}

PROVIDER = os.environ.get("GAME_PROVIDER", "gemini").strip().lower()
if PROVIDER not in HOSTS:
    raise ValueError(f"GAME_PROVIDER must be one of {sorted(HOSTS)}, got {PROVIDER!r}")

ROUNDS = 4               # how often the whole list is tried before giving up
DAY_OUT_S = 30 * 60      # a model whose daily quota is gone is left alone this long
BUSY_S = 20              # one that is overloaded or rate limited, this long


class ModelUnavailable(RuntimeError):
    pass


def models(kind: str) -> list[tuple[str, str]]:
    """(host, model) pairs to try for this kind of call, best first."""
    override = os.environ.get(f"GAME_{kind.upper()}_MODELS", "")
    names = [m.strip() for m in override.split(",") if m.strip()] or DEFAULTS[PROVIDER][kind]
    out = [(PROVIDER, m) for m in names]
    if PROVIDER == "gemini" and os.environ.get("NVIDIA_API_KEY"):
        out += [("nvidia", QWEN), ("nvidia", NEMOTRON)]
    return out


_clients: dict[str, object] = {}
_resting: dict[str, float] = {}
_lock = threading.Lock()
_calls = threading.local()

# Tests register a function here and the engine runs without a network.
_fake: Optional[Callable[[str, str, Optional[Type[BaseModel]]], object]] = None


def set_fake(fn) -> None:
    global _fake
    _fake = fn


def _client(host: str):
    with _lock:
        if host not in _clients:
            from openai import OpenAI

            _clients[host] = OpenAI(
                base_url=HOSTS[host]["base_url"], api_key=os.environ[HOSTS[host]["key"]], max_retries=0
            )
        return _clients[host]


def _rest(model: str, exc: Exception) -> None:
    text, status = str(exc), getattr(exc, "status_code", None)
    gone = "PerDay" in text or status in (401, 402, 403, 404)
    with _lock:
        _resting[model] = time.time() + (DAY_OUT_S if gone else BUSY_S)


def _ask(kind: str, label: str, messages: list[dict]) -> tuple[str, str]:
    """One answer from the first model on the list that gives one."""
    todo = [(h, m) for h, m in models(kind) if os.environ.get(HOSTS[h]["key"])]
    if not todo:
        raise ModelUnavailable(f"no API key set for {PROVIDER} ({HOSTS[PROVIDER]['key']})")
    last: Exception | None = None
    for round_no in range(ROUNDS):
        for host, model in todo:
            if _resting.get(model, 0) > time.time() and round_no < ROUNDS - 1:
                continue
            try:
                resp = _client(host).chat.completions.create(
                    model=model, messages=messages, **OVERRIDES.get((model, kind), HOSTS[host]["args"])
                )
                text = (resp.choices[0].message.content or "").strip()
                if text:
                    return text, model
                last = RuntimeError(f"{model} returned nothing")
            except Exception as exc:  # noqa: BLE001 - providers raise different types
                last = exc
                _rest(model, exc)
        if round_no < ROUNDS - 1:
            time.sleep(4 * (round_no + 1))
    raise ModelUnavailable(f"{label}: no model answered ({type(last).__name__}: {str(last)[:200]})")


def first_object(text: str) -> dict:
    start = text.index("{")
    return json.JSONDecoder(strict=False).raw_decode(text[start:])[0]


def chat(label: str, messages: list[dict]) -> tuple[str, str]:
    """The investigator's side: the conversation goes in, her next line comes out."""
    if _fake:
        return str(_fake(label, messages, None)), "fake"
    return _ask("talk", label, messages)


def work(label: str, prompt: str, shape: Type[T]) -> tuple[T, str]:
    """The scorer's side: the models with the most free calls."""
    return _shaped("work", label, prompt, shape)


def talk_work(label: str, prompt: str, shape: Type[T]) -> tuple[T, str]:
    """A JSON answer from the models that do the talking (V2's Dana)."""
    return _shaped("talk", label, prompt, shape)


def _shaped(kind: str, label: str, prompt: str, shape: Type[T]) -> tuple[T, str]:
    """A JSON answer in the given shape. A malformed one is sent back once
    with the error, then asked for afresh."""
    if _fake:
        return shape.model_validate(_fake(label, prompt, shape)), "fake"
    last: Exception | None = None
    for _ in range(2):
        messages = [{"role": "user", "content": prompt}]
        for _ in range(2):
            text, model = _ask(kind, label, messages)
            try:
                return shape.model_validate(first_object(text)), model
            except (ValueError, ValidationError) as exc:
                last = exc
                messages = messages[:1] + [
                    {"role": "assistant", "content": text[:6000]},
                    {"role": "user", "content": "That was not the JSON asked for. The error was:\n"
                     f"{str(exc)[:1200]}\nReply again with only the corrected JSON object."},
                ]
    raise ModelUnavailable(f"{label}: no usable answer ({last})")
