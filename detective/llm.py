"""
One small client for every model call the detective engine makes.

DeepSeek and Gemini both speak the OpenAI chat API, so one code path serves
both. Every call asks for a JSON object, validates it against a pydantic
schema, and retries once with the validation error when the model gets the
shape wrong. Thinking is a per-call switch: only the investigator's mind,
the planner and the judge use it.

Set DETECTIVE_FAKE=1 and register a responder with set_fake_responder() to
run the whole engine offline (used by tests).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

T = TypeVar("T", bound=BaseModel)

PROVIDER = os.environ.get(
    "DETECTIVE_PROVIDER", os.environ.get("GAME_PROVIDER", "deepseek")
).strip().lower()

_PROVIDERS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "key_env": "DEEPSEEK_API_KEY",
        "fast": "deepseek-flash",
        "strong": "deepseek-flash",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GOOGLE_API_KEY",
        "fast": "gemini-3.1-flash-lite",
        "strong": "gemini-3-flash-preview",
    },
}
if PROVIDER not in _PROVIDERS:
    raise ValueError(f"DETECTIVE_PROVIDER must be one of {sorted(_PROVIDERS)}, got {PROVIDER!r}")

FAST_MODEL = os.environ.get("DETECTIVE_FAST_MODEL", _PROVIDERS[PROVIDER]["fast"])
STRONG_MODEL = os.environ.get("DETECTIVE_STRONG_MODEL", _PROVIDERS[PROVIDER]["strong"])
# "on" lets the strong calls think before answering; "off" makes every call a
# plain answer, which is how the bench compares a cheap mind with a thinking one.
STRONG_THINKING = os.environ.get("DETECTIVE_THINKING", "on").strip().lower() != "off"

# Gemini's models think by default and that thinking counts against the cap,
# so a fast call needs more room there than on DeepSeek.
FAST_MAX_TOKENS = int(os.environ.get("DETECTIVE_FAST_MAX_TOKENS", "6000" if PROVIDER == "gemini" else "1500"))
# Thinking counts against the cap on DeepSeek, so the strong calls get room.
STRONG_MAX_TOKENS = int(os.environ.get("DETECTIVE_STRONG_MAX_TOKENS", "12000"))
FAST_TIMEOUT_S = 60
STRONG_TIMEOUT_S = 180


@dataclass
class CallRecord:
    label: str
    model: str
    thinking: bool
    seconds: float
    retries: int
    prompt_chars: int
    output_chars: int
    ok: bool
    error: str = ""


# Calls made since the last reset; the engine reads it for per-turn timing.
_local = threading.local()


def call_log() -> list[CallRecord]:
    if not hasattr(_local, "calls"):
        _local.calls = []
    return _local.calls


def reset_call_log() -> None:
    _local.calls = []


_fake_responder: Optional[Callable[[str, list[dict], Type[BaseModel]], dict]] = None


def set_fake_responder(fn: Optional[Callable[[str, list[dict], Type[BaseModel]], dict]]) -> None:
    """Offline mode: fn(label, messages, schema) returns the dict the model
    would have returned. Active when DETECTIVE_FAKE=1 or a responder is set."""
    global _fake_responder
    _fake_responder = fn


_client_lock = threading.Lock()
_client = None


def _get_client():
    global _client
    with _client_lock:
        if _client is None:
            from openai import OpenAI

            cfg = _PROVIDERS[PROVIDER]
            key = os.environ.get(cfg["key_env"])
            if not key:
                raise RuntimeError(f"{cfg['key_env']} is not set")
            _client = OpenAI(base_url=cfg["base_url"], api_key=key, max_retries=0)
        return _client


def _thinking_kwargs(thinking: bool) -> dict:
    if PROVIDER == "deepseek":
        return {"extra_body": {"thinking": {"type": "enabled" if thinking else "disabled"}}}
    if PROVIDER == "gemini":
        return {"reasoning_effort": "medium"} if thinking else {}
    return {}


# Some model/mode pairs refuse JSON mode; remembered so the next call skips it.
_json_mode_refused: set[tuple[str, bool]] = set()


def extract_json(text: str) -> dict:
    """The first complete JSON object in a reply: tolerates code fences and
    prose around it, which both providers add now and then."""
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("unterminated JSON object in the reply")


def _rate_limit_wait(exc: Exception) -> float | None:
    """Seconds to wait before retrying a rate-limited call, or None when it is
    not a per-minute limit. A spent daily quota is not worth waiting for."""
    if getattr(exc, "status_code", None) != 429 and type(exc).__name__ != "RateLimitError":
        return None
    text = str(exc)
    if re.search(r"PerDay|per day|daily", text, re.I):
        return None
    m = re.search(r"retry(?:Delay)?['\"]?\s*[:=]?\s*['\"]?(\d+(?:\.\d+)?)s", text, re.I) or \
        re.search(r"retry in (\d+(?:\.\d+)?)\s*s", text, re.I)
    return min(float(m.group(1)) + 2, 90) if m else 30.0


def _is_transient(exc: Exception) -> bool:
    name = type(exc).__name__
    if name in {"APITimeoutError", "APIConnectionError", "RateLimitError", "InternalServerError"}:
        return True
    status = getattr(exc, "status_code", None)
    return status in {408, 409, 429, 500, 502, 503, 504}


def call_json(
    label: str,
    system: str,
    user: str,
    schema: Type[T],
    *,
    strong: bool = False,
    temperature: float = 0.3,
    model: str | None = None,
) -> T:
    """Ask for one JSON object matching `schema` and return it validated.
    `model` overrides the configured one for this call only."""
    model = model or (STRONG_MODEL if strong else FAST_MODEL)
    thinking = bool(strong and STRONG_THINKING)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    started = time.perf_counter()
    retries = 0
    prompt_chars = len(system) + len(user)

    if _fake_responder is not None or os.environ.get("DETECTIVE_FAKE") == "1":
        if _fake_responder is None:
            raise RuntimeError("DETECTIVE_FAKE=1 but no fake responder is registered")
        data = _fake_responder(label, messages, schema)
        result = schema.model_validate(data)
        call_log().append(CallRecord(label, "fake", thinking, time.perf_counter() - started,
                                     0, prompt_chars, len(json.dumps(data)), True))
        return result

    client = _get_client()
    last_error: Exception | None = None
    repair_used = False
    attempt = 0
    rate_waits = 0
    while attempt < 4:
        attempt += 1
        kwargs = dict(
            model=model,
            messages=messages,
            max_tokens=STRONG_MAX_TOKENS if strong else FAST_MAX_TOKENS,
            timeout=STRONG_TIMEOUT_S if strong else FAST_TIMEOUT_S,
            **_thinking_kwargs(thinking),
        )
        # DeepSeek ignores temperature while thinking; sending it is harmless.
        kwargs["temperature"] = temperature
        if (model, thinking) not in _json_mode_refused:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - provider errors vary by SDK version
            text = str(exc)
            if "response_format" in kwargs and ("response_format" in text or "json" in text.lower()) \
                    and getattr(exc, "status_code", None) == 400:
                _json_mode_refused.add((model, thinking))
                attempt -= 1  # not a real attempt: retry the same call without JSON mode
                continue
            last_error = exc
            wait = _rate_limit_wait(exc)
            if wait is not None and rate_waits < 12:
                # A per-minute limit: wait it out without spending an attempt.
                rate_waits += 1
                retries += 1
                attempt -= 1
                time.sleep(wait)
                continue
            if _is_transient(exc) and attempt < 4:
                retries += 1
                time.sleep(min(2 ** attempt, 12))
                continue
            break
        content = resp.choices[0].message.content or ""
        try:
            data = extract_json(content)
            result = schema.model_validate(data)
            call_log().append(CallRecord(label, model, thinking, time.perf_counter() - started,
                                         retries, prompt_chars, len(content), True))
            return result
        except (ValueError, ValidationError) as exc:
            last_error = exc
            if repair_used:
                break
            repair_used = True
            retries += 1
            messages = messages + [
                {"role": "assistant", "content": content[:6000]},
                {"role": "user", "content": (
                    "That reply did not match the required JSON shape. The error was:\n"
                    f"{str(exc)[:1500]}\n"
                    "Reply again with only the corrected JSON object."
                )},
            ]
            continue

    call_log().append(CallRecord(label, model, thinking, time.perf_counter() - started,
                                 retries, prompt_chars, 0, False, f"{type(last_error).__name__}: {last_error}"))
    raise RuntimeError(f"{label}: model call failed: {type(last_error).__name__}: {last_error}")
