"""LLM access: LangChain `ChatGroq` (Groq API).

* JSON-only replies (the agents exchange structured messages).
* Every request/response is cached on disk: identical requests are never paid for twice and
  runs are reproducible. The cache doubles as the full call log (brief s5.1).
* Rate limits: waits and retries instead of failing.
* Temperature 0 for repeatability.

The API key is read from GROQ_API_KEY (environment) or the project's `.env` file and is
never written to logs. Several keys (free accounts) can be given as GROQ_API_KEYS=k1,k2,...
and/or GROQ_API_KEY_2, GROQ_API_KEY_3, ...: see `groq_keys()` and `KeyPool`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from . import config as C

DEFAULT_MODEL = os.environ.get("FORENSICS_MODEL", "openai/gpt-oss-120b")
CACHE_DB = C.OUTPUTS / "llm_cache.sqlite"
_ROLE = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}


def _setting(name: str) -> str | None:
    """A setting from the environment, else from the project's .env file (never logged)."""
    if os.environ.get(name):
        return os.environ[name]
    env = C.ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith(name + "="):
                v = line.split("=", 1)[1].strip().strip('"').strip("'")
                return v or None
    return None


def _load_key() -> str | None:
    return _setting("GROQ_API_KEY")


def groq_keys() -> list[str]:
    """All distinct Groq keys: GROQ_API_KEYS (comma-separated), GROQ_API_KEY, GROQ_API_KEY_2..20."""
    keys = [k.strip() for k in (_setting("GROQ_API_KEYS") or "").split(",") if k.strip()]
    for name in ["GROQ_API_KEY"] + [f"GROQ_API_KEY_{i}" for i in range(2, 21)]:
        v = _setting(name)
        if v:
            keys.append(v)
    return list(dict.fromkeys(keys))           # de-duplicate, keep order


def key_label(i: int) -> str:
    """Safe name for a key in logs (never the key itself)."""
    return f"key#{i + 1}"


class KeyPool:
    """Hands out Groq keys to parallel workers. A key whose daily limit is used up is retired;
    the worker then takes the next unused key. Thread-safe."""

    def __init__(self, keys: list[str]):
        import threading
        self._free = list(range(len(keys)))
        self._keys = keys
        self._lock = threading.Lock()
        self.retired: list[int] = []

    def take(self) -> tuple[int, str] | None:
        with self._lock:
            if not self._free:
                return None
            i = self._free.pop(0)
            return i, self._keys[i]

    def retire(self, i: int) -> None:
        with self._lock:
            self.retired.append(i)


OLLAMA_SETTINGS = ("OLLAMA_API_KEY", "OLLAMA_MODEL", "OLLAMA_HOST")


def choose_backend() -> str:
    """Ollama if any Ollama setting is present, otherwise Groq (FORENSICS_BACKEND overrides)."""
    forced = _setting("FORENSICS_BACKEND")
    if forced:
        return forced.lower()
    if any(_setting(n) for n in OLLAMA_SETTINGS):
        return "ollama"
    return "groq"


class LLMError(RuntimeError):
    pass


class DailyLimitReached(LLMError):
    """The provider's requests-per-day (or similar long) limit is exhausted: stop, retry tomorrow."""


def _parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)       # tolerate stray text around the JSON
        if m:
            return json.loads(m.group(0))
        raise


class GroqLLM:
    def __init__(self, model: str = DEFAULT_MODEL, cache: Path = CACHE_DB, max_retries: int = 8,
                 api_key: str | None = None):
        self.model = model
        self.max_retries = max_retries
        self.api_key = api_key                   # None: GROQ_API_KEY from environment / .env
        cache.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: the Streamlit chat calls from worker threads; timeout: parallel
        # runners (one connection each) write to the same cache file
        self.db = sqlite3.connect(cache, check_same_thread=False, timeout=60)
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, model TEXT, "
                        "request TEXT, response TEXT, usage TEXT, latency REAL, created REAL)")
        self._chat = None
        self.stats = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency": 0.0}

    def _chat_model(self, max_tokens: int):
        if self._chat is None:
            key = self.api_key or _load_key()
            if not key:
                raise LLMError("GROQ_API_KEY not set (environment variable or .env file)")
            from langchain_groq import ChatGroq
            self._chat = ChatGroq(model=self.model, temperature=0, api_key=key, max_retries=0,
                                  model_kwargs={"response_format": {"type": "json_object"}})
        return self._chat.bind(max_tokens=max_tokens)

    def set_key(self, api_key: str) -> None:
        """Switch to another key (e.g. after a daily limit); the cache is unaffected."""
        self.api_key, self._chat = api_key, None

    def chat_json(self, messages: list[dict], max_tokens: int = 1500) -> dict:
        req = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        key = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()
        row = self.db.execute("SELECT response FROM calls WHERE key=?", (key,)).fetchone()
        self.stats["calls"] += 1
        if row:
            self.stats["cached"] += 1
            return json.loads(row[0])

        chat = self._chat_model(max_tokens)
        lc_msgs = [_ROLE[m["role"]](content=m["content"]) for m in messages]
        from groq import RateLimitError, APIStatusError, APIConnectionError
        delay, last_err = 2.0, None
        for _ in range(self.max_retries):
            t0 = time.time()
            try:
                r = chat.invoke(lc_msgs)
                out = _parse_json(r.content)
                lat = time.time() - t0
                um = r.usage_metadata or {}
                usage = {"prompt_tokens": um.get("input_tokens", 0), "completion_tokens": um.get("output_tokens", 0)}
                self.stats["prompt_tokens"] += usage["prompt_tokens"]
                self.stats["completion_tokens"] += usage["completion_tokens"]
                self.stats["latency"] += lat
                self.db.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?,?)",
                                (key, self.model, json.dumps(req), json.dumps(out), json.dumps(usage),
                                 lat, time.time()))
                self.db.commit()
                return out
            except RateLimitError as e:
                last_err = e
                wait = _retry_after(e)
                if (wait and wait > 300) or "per day" in str(e).lower():
                    raise DailyLimitReached(f"daily limit reached for {self.model}; retry after "
                                            f"{(wait or 0) / 60:.0f} min") from e
                time.sleep(min(wait or delay, 120))
                delay = min(delay * 2, 120)
            except (APIConnectionError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(delay)
                delay = min(delay * 2, 60)
            except APIStatusError as e:
                last_err = e
                if e.status_code >= 500 or e.status_code == 400 and "json" in str(e).lower():
                    time.sleep(delay)            # 400 json_validate_failed: model produced bad JSON
                    delay = min(delay * 2, 60)
                else:
                    raise LLMError(f"Groq API error {e.status_code}: {e.message}") from e
        raise LLMError(f"LLM call failed after retries: {last_err}")


def _retry_after(e) -> float | None:
    try:
        v = e.response.headers.get("retry-after")
        return float(v) + 0.5 if v else None
    except Exception:
        return None


class OllamaLLM:
    """Local model through Ollama (LangChain ChatOllama). No rate limits; same cache and log as Groq.

    Settings (environment variables, all optional):
      OLLAMA_MODEL    model name, e.g. qwen2.5:7b
      OLLAMA_HOST     where Ollama runs (default http://localhost:11434)
      OLLAMA_API_KEY  only for Ollama's cloud service (then the default host is https://ollama.com)
      OLLAMA_NUM_CTX  context window in tokens (default 8192; our prompts are ~3-4k tokens, and
                      Ollama's small default would silently cut them off)
    """

    def __init__(self, model: str, cache: Path = CACHE_DB):
        from langchain_ollama import ChatOllama
        self.model = model
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache, check_same_thread=False, timeout=60)   # Streamlit worker threads; parallel runners
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, model TEXT, "
                        "request TEXT, response TEXT, usage TEXT, latency REAL, created REAL)")
        self.num_ctx = int(_setting("OLLAMA_NUM_CTX") or 8192)
        key = _setting("OLLAMA_API_KEY")                 # only needed for Ollama's cloud service
        kwargs = {"client_kwargs": {"headers": {"Authorization": f"Bearer {key}"}}} if key else {}
        self.host = _setting("OLLAMA_HOST") or ("https://ollama.com" if key else "http://localhost:11434")
        self._chat = ChatOllama(model=model, temperature=0, format="json", num_ctx=self.num_ctx,
                                base_url=self.host, **kwargs)
        self.stats = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency": 0.0}

    def chat_json(self, messages: list[dict], max_tokens: int = 1500) -> dict:
        req = {"model": f"ollama:{self.model}", "messages": messages, "temperature": 0,
               "max_tokens": max_tokens, "num_ctx": self.num_ctx}
        key = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()
        row = self.db.execute("SELECT response FROM calls WHERE key=?", (key,)).fetchone()
        self.stats["calls"] += 1
        if row:
            self.stats["cached"] += 1
            return json.loads(row[0])
        lc_msgs = [_ROLE[m["role"]](content=m["content"]) for m in messages]
        last_err = None
        for _ in range(3):                      # local models occasionally emit broken JSON
            t0 = time.time()
            try:
                r = self._chat.bind(num_predict=max_tokens).invoke(lc_msgs)
                out = _parse_json(r.content)
            except json.JSONDecodeError as e:
                last_err = e
                continue
            except Exception as e:              # connection refused, model not pulled, ...
                raise LLMError(f"Ollama error ({self.model}): {e}") from e
            lat = time.time() - t0
            um = r.usage_metadata or {}
            usage = {"prompt_tokens": um.get("input_tokens", 0), "completion_tokens": um.get("output_tokens", 0)}
            if usage["prompt_tokens"] >= self.num_ctx:
                raise LLMError(f"prompt ({usage['prompt_tokens']} tokens) filled the context window; "
                               "raise OLLAMA_NUM_CTX")
            self.stats["prompt_tokens"] += usage["prompt_tokens"]
            self.stats["completion_tokens"] += usage["completion_tokens"]
            self.stats["latency"] += lat
            self.db.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?,?)",
                            (key, req["model"], json.dumps(req), json.dumps(out), json.dumps(usage),
                             lat, time.time()))
            self.db.commit()
            return out
        raise LLMError(f"Ollama returned invalid JSON 3 times: {last_err}")


def make_llm(backend: str | None = None, model: str | None = None, api_key: str | None = None):
    """backend: 'groq' or 'ollama'. If not given: Ollama when an Ollama setting exists, else Groq."""
    backend = (backend or choose_backend()).lower()
    if backend == "groq":
        return GroqLLM(model=model or DEFAULT_MODEL, api_key=api_key)
    if backend == "ollama":
        return OllamaLLM(model=model or _setting("OLLAMA_MODEL") or "qwen2.5:7b")
    raise ValueError(f"unknown backend {backend}")


class ScriptedLLM:
    """Offline stand-in for tests: returns pre-written replies in order."""

    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.model = "scripted"
        self.stats = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency": 0.0}
        self.seen: list[list[dict]] = []

    def chat_json(self, messages, max_tokens: int = 1500) -> dict:
        self.stats["calls"] += 1
        self.seen.append(messages)
        if not self.replies:
            raise LLMError("ScriptedLLM ran out of replies")
        return self.replies.pop(0)
