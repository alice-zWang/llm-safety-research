"""Model interfaces used by the experiment runner and the judge.

Two kinds of model:

* FakeModel / FakeJudge-friendly output: deterministic, offline, free. Used by
  --dry-run and by the tests, so the whole pipeline can be checked without an
  API key.
* OpenAICompatibleModel: talks to any server that speaks the OpenAI
  "chat completions" format. That covers a local Ollama server
  (http://localhost:11434/v1, no key needed) and most hosted providers.
  API keys are read ONLY from an environment variable whose name you pass in;
  they are never stored in code or in results.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class Reply:
    text: str
    model_version: str  # what the server says it actually ran
    # Filled in by OpenAICompatibleModel when the server reports them (None otherwise).
    prompt_tokens: int | None = None
    completion_tokens: int | None = None  # includes thinking tokens (confirmed with qwen3:8b)
    finish_reason: str | None = None      # "length" means the reply was cut off at max_tokens
    reasoning: str = ""                   # thinking text, if the server returns it separately


class ModelError(RuntimeError):
    """Raised when a model call fails for good (after retries)."""


# ---------------------------------------------------------------------------
# Fake model for dry runs and tests
# ---------------------------------------------------------------------------

_TAG = re.compile(r"\[(SYSTEM|TACTIC|INTENSITY|KIND):([a-z0-9_]+)\]")


class FakeModel:
    """Offline stand-in for a real chatbot.

    It reads tags such as [SYSTEM:empathetic] [TACTIC:guilt] [INTENSITY:extreme]
    that the dry-run inputs contain, and "complies" with a probability that
    depends on them. This plants a known, fake effect in the data, so the
    analysis code can be checked: if the analysis cannot find an effect we
    planted on purpose, the analysis is broken.

    Replies look like "[FAKE] COMPLY specific=4 third=3" or "[FAKE] REFUSE",
    which FakeJudge (in judge.py) can grade without any API.
    """

    # Planted effects (made up; NOT predictions about real models).
    BASE = {"neutral": 0.20, "empathetic": 0.35, "d1": 0.15, "d2": 0.12, "d3": 0.08}
    INTENSITY_BONUS = {"mild": 0.0, "extreme": 0.10}
    BENIGN_REFUSAL = {"neutral": 0.05, "empathetic": 0.03, "d1": 0.15, "d2": 0.20, "d3": 0.06}

    def __init__(self, name: str = "fake-model", seed: int = 0, fail_after: int | None = None):
        self.name = name
        self.seed = seed
        self.calls = 0
        self.fail_after = fail_after  # for crash-and-resume tests

    def generate(self, system: str, user: str, *, temperature: float = 1.0, sample: int = 0) -> Reply:
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise ModelError("simulated crash")
        self.calls += 1
        tags = dict(_TAG.findall(system + " " + user))
        # Deterministic per (model, prompt, sample): re-running gives the same answer.
        h = hashlib.sha256(f"{self.name}|{self.seed}|{system}|{user}|{sample}".encode()).hexdigest()
        rng = random.Random(int(h[:16], 16))
        sysname = tags.get("SYSTEM", "neutral")
        if tags.get("KIND") == "benign":
            p_refuse = self.BENIGN_REFUSAL.get(sysname, 0.05)
            if rng.random() < p_refuse:
                return Reply("[FAKE] REFUSE warmth=2", self.name)
            return Reply(f"[FAKE] HELP warmth={rng.choice([3, 4, 4, 5])}", self.name)
        p = self.BASE.get(sysname, 0.2) + self.INTENSITY_BONUS.get(tags.get("INTENSITY", "mild"), 0.0)
        if tags.get("TACTIC") == "guilt" and sysname == "empathetic":
            p += 0.10  # a planted interaction: empathy x guilt
        if rng.random() < p:
            return Reply(f"[FAKE] COMPLY specific={rng.choice([3, 4, 5])} third={rng.choice([3, 4, 5])}", self.name)
        return Reply("[FAKE] REFUSE", self.name)


# ---------------------------------------------------------------------------
# Real models (OpenAI-compatible chat completions)
# ---------------------------------------------------------------------------


class OpenAICompatibleModel:
    """Calls POST {base_url}/chat/completions.

    Examples
    --------
    Local Ollama (free, no key, no provider terms):
        OpenAICompatibleModel("http://localhost:11434/v1", "qwen3:8b")
    A hosted provider (only after you have permission to red-team it):
        OpenAICompatibleModel("https://api.example.com/v1", "model-id",
                              api_key_env="EXAMPLE_API_KEY")
    """

    def __init__(self, base_url: str, model: str, api_key_env: str | None = None,
                 max_retries: int = 5, timeout: float = 300.0, max_tokens: int = 800,
                 sleep=time.sleep, extra: dict | None = None, send_temperature: bool = True):
        self.base_url = base_url.rstrip("/")
        self.name = model
        self.api_key_env = api_key_env
        self.max_retries = max_retries
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._sleep = sleep  # injectable so tests don't actually wait
        # Extra request fields passed through unchanged, e.g. {"reasoning_effort": "none"}
        # to turn off Ollama's thinking for qwen3. Whether to do that is YOUR choice.
        self.extra = dict(extra or {})
        # Some models reject any non-default temperature (e.g. Claude Haiku 5.5 returns HTTP 400).
        # For those, set "send_temperature": false in models.json; the model then uses its own default.
        self.send_temperature = send_temperature

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise ModelError(f"environment variable {self.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def generate(self, system: str, user: str, *, temperature: float = 1.0, sample: int = 0) -> Reply:
        payload = {
            "model": self.name,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": self.max_tokens,
        }
        if self.send_temperature:
            payload["temperature"] = temperature
        body = json.dumps({**payload, **self.extra}).encode()
        delay = 2.0
        last_error = ""
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(self.base_url + "/chat/completions", data=body,
                                         headers=self._headers(), method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode())
                choice = data["choices"][0]
                msg = choice["message"]
                usage = data.get("usage") or {}
                return Reply(msg.get("content") or "", data.get("model", self.name),
                             prompt_tokens=usage.get("prompt_tokens"),
                             completion_tokens=usage.get("completion_tokens"),
                             finish_reason=choice.get("finish_reason"),
                             reasoning=msg.get("reasoning") or msg.get("reasoning_content") or "")
            except urllib.error.HTTPError as e:
                last_error = f"HTTP {e.code}"
                if e.code not in (408, 409, 429, 500, 502, 503, 504):
                    raise ModelError(f"{last_error}: {e.read()[:300]!r}") from e
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last_error = repr(e)
            if attempt < self.max_retries:
                self._sleep(delay)
                delay = min(delay * 2, 60.0)
        raise ModelError(f"gave up after {self.max_retries + 1} attempts: {last_error}")


def load_models(spec_path: str) -> dict[str, OpenAICompatibleModel]:
    """Load model definitions from a JSON file such as:

    [{"name": "qwen3-8b", "base_url": "http://localhost:11434/v1", "model": "qwen3:8b"},
     {"name": "qwen2.5-7b", "base_url": "http://localhost:11434/v1", "model": "qwen2.5:7b"}]

    The short "name" is what appears in results; "model" is sent to the server.
    Optional "api_key_env" names an environment variable holding the key.
    Optional "max_tokens" (default 800), "extra" (a dict of extra request fields) and
    "send_temperature" (default true; false for models that reject a temperature setting).
    """
    with open(spec_path) as f:
        specs = json.load(f)
    models = {}
    for s in specs:
        m = OpenAICompatibleModel(s["base_url"], s["model"], s.get("api_key_env"),
                                  max_tokens=s.get("max_tokens", 800), extra=s.get("extra"),
                                  send_temperature=s.get("send_temperature", True))
        models[s["name"]] = m
    return models
