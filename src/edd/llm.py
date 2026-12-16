"""OpenAI-compatible chat client for GPT-4o, the DeepSeek API and vLLM, with a disk
cache so that every run can be replayed without new API calls."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Backbone:
    name: str
    model: str
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    json_mode: str = "json_schema"          # json_schema | json_object | guided_json (vLLM)
    max_tokens: int = 1024


@dataclass
class Reply:
    text: str
    top_logprobs: list[dict[str, float]] = field(default_factory=list)   # per output token
    tokens: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    latency: float = 0.0


class LLM:
    def __init__(self, backbone: Backbone, cache_dir: str | Path = ".cache/llm", temperature: float = 0.0,
                 seed: int | None = 0, sample_index: int = 0):
        from openai import OpenAI

        self.bb = backbone
        self.client = OpenAI(base_url=backbone.base_url, api_key=os.environ.get(backbone.api_key_env, "EMPTY"))
        self.cache = Path(cache_dir) / backbone.name
        self.cache.mkdir(parents=True, exist_ok=True)
        self.temperature = temperature
        self.seed = seed
        self.sample_index = sample_index    # k-th of K independent generations (stability)
        self.calls = 0

    def chat(self, messages: list[dict], schema: dict | None = None, logprobs: bool = False,
             sample_index: int = 0, temperature: float | None = None) -> Reply:
        temp = self.temperature if temperature is None else temperature
        sample_index = sample_index or self.sample_index
        key = hashlib.sha256(json.dumps([self.bb.model, messages, schema, logprobs, temp, sample_index],
                                        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        path = self.cache / f"{key}.json"
        self.calls += 1
        if path.exists():
            return Reply(**json.loads(path.read_text(encoding="utf-8")))
        kw = dict(model=self.bb.model, messages=messages, temperature=temp, max_tokens=self.bb.max_tokens)
        if self.seed is not None and temp == 0:
            kw["seed"] = self.seed
        if logprobs:
            kw.update(logprobs=True, top_logprobs=20)
        if schema is not None:
            if self.bb.json_mode == "json_schema":
                kw["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "out", "schema": schema, "strict": False}}
            elif self.bb.json_mode == "guided_json":
                kw["extra_body"] = {"guided_json": schema}
            else:
                kw["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        for attempt in range(6):
            try:
                r = self.client.chat.completions.create(**kw)
                break
            except Exception:                       # rate limits and transient errors
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        ch = r.choices[0]
        rep = Reply(text=ch.message.content or "", latency=time.perf_counter() - t0,
                    usage=r.usage.model_dump() if r.usage else {})
        if logprobs and ch.logprobs is not None:
            for t in ch.logprobs.content:
                rep.tokens.append(t.token)
                rep.top_logprobs.append({a.token: a.logprob for a in t.top_logprobs})
        path.write_text(json.dumps(rep.__dict__, ensure_ascii=False), encoding="utf-8")
        return rep


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[1].rsplit("```", 1)[0]
    s, e = text.find("{"), text.rfind("}")
    return json.loads(text[s:e + 1])
