import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time


class Usage:
    def __init__(self):
        self.lock = threading.Lock()
        self.by_tag = {}

    def add(self, tag, prompt_tokens, completion_tokens, latency):
        with self.lock:
            d = self.by_tag.setdefault(tag, {"prompt": 0, "completion": 0, "calls": 0, "latency": 0.0})
            d["prompt"] += prompt_tokens
            d["completion"] += completion_tokens
            d["calls"] += 1
            d["latency"] += latency

    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.by_tag))

    def reset(self):
        with self.lock:
            self.by_tag = {}


class Cache:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self.local = threading.local()
        con = self._con()
        con.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")
        con.commit()

    def _con(self):
        if not hasattr(self.local, "con"):
            self.local.con = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
        return self.local.con

    def get(self, key):
        row = self._con().execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        con = self._con()
        con.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (key, json.dumps(value)))
        con.commit()


def extract_json(text):
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None


class LLM:
    def __init__(self, cfg):
        self.cfg = cfg["llm"]
        self.decoding = cfg["decoding"]
        self.usage = Usage()
        self.cache = Cache(os.path.join(self.cfg.get("cache_dir", "cache/llm"), "llm.sqlite"))
        self.backend = self.cfg.get("backend", "openai_compatible")
        self.client = None
        if self.backend == "openai_compatible":
            from openai import OpenAI
            key = os.environ.get(self.cfg.get("api_key_env", "OPENROUTER_API_KEY"), "")
            self.client = OpenAI(base_url=self.cfg["base_url"], api_key=key, timeout=self.cfg.get("timeout", 120))
        elif self.backend == "mock":
            from .mock import MockBackend
            self.client = MockBackend()

    def chat(self, model, messages, tag, temperature=None, top_p=None, max_tokens=None, seed=None, nocache=False, usage=None):
        params = {
            "model": model,
            "messages": messages,
            "temperature": self.decoding["temperature"] if temperature is None else temperature,
            "top_p": self.decoding["top_p"] if top_p is None else top_p,
            "max_tokens": self.decoding["max_tokens"] if max_tokens is None else max_tokens,
        }
        key = hashlib.sha256(json.dumps([params, seed], sort_keys=True).encode()).hexdigest()
        if not nocache:
            hit = self.cache.get(key)
            if hit is not None:
                self.usage.add(tag, hit["prompt_tokens"], hit["completion_tokens"], 0.0)
                if usage is not None:
                    usage.add(tag, hit["prompt_tokens"], hit["completion_tokens"], 0.0)
                return hit["text"]
        last = None
        for attempt in range(self.cfg.get("max_retries", 6)):
            try:
                t0 = time.time()
                if self.backend == "mock":
                    text, pt, ct = self.client.complete(params, seed)
                else:
                    resp = self.client.chat.completions.create(**params)
                    text = resp.choices[0].message.content or ""
                    pt = getattr(resp.usage, "prompt_tokens", 0) or 0
                    ct = getattr(resp.usage, "completion_tokens", 0) or 0
                latency = time.time() - t0
                self.usage.add(tag, pt, ct, latency)
                if usage is not None:
                    usage.add(tag, pt, ct, latency)
                self.cache.put(key, {"text": text, "prompt_tokens": pt, "completion_tokens": ct})
                return text
            except Exception as e:
                last = e
                time.sleep(min(60, 2 ** attempt + random.random()))
        raise RuntimeError(f"LLM call failed: {last}")

    def chat_json(self, model, messages, tag, default=None, **kw):
        base = kw.pop("seed", 0) or 0
        for attempt in range(3):
            text = self.chat(model, messages, tag, seed=f"{base}-{attempt}", **kw)
            obj = extract_json(text)
            if obj is not None:
                return obj
        return default

    def cost(self, usage=None):
        usage = usage or self.usage.snapshot()
        prices = self.cfg.get("price_per_1k", {})
        default = prices.get("default", [0.0, 0.0])
        total = 0.0
        for tag, d in usage.items():
            p_in, p_out = prices.get(tag, default)
            total += d["prompt"] / 1000 * p_in + d["completion"] / 1000 * p_out
        return total


class ScopedLLM:
    def __init__(self, base):
        self.base = base
        self.usage = Usage()

    def chat(self, model, messages, tag, **kw):
        return self.base.chat(model, messages, tag, usage=self.usage, **kw)

    def chat_json(self, model, messages, tag, default=None, **kw):
        base = kw.pop("seed", 0) or 0
        for attempt in range(3):
            text = self.chat(model, messages, tag, seed=f"{base}-{attempt}", **kw)
            obj = extract_json(text)
            if obj is not None:
                return obj
        return default

    def cost(self):
        return self.base.cost(self.usage.snapshot())
