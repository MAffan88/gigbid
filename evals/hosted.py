"""Hosted open models for the evals: reads the key from .env, waits for per-minute limits and leaves that wait out of timings."""
import asyncio
import os
import re

import httpx

from agent import llm
from agent.config import ROOT, load_config
from agent.http import tls

URL = "https://api.groq.com/openai/v1"


class Patient(httpx.AsyncBaseTransport):
    """Retries after a 429 when the wait is short. A long wait means the daily limit is used up, so it gives up."""

    def __init__(self):
        self.inner, self.waited, self.requests, self.tokens = httpx.AsyncHTTPTransport(verify=tls()), 0.0, 0, 0

    async def handle_async_request(self, request):
        for _ in range(12):
            r = await self.inner.handle_async_request(request)
            if r.status_code != 429:
                await r.aread()
                self.requests += 1
                m = re.search(rb'"total_tokens":\s*(\d+)', r.content)
                self.tokens += int(m[1]) if m else 0
                return r
            wait = float(r.headers.get("retry-after", 20)) + 1
            if wait > 100:
                await r.aread()
                raise RuntimeError(f"daily limit reached for this model, retry in {wait / 60:.0f} minutes")
            await r.aread()
            self.waited += wait
            await asyncio.sleep(wait)
        raise RuntimeError("still rate limited after 12 tries")

    def reset(self) -> None:
        self.waited, self.requests, self.tokens = 0.0, 0, 0


def connect(model: str) -> Patient:
    """Every graph node uses `model`, with no fallback, so a failed call is visible instead of being replaced by a rule."""
    for line in (ROOT / ".env").read_text("utf-8-sig").splitlines():
        if line.startswith("OPEN_MODEL_API_KEY="):
            os.environ.setdefault("OPEN_MODEL_API_KEY", line.split("=", 1)[1].strip().strip('"'))
    m = load_config()["models"]
    m["profile"], m["timeout_s"] = "open_hosted", 900
    m["profiles"]["open_hosted"] = {"base_url": URL, "nodes": dict.fromkeys(("writer", "critic", "risk_assessor", "client_liaison"), model), "fallback": None}
    llm.TRANSPORT = Patient()
    return llm.TRANSPORT
