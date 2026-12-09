"""Model clients for the benchmark.

AnthropicLLM calls the real Claude API through the official SDK. FakeLLM is a
deterministic stand-in used only to check the plumbing offline: its outputs are
never results, and every record it produces is marked fake=True.

Design choices that matter for measurement:
- No server-side refusal fallbacks: a fallback would let a different model answer
  and contaminate the comparison. Refusals are recorded as their own outcome.
- Every request is cached on disk by its exact content plus a sample index, so a
  rerun is free and byte-for-byte reproducible, and repeated samples are explicit.
- A hard USD cap stops the run before it is exceeded (checked before each call).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

# USD per 1M tokens: (input, output). Claude API first-party prices, 2026-12.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Haiku 5.5 bills prompts over 100K tokens at a higher tier.
LONG_PROMPT_PRICES = {"claude-haiku-5-5": (100_000, 0.50, 2.50)}
CACHE_WRITE_MULT = 1.25  # 5-minute TTL
# Cache reads as a fraction of the input price; 0.10 unless listed.
CACHE_READ_MULT = {"claude-opus-5-5": 0.05, "claude-sonnet-5-5": 0.05}


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    tool_calls: list[dict]
    content: list[dict]
    stop_reason: str
    usage: dict
    model: str
    fake: bool = False
    from_cache: bool = False

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"


@dataclass
class Budget:
    """Hard spending cap. Each call reserves an estimate of its cost before it starts,
    so concurrent in-flight calls can't jointly overshoot the cap by much."""

    max_usd: float
    spent_usd: float = 0.0
    calls: int = 0
    by_model: dict = field(default_factory=dict)
    reserved_usd: float = 0.0

    def check(self, extra: float = 0.0) -> None:
        if self.spent_usd + self.reserved_usd + extra > self.max_usd:
            raise BudgetExceeded(
                f"spent ${self.spent_usd:.2f} (+${self.reserved_usd:.2f} in flight) of ${self.max_usd:.2f}")

    def reserve(self, usd: float) -> None:
        self.check(usd)
        self.reserved_usd += usd

    def release(self, usd: float) -> None:
        self.reserved_usd = max(0.0, self.reserved_usd - usd)

    def charge(self, model: str, usage: dict) -> float:
        cost = usage_cost(model, usage)
        self.spent_usd += cost
        self.calls += 1
        self.by_model[model] = self.by_model.get(model, 0.0) + cost
        return cost


def effective_usage(usage: dict) -> dict:
    """Billable tokens. Compaction responses report the summarization call only in
    usage.iterations (top-level counts are zero), so sum the iterations when present."""
    its = usage.get("iterations")
    if not its:
        return usage
    keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    return {k: sum((it.get(k) or 0) for it in its) for k in keys}


def usage_cost(model: str, usage: dict) -> float:
    if model not in PRICES:
        return 0.0
    usage = effective_usage(usage)
    p_in, p_out = PRICES[model]
    inp = usage.get("input_tokens", 0) or 0
    out = usage.get("output_tokens", 0) or 0
    cw = usage.get("cache_creation_input_tokens", 0) or 0
    cr = usage.get("cache_read_input_tokens", 0) or 0
    if model in LONG_PROMPT_PRICES:
        limit, long_in, long_out = LONG_PROMPT_PRICES[model]
        if inp + cw + cr > limit:
            p_in, p_out = long_in, long_out
    read_mult = CACHE_READ_MULT.get(model, 0.10)
    return (inp * p_in + cw * p_in * CACHE_WRITE_MULT + cr * p_in * read_mult + out * p_out) / 1e6


def _strip_none(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none(v) for v in obj]
    return obj


def _cache_key(request: dict, sample: int) -> str:
    blob = json.dumps({"request": request, "sample": sample}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class DiskCache:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        path = self._path(key)
        if path.exists():
            return json.loads(path.read_text())
        return None

    def put(self, key: str, value: dict) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(path)


class AnthropicLLM:
    """Claude through the official async SDK."""

    def __init__(
        self,
        model: str,
        budget: Budget,
        cache: DiskCache,
        *,
        effort: str | None = None,
        max_tokens: int = 16000,
        concurrency: int = 8,
        auto_cache: bool = True,
    ):
        import anthropic  # imported here so offline runs don't need the SDK

        # Credentials: whatever the SDK finds (ANTHROPIC_API_KEY, or an `ant auth login`
        # sign-in). Call preflight() to fail fast, for free, before a run starts.
        self.model = model
        self.auto_cache = auto_cache
        self.budget = budget
        self.cache = cache
        self.effort = effort
        self.max_tokens = max_tokens
        self.client = anthropic.AsyncAnthropic(max_retries=6)
        self.sem = asyncio.Semaphore(concurrency)

    async def preflight(self) -> None:
        """Check credentials and the model id with a free models.retrieve call."""
        try:
            await self.client.models.retrieve(self.model)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"Can't use {self.model}: {type(e).__name__}: {e}\n"
                "Sign in with `ant auth login` or set ANTHROPIC_API_KEY, or run with --fake.") from e

    def _estimate(self, request: dict) -> float:
        """Conservative cost of one call, reserved against the budget while it runs."""
        chars = len(json.dumps(request.get("messages", []))) + len(str(request.get("system", "")))
        p_in, p_out = PRICES.get(self.model, (0.0, 0.0))
        return (chars / 3.5 * p_in + min(request["max_tokens"], 4000) * p_out) / 1e6

    async def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        sample: int = 0,
        role: str = "",
        betas: list[str] | None = None,
        extra: dict | None = None,
    ) -> Reply:
        """One Messages API call. `betas` routes through client.beta.messages; `extra`
        adds request fields such as {"compaction": {"type": "summarize"}}."""
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools:
            request["tools"] = tools
        if self.effort:
            request["output_config"] = {"effort": self.effort}
        if extra:
            request.update(extra)
        # Automatic prompt caching: the breakpoint follows the end of the conversation,
        # so each step of a tool loop reads the previous steps from cache.
        if self.auto_cache and "compaction" not in request:
            request["cache_control"] = {"type": "ephemeral"}

        key = _cache_key({**request, "betas": sorted(betas or [])}, sample)
        hit = self.cache.get(key)
        if hit is not None:
            return Reply(**{**hit, "from_cache": True})

        est = self._estimate(request)
        self.budget.check(est)
        async with self.sem:
            self.budget.reserve(est)
            try:
                if betas:
                    response = await self.client.beta.messages.create(**request, betas=betas)
                else:
                    response = await self.client.messages.create(**request)
            finally:
                self.budget.release(est)
        data = response.to_dict()
        content = _strip_none(data.get("content", []))
        reply = Reply(
            text="".join(b.get("text", "") for b in content if b.get("type") == "text"),
            tool_calls=[
                {"id": b["id"], "name": b["name"], "input": b.get("input", {})}
                for b in content
                if b.get("type") == "tool_use"
            ],
            content=content,
            stop_reason=data.get("stop_reason") or "",
            usage=_strip_none(data.get("usage") or {}),
            model=data.get("model") or self.model,
        )
        self.budget.charge(self.model, reply.usage)
        self.cache.put(key, asdict(reply))
        return reply


class FakeLLM:
    """Deterministic offline stand-in. Each experiment registers a handler per role.

    A handler gets (system, messages, tools) and returns (text, tool_calls).
    Only for checking that the pipeline runs and scores; never a result.
    """

    def __init__(self, model: str = "fake", handlers: dict[str, Callable] | None = None):
        self.model = model
        self.handlers = handlers or {}
        self.budget = Budget(max_usd=float("inf"))

    async def complete(self, *, system, messages, tools=None, max_tokens=None, sample=0, role="", betas=None,
                       extra=None):
        handler = self.handlers.get(role)
        if handler is None:
            raise KeyError(f"FakeLLM has no handler for role {role!r}")
        # The real API refuses a compaction block unless the request names its beta. Fail the same way.
        if not betas and any(isinstance(m["content"], list) and any(
                isinstance(c, dict) and c.get("type") == "compaction" for c in m["content"]) for m in messages):
            raise ValueError("400: a compaction block was sent without the compaction beta header")
        out = handler(system, messages, tools)
        chars = len(system) + sum(len(json.dumps(m["content"])) for m in messages)
        if isinstance(out, dict):  # a handler that shapes the whole response (e.g. a compaction block)
            return Reply(text="", tool_calls=[], content=out["content"], stop_reason=out["stop_reason"],
                         usage={"input_tokens": chars // 4, "output_tokens": 0}, model=self.model, fake=True)
        text, tool_calls = out
        content = ([{"type": "text", "text": text}] if text else []) + [
            {"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["input"]} for c in tool_calls
        ]
        return Reply(
            text=text,
            tool_calls=tool_calls,
            content=content,
            stop_reason="tool_use" if tool_calls else "end_turn",
            usage={"input_tokens": chars // 4, "output_tokens": len(text) // 4},
            model=self.model,
            fake=True,
        )


def make_llm(model: str, *, fake: bool, budget: Budget, cache: DiskCache, handlers=None, **kw):
    if fake:
        return FakeLLM(model=f"fake:{model}", handlers=handlers)
    return AnthropicLLM(model, budget, cache, **kw)
