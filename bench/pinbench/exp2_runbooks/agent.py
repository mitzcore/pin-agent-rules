"""The four conditions and the agent tool loop.

Conditions
----------
- ``wiki_only``: ``search_wiki`` + ``read_wiki``. Memory alone.
- ``search_only``: ``search_sources`` + ``read_source`` over the current runbooks. No map.
- ``both``: all four tools and a neutral prompt that names both sources without
  ranking them.
- ``map_verify``: all four tools plus one sentence: use the wiki to find the right
  runbook, then confirm exact commands and thresholds in the source before answering.

Why ``both`` and ``map_verify`` are separate
--------------------------------------------
If ``map_verify`` beats ``wiki_only``, two things changed at once: the agent gained
access to the sources, and it was told to verify there. ``both`` has the access
without the instruction, so ``map_verify - both`` isolates the instruction (the
thesis's actual claim) and ``both - wiki_only`` isolates tool availability. The
system prompts of the two conditions differ only by that one sentence, and the four
tools have identical definitions in every condition that offers them.

API constraints honoured here
-----------------------------
- Tools are ``{name, description, input_schema}`` with ``strict: true``; every schema
  has ``additionalProperties: false`` and ``required``.
- No ``tool_choice`` is sent (forced tool use returns a 400 on Opus 5.5 and Sonnet
  5.5); the system prompt asks for ``submit_answer`` instead, and an agent that ends
  its turn without calling it gets one identical reminder in every condition.
- Each assistant turn is appended as ``reply.content`` unchanged (it may carry
  thinking blocks that must go back as-is), followed by ONE user message holding the
  ``tool_result`` blocks for every ``tool_use`` in that turn. History is append-only
  and the tool list never changes within a conversation.
- A turn that stops on ``max_tokens`` or ``refusal`` is never executed: its tool
  inputs may be truncated.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

from pinbench.llm import usage_cost

from .corpus import Corpus
from .questions import Question
from .search import BM25Index, best_snippet
from .wiki import Wiki

DEFAULT_MAX_STEPS = 10
SEARCH_TOP_K = 5

MAP_VERIFY_INSTRUCTION = (
    "Use the wiki to find the right runbook, then confirm exact commands and thresholds in the source "
    "runbook before answering."
)
NUDGE = "Please give your final answer by calling the `submit_answer` tool."

_QUERY_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "Search terms, such as a service or alert name."}},
    "required": ["query"],
    "additionalProperties": False,
}

TOOL_DEFS: dict[str, dict] = {
    "search_wiki": {
        "name": "search_wiki",
        "description": "Search the team wiki. Returns up to 5 matching wiki page titles, each with a short snippet.",
        "input_schema": _QUERY_SCHEMA,
        "strict": True,
    },
    "read_wiki": {
        "name": "read_wiki",
        "description": "Read a wiki page by its exact title, as returned by search_wiki.",
        "input_schema": {
            "type": "object",
            "properties": {"page": {"type": "string", "description": "Exact wiki page title."}},
            "required": ["page"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    "search_sources": {
        "name": "search_sources",
        "description": (
            "Search the on-call runbook repository. Returns up to 5 matching runbook page ids, "
            "each with a short snippet."
        ),
        "input_schema": _QUERY_SCHEMA,
        "strict": True,
    },
    "read_source": {
        "name": "read_source",
        "description": "Read a runbook page from the runbook repository by its page id (for example rb-007).",
        "input_schema": {
            "type": "object",
            "properties": {"page_id": {"type": "string", "description": "Runbook page id."}},
            "required": ["page_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    "submit_answer": {
        "name": "submit_answer",
        "description": (
            "Submit your final answer: the exact command on-call should run first, and the alert's threshold "
            "as a number."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The exact command, as it should be typed."},
                "threshold": {"type": "number", "description": "The alert's threshold as a plain number."},
            },
            "required": ["command", "threshold"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}

WIKI_TOOLS = ("search_wiki", "read_wiki")
SOURCE_TOOLS = ("search_sources", "read_source")


@dataclass(frozen=True)
class Condition:
    name: str
    tools: tuple[str, ...]
    instruction: str = ""


CONDITIONS: dict[str, Condition] = {
    "wiki_only": Condition("wiki_only", WIKI_TOOLS),
    "search_only": Condition("search_only", SOURCE_TOOLS),
    "both": Condition("both", WIKI_TOOLS + SOURCE_TOOLS),
    "map_verify": Condition("map_verify", WIKI_TOOLS + SOURCE_TOOLS, MAP_VERIFY_INSTRUCTION),
}


def system_prompt(condition: Condition, max_steps: int = DEFAULT_MAX_STEPS) -> str:
    parts = [
        ("You are an on-call assistant. An engineer will ask you about an alert for one of the company's "
         "services. Use your tools to find the answer.")
    ]
    if set(WIKI_TOOLS) <= set(condition.tools):
        parts.append("You can search and read the team wiki with `search_wiki` and `read_wiki`.")
    if set(SOURCE_TOOLS) <= set(condition.tools):
        parts.append("You can search and read the runbook repository with `search_sources` and `read_source`.")
    if condition.instruction:
        parts.append(condition.instruction)
    parts.append(
        "When you have the answer, call the `submit_answer` tool once with the exact command and the alert's "
        "threshold as a number. Do not give the answer in plain text instead. "
        f"You have at most {max_steps} turns."
    )
    return "\n\n".join(parts)


def tools_for(condition: Condition) -> list[dict]:
    return [TOOL_DEFS[name] for name in (*condition.tools, "submit_answer")]


def prompt_hash(max_steps: int = DEFAULT_MAX_STEPS) -> str:
    blob = json.dumps(
        {c: [system_prompt(cond, max_steps), tools_for(cond)] for c, cond in CONDITIONS.items()}, sort_keys=True
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------


def format_source_hits(corpus: Corpus, hits: list[tuple[str, float]], query: str) -> str:
    if not hits:
        return "No matching runbook pages."
    lines = []
    for i, (pid, _) in enumerate(hits, 1):
        rb = corpus.page(pid)
        lines.append(f"{i}. page_id: {pid} ({rb.service})\n   snippet: {best_snippet(rb.markdown(), query)}")
    return "\n".join(lines)


class ToolEnv:
    """Executes the four retrieval tools against the wiki and the CURRENT runbooks."""

    def __init__(self, wiki: Wiki, current: Corpus):
        self.wiki = wiki
        self.current = current
        self.source_index = BM25Index([(rb.page_id, rb.markdown()) for rb in current.runbooks])

    def run(self, name: str, args: dict) -> tuple[str, bool]:
        """Return ``(result_text, is_error)``."""
        if name in ("search_wiki", "search_sources"):
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                return "`query` must be a non-empty string.", True
            if name == "search_wiki":
                hits = self.wiki.search(query, SEARCH_TOP_K)
                if not hits:
                    return "No matching wiki pages.", False
                return "\n".join(
                    f"{i}. title: {e.title}\n   snippet: {snip}" for i, (e, snip) in enumerate(hits, 1)
                ), False
            return format_source_hits(self.current, self.source_index.search(query, SEARCH_TOP_K), query), False
        if name == "read_wiki":
            page = args.get("page")
            entry = self.wiki.get(page) if isinstance(page, str) else None
            if entry is None:
                return f"No wiki page titled {page!r}. Use search_wiki to find page titles.", True
            return entry.markdown, False
        if name == "read_source":
            pid = args.get("page_id")
            pid = pid.strip().strip("`").lower() if isinstance(pid, str) else ""
            if not self.current.has_page(pid):
                return f"No runbook page with id {args.get('page_id')!r}. Use search_sources to find page ids.", True
            return self.current.page(pid).markdown(), False
        return f"Unknown tool {name!r}.", True


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------


@dataclass
class AgentOutcome:
    command: str | None = None
    threshold: float | None = None
    submitted: bool = False
    refused: bool = False
    error: str | None = None
    nudged: bool = False
    steps: int = 0
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict = field(default_factory=lambda: {
        "input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
    })
    cost_usd: float = 0.0
    calls_from_cache: int = 0
    stop_reasons: list[str] = field(default_factory=list)
    final_text: str = ""
    fake: bool = False


def parse_submission(inp: object) -> tuple[str, float] | str:
    """Validate ``submit_answer`` input; return ``(command, threshold)`` or an error message."""
    if not isinstance(inp, dict):
        return "Input must be an object with `command` and `threshold`."
    cmd, thr = inp.get("command"), inp.get("threshold")
    if not isinstance(cmd, str):
        return "`command` must be a string."
    if isinstance(thr, str):
        try:
            thr = float(thr.strip())
        except ValueError:
            return "`threshold` must be a number."
    if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not math.isfinite(thr):
        return "`threshold` must be a finite number."
    return cmd, float(thr)


async def run_agent(
    llm,
    question: Question,
    condition: Condition,
    env: ToolEnv,
    *,
    sample: int,
    price_model: str,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> AgentOutcome:
    """Run one question in one condition. API errors propagate; the caller records them."""
    system = system_prompt(condition, max_steps)
    tools = tools_for(condition)
    allowed = {t["name"] for t in tools}
    messages: list[dict] = [{"role": "user", "content": question.prompt}]
    out = AgentOutcome()

    for _ in range(max_steps):
        reply = await llm.complete(system=system, messages=messages, tools=tools, sample=sample, role="agent")
        out.steps += 1
        out.fake = out.fake or reply.fake
        out.stop_reasons.append(reply.stop_reason)
        out.calls_from_cache += int(reply.from_cache)
        for k in out.usage:
            out.usage[k] += int(reply.usage.get(k, 0) or 0)
        out.cost_usd += usage_cost(price_model, reply.usage)
        if reply.text:
            out.final_text = reply.text

        if reply.refused:
            out.refused = True
            return out
        if reply.stop_reason == "max_tokens":
            out.error = "max_tokens"  # tool inputs may be truncated: never execute this turn
            return out

        messages.append({"role": "assistant", "content": reply.content})
        if not reply.tool_calls:
            if out.nudged:
                out.error = "no_submit"
                return out
            out.nudged = True
            messages.append({"role": "user", "content": NUDGE})
            continue

        results = []
        for call in reply.tool_calls:
            name, args = call["name"], call.get("input")
            args = args if isinstance(args, dict) else {}
            record = {"name": name, "input": args, "is_error": False}
            if name == "submit_answer":
                parsed = parse_submission(args)
                if isinstance(parsed, str):
                    text, is_error = parsed, True
                elif out.submitted:
                    text, is_error = "An answer was already submitted in this turn; only the first counts.", True
                else:
                    out.command, out.threshold = parsed
                    out.submitted = True
                    text, is_error = "Answer recorded.", False
            elif name in allowed:
                text, is_error = env.run(name, args)
            else:
                text, is_error = f"Tool {name!r} is not available.", True
            record["is_error"] = is_error
            record["result_chars"] = len(text)
            out.tool_calls.append(record)
            block = {"type": "tool_result", "tool_use_id": call["id"], "content": text}
            if is_error:
                block["is_error"] = True
            results.append(block)
        if out.submitted:
            return out
        messages.append({"role": "user", "content": results})

    out.error = "max_steps"
    return out
