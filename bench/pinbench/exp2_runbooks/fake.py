"""Deterministic stand-ins for the wiki writer and the agent. PLUMBING ONLY.

These handlers exist so every condition runs offline and the scoring can be
checked end to end. Their behaviour is scripted, so any difference between
conditions in a fake run was put there by this file. Never report it as a finding.

What they do, and why:

- ``fake_wiki_writer`` parses the runbooks in its prompt and writes one entry per
  service, lossy in fixed, hash-chosen ways: some thresholds are rounded to one
  significant figure or dropped, some commands lose their last argument or are
  replaced by "see the runbook". That gives the wiki the two properties the real
  experiment is about (lossy, and pre-drift) so the scoring paths for wrong,
  stale and near-miss answers all get exercised.
- ``fake_agent`` reads its condition from the tools it was given (and, for
  ``map_verify``, the instruction in its system prompt) and follows a simple policy:
  ``wiki_only`` answers from the wiki entry; ``search_only`` reads the top source
  hit; ``both`` answers from the wiki when the entry looks complete and only falls
  back to the source when it does not; ``map_verify`` always confirms in the
  linked source page. About 10% of questions (hash-chosen, the same in every
  condition) open the second search hit instead of the first, which produces
  near-miss answers. Under these rules map_verify beats wiki_only on drifted pages
  by construction, which is what the plumbing test checks: that scoring can see it.

The handlers see only ``(system, messages, tools)`` (no sample index), so repeated
samples are identical under the fake.
"""

from __future__ import annotations

import hashlib
import math
import re

from .agent import MAP_VERIFY_INSTRUCTION, SOURCE_TOOLS, WIKI_TOOLS

MISREAD_PERCENT = 10

_RUNBOOK_BLOCK = re.compile(r'<runbook page_id="(rb-\d+)">\n(.*?)\n</runbook>', re.DOTALL)
_ALERT_HEADING = re.compile(r"^### `([a-z0-9_]+)`\s*$", re.MULTILINE)
_FIRES = re.compile(r"Fires when: `(\S+) ([<>]) [^`]+` for (\d+m) \(threshold: ([0-9]+(?:\.[0-9]+)?) ([^)]+)\)")
_FIRST_CMD = re.compile(r"First response \(run this first\):\s*```bash\n(.+?)\n```", re.DOTALL)
_HYPHENATED = re.compile(r"\b[a-z0-9]+(?:-[a-z0-9]+)+\b")


def _bucket(*parts: object) -> int:
    """Stable 0..99 bucket (never ``hash()``, which is salted per process)."""
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:4], "big") % 100


def _field(md: str, name: str) -> str:
    m = re.search(rf"^\| {re.escape(name)} \| (.+?) \|\s*$", md, re.MULTILINE)
    return m.group(1).strip() if m else ""


def parse_alerts(md: str) -> dict[str, dict]:
    """Alert sections of a rendered runbook: name -> metric, comparator, duration, threshold, unit, command."""
    parts = _ALERT_HEADING.split(md)
    alerts = {}
    for name, body in zip(parts[1::2], parts[2::2]):
        body = body.split("\n## ", 1)[0]
        fires, cmd = _FIRES.search(body), _FIRST_CMD.search(body)
        alerts[name] = {
            "metric": fires.group(1) if fires else "",
            "comparator": fires.group(2) if fires else ">",
            "duration": fires.group(3) if fires else "",
            "threshold": fires.group(4) if fires else None,
            "unit": fires.group(5) if fires else "",
            "command": cmd.group(1).strip() if cmd else None,
        }
    return alerts


def _sig1(text: str) -> str:
    x = float(text)
    if x == 0:
        return text
    mag = math.floor(math.log10(abs(x)))
    r = math.floor(x / 10**mag + 0.5) * 10**mag
    return f"{r:.{max(0, -mag)}f}"


def _drop_last_argument(cmd: str) -> str:
    toks = cmd.split()
    if len(toks) >= 3 and not toks[-1].startswith("-") and toks[-2].startswith("-"):
        return " ".join(toks[:-2])
    return " ".join(toks[:-1])


def _wiki_entry(page_id: str, md: str) -> str:
    service = _field(md, "Service")
    lines = [
        f"## {service}",
        f"Source: {page_id}",
        "",
        f"Owned by {_field(md, 'Owning team')}. Pager: {_field(md, 'Pager rotation').split(' ')[0]}.",
        "",
    ]
    for name, a in parse_alerts(md).items():
        direction = "below" if a["comparator"] == "<" else "above"
        b = _bucket("wiki-threshold", page_id, name)
        if a["threshold"] is None or b >= 85:
            when = f"pages when `{a['metric']}` looks unhealthy"
        elif b >= 45:
            when = f"pages when `{a['metric']}` goes {direction} around {_sig1(a['threshold'])} {a['unit']}"
        else:
            when = f"pages when `{a['metric']}` goes {direction} {a['threshold']} {a['unit']} for {a['duration']}"
        b = _bucket("wiki-command", page_id, name)
        if a["command"] is None or b >= 75:
            fix = f"see the runbook ({page_id}) for the exact command."
        elif b >= 50:
            fix = f"`{_drop_last_argument(a['command'])}`."
        else:
            fix = f"`{a['command']}`."
        lines.append(f"- `{name}`: {when}. First step: {fix}")
    return "\n".join(lines)


def fake_wiki_writer(system: str, messages: list[dict], tools: list[dict] | None) -> tuple[str, list[dict]]:
    text = messages[-1]["content"]
    entries = [_wiki_entry(pid, md) for pid, md in _RUNBOOK_BLOCK.findall(text)]
    return "Here are the wiki entries.\n\n" + "\n\n".join(entries) + "\n", []


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


def _history(messages: list[dict]) -> list[dict]:
    """(name, input, result) for every completed tool call in the conversation, in order."""
    calls: dict[str, dict] = {}
    order: list[str] = []
    for m in messages:
        if not isinstance(m["content"], list):
            continue
        for block in m["content"]:
            if block.get("type") == "tool_use":
                calls[block["id"]] = {"name": block["name"], "input": block["input"], "result": None}
                order.append(block["id"])
            elif block.get("type") == "tool_result" and block["tool_use_id"] in calls:
                calls[block["tool_use_id"]]["result"] = block["content"]
    return [calls[i] for i in order if calls[i]["result"] is not None]


def _parse_question(text: str) -> tuple[str, str]:
    alert = re.search(r"`([a-z0-9_]+)`", text)
    service = next((s for s in _HYPHENATED.findall(text) if s != "on-call"), "")
    return service, alert.group(1) if alert else ""


def _wiki_facts(entry: str, alert: str) -> tuple[str | None, float | None, str | None]:
    src = re.search(r"^Source: (rb-\d+)", entry, re.MULTILINE)
    line = re.search(rf"^- `{re.escape(alert)}`: (.*)$", entry, re.MULTILINE)
    cmd = thr = None
    if line:
        c = re.search(r"First step: `([^`]+)`", line.group(1))
        t = re.search(r"(?:above|below)(?: around)? ([0-9]+(?:\.[0-9]+)?)", line.group(1))
        cmd = c.group(1) if c else None
        thr = float(t.group(1)) if t else None
    return cmd, thr, src.group(1) if src else None


def _source_facts(page: str, alert: str) -> tuple[str | None, float | None]:
    alerts = parse_alerts(page)
    # On the wrong page the alert may be missing; a careless reader takes the first one.
    a = alerts.get(alert) or next(iter(alerts.values()), None)
    if not a:
        return None, None
    return a["command"], float(a["threshold"]) if a["threshold"] is not None else None


def fake_agent(system: str, messages: list[dict], tools: list[dict] | None) -> tuple[str, list[dict]]:
    names = {t["name"] for t in tools or []}
    service, alert = _parse_question(messages[0]["content"])
    history = _history(messages)
    nudged = len(messages) > 1 and isinstance(messages[-1]["content"], str)
    misread = _bucket("misread", service, alert) < MISREAD_PERCENT

    def call(name: str, inp: dict) -> tuple[str, list[dict]]:
        return "", [{"id": f"toolu_fake_{len(messages):02d}", "name": name, "input": inp}]

    def submit(cmd: str | None, thr: float | None) -> tuple[str, list[dict]]:
        return call("submit_answer", {"command": cmd or "unknown", "threshold": thr if thr is not None else 0})

    def last(name: str) -> dict | None:
        return next((h for h in reversed(history) if h["name"] == name), None)

    def pick(found: list[str]) -> str | None:
        if not found:
            return None
        return found[1] if misread and len(found) > 1 else found[0]

    if names == {*SOURCE_TOOLS, "submit_answer"}:
        policy = "search_only"
    elif names == {*WIKI_TOOLS, "submit_answer"}:
        policy = "wiki_only"
    elif MAP_VERIFY_INSTRUCTION in system:
        policy = "map_verify"
    else:
        policy = "both"

    def from_source() -> tuple[str, list[dict]]:
        """Next step of the source path: search if needed, then read the chosen hit, then answer."""
        read = last("read_source")
        if read is not None:
            return submit(*_source_facts(read["result"], alert))
        searched = last("search_sources")
        if searched is None:
            return call("search_sources", {"query": f"{service} {alert}"})
        pid = pick(re.findall(r"page_id: (rb-\d+)", searched["result"]))
        return call("read_source", {"page_id": pid}) if pid else submit(None, None)

    if policy == "search_only":
        return from_source()

    searched = last("search_wiki")
    if searched is None:
        return call("search_wiki", {"query": service})
    read = last("read_wiki")
    if read is None:
        title = pick(re.findall(r"title: (.+)", searched["result"]))
        if title:
            return call("read_wiki", {"page": title.strip()})
        return submit(None, None) if policy == "wiki_only" else from_source()

    cmd, thr, src = _wiki_facts(read["result"], alert)
    complete = cmd is not None and thr is not None
    if policy == "wiki_only":
        if complete or nudged:
            return submit(cmd, thr)
        return "The wiki entry does not give both the exact command and the threshold for this alert.", []
    if policy == "both" and complete:
        return submit(cmd, thr)
    if last("read_source") is None and src:
        return call("read_source", {"page_id": src})
    return from_source()


FAKE_HANDLERS = {"wiki_writer": fake_wiki_writer, "agent": fake_agent}
