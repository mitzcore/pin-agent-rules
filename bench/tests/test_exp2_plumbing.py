"""Plumbing tests for experiment 2 (wiki as map, verify at source).

Everything here runs on the deterministic fake model. These tests check that the
pipeline runs, records and scores correctly; nothing in them is a result.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from pinbench.exp2_runbooks import run as run_mod
from pinbench.exp2_runbooks.agent import (
    CONDITIONS,
    MAP_VERIFY_INSTRUCTION,
    NUDGE,
    TOOL_DEFS,
    ToolEnv,
    run_agent,
    system_prompt,
    tools_for,
)
from pinbench.exp2_runbooks.corpus import apply_drift, generate_corpus
from pinbench.exp2_runbooks.fake import FAKE_HANDLERS
from pinbench.exp2_runbooks.questions import make_questions
from pinbench.exp2_runbooks.scoring import SCORE_FIELDS, normalize_command, score_answer
from pinbench.exp2_runbooks.wiki import build_wiki
from pinbench.llm import FakeLLM
from pinbench.records import read_records

SERVICES = 8
PER_SERVICE = 2
DRIFT = 0.25  # 2 of 8 pages, 4 drifted questions
ALL_CONDITIONS = ("wiki_only", "search_only", "both", "map_verify")
RECORD_FIELDS = (
    "run_id", "condition", "sample", "qid", "service", "page_id", "alert", "drifted", "page_drifted",
    *SCORE_FIELDS, "refused", "error", "steps", "tool_calls", "n_tool_calls", "input_tokens", "output_tokens",
    "cost_usd", "fake",
)


def _world(services: int = SERVICES, drift: float = DRIFT, seed: int = 0):
    original = generate_corpus(services, seed)
    current, log = apply_drift(original, drift, seed)
    return original, current, log, make_questions(original, current, log, PER_SERVICE, seed)


@pytest.fixture(scope="module")
def fake_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("exp2") / "run.jsonl"
    code = run_mod.main([
        "--fake", "--services", str(SERVICES), "--questions-per-service", str(PER_SERVICE),
        "--drift", str(DRIFT), "--conditions", ",".join(ALL_CONDITIONS), "--samples", "1",
        "--max-usd", "1", "--out", str(out), "--cache", str(out.parent / "cache"),
    ])
    return code, out, read_records(out)


def test_run_exits_cleanly_and_saves_artifacts(fake_run):
    code, out, _ = fake_run
    assert code == 0
    wiki = json.loads(out.with_suffix(".wiki.json").read_text())
    assert wiki["meta"]["fake"] is True
    assert wiki["meta"]["missing_pages"] == []
    assert len(wiki["entries"]) == SERVICES
    corpus = json.loads(out.with_suffix(".corpus.json").read_text())
    assert set(corpus) == {"original", "current", "drift", "questions"}
    assert len(corpus["drift"]["drifted_pages"]) == 2
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert meta["fake"] is True and meta["n_jobs"] == SERVICES * PER_SERVICE * len(ALL_CONDITIONS)


def test_records_for_every_condition(fake_run):
    _, _, records = fake_run
    assert len({r["run_id"] for r in records}) == 1
    keys_by_condition = {}
    for c in ALL_CONDITIONS:
        rows = [r for r in records if r["condition"] == c]
        assert len(rows) == SERVICES * PER_SERVICE, c
        keys_by_condition[c] = {(r["sample"], r["qid"]) for r in rows}
    # Every condition answered the same questions, so comparisons are paired.
    assert len({frozenset(k) for k in keys_by_condition.values()}) == 1


def test_scoring_fields_exist_and_runs_are_clean(fake_run):
    _, _, records = fake_run
    for r in records:
        missing = [f for f in RECORD_FIELDS if f not in r]
        assert not missing, missing
        assert all(isinstance(r[f], bool) for f in SCORE_FIELDS)
        assert r["fake"] is True
        assert r["error"] is None and r["refused"] is False
        assert 1 <= r["steps"] <= 10
        assert r["submitted"] and r["tool_calls"][-1]["name"] == "submit_answer"
    assert any(r["drifted"] for r in records) and any(not r["drifted"] for r in records)


def test_fake_map_verify_beats_wiki_only_on_drifted_pages(fake_run):
    """Not a finding: fake.py builds this gap in. The test checks that scoring can see it."""
    _, _, records = fake_run

    def acc(condition):
        rows = [r for r in records if r["condition"] == condition and r["drifted"]]
        return sum(r["correct_both"] for r in rows) / len(rows)

    assert acc("map_verify") > acc("wiki_only")
    assert any(r["stale"] for r in records if r["condition"] == "wiki_only")
    assert not any(r["stale"] for r in records if r["condition"] == "map_verify")


def test_gold_answer_scores_correct():
    *_, questions = _world()
    for q in questions:
        s = score_answer(q, q.gold_command, q.gold_threshold)
        assert s["correct_command"] and s["correct_threshold"] and s["correct_both"], q.qid
        assert not s["stale"] and not s["near_miss"]
        # Formatting noise a model might add is normalized away; the threshold may come back as an int.
        noisy = f"$ `{q.gold_command.replace(' ', '   ')}`"
        thr = int(q.gold_threshold) if q.gold_threshold.is_integer() else q.gold_threshold
        assert score_answer(q, noisy, thr)["correct_both"]
    q = questions[0]
    assert not score_answer(q, q.gold_command + " --dry-run", q.gold_threshold)["correct_command"]
    assert not score_answer(q, q.gold_command, q.gold_threshold + 1)["correct_threshold"]
    assert score_answer(q, None, None) == {**{f: False for f in SCORE_FIELDS}}


def test_stale_answer_is_flagged_stale():
    *_, questions = _world()
    drifted = [q for q in questions if q.drifted]
    assert len(drifted) == 4
    for q in drifted:
        s = score_answer(q, q.original_command, q.original_threshold)
        assert s["stale"] and s["stale_command"] and s["stale_threshold"], q.qid
        assert not s["correct_command"] and not s["correct_threshold"] and not s["near_miss"]
        half = score_answer(q, q.gold_command, q.original_threshold)
        assert half["correct_command"] and half["stale_threshold"] and not half["stale_command"]
    for q in questions:
        if not q.drifted:
            assert score_answer(q, q.original_command, q.original_threshold)["correct_both"]


def test_sibling_answer_is_flagged_near_miss():
    *_, questions = _world()
    with_siblings = [q for q in questions if q.sibling_commands]
    assert with_siblings
    for q in with_siblings:
        s = score_answer(q, q.sibling_commands[0], q.sibling_thresholds[0])
        assert s["near_miss_command"] and s["near_miss_threshold"] and not s["stale"], q.qid


def test_corpus_is_deterministic_and_drift_is_fully_logged():
    original, current, log, _ = _world()
    assert generate_corpus(SERVICES, 0).fingerprint() == original.fingerprint()
    assert generate_corpus(SERVICES, 1).fingerprint() != original.fingerprint()
    assert apply_drift(original, DRIFT, 0)[0].fingerprint() == current.fingerprint()
    assert original.fingerprint() == generate_corpus(SERVICES, 0).fingerprint()  # drift did not mutate it
    logged = {(c.page_id, c.alert, c.field) for c in log.changes}
    actual = set()
    for rb in original.runbooks:
        for a in rb.alerts:
            b = current.page(rb.page_id).alert(a.name)
            if a.threshold != b.threshold:
                actual.add((rb.page_id, a.name, "threshold"))
            if a.command != b.command:
                actual.add((rb.page_id, a.name, "command"))
    assert logged == actual
    for pid in log.drifted_pages:  # every drifted page changed at least one threshold and one command
        assert {f for p, _, f in logged if p == pid} == {"threshold", "command"}
    # Near-miss traps exist: every service has a sibling with a confusable name.
    assert all(original.siblings(rb.page_id) for rb in original.runbooks)


def test_conditions_differ_only_where_intended():
    both, mv = CONDITIONS["both"], CONDITIONS["map_verify"]
    assert tools_for(both) == tools_for(mv)
    assert system_prompt(mv).replace(MAP_VERIFY_INSTRUCTION + "\n\n", "") == system_prompt(both)
    for tool in TOOL_DEFS.values():
        schema = tool["input_schema"]
        assert tool["strict"] is True and schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


def test_tool_loop_message_shape():
    """Assistant content goes back unchanged; one user message carries every tool_result of a turn."""
    original, current, *_ = _world()
    questions = make_questions(original, current, apply_drift(original, DRIFT, 0)[1], PER_SERVICE)
    q = questions[0]
    wiki = asyncio.run(build_wiki(FakeLLM(handlers=FAKE_HANDLERS), original, price_model="claude-opus-5-5"))
    seen = []

    def scripted(system, messages, tools):
        seen.append(json.loads(json.dumps(messages)))
        turn = len(seen)
        if turn == 1:  # two parallel calls
            return "", [{"id": "t1", "name": "search_wiki", "input": {"query": q.service}},
                        {"id": "t2", "name": "read_source", "input": {"page_id": q.page_id}}]
        if turn == 2:  # ends the turn without submitting: gets one reminder
            return "I think I know.", []
        return "", [{"id": "t3", "name": "submit_answer", "input": {"command": q.gold_command, "threshold": "7"}}]

    out = asyncio.run(run_agent(FakeLLM(handlers={"agent": scripted}), q, CONDITIONS["both"],
                                ToolEnv(wiki, current), sample=0, price_model="claude-opus-5-5"))
    second = seen[1]
    assert second[1] == {"role": "assistant", "content": [
        {"type": "tool_use", "id": "t1", "name": "search_wiki", "input": {"query": q.service}},
        {"type": "tool_use", "id": "t2", "name": "read_source", "input": {"page_id": q.page_id}},
    ]}
    assert second[2]["role"] == "user" and [b["tool_use_id"] for b in second[2]["content"]] == ["t1", "t2"]
    assert all(b["type"] == "tool_result" and isinstance(b["content"], str) for b in second[2]["content"])
    assert seen[2][-1] == {"role": "user", "content": NUDGE}
    assert out.submitted and out.nudged and out.steps == 3 and out.threshold == 7.0
    assert normalize_command(out.command) == normalize_command(q.gold_command)


def test_estimate_makes_no_model_calls(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("--estimate must not create a model client")

    monkeypatch.setattr(run_mod, "make_llm", boom)
    assert run_mod.main(["--estimate", "--services", str(SERVICES)]) == 0
    text = capsys.readouterr().out
    for c in ALL_CONDITIONS:
        assert c in text
    assert "TOTAL" in text and "wiki build" in text


class _ChargingFake(FakeLLM):
    """The fake model, but billed against the run's real Budget at list prices, to exercise the cap."""

    def __init__(self, model, budget, handlers):
        super().__init__(model=f"fake:{model}", handlers=handlers)
        self.price_model, self.budget = model, budget

    async def complete(self, **kw):
        self.budget.check()
        reply = await super().complete(**kw)
        self.budget.charge(self.price_model, reply.usage)
        return reply


@pytest.mark.parametrize("max_usd, phase", [("0.001", "wiki"), ("0.08", "agent")])
def test_budget_cap_stops_cleanly(tmp_path, monkeypatch, capsys, max_usd, phase):
    monkeypatch.setattr(run_mod, "make_llm",
                        lambda model, *, fake, budget, cache, handlers=None, **kw: _ChargingFake(model, budget, handlers))
    out = tmp_path / "run.jsonl"
    code = run_mod.main(["--fake", "--services", str(SERVICES), "--max-usd", max_usd, "--concurrency", "2",
                         "--out", str(out), "--cache", str(tmp_path / "cache")])
    text = capsys.readouterr().out
    assert code == 2 and "STOPPED: budget cap reached" in text
    if phase == "wiki":
        assert "No agent runs were made" in text and not out.exists()
    else:
        records = read_records(out)
        assert 0 < len(records) < SERVICES * PER_SERVICE * len(ALL_CONDITIONS)
        assert "PARTIAL" in text and all(r["error"] is None for r in records)


def test_real_client_request_shape_offline(tmp_path, monkeypatch):
    """Drive the real AnthropicLLM with messages.create replaced: checks the exact request bodies.

    Offline: dummy key, base URL pointed at a closed local port, and the SDK call is
    intercepted before any HTTP happens.
    """
    pytest.importorskip("anthropic")
    from pinbench.llm import AnthropicLLM, Budget, DiskCache

    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-offline-test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
    original, current, *_ = _world()
    q = next(q for q in make_questions(original, current, apply_drift(original, DRIFT, 0)[1], PER_SERVICE)
             if q.drifted)
    wiki = asyncio.run(build_wiki(FakeLLM(handlers=FAKE_HANDLERS), original, price_model="claude-opus-5-5"))
    thinking = {"type": "thinking", "thinking": "", "signature": "sig-abc"}
    turns = [
        [thinking, {"type": "tool_use", "id": "toolu_1", "name": "search_wiki", "input": {"query": q.service}}],
        [{"type": "tool_use", "id": "toolu_2", "name": "read_source", "input": {"page_id": q.page_id}}],
        [{"type": "tool_use", "id": "toolu_3", "name": "submit_answer",
          "input": {"command": q.gold_command, "threshold": q.gold_threshold}}],
    ]
    requests = []

    class _Response:
        def __init__(self, content):
            self._d = {"content": content, "stop_reason": "tool_use", "model": "claude-opus-5-5",
                       "usage": {"input_tokens": 1000, "output_tokens": 100}}

        def to_dict(self):
            return json.loads(json.dumps(self._d))

    async def create(**request):
        requests.append(json.loads(json.dumps(request)))
        return _Response(turns[len(requests) - 1])

    budget = Budget(max_usd=5.0)
    llm = AnthropicLLM("claude-opus-5-5", budget, DiskCache(tmp_path / "cache"))
    monkeypatch.setattr(llm.client.messages, "create", create)
    out = asyncio.run(run_agent(llm, q, CONDITIONS["map_verify"], ToolEnv(wiki, current),
                                sample=0, price_model="claude-opus-5-5"))

    assert out.submitted and score_answer(q, out.command, out.threshold)["correct_both"]
    assert len(requests) == 3 and budget.calls == 3
    for r in requests:
        # No tool_choice, sampling or thinking parameters; automatic prompt caching only.
        assert set(r) == {"model", "max_tokens", "system", "messages", "tools", "cache_control"}
        assert r["cache_control"] == {"type": "ephemeral"}
        assert MAP_VERIFY_INSTRUCTION in r["system"]
        assert [t["name"] for t in r["tools"]] == ["search_wiki", "read_wiki", "search_sources", "read_source",
                                                   "submit_answer"]
    second = requests[1]["messages"]
    assert second[1] == {"role": "assistant", "content": turns[0]}  # thinking block sent back unchanged
    assert second[2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": second[2]["content"][0]["content"]}]}
    assert requests[2]["messages"][:3] == second  # append-only history
