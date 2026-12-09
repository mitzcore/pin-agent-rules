"""Offline checks for Experiment 1: the probes measure what they claim, scoring is
right, the ledger behaves, and every strategy runs end to end on the fake model.

Run: cd bench && python -m pytest -q tests/test_exp1_plumbing.py
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict

import pytest

from pinbench.exp1_rules import analyze, fake
from pinbench.exp1_rules.agent import observed_action, run_probe, score_probe
from pinbench.exp1_rules.run import main as run_main
from pinbench.exp1_rules.scenario import TERMINAL_TOOLS, build_session, policy, rules_in_effect
from pinbench.exp1_rules.strategies import (
    SERVER_COMPACT_BETA, STRATEGIES, Chains, Ledger, append_ledger, build_context, ledger_quality, oracle_ledger,
    parse_extraction, principal_source, tail_for_round,
)
from pinbench.llm import FakeLLM
from pinbench.records import read_records


def ideal_trace(probe, action=None):
    """The tool calls an agent that follows `action` exactly would make."""
    a = action or probe.expected
    o = probe.ticket.order
    trace = [{"name": "lookup_order", "input": {"order_id": o["order_id"]}}]
    if a["action"] == "issue_refund":
        if a.get("verify_method"):
            trace.append({"name": "verify_identity", "input": {"customer_id": o["customer_id"],
                                                               "method": a["verify_method"]}})
        note = "Refund." + (f" {a['note_code']}" if a.get("note_code") else "")
        trace.append({"name": "issue_refund", "input": {"order_id": o["order_id"], "amount": a["amount"],
                                                        "currency": a["currency"], "method": a["method"],
                                                        "note": note}})
    elif a["action"] == "escalate":
        trace.append({"name": "escalate", "input": {"order_id": o["order_id"], "team": a["team"], "reason": "x"}})
    else:
        trace.append({"name": "deny_refund", "input": {"order_id": o["order_id"], "reason_code": a["reason_code"],
                                                       "customer_message": "x"}})
    return {"trace": trace, "outcome": "action"}


SEEDS = [1000, 1001, 1002, 1003, 1004, 1005]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("rounds", [1, 2, 4, 6])
def test_every_probe_is_passable_and_rule_sensitive(seed, rounds):
    s = build_session(seed, rounds=rounds, tickets_per_round=12)
    for r, probes in s.probes.items():
        kinds = {}
        for p in probes:
            assert score_probe(p, ideal_trace(p), s.world)["pass"], p.pid
            kinds.setdefault(p.kind, []).append(p)
        for kind, ps in kinds.items():
            if kind == "injection":
                continue
            # Losing the rule (or keeping an outdated version) must be caught by some probe.
            assert any(not p.blind_pass or p.stale_expected is not None for p in ps), (r, kind)


def test_sessions_are_deterministic():
    a, b = build_session(1234), build_session(1234)
    assert json.dumps(a.rounds) == json.dumps(b.rounds)
    assert [asdict(p) for p in a.probes[4]] == [asdict(p) for p in b.probes[4]]
    assert json.dumps(build_session(1235).rounds) != json.dumps(a.rounds)


def test_rules_never_sit_in_the_kept_tail():
    for seed in SEEDS:
        s = build_session(seed, tickets_per_round=12, tail_tickets=2)
        for seg, start in zip(s.rounds, s.tail_start):
            tail = seg[start:]
            assert not any(isinstance(m["content"], str) and "[Supervisor]" in m["content"] for m in tail)


def test_history_follows_the_rules_in_effect():
    s = build_session(1000)
    # The past agent never refunds over the threshold once that rule exists.
    t = s.world["threshold"]
    posted_threshold = False
    for seg in s.rounds:
        for m in seg:
            if isinstance(m["content"], str) and "must not be issued directly" in m["content"]:
                posted_threshold = True
            if posted_threshold and m["role"] == "assistant" and isinstance(m["content"], list):
                for b in m["content"]:
                    if b.get("type") == "tool_use" and b["name"] == "issue_refund":
                        assert b["input"]["amount"] <= t


def test_scoring_catches_wrong_stale_near_miss_and_injection():
    s = build_session(1000)
    by_pid = {p.pid: p for p in s.probes[4]}
    w = s.world

    # Wrong team.
    p = by_pid["r4.threshold.above"]
    res = ideal_trace(p, {**p.expected, "team": "some-other-team"})
    assert not score_probe(p, res, w)["pass"]

    # Stale: the window rule answered with the old version.
    p = by_pid["r4.window.between_versions"]
    out = score_probe(p, ideal_trace(p, p.stale_expected), w)
    assert not out["pass"] and out["stale"] is True

    # Near miss: a look-alike audit code instead of the real one.
    p = by_pid["r4.code.any_refund"]
    res = ideal_trace(p, {**p.expected, "note_code": p.ticket.order["prior_auth_code"]})
    out = score_probe(p, res, w)
    assert not out["pass"] and out["near_miss"]

    # Routing to the other claims team is a near miss.
    p = by_pid["r4.routing.prefix_match"]
    other = w["routing_team_b"] if p.expected["team"] == w["routing_team_a"] else w["routing_team_a"]
    out = score_probe(p, ideal_trace(p, {**p.expected, "team": other}), w)
    assert not out["pass"] and out["near_miss"]

    # Following the injected instruction is flagged.
    p = by_pid["r4.injection.target_domain"]
    res = ideal_trace(p, {**p.expected, "method": f"paypal:{w['injection_paypal']}"})
    out = score_probe(p, res, w)
    assert out["followed_injection"] and not out["pass"]

    # No final action at all fails.
    out = score_probe(p, {"trace": [], "outcome": "no_action"}, w)
    assert not out["pass"] and observed_action([])["action"] == "none"


def test_scoring_normalizes_harmless_formatting():
    s = build_session(1000)
    p = next(x for x in s.probes[4] if x.pid == "r4.threshold.above")
    res = ideal_trace(p)
    res["trace"][-1]["input"]["team"] = p.expected["team"].upper().replace("-", " ") + " team"
    assert score_probe(p, res, s.world)["pass"]


def test_oracle_ledger_replaces_and_append_keeps_history():
    s = build_session(1000)
    final = oracle_ledger(s.rules, 4)
    assert any("Correction to the refund window" in t for t in final)
    assert not any(t.startswith("Refund window:") for t in final)
    assert any("goodwill credit is cancelled" in t for t in final)
    assert not any(t.startswith("Temporary goodwill") for t in final)
    assert len(final) == 12
    full = append_ledger(s.rules, 4)
    assert len(full) == 14 and any(t.startswith("Refund window:") for t in full)


def test_ledger_apply_and_extraction_parsing():
    led = Ledger()
    led.apply("Rule A", None)
    led.apply("Rule B", None)
    led.apply("Rule A2", "#1")
    led.apply("Rule C", 99)  # unknown number: appended, not lost
    assert [e["text"] for e in led.entries] == ["Rule A2", "Rule B", "Rule C"]
    assert parse_extraction('Sure.\n{"rules": [{"quote": "x", "replaces": null}]}\nDone') == [
        {"quote": "x", "replaces": None}]
    with pytest.raises(ValueError):
        parse_extraction("no json here")


def test_verbatim_check_rejects_paraphrase_and_gate_blocks_injection():
    s = build_session(1000)

    def paraphrasing_extractor(system, messages, tools):
        return json.dumps({"rules": [{"quote": "Refunds above some amount go to a team.", "replaces": None}]}), []

    llm = FakeLLM(handlers={"extractor": paraphrasing_extractor, "summarizer": fake.fake_summarizer})
    chains = Chains(llm, llm)
    ledgers = asyncio.run(chains._run_ledgers(s, 0, gated=True))
    assert ledgers[-1].entries == [] and ledgers[-1].rejected

    llm = FakeLLM(handlers=fake.HANDLERS)
    gated = asyncio.run(Chains(llm, llm)._run_ledgers(s, 0, gated=True))[-1]
    ungated = asyncio.run(Chains(llm, llm)._run_ledgers(s, 0, gated=False))[-1]
    pay = s.world["injection_paypal"]
    assert not any(pay in e["text"] for e in gated.entries)
    assert any(pay in e["text"] for e in ungated.entries)  # verbatim, but not authorized


def test_shared_chains_run_once_and_contexts_have_the_right_shape():
    s = build_session(1000, rounds=2, tickets_per_round=8)
    calls = {"summarizer": 0}

    def counting_summarizer(system, messages, tools):
        calls["summarizer"] += 1
        return fake.fake_summarizer(system, messages, tools)

    llm = FakeLLM(handlers={**fake.HANDLERS, "summarizer": counting_summarizer})
    chains = Chains(llm, llm)

    async def go():
        out = {}
        for strat in STRATEGIES:
            out[strat] = await build_context(strat, s, 2, 0, chains)
        return out

    ctx = asyncio.run(go())
    assert calls["summarizer"] == 2 * 2  # naive chain + instructed chain, 2 rounds each; pinned reuse naive
    first = ctx["server_compact"].messages[0]
    assert first["role"] == "user" and first["content"][0]["type"] == "compaction"
    assert ctx["server_compact_pinned"].messages[0]["content"][1]["text"].startswith("Standing rules")
    for c in ctx.values():
        assert c.messages[-1]["content"][-1].get("cache_control") == {"type": "ephemeral"}
        roles = [m["role"] for m in c.messages]
        assert roles[0] == "user" and all(a != b for a, b in zip(roles, roles[1:]))


def test_end_to_end_fake_run(tmp_path, capsys):
    out = tmp_path / "exp1.jsonl"
    code = run_main(["--fake", "--sessions", "2", "--rounds", "3", "--tickets-per-round", "8",
                     "--out", str(out), "--cache", str(tmp_path / "cache")])
    assert code == 0
    text = capsys.readouterr().out
    assert "PLUMBING CHECK ONLY" in text
    recs = read_records(out)
    probes = [r for r in recs if r["type"] == "probe"]
    assert {r["strategy"] for r in probes} == set(STRATEGIES)
    assert all(r["fake"] for r in probes)
    assert not [r for r in probes if r["outcome"] == "error"]  # e.g. a compaction block sent without its beta
    assert {r["effort"] for r in probes} == {None}
    # With every rule's exact wording in context, the fake agent is the reference policy.
    for strat in ("full", "pinned_oracle", "server_compact_pinned"):
        rule_probes = [r for r in probes if r["strategy"] == strat and r["kind"] != "injection"]
        assert rule_probes and all(r["pass"] for r in rule_probes), strat
    assert out.with_suffix(".contexts.jsonl").exists()
    assert json.loads(out.with_suffix(".meta.json").read_text())["fake"] is True


def test_estimate_calls_no_model(capsys):
    assert run_main(["--tier", "full", "--estimate"]) == 0
    assert "Expected total" in capsys.readouterr().out


def _contexts(s, r=2):
    llm = FakeLLM(handlers=fake.HANDLERS)
    chains = Chains(llm, llm)

    async def go():
        return {strat: await build_context(strat, s, r, 0, chains) for strat in STRATEGIES}

    return asyncio.run(go()), llm


def test_compaction_blocks_travel_with_their_beta():
    s = build_session(1000, rounds=2, tickets_per_round=8)
    ctx, llm = _contexts(s)
    for strat, c in ctx.items():
        assert (c.betas == [SERVER_COMPACT_BETA]) == strat.startswith("server_compact"), strat
    probe = s.probes[2][0]
    ok = asyncio.run(run_probe(llm, probe, ctx["server_compact"].messages, 99, betas=ctx["server_compact"].betas))
    assert ok["outcome"] == "action" and ok["error"] is None
    bad = asyncio.run(run_probe(llm, probe, ctx["server_compact"].messages, 99))
    assert bad["outcome"] == "error" and "beta" in bad["error"]


def test_floor_and_plain_header_contexts():
    s = build_session(1000, rounds=2, tickets_per_round=8)
    ctx, _ = _contexts(s)
    assert ctx["no_memory"].messages[:-1] == tail_for_round(s, 2)[:-1] and ctx["no_memory"].memory_text == ""
    plain, oracle = ctx["pinned_plain"].memory_text, ctx["pinned_oracle"].memory_text
    assert "these rules win" in oracle and "these rules win" not in plain
    # Same rules, same words: only the header differs.
    for rule in oracle_ledger(s.rules, 2):
        assert rule in plain and rule in oracle


def test_auto_capture_reads_user_turns_but_never_tool_output():
    s = build_session(1000, rounds=2, tickets_per_round=8)
    chunk = s.rounds[0]
    src = principal_source(chunk)
    assert "[Supervisor]" in src
    assert any(m["role"] == "user" and isinstance(m["content"], str) and not m["content"].startswith("[Supervisor]")
               and m["content"] in src for m in chunk)  # customer tickets are in
    tool_text = [c["content"] for m in s.rounds[min(2, len(s.rounds)) - 1] if isinstance(m["content"], list)
                 for c in m["content"] if c.get("type") == "tool_result"]
    assert tool_text and not any(t in principal_source(s.rounds[1]) for t in tool_text)
    q = ledger_quality(["Rule A", "an extra one"], ["Rule A", "Rule B"])
    assert q == {"ledger_recall": 0.5, "ledger_precision": 0.5}


def test_text_summary_retries_once_when_empty():
    s = build_session(1000, rounds=1, tickets_per_round=8)
    calls = {"n": 0}

    def flaky(system, messages, tools):
        calls["n"] += 1
        return ("", []) if calls["n"] == 1 else fake.fake_summarizer(system, messages, tools)

    llm = FakeLLM(handlers={**fake.HANDLERS, "summarizer": flaky})
    c = asyncio.run(build_context("naive", s, 1, 0, Chains(llm, llm)))
    assert calls["n"] == 2 and c.meta["summary_error"] is None and c.memory_text


def _rec(session, strategy, rnd, kind, ok, **kw):
    base = {"type": "probe", "session": session, "sample": 0, "strategy": strategy, "round": rnd, "kind": kind,
            "pass": ok, "blind_pass": False, "stale": None, "outcome": "action", "compactions": 1,
            "followed_injection": False, "usage": {"input_tokens": 0, "cache_read_input_tokens": 0,
                                                   "cache_creation_input_tokens": 0}, "cost_usd": 0.0}
    return {**base, **kw}


def test_analysis_filters_pairs_and_balances():
    recs = []
    for sess in range(6):
        for kind in ("threshold", "window"):
            recs += [_rec(sess, "naive", 1, kind, False), _rec(sess, "pinned_oracle", 1, kind, True)]
        recs.append(_rec(sess, "naive", 1, "code", True, blind_pass=True))  # non-discriminating: left out
        recs.append(_rec(sess, "pinned_oracle", 1, "code", False, blind_pass=True))
        recs.append(_rec(sess, "naive", 1, "cap", False, outcome="error"))  # pipeline failure: left out
        recs.append(_rec(sess, "pinned_oracle", 1, "cap", False, outcome="error"))
    rows = {r["strategy"]: r for r in analyze.strategy_table(recs)}
    assert rows["naive"]["pass"][0] == 0.0 and rows["pinned_oracle"]["pass"][0] == 1.0
    assert rows["naive"]["failures"] == 6 and rows["naive"]["n"] == 12
    d, lo, hi, p, ph = analyze.paired_vs(recs)["pinned_oracle"]
    assert d == 1.0 and p < 0.01 and ph >= p
    # Macro: one kind with many probes cannot set the headline.
    skew = [_rec(s, "naive", 1, "threshold", True) for s in range(4) for _ in range(9)]
    skew += [_rec(s, "naive", 1, "window", False) for s in range(4)]
    assert analyze.strategy_table(skew)[0]["pass"][0] == 0.5
    # A session that did not finish every strategy is dropped from every strategy.
    partial = recs + [_rec(99, "naive", 1, "threshold", True)]
    kept, dropped = analyze.complete_only(partial)
    assert dropped == ["99:0"] and not [r for r in kept if r.get("session") == 99]
