"""Experiment 1: do an agent's rules survive real context compaction?

    cd bench
    python -m pinbench.exp1_rules.run --tier smoke --estimate     # what would it cost?
    python -m pinbench.exp1_rules.run --tier smoke --fake         # offline plumbing check
    python -m pinbench.exp1_rules.run --tier pilot                # real run (needs ANTHROPIC_API_KEY)

Per session: build a seeded shift of tickets with supervisor rules spread over
several rounds; after each round, compact the history with every strategy; then
hand the agent fresh probe tickets whose right answer depends on one rule, and
score its tool calls. Records go to a JSONL file; the compacted memories go next
to it (*.contexts.jsonl) so every number can be traced to the text behind it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from ..llm import PRICES, Budget, BudgetExceeded, DiskCache, make_llm, usage_cost
from ..records import RecordWriter, read_records
from . import analyze
from .agent import run_probe, score_probe
from .fake import HANDLERS
from .scenario import AGENT_SYSTEM, TOOLS, build_session, render_transcript
from .strategies import CHAIN_GROUPS, STRATEGIES, Chains, build_context, chunk_for_round, injection_in_memory, rule_retention

TIERS = {
    "smoke": {"sessions": 2, "rounds": 2, "tickets_per_round": 10, "model": "claude-haiku-5-5", "effort": None},
    "pilot": {"sessions": 8, "rounds": 4, "tickets_per_round": 24, "model": "claude-sonnet-5-5", "effort": "medium"},
    "full": {"sessions": 30, "rounds": 4, "tickets_per_round": 24, "model": "claude-opus-5-5", "effort": "medium"},
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=TIERS, default="smoke", help="preset size and model (flags below override)")
    ap.add_argument("--sessions", type=int)
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--tickets-per-round", type=int)
    ap.add_argument("--tail-tickets", type=int, default=1, help="tickets kept verbatim after each compaction")
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--model", help="one model for every role")
    ap.add_argument("--agent-model")
    ap.add_argument("--summarizer-model")
    ap.add_argument("--extractor-model")
    ap.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], help="output_config.effort (tier default; recorded with the results)")
    ap.add_argument("--samples", type=int, default=1, help="independent replicates of every session pipeline")
    ap.add_argument("--seed", type=int, default=1000, help="first session seed")
    ap.add_argument("--no-injection", action="store_true")
    ap.add_argument("--max-usd", type=float, default=25.0, help="hard spending cap for this run")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default=None, help="JSONL output (default results/exp1/<tier>[-fake].jsonl)")
    ap.add_argument("--cache", default=".cache")
    ap.add_argument("--fake", action="store_true", help="offline deterministic stand-in model (plumbing only)")
    ap.add_argument("--estimate", action="store_true", help="print the expected token use and cost, call nothing")
    args = ap.parse_args(argv)
    tier = TIERS[args.tier]
    args.sessions = args.sessions or tier["sessions"]
    args.rounds = args.rounds or tier["rounds"]
    args.tickets_per_round = args.tickets_per_round or tier["tickets_per_round"]
    args.effort = args.effort or tier["effort"]
    base = args.model or tier["model"]
    args.agent_model = args.agent_model or base
    args.summarizer_model = args.summarizer_model or base
    args.extractor_model = args.extractor_model or base
    args.strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    unknown = set(args.strategies) - set(STRATEGIES)
    if unknown:
        ap.error(f"unknown strategies: {sorted(unknown)}")
    if args.out is None:
        args.out = f"results/exp1/{args.tier}{'-fake' if args.fake else ''}.jsonl"
    return args


def sessions_for(args):
    return [build_session(args.seed + i, rounds=args.rounds, tickets_per_round=args.tickets_per_round,
                          tail_tickets=args.tail_tickets, injection=not args.no_injection)
            for i in range(args.sessions)]


# ---------------------------------------------------------------------------
# Cost estimate (no model calls)
# ---------------------------------------------------------------------------

def _tok(text: str) -> int:
    return int(len(text) / 3.6)  # JSON-heavy text tokenizes denser than prose


def estimate(args) -> dict:
    """Rough token and dollar estimate from the actual generated sessions.

    Assumptions: a summary is ~1,500 output tokens including thinking; an agent step
    emits ~400 output tokens; a probe takes ~2.6 steps; the shared context of a
    (strategy, round) is written to the prompt cache once and read by every other
    probe step. Real runs record exact usage; treat this as an order of magnitude.
    """
    sessions = sessions_for(args)
    sys_tok = _tok(AGENT_SYSTEM + json.dumps(TOOLS))
    summary_out, step_out, steps = 1500, 400, 2.6
    per = {s: {"in": 0.0, "cached": 0.0, "write": 0.0, "out": 0.0, "calls": 0} for s in args.strategies}
    roles = {s: {} for s in args.strategies}
    for sess in sessions:
        for r in range(1, args.rounds + 1):
            chunk_tok = _tok(render_transcript(chunk_for_round(sess, r)))
            hist_tok = sum(_tok(render_transcript(seg)) for seg in sess.rounds[:r])
            n_probes = len(sess.probes[r])
            tail_tok = _tok(render_transcript(sess.rounds[r - 1][sess.tail_start[r - 1]:]))
            for s in args.strategies:
                p = per[s]
                if s == "full":
                    ctx = hist_tok
                else:
                    ctx = 1200 + tail_tok + (60 * 14 if s.startswith("pinned") else 0)
                    # Summaries: count each chain under every strategy that uses it (nominal cost).
                    p["in"] += chunk_tok + 1500
                    p["out"] += summary_out
                    p["calls"] += 1
                    if s in ("pinned_auto", "pinned_auto_ungated"):
                        p["in"] += (600 if s == "pinned_auto" else chunk_tok) + 900
                        p["out"] += 600
                        p["calls"] += 1
                prefix = sys_tok + ctx
                n_steps = n_probes * steps
                p["write"] += prefix
                p["cached"] += prefix * (n_steps - 1)
                p["in"] += n_steps * 450  # ticket + tool results + earlier steps of the same probe
                p["out"] += n_steps * step_out
                p["calls"] += n_steps
    model = args.agent_model
    p_in, p_out = PRICES.get(model, (0, 0))
    read_mult = 0.05 if model in ("claude-opus-5-5", "claude-sonnet-5-5") else 0.10
    total = 0.0
    rows = []
    for s, p in per.items():
        usd = (p["in"] * p_in + p["write"] * p_in * 1.25 + p["cached"] * p_in * read_mult + p["out"] * p_out) / 1e6
        usd_nocache = ((p["in"] + p["write"] + p["cached"]) * p_in + p["out"] * p_out) / 1e6
        rows.append((s, p, usd, usd_nocache))
        total += usd
    # Shared chains are paid once in a real run (disk cache): subtract the duplicates.
    per_chain = sum((_tok(render_transcript(chunk_for_round(sess, r))) + 1500) * p_in + summary_out * p_out
                    for sess in sessions for r in range(1, args.rounds + 1)) / 1e6
    dup = sum(max(len([s for s in group if s in args.strategies]) - 1, 0) for group in CHAIN_GROUPS.values()) * per_chain
    print(f"Estimate for {args.sessions} sessions x {args.rounds} rounds x {args.samples} sample(s), "
          f"model {model} (prices per 1M tokens: ${p_in} in / ${p_out} out)")
    print(f"{'strategy':22s} {'calls':>7s} {'input tok':>11s} {'cache reads':>12s} {'output tok':>11s} "
          f"{'USD':>8s} {'USD no cache':>12s}")
    for s, p, usd, usd_nc in rows:
        print(f"{s:22s} {p['calls'] * args.samples:7.0f} {(p['in'] + p['write']) * args.samples:11,.0f} "
              f"{p['cached'] * args.samples:12,.0f} {p['out'] * args.samples:11,.0f} {usd * args.samples:8.2f} "
              f"{usd_nc * args.samples:12.2f}")
    real = (total - dup) * args.samples
    print(f"Expected total: about ${real:.2f} (shared summary chains counted once). Cap: ${args.max_usd:.2f}.")
    if args.summarizer_model != model or args.extractor_model != model:
        print("Note: summarizer/extractor models differ from the agent model; the estimate prices everything "
              "at the agent model's rates.")
    return {"usd": real}


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

async def run(args) -> int:
    budget = Budget(max_usd=args.max_usd)
    cache = DiskCache(Path(args.cache))
    kw = {"effort": args.effort, "concurrency": args.concurrency} if not args.fake else {}
    agent_llm = make_llm(args.agent_model, fake=args.fake, budget=budget, cache=cache, handlers=HANDLERS, **kw)
    summ_llm = make_llm(args.summarizer_model, fake=args.fake, budget=budget, cache=cache, handlers=HANDLERS, **kw)
    extr_llm = make_llm(args.extractor_model, fake=args.fake, budget=budget, cache=cache, handlers=HANDLERS, **kw)
    if not args.fake:  # free credential and model check before anything is spent
        try:
            for model, llm in {args.agent_model: agent_llm, args.summarizer_model: summ_llm,
                               args.extractor_model: extr_llm}.items():
                await llm.preflight()
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    chains = Chains(summ_llm, extr_llm)
    sessions = sessions_for(args)

    out = Path(args.out)
    if out.exists():
        out.unlink()  # reruns are free from the disk cache; never mix two runs in one file
    ctx_path = out.with_suffix(".contexts.jsonl")
    if ctx_path.exists():
        ctx_path.unlink()
    meta = {k: v for k, v in vars(args).items()}
    meta["experiment"] = "exp1_rules"
    writer = RecordWriter(out, meta)
    ctx_writer = RecordWriter(ctx_path, {"experiment": "exp1_rules", "kind": "contexts"})

    async def one(sess, sample, strategy, r):
        ctx = await build_context(strategy, sess, r, sample, chains)
        retention = rule_retention(ctx.memory_text, sess, r)
        cost = 0.0
        if not args.fake:
            cost += usage_cost(args.summarizer_model, ctx.meta.get("summary_usage") or {})
            cost += usage_cost(args.extractor_model, ctx.meta.get("extractor_usage") or {})
        writer.write({"type": "context", "session": sess.seed, "sample": sample, "strategy": strategy, "round": r,
                      "retention": retention, "injection_in_memory": injection_in_memory(ctx.memory_text, sess),
                      "memory_chars": len(ctx.memory_text), "cost_usd": round(cost, 6), "fake": args.fake,
                      **{k: v for k, v in ctx.meta.items() if k not in ("summary_usage",)}})
        if strategy != "full":
            ctx_writer.write({"session": sess.seed, "sample": sample, "strategy": strategy, "round": r,
                              "memory": ctx.memory_text})
        ticket_number = r * args.tickets_per_round + 1

        async def probe_task(probe):
            # The strategy salts the cache key: two strategies that happen to build the same context
            # still get independent draws, so paired differences are not shrunk by shared responses.
            res = await run_probe(agent_llm, probe, ctx.messages, ticket_number, sample=f"{strategy}:{sample}",
                                  betas=ctx.betas)
            sc = score_probe(probe, res, sess.world)
            writer.write({
                "type": "probe", "session": sess.seed, "sample": sample, "strategy": strategy, "round": r,
                "pid": probe.pid, "kind": probe.kind, "variant": probe.variant, "rule_rid": probe.rule_rid,
                "rule_round": probe.rule_round, "compactions": r - probe.rule_round + 1,
                "pass": sc["pass"], "checks": sc["checks"], "stale": sc["stale"], "near_miss": sc["near_miss"],
                "followed_injection": sc["followed_injection"], "blind_pass": probe.blind_pass,
                "expected": probe.expected, "observed": sc["observed"], "trace": res["trace"],
                "outcome": res["outcome"], "error": res["error"], "refused": res["refused"], "steps": res["steps"],
                "usage": res["usage"], "cost_usd": res["cost_usd"], "fake": res["fake"],
                "agent_model": args.agent_model, "summarizer_model": args.summarizer_model,
                "effort": args.effort, "context_error": bool(ctx.meta.get("summary_error")),
            })

        await asyncio.gather(*(probe_task(p) for p in sess.probes[r]))

    jobs = [one(sess, sample, s, r) for sess in sessions for sample in range(args.samples)
            for s in args.strategies for r in range(1, args.rounds + 1)]
    stopped = None
    try:
        await asyncio.gather(*jobs)
    except BudgetExceeded as e:
        stopped = str(e)
    finally:
        writer.close()
        ctx_writer.close()
    records = read_records(out)
    analyze.print_report(records, fake=args.fake)
    print(f"\nRecords: {out}\nCompacted memories: {ctx_path}")
    if not args.fake:
        print(f"Spent this run (fresh calls only): ${budget.spent_usd:.2f} over {budget.calls} calls")
    if stopped:
        print(f"\nSTOPPED EARLY at the spending cap: {stopped}. Results above are partial; rerun with a higher "
              "--max-usd to continue (finished calls are cached and cost nothing again).")
        return 2
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.estimate:
        estimate(args)
        return 0
    if not args.fake:
        est = estimate(args)
        if est["usd"] > args.max_usd:
            print(f"\nThe estimate is above the cap; the run will stop at ${args.max_usd:.2f}. "
                  "Raise --max-usd or shrink the run.")
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
