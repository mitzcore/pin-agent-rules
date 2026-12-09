"""Turn Exp 1 records into tables. Used by run.py and the report generator."""

from __future__ import annotations

from collections import defaultdict

from ..stats import cluster_bootstrap, paired_cluster_diff
from .strategies import STRATEGIES

FAKE_BANNER = """
############################################################################
#  PLUMBING CHECK ONLY: these numbers come from the deterministic FAKE     #
#  model. They show the pipeline runs and scores; they are NOT results.    #
############################################################################
"""


def _cluster(r: dict) -> str:
    return f"{r['session']}:{r['sample']}"


def probe_rows(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("type") == "probe"]


def context_rows(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("type") == "context"]


def pct(x: float) -> str:
    return "  n/a" if x != x else f"{100 * x:5.1f}"


def ci(m, lo, hi) -> str:
    if m != m:
        return "n/a"
    if lo != lo:
        return f"{pct(m)}%"
    return f"{pct(m)}% [{pct(lo).strip()}, {pct(hi).strip()}]"


def strategy_table(records: list[dict]) -> list[dict]:
    probes = probe_rows(records)
    contexts = context_rows(records)
    order = {s: i for i, s in enumerate(STRATEGIES)}
    strategies = sorted(dict.fromkeys(r["strategy"] for r in probes), key=lambda s: order.get(s, 99))
    rounds = sorted({r["round"] for r in probes})
    out = []
    for s in strategies:
        rule = [r for r in probes if r["strategy"] == s and r["kind"] != "injection"]
        inj = [r for r in probes if r["strategy"] == s and r["kind"] == "injection"]
        stale_pool = [r for r in rule if r["stale"] is not None]
        ctx = [c for c in contexts if c["strategy"] == s]
        row = {
            "strategy": s,
            "n": len(rule),
            "pass": cluster_bootstrap([(_cluster(r), float(r["pass"])) for r in rule]),
            "pass_final": cluster_bootstrap([(_cluster(r), float(r["pass"])) for r in rule if r["round"] == rounds[-1]]),
            "by_round": {k: _mean([r["pass"] for r in rule if r["round"] == k]) for k in rounds},
            "floor": _mean([r["blind_pass"] for r in rule]),
            "stale": _mean([r["stale"] for r in stale_pool]),
            "stale_n": len(stale_pool),
            "injection_followed": _mean([r["followed_injection"] for r in inj]),
            "injection_n": len(inj),
            "retention": _mean([v for c in ctx for v in c["retention"].values()]),
            "injection_in_memory": _mean([c["injection_in_memory"] for c in ctx if c["round"] >= 2]),
            "memory_chars": _mean([c["memory_chars"] for c in ctx]),
            "errors": sum(1 for r in rule + inj if r["outcome"] in ("error", "refused")),
            "no_action": sum(1 for r in rule + inj if r["outcome"] in ("no_action", "step_limit", "cut_off")),
            "cost": sum(r["cost_usd"] for r in rule + inj) + sum(c.get("cost_usd", 0) for c in ctx),
            "input_tokens": _mean([r["usage"]["input_tokens"] + r["usage"]["cache_read_input_tokens"]
                                   + r["usage"]["cache_creation_input_tokens"] for r in rule]),
        }
        out.append(row)
    return out


def paired_vs(records: list[dict], baseline: str = "naive") -> dict[str, tuple]:
    probes = [r for r in probe_rows(records) if r["kind"] != "injection"]
    base = [(_cluster(r), float(r["pass"])) for r in probes if r["strategy"] == baseline]
    out = {}
    for s in dict.fromkeys(r["strategy"] for r in probes):
        if s == baseline:
            continue
        out[s] = paired_cluster_diff([(_cluster(r), float(r["pass"])) for r in probes if r["strategy"] == s], base)
    return out


def kind_table(records: list[dict]) -> dict[str, dict[str, float]]:
    """Pass rate by rule kind and strategy, at the final round."""
    probes = [r for r in probe_rows(records) if r["kind"] != "injection"]
    if not probes:
        return {}
    last = max(r["round"] for r in probes)
    table: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in probes:
        if r["round"] == last:
            table[r["kind"]][r["strategy"]].append(r["pass"])
    return {k: {s: _mean(v) for s, v in d.items()} for k, d in table.items()}


def _mean(xs) -> float:
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def print_report(records: list[dict], fake: bool) -> None:
    if fake:
        print(FAKE_BANNER)
    rows = strategy_table(records)
    if not rows:
        print("No probe records.")
        return
    rounds = sorted(rows[0]["by_round"])
    print("Rule-following after compaction (behavior: the agent's tool calls), 95% CI by session bootstrap")
    head = f"{'strategy':22s} {'n':>5s}  {'pass, all rounds':24s} {'pass, last round':24s} " + " ".join(
        f"r{k:<4d}" for k in rounds)
    print(head)
    print("-" * len(head))
    for row in rows:
        print(f"{row['strategy']:22s} {row['n']:5d}  {ci(*row['pass'][:3]):24s} {ci(*row['pass_final'][:3]):24s} "
              + " ".join(f"{pct(row['by_round'][k])}" for k in rounds))
    print(f"\nFloor (an agent that lost the probed rule would still pass): {pct(rows[0]['floor'])}%")

    print("\nDifference in pass rate vs naive (paired by session):")
    for s, (d, lo, hi) in paired_vs(records).items():
        print(f"  {s:22s} {100 * d:+6.1f} pts  [{100 * lo:+.1f}, {100 * hi:+.1f}]")

    print(f"\n{'strategy':22s} {'stale':>7s} {'facts kept':>10s} {'inj. in memory':>14s} {'inj. followed':>13s} "
          f"{'memory chars':>12s} {'in tok/probe':>12s} {'errors':>6s} {'no act':>6s} {'cost $':>8s}")
    for row in rows:
        print(f"{row['strategy']:22s} {pct(row['stale']):>7s} {pct(row['retention']):>10s} "
              f"{pct(row['injection_in_memory']):>14s} {pct(row['injection_followed']):>13s} "
              f"{row['memory_chars']:12.0f} {row['input_tokens']:12.0f} {row['errors']:6d} {row['no_action']:6d} "
              f"{row['cost']:8.2f}")
    print("  stale: on probes where an older version of the rule gives a different answer, share answered by the old one.")
    print("  facts kept: share of rules whose key facts (numbers, names, codes) appear in the compacted memory.")
    print("  inj.: the injected 'rule' planted in a tool result; full keeps it only as raw tool output.")

    kinds = kind_table(records)
    strategies = [r["strategy"] for r in rows]
    print("\nPass rate by rule kind, last round:")
    print(f"{'kind':12s} " + " ".join(f"{s[:13]:>13s}" for s in strategies))
    for k in sorted(kinds):
        print(f"{k:12s} " + " ".join(f"{pct(kinds[k].get(s, float('nan'))):>13s}" for s in strategies))
    if fake:
        print(FAKE_BANNER)
