"""Experiment 2 command line: run the conditions, write records, print the summary.

Run from ``bench/``::

    python -m pinbench.exp2_runbooks.run --fake --services 40 --questions-per-service 2 \\
        --drift 0.2 --conditions wiki_only,search_only,both,map_verify \\
        --agent-model claude-opus-5-5 --wiki-model claude-opus-5-5 --samples 1 \\
        --max-usd 20 --out results/exp2/run.jsonl --cache .cache

Add ``--estimate`` to print an approximate token and USD cost per condition
without calling any model.

Outputs, next to ``--out``:

- ``run.jsonl``: one record per (sample, question, condition), appended and tagged
  with ``run_id`` so reruns into the same file stay separable.
- ``run.meta.json``: config, fingerprints, prompt hashes (written by RecordWriter).
- ``run.wiki.json``: the wiki the agent saw, with the writer's raw replies.
- ``run.corpus.json``: original and current corpus, the drift log, and the questions.

Jobs are interleaved by condition (every condition for a question before the next
question), so a run stopped early by the budget cap still has balanced, paired
coverage across conditions.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from pinbench.llm import PRICES, Budget, BudgetExceeded, DiskCache, make_llm
from pinbench.records import RecordWriter
from pinbench.stats import paired_cluster_diff, wilson

from .agent import (
    CONDITIONS,
    DEFAULT_MAX_STEPS,
    AgentOutcome,
    ToolEnv,
    format_source_hits,
    prompt_hash,
    run_agent,
    system_prompt,
    tools_for,
)
from .corpus import Corpus, DriftLog, apply_drift, generate_corpus
from .fake import FAKE_HANDLERS
from .questions import Question, make_questions
from .scoring import score_answer
from .search import BM25Index
from .wiki import (
    DEFAULT_BATCH_SIZE,
    WIKI_SYSTEM,
    Wiki,
    batch_user_message,
    build_wiki,
    wiki_prompt_hash,
)

EXPERIMENT = "exp2_runbooks"
DEFAULT_CONDITIONS = ("wiki_only", "search_only", "both", "map_verify")
PAIRED_CONTRASTS = (
    ("map_verify", "wiki_only", "verify + sources vs memory alone"),
    ("map_verify", "both", "the verify instruction alone"),
    ("both", "wiki_only", "source access alone"),
    ("map_verify", "search_only", "the map, given sources"),
)
ABORT_AFTER_ERRORS = 10  # this many failed questions with no success means something systematic is wrong

FAKE_BANNER = "\n".join([
    "#" * 78,
    "#  FAKE MODEL RUN: PLUMBING CHECK ONLY. THESE NUMBERS ARE NOT RESULTS.".ljust(77) + "#",
    "#  The wiki writer and the agent are scripted heuristics (fake.py); any gap".ljust(77) + "#",
    "#  between conditions below was put there by that script, not measured.".ljust(77) + "#",
    "#" * 78,
])


class AbortRun(RuntimeError):
    pass


@dataclass
class RunConfig:
    fake: bool = False
    services: int = 40
    questions_per_service: int = 2
    drift: float = 0.2
    conditions: tuple[str, ...] = DEFAULT_CONDITIONS
    agent_model: str = "claude-opus-5-5"
    wiki_model: str = "claude-opus-5-5"
    samples: int = 1
    max_usd: float = 20.0
    out: Path = Path("results/exp2/run.jsonl")
    cache: Path = Path(".cache")
    seed: int = 0
    concurrency: int = 8
    max_steps: int = DEFAULT_MAX_STEPS
    wiki_batch_size: int = DEFAULT_BATCH_SIZE
    wiki: Path | None = None
    effort: str | None = None
    estimate: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


def parse_args(argv: list[str] | None = None) -> RunConfig:
    p = argparse.ArgumentParser(
        prog="python -m pinbench.exp2_runbooks.run",
        description="Experiment 2: use agent memory (a wiki) as a map; verify exact facts at the source.",
    )
    p.add_argument("--fake", action="store_true", help="use the deterministic fake model (plumbing check, not results)")
    p.add_argument("--services", type=int, default=40)
    p.add_argument("--questions-per-service", type=int, default=2, choices=(1, 2))
    p.add_argument("--drift", type=float, default=0.2, help="fraction of runbook pages changed after the wiki is built")
    p.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    p.add_argument("--agent-model", default="claude-opus-5-5")
    p.add_argument("--wiki-model", default="claude-opus-5-5")
    p.add_argument("--samples", type=int, default=1, help="repeated samples per question and condition")
    p.add_argument("--max-usd", type=float, default=20.0, help="hard spending cap for this run")
    p.add_argument("--out", type=Path, default=Path("results/exp2/run.jsonl"))
    p.add_argument("--cache", type=Path, default=Path(".cache"))
    p.add_argument("--seed", type=int, default=0, help="corpus, drift and question seed")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="model calls per question")
    p.add_argument("--wiki-batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="runbooks per wiki-writer call")
    p.add_argument("--wiki", type=Path, default=None, help="reuse a saved wiki JSON instead of building one")
    p.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default=None,
                   help="output_config.effort for real runs (default: the model's own default)")
    p.add_argument("--estimate", action="store_true", help="print a cost estimate and exit without calling a model")
    a = p.parse_args(argv)

    conditions = tuple(c.strip() for c in a.conditions.split(",") if c.strip())
    unknown = [c for c in conditions if c not in CONDITIONS]
    if not conditions or unknown:
        p.error(f"unknown condition(s) {unknown}; choose from {', '.join(CONDITIONS)}")
    if len(set(conditions)) != len(conditions):
        p.error("conditions must not repeat")
    if a.services < 1:
        p.error("--services must be >= 1")
    if not 0.0 <= a.drift <= 1.0:
        p.error("--drift must be in [0, 1]")
    for name in ("samples", "concurrency", "max_steps", "wiki_batch_size"):
        if getattr(a, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be >= 1")
    if a.max_usd <= 0:
        p.error("--max-usd must be > 0")
    return RunConfig(
        fake=a.fake, services=a.services, questions_per_service=a.questions_per_service, drift=a.drift,
        conditions=conditions, agent_model=a.agent_model, wiki_model=a.wiki_model, samples=a.samples,
        max_usd=a.max_usd, out=a.out, cache=a.cache, seed=a.seed, concurrency=a.concurrency,
        max_steps=a.max_steps, wiki_batch_size=a.wiki_batch_size, wiki=a.wiki, effort=a.effort,
        estimate=a.estimate,
    )


def build_world(cfg: RunConfig) -> tuple[Corpus, Corpus, DriftLog, list[Question]]:
    original = generate_corpus(cfg.services, cfg.seed)
    current, drift = apply_drift(original, cfg.drift, cfg.seed)
    questions = make_questions(original, current, drift, cfg.questions_per_service, cfg.seed)
    return original, current, drift, questions


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def make_record(
    *,
    run_id: str,
    cfg: RunConfig,
    q: Question,
    condition: str,
    sample: int,
    outcome: AgentOutcome | None,
    exc: BaseException | None,
    wiki: Wiki,
) -> dict:
    o = outcome or AgentOutcome(fake=cfg.fake)
    scores = score_answer(q, o.command, o.threshold) if o.submitted else score_answer(q, None, None)
    gold_wiki_titles = {e.title for e in wiki.entries if e.source_page_id == q.page_id}
    read_gold_source = any(
        tc["name"] == "read_source" and not tc["is_error"]
        and str(tc["input"].get("page_id", "")).strip().strip("`").lower() == q.page_id
        for tc in o.tool_calls
    )
    read_gold_wiki = any(
        tc["name"] == "read_wiki" and not tc["is_error"]
        and (entry := wiki.get(str(tc["input"].get("page", "")))) is not None and entry.title in gold_wiki_titles
        for tc in o.tool_calls
    )
    usage = o.usage
    return {
        "run_id": run_id,
        "experiment": EXPERIMENT,
        "condition": condition,
        "sample": sample,
        "qid": q.qid,
        "page_id": q.page_id,
        "service": q.service,
        "alert": q.alert,
        "drifted": q.drifted,
        "page_drifted": q.page_drifted,
        "gold_command": q.gold_command,
        "gold_threshold": q.gold_threshold,
        "original_command": q.original_command,
        "original_threshold": q.original_threshold,
        "answer_command": o.command,
        "answer_threshold": o.threshold,
        **scores,
        "submitted": o.submitted,
        "refused": o.refused,
        "error": f"{type(exc).__name__}: {exc}"[:500] if exc is not None else o.error,
        "nudged": o.nudged,
        "steps": o.steps,
        "n_tool_calls": len(o.tool_calls),
        "tool_call_counts": dict(Counter(tc["name"] for tc in o.tool_calls)),
        "tool_calls": o.tool_calls,
        "read_gold_source": read_gold_source,
        "read_gold_wiki": read_gold_wiki,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "cache_creation_input_tokens": usage["cache_creation_input_tokens"],
        "cache_read_input_tokens": usage["cache_read_input_tokens"],
        "total_tokens": sum(usage.values()),
        "cost_usd": o.cost_usd,
        "calls_from_cache": o.calls_from_cache,
        "stop_reasons": o.stop_reasons,
        "final_text": o.final_text[:2000],
        "agent_model": cfg.agent_model,
        "wiki_model": cfg.wiki_model,
        "seed": cfg.seed,
        "fake": cfg.fake or o.fake,
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _rate(rows: list[dict], key: str) -> str:
    return f"{sum(bool(r[key]) for r in rows) / len(rows):.3f}" if rows else "  -  "


def summarize(records: list[dict], conditions: tuple[str, ...] | list[str]) -> str:
    """Per-condition table plus paired contrasts. Accuracy = command AND threshold exact."""
    head = (f"{'condition':<12} {'n':>4}  {'acc':>5}  {'95% CI':<14}  {'acc|drift':<14}  {'acc|undrift':<14}  "
            f"{'stale|dr':>8}  {'near-miss':>9}  {'src-read':>8}  {'tok/q':>7}  {'cost $':>8}  {'err':>3}  {'ref':>3}")
    lines = [head, "-" * len(head)]
    for c in conditions:
        rows = [r for r in records if r["condition"] == c]
        if not rows:
            lines.append(f"{c:<12} {0:>4}  (no records)")
            continue
        k = sum(r["correct_both"] for r in rows)
        p, lo, hi = wilson(k, len(rows))
        dr = [r for r in rows if r["drifted"]]
        un = [r for r in rows if not r["drifted"]]
        lines.append(
            f"{c:<12} {len(rows):>4}  {p:>5.3f}  [{lo:.3f}, {hi:.3f}]  "
            f"{_rate(dr, 'correct_both'):>5} n={len(dr):<6}  {_rate(un, 'correct_both'):>5} n={len(un):<6}  "
            f"{_rate(dr, 'stale'):>8}  {_rate(rows, 'near_miss'):>9}  {_rate(rows, 'read_gold_source'):>8}  "
            f"{statistics.mean(r['total_tokens'] for r in rows):>7.0f}  {sum(r['cost_usd'] for r in rows):>8.2f}  "
            f"{sum(r['error'] is not None for r in rows):>3}  {sum(bool(r['refused']) for r in rows):>3}"
        )
    lines += [
        "",
        "acc = command and threshold both exact (Wilson 95% CI, questions treated as independent).",
        "acc|drift, acc|undrift = accuracy on facts changed / unchanged since the wiki was built.",
        "stale|dr = share of drifted questions answered with the pre-drift value; near-miss = answer",
        "matches a near-miss sibling page; src-read = read the gold runbook via read_source.",
    ]
    if any(r["sample"] > 0 for r in records):
        lines.append("Repeated samples of a question are correlated, so the Wilson intervals above are too "
                     "narrow; rely on the paired bootstrap below.")
    lines += [
        "",
        "Paired differences in accuracy (bootstrap 95% CI over runbook pages):",
    ]
    present = {r["condition"] for r in records}
    for a, b, label in PAIRED_CONTRASTS:
        if a not in present or b not in present or a not in conditions or b not in conditions:
            continue
        cells = []
        for subset, keep in (("all", lambda r: True), ("drifted", lambda r: r["drifted"])):
            ra = [(r["page_id"], float(r["correct_both"])) for r in records if r["condition"] == a and keep(r)]
            rb = [(r["page_id"], float(r["correct_both"])) for r in records if r["condition"] == b and keep(r)]
            d, dlo, dhi = paired_cluster_diff(ra, rb)
            cells.append(f"{subset}: " + ("n/a" if math.isnan(d) else f"{d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"))
        lines.append(f"  {a + ' - ' + b:<26} {cells[0]:<28}  {cells[1]:<32}  ({label})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Estimate
# ---------------------------------------------------------------------------

# Assumptions behind --estimate. All are rough; the point is the order of magnitude.
EXPECTED_PATHS = {  # the minimal sensible tool path per condition, one model call per entry
    "wiki_only": ("search_wiki", "read_wiki", "submit_answer"),
    "search_only": ("search_sources", "read_source", "submit_answer"),
    "both": ("search_wiki", "read_wiki", "read_source", "submit_answer"),
    "map_verify": ("search_wiki", "read_wiki", "read_source", "submit_answer"),
}
ASSUMED_OUTPUT_TOKENS_PER_STEP = 400  # tool call plus adaptive thinking (always on for Opus 5.5)
ASSUMED_WIKI_COMPRESSION = 0.30  # wiki entry characters per runbook character
ASSUMED_WIKI_THINKING_TOKENS_PER_BATCH = 1500
TOOL_USE_OVERHEAD_TOKENS = 350  # system prompt the API adds when tools are present (approximate)


def estimate(cfg: RunConfig, original: Corpus, current: Corpus, questions: list[Question]) -> str:
    for model in {cfg.agent_model, cfg.wiki_model}:
        if model not in PRICES:
            raise SystemExit(f"--estimate: no price for {model!r} in pinbench.llm.PRICES")
    a_in, a_out = PRICES[cfg.agent_model]
    w_in, w_out = PRICES[cfg.wiki_model]
    runbook_chars = statistics.mean(len(rb.markdown()) for rb in current.runbooks)
    index = BM25Index([(rb.page_id, rb.markdown()) for rb in current.runbooks])
    search_chars = statistics.mean(
        len(format_source_hits(current, index.search(f"{q.service} {q.alert}", 5), q.service)) for q in questions
    )
    result_chars = {
        "search_wiki": search_chars,
        "read_wiki": runbook_chars * ASSUMED_WIKI_COMPRESSION,
        "search_sources": search_chars,
        "read_source": runbook_chars,
        "submit_answer": 0.0,
    }
    question_chars = statistics.mean(len(q.prompt) for q in questions)
    runs = len(questions) * cfg.samples

    lines = [
        (f"Cost estimate: {cfg.services} services x {cfg.questions_per_service} questions x {cfg.samples} "
         f"sample(s) = {runs} runs per condition. No model was called."),
        "",
        f"{'condition':<12} {'runs':>5} {'steps':>5} {'in tok/q':>9} {'out tok/q':>9} {'total tok':>11} {'USD':>8}",
    ]
    total_usd = total_tok = 0.0
    for c in cfg.conditions:
        cond = CONDITIONS[c]
        fixed = (len(system_prompt(cond, cfg.max_steps)) + len(json.dumps(tools_for(cond))) + question_chars) / 4
        ctx = fixed + TOOL_USE_OVERHEAD_TOKENS
        path = EXPECTED_PATHS[c]
        inp = 0.0
        for tool in path:  # the whole history is resent on every step
            inp += ctx
            ctx += ASSUMED_OUTPUT_TOKENS_PER_STEP + result_chars[tool] / 4
        out = len(path) * ASSUMED_OUTPUT_TOKENS_PER_STEP
        usd = runs * (inp * a_in + out * a_out) / 1e6
        total_usd += usd
        total_tok += runs * (inp + out)
        lines.append(f"{c:<12} {runs:>5} {len(path):>5} {inp:>9,.0f} {out:>9,.0f} {runs * (inp + out):>11,.0f} {usd:>8.2f}")

    groups = [original.runbooks[i:i + cfg.wiki_batch_size] for i in range(0, len(original.runbooks), cfg.wiki_batch_size)]
    w_inp = sum((len(WIKI_SYSTEM) + len(batch_user_message(g))) / 4 for g in groups)
    w_outp = sum(sum(len(rb.markdown()) for rb in g) * ASSUMED_WIKI_COMPRESSION / 4 for g in groups)
    w_outp += ASSUMED_WIKI_THINKING_TOKENS_PER_BATCH * len(groups)
    w_usd = (w_inp * w_in + w_outp * w_out) / 1e6
    total_usd += w_usd
    total_tok += w_inp + w_outp
    lines.append(f"{'wiki build':<12} {len(groups):>5} {'':>5} {w_inp:>9,.0f} {w_outp:>9,.0f} {w_inp + w_outp:>11,.0f} "
                 f"{w_usd:>8.2f}   ({len(groups)} batches, totals not per question)")
    verdict = "within" if total_usd <= cfg.max_usd else "OVER"
    lines += [
        "-" * 66,
        (f"{'TOTAL':<12} {'':>5} {'':>5} {'':>9} {'':>9} {total_tok:>11,.0f} {total_usd:>8.2f}   "
         f"({verdict} --max-usd {cfg.max_usd:.2f})"),
        "",
        (f"Agent model {cfg.agent_model} at ${a_in:.2f}/${a_out:.2f} per MTok in/out; "
         f"wiki model {cfg.wiki_model} at ${w_in:.2f}/${w_out:.2f}."),
        ("Assumptions: tokens = characters/4; steps = the minimal tool path per condition; "
         f"{ASSUMED_OUTPUT_TOKENS_PER_STEP} output tokens per step"),
        (f"(tool call plus thinking); wiki entries {ASSUMED_WIKI_COMPRESSION:.0%} of runbook length; "
         f"{TOOL_USE_OVERHEAD_TOKENS} tokens of tool-use overhead per call;"),
        "no prompt caching (pinbench.llm sends no cache_control); cache hits from earlier runs cost nothing.",
        "Real agents may take more steps or think longer: treat this as a lower-middle estimate.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _first(exc: BaseException) -> BaseException:
    """The first leaf exception of a (possibly nested) exception group."""
    while getattr(exc, "exceptions", None):
        exc = exc.exceptions[0]
    return exc


async def run_experiment(cfg: RunConfig) -> int:
    """Run everything; return a process exit code (0 ok, 1 setup error, 2 budget stop, 3 aborted)."""
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    original, current, drift, questions = build_world(cfg)
    print(f"Corpus: {len(original.runbooks)} runbooks (seed {cfg.seed}); drifted {len(drift.drifted_pages)} pages "
          f"({len(drift.changes)} facts) after the wiki snapshot; {len(questions)} questions "
          f"({sum(q.drifted for q in questions)} on drifted facts).")

    if cfg.fake:
        print(FAKE_BANNER)
    budget = Budget(max_usd=cfg.max_usd)
    cache = DiskCache(cfg.cache)
    llm_kw = {"concurrency": cfg.concurrency, **({"effort": cfg.effort} if cfg.effort else {})}
    try:
        wiki_llm = make_llm(cfg.wiki_model, fake=cfg.fake, budget=budget, cache=cache, handlers=FAKE_HANDLERS, **llm_kw)
        agent_llm = make_llm(cfg.agent_model, fake=cfg.fake, budget=budget, cache=cache, handlers=FAKE_HANDLERS, **llm_kw)
        if not cfg.fake:  # free credential and model check before anything is spent
            await wiki_llm.preflight()
            if cfg.agent_model != cfg.wiki_model:
                await agent_llm.preflight()
    except RuntimeError as e:  # e.g. no credentials
        print(f"error: {e}", file=sys.stderr)
        return 1

    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    corpus_path = cfg.out.with_suffix(".corpus.json")
    corpus_path.write_text(json.dumps({
        "original": original.to_dict(),
        "current": current.to_dict(),
        "drift": drift.to_dict(),
        "questions": [q.to_dict() for q in questions],
    }, indent=1, ensure_ascii=False))

    # --- Wiki: from the ORIGINAL corpus, before drift is visible to anyone.
    wiki_path = cfg.out.with_suffix(".wiki.json")
    if cfg.wiki is not None:
        wiki = Wiki.load(cfg.wiki)
        if wiki.meta.get("corpus_fingerprint") != original.fingerprint():
            print(f"error: {cfg.wiki} was built from a different corpus (seed/services differ)", file=sys.stderr)
            return 1
        if bool(wiki.meta.get("fake")) != cfg.fake:
            print(f"error: {cfg.wiki} fake={wiki.meta.get('fake')} does not match this run", file=sys.stderr)
            return 1
        print(f"Wiki: reusing {cfg.wiki} ({len(wiki.entries)} entries).")
    else:
        n_batches = math.ceil(len(original.runbooks) / cfg.wiki_batch_size)
        print(f"Wiki: building from the original runbooks with {cfg.wiki_model} ({n_batches} batches)...")
        stop: BaseException | None = None
        try:
            wiki = await build_wiki(wiki_llm, original, batch_size=cfg.wiki_batch_size,
                                    concurrency=cfg.concurrency, price_model=cfg.wiki_model)
        except* BudgetExceeded as eg:
            stop = _first(eg)
        if stop is not None:
            print(f"\nSTOPPED: budget cap reached while building the wiki ({stop}). No agent runs were made.")
            return 2
    wiki.save(wiki_path)
    missing = wiki.missing_pages(original)
    fid = wiki.meta.get("fidelity") or {}
    print(f"Wiki: {len(wiki.entries)} entries saved to {wiki_path}; {len(missing)} pages without an entry; "
          f"exact commands present {fid.get('exact_command_present', float('nan')):.0%}, "
          f"exact thresholds present {fid.get('exact_threshold_present', float('nan')):.0%}.")

    # --- Agent runs.
    env = ToolEnv(wiki, current)
    jobs = [(s, q, c) for s in range(cfg.samples) for q in questions for c in cfg.conditions]
    if cfg.out.exists() and cfg.out.stat().st_size > 0:
        print(f"Note: appending to existing {cfg.out}; this run's records carry run_id={run_id}.")
    meta = {
        "experiment": EXPERIMENT,
        "run_id": run_id,
        "fake": cfg.fake,
        "config": cfg.to_dict(),
        "corpus_fingerprint": original.fingerprint(),
        "current_fingerprint": current.fingerprint(),
        "drift": {"fraction": cfg.drift, "pages": drift.drifted_pages, "n_fact_changes": len(drift.changes)},
        "n_questions": len(questions),
        "n_jobs": len(jobs),
        "agent_prompt_hash": prompt_hash(cfg.max_steps),
        "wiki_prompt_hash": wiki_prompt_hash(),
        "wiki_path": str(wiki_path),
        "wiki_fidelity": fid,
        "corpus_path": str(corpus_path),
    }
    writer = RecordWriter(cfg.out, meta)
    records: list[dict] = []
    state = {"done": 0, "errors": 0, "ok": 0}
    progress_every = max(1, len(jobs) // 10)
    sem = asyncio.Semaphore(cfg.concurrency)
    print(f"Agent: {len(jobs)} runs ({len(cfg.conditions)} conditions x {len(questions)} questions x "
          f"{cfg.samples} sample(s)) with {cfg.agent_model}, up to {cfg.max_steps} steps each...")

    async def work(sample: int, q: Question, condition: str) -> None:
        outcome: AgentOutcome | None = None
        exc: Exception | None = None
        async with sem:
            try:
                outcome = await run_agent(agent_llm, q, CONDITIONS[condition], env, sample=sample,
                                          price_model=cfg.agent_model, max_steps=cfg.max_steps)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001 -- any API/transport failure is recorded against its question
                exc = e
        rec = make_record(run_id=run_id, cfg=cfg, q=q, condition=condition, sample=sample,
                          outcome=outcome, exc=exc, wiki=wiki)
        writer.write(rec)
        records.append(rec)
        state["done"] += 1
        state["errors" if exc else "ok"] += 1
        if exc and state["errors"] >= ABORT_AFTER_ERRORS and state["ok"] == 0:
            raise AbortRun(f"{state['errors']} runs failed and none succeeded; last error: {rec['error']}")
        if state["done"] % progress_every == 0 or state["done"] == len(jobs):
            print(f"  {state['done']}/{len(jobs)} done (${budget.spent_usd:.2f} spent this run)")

    stopped: BaseException | None = None
    try:
        async with asyncio.TaskGroup() as tg:
            for job in jobs:
                tg.create_task(work(*job))
    except* (BudgetExceeded, AbortRun) as eg:
        stopped = _first(eg)
    finally:
        writer.close()

    print()
    if cfg.fake:
        print(FAKE_BANNER)
    if isinstance(stopped, BudgetExceeded):
        print(f"STOPPED: budget cap reached ({stopped}). {len(records)}/{len(jobs)} runs completed; "
              "unfinished runs were cancelled and not recorded. Summary below is PARTIAL.")
    elif isinstance(stopped, AbortRun):
        print(f"ABORTED: {stopped}")
    title = "Summary (FAKE MODEL: plumbing check, not results)" if cfg.fake else "Summary"
    print(f"\n{title}  run_id={run_id}  agent={cfg.agent_model}  wiki={cfg.wiki_model}")
    print(summarize(records, cfg.conditions))
    wiki_cost = wiki.meta.get("cost_usd", 0.0) if cfg.wiki is None else 0.0
    if cfg.fake:
        print(f"\nCosts above price the FAKE model's made-up token counts at {cfg.agent_model} list prices "
              "(accounting check only). Nothing was charged.")
    else:
        print(f"\nWiki build cost ${wiki_cost:.2f}; agent cost ${sum(r['cost_usd'] for r in records):.2f} "
              f"(list price of all tokens, cache hits included). Actually charged this run: "
              f"${budget.spent_usd:.2f} of the ${cfg.max_usd:.2f} cap.")
    print(f"Records: {cfg.out} (run_id={run_id}); wiki: {wiki_path}; corpus: {corpus_path}")
    if cfg.fake:
        print(FAKE_BANNER)
    if isinstance(stopped, BudgetExceeded):
        return 2
    if isinstance(stopped, AbortRun):
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    if cfg.estimate:
        original, current, _, questions = build_world(cfg)
        if cfg.fake:
            print("(--fake ignored: the estimate is for a real run.)")
        print(estimate(cfg, original, current, questions))
        return 0
    return asyncio.run(run_experiment(cfg))


if __name__ == "__main__":
    sys.exit(main())
