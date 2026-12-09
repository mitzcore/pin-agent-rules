"""Experiment 2: use agent memory (a wiki) as a map; verify exact facts at the source.

Thesis under test: a wiki is a lossy summary that also goes stale, so exact
commands and thresholds taken from it are wrong more often than ones read from
the original runbook. Using the wiki to *find* the right runbook and then reading
exact facts from the runbook should keep the wiki's navigation benefit without
its exactness cost.

Setup, in order:

1. ``corpus``: a deterministic on-call runbook corpus with near-miss traps
   (``payments-api`` / ``payment-api`` / ``payouts-api``; 850 vs 805 ms; revision 41
   vs 14), so wrong-page and rounded answers fail exact match and can be named.
2. ``wiki``: the model writes a concise wiki from the ORIGINAL runbooks, batch by batch.
3. ``corpus.apply_drift``: a fraction of runbooks change after the wiki is written;
   questions are scored against the current runbooks, so wiki answers go stale on
   exactly the drifted facts.
4. ``questions``: "alert X fired for service Y: what exact command first, and what
   threshold?", gold = current command string + threshold number.
5. ``agent``: four conditions (``wiki_only``, ``search_only``, ``both``,
   ``map_verify``) in a tool loop of at most 10 steps; the answer comes through
   ``submit_answer``. ``both`` vs ``map_verify`` separates having the sources from
   being told to verify in them.
6. ``scoring``: exact normalized command match, numeric threshold equality, and
   ``stale`` / ``near_miss`` flags.
7. ``run``: CLI, bounded concurrency, budget cap, ``--estimate``, summary table.

``fake`` holds scripted stand-ins for both model roles. Fake runs check plumbing
only; their numbers are never results.
"""
