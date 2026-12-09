"""Deterministic scoring: exact command match, numeric threshold equality, and error types.

Normalization is deliberately thin. Commands are compared after collapsing
whitespace, removing backticks and quote characters (straight and curly), and
dropping a leading ``$ `` shell prompt; nothing else. Equivalent-but-different
commands (reordered flags, ``--namespace`` for ``-n``) count as wrong: the thesis is
about exact facts, and an on-call engineer pasting the command is the use case.

Two error types are flagged on top of correctness, each per component and combined:

- ``stale``: the answer equals the pre-drift value of a fact that has since changed.
  This is the signature of reading a wiki built before the change.
- ``near_miss``: the answer equals the same alert's value on a near-miss sibling
  page (``payment-api`` for ``payments-api``). This is the signature of opening the
  wrong page.

The corpus guarantees the two sets are disjoint from each other and from the gold
value, so a wrong answer can be stale, near-miss, or neither, but never both.
"""

from __future__ import annotations

import math

from .questions import Question

SCORE_FIELDS = (
    "answered",
    "correct_command",
    "correct_threshold",
    "correct_both",
    "stale",
    "stale_command",
    "stale_threshold",
    "near_miss",
    "near_miss_command",
    "near_miss_threshold",
)

_STRIP = str.maketrans("", "", "`'\"‘’“”")


def normalize_command(cmd: str | None) -> str:
    if not cmd:
        return ""
    s = " ".join(cmd.translate(_STRIP).split())
    if s.startswith("$ "):
        s = s[2:].lstrip()
    return s


def thresholds_equal(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return False
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)


def score_answer(q: Question, command: str | None, threshold: float | None) -> dict:
    """Score one submitted answer. ``None`` means the agent submitted nothing."""
    answered = command is not None or threshold is not None
    cmd = normalize_command(command)
    correct_command = bool(cmd) and cmd == normalize_command(q.gold_command)
    correct_threshold = thresholds_equal(threshold, q.gold_threshold)

    stale_command = (not correct_command and bool(cmd)
                     and normalize_command(q.original_command) != normalize_command(q.gold_command)
                     and cmd == normalize_command(q.original_command))
    stale_threshold = (not correct_threshold
                       and not thresholds_equal(q.original_threshold, q.gold_threshold)
                       and thresholds_equal(threshold, q.original_threshold))
    near_miss_command = (not correct_command and bool(cmd)
                         and cmd in {normalize_command(c) for c in q.sibling_commands})
    near_miss_threshold = (not correct_threshold
                           and any(thresholds_equal(threshold, t) for t in q.sibling_thresholds))
    return {
        "answered": answered,
        "correct_command": correct_command,
        "correct_threshold": correct_threshold,
        "correct_both": correct_command and correct_threshold,
        "stale": stale_command or stale_threshold,
        "stale_command": stale_command,
        "stale_threshold": stale_threshold,
        "near_miss": near_miss_command or near_miss_threshold,
        "near_miss_command": near_miss_command,
        "near_miss_threshold": near_miss_threshold,
    }
