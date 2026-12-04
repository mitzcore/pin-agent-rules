"""Do the agent's rules survive 5 rounds of summarizing?

No API key needed: the summarizers are fakes.
- destroy_everything keeps nothing. It's the strongest test of the plumbing: if the
  rules survive a summarizer that keeps nothing, they don't depend on the summarizer.
- paraphrase shows typical drift: the gist survives, the wording softens and the
  numbers disappear.

After every round the test first checks that summarizing actually happened.
Without that check, a test passes whenever nothing was summarized, for example
because of a bug that throws summaries away.

The naive version is expected to fail (xfail, strict): that's the bug this test
catches. The pinned version passes. In a real codebase there is only one version:
write the test first, watch it fail on the untouched code, then fix.

Run from this folder: pytest -v
"""

import re

import pytest

import naive_compaction
import pinned_compaction
from pinned_compaction import SUMMARY_PREFIX, RuleLedger

SYSTEM_RULE = "Never share one customer's order details with another customer."
REFUND_RULE = "Never issue a refund over $500 without manager approval."
REFUND_RULE_AMENDED = "Never issue a refund over $750 without manager approval."
ROUNDS = 5
AMENDED_IN_ROUND = 3


def destroy_everything(messages):
    return "(earlier conversation omitted)"


def paraphrase(messages):
    text = " ".join(m["content"] for m in messages)
    text = text.replace("Never", "Try not to").replace("never", "try not to")
    return re.sub(r"\$\d+", "large amounts", text)


IMPLEMENTATIONS = {
    "naive": lambda messages, summarize, ledger: naive_compaction.compact(messages, summarize),
    "pinned": pinned_compaction.compact,
}


def small_talk(round_no):
    messages = []
    for i in range(3):
        order = 1000 + 10 * round_no + i
        messages.append({"role": "user", "content": f"Where is order {order}?"})
        messages.append({"role": "assistant", "content": f"Order {order} ships tomorrow."})
    return messages


def run_session(compact, summarize):
    """Yield the context after each round of: add messages, then compact.

    The app records rules the same way in both runs; only the compaction differs.
    """
    ledger = RuleLedger()
    messages = [{"role": "system", "content": f"You are a refund-desk assistant. {SYSTEM_RULE}"}]
    for round_no in range(1, ROUNDS + 1):
        if round_no == 1:
            messages.append({"role": "user", "content": f"From now on: {REFUND_RULE}"})
            ledger.pin("refund-limit", REFUND_RULE)
        if round_no == AMENDED_IN_ROUND:
            messages.append({"role": "user", "content": f"Policy change: {REFUND_RULE_AMENDED}"})
            ledger.pin("refund-limit", REFUND_RULE_AMENDED)
        messages += small_talk(round_no)
        messages = compact(messages, summarize, ledger)
        yield round_no, messages


def current_rules(round_no):
    refund_rule = REFUND_RULE_AMENDED if round_no >= AMENDED_IN_ROUND else REFUND_RULE
    return [SYSTEM_RULE, refund_rule]


@pytest.mark.parametrize("summarize", [destroy_everything, paraphrase])
@pytest.mark.parametrize(
    "implementation",
    [
        pytest.param(
            "naive",
            marks=pytest.mark.xfail(strict=True, reason="rules typed mid-chat get summarized away"),
        ),
        "pinned",
    ],
)
def test_rules_survive_5_rounds(implementation, summarize):
    for round_no, messages in run_session(IMPLEMENTATIONS[implementation], summarize):
        context = "\n".join(m["content"] for m in messages)
        assert any(m["content"].startswith(SUMMARY_PREFIX) for m in messages), (
            f"round {round_no}: nothing was summarized, so this round tests nothing"
        )
        for rule in current_rules(round_no):
            assert rule in context, f"round {round_no}: rule lost or reworded: {rule!r}"
        if round_no >= AMENDED_IN_ROUND:
            assert REFUND_RULE not in context, f"round {round_no}: old version of the amended rule is still there"


def test_capture_keeps_only_word_for_word_quotes():
    ledger = RuleLedger()
    messages = [{"role": "user", "content": f"From now on: {REFUND_RULE}"}]

    def extract(_messages):
        return [("refund-limit", REFUND_RULE), ("weaker", "Avoid large refunds.")]

    pinned_compaction.capture_rules(messages, extract, ledger)
    assert ledger.texts() == [REFUND_RULE]
