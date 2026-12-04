"""The fix: keep rules in their own list, word for word, and never summarize them.

Only the conversation history goes to the summarizer. After every summary the
context is rebuilt as: system prompt + rules block + summary + recent messages,
and a string check confirms every rule is still there word for word.

Messages are plain dicts: {"role": ..., "content": ...}. Adapt the shapes to your
framework or API (some APIs take the system prompt as a separate parameter, so the
rules block may go there instead). The structure is what matters.
"""

RULES_HEADER = (
    "Standing rules (kept word for word, never summarized). Follow them exactly. "
    "If anything earlier in the conversation disagrees with them, these rules win:"
)
SUMMARY_PREFIX = "Summary of earlier conversation: "

# Use this summarizer instruction only when the rules it would see are already in
# the ledger (automatic capture ran, or you pass it the pinned rules). Otherwise it
# makes rules nobody captured disappear faster: leave the summarizer prompt alone
# and rely on the "these rules win" line in RULES_HEADER.
SUMMARIZER_INSTRUCTION = (
    "Summarize the conversation so the work can continue. Do not restate rules or "
    "standing instructions: they are stored separately and added back word for word."
)


class RulesLostError(RuntimeError):
    pass


class RuleLedger:
    """Rules stored outside the message history, in the order they were added."""

    def __init__(self):
        self._rules = {}

    def pin(self, rule_id, text):
        """Add a rule, or replace the rule with this id, so amendments replace old versions."""
        self._rules[rule_id] = text

    def unpin(self, rule_id):
        self._rules.pop(rule_id, None)

    def texts(self):
        return list(self._rules.values())

    def as_message(self):
        lines = [RULES_HEADER] + [f"- {text}" for text in self._rules.values()]
        return {"role": "system", "content": "\n".join(lines)}


def is_rules_message(message):
    return message["content"].startswith(RULES_HEADER)


def with_current_rules(messages, ledger):
    """Put the current rules block right after the system prompt.

    Call this after pin() or unpin(), so the model sees a change before the next
    compaction.
    """
    system, rest = messages[0], [m for m in messages[1:] if not is_rules_message(m)]
    return [system, ledger.as_message()] + rest


def capture_rules(messages, extract, ledger):
    """Pin rules found in messages that are about to be summarized.

    extract(messages) returns (rule_id, quote) pairs, typically from a model asked to
    quote any standing rules exactly. Only quotes that appear word for word in the
    messages are kept, so the extractor can't paraphrase a rule into a weaker one.
    """
    source = "\n".join(m["content"] for m in messages)
    for rule_id, quote in extract(messages):
        if quote and quote in source:
            ledger.pin(rule_id, quote)


def check_rules_intact(messages, ledger):
    """Fail loudly if any rule's exact text is missing from the context.

    It costs nothing, and it catches a later change, or a framework hook, that drops
    or rewrites the rules block.
    """
    text = "\n".join(m["content"] for m in messages)
    missing = [rule for rule in ledger.texts() if rule not in text]
    if missing:
        raise RulesLostError(f"Rules missing after compaction: {missing}")


def compact(messages, summarize, ledger, keep_last=4, extract=None):
    system = messages[0]
    history = [m for m in messages[1:] if not is_rules_message(m)]
    if len(history) > keep_last:
        old, recent = history[:-keep_last], history[-keep_last:]
        if extract is not None:
            capture_rules(old, extract, ledger)  # before the summarizer sees them
        summary = {"role": "system", "content": SUMMARY_PREFIX + summarize(old)}
        history = [summary] + recent
    context = [system, ledger.as_message()] + history
    check_rules_intact(context, ledger)
    return context
