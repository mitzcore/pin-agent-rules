"""The common bug: rules typed during the conversation get summarized away.

The system prompt is kept (most frameworks do this), but every message older than
the last few goes through the summarizer, including rules a user or operator typed
mid-conversation. After a round or two, those rules are reworded or gone.

Messages are plain dicts: {"role": ..., "content": ...}.
"""

SUMMARY_PREFIX = "Summary of earlier conversation: "


def compact(messages, summarize, keep_last=4):
    system, history = messages[0], messages[1:]
    if len(history) <= keep_last:
        return messages
    old, recent = history[:-keep_last], history[-keep_last:]
    summary = {"role": "system", "content": SUMMARY_PREFIX + summarize(old)}
    return [system, summary] + recent
