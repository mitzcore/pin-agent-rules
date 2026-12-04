# pin-agent-rules

An agent skill that keeps an AI agent's rules from being lost when the agent summarizes its conversation.

## The problem

Long-running agents run out of context space, so they summarize older messages to make room. The summarizer treats a strict rule like "Never refund over $500" the same as small talk. It rewords the rule, softens it or drops it. Each summary is built from the last one, so the loss compounds, and an agent stops reliably following a rule once it has been reworded.

## The fix

Store the rules separately, word for word, and never summarize them. Summarize only the chat history, then add the rules back after every summary. Test that the rules are still there after several rounds.

## What the skill does

Point a coding agent at your agent's code. The skill has it:

1. Find every place the history gets shortened (summaries, truncation, subagent handoffs)
2. Find the rules, including ones typed mid-conversation, which are the ones that usually get lost
3. Move them into a separate list that is added back word for word after every summary
4. Suggest code checks for rules that can be enforced in the tool itself, like refund limits
5. Write a test showing the rules survive 5 rounds of summarizing, failing before the fix and passing after it

## Install

Copy `skills/pin-agent-rules` into `~/.claude/skills/` (all your projects) or `.claude/skills/` (one project). Then ask something like:

> Check whether my agent loses its rules when it summarizes its history, and fix it.

## See it fail, then pass

No API key needed:

```bash
cd skills/pin-agent-rules/examples
pip install pytest
pytest -v
```

```
test_rules_survive_5_rounds[naive-destroy_everything]   XFAIL
test_rules_survive_5_rounds[naive-paraphrase]           XFAIL
test_rules_survive_5_rounds[pinned-destroy_everything]  PASSED
test_rules_survive_5_rounds[pinned-paraphrase]          PASSED
test_capture_keeps_only_word_for_word_quotes            PASSED
```

The naive version loses the refund rule in round 1. The pinned version keeps every rule through all 5 rounds, including after the rule is amended. Run `pytest --runxfail -k naive` to see the failures.

| File | What it shows |
|---|---|
| `naive_compaction.py` | The common bug: the system prompt is kept, but rules typed mid-chat get summarized away |
| `pinned_compaction.py` | The fix, in under 100 lines of plain Python, comments included |
| `test_rules_survive.py` | The 5-round test, using fake summarizers so it runs anywhere |

## Background

Recent research measures this effect and proposes the same kind of fix:

- [Governance Decay: How Context Compaction Silently Erases Safety Constraints in Long-Horizon LLM Agents](https://arxiv.org/html/2606.22528v2)
- [What Compression Preserves: Instruction Survival in Long-Horizon LLM Agents](https://neurips.cc/virtual/2026/176246)
