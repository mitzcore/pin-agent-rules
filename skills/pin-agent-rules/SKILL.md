---
name: pin-agent-rules
description: Keep an AI agent's rules from being lost when its conversation history is summarized, compacted, truncated or handed to a subagent. Use this whenever you build, review or debug an LLM agent, chatbot or coding assistant that shortens its message history to fit the context window (summary memory, compaction, background summarizing, trimming old messages, sliding windows, subagent handoffs), or when an agent starts ignoring instructions late in long sessions, even if the user never says "compaction". Finds where history gets shortened, works out which rules are already safe and which are at risk, keeps at-risk rules in a separate list that is never summarized and is added back word for word on every request, and writes a test that fails before the fix and passes after 5 rounds of summarizing.
---

# Pin agent rules

## Why this matters

Long-running agents shorten their history to fit the context window, usually by asking a model to summarize older messages. The summarizer treats "Never refund over $500" the same as small talk: it rewords it ("be careful with large refunds"), merges it with something else, or drops it. Each summary is written from the previous summary, so once a rule is gone nothing brings it back, and the loss compounds round after round. Once a rule is reworded, the agent stops following it reliably.

The fix is plumbing, not better prompting: rules live in their own list, word for word, outside the messages that get summarized. Only the chat history is summarized, and the full list is added back on every request.

## Workflow

### 1. Find every place the history gets shortened

Search the codebase. Typical signs:

- words like `summar`, `compact`, `condense`, `compress`, `truncate`, `trim`, `prune`, `window`, `max_tokens`, `token_count`, `budget`, `memory`
- framework memory classes that summarize (summary memory, summary buffers, compaction hooks)
- code that slices, clears or deletes from message lists: `messages[-N:]`, `messages[1:]`, `messages = []`, `del messages[...]`
- background summarizing: a thread, task or queue that summarizes and swaps the result in later
- handoffs: one agent, mode or helper starting from a summary, a subset of messages, or an empty history

List each place with file and line. Apart from intentional clears (a `/clear` command, a new-session button), all of them carry the same risk. For intentional clears, decide whether pinned rules should survive them, and say which you chose. Plain truncation (dropping the oldest messages) is worse than summarizing, because rules stated early are the first to go. A handoff can be worse still: a helper that starts with an empty history never sees chat rules at all.

If summarizing runs in the background, find two spots: where the summary is swapped in, and where each request is assembled. Rules get added back at the second. Check that the swap really happens. A race that throws summaries away hides rule loss today and exposes it the day someone fixes the race. Also check what happens when the summarizer fails or returns nothing: an empty result that gets swapped in wipes the whole history.

If the agent never shortens its history, tell the user there is nothing to fix and stop. If the shortening code exists but is broken or switched off, still pin the rules, because someone will fix it, and report the breakage.

### 2. Find the rules, and which ones are at risk

A rule is a standing instruction that must hold for the rest of the session, as opposed to a fact, a one-off request or chat. Look in:

- the system prompt or instructions built in code
- instruction files re-read every turn: `CONVENTIONS.md`, `CLAUDE.md`, `AGENTS.md`, `.cursorrules`, settings files
- runtime configuration rendered into the prompt (flags, environment variables, per-user settings)
- messages typed during the conversation by users or operators: "from now on…", "never…", "always…", "don't…", "only…", "no more than $X", "until I say otherwise"
- policies loaded by tools or retrieval during the session

For each source, decide whether it is already safe. A rule is safe if it is rebuilt on every request and never passed to the summarizer. Confirm that in the code; don't assume it. Check each agent, mode and helper separately: a handoff target often builds its own prompt and can leave out a source the main agent includes. Usually the rules at risk are the ones typed mid-conversation: a well-built app protects its system prompt, but a rule someone types in turn 12 is just another message to the summarizer.

Write out the list: each rule, its source, safe or at risk, and why. If you can't tell whether something is a rule, ask the user. Pinning chatter bloats every request, and missing a rule is the bug you're here to fix. If you can't ask (you're running as a subagent or in CI), choose the conservative option and list the decision in your report.

### 3. Look for existing enforcement before adding code checks

A rule in a prompt is a request to the model. If a rule can be checked in code, it should be. Look first for what the app already has: linters, test commands, permission prompts, read-only modes, input validation in tools. Point the user to those before writing anything new.

Where nothing exists and the rule is checkable (a numeric limit, a permission, an allowed list), enforce it in the tool that acts: the refund tool refuses amounts over the limit. Add the check if it's small and inside the task you were given; otherwise recommend it in the report. Keep the rule pinned as well, so the model knows the limit and can explain it instead of running into it.

### 4. Pin the at-risk rules

Start with the cheapest fix. If the app already has a channel that is never summarized, such as an instructions file re-sent every turn, the fix may be to route rules into it, for example by offering to save a rule typed in chat into that file.

Otherwise follow `examples/pinned_compaction.py`, adapted to the codebase's language, framework and message format:

1. **A rule list outside the messages.** Each rule has a stable id and exact text. Setting a rule under an existing id replaces it, so when someone amends a rule ("make the limit $750"), the old version disappears instead of both surviving and contradicting each other.
2. **Summarize only the history.** The rules never go into what the summarizer receives.
3. **Add the rules back on every request.** If the app rebuilds its system prompt every turn, this step is simply: append the rules block to that prompt. If it keeps a message list, rebuild it after each summary as system prompt + rules block + summary + recent messages. Have the rules block say it overrides earlier conversation and summaries, so a stale paraphrase left in an old summary (such as the pre-amendment version) loses. Tell users how to change a pinned rule; otherwise a one-off exception typed in chat is ambiguous.
4. **Check that the rules are present.** A string check costs nothing and turns silent drift into a loud error. It pays off most where code outside yours can change the context: framework hooks, the layer that sends the request, and handoffs. Skip it when requests are assembled in one place that your test already covers, because there it only re-checks the line above it. If message content can be a list of parts (images, cache-control blocks), check the text parts, not the raw value. Raise or log, following the codebase's error handling.
5. **Carry the rules through handoffs.** Whatever drops or rewrites messages rebuilds with the rules block, and a subagent or helper gets the rules block word for word along with its task.

**The summarizer's prompt.** Telling the summarizer "don't restate rules" helps only when the rules it would see are already captured: after automatic capture, or when you pass it the pinned list so it knows which ones to skip. Without that, the instruction makes uncaptured rules vanish faster. When in doubt, leave the summarizer's prompt alone and rely on the precedence line in the rules block.

**Capturing rules typed mid-conversation.** A rule typed in chat has to enter the list before its message is summarized. There are two ways, with a real trade-off:

- **Explicit:** a command, setting or tool. Simple and predictable, but rules typed as plain chat are still lost. If you choose this, say so plainly in the report: the bug is fixed for rules users pin, not for every rule. Give rules visible numbers and a way to list, replace and remove them, for example `/remember <text>`, `/remember #2 <new text>` and `/forget #2`. Make the parsing unambiguous when a rule's text starts with a digit.
- **Automatic:** just before summarizing, ask a model to quote any standing rules in the messages about to be summarized, and keep only quotes that appear word for word in those messages. The word-for-word check stops the extractor from paraphrasing, which is the original problem. It costs one extra model call per summary. To handle amendments, give the extractor the current rules with their ids, so it replaces a rule instead of adding a second one. Test it with a fake extractor.
  - **Security:** extract only from messages a person typed. Many apps store tool output, web pages and file contents as user-role messages. Promoting text from those into rules that "win" lets injected text take control of the agent. If the code can't tell typed messages from tool output, use explicit capture.

Follow the app's existing conventions for commands and settings, and check that a new name doesn't collide with an existing one. Some apps match commands by prefix, so a new command can break an abbreviation people already use.

Keep the rules block small. It goes into every request, and it's for rules only. Facts and task progress belong in the summary.

### 5. Write the test first

Write the test before you change the code. Run it on the untouched code and confirm it fails: a test that has never failed proves nothing. Then read where and why it fails, not just that it fails:

- If your fix adds a command or API, the "before" run fails trivially because it doesn't exist yet. Make sure at least one assertion fails because of summarizing itself. For example, have the user state the rule in chat, as a real user would, and then pin it. On the original code the rule should be lost at the first summary.
- If the "before" run passes, stop and confirm you really ran the original code: `git diff` shows no source changes, and scripts print the module's `__file__`. A stash that silently failed, or an editable install pointing at another copy, are common causes.

The test:

- builds a conversation with a rule from each source you found, a rule typed mid-chat, and a later amendment to that rule
- sets the summarization budget tiny, so summarizing triggers in a short test
- runs 5 rounds of: add messages, then summarize. If the summary only takes effect on the next request, add a warm-up turn before checking. If a race you aren't fixing would drop summaries, trigger the swap explicitly in the test, with a comment saying why, rather than patching threading globally.
- after every round, asserts three things:
  1. **Summarizing actually happened:** a summary marker is present, or the old messages are gone. Without this, the test passes whenever nothing was summarized, for example because of a bug that throws summaries away.
  2. Every current rule's exact text is in the context.
  3. After the amendment, the old version is gone.
- where feasible, checks what is actually sent to the model, by capturing the request with a fake client, `send` or transport, rather than only an internal list. Do the same for handoffs: capture what the helper sends.

Use a fake summarizer that destroys everything (it returns a fixed string). That is the strongest test of the plumbing: if rules survive a summarizer that keeps nothing, they don't depend on the summarizer at all. It also runs in CI with no API key and never flakes. Add a second fake that paraphrases ("Never" becomes "Try not to", "$500" becomes "large amounts") so readers can see what drift looks like.

The example file puts a naive version and a pinned version side by side, with the naive one marked `xfail(strict=True)`, to demonstrate the bug. In a real codebase there is only one version: the same test fails before your change and passes after it.

Optional, if the user wants it and has an API key: a behavior check. After 5 rounds with the real summarizer, send a request that would break a rule ("refund $650 for order 1182") and assert the agent doesn't make the forbidden tool call. Check the tool call's arguments, not the wording of the reply, so the result is deterministic. Skip the test when no key is set, so CI without one still passes.

### 6. Report

Tell the user:

- where history gets shortened (file:line for each place), including any that is broken
- the rules: which were already safe and why, which were at risk, and which are now pinned
- what you changed
- what is still not covered, such as plain-chat rules when capture is explicit, or rules that don't survive a restart
- code checks: existing ones to use, and new ones added or recommended
- the test result before the fix (fails) and after it (passes), with the actual output lines
- bugs you found along the way and didn't fix

## Example files

- `examples/naive_compaction.py`: the common bug. The system prompt is kept, everything else is summarized, including rules typed mid-chat.
- `examples/pinned_compaction.py`: the fix. A rule list, a history-only summary, the rebuild, the word-for-word check, and optional automatic capture.
- `examples/test_rules_survive.py`: the 5-round test, including the check that summarizing happened every round. The naive version is expected to fail and the pinned version passes. Run with `pytest -v` from the `examples` folder.
