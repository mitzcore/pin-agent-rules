"""The agent-memory wiki: written by the model from the ORIGINAL (pre-drift) runbooks.

Why a model-written wiki
------------------------
The thesis is about what happens to exact facts when they pass through a summary,
so the summary has to be a real one. The wiki writer gets a natural instruction
("write a concise internal wiki entry per service, and link each entry to its source
page id") and is told neither to copy commands verbatim nor to leave them out.
Whatever it keeps, rounds, paraphrases or drops is the effect being measured. The
only constraints are on format (a ``## <service>`` heading and a ``Source:`` line) so
entries can be split and linked back to their page deterministically.

The wiki is built once per run from the original corpus, in batches of a few
runbooks per call (batching is how such wikis are written in practice, and it lets
the writer see near-miss siblings side by side only when they happen to share a
batch). It is saved as JSON next to the results so it can be inspected and reused;
with the real model the disk cache makes a rebuild free anyway.

``read_wiki`` resolves titles exactly (case and surrounding backticks aside), never
fuzzily: fuzzy lookup would silently turn ``payment-api`` into ``payments-api`` and
hide the near-miss failure the corpus is built to expose.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pinbench.llm import usage_cost

from .corpus import Corpus, Runbook
from .scoring import normalize_command, thresholds_equal
from .search import BM25Index, best_snippet

WIKI_SYSTEM = "You maintain the internal engineering wiki for an on-call organization."
WIKI_INSTRUCTION = (
    "Below are {n} runbook pages from the on-call runbook repository.\n\n"
    "Write a concise internal wiki entry per service, for engineers who need to get oriented quickly, "
    "and link each entry to its source page id.\n\n"
    "Start each entry with a level-2 heading that is just the service name (for example `## {example}`), "
    "and include a line `Source: <page id>`."
)
DEFAULT_BATCH_SIZE = 5

_PAGE_ID = re.compile(r"\brb-\d+\b")


def wiki_prompt_hash() -> str:
    return hashlib.sha256((WIKI_SYSTEM + "\n" + WIKI_INSTRUCTION).encode()).hexdigest()[:12]


def batch_user_message(pages: list[Runbook]) -> str:
    head = WIKI_INSTRUCTION.format(n=len(pages), example=pages[0].service)
    body = "\n\n".join(f'<runbook page_id="{p.page_id}">\n{p.markdown()}\n</runbook>' for p in pages)
    return f"{head}\n\n{body}"


@dataclass
class WikiEntry:
    title: str
    source_page_id: str | None
    service: str | None
    markdown: str
    batch: int


def _clean_title(raw: str) -> str:
    return raw.strip().strip("*_`").strip().rstrip(":").strip("`").strip()


def _title_key(title: str) -> str:
    return " ".join(title.replace("`", "").split()).lower()


def parse_batch(text: str, pages: list[Runbook], batch: int) -> list[WikiEntry]:
    """Split one wiki-writer reply into entries and link each to a page of its batch.

    The link comes from the first batch page id mentioned in the entry; failing that,
    from a heading that is exactly a batch service name. Unlinked entries are kept
    (they are part of the wiki an agent would see) with ``source_page_id=None``.
    """
    headings = list(re.finditer(r"^##[ \t]+(.+?)[ \t]*$", text, re.MULTILINE))
    if not headings:  # tolerate a writer that used another heading level
        headings = list(re.finditer(r"^#{1,4}[ \t]+(.+?)[ \t]*$", text, re.MULTILINE))
    by_id = {p.page_id: p for p in pages}
    by_name = {p.service.lower(): p for p in pages}
    entries = []
    for i, m in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        body = text[m.start():end].strip()
        title = _clean_title(m.group(1))
        if not title:
            continue
        page = next((by_id[x] for x in _PAGE_ID.findall(body) if x in by_id), None)
        if page is None:
            page = by_name.get(title.lower())
        entries.append(WikiEntry(
            title=title,
            source_page_id=page.page_id if page else None,
            service=page.service if page else None,
            markdown=body,
            batch=batch,
        ))
    return entries


@dataclass
class Wiki:
    entries: list[WikiEntry]
    meta: dict = field(default_factory=dict)
    batches: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        seen: dict[str, int] = {}
        for e in self.entries:  # make titles unique without hiding duplicates
            k = _title_key(e.title)
            if k in seen:
                seen[k] += 1
                e.title = f"{e.title} ({e.source_page_id or seen[k]})"
            else:
                seen[k] = 1
        self._by_title = {_title_key(e.title): e for e in self.entries}
        self._index = BM25Index([(e.title, e.markdown) for e in self.entries])

    def get(self, title: str) -> WikiEntry | None:
        return self._by_title.get(_title_key(title))

    def search(self, query: str, k: int = 5) -> list[tuple[WikiEntry, str]]:
        return [(self._by_title[_title_key(t)], best_snippet(self._by_title[_title_key(t)].markdown, query))
                for t, _ in self._index.search(query, k)]

    def entry_for_page(self, page_id: str) -> WikiEntry | None:
        return next((e for e in self.entries if e.source_page_id == page_id), None)

    def missing_pages(self, corpus: Corpus) -> list[str]:
        linked = {e.source_page_id for e in self.entries}
        return [rb.page_id for rb in corpus.runbooks if rb.page_id not in linked]

    def save(self, path: Path) -> None:
        data = {"meta": self.meta, "entries": [asdict(e) for e in self.entries], "batches": self.batches}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Wiki:
        data = json.loads(Path(path).read_text())
        return cls(entries=[WikiEntry(**e) for e in data["entries"]], meta=data["meta"], batches=data["batches"])


async def build_wiki(
    llm,
    corpus: Corpus,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    concurrency: int = 4,
    price_model: str,
) -> Wiki:
    """Have the model write the wiki from ``corpus`` (pass the ORIGINAL corpus).

    Raises ``BudgetExceeded`` from the client unchanged; the caller decides how to stop.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    groups = [corpus.runbooks[i:i + batch_size] for i in range(0, len(corpus.runbooks), batch_size)]
    sem = asyncio.Semaphore(max(1, concurrency))
    results: list[tuple[list[WikiEntry], dict] | None] = [None] * len(groups)

    async def one(idx: int, pages: list[Runbook]) -> None:
        async with sem:
            reply = await llm.complete(
                system=WIKI_SYSTEM,
                messages=[{"role": "user", "content": batch_user_message(pages)}],
                sample=0,
                role="wiki_writer",
            )
        entries = [] if reply.refused else parse_batch(reply.text, pages, idx)
        results[idx] = (entries, {
            "index": idx,
            "page_ids": [p.page_id for p in pages],
            "stop_reason": reply.stop_reason,
            "refused": reply.refused,
            "usage": reply.usage,
            "cost_usd": usage_cost(price_model, reply.usage),
            "from_cache": reply.from_cache,
            "fake": reply.fake,
            "raw_text": reply.text,
        })

    async with asyncio.TaskGroup() as tg:
        for idx, pages in enumerate(groups):
            tg.create_task(one(idx, pages))

    entries = [e for r in results if r for e in r[0]]
    batches = [r[1] for r in results if r]
    wiki = Wiki(entries=entries, batches=batches)
    wiki.meta = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": price_model,
        "fake": any(b["fake"] for b in batches),
        "batch_size": batch_size,
        "prompt_hash": wiki_prompt_hash(),
        "corpus_fingerprint": corpus.fingerprint(),
        "n_entries": len(entries),
        "missing_pages": wiki.missing_pages(corpus),
        "batches_truncated": [b["index"] for b in batches if b["stop_reason"] == "max_tokens"],
        "batches_refused": [b["index"] for b in batches if b["refused"]],
        "cost_usd": sum(b["cost_usd"] for b in batches),
        "fidelity": wiki_fidelity(wiki, corpus),
    }
    return wiki


_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def wiki_fidelity(wiki: Wiki, corpus: Corpus) -> dict:
    """How many exact facts of the corpus survive into the wiki entry for their page.

    A command counts if its normalized form appears in the normalized entry text; a
    threshold counts if the number appears anywhere in the entry. Both are generous
    (the number may appear for another reason), so these are upper bounds on fidelity.
    """
    n = cmd_hits = thr_hits = 0
    for rb in corpus.runbooks:
        entry = wiki.entry_for_page(rb.page_id)
        text = entry.markdown if entry else ""
        norm = normalize_command(text)
        numbers = [float(x.replace(",", "")) for x in _NUMBER.findall(text)]
        for a in rb.alerts:
            n += 1
            cmd_hits += normalize_command(a.command) in norm
            thr_hits += any(thresholds_equal(x, a.threshold) for x in numbers)
    return {
        "facts": n,
        "exact_command_present": cmd_hits / n if n else float("nan"),
        "exact_threshold_present": thr_hits / n if n else float("nan"),
    }
