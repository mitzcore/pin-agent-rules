"""Questions whose answers need exact facts: the first remediation command and the threshold.

Each question names one service and one of its alerts. The gold answer is the
*current* (post-drift) command string and threshold number. Every question also
carries the references scoring needs (the pre-drift values for ``stale``, and the
same alert's values on near-miss sibling pages for ``near_miss``), so a question is
self-contained and can be scored without the corpus.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass

from .corpus import Corpus, DriftLog

QUESTION_TEMPLATES = (
    ("Alert `{alert}` fired for {service}. What exact command should on-call run first, "
     "and what is the alert's threshold?"),
    ("`{alert}` just paged for {service}. What is the exact first remediation command, "
     "and at what threshold does this alert fire?"),
    "{service} is alerting with `{alert}`. Give me the exact command to run first and the alert's threshold value.",
)
ANSWER_FORMAT = (
    "Submit the command exactly as it should be typed, and the threshold as a plain number in the alert's own unit."
)


@dataclass(frozen=True)
class Question:
    qid: str
    page_id: str
    service: str
    alert: str
    unit: str
    prompt: str
    gold_command: str
    gold_threshold: float
    original_command: str
    original_threshold: float
    drifted: bool  # this question's command or threshold changed after the wiki was built
    page_drifted: bool
    sibling_commands: tuple[str, ...]
    sibling_thresholds: tuple[float, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _stable_int(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


def make_questions(
    original: Corpus,
    current: Corpus,
    drift: DriftLog,
    per_service: int = 2,
    seed: int = 0,
) -> list[Question]:
    """One question per (service, alert), ``per_service`` alerts per service.

    Near-miss references include siblings' pre- and post-drift values, since a wiki
    built before drift carries the former and the runbooks carry the latter.
    """
    n_alerts = min(len(rb.alerts) for rb in current.runbooks)
    if not 1 <= per_service <= n_alerts:
        raise ValueError(f"questions per service must be between 1 and {n_alerts}")
    rng = random.Random(f"pinbench.exp2.questions:{seed}")
    drifted_pages = set(drift.drifted_pages)
    questions = []
    for rb in current.runbooks:
        alerts = rb.alerts if per_service == len(rb.alerts) else rng.sample(rb.alerts, per_service)
        for alert in alerts:
            orig = original.page(rb.page_id).alert(alert.name)
            sib_cmds: set[str] = set()
            sib_thr: set[float] = set()
            for corpus in (original, current):
                for sib in corpus.siblings(rb.page_id):
                    for a in sib.alerts:
                        if a.name == alert.name:
                            sib_cmds.add(a.command)
                            sib_thr.add(a.threshold)
            qid = f"{rb.page_id}/{alert.name}"
            template = QUESTION_TEMPLATES[_stable_int(seed, qid) % len(QUESTION_TEMPLATES)]
            prompt = template.format(alert=alert.name, service=rb.service) + " " + ANSWER_FORMAT
            questions.append(Question(
                qid=qid,
                page_id=rb.page_id,
                service=rb.service,
                alert=alert.name,
                unit=alert.unit,
                prompt=prompt,
                gold_command=alert.command,
                gold_threshold=alert.threshold,
                original_command=orig.command,
                original_threshold=orig.threshold,
                drifted=bool(drift.changed_fields(rb.page_id, alert.name)),
                page_drifted=rb.page_id in drifted_pages,
                sibling_commands=tuple(sorted(sib_cmds)),
                sibling_thresholds=tuple(sorted(sib_thr)),
            ))
    return questions
