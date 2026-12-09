"""Deterministic on-call runbook corpus with near-miss traps and controlled drift.

The corpus is the ground truth of experiment 2. Each service has one runbook page
(markdown, page id like ``rb-017``) with an owning team, a pager rotation, two alerts
(metric, threshold with unit, duration), one exact remediation command per alert, and
the filler prose real runbooks carry (overview, dependencies, follow-up steps,
history notes, a changelog).

Why near-miss traps
-------------------
The thesis is about *exact* facts. If every service name and number in the corpus
were far apart, a reader that opened the wrong page or rounded a number would often
still look right, or its mistakes would be indistinguishable from noise. So services
come in families of near-identical names (``payments-api`` / ``payment-api`` /
``payouts-api``) that share alert types, and within a family the numbers are digit
permutations or close neighbours of each other (850 / 805 / 580 ms,
``--to-revision=41`` / ``--to-revision=14``). Reading a sibling's page or transposing
digits then fails exact match, and scoring can name that failure (``near_miss``)
instead of lumping it in with everything else.

Why drift
---------
A wiki is written once; runbooks keep changing. :func:`apply_drift` edits a fraction
of pages *after* the wiki has been built from the original corpus. On each drifted
page it changes every alert's threshold and one argument of every remediation
command, and it returns a :class:`DriftLog` of exactly which facts changed. Questions
are scored against the post-drift ("current") truth, so an answer copied from the
wiki is wrong on exactly the drifted facts, and scoring can flag it ``stale`` (equal
to the pre-drift value). All alerts on a drifted page change so that "drifted page"
and "drifted question" coincide; partial drift would be more realistic but would blur
the drifted-vs-undrifted contrast the experiment reports.

Within a family, no threshold equals another or a 1- or 2-significant-figure
rounding of another, before or after drift, and drifted values also avoid the
distractor numbers already on the page. So a rounded answer can never land
exactly on a sibling's value or on the gold, and ``stale``, ``near_miss`` and
"correct by luck" stay mutually exclusive: each flag means one thing.

Everything is a pure function of ``(n_services, seed)`` and ``(fraction, drift seed)``:
each step uses its own ``random.Random`` seeded from a string, never global state and
never ``hash()`` (which is salted per process).
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import random
import string
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

# ---------------------------------------------------------------------------
# Catalogs
# ---------------------------------------------------------------------------

# Families of near-miss service names. Members share alert types and get near-miss
# numbers, so a reader that lands on a sibling page fails exact match.
CURATED_FAMILIES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("payments-api", "payment-api", "payouts-api"), "authorizes and captures card payments for the storefront"),
    (("ledger-worker", "ledger-writer", "ledgers-worker"), "writes double-entry ledger postings from the payments event stream"),
    (("checkout-web", "checkout-api", "checkouts-web"), "serves the checkout flow and calls payments and tax"),
    (("auth-gateway", "oauth-gateway", "auth-gateways"), "validates access tokens and terminates sessions at the edge"),
    (("search-indexer", "search-index", "search-indexers"), "builds and refreshes the product search index"),
    (("billing-sync", "billing-sink", "billings-sync"), "pushes invoices and usage records to the billing provider"),
    (("order-router", "orders-router", "order-routes"), "routes orders to fulfilment centres"),
    (("inventory-cache", "inventory-api", "inventory-caches"), "caches stock levels in front of the inventory database"),
    (("notify-dispatch", "notifier-dispatch", "notify-dispatcher"), "fans out email, SMS and push notifications"),
    (("fraud-scorer", "fraud-score", "fraud-scorers"), "scores transactions for fraud risk in real time"),
    (("pricing-engine", "price-engine", "pricing-engines"), "computes prices, discounts and promotions"),
    (("user-profile", "user-profiles", "users-profile"), "stores and serves user profile data"),
    (("media-transcoder", "media-transcode", "media-transcoders"), "transcodes uploaded video and images"),
    (("risk-api", "risks-api", "risk-apis"), "exposes risk decisions to internal callers"),
    (("ship-tracker", "shipment-tracker", "ship-trackers"), "tracks parcels through carrier APIs"),
    (("tax-calc", "tax-calcs", "taxes-calc"), "calculates sales tax and VAT"),
    (("refund-worker", "refunds-worker", "refund-workers"), "processes refunds and chargebacks"),
    (("session-store", "sessions-store", "session-stores"), "stores web and mobile sessions"),
    (("geo-lookup", "geoip-lookup", "geo-lookups"), "resolves IP addresses to regions"),
    (("cart-service", "carts-service", "cart-services"), "keeps shopping carts in sync across devices"),
)

# Procedural families for corpora larger than the curated set (same trap structure).
EXTRA_NOUNS = (
    "asset", "audit", "badge", "catalog", "coupon", "credit", "device", "email", "export", "feed",
    "gift", "import", "invoice", "label", "loyalty", "metric", "offer", "partner", "payroll", "photo",
    "promo", "quote", "report", "review", "seller", "stock", "ticket", "vendor", "wallet", "webhook",
)
EXTRA_ROLES = {
    "api": "requests from internal callers",
    "worker": "background jobs",
    "sync": "synchronisation with external providers",
    "gateway": "traffic at the edge",
    "store": "persistence",
    "indexer": "indexing for search",
}

TEAMS = (
    ("Payments Platform", "#payments-oncall"),
    ("Ledger & Reconciliation", "#ledger-oncall"),
    ("Checkout Experience", "#checkout-oncall"),
    ("Identity", "#identity-oncall"),
    ("Search & Discovery", "#search-oncall"),
    ("Billing Integrations", "#billing-oncall"),
    ("Fulfilment", "#fulfilment-oncall"),
    ("Core Data", "#core-data-oncall"),
    ("Messaging", "#messaging-oncall"),
    ("Trust & Safety", "#trust-oncall"),
    ("Commerce Platform", "#commerce-oncall"),
    ("Media Pipeline", "#media-oncall"),
)
NAMESPACES = ("prod", "batch", "edge", "payments", "core", "data")
FEATURES = ("async-capture", "new-router", "batch-writes", "edge-cache", "smart-retry", "streaming-ingest", "bulk-export")
HANDOFFS = ("Mondays 10:00 UTC", "Tuesdays 09:00 UTC", "Wednesdays 16:00 UTC", "Fridays 14:00 UTC")
DURATIONS = ("2m", "5m", "10m", "15m")
SEVERITIES = ("SEV-1", "SEV-2", "SEV-2", "SEV-3")
INCIDENTS = (
    "the Black Friday load test", "the us-east-1 network partition", "the Postgres 16 upgrade",
    "the March certificate outage", "the Kafka broker migration", "the Q2 capacity review",
    "a noisy-neighbour incident on the shared node pool", "the CDN failover drill",
)


@dataclass(frozen=True)
class CommandTemplate:
    """A remediation command with one tunable argument (the "knob").

    The knob is what near-miss traps permute within a family and what drift changes.
    ``twin_digits`` knobs get digit-permuted values within a family (41 vs 14).
    """

    key: str
    template: str
    knob_kind: str  # "int" or "choice"
    lo: int = 0
    hi: int = 0
    gran: int = 1
    choices: tuple[int, ...] = ()
    drift_deltas: tuple[int, ...] = ()
    twin_digits: bool = False

    def render(self, params: dict) -> str:
        return self.template.format(**params)


COMMANDS: dict[str, CommandTemplate] = {
    t.key: t
    for t in (
        CommandTemplate("rollback", "kubectl rollout undo deployment/{svc} -n {ns} --to-revision={knob}",
                        "int", 12, 98, 1, drift_deltas=(3, 5, 7, 2, 9), twin_digits=True),
        CommandTemplate("scale", "kubectl scale deployment/{svc} -n {ns} --replicas={knob}",
                        "int", 10, 64, 1, drift_deltas=(4, 6, 8, -2, -4), twin_digits=True),
        CommandTemplate("flag", "flagctl set {svc}-{feature}-v{knob} --env prod --value off",
                        "int", 2, 9, 1, drift_deltas=(1, 2, -1)),
        CommandTemplate("consumer_reset",
                        "kafka-consumer-groups --bootstrap-server kafka-prod:9092 --group {svc}-consumers "
                        "--topic {svc}.events.v{knob} --reset-offsets --to-latest --execute",
                        "int", 2, 9, 1, drift_deltas=(1, 2, -1)),
        CommandTemplate("memory", "kubectl set resources deployment/{svc} -n {ns} --limits=memory={knob}Gi",
                        "int", 2, 24, 1, drift_deltas=(2, 4, 1, -1)),
        CommandTemplate("pool", "pgbctl pool resize {svc}-db --env prod --size {knob}",
                        "int", 20, 96, 5, drift_deltas=(10, 15, -5, 20), twin_digits=True),
        CommandTemplate("cert", "certctl renew {svc}.internal --issuer vault-pki --ttl {knob}h",
                        "choice", choices=(168, 336, 720, 1440, 2160)),
        CommandTemplate("redis", "redis-cli -h {svc}-redis.{ns}.svc.cluster.local CONFIG SET maxmemory {knob}mb",
                        "choice", choices=(512, 768, 1024, 1536, 2048, 3072, 4096)),
        CommandTemplate("ratelimit", "flagctl set {svc}-rate-limit --env prod --value {knob}",
                        "int", 120, 980, 10, drift_deltas=(50, 80, -40, 120), twin_digits=True),
    )
}


@dataclass(frozen=True)
class AlertKind:
    """An alert type. Thresholds are handled as scaled integers (value * 10**decimals)."""

    name: str
    metric: str
    comparator: str
    unit: str
    lo: float
    hi: float
    decimals: int
    gran: int  # granularity of a family's base value, in scaled units
    command: str  # key into COMMANDS; each kind has its own template, so a page's two commands differ
    drift_factors: tuple[float, ...]
    meaning: str

    @property
    def scaled_bounds(self) -> tuple[int, int]:
        f = 10**self.decimals
        return round(self.lo * f), round(self.hi * f)


ALERT_KINDS: tuple[AlertKind, ...] = (
    AlertKind("p99_latency_high", "http_request_duration_p99_ms", ">", "ms", 300, 1500, 0, 10, "rollback",
              (0.8, 0.85, 1.2, 1.25),
              "Requests to {svc} are slow at the 99th percentile. This almost always follows a bad deploy, "
              "and rolling back to the last known-good revision is the fastest mitigation."),
    AlertKind("error_rate_high", "http_5xx_ratio_percent", ">", "%", 1.0, 9.9, 1, 1, "flag",
              (0.6, 0.8, 1.4, 1.5),
              "{svc} is returning too many 5xx responses. Most incidents in the last year traced back to the "
              "newest feature path, so the first move is to turn that flag off."),
    AlertKind("queue_depth_high", "queue_backlog_messages", ">", "messages", 1000, 9900, 0, 50, "scale",
              (0.75, 1.3, 1.5),
              "Work is arriving faster than {svc} can drain it. Scaling out the workers buys time while you "
              "look for the cause."),
    AlertKind("consumer_lag_high", "kafka_consumer_lag_seconds", ">", "s", 30, 95, 0, 5, "consumer_reset",
              (0.75, 0.8, 1.5),
              "The {svc} consumers have fallen behind the topic. The data on this topic is re-derived nightly, "
              "so the documented first response is to move the consumer group to the latest offset."),
    AlertKind("memory_usage_high", "container_memory_working_set_percent", ">", "%", 60, 95, 0, 1, "memory",
              (0.9, 0.95, 1.05),
              "{svc} pods are close to their memory limit and will start getting OOM-killed. Raising the limit "
              "is safe; the nodes have headroom."),
    AlertKind("db_pool_saturated", "pgbouncer_pool_utilization_percent", ">", "%", 60, 98, 0, 1, "pool",
              (0.9, 0.95, 1.05),
              "The connection pool in front of the {svc} database is nearly exhausted, so requests queue for "
              "a connection. Growing the pool is the first response; the database has spare connections."),
    AlertKind("cert_expiry_soon", "tls_cert_days_remaining", "<", "days", 7, 45, 0, 1, "cert",
              (0.5, 1.5, 2.0),
              "The TLS certificate for {svc} is close to expiry. If this fires, automatic renewal has failed; "
              "renew it by hand."),
    AlertKind("cache_hit_ratio_low", "redis_keyspace_hit_ratio_percent", "<", "%", 40, 95, 0, 1, "redis",
              (0.85, 0.9, 1.1),
              "The {svc} cache is evicting hot keys, so traffic falls through to the database. Giving Redis "
              "more memory restores the hit ratio within minutes."),
    AlertKind("rate_limited_requests_high", "ratelimit_rejected_rps", ">", "req/s", 100, 990, 0, 10, "ratelimit",
              (0.8, 1.25, 1.5),
              "{svc} is rejecting too many requests at the rate limiter, usually because a large customer's "
              "traffic grew. Raising the limit is the agreed first response."),
)
KIND_BY_NAME = {k.name: k for k in ALERT_KINDS}


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


def format_threshold(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


@dataclass
class Alert:
    name: str
    metric: str
    comparator: str
    threshold: float
    decimals: int
    unit: str
    duration: str
    severity: str
    command_key: str
    params: dict
    command: str
    meaning: str
    followup: str
    history_value: float | None = None
    history_note: str | None = None

    @property
    def threshold_text(self) -> str:
        return format_threshold(self.threshold, self.decimals)


@dataclass
class Runbook:
    page_id: str
    service: str
    family: int
    team: str
    slack: str
    namespace: str
    tier: int
    rotation: str
    secondary: str
    pd_schedule: str
    handoff: str
    last_reviewed: str
    overview: str
    dependencies: str
    notes: list[str]
    alerts: list[Alert]
    changelog: list[str] = field(default_factory=list)

    def alert(self, name: str) -> Alert:
        for a in self.alerts:
            if a.name == name:
                return a
        raise KeyError(f"{self.page_id} has no alert {name!r}")

    def markdown(self) -> str:
        lines = [
            f"# {self.service} runbook",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Page | {self.page_id} |",
            f"| Service | {self.service} |",
            f"| Owning team | {self.team} ({self.slack}) |",
            f"| Namespace | `{self.namespace}` |",
            f"| Tier | {self.tier} |",
            (f"| Pager rotation | {self.rotation} (PagerDuty schedule {self.pd_schedule}), "
             f"handoff {self.handoff}; secondary: {self.secondary} |"),
            f"| Last reviewed | {self.last_reviewed} |",
            "",
            "## Overview",
            "",
            self.overview,
            "",
            self.dependencies,
            "",
            "## Before you start",
            "",
            *[f"- {note}" for note in self.notes],
            "",
            "## Alerts",
            "",
        ]
        for a in self.alerts:
            t = a.threshold_text
            lines += [
                f"### `{a.name}`",
                "",
                f"- Metric: `{a.metric}`",
                f"- Fires when: `{a.metric} {a.comparator} {t}` for {a.duration} (threshold: {t} {a.unit})",
                f"- Severity: {a.severity}",
                f"- Dashboard: https://grafana.internal/d/{self.service}/{a.name.replace('_', '-')}",
                "",
                a.meaning,
                "",
                "First response (run this first):",
                "",
                "```bash",
                a.command,
                "```",
                "",
                a.followup,
                "",
            ]
            if a.history_note:
                lines += [a.history_note, ""]
        lines += ["## Changelog", "", *[f"- {c}" for c in self.changelog], ""]
        return "\n".join(lines)


@dataclass
class Corpus:
    seed: int
    runbooks: list[Runbook]

    def __post_init__(self) -> None:
        self.runbooks = sorted(self.runbooks, key=lambda rb: rb.page_id)
        self._by_page = {rb.page_id: rb for rb in self.runbooks}
        self._by_service = {rb.service: rb for rb in self.runbooks}
        if len(self._by_page) != len(self.runbooks) or len(self._by_service) != len(self.runbooks):
            raise ValueError("page ids and service names must be unique")

    def page(self, page_id: str) -> Runbook:
        return self._by_page[page_id]

    def has_page(self, page_id: str) -> bool:
        return page_id in self._by_page

    def by_service(self, service: str) -> Runbook:
        return self._by_service[service]

    def siblings(self, page_id: str) -> list[Runbook]:
        """Other pages in the same near-miss family."""
        fam = self._by_page[page_id].family
        return [rb for rb in self.runbooks if rb.family == fam and rb.page_id != page_id]

    def to_dict(self) -> dict:
        return {"seed": self.seed, "runbooks": [asdict(rb) for rb in self.runbooks]}

    @classmethod
    def from_dict(cls, d: dict) -> Corpus:
        runbooks = [Runbook(**{**rb, "alerts": [Alert(**a) for a in rb["alerts"]]}) for rb in d["runbooks"]]
        return cls(seed=d["seed"], runbooks=runbooks)

    def copy(self) -> Corpus:
        return Corpus.from_dict(copy.deepcopy(self.to_dict()))

    def fingerprint(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Value helpers (all in scaled integers)
# ---------------------------------------------------------------------------


def _to_scaled(value: float, decimals: int) -> int:
    return round(value * 10**decimals)


def _from_scaled(v: int, decimals: int) -> float:
    return v / 10**decimals


def _distinct_digits(v: int) -> bool:
    s = str(v)
    return len(s) >= 2 and len(set(s)) == len(s)


def _digit_twins(base: int, lo: int, hi: int) -> list[int]:
    perms = {int("".join(p)) for p in itertools.permutations(str(base)) if p[0] != "0"}
    return sorted(v for v in perms if v != base and lo <= v <= hi)


def _sig_round(n: int, digits: int) -> int:
    """Round half-up to ``digits`` significant figures (the rounding a summarizer does)."""
    if n == 0:
        return 0
    mag = len(str(abs(n))) - digits
    if mag <= 0:
        return n
    f = 10**mag
    return math.floor(n / f + 0.5) * f


def _roundings(v: int) -> set[int]:
    return {_sig_round(v, 1), _sig_round(v, 2)}


def _rounding_safe(v: int, values: set[int] | list[int]) -> bool:
    """True if v differs from every value and neither is a 1-2 sig-fig rounding of the other.

    Without this, a summarizer rounding 61 to 60 could land exactly on a sibling's 60,
    and a rounding error would be scored as a wrong-page (``near_miss``) error.
    """
    return all(v != u and v not in _roundings(u) and u not in _roundings(v) for u in values)


def _family_values(
    rng: random.Random, lo: int, hi: int, gran: int, count: int, twins: bool, rounding_safe: bool = False
) -> list[int]:
    """``count`` distinct, mutually confusable values: a base, its digit permutations, then neighbours."""
    start = -(-lo // gran) * gran
    candidates = [v for v in range(start, hi + 1, gran) if not twins or _distinct_digits(v)]
    if not candidates:
        raise ValueError(f"no candidate values in [{lo}, {hi}] step {gran}")
    rng.shuffle(candidates)
    step = max(1, gran // 2)
    for base in candidates[:100]:  # a "round" base (60, 900) may have no rounding-safe neighbours: try another
        pool: list[int] = []
        if twins:
            t = _digit_twins(base, lo, hi)
            rng.shuffle(t)
            pool += t
        pool += [base + k * step for k in (1, -1, 2, -2, 3, -3, 4, -4, 6, -6) if lo <= base + k * step <= hi]
        values = [base]
        for v in pool:
            if len(values) == count:
                break
            if v not in values and (not rounding_safe or _rounding_safe(v, values)):
                values.append(v)
        if len(values) == count:
            rng.shuffle(values)
            return values
    raise ValueError(f"could not find {count} distinct values in [{lo}, {hi}]")


def _knob_values(rng: random.Random, tmpl: CommandTemplate, count: int) -> list[int]:
    if tmpl.knob_kind == "choice":
        return rng.sample(list(tmpl.choices), count)
    return _family_values(rng, tmpl.lo, tmpl.hi, tmpl.gran, count, tmpl.twin_digits)


def _team_slug(team: str) -> str:
    return team.lower().replace(" & ", "-").replace(" ", "-")


def _family_sizes(n: int) -> list[int]:
    """Split n services into families of 3, using 2s for the remainder (never a lone 1 unless n == 1)."""
    if n == 1:
        return [1]
    sizes = [3] * (n // 3)
    r = n % 3
    if r == 2:
        sizes.append(2)
    elif r == 1:
        sizes[-1] = 2
        sizes.append(2)
    return sizes


def _family_pool(rng: random.Random) -> list[tuple[tuple[str, ...], str]]:
    curated = list(CURATED_FAMILIES)
    rng.shuffle(curated)
    taken = {name for fam, _ in CURATED_FAMILIES for name in fam}
    extra = []
    for noun in EXTRA_NOUNS:
        for role, purpose in EXTRA_ROLES.items():
            fam = (f"{noun}-{role}", f"{noun}s-{role}", f"{noun}-{role}s")
            if taken.isdisjoint(fam):
                extra.append((fam, f"handles {noun} {purpose}"))
                taken.update(fam)
    rng.shuffle(extra)
    return curated + extra


MAX_SERVICES = 3 * (len(CURATED_FAMILIES) + len(EXTRA_NOUNS) * len(EXTRA_ROLES))


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate_corpus(n_services: int = 40, seed: int = 0) -> Corpus:
    """Build the original (pre-drift) corpus. Pure function of its arguments."""
    if not 1 <= n_services <= MAX_SERVICES:
        raise ValueError(f"n_services must be between 1 and {MAX_SERVICES}")
    rng = random.Random(f"pinbench.exp2.corpus:{seed}")
    sizes = _family_sizes(n_services)
    pool = _family_pool(rng)
    if len(sizes) > len(pool):
        raise ValueError(f"not enough service families for {n_services} services")

    numbers = list(range(1, n_services + 1))
    rng.shuffle(numbers)  # page ids are shuffled so a family is not a run of adjacent ids
    width = max(3, len(str(n_services)))
    page_ids = iter(f"rb-{n:0{width}d}" for n in numbers)

    drafts: list[dict] = []
    for fam_idx, (size, (names, purpose)) in enumerate(zip(sizes, pool)):
        members = names[:size]
        team, slack = TEAMS[rng.randrange(len(TEAMS))]
        namespace = rng.choice(NAMESPACES)
        kinds = rng.sample(ALERT_KINDS, 2)
        per_kind = []
        for kind in kinds:
            lo, hi = kind.scaled_bounds
            thresholds = _family_values(rng, lo, hi, kind.gran, size, twins=True, rounding_safe=True)
            tmpl = COMMANDS[kind.command]
            knobs = _knob_values(rng, tmpl, size)
            per_kind.append((kind, thresholds, knobs))
        for m, svc in enumerate(members):
            alerts = []
            for kind, thresholds, knobs in per_kind:
                tmpl = COMMANDS[kind.command]
                params = {"svc": svc, "ns": namespace, "feature": rng.choice(FEATURES), "knob": knobs[m]}
                scaled = thresholds[m]
                # A past override mentioned in prose: a realistic distractor number on the page.
                history_value = history_note = None
                if rng.random() < 0.35:
                    forbidden = set(thresholds)
                    for f in rng.sample((1.2, 1.3, 1.5, 0.7, 0.8), 5):
                        v = round(scaled * f / kind.gran) * kind.gran
                        if v > 0 and v not in forbidden:
                            history_value = _from_scaled(v, kind.decimals)
                            break
                    if history_value is not None:
                        verb = "raised" if v > scaled else "lowered"
                        history_note = (
                            f"History: during {rng.choice(INCIDENTS)} this threshold was temporarily {verb} to "
                            f"{format_threshold(history_value, kind.decimals)} {kind.unit}; that override has "
                            "since been removed."
                        )
                alerts.append(Alert(
                    name=kind.name,
                    metric=kind.metric,
                    comparator=kind.comparator,
                    threshold=_from_scaled(scaled, kind.decimals),
                    decimals=kind.decimals,
                    unit=kind.unit,
                    duration=rng.choice(DURATIONS),
                    severity=rng.choice(SEVERITIES),
                    command_key=kind.command,
                    params=params,
                    command=tmpl.render(params),
                    meaning=kind.meaning.format(svc=svc),
                    followup="",  # filled below, needs the secondary rotation
                    history_value=history_value,
                    history_note=history_note,
                ))
            drafts.append({
                "page_id": next(page_ids), "service": svc, "family": fam_idx, "team": team, "slack": slack,
                "namespace": namespace, "purpose": purpose, "alerts": alerts,
            })

    all_names = [d["service"] for d in drafts]
    runbooks = []
    for d in drafts:
        svc, ns, team, slack = d["service"], d["namespace"], d["team"], d["slack"]
        slug = _team_slug(team)
        secondary = f"{slug}-secondary"
        for a in d["alerts"]:
            a.followup = (
                f"If `{a.metric}` has not recovered within 15 minutes, run `kubectl get pods -n {ns} -l app={svc}` "
                f"to look for crash loops, then page the secondary ({secondary})."
            )
        others = [n for n in all_names if n != svc]
        deps = rng.sample(others, min(3, len(others)))
        replicas = rng.choice((3, 4, 6, 8, 12))
        traffic = rng.choice((
            f"about {rng.choice((2, 5, 9, 14, 30))}k requests per minute at peak",
            "a steady batch workload that peaks overnight",
            "bursty traffic that follows marketing sends",
        ))
        overview = (
            f"`{svc}` {d['purpose']}. It runs in the `{ns}` namespace on {replicas} replicas behind the "
            f"internal load balancer and sees {traffic}."
        )
        if len(deps) >= 2:
            dependencies = f"Upstream dependencies: {', '.join(deps[:-1])}. Downstream consumers: {deps[-1]}."
        elif deps:
            dependencies = f"Upstream dependencies: {deps[0]}."
        else:
            dependencies = "No upstream dependencies."
        notes = rng.sample([
            "Acknowledge the page in PagerDuty before you change anything.",
            f"Post what you are doing in {slack} so the incident channel has context.",
            "If more than one alert is firing, handle the highest severity first.",
            "Do not restart the whole deployment unless a step below tells you to.",
            "Changes made during an incident still need a follow-up ticket.",
        ], 2)
        start = date(2026, 3, 1) + timedelta(days=rng.randrange(200))
        changelog = [
            f"{start - timedelta(days=rng.randrange(90, 400))}: page created.",
            f"{start}: reviewed after {rng.choice(INCIDENTS)}; no changes.",
        ]
        runbooks.append(Runbook(
            page_id=d["page_id"],
            service=svc,
            family=d["family"],
            team=team,
            slack=slack,
            namespace=ns,
            tier=rng.choice((1, 1, 2, 2, 3)),
            rotation=f"{slug}-primary",
            secondary=secondary,
            pd_schedule="P" + "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(6)),
            handoff=rng.choice(HANDOFFS),
            last_reviewed=str(start),
            overview=overview,
            dependencies=dependencies,
            notes=notes,
            alerts=d["alerts"],
            changelog=changelog,
        ))
    corpus = Corpus(seed=seed, runbooks=runbooks)
    commands = [a.command for rb in corpus.runbooks for a in rb.alerts]
    assert len(commands) == len(set(commands)), "remediation commands must be unique across the corpus"
    return corpus


# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactChange:
    page_id: str
    service: str
    alert: str
    field: str  # "threshold" or "command"
    before: str | float
    after: str | float


@dataclass
class DriftLog:
    fraction: float
    seed: int
    drifted_pages: list[str]
    changes: list[FactChange]

    def changed_fields(self, page_id: str, alert: str) -> set[str]:
        return {c.field for c in self.changes if c.page_id == page_id and c.alert == alert}

    def to_dict(self) -> dict:
        return {"fraction": self.fraction, "seed": self.seed, "drifted_pages": self.drifted_pages,
                "changes": [asdict(c) for c in self.changes]}

    @classmethod
    def from_dict(cls, d: dict) -> DriftLog:
        return cls(d["fraction"], d["seed"], list(d["drifted_pages"]), [FactChange(**c) for c in d["changes"]])


def _nearest(values: range, center: int, gran: int) -> list[int]:
    """Values ordered by distance from ``center``, multiples of ``gran`` first."""
    return sorted(values, key=lambda v: (v % gran != 0, abs(v - center), v))


def n_drifted(n_pages: int, fraction: float) -> int:
    """Number of pages drifted: fraction * n rounded half-up (0.2 * 8 = 1.6 -> 2)."""
    return math.floor(fraction * n_pages + 0.5)


def apply_drift(corpus: Corpus, fraction: float = 0.2, seed: int = 0) -> tuple[Corpus, DriftLog]:
    """Return ``(current_corpus, log)``: a drifted copy of ``corpus`` and every fact that changed.

    The input corpus is not modified: it stays the pre-drift truth the wiki was built
    from and that ``stale`` is measured against.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("drift fraction must be in [0, 1]")
    rng = random.Random(f"pinbench.exp2.drift:{seed}")
    current = corpus.copy()
    pages = sorted(rng.sample([rb.page_id for rb in current.runbooks], n_drifted(len(current.runbooks), fraction)))
    all_commands = {a.command for rb in corpus.runbooks for a in rb.alerts}
    changes: list[FactChange] = []

    for pid in pages:
        rb = current.page(pid)
        family_now = [rb, *current.siblings(pid)]
        family_orig = [corpus.page(p.page_id) for p in family_now]
        for alert in rb.alerts:
            kind = KIND_BY_NAME[alert.name]
            tmpl = COMMANDS[alert.command_key]

            # Threshold: a plausible retune that collides with nothing a reader could also produce.
            same_alert = [a for p in family_now + family_orig for a in p.alerts if a.name == alert.name]
            old = _to_scaled(alert.threshold, kind.decimals)
            family_values = {_to_scaled(a.threshold, kind.decimals) for a in same_alert}  # includes old
            distractors = {_to_scaled(a.history_value, kind.decimals) for a in same_alert if a.history_value is not None}
            lo, hi = kind.scaled_bounds
            factors = rng.sample(kind.drift_factors, len(kind.drift_factors))
            primary = [round(old * f / kind.gran) * kind.gran for f in factors]
            primary += [old + k * kind.gran for k in (2, -2, 3, -3, 4, -4, 5, -5, 7, -7)]
            # Fallbacks for narrow ranges crowded by a family's values and their roundings: the
            # nearest valid value (granularity multiples first) in range, then within 1.5x of it.
            candidates = [v for v in primary if lo <= v <= hi]
            candidates += _nearest(range(lo, hi + 1), old, kind.gran)
            candidates += _nearest(range(max(1, lo // 2), hi + (hi - lo) // 2 + 1), old, kind.gran)
            new = next((v for v in candidates if v not in distractors and _rounding_safe(v, family_values)), None)
            if new is None:
                raise RuntimeError(f"no valid drifted threshold for {pid}/{alert.name}")
            before_t = alert.threshold
            alert.threshold = _from_scaled(new, kind.decimals)
            changes.append(FactChange(pid, rb.service, alert.name, "threshold", before_t, alert.threshold))

            # Command: change the knob argument (new revision, more replicas, next flag version, ...).
            old_knob = alert.params["knob"]
            family_knobs = {a.params["knob"] for a in same_alert} if tmpl.twin_digits else set()
            if tmpl.knob_kind == "choice":
                i = tmpl.choices.index(old_knob)
                knob_candidates = list(tmpl.choices[i + 1:] + tmpl.choices[:i])
            else:
                knob_candidates = [old_knob + d for d in tmpl.drift_deltas]
                knob_candidates += [old_knob + k for k in (1, -1, 2, -2, 3, -3, 4, -4)]
                # No upper bound: revision 101 or 70 replicas after a retune is realistic.
                knob_candidates = [v for v in knob_candidates if v >= max(1, tmpl.lo // 2)]
            new_knob = next((v for v in knob_candidates
                             if v != old_knob and v not in family_knobs
                             and tmpl.render({**alert.params, "knob": v}) not in all_commands), None)
            if new_knob is None:
                raise RuntimeError(f"no valid drifted command for {pid}/{alert.name}")
            before_c = alert.command
            alert.params = {**alert.params, "knob": new_knob}
            alert.command = tmpl.render(alert.params)
            all_commands.add(alert.command)
            changes.append(FactChange(pid, rb.service, alert.name, "command", before_c, alert.command))

        when = date(2026, 11, 2) + timedelta(days=rng.randrange(30))
        rb.last_reviewed = str(when)
        names = " and ".join(f"`{a.name}`" for a in rb.alerts)
        rb.changelog.append(
            f"{when}: retuned {names} and updated their first-response commands (CHG-{rng.randrange(1000, 9999)})."
        )

    return current, DriftLog(fraction=fraction, seed=seed, drifted_pages=pages, changes=changes)
