"""Experiment 2 section for pinbench.report: a table and one figure."""

from __future__ import annotations

from pathlib import Path

from ..stats import wilson

CONDITIONS = ["wiki_only", "search_only", "both", "map_verify"]
LABELS = {"wiki_only": "wiki only", "search_only": "sources only", "both": "wiki + sources",
          "map_verify": "wiki as map,\nverify at source"}


def _latest_run(records: list[dict]) -> list[dict]:
    ids = [r.get("run_id") for r in records if r.get("run_id")]
    if not ids:
        return records
    last = ids[-1]
    return [r for r in records if r.get("run_id") == last]


def _acc(rows: list[dict]) -> float:
    return sum(r["correct_both"] for r in rows) / len(rows) if rows else float("nan")


def figure(records: list[dict], path: Path, fake: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..report import INK, INK_2, SLOT, _style, _watermark

    conds = [c for c in CONDITIONS if any(r["condition"] == c for r in records)]
    un = [100 * _acc([r for r in records if r["condition"] == c and not r["drifted"]]) for c in conds]
    dr = [100 * _acc([r for r in records if r["condition"] == c and r["drifted"]]) for c in conds]
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    _style(ax)
    xs = range(len(conds))
    w = 0.36
    ax.bar([x - w / 2 for x in xs], un, width=w, color=SLOT[0], edgecolor="white", linewidth=2,
           label="facts unchanged since the wiki was written")
    ax.bar([x + w / 2 for x in xs], dr, width=w, color=SLOT[1], edgecolor="white", linewidth=2,
           label="facts changed since (drifted)")
    for x, a, b in zip(xs, un, dr):
        ax.text(x - w / 2, a + 1.5, f"{a:.0f}", ha="center", color=INK, fontsize=8)
        ax.text(x + w / 2, b + 1.5, f"{b:.0f}", ha="center", color=INK, fontsize=8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([LABELS[c] for c in conds], color=INK, fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("exact command and threshold (%)", color=INK_2, fontsize=9)
    ax.set_title("Acting from a wiki vs checking the source", loc="left", color=INK, fontsize=11, pad=26)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK)
    _watermark(fig, fake)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def section(records: list[dict], figdir: Path, rel: str) -> list[str]:
    records = [r for r in _latest_run(records) if "condition" in r]
    if not records:
        return ["## Experiment 2: wiki vs source", "", "No records."]
    fake = any(r.get("fake") for r in records)
    figure(records, figdir / "exp2_drift.png", fake)
    out = ["## Experiment 2: is a wiki safe to act on?", "", f"![exp2]({rel}/exp2_drift.png)", "",
           "| condition | questions | exact (95% CI) | drifted | unchanged | stale on drifted | near miss | "
           "read the source | tokens/question | cost $ |",
           "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in CONDITIONS:
        rows = [r for r in records if r["condition"] == c]
        if not rows:
            continue
        p, lo, hi = wilson(sum(r["correct_both"] for r in rows), len(rows))
        dr = [r for r in rows if r["drifted"]]
        un = [r for r in rows if not r["drifted"]]

        def rate(rs, k):
            return f"{100 * sum(bool(r[k]) for r in rs) / len(rs):.0f}%" if rs else "n/a"

        out.append(f"| {LABELS[c].replace(chr(10), ' ')} | {len(rows)} | {100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}] | "
                   f"{rate(dr, 'correct_both')} | {rate(un, 'correct_both')} | {rate(dr, 'stale')} | "
                   f"{rate(rows, 'near_miss')} | {rate(rows, 'read_gold_source')} | "
                   f"{sum(r['total_tokens'] for r in rows) / len(rows):.0f} | {sum(r['cost_usd'] for r in rows):.2f} |")
    out += ["", "Exact = both the command and the threshold match the current runbook. Drifted = the runbook changed "
            "after the wiki was written.", ""]
    return out
