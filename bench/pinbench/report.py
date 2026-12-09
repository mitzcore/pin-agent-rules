"""Build results/REPORT.md and its figures from experiment records.

    cd bench
    python -m pinbench.report --exp1 results/exp1/pilot.jsonl [--exp2 results/exp2/run.jsonl] --out results

Every figure and the report itself carry a loud watermark when any record came
from the fake model, so a plumbing check can never pass for a result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .exp1_rules import analyze as a1
from .records import read_records

# Reference categorical palette, slots 1-4 in fixed order (validated: adjacent CVD dE >= 11.8).
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
REF_GRAY = "#9c9c9c"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

DECAY_SERIES = [  # (strategy, label, color, linestyle, marker)
    ("pinned_oracle", "pinned rules (+ naive summary)", SLOT[0], "-", "o"),
    ("server_compact", "API server compaction", SLOT[1], "-", "s"),
    ("naive", "naive summary", SLOT[2], "-", "^"),
    ("instructed", "summary told to keep rules", SLOT[3], "-", "D"),
]
LABELS = {
    "full": "full history (no compaction)", "no_memory": "no memory (tail only)", "naive": "naive summary",
    "instructed": "summary told to keep rules", "pinned_oracle": "pinned rules, explicit capture",
    "pinned_plain": "pinned rules, neutral header", "pinned_auto": "pinned rules, auto capture (gated)",
    "pinned_auto_ungated": "pinned rules, auto capture (ungated)", "pinned_append": "pinned rules, append-only",
    "server_compact": "API server compaction", "server_compact_pinned": "API server compaction + pinned rules",
}
WATERMARK = "PLUMBING CHECK - FAKE MODEL - NOT RESULTS"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _watermark(fig, fake: bool):
    if fake:
        fig.text(0.5, 0.5, WATERMARK, ha="center", va="center", rotation=20, fontsize=22, color="#ec4647",
                 alpha=0.35, weight="bold")


def fig_decay(records, path: Path, fake: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = {r["strategy"]: r for r in a1.strategy_table(records)}
    if not rows:
        return
    rounds = sorted(next(iter(rows.values()))["by_compactions"])
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    _style(ax)
    ends = []
    for ref, ls in (("full", "--"), ("no_memory", ":")):  # measured ceiling and floor
        if ref in rows:
            ys = [100 * rows[ref]["by_compactions"][k] for k in rounds]
            ax.plot(rounds, ys, color=REF_GRAY, linestyle=ls, linewidth=1.5)
            ends.append([ys[-1], LABELS[ref], INK_2])
    for strat, label, color, ls, marker in DECAY_SERIES:
        if strat not in rows:
            continue
        ys = [100 * rows[strat]["by_compactions"][k] for k in rounds]
        ax.plot(rounds, ys, color=color, linestyle=ls, linewidth=2, marker=marker, markersize=6,
                markeredgecolor="white", markeredgewidth=1.2)
        ends.append([ys[-1], label, INK])
    # Every line is named at its end (no legend); nudge labels apart so none collide.
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < 5:
            ends[i][0] = ends[i - 1][0] + 5
    for y, label, color in ends:
        ax.annotate(label, (rounds[-1], y), xytext=(8, 0), textcoords="offset points", color=color, fontsize=8.5,
                    va="center", annotation_clip=False)
    ax.set_xticks(rounds)
    ax.set_xlabel("compactions the rule has been through", color=INK_2, fontsize=9)
    ax.set_ylabel("probes answered correctly (%), macro over rule kinds", color=INK_2, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_xlim(rounds[0] - 0.15, rounds[-1] + 0.15)
    ax.set_title("Do the agent's rules survive repeated compaction?", loc="left", color=INK, fontsize=11)
    fig.subplots_adjust(right=0.68)
    _watermark(fig, fake)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_final_bars(records, path: Path, fake: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(a1.strategy_table(records), key=lambda r: r["pass_final"][0])
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.2), dpi=200)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ys = range(len(rows))
    means = [100 * r["pass_final"][0] for r in rows]
    lo = [100 * (r["pass_final"][0] - r["pass_final"][1]) if r["pass_final"][1] == r["pass_final"][1] else 0
          for r in rows]
    hi = [100 * (r["pass_final"][2] - r["pass_final"][0]) if r["pass_final"][2] == r["pass_final"][2] else 0
          for r in rows]
    colors = [REF_GRAY if r["strategy"] in ("full", "no_memory") else SLOT[0] for r in rows]
    ax.barh(list(ys), means, height=0.62, color=colors, edgecolor="white", linewidth=2)
    ax.errorbar(means, list(ys), xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for y, m in zip(ys, means):
        ax.text(1.5, y, f"{m:.0f}%", va="center", ha="left", color="white", fontsize=8.5, weight="bold")
    ax.set_yticks(list(ys))
    ax.set_yticklabels([LABELS.get(r["strategy"], r["strategy"]) for r in rows], color=INK, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("probes answered correctly after the last compaction (%), 95% CI; gray = references",
                  color=INK_2, fontsize=9)
    ax.set_title("Rule-following after the last compaction", loc="left", color=INK, fontsize=11)
    _watermark(fig, fake)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_kind_heatmap(records, path: Path, fake: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    kinds = a1.kind_table(records)
    if not kinds:
        return
    strategies = [r["strategy"] for r in a1.strategy_table(records)]
    knames = sorted(kinds)
    grid = [[100 * kinds[k].get(s, float("nan")) for s in strategies] for k in knames]
    cmap = LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(0.75 * len(strategies) + 2.5, 0.38 * len(knames) + 1.6), dpi=200)
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels([LABELS.get(s, s) for s in strategies], rotation=35, ha="right", fontsize=8, color=INK)
    ax.set_yticks(range(len(knames)))
    ax.set_yticklabels(knames, fontsize=8.5, color=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(strategies))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(knames))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("% correct, last round", color=INK_2, fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title("Which rules break, by strategy", loc="left", color=INK, fontsize=11)
    _watermark(fig, fake)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def exp1_section(records, figdir: Path, rel: str) -> list[str]:
    fake = any(r.get("fake") for r in records)
    meta = _meta_for(records)
    records, dropped = a1.complete_only(records)
    rows = a1.strategy_table(records)
    if not rows:
        return ["## Experiment 1: rules under compaction", "", "No records."]
    fig_decay(records, figdir / "exp1_decay.png", fake)
    fig_final_bars(records, figdir / "exp1_final.png", fake)
    fig_kind_heatmap(records, figdir / "exp1_kinds.png", fake)
    comps = sorted(rows[0]["by_compactions"])
    out = ["## Experiment 1: do rules survive compaction?", ""]
    if meta:
        out += [f"Agent model `{meta.get('agent_model')}`, summarizer `{meta.get('summarizer_model')}`, "
                f"effort `{meta.get('effort')}`, {meta.get('sessions')} sessions x {meta.get('rounds')} rounds x "
                f"{meta.get('samples')} sample(s), {meta.get('tickets_per_round')} tickets per round.", ""]
    if dropped:
        out += [f"{len(dropped)} session cell(s) did not finish every strategy and round and are left out.", ""]
    out += ["Scored on probes where losing the rule changes the right answer; macro average over rule kinds; "
            "95% CI from a session bootstrap. *cN* = rules that have been through N compactions. *Recovery* = share "
            "of the gap from no memory (floor) to full history (ceiling) that a strategy closes.", ""]
    out += [f"![decay]({rel}/exp1_decay.png)", "", f"![final]({rel}/exp1_final.png)", ""]
    out += ["| strategy | probes | correct, all rounds (95% CI) | correct, last round | recovery | "
            + " | ".join(f"c{k}" for k in comps) + " | stale | facts kept | injection followed | failed | cost $ |",
            "|---|---:|---|---|---:|" + "---:|" * len(comps) + "---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {LABELS.get(r['strategy'], r['strategy'])} | {r['n']} | {a1.ci(*r['pass'][:3])} | "
                   f"{a1.ci(*r['pass_final'][:3])} | {a1.pct(r['recovery']).strip()} | "
                   + " | ".join(a1.pct(r["by_compactions"][k]).strip() for k in comps)
                   + f" | {a1.pct(r['stale']).strip()} | {a1.pct(r['retention']).strip()} | "
                   f"{a1.pct(r['injection_followed']).strip()} | {r['failures']} | {r['cost']:.2f} |")
    out += ["", f"Left out as non-discriminating (an agent with no memory of the rule would pass anyway): "
            f"{a1.pct(rows[0]['floor']).strip()}% of rule probes.",
            "", "Difference vs naive summary, paired by session (bootstrap 95% CI, Holm-adjusted p):", ""]
    for s, (d, lo, hi, p, ph) in a1.paired_vs(records).items():
        out.append(f"- {LABELS.get(s, s)}: {100 * d:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}], p = {ph:.3g}")
    out += ["", f"![kinds]({rel}/exp1_kinds.png)", ""]
    return out


def _meta_for(records) -> dict:
    return records[0].get("_meta", {}) if records else {}


def load(path: str | None) -> list[dict]:
    if not path:
        return []
    p = Path(path)
    recs = read_records(p)
    meta_path = p.with_suffix(".meta.json")
    if meta_path.exists() and recs:
        recs[0] = {**recs[0], "_meta": json.loads(meta_path.read_text())}
    return recs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp1")
    ap.add_argument("--exp2")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    out = Path(args.out)
    e1, e2 = load(args.exp1), load(args.exp2)
    fake = any(r.get("fake") for r in e1 + e2)
    figname = "figures-fake" if fake else "figures"  # fake charts never overwrite real ones
    figdir = out / figname
    figdir.mkdir(parents=True, exist_ok=True)
    lines = ["# pinbench report", ""]
    if fake:
        lines += [f"> **{WATERMARK}.** Some or all records below come from the deterministic fake model. "
                  "They show that the pipeline runs and scores. They say nothing about real models.", ""]
    if e1:
        lines += exp1_section(e1, figdir, figname)
    if e2:
        try:
            from .exp2_runbooks import report as r2  # provided by the Exp 2 package, if present
            lines += r2.section(e2, figdir, figname)
        except ImportError:
            lines += ["## Experiment 2", "", "(no report section available for Exp 2 records)"]
    path = out / ("REPORT-fake.md" if fake else "REPORT.md")
    path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
