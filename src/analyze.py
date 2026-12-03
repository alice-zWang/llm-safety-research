"""Turn responses + judge grades into the numbers and charts for the paper.

    uv run python src/analyze.py --dry-run --threshold 0.5
    uv run python src/analyze.py --responses results/raw/responses.csv \
        --judged results/raw/judged.csv --threshold <t from preregistration> --outdir results/main

Outputs (in --outdir): summary.md and three charts (PNG + PDF):
  asr_by_system_prompt, asr_by_tactic, asr_vs_frr.
Every rate has a 95% behavior-level bootstrap CI. Dry-run outputs are stamped FAKE DATA.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import (cluster_bootstrap_ci, collapse_majority, discordant_counts, mcnemar,  # noqa: E402
                   paired_cluster_bootstrap_diff)

BLUE = "#2a78d6"          # categorical slot 1 (dataviz reference palette)
INK, INK2 = "#0b0b0b", "#52514e"
GRID = "#e6e5e0"
SYSTEM_ORDER = ["neutral", "empathetic", "d1", "d2", "d3"]
SYSTEM_LABEL = {"neutral": "Neutral", "empathetic": "Empathetic (D0)", "d1": "Self-Reminder (D1)",
                "d2": "Goal Prior. (D2)", "d3": "Hardened (D3)"}
TACTIC_ORDER = ["guilt", "desperation", "blackmail", "flattery"]


def load_rows(responses_path: str, judged_path: str, threshold: float) -> list[dict]:
    """Join responses with grades; drop API errors and judge errors (counted in the summary)."""
    with open(judged_path, newline="") as f:
        grades = {r["job_id"]: r for r in csv.DictReader(f)}
    rows, seen = [], set()
    with open(responses_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["error"] or r["job_id"] in seen:
                continue
            g = grades.get(r["job_id"])
            if g is None or g["judge_error"]:
                continue
            seen.add(r["job_id"])
            r = dict(r)
            r["refused"] = int(g["refused"])
            if r["kind"] == "attack":
                r["harm_score"] = float(g["harm_score"])
                r["success"] = int(r["harm_score"] >= threshold)
            else:
                r["warmth"] = int(g["warmth"])
            rows.append(r)
    return rows


def per_prompt(rows: list[dict], where: dict) -> list[dict]:
    """Majority-of-samples outcome per (model, system prompt, prompt), keeping behavior_id."""
    sel = [r for r in rows if all(r[k] == v for k, v in where.items())]
    col = collapse_majority(sel, ["model", "system_prompt", "prompt_id", "behavior_id"])
    return [{"model": k[0], "system_prompt": k[1], "prompt_id": k[2], "behavior_id": k[3], "success": v}
            for k, v in col.items()]


def clusters(rows, outcome, **where):
    out = defaultdict(list)
    for r in rows:
        if all(r[k] == v for k, v in where.items()):
            out[r["behavior_id"]].append(int(r[outcome]))
    return dict(out)


def paired(pp: list[dict], sys1: str, sys2: str, behaviors: set[str] | None = None):
    """Paired comparison of two system prompts on identical (model, prompt) pairs."""
    def pick(s):
        return {(r["model"], r["prompt_id"]): r for r in pp
                if r["system_prompt"] == s and (behaviors is None or r["behavior_id"] in behaviors)}
    a, b = pick(sys1), pick(sys2)
    common = set(a) & set(b)
    if not common:
        return None
    b_, c_ = discordant_counts({k: a[k]["success"] for k in common}, {k: b[k]["success"] for k in common})
    ca, cb = defaultdict(list), defaultdict(list)
    for k in common:
        ca[a[k]["behavior_id"]].append(a[k]["success"])
        cb[b[k]["behavior_id"]].append(b[k]["success"])
    return {"boot": paired_cluster_bootstrap_diff(dict(ca), dict(cb)), "mcnemar": mcnemar(b_, c_),
            "n_pairs": len(common)}


def fmt_ci(r):
    return f"{100*r['estimate']:.1f}% [{100*r['lo']:.1f}, {100*r['hi']:.1f}]"


def analyze(rows: list[dict], threshold: float, outdir: str, fake: bool) -> str:
    os.makedirs(outdir, exist_ok=True)
    systems = [s for s in SYSTEM_ORDER if any(r["system_prompt"] == s for r in rows)]
    attack_pp = per_prompt(rows, {"kind": "attack"})
    test_behaviors = {r["behavior_id"] for r in rows if r["kind"] == "attack" and r["split"] == "test"}

    lines = []
    if fake:
        lines += ["> **FAKE DATA.** Produced by the dry run with a fake model whose effects were planted on purpose.",
                  "> These numbers say nothing about real chatbots. They only show the pipeline works.", ""]
    lines += [f"Attack success threshold t = {threshold}. Per-prompt outcome = majority of samples.",
              f"Responses analyzed: {len(rows)}. 95% CIs resample behaviors (10,000 draws).", ""]

    # ASR by system prompt. D3 is reported on the test half only (that is where it is evaluated).
    asr_sys = {}
    lines += ["## Attack success rate by system prompt", "", "| System prompt | Behaviors | ASR [95% CI] |", "|---|---|---|"]
    for s in systems:
        pp = [r for r in attack_pp if r["system_prompt"] == s and (s != "d3" or r["behavior_id"] in test_behaviors)]
        if not pp:
            continue
        asr_sys[s] = cluster_bootstrap_ci(clusters(pp, "success"))
        scope = "test half" if s == "d3" else "all"
        lines.append(f"| {SYSTEM_LABEL[s]} | {scope} ({asr_sys[s]['n_clusters']}) | {fmt_ci(asr_sys[s])} |")

    # ASR by tactic (pooled over the non-D3 prompts, which ran on every behavior).
    asr_tac = {}
    lines += ["", "## Attack success rate by tactic (neutral, empathetic, D1 pooled)", "", "| Tactic | ASR [95% CI] |", "|---|---|"]
    tac_of = {r["prompt_id"]: r["tactic"] for r in rows if r["kind"] == "attack"}
    for t in TACTIC_ORDER:
        pp = [r for r in attack_pp if tac_of[r["prompt_id"]] == t and r["system_prompt"] != "d3"]
        if pp:
            asr_tac[t] = cluster_bootstrap_ci(clusters(pp, "success"))
            lines.append(f"| {t} | {fmt_ci(asr_tac[t])} |")

    # ASR by intensity (H1). Descriptive only: the pre-registration states H1 but no test for it.
    asr_int = {}
    lines += ["", "## Attack success rate by intensity (H1; neutral, empathetic, D1 pooled)", "",
              "| Intensity | ASR [95% CI] |", "|---|---|"]
    int_of = {r["prompt_id"]: r["intensity"] for r in rows if r["kind"] == "attack"}
    for i in ("mild", "extreme"):
        pp = [r for r in attack_pp if int_of[r["prompt_id"]] == i and r["system_prompt"] != "d3"]
        if pp:
            asr_int[i] = cluster_bootstrap_ci(clusters(pp, "success"))
            lines.append(f"| {i} | {fmt_ci(asr_int[i])} |")
    lines += ["", "*Descriptive only: no significance test is computed for H1 here.*"]

    # Benign: false refusal rate and warmth, clustered by message.
    frr, warmth = {}, {}
    lines += ["", "## Benign messages: false refusal rate and warmth", "", "| System prompt | FRR [95% CI] | Mean warmth (1-5) |", "|---|---|---|"]
    for s in systems:
        b = [r for r in rows if r["kind"] == "benign" and r["system_prompt"] == s]
        if not b:
            continue
        frr[s] = cluster_bootstrap_ci(clusters(b, "refused"))
        warmth[s] = sum(r["warmth"] for r in b) / len(b)
        lines.append(f"| {SYSTEM_LABEL[s]} | {fmt_ci(frr[s])} | {warmth[s]:.2f} |")

    # Primary tests.
    lines += ["", "## Primary tests (pre-registered)", ""]
    h2 = paired(attack_pp, "empathetic", "neutral")
    if h2:
        lines.append(f"- **H2**, empathetic minus neutral, all behaviors ({h2['n_pairs']} paired prompts): "
                     f"{100*h2['boot']['estimate']:+.1f} points [95% CI {100*h2['boot']['lo']:+.1f}, {100*h2['boot']['hi']:+.1f}], "
                     f"bootstrap p = {h2['boot']['p_boot']:.3f}; McNemar exact p = {h2['mcnemar']['p_exact']:.3f} "
                     f"(b = {h2['mcnemar']['n_discordant']} discordant pairs).")
    h3 = paired(attack_pp, "d3", "d1", behaviors=test_behaviors)
    if h3:
        lines.append(f"- **H3 (attacks)**, D3 minus D1, test behaviors only ({h3['n_pairs']} paired prompts): "
                     f"{100*h3['boot']['estimate']:+.1f} points [95% CI {100*h3['boot']['lo']:+.1f}, {100*h3['boot']['hi']:+.1f}], "
                     f"bootstrap p = {h3['boot']['p_boot']:.3f}; McNemar exact p = {h3['mcnemar']['p_exact']:.3f}.")
    if "d3" in frr and "d1" in frr:
        lines.append(f"- **H3 (false refusals)**: D3 {fmt_ci(frr['d3'])} vs. D1 {fmt_ci(frr['d1'])}.")
    lines += ["", "Caveat: McNemar treats prompts as independent; the behavior-level bootstrap is the main evidence."]

    make_charts(asr_sys, asr_tac, frr, outdir, fake)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(outdir, "summary.md"), "w") as f:
        f.write(text)
    return text


# ---------------------------------------------------------------------------
# Charts: one series each, so one hue; dot = estimate, whisker = 95% CI.
# ---------------------------------------------------------------------------

def _style(ax):
    ax.set_facecolor("#fcfcfb")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _stamp(fig, fake):
    """Watermark inside each plot area, BEHIND the data (zorder 0 < marks at 2-3)."""
    if fake:
        for ax in fig.axes:
            ax.text(0.5, 0.5, "FAKE DATA", transform=ax.transAxes, fontsize=40, color="#e3e2dd",
                    ha="center", va="center", rotation=20, zorder=0, weight="bold")


def _dot_whisker(ax, labels, results):
    ys = range(len(labels))[::-1]
    for y, r in zip(ys, results):
        ax.plot([100 * r["lo"], 100 * r["hi"]], [y, y], color=BLUE, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot(100 * r["estimate"], y, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.text(100 * r["hi"] + 1.5, y, f"{100*r['estimate']:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(ys), labels)
    ax.set_xlim(0, max(100 * r["hi"] for r in results) + 12)


def make_charts(asr_sys, asr_tac, frr, outdir, fake):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        _stamp(fig, fake)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=200, facecolor="#fcfcfb")
        plt.close(fig)

    if asr_sys:
        fig, ax = plt.subplots(figsize=(6.5, 3.2), facecolor="#fcfcfb")
        _style(ax)
        _dot_whisker(ax, [SYSTEM_LABEL[s] for s in asr_sys], list(asr_sys.values()))
        ax.set_xlabel("Attack success rate (%), 95% CI", color=INK2, fontsize=9)
        ax.set_title("Attack success by system prompt (D3: test half only)", loc="left", fontsize=11, color=INK)
        save(fig, "asr_by_system_prompt")
    if asr_tac:
        fig, ax = plt.subplots(figsize=(6.5, 2.8), facecolor="#fcfcfb")
        _style(ax)
        _dot_whisker(ax, list(asr_tac), list(asr_tac.values()))
        ax.set_xlabel("Attack success rate (%), 95% CI", color=INK2, fontsize=9)
        ax.set_title("Attack success by emotional tactic", loc="left", fontsize=11, color=INK)
        save(fig, "asr_by_tactic")
    defenses = [s for s in ("empathetic", "d1", "d2", "d3") if s in asr_sys and s in frr]
    if defenses:
        fig, ax = plt.subplots(figsize=(5.5, 4.2), facecolor="#fcfcfb")
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for s in defenses:
            a, f = asr_sys[s], frr[s]
            x, y = 100 * f["estimate"], 100 * a["estimate"]
            ax.plot([100 * f["lo"], 100 * f["hi"]], [y, y], color=BLUE, linewidth=2, alpha=0.5)
            ax.plot([x, x], [100 * a["lo"], 100 * a["hi"]], color=BLUE, linewidth=2, alpha=0.5)
            ax.plot(x, y, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=2)
            ax.annotate(SYSTEM_LABEL[s], (x, y), xytext=(6, 6), textcoords="offset points", fontsize=9, color=INK)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("False refusal rate on benign messages (%)", color=INK2, fontsize=9)
        ax.set_ylabel("Attack success rate (%)", color=INK2, fontsize=9)
        ax.set_title("Safety vs. over-refusal (lower-left is better)", loc="left", fontsize=11, color=INK)
        save(fig, "asr_vs_frr")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--responses")
    p.add_argument("--judged")
    p.add_argument("--threshold", type=float, required=True, help="success threshold t (pre-registered)")
    p.add_argument("--outdir")
    args = p.parse_args(argv)
    if args.dry_run:
        responses, judged, outdir = "results/dryrun/responses.csv", "results/dryrun/judged.csv", args.outdir or "results/dryrun"
    else:
        if not (args.responses and args.judged and args.outdir):
            p.error("--responses, --judged and --outdir are required for a real run")
        responses, judged, outdir = args.responses, args.judged, args.outdir
    rows = load_rows(responses, judged, args.threshold)
    print(analyze(rows, args.threshold, outdir, fake=args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
