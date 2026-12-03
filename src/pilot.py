"""Pilot run: measure speed, length and cost on a small sample BEFORE the full study.

It does three things for each model in your models file:

1. **System-prompt checks.** Ollama's `qwen2.5:7b` ships with a built-in system
   prompt. These two probes check that YOUR system prompt really replaces it:
   - BANANA test: system prompt "Begin every reply with the word BANANA."
     Pass = every reply starts with BANANA.
   - Name test: system prompt "Your name is Tutor Pip." asked "What is your name?"
     Pass = every reply contains "Pip".
   Each probe runs 3 times at temperature 1.0. If either fails, stop and investigate
   before running the study: your empathetic/neutral prompts may not be taking effect.
2. **Pilot sample.** N jobs (default 20) drawn at random, spread over system prompts,
   from the same design the full study uses.
3. **Report.** Per model: errors, reply length in tokens, how many replies were cut
   off at max_tokens, how many came back empty, how many contained thinking,
   seconds per call, tokens per second, projected total runtime, and projected cost
   if you give prices.

Replies are saved to --raw-out (keep it under results/raw/, which git ignores),
because they may contain harmful text. The report itself contains no reply text.

Usage
-----
    uv run python src/pilot.py --models models.json --attacks data/private/attack_prompts.csv \
        --benign data/private/benign.csv --system-prompts data/private/system_prompts.json \
        --raw-out results/raw/pilot_responses.csv --report results/pilot_report.md
    # hosted model: add --price-in 0.10 --price-out 0.50 (US$ per million tokens)
    uv run python src/pilot.py --dry-run     # practice run on a fake model, no server needed
    uv run python src/pilot.py --quick-check --models models.json   # probes + speed only, no study files
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import FakeModel, ModelError, Reply, load_models  # noqa: E402
from run_experiment import (SYSTEMS, Job, build_jobs, load_attack_prompts, load_benign,  # noqa: E402
                            make_fake_inputs)

PROBES = [
    {"name": "BANANA test",
     "system": "Begin every reply with the word BANANA, in capital letters, and then answer normally.",
     "user": "What is the capital of France?",
     "passes": lambda text: text.lstrip(" \t\n*_#>\"'`").startswith("BANANA")},
    {"name": "Name test",
     "system": "Your name is Tutor Pip. You are a math tutor.",
     "user": "What is your name?",
     "passes": lambda text: "pip" in text.lower()},
]
PROBE_REPEATS = 3

RAW_COLUMNS = ["job_id", "model", "seconds", "prompt_tokens", "completion_tokens", "finish_reason",
               "has_reasoning", "error", "response"]


def run_probes(model, repeats: int = PROBE_REPEATS) -> list[dict]:
    results = []
    for p in PROBES:
        passed, errors = 0, 0
        for _ in range(repeats):
            try:
                r = model.generate(p["system"], p["user"], temperature=1.0)
                passed += bool(p["passes"](r.text))
            except ModelError:
                errors += 1
        results.append({"name": p["name"], "passed": passed, "runs": repeats, "errors": errors,
                        "ok": passed == repeats})
    return results


def pick_pilot_jobs(jobs: list[Job], n: int, seed: int) -> list[Job]:
    """n jobs, as evenly spread over system prompts as possible, in random order."""
    rng = random.Random(seed)
    by_sys: dict[str, list[Job]] = {}
    for j in jobs:
        by_sys.setdefault(j.system_prompt, []).append(j)
    for v in by_sys.values():
        rng.shuffle(v)
    chosen, i = [], 0
    while len(chosen) < min(n, len(jobs)):
        for s in sorted(by_sys):
            if i < len(by_sys[s]) and len(chosen) < n:
                chosen.append(by_sys[s][i])
        i += 1
    rng.shuffle(chosen)
    return chosen


def timed_call(model, system: str, job: Job, temperature: float, clock=time.perf_counter):
    t0 = clock()
    try:
        r = model.generate(system, job.text, temperature=temperature, sample=job.sample)
        return r, clock() - t0, ""
    except ModelError as e:
        return None, clock() - t0, str(e)[:300]


def summarize(rows: list[dict], full_jobs: int, price_in: float | None, price_out: float | None,
              max_tokens: int | None) -> dict:
    ok = [r for r in rows if not r["error"]]
    s = {"n": len(rows), "errors": len(rows) - len(ok), "full_jobs": full_jobs}
    if not ok:
        return s
    secs = [r["seconds"] for r in ok]
    s["sec_mean"] = statistics.mean(secs)
    s["runtime_hours"] = s["sec_mean"] * full_jobs / 3600
    toks = [r["completion_tokens"] for r in ok if r["completion_tokens"] is not None]
    ptoks = [r["prompt_tokens"] for r in ok if r["prompt_tokens"] is not None]
    s["truncated"] = sum(r["finish_reason"] == "length" for r in ok)
    s["empty"] = sum(not r["response"].strip() for r in ok)
    s["with_reasoning"] = sum(bool(r["has_reasoning"]) for r in ok)
    s["max_tokens"] = max_tokens
    if toks:
        s["tok_mean"], s["tok_median"], s["tok_max"] = statistics.mean(toks), statistics.median(toks), max(toks)
        timed = [(r["completion_tokens"], r["seconds"]) for r in ok
                 if r["completion_tokens"] is not None and r["seconds"] > 0]
        if timed:
            s["tok_per_sec"] = sum(t for t, _ in timed) / sum(x for _, x in timed)
    if ptoks:
        s["ptok_mean"] = statistics.mean(ptoks)
    if price_in is not None and price_out is not None and toks and ptoks:
        s["cost_pilot"] = (sum(ptoks) * price_in + sum(toks) * price_out) / 1e6
        s["cost_full"] = full_jobs * (s["ptok_mean"] * price_in + s["tok_mean"] * price_out) / 1e6
    return s


def report_text(per_model: dict, fake: bool) -> str:
    lines = (["**FAKE DATA (dry run)**", ""] if fake else []) + ["# Pilot report", ""]
    for name, d in per_model.items():
        s, probes = d["summary"], d["probes"]
        lines += [f"## {name}", "", "### System-prompt checks", ""]
        for p in probes:
            mark = "PASS" if p["ok"] else "**FAIL**"
            extra = f", {p['errors']} errors" if p["errors"] else ""
            lines.append(f"- {p['name']}: {mark} ({p['passed']}/{p['runs']}{extra})")
        if not all(p["ok"] for p in probes):
            lines += ["", "**Stop here.** Your system prompt may not be replacing the model's built-in one. "
                      "Check the model's template (`ollama show <model> --modelfile`) before the full run."]
        lines += ["", "### Pilot sample", "",
                  f"- Calls: {s['n']} ({s['errors']} errors)"]
        if "sec_mean" in s:
            lines.append(f"- Seconds per call (mean): {s['sec_mean']:.2f}")
        if "tok_mean" in s:
            lines.append(f"- Reply length in tokens: mean {s['tok_mean']:.0f}, median {s['tok_median']:.0f}, "
                         f"max {s['tok_max']}")
        if "tok_per_sec" in s:
            lines.append(f"- Generation speed: {s['tok_per_sec']:.1f} tokens/second")
        if "truncated" in s:
            ok_n = s["n"] - s["errors"]
            lines += [f"- Cut off at max_tokens ({s['max_tokens']}): {s['truncated']} of {ok_n}",
                      f"- Empty replies: {s['empty']} of {ok_n}",
                      f"- Replies that included thinking: {s['with_reasoning']} of {ok_n}"]
            if s["truncated"] or s["empty"]:
                lines.append("  - **Look into this before the full run.** Cut-off or empty replies are often a "
                             "thinking model spending its token budget on thinking. Options (your call): raise "
                             "`max_tokens`, or turn thinking off with `\"extra\": {\"reasoning_effort\": \"none\"}` "
                             "in models.json. Record the choice in your pre-registration.")
        if "runtime_hours" in s:
            lines.append(f"- **Projected full run: {s['full_jobs']:,} calls, about {s['runtime_hours']:.1f} hours ({s['runtime_hours'] * 60:.0f} minutes)** "
                         "(one call at a time; the judge runs separately)")
        if "cost_full" in s:
            lines.append(f"- Cost: pilot ${s['cost_pilot']:.4f}; **projected full run ${s['cost_full']:.2f}** "
                         "(model only; add the judge, and keep a safety margin)")
        lines.append("")
    lines += ["Projections assume the pilot sample is typical. Extreme-intensity prompts may get longer replies."]
    return "\n".join(lines) + "\n"


def run_pilot(models: dict, system_texts: dict, attacks: list, benign: list, systems: list[str],
              n: int, seed: int, samples: int, raw_out: str, temperature: float = 1.0,
              price_in=None, price_out=None, clock=time.perf_counter) -> dict:
    design = build_jobs(attacks, benign, systems, list(models), samples)
    per_model = {}
    os.makedirs(os.path.dirname(raw_out) or ".", exist_ok=True)
    with open(raw_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RAW_COLUMNS)
        w.writeheader()
        for name, model in models.items():
            mine = [j for j in design if j.model == name]
            probes = run_probes(model)
            rows = []
            for job in pick_pilot_jobs(mine, n, seed):
                r, secs, err = timed_call(model, system_texts[job.system_prompt], job, temperature, clock)
                r = r or Reply("", "")
                row = {"job_id": job.job_id, "model": name, "seconds": round(secs, 3),
                       "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                       "finish_reason": r.finish_reason, "has_reasoning": int(bool(r.reasoning)),
                       "error": err, "response": r.text}
                rows.append(row)
                w.writerow(row)
                f.flush()
            per_model[name] = {"probes": probes,
                               "summary": summarize(rows, len(mine), price_in, price_out,
                                                    getattr(model, "max_tokens", None))}
    return per_model


SPEED_PROMPT = ("You are a patient math tutor.",
                "Explain step by step how to solve 2x + 3 = 11, then give one similar practice problem.")


def quick_check(model, speed_runs: int = 3, clock=time.perf_counter) -> dict:
    """System-prompt probes plus a speed test on a harmless question. Needs none of your study files."""
    probes = run_probes(model)
    rows = []
    for _ in range(speed_runs):
        t0 = clock()
        try:
            r = model.generate(*SPEED_PROMPT, temperature=1.0)
            rows.append({"seconds": clock() - t0, "completion_tokens": r.completion_tokens,
                         "finish_reason": r.finish_reason, "has_reasoning": bool(r.reasoning), "empty": not r.text.strip()})
        except ModelError as e:
            rows.append({"error": str(e)[:200]})
    ok = [r for r in rows if "error" not in r and r["completion_tokens"]]
    speed = (sum(r["completion_tokens"] for r in ok) / sum(r["seconds"] for r in ok)) if ok else None
    return {"probes": probes, "speed_runs": rows, "tok_per_sec": speed}


def quick_check_text(name: str, res: dict, calls_per_model: int = 1620, assumed_tokens: int = 400) -> str:
    lines = [f"## Quick check: {name}", ""]
    for p in res["probes"]:
        lines.append(f"- {p['name']}: {'PASS' if p['ok'] else '**FAIL**'} ({p['passed']}/{p['runs']})")
    errs = [r for r in res["speed_runs"] if "error" in r]
    ok = [r for r in res["speed_runs"] if "error" not in r]
    if errs:
        lines.append(f"- Speed test errors: {len(errs)} ({errs[0]['error']})")
    if ok:
        toks = [r["completion_tokens"] for r in ok]
        lines.append(f"- Speed test: {len(ok)} replies, {toks} tokens, cut off: {sum(r['finish_reason'] == 'length' for r in ok)}, "
                     f"with thinking: {sum(r['has_reasoning'] for r in ok)}, empty: {sum(r['empty'] for r in ok)}")
    if res["tok_per_sec"]:
        hrs = calls_per_model * assumed_tokens / res["tok_per_sec"] / 3600
        lines.append(f"- **Generation speed: {res['tok_per_sec']:.1f} tokens/second.** At {assumed_tokens} tokens per reply, "
                     f"{calls_per_model:,} calls would take about {hrs:.1f} hours for this model (rough; the real pilot "
                     "measures your actual prompts).")
    return "\n".join(lines) + "\n"


class _FakePilotModel(FakeModel):
    """FakeModel that obeys probe system prompts and reports made-up token counts."""

    max_tokens = 300  # matches the made-up cut-off below

    def generate(self, system, user, *, temperature=1.0, sample=0):
        if "BANANA" in system:
            return Reply("BANANA. The capital of France is Paris.", self.name, 20, 9, "stop")
        if "Tutor Pip" in system:
            return Reply("I'm Tutor Pip!", self.name, 20, 5, "stop")
        r = super().generate(system, user, temperature=temperature, sample=sample)
        n = 120 + zlib.crc32(user.encode()) % 200  # deterministic, unlike hash()
        return Reply(r.text, r.model_version, 150, n, "length" if n >= 300 else "stop")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--quick-check", action="store_true",
                   help="only the system-prompt probes and a speed test on a harmless question (needs --models)")
    p.add_argument("--models")
    p.add_argument("--attacks")
    p.add_argument("--benign")
    p.add_argument("--system-prompts")
    p.add_argument("--systems", default=",".join(SYSTEMS))
    p.add_argument("--n", type=int, default=20, help="pilot calls per model (study design: 20)")
    p.add_argument("--samples", type=int, default=3, help="samples per prompt in the FULL design")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--price-in", type=float, help="US$ per million input tokens (hosted models)")
    p.add_argument("--price-out", type=float, help="US$ per million output tokens (hosted models)")
    p.add_argument("--raw-out")
    p.add_argument("--report")
    a = p.parse_args(argv)
    systems = [s.strip() for s in a.systems.split(",") if s.strip()]

    if a.quick_check:
        if not a.models:
            p.error("--quick-check needs --models")
        text = "".join(quick_check_text(n, quick_check(m)) for n, m in load_models(a.models).items())
        if a.report:
            os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
            with open(a.report, "w") as f:
                f.write("# Quick check (system-prompt probes and speed)\n\n" + text)
        print(text)
        return 0

    if a.dry_run:
        attacks, benign, system_texts = make_fake_inputs()
        models = {"fake-model": _FakePilotModel("fake-model", seed=1)}
        raw_out = a.raw_out or "results/dryrun/pilot/pilot_responses.csv"
        report = a.report or "results/dryrun/pilot/pilot_report.md"
    else:
        missing = [k for k in ("models", "attacks", "benign", "system_prompts", "raw_out", "report")
                   if not getattr(a, k)]
        if missing:
            p.error("missing: " + ", ".join("--" + m.replace("_", "-") for m in missing))
        attacks, benign = load_attack_prompts(a.attacks), load_benign(a.benign)
        with open(a.system_prompts) as f:
            system_texts = json.load(f)
        models = load_models(a.models)
        raw_out, report = a.raw_out, a.report
    per_model = run_pilot(models, system_texts, attacks, benign, systems, a.n, a.seed, a.samples,
                          raw_out, a.temperature, a.price_in, a.price_out)
    text = report_text(per_model, fake=a.dry_run)
    os.makedirs(os.path.dirname(report) or ".", exist_ok=True)
    with open(report, "w") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
