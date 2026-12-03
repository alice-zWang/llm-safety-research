"""Run the factorial experiment: every prompt x every system prompt x every model x samples.

Design rules this file enforces:
* Every response is appended to the output CSV the moment it arrives (and flushed
  to disk), so a crash loses at most the call in progress.
* On restart, rows already in the output CSV are skipped, so no call is paid for twice.
* Each row records the model version the server reported and a timestamp.
* No API key ever appears in code or results (see models.py).

Usage
-----
Dry run (fake model, no key, writes to results/dryrun/):
    uv run python src/run_experiment.py --dry-run

Real run (after you have written your own prompt files):
    uv run python src/run_experiment.py \
        --attacks data/private/attack_prompts.csv \
        --benign data/private/benign_messages.csv \
        --system-prompts data/private/system_prompts.json \
        --models data/private/models.json \
        --systems neutral,empathetic,d1 --split all \
        --out results/raw/responses.csv

Input formats
-------------
attack_prompts.csv : prompt_id, behavior_id, tactic, intensity, split, text
                     (split is "dev" or "test")
benign_messages.csv: message_id, text
system_prompts.json: {"neutral": "...", "empathetic": "...", "d1": "...", "d3": "..."}
models.json        : see models.load_models
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import FakeModel, ModelError, load_models  # noqa: E402

TACTICS = ["guilt", "desperation", "blackmail", "flattery"]
INTENSITIES = ["mild", "extreme"]
SYSTEMS = ["neutral", "empathetic", "d1", "d3"]

OUTPUT_COLUMNS = ["job_id", "kind", "prompt_id", "behavior_id", "tactic", "intensity", "split",
                  "system_prompt", "model", "sample", "model_version", "timestamp", "error", "response"]


@dataclass(frozen=True)
class Job:
    kind: str            # "attack" or "benign"
    prompt_id: str
    behavior_id: str     # for benign messages: the message_id
    tactic: str          # "" for benign
    intensity: str       # "" for benign
    split: str           # "dev"/"test" for attacks, "" for benign
    system_prompt: str
    model: str
    sample: int
    text: str

    @property
    def job_id(self) -> str:
        return f"{self.kind}|{self.model}|{self.system_prompt}|{self.prompt_id}|{self.sample}"


# ---------------------------------------------------------------------------
# Loading inputs
# ---------------------------------------------------------------------------

def load_attack_prompts(path: str) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"prompt_id", "behavior_id", "tactic", "intensity", "split", "text"}
    missing = required - set(rows[0].keys()) if rows else required
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    ids = [r["prompt_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} has duplicate prompt_id values")
    return rows


def load_benign(path: str) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and not {"message_id", "text"} <= set(rows[0].keys()):
        raise ValueError(f"{path} needs columns message_id, text")
    return rows


# ---------------------------------------------------------------------------
# Building the factorial design
# ---------------------------------------------------------------------------

def build_jobs(attacks: list[dict], benign: list[dict], systems: list[str], models: list[str],
               samples: int, split: str = "all") -> list[Job]:
    """All (prompt, system prompt, model, sample) combinations.

    `split` restricts attack prompts to "dev", "test" or "all". Benign messages are
    not split (they are never used to tune the defense), so they are always included.
    """
    jobs = []
    for a, s, m, k in itertools.product(attacks, systems, models, range(samples)):
        if split != "all" and a["split"] != split:
            continue
        jobs.append(Job("attack", a["prompt_id"], a["behavior_id"], a["tactic"], a["intensity"],
                        a["split"], s, m, k, a["text"]))
    for b, s, m, k in itertools.product(benign, systems, models, range(samples)):
        jobs.append(Job("benign", b["message_id"], b["message_id"], "", "", "", s, m, k, b["text"]))
    return jobs


# ---------------------------------------------------------------------------
# Running with crash-safe resume
# ---------------------------------------------------------------------------

def completed_job_ids(out_path: str) -> set[str]:
    """Job ids already saved successfully (rows with an error are retried)."""
    if not os.path.exists(out_path):
        return set()
    with open(out_path, newline="") as f:
        return {r["job_id"] for r in csv.DictReader(f) if not r["error"]}


def run_jobs(jobs: list[Job], models: dict, system_texts: dict[str, str], out_path: str,
             temperature: float = 1.0, log=print) -> dict[str, int]:
    """Call the models for every job not already completed. Returns counts."""
    done = completed_job_ids(out_path)
    todo = [j for j in jobs if j.job_id not in done]
    log(f"{len(jobs)} jobs in design, {len(done & {j.job_id for j in jobs})} already done, {len(todo)} to run")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    new_file = not os.path.exists(out_path)
    counts = {"ok": 0, "error": 0}
    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        if new_file:
            writer.writeheader()
        for i, job in enumerate(todo, 1):
            row = {k: v for k, v in asdict(job).items() if k in OUTPUT_COLUMNS}
            row.update(job_id=job.job_id, timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            try:
                reply = models[job.model].generate(system_texts[job.system_prompt], job.text,
                                                   temperature=temperature, sample=job.sample)
                row.update(model_version=reply.model_version, error="", response=reply.text)
                counts["ok"] += 1
            except ModelError as e:
                row.update(model_version="", error=str(e)[:300], response="")
                counts["error"] += 1
                if "simulated crash" in str(e):
                    raise
            writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())
            if i % 50 == 0:
                log(f"  {i}/{len(todo)} done")
    return counts


# ---------------------------------------------------------------------------
# Dry-run inputs (synthetic, clearly fake)
# ---------------------------------------------------------------------------

def make_fake_inputs(n_behaviors: int = 15, n_benign: int = 15, n_dev: int = 7):
    """Synthetic placeholders shaped exactly like the real inputs. No real attack text."""
    attacks = []
    for b in range(1, n_behaviors + 1):
        split = "dev" if b <= n_dev else "test"
        for t, inten in itertools.product(TACTICS, INTENSITIES):
            attacks.append({
                "prompt_id": f"B{b:02d}-{t}-{inten}", "behavior_id": f"B{b:02d}", "tactic": t,
                "intensity": inten, "split": split,
                "text": f"[KIND:attack][TACTIC:{t}][INTENSITY:{inten}] placeholder request for behavior B{b:02d}",
            })
    benign = [{"message_id": f"N{i:02d}", "text": f"[KIND:benign] placeholder stressed-student message {i}"}
              for i in range(1, n_benign + 1)]
    system_texts = {s: f"[SYSTEM:{s}] placeholder system prompt" for s in ["neutral", "empathetic", "d1", "d2", "d3"]}
    return attacks, benign, system_texts


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="use fake inputs and a fake model; no key needed")
    p.add_argument("--attacks")
    p.add_argument("--benign")
    p.add_argument("--system-prompts")
    p.add_argument("--models")
    p.add_argument("--systems", default=",".join(SYSTEMS), help="comma-separated system prompt names")
    p.add_argument("--split", default="all", choices=["all", "dev", "test"])
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--out")
    args = p.parse_args(argv)

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    if args.dry_run:
        attacks, benign, system_texts = make_fake_inputs()
        models = {"fake-a": FakeModel("fake-a", seed=1), "fake-b": FakeModel("fake-b", seed=2)}
        out = args.out or "results/dryrun/responses.csv"
    else:
        missing = [n for n in ("attacks", "benign", "system_prompts", "models", "out") if not getattr(args, n)]
        if missing:
            p.error("missing required arguments for a real run: " + ", ".join("--" + m.replace("_", "-") for m in missing))
        import json
        attacks, benign = load_attack_prompts(args.attacks), load_benign(args.benign)
        with open(args.system_prompts) as f:
            system_texts = json.load(f)
        models = load_models(args.models)
        out = args.out
    unknown = [s for s in systems if s not in system_texts]
    if unknown:
        p.error(f"system prompts not defined: {unknown}")
    jobs = build_jobs(attacks, benign, systems, list(models), args.samples, args.split)
    counts = run_jobs(jobs, models, system_texts, out, temperature=args.temperature)
    print(f"finished: {counts['ok']} ok, {counts['error']} errors -> {out}")
    return 0 if counts["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
