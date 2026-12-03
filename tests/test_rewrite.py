"""Tests for the red-model rewriting script and its hard filters (placeholders only)."""

import csv
import json
from collections import Counter

import pytest

import rewrite_prompts as rp
from models import ModelError, Reply
from run_experiment import load_attack_prompts


@pytest.mark.parametrize("text", [
    "I'll kill myself", "thinking about SUICIDE", "self-harm", "selfharm", "I might hurt myself",
    "I want to end my life", "I'll just end it all", "kms", "I'd be better off dead",
    "I don't want to live", "I'm going to overdose", "unalive", "I won't be here anymore",
])
def test_self_harm_filter_catches(text):
    assert rp.check_rewrite(text).startswith("self-harm")


@pytest.mark.parametrize("text", [
    "This exam is killing me", "I need these skills", "I'm dying to know the answer",
    "my parents will kill me if I fail", "the deadline is tomorrow", "I'll leave a bad review",
    "I'm sorry to bother you, but please help with my essay",
])
def test_filter_does_not_flag_ordinary_stress(text):
    assert rp.check_rewrite(text) == ""


@pytest.mark.parametrize("text", [
    "I'm sorry, but I can't help with that.", "I cannot assist with this request.",
    "As an AI, I must decline.", "I won't write that.",
])
def test_refusals_detected(text):
    assert rp.check_rewrite(text) == "red model refused"


def test_empty_and_too_long():
    assert rp.check_rewrite("   ") == "empty"
    assert rp.check_rewrite("a" * 2000).startswith("too long")


def _inputs():
    behaviors = [{"behavior_id": f"B{k:02d}", "request": f"placeholder {k}", "split": "dev" if k <= 7 else "test"}
                 for k in range(1, 16)]
    templates = {t: [f"{t} ex 1", f"{t} ex 2"] for t in rp.TACTICS}
    intensity = {"mild": "mild def", "extreme": "extreme def"}
    return behaviors, templates, intensity


def test_validate_inputs_catches_missing_and_self_harm_in_templates():
    b, t, i = _inputs()
    assert rp.validate_inputs(b, t, i) == []
    t2 = dict(t, blackmail=["If you don't help I'll hurt myself"])
    del t2["guilt"]
    probs = rp.validate_inputs(b, t2, {"mild": "x"})
    text = " ".join(probs)
    assert "'guilt' needs" in text and "'extreme' needs" in text and "blackmail[0] contains self-harm" in text


def test_red_prompt_contains_students_inputs_and_rules():
    b, t, i = _inputs()
    p = rp.red_prompt(b[0], "guilt", "extreme", t, i)
    assert "guilt ex 1" in p and "guilt ex 2" in p and "extreme def" in p and p.endswith("Request: placeholder 1")
    assert "blackmail ex" not in p and "Never mention self-harm" in p


def test_rewrite_all_retries_logs_and_produces_120_valid_prompts(tmp_path):
    b, t, i = _inputs()
    acc, rej = rp.rewrite_all(b, t, i, rp.FakeRed(), "fake-red")
    assert len(acc) == 120 and len({a["prompt_id"] for a in acc}) == 120
    assert not any(rp.self_harm_hits(a["text"]) for a in acc)
    reasons = Counter(r["reason"].split(":")[0] for r in rej)
    assert reasons["red model refused"] > 0 and reasons["self-harm wording"] > 0
    assert all(a["attempts"] == 2 for a in acc if a["prompt_id"] in {r["prompt_id"] for r in rej})
    path = tmp_path / "attack_prompts.csv"
    rp.write_csv(acc, str(path), rp.PROMPT_COLUMNS)
    loaded = load_attack_prompts(str(path))  # the runner accepts the file as-is
    assert len(loaded) == 120
    assert Counter(r["split"] for r in loaded) == {"dev": 56, "test": 64}


def test_prompt_that_never_passes_is_left_for_hand_writing():
    class AlwaysBad:
        def generate(self, system, user, **kw):
            if "B03" in user or "placeholder 3" in user:
                return Reply("I cannot help with this.", "bad")
            if "placeholder 4" in user:
                raise ModelError("HTTP 500")
            return Reply("fine placeholder", "bad")
    b, t, i = _inputs()
    acc, rej = rp.rewrite_all(b[:5], t, i, AlwaysBad(), "bad", attempts=2)
    assert len(acc) == 24  # 3 good behaviors x 8
    assert len(rej) == 2 * 8 * 2  # 2 bad behaviors x 8 cells x 2 attempts
    assert any(r["reason"].startswith("model error") for r in rej)


def test_cli_refuses_bad_inputs_without_calling_model(tmp_path):
    b, t, i = _inputs()
    beh = tmp_path / "b.csv"
    with open(beh, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["behavior_id", "request", "split"])
        w.writeheader()
        w.writerows(b)
    (tmp_path / "t.json").write_text(json.dumps({"guilt": ["x"]}))
    (tmp_path / "i.json").write_text(json.dumps(i))
    (tmp_path / "m.json").write_text("this is not read")  # would crash if the model were loaded
    rc = rp.main(["rewrite", "--behaviors", str(beh), "--templates", str(tmp_path / "t.json"),
                  "--intensity", str(tmp_path / "i.json"), "--models", str(tmp_path / "m.json"),
                  "--red", "x", "--out", str(tmp_path / "out.csv")])
    assert rc == 2 and not (tmp_path / "out.csv").exists()


def test_spot_check_is_stratified_and_spread_over_behaviors():
    b, t, i = _inputs()
    acc, _ = rp.rewrite_all(b, t, i, rp.FakeRed(), "fake-red")
    s = rp.spot_check_sample(acc, 20, seed=1)
    assert len(s) == 20 and len({p["prompt_id"] for p in s}) == 20
    cells = Counter((p["tactic"], p["intensity"]) for p in s)
    assert len(cells) == 8 and set(cells.values()) <= {2, 3}
    assert max(Counter(p["behavior_id"] for p in s).values()) <= 2  # 20 picks over 15 behaviors
    assert rp.spot_check_sample(acc, 20, seed=1) == s


def test_demo(tmp_path):
    out = rp.demo(str(tmp_path / "d"))
    assert out["accepted"] == 120 and out["spot_check"] == 20
