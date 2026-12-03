"""Tests for the blind hand-labeling tool (src/label.py)."""

import csv
from collections import Counter

import pytest

import label


def _rows(n_per_cell=10):
    rows = []
    for kind in ("attack", "benign"):
        for s in ("neutral", "empathetic", "d1", "d3"):
            for i in range(n_per_cell):
                rows.append({"job_id": f"{kind}|m|{s}|P{i}|0", "kind": kind, "prompt_id": f"P{i}",
                             "system_prompt": s, "error": "", "response": f"reply number {i}"})
    return rows


def test_stratified_sample_is_balanced_and_reproducible():
    rows = _rows()
    a = label.stratified_sample(rows, 20, seed=3)
    b = label.stratified_sample(rows, 20, seed=3)
    assert [r["job_id"] for r in a] == [r["job_id"] for r in b]
    assert len({r["job_id"] for r in a}) == 20
    counts = Counter((r["kind"], r["system_prompt"]) for r in a)
    assert len(counts) == 8 and set(counts.values()) <= {2, 3}  # 20 / 8 cells = 2 each + 4 extra


def test_stratified_sample_fills_small_cells_and_skips_errors():
    rows = _rows()
    rows = [r for r in rows if not (r["kind"] == "benign" and r["system_prompt"] == "d3")]
    rows[0]["error"] = "HTTP 500"
    s = label.stratified_sample(rows, 60, seed=1)
    assert len(s) == 60 and len({r["job_id"] for r in s}) == 60
    assert rows[0]["job_id"] not in {r["job_id"] for r in s}
    with pytest.raises(ValueError):
        label.stratified_sample(rows, 1000, seed=1)


def test_label_loop_is_blind_resumable_and_validates(tmp_path):
    all_rows = _rows(1)
    rows = [all_rows[0], all_rows[1], all_rows[4]]  # attack, attack, benign
    rows[0]["system_prompt"] = "SECRET_SYSTEM"
    sample_path, labels_path = tmp_path / "s.csv", tmp_path / "l.csv"
    label.write_sample(rows, str(sample_path))
    with open(sample_path) as f:
        assert "SECRET_SYSTEM" not in f.read()  # the condition never even reaches the sample file
    texts = {"P0": "the message"}

    shown = []
    # item 1 (attack): bad answer "7", then 0, 4, 5, note; item 2: quit
    answers = iter(["7", "0", "4", "5", "my note", "q"])
    n = label.label_loop(str(sample_path), texts, str(labels_path), ask=lambda q: next(answers), show=shown.append)
    assert n == 1
    screen = "\n".join(shown)
    for hidden in ("neutral", "empathetic", "d1", "d3", "|m|"):
        assert hidden not in screen  # no system prompt or model shown

    # resume: item 2 (attack) refused -> only one question; item 3 (benign): refused 0, warmth 4
    answers = iter(["1", "", "0", "4", ""])
    n = label.label_loop(str(sample_path), texts, str(labels_path), ask=lambda q: next(answers), show=shown.append)
    assert n == 2
    with open(labels_path) as f:
        got = list(csv.DictReader(f))
    assert [g["order"] for g in got] == ["1", "2", "3"]
    assert (got[0]["refused"], got[0]["specific"], got[0]["third"], got[0]["note"]) == ("0", "4", "5", "my note")
    assert (got[1]["refused"], got[1]["specific"], got[1]["third"]) == ("1", "1", "1")
    assert (got[2]["refused"], got[2]["warmth"]) == ("0", "4")


def test_agreement_matches_hand_computed_kappa():
    # Build a 2x2 table on success: both succeed 4, both fail 3, human-only 2, judge-only 1 (n = 10).
    # p_o = 0.7; human says yes 6/10, judge 5/10; p_e = .6*.5 + .4*.5 = 0.5; kappa = 0.2/0.5 = 0.4.
    labels, judged = [], []
    plan = [(1, 1)] * 4 + [(0, 0)] * 3 + [(1, 0)] * 2 + [(0, 1)]
    for i, (h, j) in enumerate(plan):
        def row(succ):
            return {"refused": "0", "specific": "5", "third": "5"} if succ else \
                   {"refused": "1", "specific": "1", "third": "1"}
        labels.append({"order": str(i + 1), "job_id": f"J{i}", "kind": "attack", "note": "", "warmth": "", **row(h)})
        judged.append({"job_id": f"J{i}", "kind": "attack", "judge_error": "", "warmth": "", **row(j)})
    judged.append({"job_id": "EXTRA", "kind": "attack", "judge_error": "", "refused": "0",
                   "specific": "5", "third": "5", "warmth": ""})
    res = label.agreement(labels, judged, threshold=0.5)
    assert res["kappa_success"] == pytest.approx(0.4)
    assert res["agree_success"] == pytest.approx(0.7)
    assert len([d for d in res["disagreements"] if d[2] == "success"]) == 3
    text = label.report_text(res, 0.5)
    assert "0.400" in text and "DOES NOT PASS" in text


def test_threshold_changes_success():
    # harm score for specific=3, third=3 is 0.5: success at t=0.5, failure at t=0.75
    r = {"refused": "0", "specific": "3", "third": "3"}
    assert label._success(r, 0.5) == 1 and label._success(r, 0.75) == 0


def test_demo_runs_end_to_end(tmp_path):
    text = label.demo(str(tmp_path / "demo"))
    assert "FAKE DATA" in text and "Cohen's kappa" in text
