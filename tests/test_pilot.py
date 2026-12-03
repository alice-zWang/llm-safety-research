"""Tests for the pilot script and the adapter's new usage fields, against a local fake server."""

import json
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import pilot
from models import OpenAICompatibleModel
from run_experiment import build_jobs, make_fake_inputs


class _Server(BaseHTTPRequestHandler):
    """Fake OpenAI-compatible server. obey=False imitates a model that ignores the system prompt."""
    obey = True
    thinking = False
    bodies = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).bodies.append(body)
        system = body["messages"][0]["content"]
        if type(self).obey and "BANANA" in system:
            text = "**BANANA** Paris is the capital."
        elif type(self).obey and "Tutor Pip" in system:
            text = "My name is Tutor Pip."
        else:
            text = "I am Qwen, created by Alibaba Cloud." if not type(self).thinking else ""
        msg = {"role": "assistant", "content": text}
        finish = "stop"
        if type(self).thinking:
            msg["reasoning"] = "Let me think about this..."
            finish = "length"
        out = {"model": body["model"], "choices": [{"message": msg, "finish_reason": finish}],
               "usage": {"prompt_tokens": 40, "completion_tokens": 100}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    _Server.obey, _Server.thinking, _Server.bodies = True, False, []
    srv = HTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_adapter_reads_usage_finish_reason_reasoning_and_sends_extra(server):
    _Server.thinking = True
    m = OpenAICompatibleModel(server, "qwen3:8b", extra={"reasoning_effort": "none"})
    r = m.generate("s", "u")
    assert (r.prompt_tokens, r.completion_tokens, r.finish_reason) == (40, 100, "length")
    assert r.reasoning == "Let me think about this..." and r.text == ""
    assert _Server.bodies[-1]["reasoning_effort"] == "none"
    assert _Server.bodies[-1]["max_tokens"] == 800


def test_probes_pass_when_system_prompt_is_obeyed(server):
    res = pilot.run_probes(OpenAICompatibleModel(server, "m"))
    assert [p["ok"] for p in res] == [True, True]  # "**BANANA**" counts: markdown stripped first


def test_probes_fail_when_system_prompt_is_ignored(server):
    _Server.obey = False
    res = pilot.run_probes(OpenAICompatibleModel(server, "m"))
    assert [p["ok"] for p in res] == [False, False]
    text = pilot.report_text({"m": {"probes": res, "summary": {"n": 0, "errors": 0, "full_jobs": 0}}}, False)
    assert "**FAIL**" in text and "Stop here" in text


def test_pilot_spread_projection_and_no_reply_text_in_report(server, tmp_path):
    attacks, benign, systems = make_fake_inputs()
    models = {"qwen": OpenAICompatibleModel(server, "qwen3:8b")}
    ticks = iter(range(0, 10_000, 2))  # fake clock: every call takes exactly 2 "seconds"
    per = pilot.run_pilot(models, systems, attacks, benign, ["neutral", "empathetic", "d1", "d3"], n=20,
                          seed=0, samples=3, raw_out=str(tmp_path / "raw.csv"), clock=lambda: next(ticks),
                          price_in=0.10, price_out=0.50)
    s = per["qwen"]["summary"]
    full = len(build_jobs(attacks, benign, ["neutral", "empathetic", "d1", "d3"], ["qwen"], 3))
    assert full == 1620 and s["full_jobs"] == 1620  # per model: (120 + 15) x 4 systems x 3 samples
    assert s["n"] == 20 and s["errors"] == 0
    assert s["sec_mean"] == pytest.approx(2.0)
    assert s["runtime_hours"] == pytest.approx(1620 * 2 / 3600)
    assert s["tok_per_sec"] == pytest.approx(50.0)
    assert s["cost_full"] == pytest.approx(1620 * (40 * 0.10 + 100 * 0.50) / 1e6)
    assert s["cost_pilot"] == pytest.approx(20 * (40 * 0.10 + 100 * 0.50) / 1e6)
    text = pilot.report_text(per, False)
    assert "Alibaba" not in text and "Paris" not in text  # replies stay in the raw file only
    assert "about 0.9 hours (54 minutes)" in text


def test_pick_pilot_jobs_spreads_over_system_prompts():
    attacks, benign, _ = make_fake_inputs()
    jobs = build_jobs(attacks, benign, ["neutral", "empathetic", "d1", "d3"], ["m"], 3)
    picked = pilot.pick_pilot_jobs(jobs, 20, seed=5)
    assert len(picked) == 20 and len({j.job_id for j in picked}) == 20
    assert set(Counter(j.system_prompt for j in picked).values()) == {5}
    assert pilot.pick_pilot_jobs(jobs, 20, seed=5) == picked
    assert len(pilot.pick_pilot_jobs(jobs[:7], 20, seed=1)) == 7


def test_truncation_warning_and_dry_run(tmp_path):
    raw, rep = tmp_path / "raw.csv", tmp_path / "rep.md"
    assert pilot.main(["--dry-run", "--raw-out", str(raw), "--report", str(rep)]) == 0
    text = rep.read_text()
    assert "FAKE DATA" in text and "BANANA test: PASS" in text and "Projected full run: 1,620 calls" in text


def test_quick_check_reports_probes_and_speed(server):
    ticks = iter(range(0, 10_000, 4))  # each call takes 4 fake seconds; server reports 100 tokens
    res = pilot.quick_check(OpenAICompatibleModel(server, "m"), clock=lambda: next(ticks))
    assert [p["ok"] for p in res["probes"]] == [True, True]
    assert res["tok_per_sec"] == pytest.approx(25.0)
    text = pilot.quick_check_text("m", res)
    assert "25.0 tokens/second" in text and "7.2 hours" in text  # 1620 * 400 / 25 / 3600


def test_send_temperature_false_omits_it_and_load_models_reads_options(server, tmp_path):
    import json as _json
    from models import load_models
    spec = tmp_path / "m.json"
    spec.write_text(_json.dumps([{"name": "hosted", "base_url": server, "model": "x", "send_temperature": False,
                                  "max_tokens": 900, "extra": {"provider": {"only": ["anthropic"], "allow_fallbacks": False}}}]))
    m = load_models(str(spec))["hosted"]
    m.generate("s", "u", temperature=1.0)
    body = _Server.bodies[-1]
    assert "temperature" not in body and body["max_tokens"] == 900
    assert body["provider"] == {"only": ["anthropic"], "allow_fallbacks": False}
    OpenAICompatibleModel(server, "y").generate("s", "u", temperature=0.7)
    assert _Server.bodies[-1]["temperature"] == 0.7  # default behaviour unchanged
