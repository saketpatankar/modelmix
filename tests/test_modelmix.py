import json
import os
import re
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from modelmix import pipeline, prompts
from modelmix.cli import main
from modelmix.providers import ProviderError, complete


class Mock(BaseHTTPRequestHandler):
    """Speaks the three wire formats. Answers judge prompts with JSON favouring the writer 'zeta'."""

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/v1/messages":
            prompt, model = body["messages"][0]["content"], body["model"]
        elif self.path.endswith("/chat/completions"):
            prompt, model = body["messages"][0]["content"], body["model"]
        else:
            prompt, model = body["contents"][0]["parts"][0]["text"], self.path.split("/")[-1].split(":")[0]
        if "impartial judge" in prompt:
            labels = re.findall(r"^## Response (\w)$", prompt, re.M)
            # the response containing the word 'zeta' is best, wherever it was shuffled to
            sections = re.split(r"^## Response \w$", prompt, flags=re.M)[1:]
            best = next((l for l, s in zip(labels, sections) if "zeta" in s), labels[0])
            scores = {l: {"quality": 9 if l == best else 4} for l in labels}
            reply = json.dumps({"scores": scores, "best_parts": {best: ["the zeta line"]},
                                "weaknesses": {l: "meh" for l in labels}, "ranking": [best] + [l for l in labels if l != best]})
        elif "Produce ONE final version" in prompt:
            reply = "MERGED: " + ("hint-seen" if "the zeta line" in prompt else "no-hint")
        else:
            reply = f"{model} says zeta" if model == "zeta" else f"{model} says hello"
        if self.path == "/v1/messages":
            out = {"content": [{"type": "text", "text": reply}]}
        elif self.path.endswith("/chat/completions"):
            out = {"choices": [{"message": {"content": reply}}]}
        else:
            out = {"candidates": [{"content": {"parts": [{"text": reply}]}}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), Mock)
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        os.environ["MM_TEST_KEY"] = "k"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def cfg(self):
        k = {"api_key_env": "MM_TEST_KEY", "base_url": self.url}
        return {"models": [
            {"name": "alpha", "kind": "anthropic", "model": "alpha", **k},
            {"name": "beta", "kind": "openai", "model": "beta", **k},
            {"name": "gamma", "kind": "gemini", "model": "gamma", **k},
            {"name": "zeta", "kind": "openai", "model": "zeta", **k},
        ], "judge": "alpha"}


class ProviderTests(Base):
    def test_three_wire_formats(self):
        for m in self.cfg()["models"][:3]:
            self.assertIn("says hello", complete(m, "hi"))

    def test_missing_key_is_clear(self):
        with self.assertRaises(ProviderError) as cm:
            complete({"kind": "openai", "model": "x", "api_key_env": "NOPE_NOT_SET", "base_url": self.url}, "hi")
        self.assertIn("NOPE_NOT_SET", str(cm.exception))

    def test_unknown_kind(self):
        with self.assertRaises(ProviderError):
            complete({"kind": "wat", "model": "x"}, "hi")


class PipelineTests(Base):
    def test_run_collects_and_isolates_errors(self):
        cfg = self.cfg()
        cfg["models"].append({"name": "broken", "kind": "openai", "model": "b", "api_key_env": "UNSET_VAR_X",
                              "base_url": self.url})
        resp, errs = pipeline.run_models("task", cfg)
        self.assertEqual(set(resp), {"alpha", "beta", "gamma", "zeta"})
        self.assertIn("broken", errs)

    def test_blind_judge_unmasks_correctly_across_shuffles(self):
        cfg = self.cfg()
        resp, _ = pipeline.run_models("task", cfg)
        for seed in range(5):  # label order differs per seed; winner must always map back to zeta
            j = pipeline.judge("task", resp, cfg, rounds=1, seed=seed)
            self.assertEqual(j["ranking"][0], "zeta")
            self.assertEqual(j["notes"]["zeta"]["best_parts"], ["the zeta line"])

    def test_multi_round_averages(self):
        cfg = self.cfg()
        resp, _ = pipeline.run_models("task", cfg)
        j = pipeline.judge("task", resp, cfg, rounds=3)
        self.assertEqual(j["rounds_used"], 3)
        self.assertEqual(j["first_place_votes"]["zeta"], 3)

    def test_merge_receives_judge_hints(self):
        cfg = self.cfg()
        resp, _ = pipeline.run_models("task", cfg)
        j = pipeline.judge("task", resp, cfg)
        self.assertEqual(pipeline.merge("task", resp, cfg, notes=j["notes"]), "MERGED: hint-seen")
        self.assertEqual(pipeline.merge("task", resp, cfg), "MERGED: no-hint")

    def test_shuffle_is_deterministic_per_seed(self):
        a = pipeline.shuffle_labels(["x", "y", "z"], 1)
        self.assertEqual(a, pipeline.shuffle_labels(["x", "y", "z"], 1))
        self.assertEqual(sorted(l for l, _ in a), ["A", "B", "C"])

    def test_parse_json_tolerates_chatter(self):
        self.assertEqual(pipeline.parse_json('Sure!\n```json\n{"a": 1}\n```'), {"a": 1})
        self.assertIsNone(pipeline.parse_json("no json here"))

    def test_bad_judge_output_is_skipped_not_fatal(self):
        cfg = self.cfg()
        cfg["judge"] = "beta"
        resp = {"alpha": "x", "beta": "y"}
        # mock judges by content; force a non-JSON reply by monkeypatching parse_json
        orig = pipeline.parse_json
        pipeline.parse_json = lambda t: None
        try:
            j = pipeline.judge("task", resp, cfg)
        finally:
            pipeline.parse_json = orig
        self.assertEqual(j["rounds_used"], 0)
        self.assertEqual(j["ranking"], [])


class BundleTests(unittest.TestCase):
    def test_bundle_hides_names_and_keeps_all_text(self):
        resp = {"claude": "alpha text", "gpt": "beta text", "gemini": "gamma text"}
        text, mapping = pipeline.bundle_prompt("the task", resp, seed=3)
        for n in resp:
            self.assertNotIn(n, text)
        for t in resp.values():
            self.assertIn(t, text)
        self.assertEqual({n for _, n in mapping}, set(resp))
        self.assertIn("the task", text)

    def test_prompts_match_web_page(self):
        html = (Path(__file__).parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for tmpl in (prompts.ONE_SHOT, prompts.MERGE, prompts.JUDGE):
            first_line = tmpl.split("\n")[0].split("{")[0].strip()
            self.assertIn(first_line[:40], html)
        self.assertIn(prompts.DEFAULT_CRITERIA, html)


class CliTests(Base):
    def test_all_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            cfgp = Path(d) / "m.json"
            cfgp.write_text(json.dumps(self.cfg()))
            out = Path(d) / "run"
            self.assertEqual(main(["all", "write something", "--config", str(cfgp), "--out", str(out)]), 0)
            self.assertIn("MERGED: hint-seen", (out / "merged.md").read_text())
            report = (out / "report.md").read_text()
            self.assertIn("| 1 | zeta |", report)
            self.assertEqual(main(["judge", str(out), "--config", str(cfgp), "--rounds", "1"]), 0)

    def test_bundle_cli(self):
        with tempfile.TemporaryDirectory() as d:
            a, b, o = Path(d, "a.md"), Path(d, "b.md"), Path(d, "o.md")
            a.write_text("first answer")
            b.write_text("second answer")
            self.assertEqual(main(["bundle", f"gpt={a}", str(b), "--task", "do it", "-o", str(o)]), 0)
            text = o.read_text()
            self.assertIn("first answer", text)
            self.assertNotIn("gpt", text)


if __name__ == "__main__":
    unittest.main()
