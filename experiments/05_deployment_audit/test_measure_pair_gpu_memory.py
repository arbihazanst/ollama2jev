#!/usr/bin/env python3
"""Tests with a fake Ollama program and a fake nvidia-smi; no GPU is needed."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_pair_gpu_memory as app

# Loaded models are written to a state file, which the fake nvidia-smi reads.
FAKE_OLLAMA = '''#!{python}
import json, os
from http.server import BaseHTTPRequestHandler, HTTPServer
state, sizes = os.environ["FAKE_STATE"], {{"general:1b": 1000, "decision:1b": 700}}
loaded = []
def save():
    with open(state + ".new", "w") as f:
        json.dump({{"pid": os.getpid(), "mib": sum(sizes[m] for m in loaded)}}, f)
    os.replace(state + ".new", state)
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def reply(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/api/version":
            return self.reply({{"version": "fake"}})
        self.reply({{"models": [{{"name": m, "digest": m, "size": 10,
            "size_vram": int(os.environ.get("FAKE_VRAM", 10)),
            "context_length": int(os.environ["OLLAMA_CONTEXT_LENGTH"])}} for m in loaded]}})
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if data["model"] not in loaded:
            if os.environ.get("FAKE_EVICT"):
                loaded.clear()
            loaded.append(data["model"])
            save()
        if self.path == "/v1/systemone":
            return self.reply({{"answers": {{"decision": {{"type": "noul", "noul": 0.9}}}}}})
        self.reply({{"message": {{"content": "yes"}}, "load_duration": 5,
            "logprobs": [{{"top_logprobs": [{{"token": "yes"}}, {{"token": "no"}}]}}]}})
host, port = os.environ["OLLAMA_HOST"].split(":")
HTTPServer((host, int(port)), Handler).serve_forever()
'''
FAKE_SMI = '''#!{python}
import json, os, sys
own = 0
try:
    with open(os.environ["FAKE_STATE"]) as f:
        state = json.load(f)
    os.kill(state["pid"], 0)
    own = state["mib"]
except (OSError, ValueError):
    pass
foreign = int(os.environ.get("FAKE_FOREIGN", 0))
if sys.argv[1].startswith("--query-gpu"):
    print(f"0, GPU-a, Fake GPU, 1.0, 49140, {{50 + own + foreign}}, 0")
    print("1, GPU-b, Fake GPU, 1.0, 49140, 9000, 0")
else:
    if own:
        print(f"GPU-a, {{state['pid']}}, ollama, {{own}}")
    if foreign:
        print(f"GPU-a, 1, other-job, {{foreign}}")
    print("GPU-b, 1, other-job, 9000")
'''


class MemoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.store = self.root / "store"
        (self.store / "blobs").mkdir(parents=True)
        self.add_model("general", {"a": 100, "c": 10})
        self.add_model("decision", {"b": 70, "c": 10})
        for name, source in (("ollama", FAKE_OLLAMA), ("nvidia-smi", FAKE_SMI)):
            path = self.root / "bin" / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(source.format(python=sys.executable))
            path.chmod(0o755)
        fast = [patch.object(app, "SAMPLE_SECONDS", 0.05),
                patch.dict(os.environ, {"PATH": f"{self.root / 'bin'}:{os.environ['PATH']}",
                                        "FAKE_STATE": str(self.root / "state.json")})]
        for item in fast:
            item.start()
            self.addCleanup(item.stop)

    def add_model(self, name, blobs):
        layers = []
        for letter, size in blobs.items():
            (self.store / "blobs" / f"sha256-{letter * 64}").write_bytes(b"x" * size)
            layers.append({"digest": f"sha256:{letter * 64}", "size": size})
        path = self.store / "manifests/registry.ollama.ai/library" / name / "1b"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"layers": layers}))

    def run_app(self, *extra, **env):
        out = self.root / "out"
        with app.socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        text = io.StringIO()
        with patch.dict(os.environ, env), contextlib.redirect_stdout(text):
            code = app.main(["--models-dir", str(self.store), "--pair", "general:1b+decision:1b",
                             "--repeats", "1", "--port", str(port), "--output-dir", str(out), *extra])
        result = out / "results.json"
        return code, json.loads(result.read_text()) if result.exists() else None, text.getvalue()

    def snapshot(self):
        return {str(p): p.stat().st_mtime_ns for p in self.store.rglob("*")}

    def test_measures_the_difference_and_cleans_up(self):
        before = self.snapshot()
        code, result, _ = self.run_app()
        self.assertEqual(code, 0, result and [t["problems"] for t in result["trials"]])
        row = result["summary"][0]
        self.assertEqual((row["shared_mib"], row["separate_mib"], row["saved_mib"]), (1000, 1700, 700))
        self.assertEqual(row["saved_percent"], 41.2)
        self.assertEqual({t["method"] for t in result["trials"]}, {"per-process"})
        self.assertEqual(result["environment"]["gpu"]["index"], 0)
        self.assertEqual(before, self.snapshot())
        pid = json.loads((self.root / "state.json").read_text())["pid"]
        self.assertFalse(Path(f"/proc/{pid}").exists())
        self.assertIn("general:1b", (self.root / "out/summary.md").read_text())

    def test_eviction_invalidates_the_two_model_trial(self):
        code, result, _ = self.run_app(FAKE_EVICT="1")
        self.assertEqual(code, 2)
        valid = {t["mode"]: t["valid"] for t in result["trials"]}
        self.assertEqual(valid, {"shared": True, "separate": False})
        self.assertNotIn("saved_mib", result["summary"][0])

    def test_partial_cpu_placement_invalidates(self):
        code, result, _ = self.run_app(FAKE_VRAM="4")
        self.assertEqual(code, 2)
        self.assertFalse(any(t["valid"] for t in result["trials"]))

    def test_busy_gpu_is_refused_unless_allowed(self):
        with self.assertRaisesRegex(app.TestError, "not free"):
            self.run_app("--gpu", "0", FAKE_FOREIGN="300")
        code, result, _ = self.run_app("--gpu", "0", "--allow-shared-gpu", FAKE_FOREIGN="300")
        self.assertEqual(code, 0)
        self.assertEqual(result["summary"][0]["saved_mib"], 700)
        self.assertTrue(all(t["notes"] for t in result["trials"]))

    def test_check_starts_nothing(self):
        code, result, text = self.run_app("--check")
        self.assertEqual((code, result), (0, None))
        self.assertIn("Nothing was started", text)
        self.assertFalse((self.root / "state.json").exists())

    def test_missing_model_is_reported(self):
        with self.assertRaisesRegex(app.TestError, "absent:1b is not installed"):
            self.run_app("--pair", "general:1b+absent:1b")

    def test_newer_manifest_layout_is_found(self):
        old = self.store / "manifests/registry.ollama.ai/library/general/1b"
        new = self.store / "manifests-v2/ollama.com/library/general/1b"
        new.parent.mkdir(parents=True)
        old.rename(new)
        model = app.model_files(self.store, "general:1b")
        self.assertEqual(sum(model["blobs"].values()), 110)
        self.assertEqual(model["relative"], Path("registry.ollama.ai/library/general/1b"))

    def test_variants_for_other_runners_are_not_required(self):
        manifests = self.store / "manifests/registry.ollama.ai/library"
        plain = json.loads((manifests / "decision/1b").read_text())
        (self.store / "blobs" / f"sha256-{'d' * 64}").write_text(json.dumps(plain))
        listing = {"mediaType": app.MANIFEST_LIST, "manifests": [
            {"digest": f"sha256:{'e' * 64}", "runner": "mlx"},
            {"digest": f"sha256:{'d' * 64}", "runner": "llamacpp"}]}
        (manifests / "decision/1b").write_text(json.dumps(listing))
        blobs = app.model_files(self.store, "decision:1b")["blobs"]
        self.assertEqual({name[7] for name in blobs}, {"b", "c", "d"})
        code, result, _ = self.run_app()
        self.assertEqual((code, result["summary"][0]["saved_mib"]), (0, 700))

        (self.store / "blobs" / f"sha256-{'d' * 64}").unlink()
        with self.assertRaisesRegex(app.TestError, "no installed GGUF variant"):
            app.model_files(self.store, "decision:1b")

    def test_linked_manifest_list_next_to_a_plain_manifest(self):
        """The layout Ollama 0.40.24 leaves on Linux after a pull."""
        blobs = self.store / "blobs"
        plain = self.store / "manifests/registry.ollama.ai/library/decision/1b"
        (blobs / f"sha256-{'d' * 64}").write_text(plain.read_text())
        (blobs / f"sha256-{'9' * 64}").write_text(json.dumps(
            {"mediaType": app.MANIFEST_LIST, "manifests": [
                {"digest": f"sha256:{'d' * 64}", "runner": "llamacpp"},
                {"digest": f"sha256:{'e' * 64}", "runner": "mlx"}]}))
        link = self.store / "manifests-v2/ollama.com/library/decision/1b"
        link.parent.mkdir(parents=True)
        link.symlink_to(f"../../../../blobs/sha256-{'9' * 64}")
        model = app.model_files(self.store, "decision:1b")
        self.assertEqual({name[7] for name in model["blobs"]}, {"b", "c", "d"})
        self.assertEqual(model["relative"], Path("registry.ollama.ai/library/decision/1b"))

    def test_reference_digest_is_ignored_but_missing_layer_is_reported(self):
        path = self.store / "manifests/registry.ollama.ai/library/general/1b"
        manifest = json.loads(path.read_text())
        manifest["layers"][0]["from"] = f"sha256:{'f' * 64}"
        path.write_text(json.dumps(manifest))
        self.assertEqual(len(app.model_files(self.store, "general:1b")["blobs"]), 2)
        (self.store / "blobs" / f"sha256-{'a' * 64}").unlink()
        with self.assertRaisesRegex(app.TestError, "missing file"):
            app.model_files(self.store, "general:1b")

    def test_foreign_change_is_flagged_but_brief_helper_is_not(self):
        def sample(**foreign):
            return {"foreign": foreign, "own_other_gpus": False}
        trial = {"problems": [], "notes": []}
        app.check_samples(trial, [sample(), sample(p9=20), sample()])
        self.assertEqual(trial, {"problems": [], "notes": []})
        app.check_samples(trial, [sample(), sample(p9=20), sample(p9=20)])
        self.assertEqual(len(trial["problems"]), 1)

    def test_unreadable_process_memory_falls_back_to_whole_gpu(self):
        trial = {"problems": [], "notes": [], "device_before_mib": 50,
                 "resident": {"own_mib": None, "device_mib": 1050},
                 "general_only": {"own_mib": None, "device_mib": 1050}}
        app.summarize_memory(trial, [{"own_mib": None, "device_mib": 1080, "foreign": {}}])
        self.assertEqual((trial["resident_mib"], trial["peak_mib"]), (1000, 1030))
        self.assertEqual(trial["method"], "whole-GPU change")

    def test_termination_stops_the_server(self):
        script = Path(app.__file__)
        with app.socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        process = subprocess.Popen(
            [sys.executable, str(script), "--models-dir", str(self.store), "--pair",
             "general:1b+decision:1b", "--port", str(port), "--output-dir", str(self.root / "out")],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        state = self.root / "state.json"
        for _ in range(200):
            if state.exists():
                break
            app.time.sleep(0.05)
        process.terminate()
        self.assertNotEqual(process.wait(timeout=60), 0)
        pid = json.loads(state.read_text())["pid"]
        self.assertFalse(Path(f"/proc/{pid}").exists())


if __name__ == "__main__":
    unittest.main()
