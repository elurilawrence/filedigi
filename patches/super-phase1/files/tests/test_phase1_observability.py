import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import newspaper_observability as telemetry

spec = importlib.util.spec_from_file_location("telemetry_summary", ROOT / "tools/telemetry_summary.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class ObservabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "telemetry"
        self.env = patch.dict(os.environ, {telemetry.DIR_ENV: str(self.root), telemetry.RUN_ENV: "test-run"}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)

    def events(self):
        return [json.loads(line) for f in (self.root / "test-run").glob("events-*.jsonl")
                for line in f.read_text().splitlines()]

    def test_disabled_has_no_side_effect(self):
        with patch.dict(os.environ, {telemetry.DIR_ENV: ""}):
            @telemetry.instrument("test")
            def echo(v): return v
            self.assertEqual(echo("secret"), "secret")
            telemetry.event("test", count=1)
        self.assertFalse(self.root.exists())

    def test_return_and_signature_preserved(self):
        import inspect
        @telemetry.instrument("test.stage")
        def work(value, *, scale=2): return value * scale
        self.assertEqual(str(inspect.signature(work)), "(value, *, scale=2)")
        self.assertEqual(work(4, scale=3), 12)
        record = self.events()[0]
        self.assertEqual(record["stage"], "test.stage")
        self.assertGreaterEqual(record["duration_ms"], 0)
        self.assertNotIn("args",record)

    def test_failure_is_reraised_without_message(self):
        with self.assertRaisesRegex(ValueError, "secret-password"):
            with telemetry.span("test.failure"):
                raise ValueError("secret-password")
        record = self.events()[0]
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["exception_type"], "ValueError")
        self.assertNotIn("secret-password", json.dumps(record))

    def test_fields_allowlist(self):
        telemetry.event("test.fields", publisher="sample-source", page=2,
                        result="completed", count=1, password="secret", url="http://secret",
                        message="secret", endpoint="https://secret/token", extra={"token": "secret"})
        record = self.events()[0]
        self.assertEqual(record["publisher"], "sample-source")
        self.assertEqual(record["page"],2)
        self.assertNotIn("secret", json.dumps(record))

    def test_run_id_traversal_is_rejected(self):
        with patch.dict(os.environ,{telemetry.RUN_ENV:"../outside"}):
            telemetry.event("test")
        self.assertFalse(self.root.exists())

    @unittest.skipUnless(os.name=="posix", "POSIX permissions")
    def test_private_files(self):
        telemetry.event("test")
        self.assertEqual((self.root.stat().st_mode & 0o777),0o700)
        folder=self.root/"test-run"
        self.assertEqual((folder.stat().st_mode & 0o777),0o700)
        self.assertEqual((next(folder.glob("events-*")).stat().st_mode & 0o777),0o600)

    @unittest.skipUnless(os.name=="posix", "POSIX permissions")
    def test_symlink_event_file_not_followed(self):
        folder=self.root/"test-run"
        self.root.mkdir(mode=0o700)
        folder.mkdir(mode=0o700)
        target=Path(self.tmp.name)/"target";target.write_text("unchanged")
        (folder/f"events-{os.getpid()}.jsonl").symlink_to(target)
        telemetry.event("test")
        self.assertEqual(target.read_text(),"unchanged")

    def test_unavailable_telemetry_does_not_break_work(self):
        self.root.write_text("not a directory")
        self.assertEqual(telemetry.measure("test",lambda:99),99)

    def test_subprocess_shares_run(self):
        subprocess.run([sys.executable,"-c","import newspaper_observability as t; t.event('worker', count=1)"],
                       cwd=ROOT,check=True)
        telemetry.event("parent")
        self.assertEqual({x["stage"] for x in self.events()},{"worker","parent"})
        self.assertEqual(len({x["pid"] for x in self.events()}),2)

    def test_model_metrics_numeric_only(self):
        telemetry.model_response("model",{"total_duration":100,"eval_count":7,
                                 "message":{"content":"SECRET"},"load_duration":0},phase="chat")
        record=self.events()[0]
        self.assertEqual(record["total_ns"],100)
        self.assertEqual(record["generated_tokens"],7)
        self.assertNotIn("SECRET",json.dumps(record))

    def test_summary_separated_by_phase_and_safe_outcomes(self):
        telemetry.event("model","result",phase="chat",total_ns=100)
        telemetry.event("model","result",phase="embed",total_ns=40)
        telemetry.event("acquire","result",publisher="source",result="downloaded",count=2)
        telemetry.event("timed",duration_ms=10)
        telemetry.event("timed",duration_ms=20)
        data=summary.summarize(self.root/"test-run")
        self.assertEqual({x["stage"] for x in data["model_metrics"]},{"model/chat","model/embed"})
        self.assertEqual(data["results"][0]["count"],2)
        timed=next(x for x in data["stages"] if x["stage"]=="timed")
        self.assertEqual(timed["p95_ms"],20)
        self.assertEqual(timed["inclusive_total_ms"],30)

if __name__=="__main__":
    unittest.main()
