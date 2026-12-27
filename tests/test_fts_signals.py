"""Unit and CLI tests for the standalone fts-signals compactor and FTS5 store."""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

from comp_guard.adapters import FtsSignalsAdapter, get_adapter
from comp_guard.corpus import get_corpus
from comp_guard.fts_signals import (
    FtsObsStore,
    SIGNAL_RE,
    adaptive_profile,
    compact_text,
    extract_signals,
)


def _run_cli(args: list[str], *, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    src = str(pathlib.Path(__file__).resolve().parent.parent / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "comp_guard", *args],
        input=input_text,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


class TestFtsSignals(unittest.TestCase):
    def test_signal_regex_rejects_noise_and_matches_real_errors(self) -> None:
        for noise in (
            "INFO worker processed batch=403 items=193 latency_ms=429",
            "[debug] mem_mb=500 queue_depth=12",
            "test ledger::tests::test_ok ... ok",
        ):
            self.assertIsNone(SIGNAL_RE.search(noise), f"false match on {noise!r}")

        for real in (
            "HTTP/1.1 502 Bad Gateway",
            "status=503",
            "code: 429",
            "403 Forbidden",
            "error TS2322: Type string is not assignable",
            "error[E0308]: mismatched types",
            "thread 'main' panicked at src/main.rs:12:5:",
            "OOMKilled",
            "CrashLoopBackOff",
            '  "status": "timedOut",',
            "Test timeout of 30000ms exceeded.",
        ):
            self.assertIsNotNone(SIGNAL_RE.search(real), f"missed {real!r}")

    def test_warning_flood_priority_and_context_lines_bounded(self) -> None:
        lines = [f"WARN noisy {i}" for i in range(40)] + [
            "ctx line before",
            "ERROR root cause boom",
            "at app/service.py:42",
        ]
        picked = extract_signals(lines, limit=5, context_lines=1)
        self.assertEqual(len(picked), 5)
        joined = "\n".join(picked)
        self.assertIn("ERROR root cause boom", joined)
        self.assertIn("ctx line before", joined)
        self.assertIn("app/service.py:42", joined)

    def test_adaptive_profile_green_vs_red(self) -> None:
        green = adaptive_profile(0)
        red = adaptive_profile(1)
        self.assertLess(green["head_n"], red["head_n"])
        self.assertLess(green["tail_n"], red["tail_n"])
        self.assertLess(green["signal_limit"], red["signal_limit"])
        self.assertGreater(red["context_lines"], green["context_lines"])

    def test_compact_text_verbatim_and_digest(self) -> None:
        short = "PASS (2) FAIL (0)\n"
        self.assertEqual(compact_text(short, exit_code=0), short)

        noisy = "\n".join([f"INFO line {i}" for i in range(300)] + ["ERROR db offline", "at db.py:19"])
        out = compact_text(noisy, exit_code=1, adaptive=True, obs_id="obs_abc123")
        self.assertIn("[fts-signals]", out)
        self.assertIn("obs=obs_abc123", out)
        self.assertIn("ERROR db offline", out)
        self.assertIn("at db.py:19", out)
        self.assertLess(len(out), len(noisy))

    def test_fts_store_index_and_safe_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = FtsObsStore(pathlib.Path(tmp) / "obs.db")
            raw = "\n".join(
                [
                    "INFO startup complete",
                    'ERROR: auth-token "expired" at /workspace/auth.py:88',
                    "INFO shutdown complete",
                ]
            )
            obs_id = store.index(raw, source="unit")
            self.assertTrue(obs_id.startswith("obs_"))
            hits = store.search('auth-token "expired"', obs_id=obs_id, limit=5)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["line_no"], 2)
            self.assertEqual(store.search("nonexistent_xyz", obs_id=obs_id), [])

    def test_adapter_factory_and_corpus_smoke(self) -> None:
        fixed = get_adapter("fts-signals")
        adapt = get_adapter("fts-signals-adaptive")
        self.assertIsInstance(fixed, FtsSignalsAdapter)
        self.assertIsInstance(adapt, FtsSignalsAdapter)
        k8s = next(c for c in get_corpus(["kubectl"]) if c.case_id == "kubectl_crashloop_nil_panic")
        res = adapt.run(k8s)
        self.assertEqual(res.exit_code, k8s.spec.expected_exit_code)
        self.assertIn("orders.go:174", res.stdout)

    def test_cli_compact_search_and_assert_positive_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(pathlib.Path(tmp) / "obs.db")
            script = (
                "print('\\n'.join([f'INFO noise {i}' for i in range(250)] + "
                "['ERROR needle_token_991 at worker.py:77']))"
            )
            p_run = _run_cli(
                ["compact", "--adaptive", "--obs-db", db, "--", sys.executable, "-c", script]
            )
            self.assertEqual(p_run.returncode, 0, p_run.stderr)
            match = re.search(r"obs=(obs_[0-9a-f]+)", p_run.stdout)
            self.assertIsNotNone(match, p_run.stdout)
            assert match is not None

            p_search = _run_cli(
                ["compact", "--obs-db", db, "--search", match.group(1), "needle_token_991"]
            )
            self.assertEqual(p_search.returncode, 0, p_search.stderr)
            self.assertIn("worker.py:77", p_search.stdout)

            p_zero = _run_cli(
                [
                    "compact",
                    "--assert-positive-pass",
                    "--obs-db",
                    db,
                    "--",
                    sys.executable,
                    "-c",
                    "print('PASS (0) FAIL (0)')",
                ]
            )
            self.assertEqual(p_zero.returncode, 1)
            self.assertIn("zero passed tests", p_zero.stderr)

            p_ok = _run_cli(
                [
                    "compact",
                    "--assert-positive-pass",
                    "--obs-db",
                    db,
                    "--",
                    sys.executable,
                    "-c",
                    "print('2 passed in 0.01s')",
                ]
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)

            p_skip = _run_cli(
                [
                    "compact",
                    "--assert-positive-pass",
                    "--obs-db",
                    db,
                    "--",
                    sys.executable,
                    "-c",
                    "print('0 passed, 1 skipped in 0.01s')",
                ]
            )
            self.assertEqual(p_skip.returncode, 0, p_skip.stderr)
            self.assertIn("skipped=1", p_skip.stderr)
            self.assertIn("0 passed", p_skip.stderr)

            p_skip_only = _run_cli(
                [
                    "compact",
                    "--assert-positive-pass",
                    "--obs-db",
                    db,
                    "--",
                    sys.executable,
                    "-c",
                    "print('============================== 3 skipped in 0.04s ==============================')",
                ]
            )
            self.assertEqual(p_skip_only.returncode, 0, p_skip_only.stderr)
            self.assertIn("skipped=3", p_skip_only.stderr)
            self.assertNotIn("skipped=", p_ok.stderr)


if __name__ == "__main__":
    unittest.main()
