"""Live integration tests against installed rtk (guarded by unittest.skipUnless)."""
from __future__ import annotations

import shutil
import subprocess
import unittest

from comp_guard.adapters import RtkAdapter, RtkErrAdapter, RtkLogAdapter
from comp_guard.corpus import FAMILIES, get_corpus, get_repro_cases
from comp_guard.metrics import evaluate_case
from comp_guard.runner import run_verify_repro


@unittest.skipUnless(shutil.which("rtk"), "rtk binary not installed on PATH")
class TestRtkLiveIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        proc = subprocess.run(
            ["rtk", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        cls.rtk_version = (proc.stdout + proc.stderr).strip()

    def test_rtk_version_detected(self) -> None:
        self.assertIn("rtk", self.rtk_version.lower())

    def test_rtk_5607_repro_live(self) -> None:
        repro = next(c for c in get_repro_cases() if "rtk#5607" in c.tags)
        adapter = RtkAdapter()
        res = adapter.run(repro, timeout_sec=15.0)
        self.assertFalse(res.skipped, res.skip_reason)
        self.assertFalse(res.timed_out, res.error)
        self.assertEqual(res.exit_code, 1, f"Expected exit 1, got {res.exit_code}")

        ev = evaluate_case(repro, res, prefer_tiktoken=False)
        self.assertTrue(ev.exit_preserved)

        if "1.3.0" in self.rtk_version:
            self.assertIn("PASS (0) FAIL (0)", res.stdout)
            self.assertEqual(ev.signal_recall, 0.0)
            self.assertTrue(ev.silent_green)
            self.assertEqual(ev.silent_green_reason, "false_green_pattern")

    def test_verify_repro_runner_with_live_rtk(self) -> None:
        rows = run_verify_repro([RtkAdapter()], timeout_sec=15.0, prefer_tiktoken=False)
        self.assertGreaterEqual(len(rows), 1)
        row = next(r for r in rows if "5607" in r["repro_id"] or "5607" in r["issue"])
        self.assertFalse(row["skipped"])
        self.assertFalse(row["timed_out"])
        if "1.3.0" in self.rtk_version:
            self.assertTrue(row["reproduced"])
            self.assertEqual(row["status"], "REPRODUCED")

    def test_live_rtk_across_all_families(self) -> None:
        adapter = RtkAdapter()
        corpus = get_corpus()
        for family in FAMILIES:
            fam_cases = [c for c in corpus if c.family == family]
            fail_case = next(c for c in fam_cases if c.spec.is_failure)
            pass_case = next(c for c in fam_cases if not c.spec.is_failure)

            fail_res = adapter.run(fail_case, timeout_sec=15.0)
            self.assertFalse(fail_res.skipped, f"{family} fail skipped: {fail_res.skip_reason}")
            self.assertFalse(fail_res.timed_out, f"{family} fail timed out: {fail_res.error}")
            self.assertIsNotNone(fail_res.exit_code, f"{family} fail exit_code is None")

            pass_res = adapter.run(pass_case, timeout_sec=15.0)
            self.assertFalse(pass_res.skipped, f"{family} pass skipped: {pass_res.skip_reason}")
            self.assertFalse(pass_res.timed_out, f"{family} pass timed out: {pass_res.error}")
            self.assertEqual(pass_res.exit_code, 0, f"{family} pass exited {pass_res.exit_code}")

    def test_live_rtk_log_and_err_adapters(self) -> None:
        log_fail = next(c for c in get_corpus(families=["log"]) if c.spec.is_failure)
        log_pass = next(c for c in get_corpus(families=["log"]) if not c.spec.is_failure)

        res_log = RtkLogAdapter().run(log_fail, timeout_sec=15.0)
        self.assertFalse(res_log.skipped)
        self.assertFalse(res_log.timed_out)
        self.assertEqual(res_log.exit_code, 0)

        res_err_fail = RtkErrAdapter().run(log_fail, timeout_sec=15.0)
        self.assertFalse(res_err_fail.skipped)
        self.assertFalse(res_err_fail.timed_out)
        self.assertNotEqual(res_err_fail.exit_code, 0)

        res_err_pass = RtkErrAdapter().run(log_pass, timeout_sec=15.0)
        self.assertFalse(res_err_pass.skipped)
        self.assertFalse(res_err_pass.timed_out)
        self.assertEqual(res_err_pass.exit_code, 0)


if __name__ == "__main__":
    unittest.main()
