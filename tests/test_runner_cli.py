"""End-to-end tests for benchmark runner, JSON/Markdown reporters, compare, and CLI."""
from __future__ import annotations

import json
import os
import pathlib
import shlex
import subprocess
import sys
import tempfile
import unittest

from comp_guard.adapters import CommandAdapter, HybridGrepTailAdapter, RawAdapter
from comp_guard.report import (
    load_json_report,
    render_compare_report,
    render_markdown_report,
    render_repro_report,
    render_terminal_table,
    save_json_report,
)
from comp_guard.runner import compare_reports, run_benchmark, run_verify_repro


def _silent_green_cmd() -> str:
    return f"{shlex.quote(sys.executable)} -c \"import sys; print('PASS (0) FAIL (0)'); sys.exit(1)\""


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    src = str(pathlib.Path(__file__).resolve().parent.parent / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "comp_guard", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


class TestRunnerAndReports(unittest.TestCase):
    def test_benchmark_roundtrip_and_renderers(self) -> None:
        report = run_benchmark(
            [RawAdapter(), HybridGrepTailAdapter()],
            families=["pytest", "playwright"],
            mutations_per_case=1,
            seed=7,
            prefer_tiktoken=False,
        )
        self.assertTrue(report.gate_passed)
        self.assertEqual(report.seed, 7)
        self.assertIn("python_version", report.environment)
        self.assertIn("os", report.environment)

        term = render_terminal_table(report)
        md = render_markdown_report(report)
        self.assertIn("raw", term)
        self.assertIn("95% CI", term)
        self.assertIn("base fixtures", term)
        self.assertIn("hybrid-grep-tail", md)
        self.assertIn("Case 95% CI", md)
        self.assertIn("Base Hit (c/B)", md)
        self.assertIn("effective independent sample size", md)
        self.assertIn("Analytical", md)

        with tempfile.TemporaryDirectory() as tmp:
            json_path = pathlib.Path(tmp) / "report.json"
            save_json_report(report, json_path)
            loaded = load_json_report(json_path)
            self.assertEqual(loaded["seed"], 7)
            self.assertEqual(len(loaded["summaries"]), 2)
            s0 = loaded["summaries"][0]
            self.assertIn("silent_green_ci_low", s0)
            self.assertIn("silent_green_ci_high", s0)
            self.assertIn("failing_base_fixtures", s0)
            self.assertIn("silent_green_base_fixtures", s0)
            self.assertIn("silent_green_ci_low", s0["by_family"]["pytest"])

            bad_path = pathlib.Path(tmp) / "bad.json"
            with self.assertRaises(ValueError):
                save_json_report({"x": float("nan")}, bad_path)

    def test_compare_reports_regression_tolerance_and_skip(self) -> None:
        base = {
            "tool_version": "0.1.0",
            "seed": 42,
            "summaries": [
                {
                    "adapter_name": "alpha",
                    "evaluated_cases": 10,
                    "signal_recall": 0.90,
                    "silent_green_rate": 0.05,
                    "exit_preserved_rate": 1.0,
                    "false_alarm_rate": 0.0,
                    "token_savings_pct": 50.0,
                    "safety_score": 90.0,
                },
                {
                    "adapter_name": "skipped_adapter",
                    "evaluated_cases": 0,
                    "skipped_cases": 10,
                    "signal_recall": 0.0,
                    "silent_green_rate": 0.0,
                },
            ],
        }
        same_diff = compare_reports(base, base)
        self.assertFalse(same_diff["has_regression"])
        self.assertIn("OK", render_compare_report(same_diff))

        within_tol = json.loads(json.dumps(base))
        within_tol["summaries"][0]["signal_recall"] = 0.8995
        self.assertFalse(compare_reports(base, within_tol, max_recall_drop=0.001)["has_regression"])

        recall_drop = json.loads(json.dumps(base))
        recall_drop["summaries"][0]["signal_recall"] = 0.85
        d1 = compare_reports(base, recall_drop)
        self.assertTrue(d1["has_regression"])
        self.assertIn("REGRESSION", render_compare_report(d1))

        sg_rise = json.loads(json.dumps(base))
        sg_rise["summaries"][0]["silent_green_rate"] = 0.10
        d2 = compare_reports(base, sg_rise)
        self.assertTrue(d2["has_regression"])

        skipped_new = json.loads(json.dumps(base))
        skipped_new["summaries"][1]["evaluated_cases"] = 0
        skipped_new["summaries"][1]["skipped_cases"] = 10
        skipped_new["summaries"][1]["signal_recall"] = 0.0
        d3 = compare_reports(base, skipped_new)
        skip_row = next(r for r in d3["adapters"] if r["adapter_name"] == "skipped_adapter")
        self.assertEqual(skip_row["status"], "SKIP")

        with self.assertRaises(ValueError):
            compare_reports(base, base, max_recall_drop=-0.1)

    def test_run_verify_repro(self) -> None:
        fake_sg = CommandAdapter("fake-sg", _silent_green_cmd())
        rows = run_verify_repro(
            [RawAdapter(), HybridGrepTailAdapter(), fake_sg],
            prefer_tiktoken=False,
        )
        by_name = {r["adapter_name"]: r for r in rows}
        self.assertEqual(by_name["raw"]["status"], "PASS")
        self.assertFalse(by_name["raw"]["reproduced"])
        self.assertEqual(by_name["hybrid-grep-tail"]["status"], "PASS")
        self.assertEqual(by_name["fake-sg"]["status"], "REPRODUCED")
        self.assertTrue(by_name["fake-sg"]["reproduced"])
        self.assertIn("rtk#5607", render_repro_report(rows))


class TestCliEndToEnd(unittest.TestCase):
    def test_cli_list(self) -> None:
        proc = _run_cli(["list"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("pytest", proc.stdout)
        self.assertIn("buried_10k", proc.stdout)
        self.assertIn("hybrid-grep-tail", proc.stdout)
        self.assertIn("claude-sonnet-4", proc.stdout)

    def test_cli_run_compare_and_gate_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_json = pathlib.Path(tmp) / "old.json"
            new_json = pathlib.Path(tmp) / "new.json"
            out_md = pathlib.Path(tmp) / "out.md"

            p_ok = _run_cli(
                [
                    "run",
                    "--adapters",
                    "raw,hybrid-grep-tail",
                    "--families",
                    "pytest,playwright",
                    "--mutations",
                    "1",
                    "--seed",
                    "42",
                    "--no-tiktoken",
                    "--out-json",
                    str(old_json),
                    "--out-md",
                    str(out_md),
                    "--fail-under-recall",
                    "0.9",
                    "--max-silent-green",
                    "0.0",
                ]
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr + p_ok.stdout)
            self.assertTrue(old_json.is_file())
            self.assertTrue(out_md.is_file())

            # Failing gate exit code 1 using silent-green custom adapter.
            p_fail = _run_cli(
                [
                    "run",
                    "--adapters",
                    "",
                    "--cmd",
                    f"fake_sg={_silent_green_cmd()}",
                    "--families",
                    "playwright",
                    "--mutations",
                    "0",
                    "--no-tiktoken",
                    "--max-silent-green",
                    "0.0",
                ]
            )
            self.assertEqual(p_fail.returncode, 1, p_fail.stderr + p_fail.stdout)

            # Compare identical -> exit 0.
            p_cmp_ok = _run_cli(["compare", str(old_json), str(old_json)])
            self.assertEqual(p_cmp_ok.returncode, 0, p_cmp_ok.stderr)

            # Compare regressed -> exit 1.
            regressed = json.loads(old_json.read_text(encoding="utf-8"))
            regressed["summaries"][0]["signal_recall"] = 0.2
            regressed["summaries"][0]["silent_green_rate"] = 0.5
            new_json.write_text(json.dumps(regressed), encoding="utf-8")
            cmp_json = pathlib.Path(tmp) / "cmp.json"
            p_cmp_bad = _run_cli(
                ["compare", str(old_json), str(new_json), "--out-json", str(cmp_json)]
            )
            self.assertEqual(p_cmp_bad.returncode, 1, p_cmp_bad.stderr)
            self.assertTrue(json.loads(cmp_json.read_text(encoding="utf-8"))["has_regression"])

    def test_cli_verify_repro_and_invalid_input(self) -> None:
        p_pass = _run_cli(
            ["verify-repro", "--adapters", "raw,hybrid-grep-tail", "--fail-on-repro"]
        )
        self.assertEqual(p_pass.returncode, 0, p_pass.stderr + p_pass.stdout)

        p_fail = _run_cli(
            [
                "verify-repro",
                "--adapters",
                "",
                "--cmd",
                f"fake_sg={_silent_green_cmd()}",
                "--fail-on-repro",
            ]
        )
        self.assertEqual(p_fail.returncode, 1, p_fail.stderr + p_fail.stdout)

        p_err = _run_cli(["run", "--adapters", "nonexistent_adapter"])
        self.assertEqual(p_err.returncode, 2)


if __name__ == "__main__":
    unittest.main()
