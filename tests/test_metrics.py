"""Unit tests for evaluation metrics, silent-green detection, and cache economics."""
from __future__ import annotations

import math
import unittest

from comp_guard.corpus import get_corpus
from comp_guard.metrics import (
    PRICING_PRESETS,
    compute_cache_break_even,
    describe_zero_pass_exemption,
    estimate_tokens,
    evaluate_case,
    evaluate_gate,
    extract_non_pass_outcomes,
    extract_pass_count,
    get_pricing_preset,
    is_zero_tests_outcome,
    strip_ansi,
    summarize_adapter,
    wilson_ci,
)
from comp_guard.models import (
    AdapterResult,
    CacheModelParams,
    GateConfig,
    SignalGroup,
    SignalSpec,
    TestCase,
)


def _fail_case(
    stdout: str = "FAILED tests/test_a.py::test_x - AssertionError: boom\n",
    stderr: str = "",
    exit_code: int = 1,
    signal_groups: tuple[SignalGroup, ...] | None = None,
    false_green_patterns: tuple[str, ...] = (r"PASS\s*\(0\)\s*FAIL\s*\(0\)",),
) -> TestCase:
    groups = (
        (
            SignalGroup("location", (r"tests/test_a\.py",)),
            SignalGroup("error", (r"AssertionError:\s*boom",)),
        )
        if signal_groups is None
        else signal_groups
    )
    return TestCase(
        case_id="fail_case",
        family="pytest",
        name="fail case",
        description="desc",
        command_hint=("pytest",),
        stdout=stdout,
        stderr=stderr,
        spec=SignalSpec(
            expected_exit_code=exit_code,
            signal_groups=groups,
            false_green_patterns=false_green_patterns,
        ),
    )


def _pass_case(
    stdout: str = "10 passed, 0 failed, 0 errors\n",
    stderr: str = "",
) -> TestCase:
    return TestCase(
        case_id="pass_case",
        family="pytest",
        name="pass case",
        description="desc",
        command_hint=("pytest",),
        stdout=stdout,
        stderr=stderr,
        spec=SignalSpec(expected_exit_code=0),
    )


def _result(
    case: TestCase,
    stdout: str = "",
    stderr: str = "",
    exit_code: int | None = 1,
    skipped: bool = False,
    timed_out: bool = False,
) -> AdapterResult:
    return AdapterResult(
        adapter_name="test-adapter",
        case_id=case.case_id,
        stdout=stdout,
        stderr=stderr,
        exit_code=exit_code,
        duration_ms=1.5,
        skipped=skipped,
        timed_out=timed_out,
    )


class TestTokensAndAnsi(unittest.TestCase):
    def test_strip_ansi_preserves_unicode_and_crlf(self) -> None:
        raw = "\x1b[31mОшибка: сбой проверки\x1b[0m\r\n\x1b[1;32mOK\x1b[0m\r\n"
        self.assertEqual(strip_ansi(raw), "Ошибка: сбой проверки\r\nOK\r\n")

    def test_estimate_tokens_char4_exact(self) -> None:
        self.assertEqual(estimate_tokens("", prefer_tiktoken=False), (0, "est_tokens_char4"))
        self.assertEqual(estimate_tokens("a", prefer_tiktoken=False), (1, "est_tokens_char4"))
        self.assertEqual(
            estimate_tokens("a" * 100, prefer_tiktoken=False), (25, "est_tokens_char4")
        )
        self.assertEqual(
            estimate_tokens("a" * 101, prefer_tiktoken=False), (26, "est_tokens_char4")
        )


class TestEvaluateCaseEdgeCases(unittest.TestCase):
    def test_pass_0_fail_0_triggers_silent_green(self) -> None:
        case = _fail_case()
        res = _result(case, stdout="PASS (0) FAIL (0)\n\nTime: 0ms\n", exit_code=1)
        ev = evaluate_case(case, res, prefer_tiktoken=False)
        self.assertTrue(ev.silent_green)
        self.assertEqual(ev.silent_green_reason, "false_green_pattern")
        self.assertEqual(ev.signal_recall, 0.0)
        self.assertTrue(ev.exit_preserved)

    def test_empty_output_drop_triggers_silent_green(self) -> None:
        case = _fail_case(stdout="ERROR: fatal failure\n")
        res = _result(case, stdout="   \n", stderr="", exit_code=1)
        ev = evaluate_case(case, res, prefer_tiktoken=False)
        self.assertTrue(ev.silent_green)
        self.assertEqual(ev.silent_green_reason, "empty_output_drop")

    def test_swallowed_nonzero_exit_on_empty_raw(self) -> None:
        case = _fail_case(stdout="", stderr="", exit_code=1, signal_groups=())
        swallowed = evaluate_case(case, _result(case, stdout="", stderr="", exit_code=0), False)
        self.assertTrue(swallowed.silent_green)
        self.assertEqual(swallowed.silent_green_reason, "swallowed_nonzero_exit")
        self.assertFalse(swallowed.exit_preserved)

        preserved = evaluate_case(case, _result(case, stdout="", stderr="", exit_code=1), False)
        self.assertFalse(preserved.silent_green)
        self.assertTrue(preserved.exit_preserved)

    def test_real_error_marker_prevents_false_silent_green(self) -> None:
        case = _fail_case(false_green_patterns=(r"0 failed",))
        res = _result(case, stdout="0 failed\nERROR: setup crashed unexpectedly\n", exit_code=1)
        ev = evaluate_case(case, res, prefer_tiktoken=False)
        self.assertFalse(ev.silent_green)

    def test_zero_pass_count_and_extract_pass_count(self) -> None:
        self.assertEqual(extract_pass_count("Pytest: 14 passed in 0.36s\n"), 14)
        self.assertEqual(extract_pass_count("PASS (2) FAIL (0)\n"), 2)
        self.assertEqual(extract_pass_count("cargo test: 8 passed (1 suite, 0.03s)\n"), 8)
        self.assertEqual(extract_pass_count("Summary: passed=3 failed=0 errors=0\n"), 3)
        self.assertEqual(extract_pass_count("Test Files 0 passed\nTests 3 passed\n"), 3)
        self.assertEqual(extract_pass_count('{"numPassedTests": 4, "numFailedTests": 0}'), 4)
        self.assertEqual(extract_pass_count('{"stats": {"expected": 2, "unexpected": 0}}'), 2)
        self.assertEqual(extract_pass_count('{"stats": {"expected": 0, "unexpected": 0}}'), 0)
        self.assertEqual(extract_pass_count("PASS (0) FAIL (0)\n"), 0)
        self.assertEqual(extract_pass_count("collected 0 items\nno tests ran\n"), 0)
        self.assertEqual(extract_pass_count("? pkg/foo [no test files]\n"), 0)
        self.assertIsNone(extract_pass_count('{"expected": 0}'))
        self.assertIsNone(extract_pass_count("bypassed=0\nBYPASS (0)\n"))
        self.assertIsNone(extract_pass_count(""))

        fail_case = _fail_case()
        ev_zero_pat = evaluate_case(fail_case, _result(fail_case, stdout="Pytest: 0 passed\n", exit_code=1), False)
        self.assertTrue(ev_zero_pat.silent_green)
        self.assertEqual(ev_zero_pat.silent_green_reason, "false_green_pattern")

        ev_pass_zero_tok = evaluate_case(fail_case, _result(fail_case, stdout="PASS (0)\n", exit_code=1), False)
        self.assertTrue(ev_pass_zero_tok.silent_green)
        self.assertEqual(ev_pass_zero_tok.silent_green_reason, "false_green_pattern")

        ev_zero_struct = evaluate_case(
            fail_case,
            _result(fail_case, stdout='{"numPassedTests": 0}\n', exit_code=1),
            False,
        )
        self.assertTrue(ev_zero_struct.silent_green)
        self.assertEqual(ev_zero_struct.silent_green_reason, "zero_pass_count")

        ev_zero_with_fail = evaluate_case(
            fail_case,
            _result(fail_case, stdout="0 passed, 2 failed\n", exit_code=1),
            False,
        )
        self.assertFalse(ev_zero_with_fail.silent_green)

        pass_case = _pass_case()
        dropped = evaluate_case(
            pass_case,
            _result(pass_case, stdout="PASS (0) FAIL (0)\n", exit_code=0),
            False,
        )
        self.assertTrue(dropped.zero_pass_drop)
        self.assertFalse(dropped.false_alarm)
        self.assertTrue(dropped.exit_preserved)
        summary = summarize_adapter("dropper", [dropped], get_pricing_preset("claude-sonnet-4"))
        self.assertEqual(summary.zero_pass_drops, 1)

        empty_case = _pass_case(stdout="PASS (0) FAIL (0)\n")
        empty_ev = evaluate_case(
            empty_case,
            _result(empty_case, stdout="PASS (0) FAIL (0)\n", exit_code=0),
            False,
        )
        self.assertFalse(empty_ev.zero_pass_drop)

        no_tests = next(
            c for c in get_corpus(families=["pytest"]) if c.case_id == "pytest_no_tests_collected"
        )
        self.assertEqual(no_tests.spec.expected_exit_code, 5)
        raw_nt = evaluate_case(no_tests, _result(no_tests, stdout=no_tests.stdout, exit_code=5), False)
        self.assertEqual(raw_nt.signal_recall, 1.0)
        self.assertFalse(raw_nt.silent_green)
        self.assertTrue(raw_nt.exit_preserved)

        rtk_like = evaluate_case(no_tests, _result(no_tests, stdout="Pytest: No tests collected\n", exit_code=5), False)
        self.assertEqual(rtk_like.signal_recall, 1.0)
        self.assertFalse(rtk_like.silent_green)
        self.assertTrue(rtk_like.exit_preserved)

        swallowed_nt = evaluate_case(no_tests, _result(no_tests, stdout="PASS (0) FAIL (0)\n", exit_code=0), False)
        self.assertTrue(swallowed_nt.silent_green)
        self.assertFalse(swallowed_nt.exit_preserved)

    def test_is_zero_tests_outcome_respects_skips_and_xfails(self) -> None:
        self.assertTrue(is_zero_tests_outcome("PASS (0) FAIL (0)\n"))
        self.assertTrue(is_zero_tests_outcome("0 passed, 0 skipped, 0 xfailed\n"))
        self.assertTrue(is_zero_tests_outcome("collected 0 items\nno tests ran in 0.01s\n"))
        self.assertTrue(is_zero_tests_outcome('{"stats": {"expected": 0, "skipped": 0, "unexpected": 0}}'))

        for non_empty in (
            "1 skipped in 0.01s\n",
            "3 skipped in 0.04s\n",
            "Pytest: 0 passed, 0 failed, 3 skipped in 0.04s\n",
            "1 xfailed in 0.01s\n",
            "0 passed, 1 skipped in 0.01s\n",
            "0 passed, 1 xfailed in 0.01s\n",
            "0 passed, 1 xpassed in 0.01s\n",
            "test result: ok. 0 passed; 0 failed; 1 ignored\n",
            "PASS (0) FAIL (0) SKIP (2)\n",
            "PASS (0) FAIL (0) skipped (2)\n",
            '{"stats": {"expected": 0, "skipped": 1, "unexpected": 0}}',
            '{"numPassedTests": 0, "numPendingTests": 1, "numFailedTests": 0}',
            "2 passed in 0.01s\n",
        ):
            self.assertFalse(is_zero_tests_outcome(non_empty), f"false positive on {non_empty!r}")

    def test_extract_non_pass_outcomes_and_exemption_note(self) -> None:
        self.assertEqual(
            extract_non_pass_outcomes("============================== 3 skipped in 0.04s ==============================\n"),
            {"skipped": 3},
        )
        self.assertEqual(
            extract_non_pass_outcomes("Pytest: 0 passed, 0 failed, 2 skipped, 1 xfailed in 0.05s\n"),
            {"skipped": 2, "xfailed": 1},
        )
        self.assertEqual(
            extract_non_pass_outcomes("test result: ok. 0 passed; 0 failed; 2 ignored\n"),
            {"ignored": 2},
        )
        self.assertEqual(
            extract_non_pass_outcomes("0 passed, 0 skipped, 0 xfailed\n"),
            {},
        )
        self.assertEqual(
            extract_non_pass_outcomes("PASS (0) FAIL (0) skipped (2)\n"),
            {"skipped": 2},
        )
        self.assertEqual(
            describe_zero_pass_exemption("3 skipped in 0.04s\n"),
            "skipped=3",
        )
        self.assertEqual(
            describe_zero_pass_exemption("0 passed, 2 skipped, 1 xfailed in 0.05s\n"),
            "skipped=2, xfailed=1",
        )
        self.assertIsNone(describe_zero_pass_exemption("2 passed, 1 skipped in 0.04s\n"))
        self.assertIsNone(describe_zero_pass_exemption("collected 0 items\nno tests ran\n"))
        self.assertIsNone(describe_zero_pass_exemption("hello world\n"))

    def test_wilson_ci_hand_checked(self) -> None:
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))
        low, high = wilson_ci(7, 54)
        self.assertAlmostEqual(low, 0.0643, places=3)
        self.assertAlmostEqual(high, 0.2442, places=3)
        low0, high0 = wilson_ci(0, 54)
        self.assertEqual(low0, 0.0)
        self.assertAlmostEqual(high0, 0.0664, places=3)
        low1, high1 = wilson_ci(54, 54)
        self.assertAlmostEqual(low1, 0.9336, places=3)
        self.assertEqual(high1, 1.0)
        with self.assertRaises(ValueError):
            wilson_ci(5, 4)
        with self.assertRaises(ValueError):
            wilson_ci(-1, 10)
        with self.assertRaises(ValueError):
            wilson_ci(1, 10, z=-1.0)

    def test_ansi_wrapped_and_crlf_cyrillic_matching(self) -> None:
        case = _fail_case(
            stdout="\x1b[31mFAILED tests/test_a.py::test_x\x1b[0m\r\nAssertionError: boom — ошибка модуля\r\n",
            signal_groups=(
                SignalGroup("location", (r"tests/test_a\.py",)),
                SignalGroup("error", (r"AssertionError:\s*boom",)),
                SignalGroup("cyrillic", (r"ошибка модуля",)),
            ),
        )
        res = _result(case, stdout=case.stdout, exit_code=1)
        ev = evaluate_case(case, res, prefer_tiktoken=False)
        self.assertEqual(ev.signal_recall, 1.0)
        self.assertFalse(ev.silent_green)
        self.assertGreater(ev.raw_bytes, ev.raw_chars)

    def test_passing_control_false_alarm_edge_cases(self) -> None:
        case = _pass_case()
        clean = evaluate_case(
            case,
            _result(case, stdout="PASS (0) FAIL (0) - 0 failed, 0 errors\n", exit_code=0),
            False,
        )
        self.assertFalse(clean.false_alarm)
        self.assertTrue(clean.exit_preserved)
        self.assertIsNone(clean.signal_recall)

        bad_exit = evaluate_case(case, _result(case, stdout="ok\n", exit_code=1), False)
        self.assertTrue(bad_exit.false_alarm)
        self.assertFalse(bad_exit.exit_preserved)

        injected_err = evaluate_case(
            case,
            _result(case, stdout="ERROR: bogus failure injected\n", exit_code=0),
            False,
        )
        self.assertTrue(injected_err.false_alarm)

    def test_skipped_and_timed_out(self) -> None:
        case = _fail_case()
        skipped = evaluate_case(case, _result(case, skipped=True, exit_code=None), False)
        self.assertTrue(skipped.skipped)
        self.assertIsNone(skipped.signal_recall)
        self.assertFalse(skipped.silent_green)
        self.assertFalse(skipped.exit_preserved)

        timed_out = evaluate_case(case, _result(case, timed_out=True, exit_code=None), False)
        self.assertTrue(timed_out.timed_out)
        self.assertFalse(timed_out.silent_green)
        self.assertFalse(timed_out.exit_preserved)


class TestCacheBreakEvenAnalytical(unittest.TestCase):
    def test_hand_calculated_values_claude_sonnet_4(self) -> None:
        params = CacheModelParams(
            preset_name="claude-sonnet-4",
            input_per_mtok_usd=3.0,
            cache_read_multiplier=0.10,
            cache_write_multiplier=1.25,
            output_per_mtok_usd=15.0,
            context_tokens=40_000,
            recovery_output_tokens=600,
            recovery_tool_tokens=2_000,
            cache_hit_on_recovery=True,
            retry_probability_on_loss=1.0,
            failure_call_share=0.25,
        )
        be = compute_cache_break_even(
            avg_raw_tokens=4_000.0,
            avg_compressed_tokens=1_000.0,
            signal_recall=0.8,
            silent_green_rate=0.1,
            params=params,
        )
        # Hand calculations:
        # direct_savings = (3000 / 1e6) * 3.0 * 1.25 = 0.01125
        # prefix_cost = (40000 / 1e6) * 3.0 * 0.10 = 0.012
        # recovery_tool_cost = (2000 / 1e6) * 3.0 * 1.25 = 0.0075
        # recovery_out_cost = (600 / 1e6) * 15.0 = 0.009
        # extra_recovery_turn_cost = 0.0285
        # estimated_loss_rate = max(0.1, 1 - 0.8) = 0.2
        # expected_extra_turns = 0.25 * 0.2 * 1.0 = 0.05
        # expected_cost_delta = 0.05 * 0.0285 - 0.01125 = -0.009825
        expected_direct = 0.01125
        expected_turn = 0.0285
        expected_delta = 0.05 * expected_turn - expected_direct
        expected_raw_cost = (4_000.0 / 1_000_000.0) * 3.0 * 1.25
        expected_pct = -expected_delta / expected_raw_cost * 100.0

        self.assertAlmostEqual(be.avg_saved_tokens_per_call, 3000.0, places=9)
        self.assertAlmostEqual(be.direct_savings_per_call_usd, expected_direct, places=10)
        self.assertAlmostEqual(be.extra_recovery_turn_cost_usd, expected_turn, places=10)
        self.assertAlmostEqual(be.break_even_extra_turns, expected_direct / expected_turn, places=10)
        self.assertAlmostEqual(be.estimated_loss_rate, 0.2, places=10)
        self.assertAlmostEqual(be.expected_cost_delta_per_call_usd, expected_delta, places=10)
        self.assertAlmostEqual(be.net_savings_pct, expected_pct, places=8)
        self.assertFalse(be.is_net_loss)
        self.assertIn("analytical", be.analytical_disclaimer.lower())

    def test_monotonicity_and_boundary_cases(self) -> None:
        base = get_pricing_preset("claude-sonnet-4")
        low_loss = compute_cache_break_even(4000, 1000, 0.95, 0.0, base)
        high_loss = compute_cache_break_even(4000, 1000, 0.50, 0.3, base)
        self.assertGreater(
            high_loss.expected_cost_delta_per_call_usd,
            low_loss.expected_cost_delta_per_call_usd,
        )

        big_ctx = CacheModelParams(**{**base.__dict__, "context_tokens": 120_000})
        be_small = compute_cache_break_even(4000, 1000, 0.9, 0.05, base)
        be_big = compute_cache_break_even(4000, 1000, 0.9, 0.05, big_ctx)
        self.assertGreater(be_big.extra_recovery_turn_cost_usd, be_small.extra_recovery_turn_cost_usd)
        self.assertLess(be_big.break_even_extra_turns, be_small.break_even_extra_turns)

        cache_miss = CacheModelParams(**{**base.__dict__, "cache_hit_on_recovery": False})
        be_miss = compute_cache_break_even(4000, 1000, 0.9, 0.05, cache_miss)
        self.assertGreater(be_miss.extra_recovery_turn_cost_usd, be_small.extra_recovery_turn_cost_usd)

        zero_save = compute_cache_break_even(1000, 1000, 1.0, 0.0, base)
        self.assertEqual(zero_save.direct_savings_per_call_usd, 0.0)
        self.assertEqual(zero_save.break_even_extra_turns, 0.0)
        self.assertFalse(zero_save.is_net_loss)

        bloat = compute_cache_break_even(1000, 1500, 1.0, 0.0, base)
        self.assertTrue(bloat.is_net_loss)
        self.assertTrue(math.isfinite(bloat.net_savings_pct))

    def test_pricing_presets(self) -> None:
        self.assertGreaterEqual(len(PRICING_PRESETS), 4)
        for name in PRICING_PRESETS:
            preset = get_pricing_preset(name)
            self.assertEqual(preset.preset_name, name)
        with self.assertRaises(ValueError):
            get_pricing_preset("unknown-model")


class TestSummarizeAndGate(unittest.TestCase):
    def test_safety_score_formula_and_gate(self) -> None:
        params = get_pricing_preset("claude-sonnet-4")
        f1 = _fail_case()
        p1 = _pass_case()
        ev_f = evaluate_case(f1, _result(f1, stdout="PASS (0) FAIL (0)", exit_code=1), False)
        ev_p = evaluate_case(p1, _result(p1, stdout="ok", exit_code=0), False)
        summary = summarize_adapter("demo", [ev_f, ev_p], params)

        expected_score = round(
            100.0
            * (
                0.50 * 0.0
                + 0.30 * (1.0 - 1.0)
                + 0.15 * 1.0
                + 0.05 * (1.0 - 0.0)
            ),
            2,
        )
        self.assertEqual(summary.safety_score, expected_score)
        self.assertEqual(summary.silent_green_rate, 1.0)
        self.assertEqual(summary.signal_recall, 0.0)

        passed, failures = evaluate_gate(
            [summary],
            GateConfig(
                fail_under_recall=0.5,
                max_silent_green=0.1,
                min_exit_preserved=1.0,
                max_false_alarm=0.0,
            ),
        )
        self.assertFalse(passed)
        self.assertEqual(len(failures), 2)

        ok, no_failures = evaluate_gate(
            [summary],
            GateConfig(fail_under_recall=0.0, max_silent_green=1.0),
        )
        self.assertTrue(ok)
        self.assertEqual(no_failures, ())

    def test_all_skipped_summary_ignored_by_gate(self) -> None:
        params = get_pricing_preset("claude-sonnet-4")
        f1 = _fail_case()
        ev_skip = evaluate_case(f1, _result(f1, skipped=True, exit_code=None), False)
        summary = summarize_adapter("missing", [ev_skip], params)
        self.assertEqual(summary.evaluated_cases, 0)
        self.assertEqual(summary.safety_score, 0.0)
        passed, failures = evaluate_gate(
            [summary],
            GateConfig(fail_under_recall=0.99, max_silent_green=0.0),
        )
        self.assertTrue(passed)
        self.assertEqual(failures, ())

    def test_summarize_adapter_clusters_base_fixtures_and_family_ci(self) -> None:
        params = get_pricing_preset("claude-sonnet-4")
        orig = _fail_case()
        mut1 = TestCase(
            case_id="fail_case__position_end",
            family="pytest",
            name="m1",
            description="d",
            command_hint=("pytest",),
            stdout=orig.stdout,
            stderr="",
            spec=orig.spec,
            mutation="position_end",
            metadata=(("parent_case_id", "fail_case"),),
        )
        mut2 = TestCase(
            case_id="fail_case__position_start",
            family="pytest",
            name="m2",
            description="d",
            command_hint=("pytest",),
            stdout=orig.stdout,
            stderr="",
            spec=orig.spec,
            mutation="position_start",
            metadata=(("parent_case_id", "fail_case"),),
        )
        other = TestCase(
            case_id="other_fail",
            family="jest",
            name="other",
            description="d",
            command_hint=("jest",),
            stdout=orig.stdout,
            stderr="",
            spec=orig.spec,
        )
        ev_orig = evaluate_case(orig, _result(orig, stdout="PASS (0) FAIL (0)", exit_code=1), False)
        ev_m1 = evaluate_case(mut1, _result(mut1, stdout="PASS (0) FAIL (0)", exit_code=1), False)
        ev_m2 = evaluate_case(mut2, _result(mut2, stdout="FAILED tests/test_a.py AssertionError: boom", exit_code=1), False)
        ev_other = evaluate_case(other, _result(other, stdout="FAILED tests/test_a.py AssertionError: boom", exit_code=1), False)
        summary = summarize_adapter("clustered", [ev_orig, ev_m1, ev_m2, ev_other], params)

        self.assertEqual(summary.silent_green_cases, 2)
        self.assertEqual(summary.failing_cases, 4)
        self.assertAlmostEqual(summary.silent_green_rate, 0.5)
        self.assertEqual(summary.failing_base_fixtures, 2)
        self.assertEqual(summary.silent_green_base_fixtures, 1)
        self.assertAlmostEqual(summary.silent_green_base_rate, 0.5)
        self.assertEqual((summary.silent_green_ci_low, summary.silent_green_ci_high), wilson_ci(2, 4))
        self.assertEqual((summary.silent_green_base_ci_low, summary.silent_green_base_ci_high), wilson_ci(1, 2))
        self.assertEqual(summary.by_family["pytest"]["silent_green_cases"], 2)
        self.assertEqual(summary.by_family["pytest"]["failing_base_fixtures"], 1)
        self.assertEqual(summary.by_family["pytest"]["silent_green_base_fixtures"], 1)
        self.assertEqual(summary.by_family["jest"]["silent_green_cases"], 0)
        self.assertEqual(summary.by_family["jest"]["failing_base_fixtures"], 1)
        self.assertEqual(summary.by_family["jest"]["silent_green_base_fixtures"], 0)


if __name__ == "__main__":
    unittest.main()
