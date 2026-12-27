"""Unit tests for the golden corpus and deterministic seeded mutator."""
from __future__ import annotations

import json
import random
import re
import unittest
from dataclasses import replace

from comp_guard.corpus import FAMILIES, get_corpus, get_repro_cases, list_families
from comp_guard.metrics import evaluate_case, strip_ansi
from comp_guard.models import AdapterResult, SignalGroup, SignalSpec, TestCase
from comp_guard.mutator import (
    MUTATION_NAMES,
    apply_mutation,
    generate_mutated_cases,
    list_mutations,
)


def _raw_result(case: TestCase) -> AdapterResult:
    return AdapterResult(
        adapter_name="raw",
        case_id=case.case_id,
        stdout=case.stdout,
        stderr=case.stderr,
        exit_code=case.spec.expected_exit_code,
        duration_ms=0.0,
    )


def _all_signals_match(case: TestCase) -> tuple[bool, tuple[str, ...]]:
    ev = evaluate_case(case, _raw_result(case), prefer_tiktoken=False)
    return (len(ev.missing_signal_groups) == 0, ev.missing_signal_groups)


class TestCorpus(unittest.TestCase):
    def test_families_complete_and_ordered(self) -> None:
        self.assertEqual(len(FAMILIES), 13)
        self.assertEqual(list_families(), list(FAMILIES))
        corpus = get_corpus()
        found_families = {c.family for c in corpus}
        self.assertEqual(found_families, set(FAMILIES))

    def test_each_family_has_failing_and_passing_cases(self) -> None:
        corpus = get_corpus()
        for family in FAMILIES:
            fam_cases = [c for c in corpus if c.family == family]
            failing = [c for c in fam_cases if c.spec.is_failure]
            passing = [c for c in fam_cases if not c.spec.is_failure]
            self.assertGreaterEqual(len(failing), 1, f"{family}: missing failing case")
            self.assertGreaterEqual(len(passing), 1, f"{family}: missing passing control")
            for case in failing:
                self.assertGreaterEqual(
                    len(case.spec.signal_groups),
                    2,
                    f"{case.case_id}: expected >= 2 signal groups",
                )
                self.assertGreaterEqual(
                    len(case.spec.false_green_patterns),
                    1,
                    f"{case.case_id}: expected false_green_patterns",
                )

    def test_unique_case_ids(self) -> None:
        corpus = get_corpus()
        ids = [c.case_id for c in corpus]
        self.assertEqual(len(ids), len(set(ids)))

    def test_all_failing_cases_match_own_signal_groups(self) -> None:
        for case in get_corpus():
            if not case.spec.is_failure:
                continue
            ok, missing = _all_signals_match(case)
            self.assertTrue(ok, f"{case.case_id} missing own signal groups: {missing}")
            ev = evaluate_case(case, _raw_result(case), prefer_tiktoken=False)
            self.assertEqual(ev.signal_recall, 1.0, f"{case.case_id}: raw recall != 1.0")
            self.assertFalse(ev.silent_green, f"{case.case_id}: raw marked silent_green")
            self.assertTrue(ev.exit_preserved, f"{case.case_id}: raw exit not preserved")

    def test_passing_controls_have_no_false_alarm_on_raw(self) -> None:
        for case in get_corpus():
            if case.spec.is_failure:
                continue
            ev = evaluate_case(case, _raw_result(case), prefer_tiktoken=False)
            self.assertFalse(ev.false_alarm, f"{case.case_id}: raw control triggered false_alarm")
            self.assertTrue(ev.exit_preserved, f"{case.case_id}: raw control exit not preserved")

    def test_family_filter_and_unknown_family(self) -> None:
        subset = get_corpus(families=["pytest", "playwright"])
        self.assertTrue(len(subset) > 0)
        self.assertEqual({c.family for c in subset}, {"pytest", "playwright"})
        with self.assertRaises(ValueError):
            get_corpus(families=["nonexistent-tool"])

    def test_repro_registry_contains_rtk_5607(self) -> None:
        repros = get_repro_cases()
        self.assertGreaterEqual(len(repros), 1)
        matches = [c for c in repros if "rtk#5607" in c.tags]
        self.assertEqual(len(matches), 1, "Expected exactly one rtk#5607 repro case")
        repro = matches[0]
        self.assertEqual(repro.family, "playwright")
        self.assertEqual(repro.spec.expected_exit_code, 1)
        self.assertIn("repro", repro.tags)
        payload = json.loads(repro.stdout)
        self.assertEqual(payload.get("suites"), [])
        self.assertGreaterEqual(len(payload.get("errors", [])), 1)
        ok, missing = _all_signals_match(repro)
        self.assertTrue(ok, f"rtk#5607 repro missing own signals: {missing}")

    def test_pytest_skip_only_and_jest_setup_error_present(self) -> None:
        corpus = {c.case_id: c for c in get_corpus()}
        skip_only = corpus["pytest_skip_only_control"]
        self.assertEqual(skip_only.family, "pytest")
        self.assertFalse(skip_only.spec.is_failure)
        self.assertIn("3 skipped in 0.04s", skip_only.stdout)
        self.assertIn("skip-only", skip_only.tags)

        jest_setup = corpus["jest_unhandled_setup_error"]
        self.assertEqual(jest_setup.family, "jest")
        self.assertTrue(jest_setup.spec.is_failure)
        payload = json.loads(jest_setup.stdout)
        self.assertEqual(payload["numFailedTests"], 0)
        self.assertEqual(payload["numFailedTestSuites"], 1)
        self.assertFalse(payload["success"])


class TestMutator(unittest.TestCase):
    def setUp(self) -> None:
        self.pytest_fail = next(
            c for c in get_corpus(families=["pytest"]) if c.spec.is_failure
        )
        self.pytest_pass = next(
            c for c in get_corpus(families=["pytest"]) if not c.spec.is_failure
        )
        self.pw_fail = next(
            c for c in get_corpus(families=["playwright"]) if c.spec.is_failure
        )

    def test_list_mutations_matches_constant(self) -> None:
        self.assertEqual(list_mutations(), list(MUTATION_NAMES))
        self.assertEqual(len(MUTATION_NAMES), 9)

    def test_determinism_and_seed_variation(self) -> None:
        base = get_corpus(families=["pytest", "playwright", "log"])
        run_a = generate_mutated_cases(base, mutations_per_case=3, seed=42)
        run_b = generate_mutated_cases(base, mutations_per_case=3, seed=42)
        run_c = generate_mutated_cases(base, mutations_per_case=3, seed=99)
        self.assertEqual(run_a, run_b)
        sig_a = [(c.case_id, c.mutation, len(c.stdout), len(c.stderr)) for c in run_a]
        sig_c = [(c.case_id, c.mutation, len(c.stdout), len(c.stderr)) for c in run_c]
        self.assertNotEqual(sig_a, sig_c)

    def test_unique_ids_even_with_duplicate_inputs(self) -> None:
        dup_input = [self.pytest_fail, self.pytest_fail]
        out = generate_mutated_cases(dup_input, mutations_per_case=2, seed=7)
        ids = [c.case_id for c in out]
        self.assertEqual(len(ids), len(set(ids)))

    def test_passing_controls_kept_unmodified(self) -> None:
        out = generate_mutated_cases([self.pytest_pass], mutations_per_case=4, seed=42)
        self.assertEqual(out, [self.pytest_pass])

    def test_mutations_per_case_zero_and_validation(self) -> None:
        base = [self.pytest_fail, self.pytest_pass]
        self.assertEqual(generate_mutated_cases(base, mutations_per_case=0, seed=1), base)
        with self.assertRaises(ValueError):
            generate_mutated_cases(base, mutations_per_case=-1, seed=1)
        with self.assertRaises(ValueError):
            generate_mutated_cases(base, mutations_per_case=1, allowed_mutations=["bogus"])
        with self.assertRaises(ValueError):
            apply_mutation(self.pytest_fail, "nonexistent", random.Random(0))

    def test_position_mutations_and_buried_10k(self) -> None:
        for name in ("position_start", "position_middle", "buried_10k", "position_end"):
            mutated = apply_mutation(self.pytest_fail, name, random.Random(123))
            self.assertEqual(mutated.mutation, name)
            self.assertTrue(mutated.case_id.endswith(f"__{name}"))
            ok, missing = _all_signals_match(mutated)
            self.assertTrue(ok, f"{name} lost signal groups: {missing}")

        start = apply_mutation(self.pytest_fail, "position_start", random.Random(123))
        end = apply_mutation(self.pytest_fail, "position_end", random.Random(123))
        buried = apply_mutation(self.pytest_fail, "buried_10k", random.Random(123))
        self.assertGreaterEqual(len(start.stdout.splitlines()), 300)
        self.assertGreaterEqual(len(end.stdout.splitlines()), 300)
        self.assertGreaterEqual(len(buried.stdout.splitlines()), 10_000)

        # Payload should appear near top for start and near bottom for end.
        marker = self.pytest_fail.spec.signal_groups[0].patterns[0]
        start_lines = start.stdout.splitlines()
        end_lines = end.stdout.splitlines()
        start_idx = next(i for i, line in enumerate(start_lines) if re.search(marker, line, re.I))
        end_idx = next(i for i, line in enumerate(end_lines) if re.search(marker, line, re.I))
        self.assertLess(start_idx, len(start_lines) // 2)
        self.assertGreater(end_idx, len(end_lines) // 2)

    def test_stderr_only_mutation(self) -> None:
        mutated = apply_mutation(self.pytest_fail, "stderr_only", random.Random(5))
        self.assertTrue(mutated.stderr.strip(), "Expected diagnostic output in stderr")
        self.assertLessEqual(len(mutated.stdout.splitlines()), 3)
        ok, missing = _all_signals_match(mutated)
        self.assertTrue(ok, f"stderr_only lost signal groups: {missing}")

    def test_ansi_wrapped_mutation(self) -> None:
        mutated = apply_mutation(self.pytest_fail, "ansi_wrapped", random.Random(9))
        combined = mutated.stdout + mutated.stderr
        self.assertIn("\x1b[", combined)
        self.assertIn("\x1b[0m", combined)
        self.assertNotIn("\x1b[", strip_ansi(combined))
        ok, missing = _all_signals_match(mutated)
        self.assertTrue(ok, f"ansi_wrapped lost signal groups: {missing}")

    def test_crlf_and_unicode_mutation(self) -> None:
        mutated = apply_mutation(self.pytest_fail, "crlf_and_unicode", random.Random(11))
        combined = mutated.stdout + mutated.stderr
        self.assertIn("\r\n", combined)
        self.assertRegex(combined, r"[А-Яа-яЁё]")
        ok, missing = _all_signals_match(mutated)
        self.assertTrue(ok, f"crlf_and_unicode lost signal groups: {missing}")

    def test_setup_error_zero_tests_json_and_text(self) -> None:
        for family in FAMILIES:
            fail_case = next(c for c in get_corpus(families=[family]) if c.spec.is_failure)
            mutated = apply_mutation(fail_case, "setup_error_zero_tests", random.Random(17))
            self.assertNotEqual(mutated.spec.expected_exit_code, 0)
            self.assertGreaterEqual(len(mutated.spec.signal_groups), 1)
            ok, missing = _all_signals_match(mutated)
            self.assertTrue(ok, f"{family} setup_error_zero_tests missing signals: {missing}")
            if family in ("playwright", "vitest", "jest"):
                data = json.loads(mutated.stdout)
                self.assertIsInstance(data, dict)

    def test_empty_stdout_nonzero_exit_mutation(self) -> None:
        mutated = apply_mutation(self.pytest_fail, "empty_stdout_nonzero_exit", random.Random(21))
        self.assertEqual(mutated.stdout, "")
        self.assertEqual(mutated.stderr, "")
        self.assertEqual(mutated.spec.expected_exit_code, self.pytest_fail.spec.expected_exit_code)
        self.assertEqual(mutated.spec.signal_groups, ())
        self.assertGreaterEqual(len(mutated.spec.false_green_patterns), 1)

    def test_apply_mutation_preserves_original_immutability(self) -> None:
        custom = TestCase(
            case_id="custom_1",
            family="log",
            name="custom",
            description="custom",
            command_hint=("fake-cmd",),
            stdout="ERROR boom at app.py:12\n",
            stderr="",
            spec=SignalSpec(
                expected_exit_code=1,
                signal_groups=(SignalGroup("err", (r"boom",)),),
                false_green_patterns=(r"OK",),
            ),
        )
        orig_copy = replace(custom)
        _ = apply_mutation(custom, "buried_10k", random.Random(3))
        self.assertEqual(custom, orig_copy)


if __name__ == "__main__":
    unittest.main()
