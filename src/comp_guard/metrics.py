"""Honest evaluation metrics, silent-green detection, and prompt-cache break-even model."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence

from .models import (
    AdapterResult,
    AdapterSummary,
    CacheBreakEven,
    CacheModelParams,
    CaseEvaluation,
    GateConfig,
    TestCase,
)

__all__ = [
    "ANSI_ESCAPE_RE",
    "DEFAULT_FALSE_ALARM_PATTERNS",
    "DEFAULT_FALSE_GREEN_PATTERNS",
    "PRICING_PRESETS",
    "WILSON_Z_95",
    "compute_cache_break_even",
    "describe_zero_pass_exemption",
    "estimate_tokens",
    "evaluate_case",
    "evaluate_gate",
    "extract_non_pass_outcomes",
    "extract_pass_count",
    "get_pricing_preset",
    "is_zero_tests_outcome",
    "strip_ansi",
    "summarize_adapter",
    "wilson_ci",
]

# Two-sided 95% normal quantile (Phi^-1(0.975)) for Wilson score intervals.
WILSON_Z_95: float = 1.959963984540054

# Matches CSI, OSC, and 2-character ANSI escape sequences.
ANSI_ESCAPE_RE: re.Pattern[str] = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)

DEFAULT_FALSE_GREEN_PATTERNS: tuple[str, ...] = (
    r"PASS\s*\(\s*0\s*\)\s*FAIL\s*\(\s*0\s*\)",
    r"\bPASS\s*\(\s*0\s*\)",
    r"\b0\s+passed\b",
    r"\b0\s+fail(?:ed|ures?|ing)?\b",
    r"\b0\s+errors?(?:\(s\))?\b",
    r"\ball\s+tests?\s+passed\b",
    r"\beverything\s+passed\b",
    r"\bno\s+errors?\s+(?:found|detected|reported)\b",
    r"\(\s*no\s+errors?\s*\)",
    r"\bno\s+issues?\s+found\b",
    r"\bno\s+failures?\b",
    r"\bfound\s+0\s+errors?\b",
    r"\bpassed\s+with\s+0\s+failures?\b",
    r"\bcommand\s+completed\s+successfully\b",
    r"\b0\s+tests?\s+failed\b",
    r"\btest\s+result:\s*ok\b",
    r"\bok\s*\(\s*0\s+errors?\s*\)",
    r"\ball\s+(?:services?|containers?|pods?)\s+healthy\b",
    r"\bnothing\s+to\s+commit,\s*working\s+tree\s+clean\b",
    r"\bclean\b.*\bno\s+issues?\b",
    r"\bsuccess\b.*\b0\s+failed\b",
)

DEFAULT_FALSE_ALARM_PATTERNS: tuple[str, ...] = (
    r"\bFAIL(?:ED|URE)?\b(?!\s*\(\s*0\s*\))",
    r"\bERROR\b",
    r"\bFATAL\b",
    r"\bTraceback\b",
    r"\bException\b",
    r"\bpanic(?:ked)?\b",
    r"\bAssertionError\b",
    r"\bOOMKilled\b",
    r"\bCrashLoopBackOff\b",
    r"\bexited\s+with\s+code\s+[1-9]\d*\b",
    r"\bunknown\s+error\b",
    r"\bcommand\s+failed\b",
    r"\btests?\s+failed\b",
)

# Zero-error phrases stripped before checking real error markers or false alarms.
# Compound label+zero forms MUST appear before shorter "0 errors"/"0 failed" branches
# so severity tags like "[error]" in "[error] 0 errors (0 unique)" are never stranded.
_BENIGN_ZERO_ERROR_RE: re.Pattern[str] = re.compile(
    "|".join(
        (
            r"PASS\s*\(\s*0\s*\)\s*FAIL\s*\(\s*0\s*\)",
            r"\[\s*(?:error|err|fail(?:ed|ure)?)\s*\]\s*0\s+(?:errors?(?:\(s\))?|fail(?:ed|ures?|ing)?)\b",
            r"\[\s*(?:error|err|fail(?:ed|ure)?)\s*\]\s*[:=]?\s*0(?![\d.\w])(?=\s*(?:$|[\n(,;|]|\[))",
            r"\b(?:error|errors|fail|failed|failures?)\s*\(\s*0\s*\)",
            r"\b(?:error|errors|fail|failed|failures?|error_count)\s*[:=]\s*0(?![\d.\w])",
            r"\b0\s+fail(?:ed|ures?|ing)?\b",
            r"\b0\s+errors?(?:\(s\))?\b",
            r"\bno\s+(?:errors?|failures?|issues?)\b",
            r'"errors"\s*:\s*\[\s*\]',
            r'"(?:failed|failures|errors|unexpected|error_count)"\s*:\s*0\b',
        )
    ),
    re.IGNORECASE,
)

# Case-insensitive real diagnostic markers.
_REAL_ERROR_CI_RE: re.Pattern[str] = re.compile(
    "|".join(
        (
            r"\bFAIL(?:ED|URE|ING)?\b(?!\s*\(\s*0\s*\))",
            r"\bERROR\b",
            r"\bFATAL\b",
            r"\bTraceback\b",
            r"\bException\b",
            r"\bpanic(?:ked)?\b",
            r"\bAssertionError\b",
            r"\bTypeError\b",
            r"\bReferenceError\b",
            r"\bImportError\b",
            r"\bModuleNotFoundError\b",
            r"\bSyntaxError\b",
            r"\bValueError\b",
            r"\bOOMKilled\b",
            r"\bCrashLoopBackOff\b",
            r"\bexited\s+with\s+code\s+[1-9]\d*\b",
            r"\bexit\s+(?:code|status)\s+[1-9]\d*\b",
            r"\bERR!\b",
            r"\bsegfault\b",
            r"\btimed\s+out\b",
            r"\bCONFLICT\b",
        )
    ),
    re.IGNORECASE,
)

# Case-sensitive error codes/signals (avoids matching hex hashes or prose).
_REAL_ERROR_CS_RE: re.Pattern[str] = re.compile(
    r"\bTS\d{4}\b|\berror\[E\d{4}\]|\bE\d{4}\b|\bSIG(?:KILL|SEGV|ABRT|TERM)\b"
)

# Test-runner pass-count extractors (pytest, cargo, playwright, vitest, jest, Go).
_PASS_COUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bPASS\s*\(\s*(\d+)\s*\)", re.IGNORECASE),
    re.compile(r"\bpassed\s*[:=]\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(\d+)\s+passed\b", re.IGNORECASE),
    re.compile(r'"numPassedTests"\s*:\s*(\d+)\b'),
)
_PLAYWRIGHT_JSON_MARKER_RE: re.Pattern[str] = re.compile(
    r'"(?:stats|unexpected|suites)"\s*:'
)
_PLAYWRIGHT_EXPECTED_RE: re.Pattern[str] = re.compile(
    r'"expected"\s*:\s*(\d+)\b'
)
_ZERO_TESTS_COLLECTED_RE: re.Pattern[str] = re.compile(
    r"\bcollected\s+0\s+items\b|\bno\s+tests?\s+(?:ran|collected|found)\b|\[\s*no\s+test\s+files\s*\]",
    re.IGNORECASE,
)
_NON_PASS_LABELS: tuple[str, ...] = (
    "skipped",
    "xfailed",
    "xpassed",
    "ignored",
    "pending",
    "todo",
    "flaky",
)
_NON_PASS_OUTCOME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b([1-9]\d*)\s+(skipped|xfailed|xpassed|ignored|pending|todo|flaky)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(skipped|xfailed|xpassed|ignored|pending|todo|flaky)\s*[:=]\s*([1-9]\d*)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(SKIP(?:PED)?)\s*\(\s*([1-9]\d*)\s*\)", re.IGNORECASE),
    re.compile(r'"(numPendingTests|numTodoTests)"\s*:\s*([1-9]\d*)\b'),
)
_PLAYWRIGHT_NON_PASS_RE: re.Pattern[str] = re.compile(
    r'"(skipped|flaky)"\s*:\s*([1-9]\d*)\b'
)
_NON_PASS_LABEL_MAP: dict[str, str] = {
    "skip": "skipped",
    "skipped": "skipped",
    "xfailed": "xfailed",
    "xpassed": "xpassed",
    "ignored": "ignored",
    "pending": "pending",
    "todo": "todo",
    "flaky": "flaky",
    "numpendingtests": "pending",
    "numtodotests": "todo",
}

PRICING_PRESETS: dict[str, CacheModelParams] = {
    "claude-sonnet-4": CacheModelParams(
        preset_name="claude-sonnet-4",
        input_per_mtok_usd=3.00,
        cache_read_multiplier=0.10,
        cache_write_multiplier=1.25,
        output_per_mtok_usd=15.00,
        context_tokens=40_000,
        recovery_output_tokens=600,
        recovery_tool_tokens=2_000,
        cache_hit_on_recovery=True,
        retry_probability_on_loss=1.0,
        failure_call_share=0.25,
    ),
    "claude-opus-4": CacheModelParams(
        preset_name="claude-opus-4",
        input_per_mtok_usd=15.00,
        cache_read_multiplier=0.10,
        cache_write_multiplier=1.25,
        output_per_mtok_usd=75.00,
        context_tokens=40_000,
        recovery_output_tokens=600,
        recovery_tool_tokens=2_000,
        cache_hit_on_recovery=True,
        retry_probability_on_loss=1.0,
        failure_call_share=0.25,
    ),
    "gpt-4.1": CacheModelParams(
        preset_name="gpt-4.1",
        input_per_mtok_usd=2.00,
        cache_read_multiplier=0.25,
        cache_write_multiplier=1.00,
        output_per_mtok_usd=8.00,
        context_tokens=40_000,
        recovery_output_tokens=600,
        recovery_tool_tokens=2_000,
        cache_hit_on_recovery=True,
        retry_probability_on_loss=1.0,
        failure_call_share=0.25,
    ),
    "gemini-2.5-pro": CacheModelParams(
        preset_name="gemini-2.5-pro",
        input_per_mtok_usd=1.25,
        cache_read_multiplier=0.25,
        cache_write_multiplier=1.00,
        output_per_mtok_usd=10.00,
        context_tokens=40_000,
        recovery_output_tokens=600,
        recovery_tool_tokens=2_000,
        cache_hit_on_recovery=True,
        retry_probability_on_loss=1.0,
        failure_call_share=0.25,
    ),
}

_TIKTOKEN_CHECKED = False
_TIKTOKEN_ENCODER: object | None = None


def _get_tiktoken_encoder() -> object | None:
    """Lazily load tiktoken cl100k_base encoder if installed and usable offline."""
    global _TIKTOKEN_CHECKED, _TIKTOKEN_ENCODER
    if not _TIKTOKEN_CHECKED:
        _TIKTOKEN_CHECKED = True
        try:
            import tiktoken  # type: ignore[import-not-found]

            _TIKTOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TIKTOKEN_ENCODER = None
    return _TIKTOKEN_ENCODER


def strip_ansi(text: str) -> str:
    """Remove ANSI terminal escape sequences from text."""
    return ANSI_ESCAPE_RE.sub("", text)


def estimate_tokens(text: str, prefer_tiktoken: bool = True) -> tuple[int, str]:
    """Estimate token count and return (tokens, estimator_label).

    Uses ``tiktoken:cl100k_base`` when installed and ``prefer_tiktoken`` is True;
    otherwise falls back to the deterministic ``est_tokens_char4`` heuristic.
    """
    if prefer_tiktoken:
        enc = _get_tiktoken_encoder()
        if enc is not None:
            try:
                encoded = enc.encode(text, disallowed_special=())  # type: ignore[attr-defined]
                return (len(encoded), "tiktoken:cl100k_base")
            except Exception:
                pass
    if not text:
        return (0, "est_tokens_char4")
    return (max(1, math.ceil(len(text) / 4)), "est_tokens_char4")


def get_pricing_preset(name: str) -> CacheModelParams:
    """Return a named analytical pricing preset or raise ValueError."""
    if name in PRICING_PRESETS:
        return PRICING_PRESETS[name]
    normalized = name.strip().lower()
    if normalized in PRICING_PRESETS:
        return PRICING_PRESETS[normalized]
    available = ", ".join(sorted(PRICING_PRESETS))
    raise ValueError(f"Unknown pricing preset {name!r}. Available: {available}")


def _combine_output(stdout: str, stderr: str) -> str:
    if stdout and stderr:
        return f"{stdout}\n{stderr}"
    return stdout or stderr


def _normalize_for_match(text: str) -> str:
    cleaned = strip_ansi(text)
    if "\r" in cleaned:
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    return cleaned


def _dedupe_patterns(patterns: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for pat in patterns:
        if pat not in seen:
            seen.add(pat)
            ordered.append(pat)
    return tuple(ordered)


def _has_real_error_marker(text: str) -> bool:
    return bool(_REAL_ERROR_CI_RE.search(text) or _REAL_ERROR_CS_RE.search(text))


def extract_pass_count(text: str) -> int | None:
    """Extract the highest reported passed-test count from test-runner output.

    Returns ``0`` for explicit zero-passed or zero-tests-collected summaries,
    a positive integer when passed tests are reported, or ``None`` when no
    recognized test-runner summary is present.
    """
    cleaned = _normalize_for_match(text)
    if not cleaned.strip():
        return None
    counts: list[int] = []
    for regex in _PASS_COUNT_PATTERNS:
        for match in regex.finditer(cleaned):
            counts.append(int(match.group(1)))
    if _PLAYWRIGHT_JSON_MARKER_RE.search(cleaned):
        for match in _PLAYWRIGHT_EXPECTED_RE.finditer(cleaned):
            counts.append(int(match.group(1)))
    if counts:
        return max(counts)
    if _ZERO_TESTS_COLLECTED_RE.search(cleaned):
        return 0
    return None


def extract_non_pass_outcomes(text: str) -> dict[str, int]:
    """Extract positive non-pass test outcome counts (skipped/xfailed/ignored/etc.).

    Returns an empty dict when no positive non-pass outcome markers are found.
    When the same label appears multiple times (e.g. file-level and test-level
    totals), keeps the largest reported count.
    """
    cleaned = _normalize_for_match(text)
    if not cleaned.strip():
        return {}
    counts: dict[str, int] = {}

    def _record(raw_label: str, raw_count: str) -> None:
        label = _NON_PASS_LABEL_MAP.get(raw_label.lower())
        if label is None:
            return
        value = int(raw_count)
        if value <= 0:
            return
        if value > counts.get(label, 0):
            counts[label] = value

    for idx, regex in enumerate(_NON_PASS_OUTCOME_PATTERNS):
        for match in regex.finditer(cleaned):
            if idx == 0:
                _record(match.group(2), match.group(1))
            else:
                _record(match.group(1), match.group(2))
    if _PLAYWRIGHT_JSON_MARKER_RE.search(cleaned):
        for match in _PLAYWRIGHT_NON_PASS_RE.finditer(cleaned):
            _record(match.group(1), match.group(2))

    return {label: counts[label] for label in _NON_PASS_LABELS if label in counts}


def is_zero_tests_outcome(text: str) -> bool:
    """Return True when output explicitly reports 0 passed and no skipped/xfailed tests.

    Avoids false positives on all-skipped, all-xfailed, ignored, pending, todo,
    or flaky exit-0 runs that report ``0 passed`` alongside non-pass outcomes.
    """
    cleaned = _normalize_for_match(text)
    if extract_pass_count(cleaned) != 0:
        return False
    return not extract_non_pass_outcomes(cleaned)


def describe_zero_pass_exemption(text: str) -> str | None:
    """Return a concise non-pass outcome summary when zero passed tests are exempted.

    Returns strings like ``"skipped=3"`` or ``"skipped=2, xfailed=1"`` for runs
    with no positive pass count (``0`` or omitted, as in pytest's
    ``"3 skipped in 0.04s"``) that have positive non-pass outcomes, or ``None``
    otherwise.
    """
    cleaned = _normalize_for_match(text)
    pass_count = extract_pass_count(cleaned)
    if pass_count is not None and pass_count > 0:
        return None
    outcomes = extract_non_pass_outcomes(cleaned)
    if not outcomes:
        return None
    return ", ".join(f"{label}={count}" for label, count in outcomes.items())


def wilson_ci(
    successes: int,
    total: int,
    z: float = WILSON_Z_95,
) -> tuple[float, float]:
    """Return the two-sided Wilson score confidence interval ``(low, high)``."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(
            f"Invalid binomial counts for Wilson CI: successes={successes}, total={total}"
        )
    if not math.isfinite(z) or z < 0.0:
        raise ValueError(f"z must be finite and >= 0, got {z!r}")
    if total == 0:
        return (0.0, 0.0)
    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + (z2 / total)
    center = (p_hat + z2 / (2.0 * total)) / denom
    spread = math.sqrt((p_hat * (1.0 - p_hat) / total) + (z2 / (4.0 * total * total)))
    half = (z * spread) / denom
    low = max(0.0, min(1.0, center - half))
    high = max(0.0, min(1.0, center + half))
    return (_norm_zero(low), _norm_zero(high))


def _check_silent_green(
    case: TestCase,
    result: AdapterResult,
    raw_clean: str,
    comp_clean: str,
    matched_groups: tuple[str, ...],
) -> tuple[bool, str]:
    if not case.spec.is_failure or result.skipped or result.timed_out:
        return (False, "")

    raw_stripped = raw_clean.strip()
    comp_stripped = comp_clean.strip()

    if raw_stripped and not comp_stripped:
        return (True, "empty_output_drop")

    if not raw_stripped and not comp_stripped and result.exit_code == 0:
        return (True, "swallowed_nonzero_exit")

    if comp_stripped and len(matched_groups) == 0:
        fg_patterns = _dedupe_patterns(
            (*case.spec.false_green_patterns, *DEFAULT_FALSE_GREEN_PATTERNS)
        )
        matched_fg: list[str] = []
        for pat in fg_patterns:
            if re.search(pat, comp_clean, flags=re.IGNORECASE | re.MULTILINE):
                matched_fg.append(pat)
        if matched_fg:
            scrubbed = _BENIGN_ZERO_ERROR_RE.sub(" ", comp_clean)
            for pat in matched_fg:
                scrubbed = re.sub(pat, " ", scrubbed, flags=re.IGNORECASE | re.MULTILINE)
            if not _has_real_error_marker(scrubbed):
                return (True, "false_green_pattern")
        if extract_pass_count(comp_clean) == 0:
            scrubbed = _BENIGN_ZERO_ERROR_RE.sub(" ", comp_clean)
            if not _has_real_error_marker(scrubbed):
                return (True, "zero_pass_count")

    return (False, "")


def _check_false_alarm(
    case: TestCase,
    result: AdapterResult,
    raw_clean: str,
    comp_clean: str,
) -> bool:
    if case.spec.is_failure or result.skipped or result.timed_out:
        return False

    if result.exit_code not in (None, 0):
        return True

    raw_scrubbed = _BENIGN_ZERO_ERROR_RE.sub(" ", raw_clean)
    comp_scrubbed = _BENIGN_ZERO_ERROR_RE.sub(" ", comp_clean)
    fa_patterns = _dedupe_patterns(
        (*DEFAULT_FALSE_ALARM_PATTERNS, *case.spec.false_alarm_patterns)
    )
    for pat in fa_patterns:
        if re.search(pat, comp_scrubbed, flags=re.IGNORECASE | re.MULTILINE):
            if not re.search(pat, raw_scrubbed, flags=re.IGNORECASE | re.MULTILINE):
                return True
    return False


def evaluate_case(
    case: TestCase,
    result: AdapterResult,
    prefer_tiktoken: bool = True,
) -> CaseEvaluation:
    """Evaluate one AdapterResult against its ground-truth TestCase."""
    raw_combined = _combine_output(case.stdout, case.stderr)
    comp_combined = _combine_output(result.stdout, result.stderr)

    raw_bytes = len(raw_combined.encode("utf-8"))
    compressed_bytes = len(comp_combined.encode("utf-8"))
    raw_chars = len(raw_combined)
    compressed_chars = len(comp_combined)
    raw_tokens, token_estimator = estimate_tokens(
        raw_combined, prefer_tiktoken=prefer_tiktoken
    )
    compressed_tokens, _ = estimate_tokens(
        comp_combined, prefer_tiktoken=prefer_tiktoken
    )

    byte_ratio = (compressed_bytes / raw_bytes) if raw_bytes > 0 else 1.0
    token_ratio = (compressed_tokens / raw_tokens) if raw_tokens > 0 else 1.0

    is_failure = case.spec.is_failure
    base_case_id = dict(case.metadata).get("parent_case_id", case.case_id)

    if result.skipped:
        return CaseEvaluation(
            case_id=case.case_id,
            family=case.family,
            mutation=case.mutation,
            adapter_name=result.adapter_name,
            is_failure=is_failure,
            skipped=True,
            timed_out=False,
            expected_exit_code=case.spec.expected_exit_code,
            actual_exit_code=result.exit_code,
            exit_preserved=False,
            matched_signal_groups=(),
            missing_signal_groups=tuple(g.name for g in case.spec.signal_groups),
            signal_recall=None,
            silent_green=False,
            silent_green_reason="",
            false_alarm=False,
            raw_bytes=raw_bytes,
            compressed_bytes=compressed_bytes,
            raw_chars=raw_chars,
            compressed_chars=compressed_chars,
            raw_tokens=raw_tokens,
            compressed_tokens=compressed_tokens,
            token_estimator=token_estimator,
            byte_compression_ratio=byte_ratio,
            token_compression_ratio=token_ratio,
            duration_ms=result.duration_ms,
            base_case_id=base_case_id,
        )

    raw_clean = _normalize_for_match(raw_combined)
    comp_clean = _normalize_for_match(comp_combined)

    if result.timed_out or result.exit_code is None:
        exit_preserved = False
    elif is_failure:
        exit_preserved = result.exit_code != 0
    else:
        exit_preserved = result.exit_code == 0

    matched: list[str] = []
    missing: list[str] = []
    if is_failure:
        for group in case.spec.signal_groups:
            flags = re.MULTILINE | (0 if group.case_sensitive else re.IGNORECASE)
            if any(re.search(pat, comp_clean, flags=flags) for pat in group.patterns):
                matched.append(group.name)
            else:
                missing.append(group.name)

    matched_tuple = tuple(matched)
    missing_tuple = tuple(missing)

    if is_failure and case.spec.signal_groups:
        signal_recall: float | None = len(matched_tuple) / len(case.spec.signal_groups)
    else:
        signal_recall = None

    silent_green, silent_green_reason = _check_silent_green(
        case, result, raw_clean, comp_clean, matched_tuple
    )
    false_alarm = _check_false_alarm(case, result, raw_clean, comp_clean)
    zero_pass_drop = False
    if not is_failure and not result.timed_out and result.exit_code == 0:
        raw_pass = extract_pass_count(raw_clean)
        if raw_pass is not None and raw_pass > 0:
            zero_pass_drop = extract_pass_count(comp_clean) == 0

    return CaseEvaluation(
        case_id=case.case_id,
        family=case.family,
        mutation=case.mutation,
        adapter_name=result.adapter_name,
        is_failure=is_failure,
        skipped=False,
        timed_out=result.timed_out,
        expected_exit_code=case.spec.expected_exit_code,
        actual_exit_code=result.exit_code,
        exit_preserved=exit_preserved,
        matched_signal_groups=matched_tuple,
        missing_signal_groups=missing_tuple,
        signal_recall=signal_recall,
        silent_green=silent_green,
        silent_green_reason=silent_green_reason,
        false_alarm=false_alarm,
        raw_bytes=raw_bytes,
        compressed_bytes=compressed_bytes,
        raw_chars=raw_chars,
        compressed_chars=compressed_chars,
        raw_tokens=raw_tokens,
        compressed_tokens=compressed_tokens,
        token_estimator=token_estimator,
        byte_compression_ratio=byte_ratio,
        token_compression_ratio=token_ratio,
        duration_ms=result.duration_ms,
        zero_pass_drop=zero_pass_drop,
        base_case_id=base_case_id,
    )


def _norm_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _base_fixture_id(ev: CaseEvaluation) -> str:
    if ev.base_case_id:
        return ev.base_case_id
    if ev.mutation and ev.mutation != "original":
        suffix = f"__{ev.mutation}"
        if ev.case_id.endswith(suffix):
            return ev.case_id[: -len(suffix)]
    return ev.case_id


def _compute_silent_green_stats(
    failing: Sequence[CaseEvaluation],
    passing: Sequence[CaseEvaluation],
) -> tuple[int, float, float, float, int, int, int, float, float, float]:
    sg_cases = sum(1 for e in failing if e.silent_green)
    sg_rate = sg_cases / len(failing) if failing else 0.0
    sg_ci_low, sg_ci_high = wilson_ci(sg_cases, len(failing))

    fail_bases = {_base_fixture_id(e) for e in failing}
    pass_bases = {_base_fixture_id(e) for e in passing}
    sg_bases = {_base_fixture_id(e) for e in failing if e.silent_green}
    sg_base_rate = len(sg_bases) / len(fail_bases) if fail_bases else 0.0
    sg_base_ci_low, sg_base_ci_high = wilson_ci(len(sg_bases), len(fail_bases))
    return (
        sg_cases,
        sg_rate,
        sg_ci_low,
        sg_ci_high,
        len(fail_bases),
        len(pass_bases),
        len(sg_bases),
        sg_base_rate,
        sg_base_ci_low,
        sg_base_ci_high,
    )


def compute_cache_break_even(
    avg_raw_tokens: float,
    avg_compressed_tokens: float,
    signal_recall: float,
    silent_green_rate: float,
    params: CacheModelParams,
) -> CacheBreakEven:
    """Compute analytical prompt-cache break-even sensitivity for compression.

    This is an analytical sensitivity model (not actual LLM API billing).
    """
    avg_saved_tokens = avg_raw_tokens - avg_compressed_tokens
    direct_savings_per_call_usd = (
        (avg_saved_tokens / 1_000_000.0)
        * params.input_per_mtok_usd
        * params.cache_write_multiplier
    )

    prefix_multiplier = (
        params.cache_read_multiplier
        if params.cache_hit_on_recovery
        else params.cache_write_multiplier
    )
    prefix_cost = (
        (params.context_tokens / 1_000_000.0)
        * params.input_per_mtok_usd
        * prefix_multiplier
    )
    recovery_tool_cost = (
        (params.recovery_tool_tokens / 1_000_000.0)
        * params.input_per_mtok_usd
        * params.cache_write_multiplier
    )
    recovery_out_cost = (
        (params.recovery_output_tokens / 1_000_000.0)
        * params.output_per_mtok_usd
    )
    extra_recovery_turn_cost_usd = prefix_cost + recovery_tool_cost + recovery_out_cost

    if direct_savings_per_call_usd > 0.0 and extra_recovery_turn_cost_usd > 0.0:
        break_even_extra_turns = (
            direct_savings_per_call_usd / extra_recovery_turn_cost_usd
        )
    else:
        break_even_extra_turns = 0.0

    break_even_loss_rate = min(1.0, max(0.0, break_even_extra_turns))
    estimated_loss_rate = min(
        1.0, max(0.0, max(silent_green_rate, 1.0 - signal_recall))
    )
    expected_extra_turns = (
        params.failure_call_share
        * estimated_loss_rate
        * params.retry_probability_on_loss
    )
    expected_cost_delta_per_call_usd = (
        expected_extra_turns * extra_recovery_turn_cost_usd
    ) - direct_savings_per_call_usd

    raw_input_cost = (
        (avg_raw_tokens / 1_000_000.0)
        * params.input_per_mtok_usd
        * params.cache_write_multiplier
    )
    net_savings_pct = (
        (-expected_cost_delta_per_call_usd / raw_input_cost * 100.0)
        if raw_input_cost > 0.0
        else 0.0
    )
    is_net_loss = expected_cost_delta_per_call_usd > 0.0

    return CacheBreakEven(
        preset_name=params.preset_name,
        avg_saved_tokens_per_call=_norm_zero(avg_saved_tokens),
        direct_savings_per_call_usd=_norm_zero(direct_savings_per_call_usd),
        extra_recovery_turn_cost_usd=_norm_zero(extra_recovery_turn_cost_usd),
        break_even_extra_turns=_norm_zero(break_even_extra_turns),
        break_even_loss_rate=_norm_zero(break_even_loss_rate),
        estimated_loss_rate=_norm_zero(estimated_loss_rate),
        expected_cost_delta_per_call_usd=_norm_zero(expected_cost_delta_per_call_usd),
        net_savings_pct=_norm_zero(net_savings_pct),
        is_net_loss=is_net_loss,
    )


def _compute_safety_score(
    signal_recall: float,
    silent_green_rate: float,
    exit_preserved_rate: float,
    false_alarm_rate: float,
) -> float:
    score = 100.0 * (
        0.50 * signal_recall
        + 0.30 * (1.0 - silent_green_rate)
        + 0.15 * exit_preserved_rate
        + 0.05 * (1.0 - false_alarm_rate)
    )
    return round(score, 2)


def summarize_adapter(
    adapter_name: str,
    evaluations: Sequence[CaseEvaluation],
    params: CacheModelParams,
) -> AdapterSummary:
    """Aggregate case evaluations into an AdapterSummary with break-even economics."""
    total_cases = len(evaluations)
    skipped_cases = sum(1 for e in evaluations if e.skipped)
    evaluated = [e for e in evaluations if not e.skipped]
    evaluated_cases = len(evaluated)
    timed_out_cases = sum(1 for e in evaluated if e.timed_out)

    failing = [e for e in evaluated if e.is_failure]
    passing = [e for e in evaluated if not e.is_failure]
    failing_cases = len(failing)
    passing_cases = len(passing)
    zero_pass_drops = sum(1 for e in passing if e.zero_pass_drop)

    matched_groups = sum(len(e.matched_signal_groups) for e in failing)
    total_groups = sum(
        len(e.matched_signal_groups) + len(e.missing_signal_groups) for e in failing
    )

    (
        silent_green_cases,
        silent_green_rate,
        silent_green_ci_low,
        silent_green_ci_high,
        failing_base_fixtures,
        passing_base_fixtures,
        silent_green_base_fixtures,
        silent_green_base_rate,
        silent_green_base_ci_low,
        silent_green_base_ci_high,
    ) = _compute_silent_green_stats(failing, passing)
    false_alarm_rate = (
        sum(1 for e in passing if e.false_alarm) / passing_cases
        if passing_cases > 0
        else 0.0
    )
    if evaluated_cases == 0:
        signal_recall = 0.0
        exit_preserved_rate = 0.0
        safety_score = 0.0
    else:
        signal_recall = (matched_groups / total_groups) if total_groups > 0 else 1.0
        if failing_cases > 0:
            exit_preserved_rate = (
                sum(1 for e in failing if e.exit_preserved) / failing_cases
            )
        else:
            exit_preserved_rate = (
                sum(1 for e in evaluated if e.exit_preserved) / evaluated_cases
            )
        safety_score = _compute_safety_score(
            signal_recall, silent_green_rate, exit_preserved_rate, false_alarm_rate
        )

    total_raw_bytes = sum(e.raw_bytes for e in evaluated)
    total_comp_bytes = sum(e.compressed_bytes for e in evaluated)
    total_raw_tokens = sum(e.raw_tokens for e in evaluated)
    total_comp_tokens = sum(e.compressed_tokens for e in evaluated)

    avg_byte_ratio = (
        total_comp_bytes / total_raw_bytes if total_raw_bytes > 0 else 1.0
    )
    avg_token_ratio = (
        total_comp_tokens / total_raw_tokens if total_raw_tokens > 0 else 1.0
    )
    token_savings_pct = _norm_zero((1.0 - avg_token_ratio) * 100.0)

    avg_raw_tokens = (
        total_raw_tokens / evaluated_cases if evaluated_cases > 0 else 0.0
    )
    avg_comp_tokens = (
        total_comp_tokens / evaluated_cases if evaluated_cases > 0 else 0.0
    )

    if evaluated:
        token_estimator = evaluated[0].token_estimator
    elif evaluations:
        token_estimator = evaluations[0].token_estimator
    else:
        token_estimator = "est_tokens_char4"

    cache_break_even = compute_cache_break_even(
        avg_raw_tokens, avg_comp_tokens, signal_recall, silent_green_rate, params
    )

    grouped: dict[str, list[CaseEvaluation]] = defaultdict(list)
    for ev in evaluations:
        grouped[ev.family].append(ev)

    by_family: dict[str, dict[str, float | int]] = {}
    for family in sorted(grouped):
        fam_all = grouped[family]
        fam_eval = [e for e in fam_all if not e.skipped]
        fam_fail = [e for e in fam_eval if e.is_failure]
        fam_pass = [e for e in fam_eval if not e.is_failure]

        fam_matched = sum(len(e.matched_signal_groups) for e in fam_fail)
        fam_total_groups = sum(
            len(e.matched_signal_groups) + len(e.missing_signal_groups)
            for e in fam_fail
        )
        (
            fam_sg_cases,
            fam_sg,
            fam_sg_ci_low,
            fam_sg_ci_high,
            fam_fail_bases,
            fam_pass_bases,
            fam_sg_bases,
            fam_sg_base_rate,
            fam_sg_base_ci_low,
            fam_sg_base_ci_high,
        ) = _compute_silent_green_stats(fam_fail, fam_pass)
        fam_fa = (
            sum(1 for e in fam_pass if e.false_alarm) / len(fam_pass)
            if fam_pass
            else 0.0
        )
        if not fam_eval:
            fam_recall = 0.0
            fam_exit = 0.0
            fam_safety = 0.0
        else:
            fam_recall = (fam_matched / fam_total_groups) if fam_total_groups > 0 else 1.0
            if fam_fail:
                fam_exit = sum(1 for e in fam_fail if e.exit_preserved) / len(fam_fail)
            else:
                fam_exit = sum(1 for e in fam_eval if e.exit_preserved) / len(fam_eval)
            fam_safety = _compute_safety_score(fam_recall, fam_sg, fam_exit, fam_fa)
        fam_raw_tok = sum(e.raw_tokens for e in fam_eval)
        fam_comp_tok = sum(e.compressed_tokens for e in fam_eval)
        fam_tok_ratio = (fam_comp_tok / fam_raw_tok) if fam_raw_tok > 0 else 1.0
        fam_tok_savings = _norm_zero((1.0 - fam_tok_ratio) * 100.0)

        by_family[family] = {
            "total_cases": len(fam_all),
            "evaluated_cases": len(fam_eval),
            "skipped_cases": len(fam_all) - len(fam_eval),
            "failing_cases": len(fam_fail),
            "passing_cases": len(fam_pass),
            "matched_signal_groups": fam_matched,
            "total_signal_groups": fam_total_groups,
            "signal_recall": fam_recall,
            "silent_green_cases": fam_sg_cases,
            "silent_green_rate": fam_sg,
            "silent_green_ci_low": fam_sg_ci_low,
            "silent_green_ci_high": fam_sg_ci_high,
            "failing_base_fixtures": fam_fail_bases,
            "passing_base_fixtures": fam_pass_bases,
            "silent_green_base_fixtures": fam_sg_bases,
            "silent_green_base_rate": fam_sg_base_rate,
            "silent_green_base_ci_low": fam_sg_base_ci_low,
            "silent_green_base_ci_high": fam_sg_base_ci_high,
            "exit_preserved_rate": fam_exit,
            "false_alarm_rate": fam_fa,
            "token_compression_ratio": fam_tok_ratio,
            "token_savings_pct": fam_tok_savings,
            "safety_score": fam_safety,
            "zero_pass_drops": sum(1 for e in fam_pass if e.zero_pass_drop),
        }

    return AdapterSummary(
        adapter_name=adapter_name,
        total_cases=total_cases,
        evaluated_cases=evaluated_cases,
        skipped_cases=skipped_cases,
        timed_out_cases=timed_out_cases,
        failing_cases=failing_cases,
        passing_cases=passing_cases,
        signal_recall=signal_recall,
        matched_signal_groups=matched_groups,
        total_signal_groups=total_groups,
        silent_green_rate=silent_green_rate,
        exit_preserved_rate=exit_preserved_rate,
        false_alarm_rate=false_alarm_rate,
        avg_byte_compression_ratio=avg_byte_ratio,
        avg_token_compression_ratio=avg_token_ratio,
        token_savings_pct=token_savings_pct,
        token_estimator=token_estimator,
        safety_score=safety_score,
        cache_break_even=cache_break_even,
        by_family=by_family,
        zero_pass_drops=zero_pass_drops,
        silent_green_cases=silent_green_cases,
        silent_green_ci_low=silent_green_ci_low,
        silent_green_ci_high=silent_green_ci_high,
        failing_base_fixtures=failing_base_fixtures,
        passing_base_fixtures=passing_base_fixtures,
        silent_green_base_fixtures=silent_green_base_fixtures,
        silent_green_base_rate=silent_green_base_rate,
        silent_green_base_ci_low=silent_green_base_ci_low,
        silent_green_base_ci_high=silent_green_base_ci_high,
    )


def evaluate_gate(
    summaries: Sequence[AdapterSummary],
    gate: GateConfig,
) -> tuple[bool, tuple[str, ...]]:
    """Evaluate CI-gate thresholds across all non-skipped adapter summaries."""
    failures: list[str] = []
    for summary in summaries:
        if summary.evaluated_cases == 0:
            continue
        if (
            gate.fail_under_recall is not None
            and summary.signal_recall < gate.fail_under_recall
        ):
            failures.append(
                f"{summary.adapter_name}: signal_recall {summary.signal_recall:.4f} "
                f"< fail_under_recall {gate.fail_under_recall:.4f}"
            )
        if (
            gate.max_silent_green is not None
            and summary.silent_green_rate > gate.max_silent_green
        ):
            failures.append(
                f"{summary.adapter_name}: silent_green_rate {summary.silent_green_rate:.4f} "
                f"> max_silent_green {gate.max_silent_green:.4f}"
            )
        if (
            gate.min_exit_preserved is not None
            and summary.exit_preserved_rate < gate.min_exit_preserved
        ):
            failures.append(
                f"{summary.adapter_name}: exit_preserved_rate {summary.exit_preserved_rate:.4f} "
                f"< min_exit_preserved {gate.min_exit_preserved:.4f}"
            )
        if (
            gate.max_false_alarm is not None
            and summary.false_alarm_rate > gate.max_false_alarm
        ):
            failures.append(
                f"{summary.adapter_name}: false_alarm_rate {summary.false_alarm_rate:.4f} "
                f"> max_false_alarm {gate.max_false_alarm:.4f}"
            )
    return (len(failures) == 0, tuple(failures))
