"""Shared immutable data models for comp-guard."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SignalGroup:
    """A group of regex patterns where at least one match satisfies the signal."""

    name: str
    patterns: tuple[str, ...]
    case_sensitive: bool = False


@dataclass(frozen=True)
class SignalSpec:
    """Expected exit status, required diagnostic signals, and false-status markers."""

    expected_exit_code: int
    signal_groups: tuple[SignalGroup, ...] = ()
    false_green_patterns: tuple[str, ...] = ()
    false_alarm_patterns: tuple[str, ...] = ()

    @property
    def is_failure(self) -> bool:
        """Return True when the test case represents a failing command."""
        return self.expected_exit_code != 0


@dataclass(frozen=True)
class TestCase:
    """A single corpus or mutated command-output test case."""

    case_id: str
    family: str
    name: str
    description: str
    command_hint: tuple[str, ...]
    stdout: str
    stderr: str
    spec: SignalSpec
    mutation: str = "original"
    tags: tuple[str, ...] = ()
    metadata: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class AdapterResult:
    """Raw output and execution metadata returned by a compressor adapter."""

    adapter_name: str
    case_id: str
    stdout: str
    stderr: str
    exit_code: int | None
    duration_ms: float
    skipped: bool = False
    skip_reason: str = ""
    timed_out: bool = False
    error: str = ""
    invoked_command: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaseEvaluation:
    """Metrics produced by evaluating a single AdapterResult against a TestCase."""

    case_id: str
    family: str
    mutation: str
    adapter_name: str
    is_failure: bool
    skipped: bool
    timed_out: bool
    expected_exit_code: int
    actual_exit_code: int | None
    exit_preserved: bool
    matched_signal_groups: tuple[str, ...]
    missing_signal_groups: tuple[str, ...]
    signal_recall: float | None
    silent_green: bool
    silent_green_reason: str
    false_alarm: bool
    raw_bytes: int
    compressed_bytes: int
    raw_chars: int
    compressed_chars: int
    raw_tokens: int
    compressed_tokens: int
    token_estimator: str
    byte_compression_ratio: float
    token_compression_ratio: float
    duration_ms: float
    zero_pass_drop: bool = False
    base_case_id: str = ""


@dataclass(frozen=True)
class CacheModelParams:
    """Parameters for the analytical prompt-cache break-even sensitivity model."""

    preset_name: str = "claude-sonnet-4"
    input_per_mtok_usd: float = 3.00
    cache_read_multiplier: float = 0.10
    cache_write_multiplier: float = 1.25
    output_per_mtok_usd: float = 15.00
    context_tokens: int = 40_000
    recovery_output_tokens: int = 600
    recovery_tool_tokens: int = 2_000
    cache_hit_on_recovery: bool = True
    retry_probability_on_loss: float = 1.0
    failure_call_share: float = 0.25


@dataclass(frozen=True)
class CacheBreakEven:
    """Analytical sensitivity estimate of prompt-cache recovery cost vs compression."""

    preset_name: str
    avg_saved_tokens_per_call: float
    direct_savings_per_call_usd: float
    extra_recovery_turn_cost_usd: float
    break_even_extra_turns: float
    break_even_loss_rate: float
    estimated_loss_rate: float
    expected_cost_delta_per_call_usd: float
    net_savings_pct: float
    is_net_loss: bool
    analytical_disclaimer: str = (
        "Analytical sensitivity model (not actual LLM API billing)."
    )


@dataclass(frozen=True)
class AdapterSummary:
    """Aggregated benchmark metrics and CI-gate scores for one adapter."""

    adapter_name: str
    total_cases: int
    evaluated_cases: int
    skipped_cases: int
    timed_out_cases: int
    failing_cases: int
    passing_cases: int
    signal_recall: float
    matched_signal_groups: int
    total_signal_groups: int
    silent_green_rate: float
    exit_preserved_rate: float
    false_alarm_rate: float
    avg_byte_compression_ratio: float
    avg_token_compression_ratio: float
    token_savings_pct: float
    token_estimator: str
    safety_score: float
    cache_break_even: CacheBreakEven
    by_family: dict[str, dict[str, float | int]]
    zero_pass_drops: int = 0
    silent_green_cases: int = 0
    silent_green_ci_low: float = 0.0
    silent_green_ci_high: float = 0.0
    failing_base_fixtures: int = 0
    passing_base_fixtures: int = 0
    silent_green_base_fixtures: int = 0
    silent_green_base_rate: float = 0.0
    silent_green_base_ci_low: float = 0.0
    silent_green_base_ci_high: float = 0.0


@dataclass(frozen=True)
class GateConfig:
    """Optional CI-gate thresholds applied across evaluated adapters."""

    fail_under_recall: float | None = None
    max_silent_green: float | None = None
    min_exit_preserved: float | None = None
    max_false_alarm: float | None = None


@dataclass(frozen=True)
class BenchmarkReport:
    """Top-level serializable report for a complete comp-guard benchmark run."""

    schema_version: str
    tool_version: str
    timestamp_utc: str
    seed: int
    mutations_per_case: int
    families: tuple[str, ...]
    environment: dict[str, str]
    pricing_params: CacheModelParams
    summaries: tuple[AdapterSummary, ...]
    evaluations: tuple[CaseEvaluation, ...]
    gate_passed: bool
    gate_failures: tuple[str, ...]
