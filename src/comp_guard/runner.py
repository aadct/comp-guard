"""Benchmark orchestration, repro verification, comparison, and env metadata."""
from __future__ import annotations

from datetime import datetime, timezone
import math
import os
import platform
import shutil
import subprocess
import tempfile
from typing import Any, Sequence

from comp_guard.adapters import BaseAdapter
from comp_guard.corpus import FAMILIES, get_corpus, get_repro_cases
from comp_guard.metrics import (
    evaluate_case,
    evaluate_gate,
    get_pricing_preset,
    strip_ansi,
    summarize_adapter,
)
from comp_guard.models import (
    AdapterSummary,
    BenchmarkReport,
    CacheModelParams,
    CaseEvaluation,
    GateConfig,
)
from comp_guard.mutator import generate_mutated_cases

SCHEMA_VERSION = "1.0"
TOOL_VERSION = "0.1.0"
DEFAULT_ADAPTERS: tuple[str, ...] = (
    "raw",
    "head-tail",
    "tail-200",
    "hybrid-grep-tail",
    "rtk",
)
DEFAULT_REPRO_ADAPTERS: tuple[str, ...] = ("raw", "hybrid-grep-tail", "rtk")


def _detect_rtk_version() -> str:
    """Return sanitized ``rtk --version`` string without exposing paths or host state."""
    rtk_bin = shutil.which("rtk")
    if not rtk_bin:
        return "not_installed"
    try:
        with tempfile.TemporaryDirectory(prefix="comp_guard_ver_") as td:
            env = {
                "PATH": os.environ.get("PATH", ""),
                "HOME": td,
                "XDG_DATA_HOME": os.path.join(td, "data"),
                "XDG_CONFIG_HOME": os.path.join(td, "config"),
                "RTK_TELEMETRY_DISABLED": "1",
                "LC_ALL": "C.UTF-8",
            }
            proc = subprocess.run(
                [rtk_bin, "--version"],
                cwd=td,
                env=env,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
            )
        output = (proc.stdout or proc.stderr or "").strip()
        if not output:
            return f"unknown (exit {proc.returncode})"
        first_line = output.splitlines()[0].strip()
        # Strip any accidental filesystem path prefix from the executable name.
        if "/" in first_line or "\\" in first_line:
            parts = first_line.split()
            if parts and ("/" in parts[0] or "\\" in parts[0]):
                parts[0] = os.path.basename(parts[0])
                first_line = " ".join(parts)
        return first_line[:80]
    except Exception:
        return "unavailable"


def collect_environment() -> dict[str, str]:
    """Collect sanitized environment metadata safe for public benchmark reports.

    Intentionally excludes hostnames, usernames, working directories, private paths,
    environment variables, and binary filesystem paths.
    """
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "os": platform.system(),
        "os_release": platform.release(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "rtk_version": _detect_rtk_version(),
    }


def _to_finite_float(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _validate_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    strict_gt: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if strict_gt and not (f > min_value):
            raise ValueError(f"{name} must be > {min_value}, got {value}")
        if not strict_gt and f < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return f


def _validate_gate(gate: GateConfig) -> None:
    for field_name in (
        "fail_under_recall",
        "max_silent_green",
        "min_exit_preserved",
        "max_false_alarm",
    ):
        value = getattr(gate, field_name)
        if value is not None:
            _validate_finite_float(field_name, value)


def _to_int_optional(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_explicitly_skipped(entry: dict[str, Any]) -> bool:
    if "evaluated_cases" not in entry:
        return False
    val = _to_int_optional(entry["evaluated_cases"])
    return val is not None and val <= 0


def run_benchmark(
    adapters: Sequence[BaseAdapter],
    *,
    families: Sequence[str] | None = None,
    mutations_per_case: int = 2,
    seed: int = 42,
    allowed_mutations: Sequence[str] | None = None,
    pricing_params: CacheModelParams | None = None,
    gate: GateConfig | None = None,
    timeout_sec: float = 15.0,
    prefer_tiktoken: bool = True,
) -> BenchmarkReport:
    """Execute the golden corpus and seeded mutations across all provided adapters."""
    if not adapters:
        raise ValueError("At least one adapter is required to run a benchmark.")
    _validate_finite_float("timeout_sec", timeout_sec, min_value=0.0, strict_gt=True)
    gate_cfg = gate if gate is not None else GateConfig()
    _validate_gate(gate_cfg)

    base_cases = get_corpus(families)
    if not base_cases:
        raise ValueError("Selected families produced zero test cases.")
    used_families = tuple(
        fam for fam in FAMILIES if any(case.family == fam for case in base_cases)
    )
    all_cases = generate_mutated_cases(
        base_cases,
        mutations_per_case=mutations_per_case,
        seed=seed,
        allowed_mutations=allowed_mutations,
    )

    params = (
        pricing_params
        if pricing_params is not None
        else get_pricing_preset("claude-sonnet-4")
    )

    all_evaluations: list[CaseEvaluation] = []
    summaries: list[AdapterSummary] = []

    for adapter in adapters:
        adapter_evals: list[CaseEvaluation] = []
        for case in all_cases:
            result = adapter.run(case, timeout_sec=timeout_sec)
            ev = evaluate_case(case, result, prefer_tiktoken=prefer_tiktoken)
            adapter_evals.append(ev)
        all_evaluations.extend(adapter_evals)
        summaries.append(summarize_adapter(adapter.name, adapter_evals, params))

    gate_passed, gate_failures = evaluate_gate(summaries, gate_cfg)
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    return BenchmarkReport(
        schema_version=SCHEMA_VERSION,
        tool_version=TOOL_VERSION,
        timestamp_utc=timestamp_utc,
        seed=seed,
        mutations_per_case=mutations_per_case,
        families=used_families,
        environment=collect_environment(),
        pricing_params=params,
        summaries=tuple(summaries),
        evaluations=tuple(all_evaluations),
        gate_passed=gate_passed,
        gate_failures=gate_failures,
    )


def run_verify_repro(
    adapters: Sequence[BaseAdapter],
    *,
    timeout_sec: float = 15.0,
    prefer_tiktoken: bool = True,
) -> list[dict[str, Any]]:
    """Run known-regression reproducer cases (e.g. rtk#5607) against adapters."""
    if not adapters:
        raise ValueError("At least one adapter is required to verify repro cases.")
    _validate_finite_float("timeout_sec", timeout_sec, min_value=0.0, strict_gt=True)

    repro_cases = get_repro_cases()
    rows: list[dict[str, Any]] = []

    for case in repro_cases:
        meta = dict(case.metadata)
        repro_id = meta.get("repro_id", case.case_id)
        issue = meta.get("issue", "")
        for adapter in adapters:
            result = adapter.run(case, timeout_sec=timeout_sec)
            ev = evaluate_case(case, result, prefer_tiktoken=prefer_tiktoken)
            combined_out = strip_ansi(
                f"{result.stdout}\n{result.stderr}"
                if (result.stdout and result.stderr)
                else (result.stdout or result.stderr)
            ).strip()
            preview = " ".join(combined_out.split())[:160]
            if ev.skipped:
                reproduced = False
                status = "SKIPPED"
            else:
                reproduced = bool(
                    ev.timed_out
                    or ev.silent_green
                    or (ev.is_failure and not ev.exit_preserved)
                    or (ev.signal_recall is not None and ev.signal_recall < 1.0)
                )
                status = "REPRODUCED" if reproduced else "PASS"

            rows.append(
                {
                    "repro_id": repro_id,
                    "issue": issue,
                    "case_id": case.case_id,
                    "family": case.family,
                    "name": case.name,
                    "adapter_name": adapter.name,
                    "skipped": ev.skipped,
                    "skip_reason": result.skip_reason,
                    "timed_out": ev.timed_out,
                    "status": status,
                    "reproduced": reproduced,
                    "expected_exit_code": ev.expected_exit_code,
                    "actual_exit_code": ev.actual_exit_code,
                    "exit_preserved": ev.exit_preserved,
                    "signal_recall": ev.signal_recall,
                    "matched_signal_groups": list(ev.matched_signal_groups),
                    "missing_signal_groups": list(ev.missing_signal_groups),
                    "silent_green": ev.silent_green,
                    "silent_green_reason": ev.silent_green_reason,
                    "raw_tokens": ev.raw_tokens,
                    "compressed_tokens": ev.compressed_tokens,
                    "duration_ms": round(ev.duration_ms, 2),
                    "compressed_preview": preview,
                }
            )

    return rows


def compare_reports(
    old_data: dict[str, Any],
    new_data: dict[str, Any],
    max_recall_drop: float = 0.001,
    max_silent_green_increase: float = 0.001,
) -> dict[str, Any]:
    """Compare two JSON benchmark report dicts and flag safety regressions."""
    if not isinstance(old_data, dict) or not isinstance(new_data, dict):
        raise ValueError("Both benchmark reports must be JSON objects.")
    old_summaries = old_data.get("summaries")
    new_summaries = new_data.get("summaries")
    if not isinstance(old_summaries, list) or not isinstance(new_summaries, list):
        raise ValueError("Both benchmark reports must contain a 'summaries' list.")
    max_recall_drop = _validate_finite_float(
        "max_recall_drop", max_recall_drop, min_value=0.0
    )
    max_silent_green_increase = _validate_finite_float(
        "max_silent_green_increase", max_silent_green_increase, min_value=0.0
    )

    old_map: dict[str, dict[str, Any]] = {}
    for entry in old_summaries:
        if isinstance(entry, dict) and "adapter_name" in entry:
            old_map[str(entry["adapter_name"])] = entry

    new_map: dict[str, dict[str, Any]] = {}
    for entry in new_summaries:
        if isinstance(entry, dict) and "adapter_name" in entry:
            new_map[str(entry["adapter_name"])] = entry

    common_names = [name for name in old_map if name in new_map]
    removed_adapters = [name for name in old_map if name not in new_map]
    added_adapters = [name for name in new_map if name not in old_map]

    rows: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []

    for name in common_names:
        old_s = old_map[name]
        new_s = new_map[name]
        old_eval = (
            _to_int_optional(old_s["evaluated_cases"])
            if "evaluated_cases" in old_s
            else None
        )
        new_eval = (
            _to_int_optional(new_s["evaluated_cases"])
            if "evaluated_cases" in new_s
            else None
        )
        is_skipped = _is_explicitly_skipped(old_s) or _is_explicitly_skipped(new_s)

        old_recall = _to_finite_float(old_s.get("signal_recall"))
        new_recall = _to_finite_float(new_s.get("signal_recall"))
        old_sg = _to_finite_float(old_s.get("silent_green_rate"))
        new_sg = _to_finite_float(new_s.get("silent_green_rate"))
        old_ep = _to_finite_float(old_s.get("exit_preserved_rate"))
        new_ep = _to_finite_float(new_s.get("exit_preserved_rate"))
        old_fa = _to_finite_float(old_s.get("false_alarm_rate"))
        new_fa = _to_finite_float(new_s.get("false_alarm_rate"))
        old_ts = _to_finite_float(old_s.get("token_savings_pct"))
        new_ts = _to_finite_float(new_s.get("token_savings_pct"))
        old_ss = _to_finite_float(old_s.get("safety_score"))
        new_ss = _to_finite_float(new_s.get("safety_score"))

        recall_delta = new_recall - old_recall
        sg_delta = new_sg - old_sg
        ep_delta = new_ep - old_ep
        fa_delta = new_fa - old_fa
        ts_delta = new_ts - old_ts
        ss_delta = new_ss - old_ss

        reasons: list[str] = []
        if is_skipped:
            status = "SKIP"
        else:
            if (old_recall - new_recall) > max_recall_drop:
                reasons.append(
                    f"signal_recall dropped {old_recall:.4f} -> {new_recall:.4f} "
                    f"(delta {recall_delta:+.4f}, allowed -{max_recall_drop:.4f})"
                )
            if (new_sg - old_sg) > max_silent_green_increase:
                reasons.append(
                    f"silent_green_rate increased {old_sg:.4f} -> {new_sg:.4f} "
                    f"(delta {sg_delta:+.4f}, allowed +{max_silent_green_increase:.4f})"
                )
            status = "REGRESSION" if reasons else "OK"

        row: dict[str, Any] = {
            "adapter_name": name,
            "status": status,
            "old_evaluated_cases": old_eval,
            "new_evaluated_cases": new_eval,
            "old_signal_recall": old_recall,
            "new_signal_recall": new_recall,
            "recall_delta": recall_delta,
            "old_silent_green_rate": old_sg,
            "new_silent_green_rate": new_sg,
            "silent_green_delta": sg_delta,
            "old_exit_preserved_rate": old_ep,
            "new_exit_preserved_rate": new_ep,
            "exit_preserved_delta": ep_delta,
            "old_false_alarm_rate": old_fa,
            "new_false_alarm_rate": new_fa,
            "false_alarm_delta": fa_delta,
            "old_token_savings_pct": old_ts,
            "new_token_savings_pct": new_ts,
            "token_savings_delta": ts_delta,
            "old_safety_score": old_ss,
            "new_safety_score": new_ss,
            "safety_score_delta": ss_delta,
            "reasons": reasons,
        }
        rows.append(row)
        if status == "REGRESSION":
            regressions.append({"adapter_name": name, "reasons": reasons})

    return {
        "has_regression": len(regressions) > 0,
        "max_recall_drop": max_recall_drop,
        "max_silent_green_increase": max_silent_green_increase,
        "old_tool_version": str(old_data.get("tool_version", "")),
        "new_tool_version": str(new_data.get("tool_version", "")),
        "old_seed": old_data.get("seed"),
        "new_seed": new_data.get("seed"),
        "adapters": rows,
        "regressions": regressions,
        "added_adapters": added_adapters,
        "removed_adapters": removed_adapters,
    }


__all__ = [
    "SCHEMA_VERSION",
    "TOOL_VERSION",
    "DEFAULT_ADAPTERS",
    "DEFAULT_REPRO_ADAPTERS",
    "collect_environment",
    "run_benchmark",
    "run_verify_repro",
    "compare_reports",
]
