"""JSON, terminal, and Markdown reporters for comp-guard."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
import math
import pathlib
from typing import Any, Sequence

from comp_guard.models import AdapterSummary, BenchmarkReport


def _sanitize_json_value(value: Any, path: str = "$") -> Any:
    """Recursively validate JSON values, normalizing -0.0 and rejecting non-finite floats."""
    if is_dataclass(value) and not isinstance(value, type):
        return _sanitize_json_value(asdict(value), path)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return 0.0 if value == 0.0 else value
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    if isinstance(value, dict):
        return {
            str(k): _sanitize_json_value(v, f"{path}.{k}") for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _sanitize_json_value(item, f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
    raise TypeError(f"Unsupported JSON value type at {path}: {type(value).__name__}")


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {constant}")


def report_to_dict(report: BenchmarkReport) -> dict[str, Any]:
    """Convert a BenchmarkReport into a strict JSON-serializable dict."""
    data = _sanitize_json_value(asdict(report))
    if not isinstance(data, dict):
        raise ValueError("Expected report dict after serialization.")
    return data


def save_json_report(
    report: BenchmarkReport | dict[str, Any],
    path: str | pathlib.Path,
) -> pathlib.Path:
    """Write a strict JSON report (no NaN/Infinity) to disk."""
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = report_to_dict(report) if isinstance(report, BenchmarkReport) else _sanitize_json_value(report)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    target.write_text(text, encoding="utf-8")
    return target


def load_json_report(path: str | pathlib.Path) -> dict[str, Any]:
    """Read and strictly validate a JSON report (rejecting NaN/Infinity)."""
    source = pathlib.Path(path)
    raw = source.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {source}")
    return data


def _fmt_pct(ratio: float) -> str:
    return f"{ratio * 100.0:.1f}%"


def _fmt_pct_value(pct: float) -> str:
    return f"{pct:.1f}%"


def _fmt_wilson_ci(low: float, high: float) -> str:
    return f"{low * 100.0:.1f}%–{high * 100.0:.1f}%"


def _fmt_count_pct(count: int, total: int, rate: float) -> str:
    return f"{count}/{total} ({_fmt_pct(rate)})"


def _fmt_score(score: float) -> str:
    return f"{score:.1f}"


def _fmt_delta_pct(delta_ratio: float) -> str:
    return f"{delta_ratio * 100.0:+.1f}pp"


def _fmt_usd(amount: float) -> str:
    sign = "-" if amount < 0 else ""
    return f"{sign}${abs(amount):.5f}"


def _fmt_break_even(summary: AdapterSummary) -> str:
    cb = summary.cache_break_even
    if cb.direct_savings_per_call_usd <= 0.0:
        return "0.00"
    return f"{cb.break_even_extra_turns:.2f}"


def _format_aligned_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    right_align: Sequence[bool],
) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(cells: Sequence[str]) -> str:
        parts = []
        for idx, cell in enumerate(cells):
            if right_align[idx]:
                parts.append(cell.rjust(widths[idx]))
            else:
                parts.append(cell.ljust(widths[idx]))
        return " | ".join(parts)

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep]
    lines.extend(_fmt_row(row) for row in rows)
    return "\n".join(lines)


def render_terminal_table(report: BenchmarkReport) -> str:
    """Render a compact, readable terminal summary table for a benchmark run."""
    env = report.environment
    estimator = (
        report.summaries[0].token_estimator
        if report.summaries
        else "est_tokens_char4"
    )
    rtk_ver = env.get("rtk_version", "unknown")
    lines: list[str] = [
        (
            f"comp-guard v{report.tool_version} | seed={report.seed} "
            f"| mutations={report.mutations_per_case} | families={len(report.families)} "
            f"| tokens={estimator} | preset={report.pricing_params.preset_name} "
            f"| rtk={rtk_ver}"
        ),
        "",
    ]

    headers = (
        "Adapter",
        "Eval",
        "Recall",
        "SilentGrn",
        "ExitPres",
        "FalseAlm",
        "TokSave",
        "Safety",
        "BreakEven",
    )
    right_align = (False, True, True, True, True, True, True, True, True)
    table_rows: list[tuple[str, ...]] = []
    for s in report.summaries:
        if s.evaluated_cases == 0:
            table_rows.append(
                (
                    s.adapter_name,
                    f"0/{s.total_cases}",
                    "SKIP",
                    "SKIP",
                    "SKIP",
                    "SKIP",
                    "SKIP",
                    "SKIP",
                    "SKIP",
                )
            )
            continue
        table_rows.append(
            (
                s.adapter_name,
                f"{s.evaluated_cases}/{s.total_cases}",
                _fmt_pct(s.signal_recall),
                _fmt_pct(s.silent_green_rate),
                _fmt_pct(s.exit_preserved_rate),
                _fmt_pct(s.false_alarm_rate),
                _fmt_pct_value(s.token_savings_pct),
                _fmt_score(s.safety_score),
                _fmt_break_even(s),
            )
        )
    lines.append(_format_aligned_table(headers, table_rows, right_align))
    evaluated_with_failures = [
        s for s in report.summaries if s.evaluated_cases > 0 and s.failing_cases > 0
    ]
    if evaluated_with_failures:
        lines.append("")
        lines.append("Silent-green 95% Wilson CI & base-fixture clusters:")
        for s in evaluated_with_failures:
            case_ci = _fmt_wilson_ci(s.silent_green_ci_low, s.silent_green_ci_high)
            base_ci = _fmt_wilson_ci(
                s.silent_green_base_ci_low, s.silent_green_base_ci_high
            )
            lines.append(
                f"  - {s.adapter_name}: {s.silent_green_cases}/{s.failing_cases} cases "
                f"({_fmt_pct(s.silent_green_rate)}, 95% CI {case_ci}) across "
                f"{s.failing_base_fixtures} base fixtures "
                f"({s.silent_green_base_fixtures}/{s.failing_base_fixtures} hit, "
                f"{_fmt_pct(s.silent_green_base_rate)}, 95% CI {base_ci})"
            )
    lines.append("")
    lines.append(
        "Note: BreakEven = extra recovery turns before token savings turn negative "
        "(analytical sensitivity model, not actual LLM API billing)."
    )
    zero_drops = [s for s in report.summaries if s.zero_pass_drops > 0]
    if zero_drops:
        detail = ", ".join(f"{s.adapter_name}={s.zero_pass_drops}" for s in zero_drops)
        lines.append(f"Warning: zero-pass drops on passing controls: {detail}")
    if report.gate_passed:
        lines.append("CI Gate: PASS")
    else:
        lines.append("CI Gate: FAIL")
        for failure in report.gate_failures:
            lines.append(f"  - {failure}")
    return "\n".join(lines) + "\n"


def render_markdown_report(report: BenchmarkReport) -> str:
    """Render a full GitHub-flavored Markdown report for a benchmark run."""
    env = report.environment
    p = report.pricing_params
    lines: list[str] = [
        "# comp-guard Benchmark Report",
        "",
        "## Run Metadata",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Schema Version | `{report.schema_version}` |",
        f"| Tool Version | `{report.tool_version}` |",
        f"| Timestamp (UTC) | `{report.timestamp_utc}` |",
        f"| Seed | `{report.seed}` |",
        f"| Mutations per Failing Case | `{report.mutations_per_case}` |",
        f"| Families ({len(report.families)}) | `{', '.join(report.families)}` |",
        f"| Python | `{env.get('python_version', 'unknown')} ({env.get('python_implementation', 'unknown')})` |",
        f"| OS / Platform | `{env.get('platform', env.get('os', 'unknown'))}` |",
        f"| rtk | `{env.get('rtk_version', 'unknown')}` |",
        f"| Pricing Preset | `{p.preset_name}` |",
        "",
        "## Summary",
        "",
        "| Adapter | Evaluated | Failing (Cases/Base) | Passing | Signal Recall | Silent Green (k/N) | Case 95% CI | Base Hit (c/B) | Base 95% CI | Exit Preserved | False Alarm | Token Savings | Safety Score |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for s in report.summaries:
        if s.evaluated_cases == 0:
            lines.append(
                f"| `{s.adapter_name}` | 0/{s.total_cases} | 0/0 | 0 | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP |"
            )
            continue
        lines.append(
            f"| `{s.adapter_name}` | {s.evaluated_cases}/{s.total_cases} "
            f"| {s.failing_cases}/{s.failing_base_fixtures} | {s.passing_cases} "
            f"| {_fmt_pct(s.signal_recall)} "
            f"| {_fmt_count_pct(s.silent_green_cases, s.failing_cases, s.silent_green_rate)} "
            f"| {_fmt_wilson_ci(s.silent_green_ci_low, s.silent_green_ci_high)} "
            f"| {_fmt_count_pct(s.silent_green_base_fixtures, s.failing_base_fixtures, s.silent_green_base_rate)} "
            f"| {_fmt_wilson_ci(s.silent_green_base_ci_low, s.silent_green_base_ci_high)} "
            f"| {_fmt_pct(s.exit_preserved_rate)} | {_fmt_pct(s.false_alarm_rate)} "
            f"| {_fmt_pct_value(s.token_savings_pct)} | {_fmt_score(s.safety_score)} |"
        )

    lines.extend(
        [
            "",
            "> **Sample size & clustering note:** Mutated variants share base fixtures, so "
            "effective independent sample size is closer to the base-fixture count (`B`), not "
            "total failing cases (`N`). Read aggregate silent-green percentages alongside the "
            "Wilson 95% CIs, base-fixture cluster counts, and per-family breakdown below.",
            "",
            "## Analytical Prompt-Cache Break-Even Model",
            "",
            "> **Disclaimer:** This section is an **analytical sensitivity model** "
            "(not actual LLM API billing). It estimates when extra recovery turns caused "
            "by dropped error signals outweigh direct compression savings under prompt caching.",
            "",
            (
                f"Preset `{p.preset_name}`: input `${p.input_per_mtok_usd:.2f}/MTok`, "
                f"cache read `{p.cache_read_multiplier:.2f}x`, "
                f"cache write `{p.cache_write_multiplier:.2f}x`, "
                f"output `${p.output_per_mtok_usd:.2f}/MTok`, "
                f"context `{p.context_tokens:,}` tok, "
                f"recovery tool `{p.recovery_tool_tokens:,}` tok, "
                f"recovery output `{p.recovery_output_tokens:,}` tok, "
                f"failure call share `{_fmt_pct(p.failure_call_share)}`, "
                f"retry probability `{_fmt_pct(p.retry_probability_on_loss)}`."
            ),
            "",
            "| Adapter | Avg Saved Tok | Direct Savings/Call | Recovery Turn Cost | Break-Even Turns | Est. Loss Rate | Expected Delta/Call | Net Savings % | Net Loss? |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    for s in report.summaries:
        if s.evaluated_cases == 0:
            lines.append(
                f"| `{s.adapter_name}` | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP |"
            )
            continue
        cb = s.cache_break_even
        net_loss_str = "YES" if cb.is_net_loss else "NO"
        lines.append(
            f"| `{s.adapter_name}` | {cb.avg_saved_tokens_per_call:.1f} "
            f"| {_fmt_usd(cb.direct_savings_per_call_usd)} "
            f"| {_fmt_usd(cb.extra_recovery_turn_cost_usd)} "
            f"| {_fmt_break_even(s)} "
            f"| {_fmt_pct(cb.estimated_loss_rate)} "
            f"| {_fmt_usd(cb.expected_cost_delta_per_call_usd)} "
            f"| {_fmt_pct_value(cb.net_savings_pct)} | {net_loss_str} |"
        )

    lines.extend(
        [
            "",
            "## Per-Family Breakdown",
            "",
            "| Adapter | Family | Failing | Passing | Signal Recall | Silent Green (k/N) | Case 95% CI | Base Hit (c/B) | Exit Preserved | False Alarm | Token Savings |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in report.summaries:
        if s.evaluated_cases == 0:
            continue
        for fam, metrics in s.by_family.items():
            fam_fail = int(metrics.get("failing_cases", 0))
            fam_sg_cases = int(metrics.get("silent_green_cases", 0))
            fam_sg_rate = float(metrics.get("silent_green_rate", 0.0))
            fam_ci_low = float(metrics.get("silent_green_ci_low", 0.0))
            fam_ci_high = float(metrics.get("silent_green_ci_high", 0.0))
            fam_fail_bases = int(metrics.get("failing_base_fixtures", fam_fail))
            fam_sg_bases = int(metrics.get("silent_green_base_fixtures", fam_sg_cases))
            lines.append(
                f"| `{s.adapter_name}` | `{fam}` "
                f"| {fam_fail} "
                f"| {int(metrics.get('passing_cases', 0))} "
                f"| {_fmt_pct(float(metrics.get('signal_recall', 0.0)))} "
                f"| {_fmt_count_pct(fam_sg_cases, fam_fail, fam_sg_rate)} "
                f"| {_fmt_wilson_ci(fam_ci_low, fam_ci_high)} "
                f"| {fam_sg_bases}/{fam_fail_bases} "
                f"| {_fmt_pct(float(metrics.get('exit_preserved_rate', 0.0)))} "
                f"| {_fmt_pct(float(metrics.get('false_alarm_rate', 0.0)))} "
                f"| {_fmt_pct_value(float(metrics.get('token_savings_pct', 0.0)))} |"
            )

    notable = [
        ev
        for ev in report.evaluations
        if not ev.skipped
        and ev.is_failure
        and (ev.silent_green or (ev.signal_recall is not None and ev.signal_recall < 1.0))
    ]
    if notable:
        lines.extend(
            [
                "",
                "## Silent-Green & Partial-Loss Cases",
                "",
                "| Adapter | Case ID | Family | Mutation | Recall | Silent Green | Reason / Missing Groups |",
                "| --- | --- | --- | --- | ---: | --- | --- |",
            ]
        )
        for ev in notable:
            recall_str = (
                _fmt_pct(ev.signal_recall) if ev.signal_recall is not None else "n/a"
            )
            sg_str = "YES" if ev.silent_green else "NO"
            details: list[str] = []
            if ev.silent_green_reason:
                details.append(f"silent={ev.silent_green_reason}")
            if ev.missing_signal_groups:
                details.append("missing=" + ",".join(ev.missing_signal_groups))
            detail_str = "; ".join(details) if details else "-"
            lines.append(
                f"| `{ev.adapter_name}` | `{ev.case_id}` | `{ev.family}` "
                f"| `{ev.mutation}` | {recall_str} | {sg_str} | {detail_str} |"
            )

    lines.extend(["", "## CI Gate", ""])
    if report.gate_passed:
        lines.append("**Status:** PASS")
    else:
        lines.append("**Status:** FAIL")
        lines.append("")
        for failure in report.gate_failures:
            lines.append(f"- {failure}")
    zero_drops = [s for s in report.summaries if s.zero_pass_drops > 0]
    if zero_drops:
        detail = ", ".join(f"`{s.adapter_name}`={s.zero_pass_drops}" for s in zero_drops)
        lines.append("")
        lines.append(f"**Zero-Pass Drops (passing controls):** {detail}")

    estimator = (
        report.summaries[0].token_estimator
        if report.summaries
        else "est_tokens_char4"
    )
    ref_summary = next((s for s in report.summaries if s.evaluated_cases > 0), None)
    cluster_caveat = (
        f" This run has `{ref_summary.failing_cases}` failing cases across "
        f"`{ref_summary.failing_base_fixtures}` base fixtures; Wilson 95% CIs are "
        "reported at both case and base-fixture levels because mutated variants are correlated."
        if ref_summary is not None
        else ""
    )
    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- Results reflect a curated golden corpus plus deterministic synthetic mutations, not an open-ended SWE-bench evaluation." + cluster_caveat,
            f"- Token counts use `{estimator}` and byte/token compression ratios reflect combined stdout/stderr.",
            "- Prompt-cache break-even numbers come from an analytical sensitivity model (not actual LLM API billing).",
            "",
        ]
    )
    return "\n".join(lines)


def render_compare_report(diff: dict[str, Any]) -> str:
    """Render a terminal summary of regressions between two benchmark reports."""
    lines: list[str] = [
        (
            "comp-guard compare | "
            f"max_recall_drop={diff['max_recall_drop']:.4f} | "
            f"max_silent_green_increase={diff['max_silent_green_increase']:.4f}"
        ),
        "",
    ]

    headers = (
        "Adapter",
        "Recall (old->new)",
        "SilentGrn (old->new)",
        "TokSave Δ",
        "Safety Δ",
        "Status",
    )
    right_align = (False, True, True, True, True, False)
    table_rows: list[tuple[str, ...]] = []
    for row in diff.get("adapters", []):
        recall_str = (
            f"{_fmt_pct(row['old_signal_recall'])}->{_fmt_pct(row['new_signal_recall'])} "
            f"({_fmt_delta_pct(row['recall_delta'])})"
        )
        sg_str = (
            f"{_fmt_pct(row['old_silent_green_rate'])}->{_fmt_pct(row['new_silent_green_rate'])} "
            f"({_fmt_delta_pct(row['silent_green_delta'])})"
        )
        ts_str = f"{row['token_savings_delta']:+.1f}%"
        ss_str = f"{row['safety_score_delta']:+.1f}"
        table_rows.append(
            (
                row["adapter_name"],
                recall_str,
                sg_str,
                ts_str,
                ss_str,
                row["status"],
            )
        )

    if table_rows:
        lines.append(_format_aligned_table(headers, table_rows, right_align))
    else:
        lines.append("(no overlapping adapters to compare)")

    added = diff.get("added_adapters", [])
    removed = diff.get("removed_adapters", [])
    if added:
        lines.append(f"\nAdded adapters: {', '.join(added)}")
    if removed:
        lines.append(f"Removed adapters: {', '.join(removed)}")

    lines.append("")
    if diff.get("has_regression"):
        lines.append("Compare Result: REGRESSION DETECTED")
        for reg in diff.get("regressions", []):
            for reason in reg.get("reasons", []):
                lines.append(f"  - {reg['adapter_name']}: {reason}")
    else:
        lines.append("Compare Result: OK (no safety regressions detected)")
    return "\n".join(lines) + "\n"


def render_repro_report(rows: Sequence[dict[str, Any]]) -> str:
    """Render a terminal table of known-regression reproducer checks."""
    lines: list[str] = ["comp-guard verify-repro", ""]
    headers = (
        "Repro",
        "Adapter",
        "Status",
        "Exit",
        "Recall",
        "SilentGrn",
        "Reason / Missing",
    )
    right_align = (False, False, False, False, True, False, False)
    table_rows: list[tuple[str, ...]] = []
    for row in rows:
        if row["skipped"]:
            table_rows.append(
                (
                    row["repro_id"],
                    row["adapter_name"],
                    "SKIPPED",
                    "-",
                    "-",
                    "-",
                    row.get("skip_reason", ""),
                )
            )
            continue
        exit_str = f"{row['expected_exit_code']}->{row['actual_exit_code']}"
        recall = row["signal_recall"]
        recall_str = _fmt_pct(recall) if recall is not None else "n/a"
        sg_str = "YES" if row["silent_green"] else "NO"
        details: list[str] = []
        if row.get("silent_green_reason"):
            details.append(row["silent_green_reason"])
        if row.get("missing_signal_groups"):
            details.append("missing=" + ",".join(row["missing_signal_groups"]))
        table_rows.append(
            (
                row["repro_id"],
                row["adapter_name"],
                row["status"],
                exit_str,
                recall_str,
                sg_str,
                "; ".join(details) if details else "-",
            )
        )

    if table_rows:
        lines.append(_format_aligned_table(headers, table_rows, right_align))
    else:
        lines.append("(no repro cases found)")

    reproduced_rows = [r for r in rows if r.get("reproduced")]
    if reproduced_rows:
        lines.append("")
        lines.append("Reproduced outputs:")
        for r in reproduced_rows:
            issue = f" ({r['issue']})" if r.get("issue") else ""
            preview = r.get("compressed_preview") or "<empty>"
            lines.append(
                f"  - {r['repro_id']} [{r['adapter_name']}]{issue}: {preview}"
            )
    return "\n".join(lines) + "\n"


__all__ = [
    "report_to_dict",
    "save_json_report",
    "load_json_report",
    "render_terminal_table",
    "render_markdown_report",
    "render_compare_report",
    "render_repro_report",
]
