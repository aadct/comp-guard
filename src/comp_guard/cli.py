"""Command-line interface for comp-guard."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Sequence

from comp_guard.adapters import get_adapter, list_builtin_adapters, resolve_adapters
from comp_guard.corpus import list_families
from comp_guard.metrics import PRICING_PRESETS, get_pricing_preset
from comp_guard.models import GateConfig
from comp_guard.mutator import list_mutations
from comp_guard.report import (
    load_json_report,
    render_compare_report,
    render_markdown_report,
    render_repro_report,
    render_terminal_table,
    save_json_report,
)
from comp_guard.runner import (
    DEFAULT_ADAPTERS,
    DEFAULT_REPRO_ADAPTERS,
    TOOL_VERSION,
    compare_reports,
    run_benchmark,
    run_verify_repro,
)
from comp_guard.trace import (
    VALID_TRACE_FORMATS,
    analyze_trace,
    diff_traces,
    render_trace_audit,
    render_trace_diff,
    trace_summary_to_dict,
)


def _split_csv(value: str | None) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser for ``comp-guard``."""
    parser = argparse.ArgumentParser(
        prog="comp-guard",
        description=(
            "Offline zero-LLM differential verifier and silent-error-loss fuzzer "
            "for CLI output compressors."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"comp-guard {TOOL_VERSION}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # list
    subparsers.add_parser(
        "list",
        help="List tool families, mutations, built-in adapters, and pricing presets.",
    )

    # run
    run_p = subparsers.add_parser(
        "run",
        help="Run the corpus + seeded mutations against selected adapters.",
    )
    run_p.add_argument(
        "--adapters",
        default=",".join(DEFAULT_ADAPTERS),
        help=(
            "Comma-separated built-in adapter names "
            f"(default: {','.join(DEFAULT_ADAPTERS)}). Pass '' with --cmd only."
        ),
    )
    run_p.add_argument(
        "--cmd",
        action="append",
        default=[],
        metavar="NAME=CMD",
        help="Custom compressor adapter command (repeatable; supports {input_file} or stdin).",
    )
    run_p.add_argument(
        "--families",
        default=None,
        help="Comma-separated tool families to run (default: all).",
    )
    run_p.add_argument(
        "--mutations",
        type=int,
        default=2,
        help="Number of seeded mutations per failing case (default: 2).",
    )
    run_p.add_argument(
        "--allowed-mutations",
        default=None,
        help="Comma-separated subset of mutation names to sample from.",
    )
    run_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed (default: 42).",
    )
    run_p.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Per-case adapter timeout in seconds (default: 15.0).",
    )
    run_p.add_argument(
        "--no-tiktoken",
        action="store_true",
        help="Force deterministic est_tokens_char4 token estimation.",
    )
    run_p.add_argument(
        "--out-json",
        default=None,
        help="Write strict JSON report to this path.",
    )
    run_p.add_argument(
        "--out-md",
        default=None,
        help="Write Markdown report to this path.",
    )
    run_p.add_argument(
        "--fail-under-recall",
        type=float,
        default=None,
        help="CI gate: fail (exit 1) if any evaluated adapter has signal_recall below this value.",
    )
    run_p.add_argument(
        "--max-silent-green",
        type=float,
        default=None,
        help="CI gate: fail (exit 1) if any evaluated adapter has silent_green_rate above this value.",
    )
    run_p.add_argument(
        "--min-exit-preserved",
        type=float,
        default=None,
        help="CI gate: fail (exit 1) if any evaluated adapter has exit_preserved_rate below this value.",
    )
    run_p.add_argument(
        "--max-false-alarm",
        type=float,
        default=None,
        help="CI gate: fail (exit 1) if any evaluated adapter has false_alarm_rate above this value.",
    )
    run_p.add_argument(
        "--pricing-preset",
        default="claude-sonnet-4",
        help=f"Analytical prompt-cache pricing preset (default: claude-sonnet-4; options: {', '.join(PRICING_PRESETS)}).",
    )

    # compare
    cmp_p = subparsers.add_parser(
        "compare",
        help="Compare two JSON benchmark reports and exit 1 on safety regression.",
    )
    cmp_p.add_argument("old_json", help="Path to baseline JSON report.")
    cmp_p.add_argument("new_json", help="Path to candidate JSON report.")
    cmp_p.add_argument(
        "--max-recall-drop",
        type=float,
        default=0.001,
        help="Maximum allowed drop in signal_recall before flagging regression (default: 0.001).",
    )
    cmp_p.add_argument(
        "--max-silent-green-increase",
        type=float,
        default=0.001,
        help="Maximum allowed increase in silent_green_rate before flagging regression (default: 0.001).",
    )
    cmp_p.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write structured comparison JSON.",
    )

    # verify-repro
    repro_p = subparsers.add_parser(
        "verify-repro",
        help="Verify known silent-error-loss reproducers (e.g. rtk#5607).",
    )
    repro_p.add_argument(
        "--adapters",
        default=",".join(DEFAULT_REPRO_ADAPTERS),
        help=(
            "Comma-separated built-in adapter names "
            f"(default: {','.join(DEFAULT_REPRO_ADAPTERS)})."
        ),
    )
    repro_p.add_argument(
        "--cmd",
        action="append",
        default=[],
        metavar="NAME=CMD",
        help="Custom compressor adapter command (repeatable).",
    )
    repro_p.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Per-case adapter timeout in seconds (default: 15.0).",
    )
    repro_p.add_argument(
        "--no-tiktoken",
        action="store_true",
        help="Force deterministic est_tokens_char4 token estimation.",
    )
    repro_p.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write repro results as strict JSON.",
    )
    repro_p.add_argument(
        "--fail-on-repro",
        action="store_true",
        help="Exit 1 if any evaluated adapter reproduces a known regression.",
    )

    # trace-audit
    ta_p = subparsers.add_parser(
        "trace-audit",
        help="Profile token burn, tool-output bloat, and prompt-cache breaks in JSONL logs.",
    )
    ta_p.add_argument("path", help="JSONL transcript file or directory of .jsonl files.")
    ta_p.add_argument(
        "--format",
        choices=VALID_TRACE_FORMATS,
        default="auto",
        help="Transcript format (default: auto).",
    )
    ta_p.add_argument(
        "--pricing-preset",
        choices=tuple(PRICING_PRESETS.keys()),
        default="claude-sonnet-4",
        help="Pricing preset for analytical cost estimate (default: claude-sonnet-4).",
    )
    ta_p.add_argument(
        "--top",
        type=int,
        default=5,
        help="Number of largest tool-result offenders to show (default: 5).",
    )
    ta_p.add_argument(
        "--no-tiktoken",
        action="store_true",
        help="Force deterministic est_tokens_char4 token estimation.",
    )
    ta_p.add_argument("--out-json", default=None, help="Optional JSON output path.")
    ta_p.add_argument("--out-md", default=None, help="Optional Markdown output path.")

    # trace-diff
    td_p = subparsers.add_parser(
        "trace-diff",
        help="Compare before/after JSONL logs to pinpoint token bloat and cache breaks.",
    )
    td_p.add_argument("before", help="Baseline .jsonl file or directory.")
    td_p.add_argument("after", help="Updated .jsonl file or directory.")
    td_p.add_argument(
        "--format",
        choices=VALID_TRACE_FORMATS,
        default="auto",
        help="Transcript format (default: auto).",
    )
    td_p.add_argument(
        "--pricing-preset",
        choices=tuple(PRICING_PRESETS.keys()),
        default="claude-sonnet-4",
        help="Pricing preset for analytical cost estimate (default: claude-sonnet-4).",
    )
    td_p.add_argument(
        "--top",
        type=int,
        default=5,
        help="Number of largest tool-result offenders per trace (default: 5).",
    )
    td_p.add_argument(
        "--max-cost-ratio",
        type=float,
        default=None,
        help="Fail (exit 1) if estimated cost ratio after/before exceeds this threshold.",
    )
    td_p.add_argument(
        "--max-tool-bloat-ratio",
        type=float,
        default=None,
        help="Fail (exit 1) if any existing tool's avg tokens/call ratio exceeds this threshold.",
    )
    td_p.add_argument(
        "--max-cache-breaks",
        type=int,
        default=None,
        help="Fail (exit 1) if the 'after' trace exceeds this number of cache breaks.",
    )
    td_p.add_argument(
        "--no-tiktoken",
        action="store_true",
        help="Force deterministic est_tokens_char4 token estimation.",
    )
    td_p.add_argument("--out-json", default=None, help="Optional JSON output path.")
    td_p.add_argument("--out-md", default=None, help="Optional Markdown output path.")

    # compact
    cp_p = subparsers.add_parser(
        "compact",
        help="Compress noisy command output with prioritized error signals and SQLite FTS5 drill-down.",
    )
    cp_p.add_argument("--adaptive", action="store_true", help="Tighter summary on exit 0; richer diagnostics on non-zero exit.")
    cp_p.add_argument(
        "--assert-positive-pass",
        action="store_true",
        help="Exit 1 if command exits 0 with zero passed/collected tests detected.",
    )
    cp_p.add_argument("--max-bytes", type=int, default=6000, help="Pass through verbatim up to this byte size (default: 6000).")
    cp_p.add_argument("--max-lines", type=int, default=120, help="Pass through verbatim up to this line count (default: 120).")
    cp_p.add_argument("--head", type=int, default=18, help="Head lines in compact digest (default: 18).")
    cp_p.add_argument("--tail", type=int, default=28, help="Tail lines in compact digest (default: 28).")
    cp_p.add_argument("--obs-db", default=None, help="Path to SQLite FTS5 observation DB.")
    cp_p.add_argument("--search", nargs=2, metavar=("OBS_ID", "QUERY"), help='Search indexed output: --search <obs_id|all> "<query>".')
    cp_p.add_argument("--limit", type=int, default=8, help="Max FTS5 search hits (default: 8).")
    cp_p.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (prefix with --).")

    return parser


def _cmd_list() -> int:
    print("Tool families:")
    for fam in list_families():
        print(f"  - {fam}")
    print("\nMutations:")
    for mut in list_mutations():
        print(f"  - {mut}")
    print("\nBuilt-in adapters:")
    for name in list_builtin_adapters():
        adapter = get_adapter(name)
        ok, reason = adapter.is_available()
        status = "available" if ok else f"unavailable ({reason})"
        print(f"  - {name}: {status}")
    print("\nPricing presets (analytical sensitivity model):")
    for preset_name, params in PRICING_PRESETS.items():
        print(
            f"  - {preset_name}: input=${params.input_per_mtok_usd:.2f}/MTok, "
            f"read={params.cache_read_multiplier:.2f}x, "
            f"write={params.cache_write_multiplier:.2f}x, "
            f"output=${params.output_per_mtok_usd:.2f}/MTok"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    adapter_names = _split_csv(args.adapters)
    adapters = resolve_adapters(adapter_names, custom_cmds=args.cmd)
    if not adapters:
        raise ValueError("No adapters selected. Specify --adapters and/or --cmd.")

    families = _split_csv(args.families) if args.families is not None else None
    allowed_mutations = (
        _split_csv(args.allowed_mutations)
        if args.allowed_mutations is not None
        else None
    )
    pricing_params = get_pricing_preset(args.pricing_preset)
    gate = GateConfig(
        fail_under_recall=args.fail_under_recall,
        max_silent_green=args.max_silent_green,
        min_exit_preserved=args.min_exit_preserved,
        max_false_alarm=args.max_false_alarm,
    )

    report = run_benchmark(
        adapters,
        families=families,
        mutations_per_case=args.mutations,
        seed=args.seed,
        allowed_mutations=allowed_mutations,
        pricing_params=pricing_params,
        gate=gate,
        timeout_sec=args.timeout,
        prefer_tiktoken=not args.no_tiktoken,
    )

    sys.stdout.write(render_terminal_table(report))

    if args.out_json:
        save_json_report(report, args.out_json)
    if args.out_md:
        md_path = pathlib.Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown_report(report), encoding="utf-8")

    return 0 if report.gate_passed else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    old_data = load_json_report(args.old_json)
    new_data = load_json_report(args.new_json)
    diff = compare_reports(
        old_data,
        new_data,
        max_recall_drop=args.max_recall_drop,
        max_silent_green_increase=args.max_silent_green_increase,
    )
    sys.stdout.write(render_compare_report(diff))
    if args.out_json:
        save_json_report(diff, args.out_json)
    return 1 if diff["has_regression"] else 0


def _cmd_verify_repro(args: argparse.Namespace) -> int:
    adapter_names = _split_csv(args.adapters)
    adapters = resolve_adapters(adapter_names, custom_cmds=args.cmd)
    if not adapters:
        raise ValueError("No adapters selected. Specify --adapters and/or --cmd.")

    rows = run_verify_repro(
        adapters,
        timeout_sec=args.timeout,
        prefer_tiktoken=not args.no_tiktoken,
    )
    sys.stdout.write(render_repro_report(rows))
    if args.out_json:
        save_json_report({"results": rows}, args.out_json)
    if args.fail_on_repro and any(r.get("reproduced") for r in rows):
        return 1
    return 0


def _cmd_trace_audit(args: argparse.Namespace) -> int:
    summary = analyze_trace(
        args.path,
        fmt=args.format,
        pricing_preset=args.pricing_preset,
        prefer_tiktoken=not args.no_tiktoken,
        top_n=args.top,
    )
    sys.stdout.write(render_trace_audit(summary, markdown=False))
    if args.out_json:
        save_json_report(trace_summary_to_dict(summary), args.out_json)
    if args.out_md:
        md_path = pathlib.Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_trace_audit(summary, markdown=True), encoding="utf-8")
    return 0


def _cmd_trace_diff(args: argparse.Namespace) -> int:
    before = analyze_trace(
        args.before,
        fmt=args.format,
        pricing_preset=args.pricing_preset,
        prefer_tiktoken=not args.no_tiktoken,
        top_n=args.top,
    )
    after = analyze_trace(
        args.after,
        fmt=args.format,
        pricing_preset=args.pricing_preset,
        prefer_tiktoken=not args.no_tiktoken,
        top_n=args.top,
    )
    diff = diff_traces(
        before,
        after,
        max_cost_ratio=args.max_cost_ratio,
        max_tool_bloat_ratio=args.max_tool_bloat_ratio,
        max_cache_breaks=args.max_cache_breaks,
    )
    sys.stdout.write(render_trace_diff(diff, markdown=False))
    if args.out_json:
        save_json_report(diff, args.out_json)
    if args.out_md:
        md_path = pathlib.Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_trace_diff(diff, markdown=True), encoding="utf-8")
    return 1 if diff["has_regression"] else 0


def _cmd_compact(args: argparse.Namespace) -> int:
    import subprocess

    from comp_guard.fts_signals import (
        FtsObsStore,
        adaptive_profile,
        compact_text,
        default_obs_db_path,
        format_search_hits,
    )
    from comp_guard.metrics import describe_zero_pass_exemption, is_zero_tests_outcome

    db_path = pathlib.Path(args.obs_db) if args.obs_db else default_obs_db_path()
    store = FtsObsStore(db_path)

    if args.search is not None:
        obs_id, query = args.search
        hits = store.search(query, obs_id=obs_id, limit=args.limit)
        sys.stdout.write(format_search_hits(hits, query, obs_id=obs_id) + "\n")
        return 0

    cmd = list(args.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if cmd:
        proc = subprocess.run(
            cmd,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        raw_text = proc.stdout or ""
        exit_code = proc.returncode
    elif not sys.stdin.isatty():
        raw_text = sys.stdin.read()
        exit_code = 0
    else:
        raise ValueError(
            'Expected -- <command...>, piped stdin, or --search <obs_id|all> "<query>"'
        )

    prof = (
        adaptive_profile(exit_code)
        if args.adaptive
        else {
            "max_bytes": args.max_bytes,
            "max_lines": args.max_lines,
            "head_n": args.head,
            "tail_n": args.tail,
            "signal_limit": 25,
            "context_lines": 1,
        }
    )
    raw_bytes = len(raw_text.encode("utf-8", errors="replace"))
    raw_lines = len(raw_text.splitlines())
    obs_id = ""
    if raw_bytes > prof["max_bytes"] or raw_lines > prof["max_lines"]:
        obs_id = store.index(raw_text, source="compact")
    out = compact_text(
        raw_text,
        exit_code=exit_code,
        label="fts-signals",
        obs_id=obs_id,
        search_hint='comp-guard compact --search {obs_id} "<keywords>"',
        **prof,
    )
    sys.stdout.write(out)

    if args.assert_positive_pass and exit_code == 0:
        if is_zero_tests_outcome(raw_text):
            print(
                "comp-guard: zero passed tests detected at exit 0 (--assert-positive-pass)",
                file=sys.stderr,
            )
            return 1
        exemption = describe_zero_pass_exemption(raw_text)
        if exemption is not None:
            print(
                f"comp-guard: 0 passed tests at exit 0, exempted ({exemption}) (--assert-positive-pass)",
                file=sys.stderr,
            )
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``comp-guard`` CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "list":
            return _cmd_list()
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "verify-repro":
            return _cmd_verify_repro(args)
        if args.command == "trace-audit":
            return _cmd_trace_audit(args)
        if args.command == "trace-diff":
            return _cmd_trace_diff(args)
        if args.command == "compact":
            return _cmd_compact(args)
        raise ValueError(f"Unknown command: {args.command}")
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"comp-guard error: {exc}", file=sys.stderr)
        return 2


__all__ = ["build_parser", "main"]
