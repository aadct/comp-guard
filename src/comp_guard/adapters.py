"""Safe, pluggable compressor adapters for comp-guard.

All external process executions pass explicit argv sequences directly to
``subprocess.run`` without invoking a shell, enforce strict timeouts, and run
inside auto-cleaned temporary directories.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any, Sequence

from comp_guard.models import AdapterResult, TestCase

BUILTIN_ADAPTERS: tuple[str, ...] = (
    "raw",
    "head-tail",
    "tail-200",
    "hybrid-grep-tail",
    "fts-signals",
    "fts-signals-adaptive",
    "rtk",
    "rtk-log",
    "rtk-err",
)

_RTK_STUB_NAMES: tuple[str, ...] = (
    "pytest",
    "playwright",
    "npx",
    "pnpm",
    "yarn",
    "cargo",
    "vitest",
    "jest",
    "tsc",
    "eslint",
    "dotnet",
    "ctest",
    "docker",
    "kubectl",
    "git",
    "fake-cmd",
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

_DIAGNOSTIC_LINE_RE = re.compile(
    r"(?:"
    r"\bERROR\b|"
    r"\bFATAL\b|"
    r"\bPANIC\b|"
    r"\bpanic\b|"
    r"\bFAIL(?:ED|URES)?\b(?!\s*\(0\))|"
    r"\bTraceback\b|"
    r"\b[A-Za-z_]*Error\b|"
    r"\b[A-Za-z_]*Exception\b|"
    r"\bOOMKilled\b|"
    r"\bCrashLoopBackOff\b|"
    r"\bImagePullBackOff\b|"
    r"\bErrImagePull\b|"
    r"\bKilled\b|"
    r"\bSegmentation fault\b|"
    r"\btimed?\s*out\b|"
    r"\bCONFLICT\b|"
    r"\bconflict\b|"
    r"\berror\[E\d{4}\]|"
    r"\berror\s+TS\d{4}\b|"
    r"\bCannot find module\b|"
    r"\bENOENT\b|"
    r"\bEACCES\b|"
    r"\bECONNREFUSED\b|"
    r"\bexited with code\b|"
    r"\bERR!\b|"
    r"^\s*fatal:"
    r")",
    re.MULTILINE,
)

_FAILED_STATUSES = frozenset({"failed", "unexpected", "timedOut", "timedout", "interrupted"})


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _combine_streams(stdout: str, stderr: str) -> str:
    if stdout and stderr:
        sep = "" if stdout.endswith("\n") else "\n"
        return f"{stdout}{sep}{stderr}"
    return stdout or stderr


def _split_lines_keep_content(text: str) -> list[str]:
    if not text:
        return []
    return text.splitlines()


def _format_head_tail(text: str, head_lines: int, tail_lines: int) -> str:
    if not text:
        return ""
    lines = _split_lines_keep_content(text)
    if len(lines) <= head_lines + tail_lines:
        return text
    head = lines[:head_lines] if head_lines > 0 else []
    tail = lines[-tail_lines:] if tail_lines > 0 else []
    omitted = len(lines) - len(head) - len(tail)
    marker = f"... [omitted {omitted} lines] ..."
    parts = [*head, marker, *tail]
    ending = "\n" if text.endswith("\n") else ""
    return "\n".join(parts) + ending


def _safe_int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _format_json_error_entry(err: Any) -> str:
    if isinstance(err, dict):
        msg = str(err.get("message") or err.get("value") or err.get("stack") or json.dumps(err, ensure_ascii=False))
        loc = err.get("location")
        if isinstance(loc, dict) and loc.get("file"):
            line_no = loc.get("line", "")
            col_no = loc.get("column", "")
            loc_str = f"{loc['file']}:{line_no}" + (f":{col_no}" if col_no != "" else "")
            return f"ERROR [{loc_str}] {msg}"
        return f"ERROR {msg}"
    return f"ERROR {err}"


def _extract_playwright_json_errors(data: dict[str, Any]) -> tuple[list[str], dict[str, int]]:
    messages: list[str] = []
    counts = {"passed": 0, "failed": 0, "errors": 0}

    top_errors = data.get("errors")
    if isinstance(top_errors, list):
        for err in top_errors:
            counts["errors"] += 1
            messages.append(_format_json_error_entry(err))

    def walk_suite(suite: dict[str, Any], prefix: str) -> None:
        title = str(suite.get("title") or "").strip()
        full_prefix = f"{prefix} > {title}" if (prefix and title) else (title or prefix)
        for spec in suite.get("specs") or []:
            if not isinstance(spec, dict):
                continue
            spec_title = str(spec.get("title") or "").strip()
            spec_file = str(spec.get("file") or suite.get("file") or "")
            spec_line = spec.get("line", "")
            loc = f"{spec_file}:{spec_line}" if spec_file else ""
            spec_name = f"{full_prefix} > {spec_title}" if (full_prefix and spec_title) else (spec_title or full_prefix)
            for test in spec.get("tests") or []:
                if not isinstance(test, dict):
                    continue
                status = str(test.get("status") or "")
                results = test.get("results") or []
                if status in _FAILED_STATUSES:
                    counts["failed"] += 1
                    detail_parts: list[str] = []
                    seen_details: set[str] = set()

                    def _add_detail(text: str) -> None:
                        if text and text not in seen_details:
                            seen_details.add(text)
                            detail_parts.append(text)

                    for res in results:
                        if not isinstance(res, dict):
                            continue
                        err = res.get("error")
                        if isinstance(err, dict) and err.get("message"):
                            _add_detail(str(err["message"]))
                        for rerr in res.get("errors") or []:
                            if isinstance(rerr, dict) and rerr.get("message"):
                                _add_detail(str(rerr["message"]))
                            elif rerr:
                                _add_detail(str(rerr))
                    header = f"FAIL {spec_name}" + (f" [{loc}]" if loc else "") + f" ({status})"
                    messages.append(header)
                    for part in detail_parts[:3]:
                        messages.append(f"  {part}")
                elif status == "expected" or status == "passed":
                    counts["passed"] += 1
                else:
                    # Inspect individual results when test status is omitted or flaky.
                    any_failed = False
                    for res in results:
                        if isinstance(res, dict) and str(res.get("status") or "") in _FAILED_STATUSES:
                            any_failed = True
                            err = res.get("error")
                            err_msg = str(err.get("message")) if isinstance(err, dict) and err.get("message") else ""
                            header = f"FAIL {spec_name}" + (f" [{loc}]" if loc else "") + f" ({res.get('status')})"
                            messages.append(header + (f": {err_msg}" if err_msg else ""))
                    if any_failed:
                        counts["failed"] += 1
                    elif results:
                        counts["passed"] += 1

        for child in suite.get("suites") or []:
            if isinstance(child, dict):
                walk_suite(child, full_prefix)

    suites = data.get("suites")
    if isinstance(suites, list):
        for suite in suites:
            if isinstance(suite, dict):
                walk_suite(suite, "")

    stats = data.get("stats")
    if isinstance(stats, dict):
        if counts["passed"] == 0 and isinstance(stats.get("expected"), int) and not isinstance(stats.get("expected"), bool):
            counts["passed"] = stats["expected"]
        if counts["failed"] == 0 and isinstance(stats.get("unexpected"), int) and not isinstance(stats.get("unexpected"), bool):
            counts["failed"] = stats["unexpected"]

    return messages, counts


def _extract_jest_vitest_json_errors(data: dict[str, Any]) -> tuple[list[str], dict[str, int]]:
    messages: list[str] = []
    counts = {
        "passed": _safe_int(data.get("numPassedTests")),
        "failed": _safe_int(data.get("numFailedTests")),
        "errors": 0,
    }

    has_failure_flag = (
        _is_positive_int(data.get("numRuntimeErrorTestSuites"))
        or _is_positive_int(data.get("numFailedTestSuites"))
        or _is_positive_int(data.get("numFailedTests"))
        or data.get("success") is False
        or data.get("wasInterrupted") is True
    )

    top_errors = data.get("errors")
    if isinstance(top_errors, list):
        for err in top_errors:
            counts["errors"] += 1
            messages.append(_format_json_error_entry(err))

    if has_failure_flag or data.get("success") is not True:
        top_msg = data.get("message")
        if isinstance(top_msg, str):
            stripped_msg = top_msg.strip()
            if stripped_msg and not any(stripped_msg in m for m in messages):
                counts["errors"] += 1
                messages.append(f"ERROR {stripped_msg}")
        elif isinstance(top_msg, dict) and top_msg:
            formatted = _format_json_error_entry(top_msg)
            if formatted not in messages:
                counts["errors"] += 1
                messages.append(formatted)

        top_err = data.get("error")
        if top_err:
            formatted_err = _format_json_error_entry(top_err)
            err_core = formatted_err.removeprefix("ERROR ").strip()
            if formatted_err not in messages and (not err_core or not any(err_core in m for m in messages)):
                counts["errors"] += 1
                messages.append(formatted_err)

    test_results = data.get("testResults")
    if isinstance(test_results, list):
        for suite in test_results:
            if not isinstance(suite, dict):
                continue
            suite_name = str(suite.get("name") or "")
            suite_status = str(suite.get("status") or "").lower()
            suite_msg = str(suite.get("message") or "").strip()
            assertions = suite.get("assertionResults") or []
            failed_assertions = [
                a for a in assertions if isinstance(a, dict) and str(a.get("status") or "").lower() in _FAILED_STATUSES
            ]
            if failed_assertions:
                for a in failed_assertions:
                    full_name = str(a.get("fullName") or a.get("title") or "unknown")
                    fail_msgs = a.get("failureMessages") or []
                    messages.append(f"FAIL {suite_name} :: {full_name}")
                    for fm in fail_msgs[:3]:
                        messages.append(f"  {fm}")
            elif suite_status in _FAILED_STATUSES or (suite_msg and suite_status != "passed"):
                counts["errors"] += 1
                messages.append(f"ERROR {suite_name}: {suite_msg or 'suite failed'}")

    runtime_err_suites = _safe_int(data.get("numRuntimeErrorTestSuites"))
    if runtime_err_suites > counts["errors"]:
        counts["errors"] = runtime_err_suites

    return messages, counts


def _try_extract_json_summary(text: str, is_failure: bool = False) -> str | None:
    stripped = text.strip()
    if not stripped or not stripped.startswith("{"):
        return None
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    has_playwright_shape = "suites" in data or ("errors" in data and "stats" in data)
    has_jest_vitest_shape = "testResults" in data or "numFailedTests" in data or "numTotalTests" in data
    if not (has_playwright_shape or has_jest_vitest_shape):
        return None

    has_failure_indicator = is_failure
    messages: list[str] = []
    counts = {"passed": 0, "failed": 0, "errors": 0}
    if has_playwright_shape:
        stats = data.get("stats")
        if isinstance(stats, dict) and _is_positive_int(stats.get("unexpected")):
            has_failure_indicator = True
        if str(data.get("status") or "").lower() in _FAILED_STATUSES:
            has_failure_indicator = True
        pw_msgs, pw_counts = _extract_playwright_json_errors(data)
        messages.extend(pw_msgs)
        counts = pw_counts
    elif has_jest_vitest_shape:
        if (
            _is_positive_int(data.get("numRuntimeErrorTestSuites"))
            or _is_positive_int(data.get("numFailedTestSuites"))
            or _is_positive_int(data.get("numFailedTests"))
            or data.get("success") is False
            or data.get("wasInterrupted") is True
        ):
            has_failure_indicator = True
        jv_msgs, jv_counts = _extract_jest_vitest_json_errors(data)
        messages.extend(jv_msgs)
        counts = jv_counts

    if messages:
        summary = (
            f"Summary: passed={counts['passed']} failed={counts['failed']} errors={counts['errors']}"
        )
        return "\n".join([summary, *messages]) + ("\n" if text.endswith("\n") else "")

    if counts["failed"] > 0 or counts["errors"] > 0 or has_failure_indicator:
        return None

    return (
        f"Summary: passed={counts['passed']} failed=0 errors=0"
        + ("\n" if text.endswith("\n") else "")
    )


def _format_hybrid_grep_tail(
    text: str,
    head_lines: int,
    tail_lines: int,
    context_lines: int,
    max_grep_lines: int,
    *,
    is_failure: bool = False,
) -> str:
    if not text:
        return ""

    json_summary = _try_extract_json_summary(text, is_failure=is_failure)
    if json_summary is not None:
        return json_summary

    lines = _split_lines_keep_content(text)
    total = len(lines)
    if total <= head_lines + tail_lines:
        return text

    keep: set[int] = set()
    for i in range(min(head_lines, total)):
        keep.add(i)
    for i in range(max(0, total - tail_lines), total):
        keep.add(i)

    matched_budget = max_grep_lines
    for idx, line in enumerate(lines):
        if matched_budget <= 0:
            break
        clean = _strip_ansi(line)
        if _DIAGNOSTIC_LINE_RE.search(clean):
            lo = max(0, idx - context_lines)
            hi = min(total, idx + context_lines + 1)
            for j in range(lo, hi):
                if j not in keep:
                    keep.add(j)
                    matched_budget -= 1
                    if matched_budget <= 0:
                        break

    ordered = sorted(keep)
    out: list[str] = []
    prev: int | None = None
    for idx in ordered:
        if prev is not None and idx > prev + 1:
            omitted = idx - prev - 1
            out.append(f"... [omitted {omitted} lines] ...")
        out.append(lines[idx])
        prev = idx
    if prev is not None and prev < total - 1:
        out.append(f"... [omitted {total - 1 - prev} lines] ...")

    ending = "\n" if text.endswith("\n") else ""
    return "\n".join(out) + ending


def _resolve_executable(binary: str | None) -> str | None:
    if not binary:
        return None
    if os.path.isabs(binary) or os.sep in binary:
        if os.path.isfile(binary) and os.access(binary, os.X_OK):
            return os.path.abspath(binary)
        return None
    resolved = shutil.which(binary)
    return os.path.abspath(resolved) if resolved else None


def _create_isolated_rtk_env(
    root: pathlib.Path,
    stdout_text: str,
    stderr_text: str,
    exit_code: int,
) -> dict[str, str]:
    """Prepare isolated PATH stubs, HOME, and XDG directories for rtk."""
    bin_dir = root / "bin"
    nm_bin_dir = root / "node_modules" / ".bin"
    home_dir = root / "home"
    xdg_data = root / "xdg_data"
    xdg_config = root / "xdg_config"
    xdg_cache = root / "xdg_cache"
    for directory in (bin_dir, nm_bin_dir, home_dir, xdg_data, xdg_config, xdg_cache):
        directory.mkdir(parents=True, exist_ok=True)

    stdout_path = root / "stub_stdout.bin"
    stderr_path = root / "stub_stderr.bin"
    stdout_path.write_bytes(stdout_text.encode("utf-8", errors="replace"))
    stderr_path.write_bytes(stderr_text.encode("utf-8", errors="replace"))

    raw_rc = int(exit_code)
    rc = raw_rc & 0xFF
    if raw_rc != 0 and rc == 0:
        rc = 1
    stub_body = (
        "#!/bin/sh\n"
        f"cat -- {shlex.quote(str(stdout_path))}\n"
        f"cat -- {shlex.quote(str(stderr_path))} >&2\n"
        f"exit {rc}\n"
    )

    for stub_name in _RTK_STUB_NAMES:
        for directory in (bin_dir, nm_bin_dir):
            stub_file = directory / stub_name
            stub_file.write_text(stub_body, encoding="utf-8")
            stub_file.chmod(0o755)

    env: dict[str, str] = {
        "PATH": f"{bin_dir}{os.pathsep}{nm_bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "HOME": str(home_dir),
        "XDG_DATA_HOME": str(xdg_data),
        "XDG_CONFIG_HOME": str(xdg_config),
        "XDG_CACHE_HOME": str(xdg_cache),
        "TMPDIR": str(root),
        "RTK_TELEMETRY_DISABLED": "1",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", os.environ.get("LANG", "C.UTF-8")),
    }
    return env


def _run_subprocess(
    argv: list[str],
    adapter_name: str,
    case_id: str,
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
    timeout_sec: float = 15.0,
) -> AdapterResult:
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            input=input_text,
            stdin=subprocess.DEVNULL if input_text is None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            shell=False,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
        err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", "replace") if exc.stderr else "")
        return AdapterResult(
            adapter_name=adapter_name,
            case_id=case_id,
            stdout=out,
            stderr=err,
            exit_code=None,
            duration_ms=elapsed_ms,
            timed_out=True,
            error=f"Timed out after {timeout_sec}s",
            invoked_command=tuple(argv),
        )
    except FileNotFoundError as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AdapterResult(
            adapter_name=adapter_name,
            case_id=case_id,
            stdout="",
            stderr="",
            exit_code=None,
            duration_ms=elapsed_ms,
            skipped=True,
            skip_reason=f"Executable not found: {exc.filename or argv[0]}",
            invoked_command=tuple(argv),
        )
    except OSError as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AdapterResult(
            adapter_name=adapter_name,
            case_id=case_id,
            stdout="",
            stderr="",
            exit_code=None,
            duration_ms=elapsed_ms,
            error=str(exc),
            invoked_command=tuple(argv),
        )

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return AdapterResult(
        adapter_name=adapter_name,
        case_id=case_id,
        stdout=completed.stdout,
        stderr=completed.stderr,
        exit_code=completed.returncode,
        duration_ms=elapsed_ms,
        invoked_command=tuple(argv),
    )


class BaseAdapter:
    """Base interface implemented by all comp-guard adapters."""

    name: str = "base"

    def is_available(self) -> tuple[bool, str]:
        """Return ``(available, reason)`` indicating whether the adapter can run."""
        return True, ""

    def run(self, case: TestCase, timeout_sec: float = 15.0) -> AdapterResult:
        """Execute the adapter on ``case`` and return an ``AdapterResult``."""
        raise NotImplementedError


class RawAdapter(BaseAdapter):
    """Pass-through baseline that returns unmodified output and exit code."""

    name = "raw"

    def run(self, case: TestCase, timeout_sec: float = 15.0) -> AdapterResult:
        start = time.perf_counter()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AdapterResult(
            adapter_name=self.name,
            case_id=case.case_id,
            stdout=case.stdout,
            stderr=case.stderr,
            exit_code=case.spec.expected_exit_code,
            duration_ms=elapsed_ms,
            invoked_command=("raw",),
        )


class HeadTailAdapter(BaseAdapter):
    """Baseline keeping the first N and last M lines of each stream."""

    def __init__(
        self,
        head_lines: int = 20,
        tail_lines: int = 40,
        name: str = "head-tail",
    ) -> None:
        self.name = name
        self.head_lines = head_lines
        self.tail_lines = tail_lines

    def run(self, case: TestCase, timeout_sec: float = 15.0) -> AdapterResult:
        start = time.perf_counter()
        out = _format_head_tail(case.stdout, self.head_lines, self.tail_lines)
        err = _format_head_tail(case.stderr, self.head_lines, self.tail_lines)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AdapterResult(
            adapter_name=self.name,
            case_id=case.case_id,
            stdout=out,
            stderr=err,
            exit_code=case.spec.expected_exit_code,
            duration_ms=elapsed_ms,
            invoked_command=(self.name, f"head={self.head_lines}", f"tail={self.tail_lines}"),
        )


class Tail200Adapter(BaseAdapter):
    """Baseline keeping only the last 200 lines of each stream."""

    def __init__(self, tail_lines: int = 200, name: str = "tail-200") -> None:
        self.name = name
        self.tail_lines = tail_lines

    def run(self, case: TestCase, timeout_sec: float = 15.0) -> AdapterResult:
        start = time.perf_counter()
        out = _format_head_tail(case.stdout, 0, self.tail_lines)
        err = _format_head_tail(case.stderr, 0, self.tail_lines)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AdapterResult(
            adapter_name=self.name,
            case_id=case.case_id,
            stdout=out,
            stderr=err,
            exit_code=case.spec.expected_exit_code,
            duration_ms=elapsed_ms,
            invoked_command=(self.name, f"tail={self.tail_lines}"),
        )


class HybridGrepTailAdapter(BaseAdapter):
    """Structured-JSON / grep-with-context + head/tail baseline."""

    def __init__(
        self,
        head_lines: int = 15,
        tail_lines: int = 60,
        context_lines: int = 2,
        max_grep_lines: int = 200,
        name: str = "hybrid-grep-tail",
    ) -> None:
        self.name = name
        self.head_lines = head_lines
        self.tail_lines = tail_lines
        self.context_lines = context_lines
        self.max_grep_lines = max_grep_lines

    def run(self, case: TestCase, timeout_sec: float = 15.0) -> AdapterResult:
        start = time.perf_counter()
        is_failure = case.spec.expected_exit_code != 0
        out = _format_hybrid_grep_tail(
            case.stdout,
            head_lines=self.head_lines,
            tail_lines=self.tail_lines,
            context_lines=self.context_lines,
            max_grep_lines=self.max_grep_lines,
            is_failure=is_failure,
        )
        err = _format_hybrid_grep_tail(
            case.stderr,
            head_lines=self.head_lines,
            tail_lines=self.tail_lines,
            context_lines=self.context_lines,
            max_grep_lines=self.max_grep_lines,
            is_failure=is_failure,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AdapterResult(
            adapter_name=self.name,
            case_id=case.case_id,
            stdout=out,
            stderr=err,
            exit_code=case.spec.expected_exit_code,
            duration_ms=elapsed_ms,
            invoked_command=(self.name,),
        )


class FtsSignalsAdapter(BaseAdapter):
    """Signal-prioritized pass-through/head-tail compactor (fixed or exit-adaptive)."""

    def __init__(
        self,
        *,
        adaptive: bool = False,
        max_bytes: int = 6000,
        max_lines: int = 120,
        head_n: int = 18,
        tail_n: int = 28,
        signal_limit: int = 25,
        context_lines: int = 1,
        name: str | None = None,
    ) -> None:
        self.adaptive = adaptive
        self.max_bytes = max_bytes
        self.max_lines = max_lines
        self.head_n = head_n
        self.tail_n = tail_n
        self.signal_limit = signal_limit
        self.context_lines = context_lines
        self.name = name or ("fts-signals-adaptive" if adaptive else "fts-signals")

    def run(self, case: TestCase, timeout_sec: float = 15.0) -> AdapterResult:
        from comp_guard.fts_signals import compact_text

        start = time.perf_counter()
        exit_code = case.spec.expected_exit_code
        kwargs = dict(
            exit_code=exit_code,
            label=self.name,
            adaptive=self.adaptive,
            max_bytes=self.max_bytes,
            max_lines=self.max_lines,
            head_n=self.head_n,
            tail_n=self.tail_n,
            signal_limit=self.signal_limit,
            context_lines=self.context_lines,
        )
        out = compact_text(case.stdout, **kwargs) if case.stdout else ""
        err = compact_text(case.stderr, **kwargs) if case.stderr else ""
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AdapterResult(
            adapter_name=self.name,
            case_id=case.case_id,
            stdout=out,
            stderr=err,
            exit_code=exit_code,
            duration_ms=elapsed_ms,
            invoked_command=(self.name,),
        )


class _BaseRtkAdapter(BaseAdapter):
    """Shared binary resolution and isolated execution helpers for rtk adapters."""

    def __init__(self, binary_path: str | None = None) -> None:
        self._requested_binary = binary_path or "rtk"
        self._resolved_binary = _resolve_executable(self._requested_binary)

    def is_available(self) -> tuple[bool, str]:
        resolved = _resolve_executable(self._requested_binary)
        self._resolved_binary = resolved
        if resolved is None:
            return False, f"rtk binary not found: {self._requested_binary}"
        return True, ""

    def _skip_if_unavailable(self, case: TestCase) -> tuple[str | None, AdapterResult | None]:
        ok, reason = self.is_available()
        if not ok or self._resolved_binary is None:
            return None, AdapterResult(
                adapter_name=self.name,
                case_id=case.case_id,
                stdout="",
                stderr="",
                exit_code=None,
                duration_ms=0.0,
                skipped=True,
                skip_reason=reason,
            )
        return self._resolved_binary, None


class RtkAdapter(_BaseRtkAdapter):
    """Isolated harness routing each tool family through its native rtk subcommand."""

    name = "rtk"

    @staticmethod
    def _route_args(case: TestCase) -> tuple[str, ...]:
        family = case.family.lower()
        if family == "pytest":
            return ("pytest",)
        if family == "playwright":
            return ("playwright", "test")
        if family == "cargo":
            return ("cargo", "test")
        if family == "vitest":
            return ("vitest", "run")
        if family == "jest":
            return ("jest",)
        if family == "tsc":
            return ("tsc",)
        if family == "eslint":
            return ("lint", ".")
        if family == "dotnet":
            return ("dotnet", "test")
        if family == "ctest":
            return ("ctest",)
        if family == "docker":
            return ("docker", "logs", "app")
        if family == "kubectl":
            return ("kubectl", "logs", "pod/app")
        if family == "git":
            subcmd = (
                case.command_hint[1]
                if len(case.command_hint) >= 2 and case.command_hint[1]
                else "status"
            )
            return ("git", subcmd)
        return ("err", "fake-cmd")

    def run(self, case: TestCase, timeout_sec: float = 15.0) -> AdapterResult:
        rtk_bin, skipped = self._skip_if_unavailable(case)
        if skipped is not None or rtk_bin is None:
            return skipped  # type: ignore[return-value]

        args = self._route_args(case)
        with tempfile.TemporaryDirectory(prefix="comp_guard_rtk_") as tmp_dir:
            root = pathlib.Path(tmp_dir)
            env = _create_isolated_rtk_env(
                root,
                case.stdout,
                case.stderr,
                case.spec.expected_exit_code,
            )
            return _run_subprocess(
                [rtk_bin, *args],
                self.name,
                case.case_id,
                cwd=tmp_dir,
                env=env,
                timeout_sec=timeout_sec,
            )


class RtkLogAdapter(_BaseRtkAdapter):
    """Filter-only adapter running ``rtk log <file>`` on combined stdout+stderr."""

    name = "rtk-log"

    def run(self, case: TestCase, timeout_sec: float = 15.0) -> AdapterResult:
        rtk_bin, skipped = self._skip_if_unavailable(case)
        if skipped is not None or rtk_bin is None:
            return skipped  # type: ignore[return-value]

        combined = _combine_streams(case.stdout, case.stderr)
        with tempfile.TemporaryDirectory(prefix="comp_guard_rtk_log_") as tmp_dir:
            root = pathlib.Path(tmp_dir)
            log_file = root / "input.log"
            log_file.write_bytes(combined.encode("utf-8", errors="replace"))
            env = _create_isolated_rtk_env(root, "", "", 0)
            return _run_subprocess(
                [rtk_bin, "log", str(log_file)],
                self.name,
                case.case_id,
                cwd=tmp_dir,
                env=env,
                timeout_sec=timeout_sec,
            )


class RtkErrAdapter(_BaseRtkAdapter):
    """Adapter running ``rtk err fake-cmd`` through an isolated stub."""

    name = "rtk-err"

    def run(self, case: TestCase, timeout_sec: float = 15.0) -> AdapterResult:
        rtk_bin, skipped = self._skip_if_unavailable(case)
        if skipped is not None or rtk_bin is None:
            return skipped  # type: ignore[return-value]

        with tempfile.TemporaryDirectory(prefix="comp_guard_rtk_err_") as tmp_dir:
            root = pathlib.Path(tmp_dir)
            env = _create_isolated_rtk_env(
                root,
                case.stdout,
                case.stderr,
                case.spec.expected_exit_code,
            )
            return _run_subprocess(
                [rtk_bin, "err", "fake-cmd"],
                self.name,
                case.case_id,
                cwd=tmp_dir,
                env=env,
                timeout_sec=timeout_sec,
            )


class CommandAdapter(BaseAdapter):
    """Custom command adapter parsed with ``shlex.split`` (stdin or ``{input_file}``)."""

    def __init__(self, name: str, cmd_template: str) -> None:
        cleaned_name = name.strip()
        cleaned_cmd = cmd_template.strip()
        if not cleaned_name:
            raise ValueError("Custom adapter name must not be empty")
        if not cleaned_cmd:
            raise ValueError("Custom adapter command must not be empty")
        argv = shlex.split(cleaned_cmd)
        if not argv:
            raise ValueError("Custom adapter command produced empty argv")
        self.name = cleaned_name
        self.cmd_template = cleaned_cmd
        self.argv_template = tuple(argv)

    def is_available(self) -> tuple[bool, str]:
        exe = self.argv_template[0]
        if _resolve_executable(exe) is None:
            return False, f"Executable not found: {exe}"
        return True, ""

    def run(self, case: TestCase, timeout_sec: float = 15.0) -> AdapterResult:
        exe = _resolve_executable(self.argv_template[0])
        if exe is None:
            return AdapterResult(
                adapter_name=self.name,
                case_id=case.case_id,
                stdout="",
                stderr="",
                exit_code=None,
                duration_ms=0.0,
                skipped=True,
                skip_reason=f"Executable not found: {self.argv_template[0]}",
            )

        combined = _combine_streams(case.stdout, case.stderr)
        with tempfile.TemporaryDirectory(prefix="comp_guard_cmd_") as tmp_dir:
            root = pathlib.Path(tmp_dir)
            input_path = root / "input.txt"
            stdout_path = root / "stdout.txt"
            stderr_path = root / "stderr.txt"
            input_path.write_bytes(combined.encode("utf-8", errors="replace"))
            stdout_path.write_bytes(case.stdout.encode("utf-8", errors="replace"))
            stderr_path.write_bytes(case.stderr.encode("utf-8", errors="replace"))

            uses_file = any("{input_file}" in tok for tok in self.argv_template)
            argv = [
                exe,
                *(tok.replace("{input_file}", str(input_path)) for tok in self.argv_template[1:]),
            ]

            env = os.environ.copy()
            env["COMP_GUARD_EXIT_CODE"] = str(case.spec.expected_exit_code)
            env["COMP_GUARD_FAMILY"] = case.family
            env["COMP_GUARD_CASE_ID"] = case.case_id
            env["COMP_GUARD_STDOUT_FILE"] = str(stdout_path)
            env["COMP_GUARD_STDERR_FILE"] = str(stderr_path)

            return _run_subprocess(
                argv,
                self.name,
                case.case_id,
                cwd=None,
                env=env,
                input_text=None if uses_file else combined,
                timeout_sec=timeout_sec,
            )


def list_builtin_adapters() -> list[str]:
    """Return the ordered list of built-in adapter names."""
    return list(BUILTIN_ADAPTERS)


def parse_custom_cmd_spec(spec: str) -> CommandAdapter:
    """Parse a ``NAME=CMD`` specification into a ``CommandAdapter``."""
    name, sep, cmd = spec.partition("=")
    if not sep or not name.strip() or not cmd.strip():
        raise ValueError(f"Invalid --cmd spec {spec!r}; expected NAME=CMD")
    return CommandAdapter(name=name.strip(), cmd_template=cmd.strip())


def get_adapter(name: str, binary_path: str | None = None) -> BaseAdapter:
    """Instantiate a built-in adapter by name."""
    key = name.strip()
    if key == "raw":
        return RawAdapter()
    if key == "head-tail":
        return HeadTailAdapter()
    if key == "tail-200":
        return Tail200Adapter()
    if key == "hybrid-grep-tail":
        return HybridGrepTailAdapter()
    if key == "fts-signals":
        return FtsSignalsAdapter(adaptive=False)
    if key == "fts-signals-adaptive":
        return FtsSignalsAdapter(adaptive=True)
    if key == "rtk":
        return RtkAdapter(binary_path=binary_path)
    if key == "rtk-log":
        return RtkLogAdapter(binary_path=binary_path)
    if key == "rtk-err":
        return RtkErrAdapter(binary_path=binary_path)
    raise ValueError(
        f"Unknown adapter {name!r}; expected one of {', '.join(BUILTIN_ADAPTERS)}"
    )


def resolve_adapters(
    names: Sequence[str],
    custom_cmds: Sequence[str] = (),
) -> list[BaseAdapter]:
    """Resolve built-in adapter names and ``NAME=CMD`` specs into adapter instances."""
    adapters: list[BaseAdapter] = []
    seen: set[str] = set()
    for raw_name in names:
        cleaned = raw_name.strip()
        if not cleaned or cleaned in seen:
            continue
        adapters.append(get_adapter(cleaned))
        seen.add(cleaned)
    for spec in custom_cmds:
        adapter = parse_custom_cmd_spec(spec)
        if adapter.name in seen:
            raise ValueError(f"Duplicate adapter name: {adapter.name!r}")
        adapters.append(adapter)
        seen.add(adapter.name)
    return adapters
