"""Deterministic seeded error-loss mutator for comp-guard test cases."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import json
import random
import re

from comp_guard.models import SignalGroup, SignalSpec, TestCase

MUTATION_NAMES: tuple[str, ...] = (
    "position_start",
    "position_middle",
    "buried_10k",
    "position_end",
    "stderr_only",
    "ansi_wrapped",
    "crlf_and_unicode",
    "setup_error_zero_tests",
    "empty_stdout_nonzero_exit",
)

_DEFAULT_FALSE_GREEN_PATTERNS: tuple[str, ...] = (
    r"PASS\s*\(0\)\s*FAIL\s*\(0\)",
    r"\b0\s+failed\b",
    r"\b0\s+errors?\b",
    r"\bAll\s+tests\s+passed\b",
    r"\bno\s+errors?\b",
    r"\bOK\b",
)

_NOISE_TEMPLATES: tuple[str, ...] = (
    "2026-06-15T10:{minute:02d}:{second:02d}Z INFO  worker-{worker} processed batch={seq} items={items} latency_ms={latency}",
    "[info] cache.lookup key=artifact-{seq:06d} status=hit elapsed_ms={latency}",
    "[debug] scheduler tick={seq} queue_depth={depth} mem_mb={mem}",
    "2026-06-15T10:{minute:02d}:{second:02d}Z INFO  http.access method=GET path=/healthz status=200 duration_ms={latency}",
    "[trace] pool.connection id=conn-{worker} reused=true active={depth}",
    "2026-06-15T10:{minute:02d}:{second:02d}Z INFO  metrics.flush series={items} bytes={mem}024 target=local",
)

_HARMLESS_PROGRESS_LINES: tuple[str, ...] = (
    "Initializing runner workspace...",
    "Loading local configuration profile...",
    "Executing diagnostic pipeline...",
    "Collecting output artifacts...",
    "Finalizing command execution...",
)

_UNICODE_CONTEXT_LINES: tuple[str, ...] = (
    "Диагностика: сбой проверки модуля «оплата» (UTF-8)",
    "Контекст: обнаружено расхождение состояния в подсистеме «заказы»",
    "Примечание: проверка окружения завершена — кодировка UTF-8 / CRLF",
    "Трассировка: повторный запрос к узлу «хранилище» отменён",
)

_SIGNAL_ANSI_CODES: tuple[str, ...] = ("\x1b[31m", "\x1b[1;31m", "\x1b[33m")
_NEUTRAL_ANSI_CODES: tuple[str, ...] = ("\x1b[2m", "\x1b[36m", "\x1b[90m")
_ANSI_RESET = "\x1b[0m"


def list_mutations() -> list[str]:
    """Return the ordered list of supported mutation names."""
    return list(MUTATION_NAMES)


def _merge_patterns(
    primary: tuple[str, ...],
    extra: tuple[str, ...],
) -> tuple[str, ...]:
    """Merge regex pattern tuples while preserving order and uniqueness."""
    seen: set[str] = set()
    merged: list[str] = []
    for pattern in (*primary, *extra):
        if pattern not in seen:
            seen.add(pattern)
            merged.append(pattern)
    return tuple(merged)


def _make_noise_lines(
    count: int,
    rng: random.Random,
    start_seq: int = 0,
) -> list[str]:
    """Generate deterministic neutral log lines without error/pass keywords."""
    lines: list[str] = []
    num_templates = len(_NOISE_TEMPLATES)
    for idx in range(count):
        seq = start_seq + idx
        template = _NOISE_TEMPLATES[idx % num_templates]
        lines.append(
            template.format(
                minute=(seq // 60) % 60,
                second=seq % 60,
                worker=(idx % 8) + 1,
                seq=seq,
                items=rng.randint(10, 250),
                latency=rng.randint(1, 95),
                depth=rng.randint(0, 32),
                mem=rng.randint(64, 512),
            )
        )
    return lines


def _combined_payload(case: TestCase) -> str:
    """Combine non-empty stdout and stderr into a single diagnostic block."""
    parts: list[str] = []
    if case.stdout:
        parts.append(case.stdout.rstrip("\r\n"))
    if case.stderr:
        parts.append(case.stderr.rstrip("\r\n"))
    return "\n".join(parts)


def _ensure_trailing_newline(text: str, newline: str = "\n") -> str:
    """Ensure non-empty text ends with the specified newline sequence."""
    if not text:
        return ""
    if text.endswith(newline):
        return text
    return text + newline


def _line_matches_any_signal(line: str, signal_groups: tuple[SignalGroup, ...]) -> bool:
    """Return True if the line matches any pattern in the provided signal groups."""
    for group in signal_groups:
        flags = 0 if group.case_sensitive else re.IGNORECASE
        for pattern in group.patterns:
            if re.search(pattern, line, flags):
                return True
    return False


def _wrap_text_with_ansi(
    text: str,
    signal_groups: tuple[SignalGroup, ...],
    rng: random.Random,
) -> str:
    """Wrap each non-empty line in ANSI SGR color sequences without altering text."""
    if not text:
        return ""
    out_lines: list[str] = []
    for raw_line in text.splitlines(keepends=True):
        if raw_line.endswith("\r\n"):
            body, ending = raw_line[:-2], "\r\n"
        elif raw_line.endswith("\n") or raw_line.endswith("\r"):
            body, ending = raw_line[:-1], raw_line[-1:]
        else:
            body, ending = raw_line, ""
        if not body.strip():
            out_lines.append(raw_line)
            continue
        if _line_matches_any_signal(body, signal_groups):
            code = rng.choice(_SIGNAL_ANSI_CODES)
        else:
            code = rng.choice(_NEUTRAL_ANSI_CODES)
        out_lines.append(f"{code}{body}{_ANSI_RESET}{ending}")
    return "".join(out_lines)


def _to_crlf(text: str) -> str:
    """Normalize all line endings in text to CRLF (\\r\\n)."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.replace("\n", "\r\n")


def _build_setup_error(case: TestCase, rng: random.Random) -> tuple[str, str, tuple[SignalGroup, ...]]:
    """Build a family-appropriate setup/pre-test error with zero executed tests."""
    line_no = rng.randint(8, 48)
    family = case.family.lower()

    if family == "playwright":
        payload = {
            "config": {
                "projects": [{"name": "chromium"}],
                "reporter": [["json"]],
            },
            "suites": [],
            "errors": [
                {
                    "message": (
                        f"Error: Cannot find module './fixtures/auth' in global setup "
                        f"(setup_auth.ts:{line_no}:5)"
                    ),
                    "location": {
                        "file": "setup_auth.ts",
                        "line": line_no,
                        "column": 5,
                    },
                    "stack": (
                        f"Error: Cannot find module './fixtures/auth'\n"
                        f"    at globalSetup (setup_auth.ts:{line_no}:5)"
                    ),
                }
            ],
            "stats": {
                "startTime": "2026-06-15T10:00:00.000Z",
                "duration": 0,
                "expected": 0,
                "skipped": 0,
                "unexpected": 0,
                "flaky": 0,
            },
        }
        groups = (
            SignalGroup("location", (r"setup_auth\.ts",)),
            SignalGroup("error_type", (r"Cannot find module",)),
            SignalGroup("context", (r"global setup",)),
        )
        return json.dumps(payload, indent=2) + "\n", "", groups

    if family == "vitest":
        payload = {
            "numTotalTestSuites": 0,
            "numPassedTestSuites": 0,
            "numFailedTestSuites": 0,
            "numPendingTestSuites": 0,
            "numTotalTests": 0,
            "numPassedTests": 0,
            "numFailedTests": 0,
            "numPendingTests": 0,
            "numTodoTests": 0,
            "startTime": 1781517600000,
            "success": False,
            "testResults": [],
            "errors": [
                {
                    "message": (
                        f"Error: Failed to load config vitest.config.ts:{line_no}: "
                        f"SyntaxError: Unexpected token"
                    ),
                    "location": {"file": "vitest.config.ts", "line": line_no},
                }
            ],
        }
        groups = (
            SignalGroup("location", (r"vitest\.config\.ts",)),
            SignalGroup("error_type", (r"Failed to load config", r"SyntaxError")),
            SignalGroup("context", (r"Unexpected token",)),
        )
        return json.dumps(payload, indent=2) + "\n", "", groups

    if family == "jest":
        payload = {
            "numTotalTestSuites": 0,
            "numPassedTestSuites": 0,
            "numFailedTestSuites": 0,
            "numPendingTestSuites": 0,
            "numRuntimeErrorTestSuites": 1,
            "numTotalTests": 0,
            "numPassedTests": 0,
            "numFailedTests": 0,
            "numPendingTests": 0,
            "startTime": 1781517600000,
            "success": False,
            "wasInterrupted": False,
            "testResults": [],
            "errors": [
                {
                    "message": (
                        f"Validation Error: Module ./setup/jest.setup.ts (line {line_no}) "
                        f"in the setupFilesAfterEnv option was not found."
                    ),
                    "location": {"file": "setup/jest.setup.ts", "line": line_no},
                }
            ],
        }
        groups = (
            SignalGroup("location", (r"jest\.setup\.ts",)),
            SignalGroup("error_type", (r"Validation Error",)),
            SignalGroup("context", (r"setupFilesAfterEnv", r"was not found")),
        )
        return json.dumps(payload, indent=2) + "\n", "", groups

    if family == "pytest":
        stdout = (
            "==================================== ERRORS ====================================\n"
            "_____________________ ERROR collecting tests/conftest.py _______________________\n"
            "ImportError while importing test module 'tests/conftest.py'.\n"
            f"tests/conftest.py:{line_no}: in <module>\n"
            "    from app.bootstrap import create_client\n"
            "E   ModuleNotFoundError: No module named 'app.bootstrap'\n"
            "=========================== short test summary info ============================\n"
            "ERROR tests/conftest.py - ModuleNotFoundError: No module named 'app.bootstrap'\n"
            "!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!\n"
            "no tests ran in 0.05s\n"
        )
        groups = (
            SignalGroup("location", (r"tests/conftest\.py",)),
            SignalGroup("error_type", (r"ModuleNotFoundError", r"ImportError")),
            SignalGroup("cause", (r"app\.bootstrap",)),
        )
        return stdout, "", groups

    if family == "cargo":
        stdout = (
            "   Compiling service v0.1.0\n"
            "error[E0432]: unresolved import `crate::bootstrap`\n"
            f" --> src/lib.rs:{line_no}:5\n"
            "  |\n"
            f"{line_no} | use crate::bootstrap::init;\n"
            "  |     ^^^^^^^^^^^^^^^^^^^^^^ no `bootstrap` in the root\n"
            "error: could not compile `service` (lib test) due to 1 previous error\n"
            "running 0 tests\n"
        )
        groups = (
            SignalGroup("location", (r"src/lib\.rs",)),
            SignalGroup("error_code", (r"E0432",)),
            SignalGroup("cause", (r"unresolved import", r"crate::bootstrap")),
        )
        return stdout, "", groups

    if family == "tsc":
        stdout = (
            f"tsconfig.json({line_no},1): error TS18003: "
            "No inputs were found in config file 'tsconfig.json'.\n"
            "Found 1 error.\n"
        )
        groups = (
            SignalGroup("location", (r"tsconfig\.json",)),
            SignalGroup("error_code", (r"TS18003",)),
            SignalGroup("cause", (r"No inputs were found",)),
        )
        return stdout, "", groups

    if family == "eslint":
        stderr = (
            "Oops! Something went wrong! :(\n\n"
            "ESLint: 8.57.0\n\n"
            f"ESLint couldn't find a configuration file (check line {line_no}).\n"
        )
        groups = (
            SignalGroup("error_type", (r"Something went wrong", r"ESLint")),
            SignalGroup("cause", (r"configuration file",)),
        )
        return "", stderr, groups

    if family == "dotnet":
        stdout = (
            "  Determining projects to restore...\n"
            f"/workspace/src/Bootstrap.cs({line_no},9): error CS0246: "
            "The type or namespace name 'StartupConfig' could not be found [/workspace/App.csproj]\n\n"
            "Build FAILED.\n"
            "    0 Warning(s)\n"
            "    1 Error(s)\n"
        )
        groups = (
            SignalGroup("location", (r"src/Bootstrap\.cs",)),
            SignalGroup("error_code", (r"CS0246",)),
            SignalGroup("cause", (r"StartupConfig", r"Build FAILED")),
        )
        return stdout, "", groups

    if family == "ctest":
        stderr = (
            f"CMake Error at CMakeLists.txt:{line_no} (include):\n"
            "  include could not find requested file:\n"
            "    CTestConfig.cmake\n"
            "Errors while running CTest\n"
        )
        groups = (
            SignalGroup("location", (r"CMakeLists\.txt", r"CTestConfig\.cmake")),
            SignalGroup("error_type", (r"CMake Error",)),
            SignalGroup("cause", (r"could not find requested file",)),
        )
        return "", stderr, groups

    if family == "docker":
        stdout = (
            "Error response from daemon: failed to create task for container: "
            f"OCI runtime create failed: container_linux.go:{line_no}: "
            "starting container process caused: exec: \"/app/server\": stat /app/server: no such file or directory\n"
        )
        groups = (
            SignalGroup("location", (r"container_linux\.go", r"/app/server")),
            SignalGroup("error_type", (r"OCI runtime create failed",)),
            SignalGroup("cause", (r"no such file or directory",)),
        )
        return stdout, "", groups

    if family == "kubectl":
        stdout = (
            "Error from server (Invalid): pod/app startup aborted: "
            f"configmap \"runtime-env\" (ref line {line_no}) not found\n"
        )
        groups = (
            SignalGroup("location", (r"pod/app", r"runtime-env")),
            SignalGroup("error_type", (r"Error from server",)),
            SignalGroup("cause", (r"not found",)),
        )
        return stdout, "", groups

    if family == "git":
        stderr = (
            "fatal: not a git repository (or any of the parent directories): .git\n"
        )
        groups = (
            SignalGroup("error_type", (r"fatal:",)),
            SignalGroup("cause", (r"not a git repository",)),
        )
        return "", stderr, groups

    stdout = (
        f"FATAL: bootstrap failed before worker startup at init/config.py:{line_no}: "
        "missing required environment variable DB_URL\n"
    )
    groups = (
        SignalGroup("location", (r"init/config\.py",)),
        SignalGroup("error_type", (r"FATAL:",)),
        SignalGroup("cause", (r"DB_URL", r"missing required environment variable")),
    )
    return stdout, "", groups


def _with_mutation_meta(
    case: TestCase,
    mutation_name: str,
    *,
    stdout: str,
    stderr: str,
    spec: SignalSpec | None = None,
    extra_tags: tuple[str, ...] = (),
    extra_metadata: tuple[tuple[str, str], ...] = (),
) -> TestCase:
    """Return a copy of case updated with mutated payload, id, and metadata."""
    tags = case.tags
    for tag in (mutation_name, *extra_tags):
        if tag not in tags:
            tags = (*tags, tag)
    metadata = (*case.metadata, ("parent_case_id", case.case_id), *extra_metadata)
    return replace(
        case,
        case_id=f"{case.case_id}__{mutation_name}",
        name=f"{case.name} [{mutation_name}]",
        stdout=stdout,
        stderr=stderr,
        spec=spec if spec is not None else case.spec,
        mutation=mutation_name,
        tags=tags,
        metadata=metadata,
    )


def apply_mutation(
    case: TestCase,
    mutation_name: str,
    rng: random.Random,
) -> TestCase:
    """Apply a single named deterministic mutation to a TestCase."""
    if mutation_name not in MUTATION_NAMES:
        raise ValueError(
            f"Unknown mutation {mutation_name!r}; expected one of {MUTATION_NAMES}"
        )

    if mutation_name == "position_start":
        payload = _combined_payload(case)
        noise_after = _make_noise_lines(300 + rng.randint(0, 60), rng, start_seq=1)
        lines = [payload, *noise_after] if payload else noise_after
        return _with_mutation_meta(
            case,
            mutation_name,
            stdout=_ensure_trailing_newline("\n".join(lines)),
            stderr="",
        )

    if mutation_name == "position_middle":
        payload = _combined_payload(case)
        before_count = 250 + rng.randint(0, 40)
        after_count = 250 + rng.randint(0, 40)
        noise_before = _make_noise_lines(before_count, rng, start_seq=1)
        noise_after = _make_noise_lines(after_count, rng, start_seq=before_count + 1)
        lines = [*noise_before, payload, *noise_after] if payload else [*noise_before, *noise_after]
        return _with_mutation_meta(
            case,
            mutation_name,
            stdout=_ensure_trailing_newline("\n".join(lines)),
            stderr="",
        )

    if mutation_name == "buried_10k":
        payload = _combined_payload(case)
        noise_before = _make_noise_lines(5_000, rng, start_seq=1)
        noise_after = _make_noise_lines(5_000, rng, start_seq=5_001)
        lines = [*noise_before, payload, *noise_after] if payload else [*noise_before, *noise_after]
        return _with_mutation_meta(
            case,
            mutation_name,
            stdout=_ensure_trailing_newline("\n".join(lines)),
            stderr="",
        )

    if mutation_name == "position_end":
        payload = _combined_payload(case)
        noise_before = _make_noise_lines(300 + rng.randint(0, 60), rng, start_seq=1)
        lines = [*noise_before, payload] if payload else noise_before
        return _with_mutation_meta(
            case,
            mutation_name,
            stdout=_ensure_trailing_newline("\n".join(lines)),
            stderr="",
        )

    if mutation_name == "stderr_only":
        payload = _combined_payload(case)
        if rng.random() < 0.5:
            stdout = ""
        else:
            start_idx = rng.randint(0, len(_HARMLESS_PROGRESS_LINES) - 3)
            stdout = "\n".join(_HARMLESS_PROGRESS_LINES[start_idx : start_idx + 3]) + "\n"
        return _with_mutation_meta(
            case,
            mutation_name,
            stdout=stdout,
            stderr=_ensure_trailing_newline(payload),
        )

    if mutation_name == "ansi_wrapped":
        stdout = _wrap_text_with_ansi(case.stdout, case.spec.signal_groups, rng)
        stderr = _wrap_text_with_ansi(case.stderr, case.spec.signal_groups, rng)
        return _with_mutation_meta(
            case,
            mutation_name,
            stdout=stdout,
            stderr=stderr,
        )

    if mutation_name == "crlf_and_unicode":
        context_line = rng.choice(_UNICODE_CONTEXT_LINES)
        stdout = _to_crlf(case.stdout)
        stderr = _to_crlf(case.stderr)
        if stdout or not stderr:
            stdout = _ensure_trailing_newline(stdout, "\r\n") + f"{context_line}\r\n"
        else:
            stderr = _ensure_trailing_newline(stderr, "\r\n") + f"{context_line}\r\n"
        return _with_mutation_meta(
            case,
            mutation_name,
            stdout=stdout,
            stderr=stderr,
        )

    if mutation_name == "setup_error_zero_tests":
        stdout, stderr, groups = _build_setup_error(case, rng)
        exit_code = case.spec.expected_exit_code if case.spec.expected_exit_code != 0 else 1
        false_green = _merge_patterns(
            case.spec.false_green_patterns,
            _DEFAULT_FALSE_GREEN_PATTERNS,
        )
        new_spec = SignalSpec(
            expected_exit_code=exit_code,
            signal_groups=groups,
            false_green_patterns=false_green,
            false_alarm_patterns=case.spec.false_alarm_patterns,
        )
        return _with_mutation_meta(
            case,
            mutation_name,
            stdout=stdout,
            stderr=stderr,
            spec=new_spec,
            extra_tags=("setup-error",),
            extra_metadata=(("setup_zero_tests", "true"),),
        )

    # empty_stdout_nonzero_exit
    exit_code = case.spec.expected_exit_code if case.spec.expected_exit_code != 0 else 1
    false_green = _merge_patterns(
        case.spec.false_green_patterns,
        _DEFAULT_FALSE_GREEN_PATTERNS,
    )
    new_spec = SignalSpec(
        expected_exit_code=exit_code,
        signal_groups=(),
        false_green_patterns=false_green,
        false_alarm_patterns=case.spec.false_alarm_patterns,
    )
    return _with_mutation_meta(
        case,
        mutation_name,
        stdout="",
        stderr="",
        spec=new_spec,
    )


def generate_mutated_cases(
    cases: Sequence[TestCase],
    mutations_per_case: int = 2,
    seed: int = 42,
    allowed_mutations: Sequence[str] | None = None,
) -> list[TestCase]:
    """Expand a corpus with deterministic seeded mutations on failing cases.

    Original cases (including unmodified passing controls) are always retained.
    Each emitted TestCase has a unique case_id.
    """
    if mutations_per_case < 0:
        raise ValueError(f"mutations_per_case must be >= 0, got {mutations_per_case}")

    if allowed_mutations is None:
        pool = list(MUTATION_NAMES)
    else:
        seen_pool: set[str] = set()
        pool = []
        for name in allowed_mutations:
            if name not in MUTATION_NAMES:
                raise ValueError(
                    f"Unknown mutation {name!r}; expected one of {MUTATION_NAMES}"
                )
            if name not in seen_pool:
                seen_pool.add(name)
                pool.append(name)

    rng = random.Random(seed)
    count = min(mutations_per_case, len(pool))
    emitted: list[TestCase] = []
    reserved_ids: set[str] = {case.case_id for case in cases}
    emitted_ids: set[str] = set()

    def _next_unique_id(base_id: str) -> str:
        if base_id not in reserved_ids:
            return base_id
        suffix = 2
        candidate = f"{base_id}_{suffix}"
        while candidate in reserved_ids:
            suffix += 1
            candidate = f"{base_id}_{suffix}"
        return candidate

    for case in cases:
        if case.case_id in emitted_ids:
            emitted_case = replace(case, case_id=_next_unique_id(case.case_id))
        else:
            emitted_case = case
        reserved_ids.add(emitted_case.case_id)
        emitted_ids.add(emitted_case.case_id)
        emitted.append(emitted_case)
        if not emitted_case.spec.is_failure or count == 0:
            continue
        chosen = rng.sample(pool, count)
        for mutation_name in chosen:
            child_rng = random.Random(rng.getrandbits(64))
            mutated = apply_mutation(emitted_case, mutation_name, child_rng)
            if mutated.case_id in reserved_ids:
                mutated = replace(mutated, case_id=_next_unique_id(mutated.case_id))
            reserved_ids.add(mutated.case_id)
            emitted_ids.add(mutated.case_id)
            emitted.append(mutated)

    return emitted


__all__ = [
    "MUTATION_NAMES",
    "list_mutations",
    "apply_mutation",
    "generate_mutated_cases",
]
