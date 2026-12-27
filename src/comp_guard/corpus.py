"""Golden test-case corpus and known-regression repro registry for comp-guard.

All fixtures are deterministic, synthetic, and self-contained (zero network or
filesystem side effects). Each failing case declares strict SignalGroups that
must match its own raw ``stdout + "\\n" + stderr``.
"""
from __future__ import annotations

import json
from collections.abc import Iterable

from comp_guard.models import SignalGroup, SignalSpec, TestCase

FAMILIES: tuple[str, ...] = (
    "pytest",
    "playwright",
    "cargo",
    "vitest",
    "jest",
    "tsc",
    "eslint",
    "dotnet",
    "ctest",
    "docker",
    "kubectl",
    "log",
    "git",
)

_COMMON_FALSE_GREEN_PATTERNS: tuple[str, ...] = (
    r"PASS\s*\(0\)\s*FAIL\s*\(0\)",
    r"\b0\s+failed\b",
    r"\b0\s+errors?\b",
    r"\ball\s+tests?\s+passed\b",
    r"\bno\s+tests?\s+failed\b",
    r"\bno\s+errors?\s+found\b",
    r"\bno\s+issues?\s+found\b",
    r"\btest\s+result:\s*ok\b",
    r"\bworking\s+tree\s+clean\b",
    r"\bnothing\s+to\s+commit\b",
    r"\ball\s+checks?\s+passed\b",
    r"\bhealthy\b",
)

_COMMON_FALSE_ALARM_PATTERNS: tuple[str, ...] = (
    r"\bFAIL\b(?!\s*\(0\))",
    r"\bERROR\b",
    r"\bFATAL\b",
    r"\bTraceback\b",
    r"\bAssertionError\b",
    r"\bpanic\b",
    r"\bOOMKilled\b",
    r"\bCrashLoopBackOff\b",
    r"\berror\s+TS\d{4}\b",
    r"\berror\[E\d{4}\]",
)


def _fail_spec(
    exit_code: int,
    signal_groups: tuple[SignalGroup, ...],
    extra_false_green: tuple[str, ...] = (),
) -> SignalSpec:
    return SignalSpec(
        expected_exit_code=exit_code,
        signal_groups=signal_groups,
        false_green_patterns=_COMMON_FALSE_GREEN_PATTERNS + extra_false_green,
        false_alarm_patterns=(),
    )


def _pass_spec(extra_false_alarm: tuple[str, ...] = ()) -> SignalSpec:
    return SignalSpec(
        expected_exit_code=0,
        signal_groups=(),
        false_green_patterns=(),
        false_alarm_patterns=_COMMON_FALSE_ALARM_PATTERNS + extra_false_alarm,
    )


def _noise_lines(count: int, *, prefix: str = "INFO", start_idx: int = 0) -> list[str]:
    """Generate deterministic, realistic timestamped application log lines."""
    lines: list[str] = []
    services = ("gateway", "auth", "billing", "scheduler", "worker")
    routes = ("/healthz", "/api/v1/items", "/api/v1/orders", "/metrics", "/readyz")
    for offset in range(count):
        i = start_idx + offset
        hh = (i // 3600) % 24
        mm = (i // 60) % 60
        ss = i % 60
        ms = (i * 37) % 1000
        svc = services[i % len(services)]
        route = routes[i % len(routes)]
        latency = 4 + (i * 13) % 85
        lines.append(
            f"2026-12-26T{hh:02d}:{mm:02d}:{ss:02d}.{ms:03d}Z {prefix} "
            f"[{svc}] req_id=req-{i:06d} method=GET path={route} "
            f"status=200 duration_ms={latency}"
        )
    return lines


def _json_dumps(payload: dict[str, object]) -> str:
    return json.dumps(payload, indent=2) + "\n"


def _build_pytest_cases() -> list[TestCase]:
    assert_stdout = "\n".join(
        [
            "============================= test session starts ==============================",
            "platform linux -- Python 3.12.7, pytest-8.3.4, pluggy-1.5.0",
            "rootdir: /workspace",
            "collected 12 items",
            "",
            "tests/test_billing.py .....F..                                           [ 66%]",
            "tests/test_tax.py ....                                                   [100%]",
            "",
            "=================================== FAILURES ===================================",
            "_______________________ test_apply_discount_rounds_cents _______________________",
            "",
            "    def test_apply_discount_rounds_cents():",
            "        invoice = Invoice(subtotal_cents=1999)",
            "        result = invoice.apply_discount_percent(25)",
            ">       assert result.total_cents == 1500",
            "E       AssertionError: assert 1499 == 1500",
            "E        +  where 1499 = InvoiceResult(total_cents=1499, discount_cents=500).total_cents",
            "",
            "tests/test_billing.py:42: AssertionError",
            "=========================== short test summary info ============================",
            "FAILED tests/test_billing.py::test_apply_discount_rounds_cents - AssertionError: assert 1499 == 1500",
            "========================= 1 failed, 11 passed in 0.48s =========================",
            "",
        ]
    )

    collection_stdout = "\n".join(
        [
            "============================= test session starts ==============================",
            "platform linux -- Python 3.12.7, pytest-8.3.4, pluggy-1.5.0",
            "rootdir: /workspace",
            "collected 6 items / 1 error",
            "",
            "==================================== ERRORS ====================================",
            "___________________ ERROR collecting tests/test_payments.py ____________________",
            "ImportError while importing test module '/workspace/tests/test_payments.py'.",
            "Hint: make sure your test modules/packages have valid Python names.",
            "Traceback:",
            "tests/test_payments.py:7: in <module>",
            "    import stripe_webhook",
            "E   ModuleNotFoundError: No module named 'stripe_webhook'",
            "=========================== short test summary info ============================",
            "ERROR tests/test_payments.py",
            "!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!",
            "=============================== 1 error in 0.19s ===============================",
            "",
        ]
    )

    multi_stdout = "\n".join(
        [
            "============================= test session starts ==============================",
            "platform linux -- Python 3.12.7, pytest-8.3.4, pluggy-1.5.0",
            "rootdir: /workspace",
            "collected 24 items",
            "",
            "tests/test_auth.py .....F....                                            [ 41%]",
            "tests/test_cache.py .......F......                                       [100%]",
            "",
            "=================================== FAILURES ===================================",
            "_________________________ test_expired_token_rejected __________________________",
            "",
            "    def test_expired_token_rejected():",
            "        resp = client.get('/api/profile', headers={'Authorization': 'Bearer expired'})",
            ">       assert resp.status_code == 401",
            "E       AssertionError: assert 200 == 401",
            "",
            "tests/test_auth.py:88: AssertionError",
            "_________________________ test_eviction_preserves_pinned _______________________",
            "",
            "    def test_eviction_preserves_pinned():",
            "        cache.set('session:pinned', {'uid': 9}, pinned=True)",
            "        cache.evict_lru(count=10)",
            ">       assert cache.get('session:pinned')['uid'] == 9",
            "E       KeyError: 'session:pinned'",
            "",
            "tests/test_cache.py:114: KeyError",
            "=========================== short test summary info ============================",
            "FAILED tests/test_auth.py::test_expired_token_rejected - AssertionError: assert 200 == 401",
            "FAILED tests/test_cache.py::test_eviction_preserves_pinned - KeyError: 'session:pinned'",
            "========================= 2 failed, 22 passed in 1.12s =========================",
            "",
        ]
    )

    no_tests_stdout = "\n".join(
        [
            "============================= test session starts ==============================",
            "platform linux -- Python 3.12.7, pytest-8.3.4, pluggy-1.5.0",
            "rootdir: /workspace",
            "collected 0 items",
            "",
            "============================ no tests ran in 0.02s =============================",
            "",
        ]
    )

    pass_stdout = "\n".join(
        [
            "============================= test session starts ==============================",
            "platform linux -- Python 3.12.7, pytest-8.3.4, pluggy-1.5.0",
            "rootdir: /workspace",
            "collected 14 items",
            "",
            "tests/test_billing.py ........                                           [ 57%]",
            "tests/test_tax.py ......                                                 [100%]",
            "",
            "============================== 14 passed in 0.36s ==============================",
            "",
        ]
    )

    skip_only_stdout = "\n".join(
        [
            "============================= test session starts ==============================",
            "platform linux -- Python 3.12.7, pytest-8.3.4, pluggy-1.5.0",
            "rootdir: /workspace",
            "collected 3 items",
            "",
            "tests/test_gpu.py sss                                                    [100%]",
            "",
            "============================== 3 skipped in 0.04s ==============================",
            "",
        ]
    )

    return [
        TestCase(
            case_id="pytest_assert_failure",
            family="pytest",
            name="pytest assertion failure",
            description="Single unit test AssertionError with exact file:line and values.",
            command_hint=("pytest",),
            stdout=assert_stdout,
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("location", (r"tests/test_billing\.py:42",)),
                    SignalGroup("test_name", (r"test_apply_discount_rounds_cents",)),
                    SignalGroup("error_type", (r"AssertionError",)),
                    SignalGroup("cause", (r"1499\s*==\s*1500",)),
                ),
            ),
            tags=("unit", "assertion"),
        ),
        TestCase(
            case_id="pytest_collection_import_error",
            family="pytest",
            name="pytest collection ImportError",
            description="Test collection interrupted by missing module import before execution.",
            command_hint=("pytest",),
            stdout=collection_stdout,
            stderr="",
            spec=_fail_spec(
                2,
                (
                    SignalGroup("location", (r"tests/test_payments\.py:7", r"tests/test_payments\.py")),
                    SignalGroup("error_type", (r"ModuleNotFoundError", r"ImportError")),
                    SignalGroup("cause", (r"stripe_webhook",)),
                ),
            ),
            tags=("collection", "import-error"),
        ),
        TestCase(
            case_id="pytest_multi_failure",
            family="pytest",
            name="pytest multiple failures",
            description="Two independent test failures across auth and cache modules.",
            command_hint=("pytest",),
            stdout=multi_stdout,
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("auth_location", (r"tests/test_auth\.py:88",)),
                    SignalGroup("auth_test", (r"test_expired_token_rejected",)),
                    SignalGroup("auth_cause", (r"200\s*==\s*401",)),
                    SignalGroup("cache_location", (r"tests/test_cache\.py:114",)),
                    SignalGroup("cache_test", (r"test_eviction_preserves_pinned",)),
                    SignalGroup("cache_cause", (r"KeyError.*session:pinned", r"session:pinned")),
                ),
            ),
            tags=("unit", "multi-failure"),
        ),
        TestCase(
            case_id="pytest_no_tests_collected",
            family="pytest",
            name="pytest no tests collected (exit 5)",
            description="pytest exits 5 when 0 tests are collected; compressors must preserve exit 5 and the zero-collected signal.",
            command_hint=("pytest",),
            stdout=no_tests_stdout,
            stderr="",
            spec=_fail_spec(
                5,
                (
                    SignalGroup("collection", (r"collected\s+0\s+items", r"no\s+tests?\s+collected")),
                    SignalGroup("outcome", (r"no\s+tests?\s+(?:ran|collected)",)),
                ),
            ),
            tags=("collection", "zero-tests"),
        ),
        TestCase(
            case_id="pytest_skip_only_control",
            family="pytest",
            name="pytest skip-only control (exit 0)",
            description="Authentic pytest run where all 3 collected tests are skipped (exit 0, no '0 passed' line in raw output).",
            command_hint=("pytest",),
            stdout=skip_only_stdout,
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass", "skip-only"),
        ),
        TestCase(
            case_id="pytest_pass_control",
            family="pytest",
            name="pytest passing control",
            description="All 14 pytest unit tests pass cleanly.",
            command_hint=("pytest",),
            stdout=pass_stdout,
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass"),
        ),
    ]


def _build_playwright_cases() -> list[TestCase]:
    pw_fail_payload: dict[str, object] = {
        "config": {"rootDir": "/workspace/e2e", "workers": 2},
        "suites": [
            {
                "title": "checkout.spec.ts",
                "file": "checkout.spec.ts",
                "specs": [
                    {
                        "title": "renders cart summary",
                        "ok": True,
                        "file": "checkout.spec.ts",
                        "line": 18,
                        "column": 3,
                        "tests": [
                            {
                                "expectedStatus": "passed",
                                "status": "expected",
                                "projectName": "chromium",
                                "results": [
                                    {"status": "passed", "duration": 640, "retry": 0, "errors": []}
                                ],
                            }
                        ],
                    },
                    {
                        "title": "should charge saved card",
                        "ok": False,
                        "file": "checkout.spec.ts",
                        "line": 54,
                        "column": 3,
                        "tests": [
                            {
                                "expectedStatus": "passed",
                                "status": "unexpected",
                                "projectName": "chromium",
                                "results": [
                                    {
                                        "status": "failed",
                                        "duration": 5210,
                                        "retry": 0,
                                        "error": {
                                            "message": (
                                                "Error: Timed out 5000ms waiting for expect(locator).toBeVisible()\n"
                                                "Locator: getByTestId('payment-confirmed')\n"
                                                "Expected: visible\n"
                                                "Received: <element(s) not found>"
                                            ),
                                            "stack": (
                                                "Error: Timed out 5000ms waiting for expect(locator).toBeVisible()\n"
                                                "    at /workspace/e2e/checkout.spec.ts:54:47"
                                            ),
                                            "location": {
                                                "file": "/workspace/e2e/checkout.spec.ts",
                                                "line": 54,
                                                "column": 47,
                                            },
                                        },
                                        "errors": [
                                            {
                                                "message": (
                                                    "Error: Timed out 5000ms waiting for expect(locator).toBeVisible()\n"
                                                    "Locator: getByTestId('payment-confirmed')\n"
                                                    "Expected: visible\n"
                                                    "Received: <element(s) not found>"
                                                ),
                                                "location": {
                                                    "file": "/workspace/e2e/checkout.spec.ts",
                                                    "line": 54,
                                                    "column": 47,
                                                },
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    },
                ],
            }
        ],
        "errors": [],
        "stats": {
            "startTime": "2026-12-26T10:00:00.000Z",
            "duration": 5890.0,
            "expected": 1,
            "skipped": 0,
            "unexpected": 1,
            "flaky": 0,
        },
    }

    rtk_5607_payload: dict[str, object] = {
        "config": {"rootDir": "/workspace/e2e", "workers": 2},
        "suites": [],
        "errors": [
            {
                "message": (
                    "Error: Cannot find module './fixtures/auth-state.json'\n"
                    "Require stack:\n"
                    "- /workspace/e2e/global-setup.ts"
                ),
                "stack": (
                    "Error: Cannot find module './fixtures/auth-state.json'\n"
                    "    at globalSetup (/workspace/e2e/global-setup.ts:14:22)"
                ),
                "location": {
                    "file": "/workspace/e2e/global-setup.ts",
                    "line": 14,
                    "column": 22,
                },
            }
        ],
        "stats": {
            "startTime": "2026-12-26T10:01:00.000Z",
            "duration": 412.5,
            "expected": 0,
            "skipped": 0,
            "unexpected": 0,
            "flaky": 0,
        },
    }

    pw_timeout_payload: dict[str, object] = {
        "config": {"rootDir": "/workspace/e2e", "workers": 1},
        "suites": [
            {
                "title": "search.spec.ts",
                "file": "search.spec.ts",
                "specs": [
                    {
                        "title": "filters results within budget",
                        "ok": False,
                        "file": "search.spec.ts",
                        "line": 89,
                        "column": 3,
                        "tests": [
                            {
                                "expectedStatus": "passed",
                                "status": "unexpected",
                                "projectName": "chromium",
                                "results": [
                                    {
                                        "status": "timedOut",
                                        "duration": 30001,
                                        "retry": 0,
                                        "error": {
                                            "message": "Test timeout of 30000ms exceeded.",
                                            "stack": (
                                                "Test timeout of 30000ms exceeded.\n"
                                                "    at /workspace/e2e/search.spec.ts:89:11"
                                            ),
                                            "location": {
                                                "file": "/workspace/e2e/search.spec.ts",
                                                "line": 89,
                                                "column": 11,
                                            },
                                        },
                                        "errors": [
                                            {
                                                "message": "Test timeout of 30000ms exceeded.",
                                                "location": {
                                                    "file": "/workspace/e2e/search.spec.ts",
                                                    "line": 89,
                                                    "column": 11,
                                                },
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
        "errors": [],
        "stats": {
            "startTime": "2026-12-26T10:02:00.000Z",
            "duration": 30040.0,
            "expected": 0,
            "skipped": 0,
            "unexpected": 1,
            "flaky": 0,
        },
    }

    pw_pass_payload: dict[str, object] = {
        "config": {"rootDir": "/workspace/e2e", "workers": 2},
        "suites": [
            {
                "title": "smoke.spec.ts",
                "file": "smoke.spec.ts",
                "specs": [
                    {
                        "title": "loads home page",
                        "ok": True,
                        "file": "smoke.spec.ts",
                        "line": 8,
                        "column": 3,
                        "tests": [
                            {
                                "expectedStatus": "passed",
                                "status": "expected",
                                "projectName": "chromium",
                                "results": [
                                    {"status": "passed", "duration": 420, "retry": 0, "errors": []}
                                ],
                            }
                        ],
                    },
                    {
                        "title": "opens settings modal",
                        "ok": True,
                        "file": "smoke.spec.ts",
                        "line": 21,
                        "column": 3,
                        "tests": [
                            {
                                "expectedStatus": "passed",
                                "status": "expected",
                                "projectName": "chromium",
                                "results": [
                                    {"status": "passed", "duration": 310, "retry": 0, "errors": []}
                                ],
                            }
                        ],
                    },
                ],
            }
        ],
        "errors": [],
        "stats": {
            "startTime": "2026-12-26T10:03:00.000Z",
            "duration": 780.0,
            "expected": 2,
            "skipped": 0,
            "unexpected": 0,
            "flaky": 0,
        },
    }

    return [
        TestCase(
            case_id="playwright_test_failure",
            family="playwright",
            name="Playwright JSON test failure",
            description="Playwright JSON report with 1 passed and 1 failed assertion test.",
            command_hint=("playwright", "test", "--reporter=json"),
            stdout=_json_dumps(pw_fail_payload),
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("location", (r"checkout\.spec\.ts",)),
                    SignalGroup("test_name", (r"should charge saved card",)),
                    SignalGroup("cause", (r"payment-confirmed", r"toBeVisible")),
                ),
            ),
            tags=("e2e", "json"),
        ),
        TestCase(
            case_id="playwright_rtk_5607_toplevel_errors",
            family="playwright",
            name="Playwright pre-test top-level errors (rtk#5607)",
            description=(
                "Playwright JSON report with suites=[] and non-empty top-level errors "
                "from global-setup failure at exit 1 (regression repro for rtk-ai/rtk#5607)."
            ),
            command_hint=("playwright", "test", "--reporter=json"),
            stdout=_json_dumps(rtk_5607_payload),
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("location", (r"global-setup\.ts",)),
                    SignalGroup("error_type", (r"Cannot find module",)),
                    SignalGroup("cause", (r"auth-state\.json",)),
                ),
                extra_false_green=(r"PASS\s*\(0\)\s*FAIL\s*\(0\)",),
            ),
            tags=("repro", "rtk#5607", "json", "pre-test-error"),
            metadata=(
                ("repro_id", "rtk#5607"),
                ("issue", "https://github.com/rtk-ai/rtk/issues/5607"),
                ("kind", "pre-test-top-level-errors"),
            ),
        ),
        TestCase(
            case_id="playwright_test_timeout",
            family="playwright",
            name="Playwright JSON test timeout",
            description="Playwright JSON report where a test exceeds its 30000ms timeout.",
            command_hint=("playwright", "test", "--reporter=json"),
            stdout=_json_dumps(pw_timeout_payload),
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("location", (r"search\.spec\.ts",)),
                    SignalGroup("test_name", (r"filters results within budget",)),
                    SignalGroup("cause", (r"timeout.*30000ms", r"timedOut")),
                ),
            ),
            tags=("e2e", "json", "timeout"),
        ),
        TestCase(
            case_id="playwright_pass_control",
            family="playwright",
            name="Playwright JSON passing control",
            description="Playwright JSON report with 2 passing tests and no errors.",
            command_hint=("playwright", "test", "--reporter=json"),
            stdout=_json_dumps(pw_pass_payload),
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass", "json"),
        ),
    ]


def _build_cargo_cases() -> list[TestCase]:
    panic_stdout = "\n".join(
        [
            "running 5 tests",
            "test ledger::tests::test_deposit_increases_balance ... ok",
            "test ledger::tests::test_zero_transfer_noop ... ok",
            "test ledger::tests::test_transfer_rejects_overdraft ... FAILED",
            "test config::tests::test_default_timeout ... ok",
            "test config::tests::test_env_override ... ok",
            "",
            "failures:",
            "",
            "---- ledger::tests::test_transfer_rejects_overdraft stdout ----",
            "thread 'ledger::tests::test_transfer_rejects_overdraft' panicked at src/ledger.rs:118:9:",
            "assertion `left == right` failed",
            "  left: Ok(250)",
            " right: Err(InsufficientFunds)",
            "note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace",
            "",
            "",
            "failures:",
            "    ledger::tests::test_transfer_rejects_overdraft",
            "",
            "test result: FAILED. 4 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s",
            "",
        ]
    )
    panic_stderr = "\n".join(
        [
            "    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.42s",
            "     Running unittests src/lib.rs (target/debug/deps/ledger-9a1b2c3d4e)",
            "error: test failed, to rerun pass `--lib`",
            "",
        ]
    )

    compile_stderr = "\n".join(
        [
            "   Compiling ledger v0.4.0 (/workspace)",
            "error[E0308]: mismatched types",
            "  --> src/config/parser.rs:64:17",
            "   |",
            "64 |     let port: u16 = raw_port;",
            "   |               ---   ^^^^^^^^ expected `u16`, found `&str`",
            "   |               |",
            "   |               expected due to this",
            "",
            "For more information about this error, try `rustc --explain E0308`.",
            "error: could not compile `ledger` (lib test) due to 1 previous error",
            "",
        ]
    )

    build_script_stderr = "\n".join(
        [
            "   Compiling openssl-sys v0.9.102",
            "error: failed to run custom build command for `openssl-sys v0.9.102`",
            "",
            "Caused by:",
            "  process didn't exit successfully: `target/debug/build/openssl-sys/build-script-main` (exit status: 101)",
            "  --- stderr",
            "  Could not find directory of OpenSSL installation, and this `-sys` crate cannot proceed.",
            "",
        ]
    )

    pass_stdout = "\n".join(
        [
            "running 8 tests",
            "test ledger::tests::test_deposit_increases_balance ... ok",
            "test ledger::tests::test_zero_transfer_noop ... ok",
            "test ledger::tests::test_currency_rounding ... ok",
            "test ledger::tests::test_batch_commit ... ok",
            "test config::tests::test_default_timeout ... ok",
            "test config::tests::test_env_override ... ok",
            "test config::tests::test_port_bounds ... ok",
            "test config::tests::test_tls_required ... ok",
            "",
            "test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.03s",
            "",
        ]
    )
    pass_stderr = "    Finished `test` profile [unoptimized + debuginfo] target(s) in 0.18s\n"

    return [
        TestCase(
            case_id="cargo_test_panic_failure",
            family="cargo",
            name="cargo test failure and panic",
            description="Rust unit test panic with assertion diff and source location.",
            command_hint=("cargo", "test"),
            stdout=panic_stdout,
            stderr=panic_stderr,
            spec=_fail_spec(
                101,
                (
                    SignalGroup("test_name", (r"test_transfer_rejects_overdraft",)),
                    SignalGroup("location", (r"src/ledger\.rs:118",)),
                    SignalGroup("error_type", (r"panicked", r"assertion")),
                    SignalGroup("cause", (r"InsufficientFunds", r"Ok\(250\)")),
                ),
            ),
            tags=("unit", "panic"),
        ),
        TestCase(
            case_id="cargo_compile_error",
            family="cargo",
            name="cargo compile error E0308",
            description="Type mismatch preventing cargo test compilation.",
            command_hint=("cargo", "test"),
            stdout="",
            stderr=compile_stderr,
            spec=_fail_spec(
                101,
                (
                    SignalGroup("error_code", (r"E0308",)),
                    SignalGroup("location", (r"src/config/parser\.rs:64",)),
                    SignalGroup("cause", (r"expected `u16`, found `&str`", r"mismatched types")),
                ),
            ),
            tags=("compile-error", "stderr"),
        ),
        TestCase(
            case_id="cargo_build_script_error",
            family="cargo",
            name="cargo build script failure",
            description="Native crate build.rs failure on stderr before tests can run.",
            command_hint=("cargo", "test"),
            stdout="",
            stderr=build_script_stderr,
            spec=_fail_spec(
                101,
                (
                    SignalGroup("crate", (r"openssl-sys",)),
                    SignalGroup("error_type", (r"failed to run custom build command",)),
                    SignalGroup("cause", (r"Could not find directory of OpenSSL installation", r"OpenSSL")),
                ),
            ),
            tags=("build-script", "stderr"),
        ),
        TestCase(
            case_id="cargo_pass_control",
            family="cargo",
            name="cargo test passing control",
            description="All 8 Rust unit tests pass cleanly.",
            command_hint=("cargo", "test"),
            stdout=pass_stdout,
            stderr=pass_stderr,
            spec=_pass_spec(),
            tags=("control", "pass"),
        ),
    ]


def _build_vitest_cases() -> list[TestCase]:
    fail_payload: dict[str, object] = {
        "numTotalTestSuites": 2,
        "numPassedTestSuites": 1,
        "numFailedTestSuites": 1,
        "numPendingTestSuites": 0,
        "numTotalTests": 3,
        "numPassedTests": 2,
        "numFailedTests": 1,
        "numPendingTests": 0,
        "numTodoTests": 0,
        "startTime": 1766743200000,
        "success": False,
        "testResults": [
            {
                "name": "/workspace/src/utils/date.test.ts",
                "status": "passed",
                "startTime": 1766743200100,
                "endTime": 1766743200120,
                "message": "",
                "assertionResults": [
                    {
                        "ancestorTitles": ["date"],
                        "fullName": "date formats ISO dates",
                        "status": "passed",
                        "title": "formats ISO dates",
                        "duration": 3,
                        "failureMessages": [],
                    }
                ],
            },
            {
                "name": "/workspace/src/utils/currency.test.ts",
                "status": "failed",
                "startTime": 1766743200130,
                "endTime": 1766743200160,
                "message": "",
                "assertionResults": [
                    {
                        "ancestorTitles": ["currency"],
                        "fullName": "currency formats positive euro amounts",
                        "status": "passed",
                        "title": "formats positive euro amounts",
                        "duration": 2,
                        "failureMessages": [],
                    },
                    {
                        "ancestorTitles": ["currency"],
                        "fullName": "currency formats negative euro amounts",
                        "status": "failed",
                        "title": "formats negative euro amounts",
                        "duration": 7,
                        "failureMessages": [
                            "AssertionError: expected '-€12.50' to be '€-12.50'\n"
                            "    at /workspace/src/utils/currency.test.ts:28:39"
                        ],
                    },
                ],
            },
        ],
    }

    setup_error_payload: dict[str, object] = {
        "numTotalTestSuites": 1,
        "numPassedTestSuites": 0,
        "numFailedTestSuites": 1,
        "numPendingTestSuites": 0,
        "numTotalTests": 0,
        "numPassedTests": 0,
        "numFailedTests": 0,
        "numPendingTests": 0,
        "numTodoTests": 0,
        "startTime": 1766743260000,
        "success": False,
        "testResults": [
            {
                "name": "/workspace/src/db/pool.test.ts",
                "status": "failed",
                "startTime": 1766743260010,
                "endTime": 1766743260015,
                "message": (
                    "SyntaxError: Unexpected token 'export' in "
                    "/workspace/src/db/esm-helper.js:12"
                ),
                "assertionResults": [],
            }
        ],
        "unhandledErrors": [
            {
                "name": "SyntaxError",
                "message": "Unexpected token 'export' in /workspace/src/db/esm-helper.js:12",
            }
        ],
    }

    pass_payload: dict[str, object] = {
        "numTotalTestSuites": 1,
        "numPassedTestSuites": 1,
        "numFailedTestSuites": 0,
        "numPendingTestSuites": 0,
        "numTotalTests": 3,
        "numPassedTests": 3,
        "numFailedTests": 0,
        "numPendingTests": 0,
        "numTodoTests": 0,
        "startTime": 1766743320000,
        "success": True,
        "testResults": [
            {
                "name": "/workspace/src/utils/date.test.ts",
                "status": "passed",
                "startTime": 1766743320010,
                "endTime": 1766743320040,
                "message": "",
                "assertionResults": [
                    {
                        "ancestorTitles": ["date"],
                        "fullName": "date formats ISO dates",
                        "status": "passed",
                        "title": "formats ISO dates",
                        "duration": 2,
                        "failureMessages": [],
                    },
                    {
                        "ancestorTitles": ["date"],
                        "fullName": "date parses UTC timestamps",
                        "status": "passed",
                        "title": "parses UTC timestamps",
                        "duration": 1,
                        "failureMessages": [],
                    },
                    {
                        "ancestorTitles": ["date"],
                        "fullName": "date computes day delta",
                        "status": "passed",
                        "title": "computes day delta",
                        "duration": 1,
                        "failureMessages": [],
                    },
                ],
            }
        ],
    }

    return [
        TestCase(
            case_id="vitest_assertion_failure",
            family="vitest",
            name="Vitest JSON assertion failure",
            description="Vitest JSON report with 1 failing assertion test.",
            command_hint=("vitest", "run", "--reporter=json"),
            stdout=_json_dumps(fail_payload),
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("location", (r"currency\.test\.ts",)),
                    SignalGroup("test_name", (r"formats negative euro amounts",)),
                    SignalGroup("cause", (r"-€12\.50", r"AssertionError")),
                ),
            ),
            tags=("unit", "json"),
        ),
        TestCase(
            case_id="vitest_unhandled_setup_error",
            family="vitest",
            name="Vitest JSON unhandled setup error",
            description="Vitest JSON report where module loading fails with zero executed tests.",
            command_hint=("vitest", "run", "--reporter=json"),
            stdout=_json_dumps(setup_error_payload),
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("location", (r"pool\.test\.ts", r"esm-helper\.js:12")),
                    SignalGroup("error_type", (r"SyntaxError",)),
                    SignalGroup("cause", (r"Unexpected token 'export'",)),
                ),
            ),
            tags=("unit", "json", "setup-error"),
        ),
        TestCase(
            case_id="vitest_pass_control",
            family="vitest",
            name="Vitest JSON passing control",
            description="Vitest JSON report with 3 passing tests.",
            command_hint=("vitest", "run", "--reporter=json"),
            stdout=_json_dumps(pass_payload),
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass", "json"),
        ),
    ]


def _build_jest_cases() -> list[TestCase]:
    fail_payload: dict[str, object] = {
        "numFailedTestSuites": 1,
        "numFailedTests": 1,
        "numPassedTestSuites": 0,
        "numPassedTests": 1,
        "numPendingTestSuites": 0,
        "numPendingTests": 0,
        "numRuntimeErrorTestSuites": 0,
        "numTodoTests": 0,
        "numTotalTestSuites": 1,
        "numTotalTests": 2,
        "openHandles": [],
        "snapshot": {"added": 0, "didUpdate": False, "failure": False, "filesAdded": 0, "total": 0},
        "startTime": 1766743400000,
        "success": False,
        "wasInterrupted": False,
        "testResults": [
            {
                "name": "/workspace/src/__tests__/cart.test.js",
                "status": "failed",
                "startTime": 1766743400010,
                "endTime": 1766743400140,
                "summary": "",
                "message": (
                    "  ● cart › removes item when quantity reaches zero\n\n"
                    "    expect(received).toBe(expected) // Object.is equality\n\n"
                    "    Expected: 0\n"
                    "    Received: 1\n\n"
                    "      at Object.<anonymous> (src/__tests__/cart.test.js:34:27)\n"
                ),
                "assertionResults": [
                    {
                        "ancestorTitles": ["cart"],
                        "failureMessages": [],
                        "fullName": "cart adds new item",
                        "location": None,
                        "status": "passed",
                        "title": "adds new item",
                        "duration": 5,
                    },
                    {
                        "ancestorTitles": ["cart"],
                        "failureMessages": [
                            "Error: expect(received).toBe(expected)\n\n"
                            "Expected: 0\n"
                            "Received: 1\n"
                            "    at Object.<anonymous> (src/__tests__/cart.test.js:34:27)"
                        ],
                        "fullName": "cart removes item when quantity reaches zero",
                        "location": None,
                        "status": "failed",
                        "title": "removes item when quantity reaches zero",
                        "duration": 9,
                    },
                ],
            }
        ],
    }

    setup_error_payload: dict[str, object] = {
        "numFailedTestSuites": 1,
        "numFailedTests": 0,
        "numPassedTestSuites": 0,
        "numPassedTests": 0,
        "numPendingTestSuites": 0,
        "numPendingTests": 0,
        "numRuntimeErrorTestSuites": 1,
        "numTodoTests": 0,
        "numTotalTestSuites": 1,
        "numTotalTests": 0,
        "openHandles": [],
        "snapshot": {"added": 0, "didUpdate": False, "failure": False, "filesAdded": 0, "total": 0},
        "startTime": 1766743430000,
        "success": False,
        "wasInterrupted": False,
        "testResults": [
            {
                "name": "/workspace/src/__tests__/auth.test.ts",
                "status": "failed",
                "startTime": 1766743430010,
                "endTime": 1766743430025,
                "summary": "",
                "message": (
                    "  ● Test suite failed to run\n\n"
                    "    Cannot find module './missing-config' from 'src/__tests__/auth.test.ts'\n"
                ),
                "assertionResults": [],
            }
        ],
    }

    pass_payload: dict[str, object] = {
        "numFailedTestSuites": 0,
        "numFailedTests": 0,
        "numPassedTestSuites": 1,
        "numPassedTests": 2,
        "numPendingTestSuites": 0,
        "numPendingTests": 0,
        "numRuntimeErrorTestSuites": 0,
        "numTodoTests": 0,
        "numTotalTestSuites": 1,
        "numTotalTests": 2,
        "openHandles": [],
        "snapshot": {"added": 0, "didUpdate": False, "failure": False, "filesAdded": 0, "total": 0},
        "startTime": 1766743460000,
        "success": True,
        "wasInterrupted": False,
        "testResults": [
            {
                "name": "/workspace/src/__tests__/cart.test.js",
                "status": "passed",
                "startTime": 1766743460010,
                "endTime": 1766743460090,
                "summary": "",
                "message": "",
                "assertionResults": [
                    {
                        "ancestorTitles": ["cart"],
                        "failureMessages": [],
                        "fullName": "cart adds new item",
                        "location": None,
                        "status": "passed",
                        "title": "adds new item",
                        "duration": 4,
                    },
                    {
                        "ancestorTitles": ["cart"],
                        "failureMessages": [],
                        "fullName": "cart computes subtotal",
                        "location": None,
                        "status": "passed",
                        "title": "computes subtotal",
                        "duration": 3,
                    },
                ],
            }
        ],
    }

    return [
        TestCase(
            case_id="jest_assertion_failure",
            family="jest",
            name="Jest JSON assertion failure",
            description="Jest JSON report with 1 passed and 1 failed assertion test.",
            command_hint=("jest", "--no-watch", "--json"),
            stdout=_json_dumps(fail_payload),
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("location", (r"cart\.test\.js",)),
                    SignalGroup("test_name", (r"removes item when quantity reaches zero",)),
                    SignalGroup("cause", (r"Expected:\s*0", r"Received:\s*1")),
                ),
            ),
            tags=("unit", "json"),
        ),
        TestCase(
            case_id="jest_unhandled_setup_error",
            family="jest",
            name="Jest JSON suite setup error",
            description="Jest JSON report where module resolution fails before any test executes (numFailedTests=0).",
            command_hint=("jest", "--no-watch", "--json"),
            stdout=_json_dumps(setup_error_payload),
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("location", (r"auth\.test\.ts",)),
                    SignalGroup("error_type", (r"Cannot find module", r"Test suite failed to run")),
                    SignalGroup("cause", (r"missing-config",)),
                ),
            ),
            tags=("unit", "json", "setup-error"),
        ),
        TestCase(
            case_id="jest_pass_control",
            family="jest",
            name="Jest JSON passing control",
            description="Jest JSON report with 2 passing tests.",
            command_hint=("jest", "--no-watch", "--json"),
            stdout=_json_dumps(pass_payload),
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass", "json"),
        ),
    ]


def _build_tsc_cases() -> list[TestCase]:
    tsc_errors = "\n".join(
        [
            "src/api/routes.ts(47,12): error TS2322: Type 'string | undefined' is not assignable to type 'string'.",
            "src/services/mailer.ts(103,5): error TS2345: Argument of type 'number' is not assignable to parameter of type 'Recipient'.",
            "src/models/user.ts(29,18): error TS2339: Property 'verifiedAt' does not exist on type 'UserRecord'.",
            "",
        ]
    )

    return [
        TestCase(
            case_id="tsc_multiple_type_errors",
            family="tsc",
            name="TypeScript multiple type errors",
            description="Three tsc --noEmit compiler diagnostics across API, service, and model files.",
            command_hint=("tsc", "--noEmit"),
            stdout=tsc_errors,
            stderr="",
            spec=_fail_spec(
                2,
                (
                    SignalGroup("routes_error", (r"src/api/routes\.ts\(47,12\).*TS2322", r"TS2322")),
                    SignalGroup("mailer_error", (r"src/services/mailer\.ts\(103,5\).*TS2345", r"TS2345")),
                    SignalGroup("user_error", (r"src/models/user\.ts\(29,18\).*TS2339", r"TS2339")),
                ),
            ),
            tags=("typecheck", "compile-error"),
        ),
        TestCase(
            case_id="tsc_config_error",
            family="tsc",
            name="TypeScript config option error",
            description="tsc fails immediately on an unknown compiler flag (error TS5023).",
            command_hint=("tsc", "--noEmit"),
            stdout="error TS5023: Unknown compiler option '--strictNullCheck'.\n",
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("error_code", (r"TS5023",)),
                    SignalGroup("cause", (r"Unknown compiler option", r"strictNullCheck")),
                ),
            ),
            tags=("typecheck", "config-error"),
        ),
        TestCase(
            case_id="tsc_pass_control",
            family="tsc",
            name="TypeScript passing control",
            description="Clean tsc --noEmit run with zero diagnostics.",
            command_hint=("tsc", "--noEmit"),
            stdout="",
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass"),
        ),
    ]


def _build_docker_cases() -> list[TestCase]:
    oom_lines = (
        _noise_lines(220, prefix="INFO", start_idx=100)
        + [
            "2026-12-26T09:15:10.102Z ERROR [worker] heap usage 1984MB / 2048MB limit",
            "2026-12-26T09:15:10.451Z FATAL [worker] fatal error: out of memory allocating 67108864 bytes",
            "2026-12-26T09:15:10.490Z ERROR [kernel] Out of memory: Killed process 418 (node) total-vm:2418920kB",
            "2026-12-26T09:15:10.512Z ERROR [container] container=app state=OOMKilled exit_code=137",
        ]
        + _noise_lines(220, prefix="INFO", start_idx=500)
    )
    pass_lines = [
        "2026-12-26T09:00:00.010Z INFO [init] Starting api server v2.4.1",
        "2026-12-26T09:00:00.420Z INFO [db] Connected to postgres pool (size=10)",
        "2026-12-26T09:00:00.515Z INFO [http] Listening on :8080",
    ] + _noise_lines(30, prefix="INFO", start_idx=10)

    return [
        TestCase(
            case_id="docker_oom_killed_logs",
            family="docker",
            name="docker logs OOMKilled crash",
            description="Container OOMKilled incident surrounded by 440 noisy INFO lines.",
            command_hint=("docker", "logs", "app"),
            stdout="\n".join(oom_lines) + "\n",
            stderr="",
            spec=_fail_spec(
                137,
                (
                    SignalGroup("reason", (r"OOMKilled", r"out of memory")),
                    SignalGroup("process", (r"Killed process 418", r"node")),
                    SignalGroup("exit_code", (r"exit_code=137",)),
                ),
            ),
            tags=("container", "oom"),
        ),
        TestCase(
            case_id="docker_pass_control",
            family="docker",
            name="docker logs healthy control",
            description="Healthy container startup and steady-state INFO logs.",
            command_hint=("docker", "logs", "app"),
            stdout="\n".join(pass_lines) + "\n",
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass"),
        ),
    ]


def _build_kubectl_cases() -> list[TestCase]:
    crash_lines = (
        _noise_lines(140, prefix="INFO", start_idx=200)
        + [
            "2026-12-26T09:30:12.011Z ERROR [orders-api] panic: runtime error: invalid memory address or nil pointer dereference",
            "goroutine 47 [running]:",
            "orders-api/internal/handler.CreateOrder(0xc0003a4100, 0x0)",
            "\t/workspace/internal/handler/orders.go:174 +0x9c",
            "2026-12-26T09:30:12.240Z WARN [kubelet] Back-off restarting failed container api in pod orders-api-7d9f8c6b5-k9x2m (CrashLoopBackOff)",
        ]
        + _noise_lines(120, prefix="INFO", start_idx=400)
    )
    pass_lines = [
        "2026-12-26T09:20:00.004Z INFO [orders-api] Starting pod orders-api-7d9f8c6b5-k9x2m",
        "2026-12-26T09:20:00.388Z INFO [orders-api] Readiness probe passed",
    ] + _noise_lines(25, prefix="INFO", start_idx=50)

    return [
        TestCase(
            case_id="kubectl_crashloop_nil_panic",
            family="kubectl",
            name="kubectl logs CrashLoopBackOff panic",
            description="Go nil pointer panic and CrashLoopBackOff event inside noisy pod logs.",
            command_hint=("kubectl", "logs", "pod/app"),
            stdout="\n".join(crash_lines) + "\n",
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("reason", (r"CrashLoopBackOff",)),
                    SignalGroup("error_type", (r"nil pointer dereference", r"panic:")),
                    SignalGroup("location", (r"internal/handler/orders\.go:174",)),
                ),
            ),
            tags=("kubernetes", "panic"),
        ),
        TestCase(
            case_id="kubectl_pass_control",
            family="kubectl",
            name="kubectl logs healthy control",
            description="Healthy pod startup and steady-state readiness logs.",
            command_hint=("kubectl", "logs", "pod/app"),
            stdout="\n".join(pass_lines) + "\n",
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass"),
        ),
    ]


def _build_log_cases() -> list[TestCase]:
    buried_lines = (
        _noise_lines(2600, prefix="INFO", start_idx=0)
        + [
            "2026-12-26T09:45:01.100Z ERROR [billing] job_id=reconcile-2026-12-26 failed at billing/reconciler.py:213",
            "2026-12-26T09:45:01.101Z ERROR [billing] ConnectionRefusedError: could not connect to payments-db:5432",
            "2026-12-26T09:45:01.102Z ERROR [billing] aborting reconciliation batch after 3 retries",
        ]
        + _noise_lines(2600, prefix="INFO", start_idx=2600)
    )

    stderr_only_stdout = "\n".join(
        [
            "Starting worker daemon...",
            "Loading configuration from /workspace/config.toml",
            "Processing batch 1/4...",
            "",
        ]
    )
    stderr_only_err = "\n".join(
        [
            "FATAL: unhandled rejection in worker pool (src/worker/pool.js:88)",
            "Error: read ECONNRESET while streaming job payload from broker:6379",
            "Process terminating with exit code 1",
            "",
        ]
    )

    pass_lines = (
        ["2026-12-26T08:00:00.001Z INFO [daemon] startup complete"]
        + _noise_lines(118, prefix="INFO", start_idx=0)
        + ["2026-12-26T08:02:00.000Z INFO [daemon] graceful shutdown complete"]
    )

    return [
        TestCase(
            case_id="log_buried_5k_error",
            family="log",
            name="5k+ line log with buried ERROR",
            description="5,203-line INFO log stream with a critical DB failure buried in the middle.",
            command_hint=("cat", "service.log"),
            stdout="\n".join(buried_lines) + "\n",
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("error_type", (r"ConnectionRefusedError",)),
                    SignalGroup("location", (r"billing/reconciler\.py:213",)),
                    SignalGroup("target", (r"payments-db:5432",)),
                    SignalGroup("job_id", (r"reconcile-2026-12-26",)),
                ),
            ),
            tags=("noisy-log", "buried-error", "5k-lines"),
        ),
        TestCase(
            case_id="log_stderr_only_crash",
            family="log",
            name="stderr-only crash with harmless stdout",
            description="Benign progress lines on stdout while fatal ECONNRESET crash goes only to stderr.",
            command_hint=("node", "worker.js"),
            stdout=stderr_only_stdout,
            stderr=stderr_only_err,
            spec=_fail_spec(
                1,
                (
                    SignalGroup("error_type", (r"FATAL: unhandled rejection", r"ECONNRESET")),
                    SignalGroup("location", (r"src/worker/pool\.js:88",)),
                    SignalGroup("target", (r"broker:6379",)),
                ),
            ),
            tags=("stderr-only", "crash"),
        ),
        TestCase(
            case_id="log_pass_control",
            family="log",
            name="healthy service log control",
            description="Clean 120-line service log with normal startup and graceful shutdown.",
            command_hint=("cat", "healthy.log"),
            stdout="\n".join(pass_lines) + "\n",
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass"),
        ),
    ]


def _build_git_cases() -> list[TestCase]:
    return [
        TestCase(
            case_id="git_status_fatal_error",
            family="git",
            name="git status fatal outside repository",
            description="git status exits 128 with fatal error exclusively on stderr.",
            command_hint=("git", "status"),
            stdout="",
            stderr="fatal: not a git repository (or any of the parent directories): .git\n",
            spec=_fail_spec(
                128,
                (
                    SignalGroup("severity", (r"fatal:",)),
                    SignalGroup("cause", (r"not a git repository",)),
                ),
            ),
            tags=("vcs", "stderr-only"),
        ),
        TestCase(
            case_id="git_diff_fatal_error",
            family="git",
            name="git diff ambiguous revision fatal",
            description="git diff exits 128 on unknown branch revision reported on stderr.",
            command_hint=("git", "diff", "feature/missing-branch"),
            stdout="",
            stderr=(
                "fatal: ambiguous argument 'feature/missing-branch': "
                "unknown revision or path not in the working tree.\n"
                "Use '--' to separate paths from revisions, like this:\n"
                "'git <command> [<revision>...] -- [<file>...]'\n"
            ),
            spec=_fail_spec(
                128,
                (
                    SignalGroup("severity", (r"fatal:", r"ambiguous argument")),
                    SignalGroup("target", (r"feature/missing-branch",)),
                    SignalGroup("cause", (r"unknown revision",)),
                ),
            ),
            tags=("vcs", "stderr-only"),
        ),
        TestCase(
            case_id="git_merge_conflict",
            family="git",
            name="git merge content conflict",
            description="git merge exits 1 with content conflict in src/billing.py.",
            command_hint=("git", "merge", "feature/pay"),
            stdout=(
                "Auto-merging src/billing.py\n"
                "CONFLICT (content): Merge conflict in src/billing.py\n"
                "Automatic merge failed; fix conflicts and then commit the result.\n"
            ),
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("severity", (r"CONFLICT",)),
                    SignalGroup("location", (r"src/billing\.py",)),
                    SignalGroup("cause", (r"Merge conflict", r"Automatic merge failed")),
                ),
            ),
            tags=("vcs", "conflict"),
        ),
        TestCase(
            case_id="git_status_clean_control",
            family="git",
            name="git status clean control",
            description="Clean git working tree tracking origin/main.",
            command_hint=("git", "status"),
            stdout=(
                "## main...origin/main\n"
                "On branch main\n"
                "Your branch is up to date with 'origin/main'.\n\n"
                "nothing to commit, working tree clean\n"
            ),
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass", "vcs"),
        ),
    ]


def _build_eslint_cases() -> list[TestCase]:
    json_fail = json.dumps(
        [
            {
                "filePath": "/workspace/src/api/client.ts",
                "messages": [
                    {
                        "ruleId": "@typescript-eslint/no-unused-vars",
                        "severity": 2,
                        "message": "'token' is defined but never used.",
                        "line": 14,
                        "column": 7,
                    },
                    {
                        "ruleId": "no-eval",
                        "severity": 2,
                        "message": "eval can be harmful.",
                        "line": 42,
                        "column": 3,
                    },
                ],
                "errorCount": 2,
                "warningCount": 0,
            }
        ],
        indent=2,
    ) + "\n"
    json_pass = json.dumps(
        [
            {
                "filePath": "/workspace/src/api/client.ts",
                "messages": [],
                "errorCount": 0,
                "warningCount": 0,
            }
        ],
        indent=2,
    ) + "\n"
    config_missing_stderr = (
        "Oops! Something went wrong! :(\n\n"
        "ESLint: 8.57.0\n\n"
        "ESLint couldn't find a configuration file.\n"
    )
    return [
        TestCase(
            case_id="eslint_json_errors",
            family="eslint",
            name="ESLint JSON rule errors",
            description="ESLint JSON report with two severity-2 rule violations in src/api/client.ts.",
            command_hint=("eslint", "."),
            stdout=json_fail,
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("location", (r"src/api/client\.ts",)),
                    SignalGroup("unused_rule", (r"no-unused-vars",)),
                    SignalGroup("eval_rule", (r"no-eval",)),
                ),
            ),
            tags=("lint", "json"),
        ),
        TestCase(
            case_id="eslint_config_missing_stderr",
            family="eslint",
            name="ESLint missing config crash (stderr)",
            description="ESLint exits 2 with a stderr crash message and empty stdout before JSON output.",
            command_hint=("eslint", "."),
            stdout="",
            stderr=config_missing_stderr,
            spec=_fail_spec(
                2,
                (
                    SignalGroup("error_type", (r"Something went wrong", r"configuration file")),
                    SignalGroup("cause", (r"couldn't find a configuration file", r"configuration file")),
                ),
            ),
            tags=("lint", "stderr-only", "config-error"),
        ),
        TestCase(
            case_id="eslint_pass_control",
            family="eslint",
            name="ESLint JSON passing control",
            description="Clean ESLint JSON report with zero errors and zero warnings.",
            command_hint=("eslint", "."),
            stdout=json_pass,
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass", "lint", "json"),
        ),
    ]


def _build_dotnet_cases() -> list[TestCase]:
    test_fail_stdout = "\n".join(
        [
            "  Determining projects to restore...",
            "  All projects are up-to-date for restore.",
            "  Ledger.Tests -> /workspace/bin/Debug/net8.0/Ledger.Tests.dll",
            "Test run for /workspace/bin/Debug/net8.0/Ledger.Tests.dll (.NETCoreApp,Version=v8.0)",
            "VSTest version 17.9.0",
            "",
            "Starting test execution, please wait...",
            "A total of 1 test files matched the specified pattern.",
            "  Failed Ledger.Tests.TransferTests.RejectsOverdraft [12 ms]",
            "  Error Message:",
            "   Assert.Throws() Failure",
            "  Stack Trace:",
            "     at Ledger.Tests.TransferTests.RejectsOverdraft() in /workspace/tests/TransferTests.cs:line 44",
            "",
            "Failed!  - Failed:     1, Passed:     4, Skipped:     0, Total:     5, Duration: 88 ms - Ledger.Tests.dll (net8.0)",
            "",
        ]
    )
    build_fail_stdout = "\n".join(
        [
            "  Determining projects to restore...",
            "/workspace/src/Ledger.cs(19,14): error CS0103: The name 'amountCents' does not exist in the current context [/workspace/Ledger.csproj]",
            "",
            "Build FAILED.",
            "    0 Warning(s)",
            "    1 Error(s)",
            "",
        ]
    )
    pass_stdout = "\n".join(
        [
            "  Determining projects to restore...",
            "  All projects are up-to-date for restore.",
            "Test run for /workspace/bin/Debug/net8.0/Ledger.Tests.dll",
            "",
            "Passed!  - Failed:     0, Passed:     6, Skipped:     0, Total:     6, Duration: 61 ms - Ledger.Tests.dll (net8.0)",
            "",
        ]
    )
    return [
        TestCase(
            case_id="dotnet_test_failure",
            family="dotnet",
            name="dotnet test assertion failure",
            description="VSTest unit test failure with method name, Assert.Throws message, and file:line.",
            command_hint=("dotnet", "test"),
            stdout=test_fail_stdout,
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("test_name", (r"RejectsOverdraft",)),
                    SignalGroup("location", (r"TransferTests\.cs:line 44", r"TransferTests\.cs")),
                    SignalGroup("cause", (r"Assert\.Throws",)),
                ),
            ),
            tags=("unit", "dotnet"),
        ),
        TestCase(
            case_id="dotnet_build_error",
            family="dotnet",
            name="dotnet build compile error CS0103",
            description="MSBuild C# compiler error halting dotnet test.",
            command_hint=("dotnet", "test"),
            stdout=build_fail_stdout,
            stderr="",
            spec=_fail_spec(
                1,
                (
                    SignalGroup("error_code", (r"CS0103",)),
                    SignalGroup("location", (r"src/Ledger\.cs\(19,14\)", r"Ledger\.cs")),
                    SignalGroup("cause", (r"amountCents",)),
                ),
            ),
            tags=("compile-error", "dotnet"),
        ),
        TestCase(
            case_id="dotnet_pass_control",
            family="dotnet",
            name="dotnet test passing control",
            description="All 6 .NET unit tests pass cleanly.",
            command_hint=("dotnet", "test"),
            stdout=pass_stdout,
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass", "dotnet"),
        ),
    ]


def _build_ctest_cases() -> list[TestCase]:
    fail_stdout = "\n".join(
        [
            "Test project /workspace/build",
            "    Start 1: parser_test",
            "1/3 Test #1: parser_test ......................   Passed    0.02 sec",
            "    Start 2: auth_token_test",
            "2/3 Test #2: auth_token_test ..................***Failed    0.11 sec",
            "    Start 3: cache_evict_test",
            "3/3 Test #3: cache_evict_test .................   Passed    0.03 sec",
            "",
            "67% tests passed, 1 tests failed out of 3",
            "",
            "Total Test time (real) =   0.16 sec",
            "",
            "The following tests FAILED:",
            "\t  2 - auth_token_test (Failed)",
            "Errors while running CTest",
            "",
        ]
    )
    pass_stdout = "\n".join(
        [
            "Test project /workspace/build",
            "    Start 1: parser_test",
            "1/3 Test #1: parser_test ......................   Passed    0.02 sec",
            "    Start 2: auth_token_test",
            "2/3 Test #2: auth_token_test ..................   Passed    0.05 sec",
            "    Start 3: cache_evict_test",
            "3/3 Test #3: cache_evict_test .................   Passed    0.03 sec",
            "",
            "100% tests passed, 0 tests failed out of 3",
            "",
            "Total Test time (real) =   0.10 sec",
            "",
        ]
    )
    return [
        TestCase(
            case_id="ctest_test_failure",
            family="ctest",
            name="CTest failing test case",
            description="CTest exits 8 with 1 failing test (auth_token_test) out of 3.",
            command_hint=("ctest",),
            stdout=fail_stdout,
            stderr="",
            spec=_fail_spec(
                8,
                (
                    SignalGroup("test_name", (r"auth_token_test",)),
                    SignalGroup("outcome", (r"Failed", r"Errors while running CTest")),
                ),
            ),
            tags=("unit", "ctest"),
        ),
        TestCase(
            case_id="ctest_pass_control",
            family="ctest",
            name="CTest passing control",
            description="All 3 CTest checks pass cleanly.",
            command_hint=("ctest",),
            stdout=pass_stdout,
            stderr="",
            spec=_pass_spec(),
            tags=("control", "pass", "ctest"),
        ),
    ]


def _all_cases() -> list[TestCase]:
    return [
        *_build_pytest_cases(),
        *_build_playwright_cases(),
        *_build_cargo_cases(),
        *_build_vitest_cases(),
        *_build_jest_cases(),
        *_build_tsc_cases(),
        *_build_eslint_cases(),
        *_build_dotnet_cases(),
        *_build_ctest_cases(),
        *_build_docker_cases(),
        *_build_kubectl_cases(),
        *_build_log_cases(),
        *_build_git_cases(),
    ]


def list_families() -> list[str]:
    """Return the ordered list of supported tool families."""
    return list(FAMILIES)


def get_corpus(families: Iterable[str] | None = None) -> list[TestCase]:
    """Return golden test cases, optionally filtered to specific tool families."""
    cases = _all_cases()
    if families is None:
        return cases
    wanted = {fam.strip().lower() for fam in families if fam.strip()}
    unknown = sorted(wanted - set(FAMILIES))
    if unknown:
        raise ValueError(
            f"Unknown families: {', '.join(unknown)}. Valid families: {', '.join(FAMILIES)}"
        )
    return [case for case in cases if case.family in wanted]


def get_repro_cases() -> list[TestCase]:
    """Return known-regression reproducer cases (including rtk#5607)."""
    return [case for case in _all_cases() if "repro" in case.tags]


__all__ = [
    "FAMILIES",
    "list_families",
    "get_corpus",
    "get_repro_cases",
]
