"""Unit tests for built-in, custom, and isolated rtk adapters."""
from __future__ import annotations

import ast
import json
import os
import pathlib
import shlex
import sys
import tempfile
import unittest
from unittest import mock

from comp_guard.adapters import (
    BUILTIN_ADAPTERS,
    CommandAdapter,
    HeadTailAdapter,
    HybridGrepTailAdapter,
    RawAdapter,
    RtkAdapter,
    RtkErrAdapter,
    RtkLogAdapter,
    Tail200Adapter,
    get_adapter,
    list_builtin_adapters,
    parse_custom_cmd_spec,
    resolve_adapters,
)
from comp_guard.corpus import get_corpus, get_repro_cases
from comp_guard.models import SignalGroup, SignalSpec, TestCase


def _make_case(
    case_id: str = "t_case",
    family: str = "log",
    stdout: str = "INFO start\nERROR boom at app.py:42\n",
    stderr: str = "",
    exit_code: int = 1,
    command_hint: tuple[str, ...] = ("fake-cmd",),
) -> TestCase:
    return TestCase(
        case_id=case_id,
        family=family,
        name=case_id,
        description="synthetic test case",
        command_hint=command_hint,
        stdout=stdout,
        stderr=stderr,
        spec=SignalSpec(
            expected_exit_code=exit_code,
            signal_groups=(SignalGroup("error", (r"boom",)),) if exit_code != 0 else (),
            false_green_patterns=(r"PASS\s*\(0\)\s*FAIL\s*\(0\)",),
        ),
    )


class TestAdapterSafetyStatic(unittest.TestCase):
    def test_no_shell_true_in_adapters_ast(self) -> None:
        adapters_path = (
            pathlib.Path(__file__).resolve().parent.parent
            / "src"
            / "comp_guard"
            / "adapters.py"
        )
        tree = ast.parse(adapters_path.read_text(encoding="utf-8"), filename=str(adapters_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant):
                        self.assertIsNot(
                            kw.value.value,
                            True,
                            f"Forbidden shell=True at line {node.lineno}",
                        )


class TestBuiltinAdapters(unittest.TestCase):
    def test_list_and_get_builtin_adapters(self) -> None:
        self.assertEqual(list_builtin_adapters(), list(BUILTIN_ADAPTERS))
        for name in BUILTIN_ADAPTERS:
            adapter = get_adapter(name)
            self.assertEqual(adapter.name, name)
        with self.assertRaises(ValueError):
            get_adapter("does-not-exist")

    def test_raw_adapter_passthrough(self) -> None:
        case = _make_case(stdout="out\n", stderr="err\n", exit_code=2)
        res = RawAdapter().run(case)
        self.assertEqual(res.stdout, "out\n")
        self.assertEqual(res.stderr, "err\n")
        self.assertEqual(res.exit_code, 2)
        self.assertFalse(res.skipped)
        self.assertFalse(res.timed_out)

    def test_head_tail_and_tail_200_compress_long_output(self) -> None:
        lines = [f"INFO line {i}" for i in range(600)]
        lines[0] = "HEADER start"
        lines[-1] = "FOOTER end"
        case = _make_case(stdout="\n".join(lines) + "\n", exit_code=1)

        ht = HeadTailAdapter(head_lines=10, tail_lines=10).run(case)
        self.assertIn("HEADER start", ht.stdout)
        self.assertIn("FOOTER end", ht.stdout)
        self.assertIn("omitted", ht.stdout)
        self.assertEqual(ht.exit_code, 1)

        t200 = Tail200Adapter(tail_lines=20).run(case)
        self.assertNotIn("HEADER start", t200.stdout)
        self.assertIn("FOOTER end", t200.stdout)
        self.assertEqual(t200.exit_code, 1)

    def test_hybrid_grep_tail_handles_buried_text_and_json_errors(self) -> None:
        lines = [f"INFO noise {i}" for i in range(1000)]
        lines[500] = "ERROR: database connection refused at db.py:88"
        text_case = _make_case(stdout="\n".join(lines) + "\n", exit_code=1)
        res = HybridGrepTailAdapter().run(text_case)
        self.assertIn("database connection refused", res.stdout)
        self.assertEqual(res.exit_code, 1)
        self.assertLess(len(res.stdout), len(text_case.stdout))

        # Playwright #5607 top-level errors JSON extraction.
        repro = next(c for c in get_repro_cases() if "rtk#5607" in c.tags)
        pw_res = HybridGrepTailAdapter().run(repro)
        self.assertEqual(pw_res.exit_code, 1)
        self.assertIn("error", pw_res.stdout.lower())
        self.assertNotIn("PASS (0) FAIL (0)", pw_res.stdout)

        # Vitest JSON failure extraction.
        vitest_fail = next(
            c for c in get_corpus(families=["vitest"]) if c.spec.is_failure
        )
        vt_res = HybridGrepTailAdapter().run(vitest_fail)
        self.assertEqual(vt_res.exit_code, vitest_fail.spec.expected_exit_code)
        self.assertIn("FAIL", vt_res.stdout.upper())

        # Jest JSON failure extraction.
        jest_fail = next(
            c for c in get_corpus(families=["jest"]) if c.spec.is_failure
        )
        jt_res = HybridGrepTailAdapter().run(jest_fail)
        self.assertEqual(jt_res.exit_code, jest_fail.spec.expected_exit_code)
        self.assertTrue(jt_res.stdout.strip())


class TestCustomCommandAdapter(unittest.TestCase):
    def test_parse_and_resolve_validation(self) -> None:
        adapter = parse_custom_cmd_spec(f"echo={shlex.quote(sys.executable)} -c 'print(1)'")
        self.assertEqual(adapter.name, "echo")
        with self.assertRaises(ValueError):
            parse_custom_cmd_spec("missing_equals")
        with self.assertRaises(ValueError):
            parse_custom_cmd_spec("=cmd")
        with self.assertRaises(ValueError):
            parse_custom_cmd_spec("name=")
        with self.assertRaises(ValueError):
            resolve_adapters(["raw"], custom_cmds=[f"raw={shlex.quote(sys.executable)} -V"])
        resolved = resolve_adapters(["raw", "raw"], custom_cmds=[f"my={shlex.quote(sys.executable)} -V"])
        self.assertEqual([a.name for a in resolved], ["raw", "my"])

    def test_stdin_mode_and_env_vars(self) -> None:
        script = (
            "import os, sys; data = sys.stdin.read(); "
            "print(data.strip()); "
            "print('CTX=' + os.environ['COMP_GUARD_FAMILY'] + ':' + os.environ['COMP_GUARD_CASE_ID'] + ':' + os.environ['COMP_GUARD_EXIT_CODE']); "
            "sys.exit(int(os.environ['COMP_GUARD_EXIT_CODE']))"
        )
        cmd = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"
        case = _make_case(case_id="stdin_1", family="pytest", stdout="ERROR boom\n", exit_code=3)
        res = CommandAdapter("custom_stdin", cmd).run(case)
        self.assertFalse(res.skipped)
        self.assertEqual(res.exit_code, 3)
        self.assertIn("ERROR boom", res.stdout)
        self.assertIn("CTX=pytest:stdin_1:3", res.stdout)

    def test_input_file_mode_and_temp_cleanup(self) -> None:
        script = (
            "import os, pathlib, sys; p = pathlib.Path(sys.argv[1]); "
            "print('PATH=' + str(p)); "
            "print('STD=' + os.environ['COMP_GUARD_STDOUT_FILE']); "
            "print('DATA=' + p.read_text(encoding='utf-8').strip()); "
            "sys.exit(1)"
        )
        cmd = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)} {{input_file}}"
        case = _make_case(stdout="hello from file\n", exit_code=1)
        res = CommandAdapter("custom_file", cmd).run(case)
        self.assertEqual(res.exit_code, 1)
        self.assertIn("DATA=hello from file", res.stdout)
        path_line = next(line for line in res.stdout.splitlines() if line.startswith("PATH="))
        input_path = pathlib.Path(path_line.split("=", 1)[1])
        self.assertFalse(input_path.exists(), f"Temp input file leaked: {input_path}")
        self.assertFalse(input_path.parent.exists(), f"Temp dir leaked: {input_path.parent}")

    def test_timeout_enforcement(self) -> None:
        cmd = f"{shlex.quote(sys.executable)} -c 'import time; time.sleep(5)'"
        res = CommandAdapter("sleeper", cmd).run(_make_case(), timeout_sec=0.2)
        self.assertTrue(res.timed_out)
        self.assertIsNone(res.exit_code)
        self.assertTrue(res.error)

    def test_graceful_skip_missing_executable(self) -> None:
        adapter = CommandAdapter("missing", "definitely_nonexistent_comp_guard_bin_12345 --flag")
        ok, reason = adapter.is_available()
        self.assertFalse(ok)
        self.assertIn("not found", reason.lower())
        res = adapter.run(_make_case())
        self.assertTrue(res.skipped)
        self.assertIsNone(res.exit_code)

        rtk_missing = RtkAdapter(binary_path="/nonexistent/path/to/rtk-missing")
        self.assertFalse(rtk_missing.is_available()[0])
        self.assertTrue(rtk_missing.run(_make_case()).skipped)

    def test_shell_injection_characters_not_interpreted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            marker = pathlib.Path(tmp) / "pwned"
            case = _make_case(stdout=f"ok; touch {marker}\n$(touch {marker})\n", exit_code=1)
            cmd = f"{shlex.quote(sys.executable)} -c 'import sys; print(sys.stdin.read())'"
            res = CommandAdapter("safe_echo", cmd).run(case)
            self.assertEqual(res.exit_code, 0)
            self.assertFalse(marker.exists(), "Shell metacharacters were executed!")


class TestRtkRoutingAndIsolation(unittest.TestCase):
    def test_route_args_all_families(self) -> None:
        expected = [
            ("pytest", ("pytest",), ("pytest",)),
            ("playwright", ("playwright", "test"), ("playwright", "test")),
            ("cargo", ("cargo", "test"), ("cargo", "test")),
            ("vitest", ("vitest", "run"), ("vitest", "run")),
            ("jest", ("jest",), ("jest",)),
            ("tsc", ("tsc",), ("tsc",)),
            ("eslint", ("eslint", "."), ("lint", ".")),
            ("dotnet", ("dotnet", "test"), ("dotnet", "test")),
            ("ctest", ("ctest",), ("ctest",)),
            ("docker", ("docker", "logs", "app"), ("docker", "logs", "app")),
            ("kubectl", ("kubectl", "logs", "pod/app"), ("kubectl", "logs", "pod/app")),
            ("git", ("git", "status"), ("git", "status")),
            ("git", ("git", "diff"), ("git", "diff")),
            ("log", ("fake-cmd",), ("err", "fake-cmd")),
        ]
        for family, hint, want in expected:
            case = _make_case(family=family, command_hint=hint)
            self.assertEqual(RtkAdapter._route_args(case), want)

    def test_fake_rtk_receives_isolated_env_and_cleans_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_rtk = pathlib.Path(tmp) / "fake_rtk"
            fake_rtk.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, pathlib, sys\n"
                "cwd = pathlib.Path.cwd()\n"
                "info = {\n"
                "    'argv': sys.argv[1:],\n"
                "    'cwd': str(cwd),\n"
                "    'telemetry': os.environ.get('RTK_TELEMETRY_DISABLED'),\n"
                "    'home': os.environ.get('HOME'),\n"
                "    'xdg_data': os.environ.get('XDG_DATA_HOME'),\n"
                "    'xdg_cfg': os.environ.get('XDG_CONFIG_HOME'),\n"
                "    'has_npx_stub': (cwd / 'bin' / 'npx').is_file(),\n"
                "    'has_node_bin_stub': (cwd / 'node_modules' / '.bin' / 'playwright').is_file(),\n"
                "}\n"
                "print(json.dumps(info))\n",
                encoding="utf-8",
            )
            fake_rtk.chmod(0o755)

            case = _make_case(family="playwright", stdout="{}", exit_code=1)
            res = RtkAdapter(binary_path=str(fake_rtk)).run(case)
            self.assertFalse(res.skipped)
            self.assertEqual(res.exit_code, 0)
            info = json.loads(res.stdout)
            self.assertEqual(info["argv"], ["playwright", "test"])
            self.assertEqual(info["telemetry"], "1")
            self.assertTrue(info["has_npx_stub"])
            self.assertTrue(info["has_node_bin_stub"])
            self.assertNotEqual(info["home"], os.environ.get("HOME"))
            self.assertFalse(
                pathlib.Path(info["cwd"]).exists(),
                f"Isolated temp dir leaked: {info['cwd']}",
            )

            log_res = RtkLogAdapter(binary_path=str(fake_rtk)).run(case)
            log_info = json.loads(log_res.stdout)
            self.assertEqual(log_info["argv"][0], "log")
            self.assertFalse(pathlib.Path(log_info["argv"][1]).exists())

            err_res = RtkErrAdapter(binary_path=str(fake_rtk)).run(case)
            err_info = json.loads(err_res.stdout)
            self.assertEqual(err_info["argv"], ["err", "fake-cmd"])
            self.assertFalse(pathlib.Path(err_info["cwd"]).exists())

    def test_rtk_skip_when_which_returns_none(self) -> None:
        with mock.patch("comp_guard.adapters.shutil.which", return_value=None):
            adapter = RtkAdapter()
            ok, _ = adapter.is_available()
            self.assertFalse(ok)
            self.assertTrue(adapter.run(_make_case()).skipped)


if __name__ == "__main__":
    unittest.main()
