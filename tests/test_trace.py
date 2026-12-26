"""Tests for offline transcript bloat & cache-break profiling (trace.py)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

from comp_guard.trace import (
    analyze_trace,
    detect_trace_format,
    diff_traces,
    render_trace_audit,
    render_trace_diff,
)


def _write_jsonl(path: pathlib.Path, records: list[dict | str]) -> pathlib.Path:
    lines = [r if isinstance(r, str) else json.dumps(r) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestTraceProfiler(unittest.TestCase):
    def test_claude_code_dedupe_tool_pairing_and_cache_break(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "claude_session.jsonl"
            _write_jsonl(
                p,
                [
                    # Turn 1 split across 2 streaming lines with same message.id
                    {
                        "type": "assistant",
                        "message": {
                            "id": "msg_1",
                            "content": [{"type": "thinking", "thinking": "hmm"}],
                            "usage": {
                                "input_tokens": 500,
                                "output_tokens": 10,
                                "cache_creation_input_tokens": 10000,
                                "cache_read_input_tokens": 0,
                            },
                        },
                    },
                    {
                        "type": "assistant",
                        "message": {
                            "id": "msg_1",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "toolu_1",
                                    "name": "Bash",
                                    "input": {"command": "pytest -q"},
                                }
                            ],
                            "usage": {
                                "input_tokens": 500,
                                "output_tokens": 120,
                                "cache_creation_input_tokens": 10000,
                                "cache_read_input_tokens": 0,
                            },
                        },
                    },
                    {
                        "type": "user",
                        "message": {
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "toolu_1",
                                    "content": "A" * 4000,
                                }
                            ]
                        },
                    },
                    # Turn 2: healthy cache read
                    {
                        "type": "assistant",
                        "message": {
                            "id": "msg_2",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "toolu_2",
                                    "name": "Read",
                                    "input": {"file_path": "app.py"},
                                }
                            ],
                            "usage": {
                                "input_tokens": 100,
                                "output_tokens": 80,
                                "cache_creation_input_tokens": 1000,
                                "cache_read_input_tokens": 10000,
                            },
                        },
                    },
                    {
                        "type": "user",
                        "message": {
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "toolu_2",
                                    "content": "B" * 400,
                                }
                            ]
                        },
                    },
                    # Turn 3: cache break (10,000 -> 1,000) after Read
                    {
                        "type": "assistant",
                        "message": {
                            "id": "msg_3",
                            "content": [{"type": "text", "text": "done"}],
                            "usage": {
                                "input_tokens": 200,
                                "output_tokens": 50,
                                "cache_creation_input_tokens": 11500,
                                "cache_read_input_tokens": 1000,
                            },
                        },
                    },
                    "{not valid json",
                ],
            )
            summary = analyze_trace(p, prefer_tiktoken=False)
            self.assertEqual(summary.format_detected, "claude-code")
            self.assertEqual(summary.turns, 3)
            self.assertEqual(summary.deduped_records, 1)
            self.assertEqual(summary.malformed_lines, 1)
            self.assertEqual(summary.fresh_input_tokens, 800)
            self.assertEqual(summary.cache_read_tokens, 11000)
            self.assertEqual(summary.cache_write_tokens, 22500)
            self.assertEqual(summary.output_tokens, 250)
            self.assertEqual(summary.first_turn_prompt_tokens, 10500.0)
            self.assertEqual(summary.by_tool["Bash"].total_tokens, 1000)
            self.assertEqual(summary.by_tool["Read"].total_tokens, 100)
            self.assertEqual(summary.cache_breaks, 1)
            self.assertEqual(summary.break_events[0].trigger_tool, "Read")
            self.assertEqual(summary.break_events[0].drop_tokens, 9000)
            self.assertEqual(summary.top_offenders[0].preview, "pytest -q")
            # Raw payload content must never leak into offender preview
            self.assertNotIn("A" * 50, render_trace_audit(summary))

    def test_codex_subset_cache_and_cumulative_dedupe(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "rollout-1.jsonl"
            _write_jsonl(
                p,
                [
                    {
                        "type": "response_item",
                        "payload": {
                            "type": "function_call",
                            "call_id": "c1",
                            "name": "shell",
                            "arguments": json.dumps({"cmd": "ls -la"}),
                        },
                    },
                    {
                        "type": "response_item",
                        "payload": {
                            "type": "function_call_output",
                            "call_id": "c1",
                            "output": "x" * 800,
                        },
                    },
                    {
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "last_token_usage": {
                                    "input_tokens": 20000,
                                    "cached_input_tokens": 16000,
                                    "output_tokens": 300,
                                },
                                "total_token_usage": {
                                    "input_tokens": 20000,
                                    "cached_input_tokens": 16000,
                                    "output_tokens": 300,
                                },
                            },
                        },
                    },
                    # Duplicate cumulative snapshot must be skipped
                    {
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "last_token_usage": {
                                    "input_tokens": 20000,
                                    "cached_input_tokens": 16000,
                                    "output_tokens": 300,
                                },
                                "total_token_usage": {
                                    "input_tokens": 20000,
                                    "cached_input_tokens": 16000,
                                    "output_tokens": 300,
                                },
                            },
                        },
                    },
                    {
                        "type": "turn.completed",
                        "usage": {
                            "input_tokens": 10000,
                            "cached_input_tokens": 2000,
                            "output_tokens": 100,
                        },
                    },
                ],
            )
            summary = analyze_trace(p, prefer_tiktoken=False)
            self.assertEqual(summary.format_detected, "codex")
            self.assertEqual(summary.turns, 2)
            self.assertEqual(summary.deduped_records, 1)
            # fresh = (20000-16000) + (10000-2000) = 12000
            self.assertEqual(summary.fresh_input_tokens, 12000)
            self.assertEqual(summary.cache_read_tokens, 18000)
            self.assertEqual(summary.output_tokens, 400)
            self.assertEqual(summary.by_tool["shell"].total_tokens, 200)
            # 16000 -> 2000 is a sharp cache break
            self.assertEqual(summary.cache_breaks, 1)
            self.assertEqual(summary.break_events[0].drop_tokens, 14000)

    def test_diff_detects_bloat_new_tool_overhead_and_gates(self):
        with tempfile.TemporaryDirectory() as td:
            before_p = pathlib.Path(td) / "before.jsonl"
            after_p = pathlib.Path(td) / "after.jsonl"
            _write_jsonl(
                before_p,
                [
                    {"tool": "Bash", "output": "x" * 1600},
                    {
                        "usage": {
                            "input_tokens": 5000,
                            "cached_input_tokens": 0,
                            "output_tokens": 200,
                        }
                    },
                    {
                        "usage": {
                            "input_tokens": 6000,
                            "cached_input_tokens": 5000,
                            "output_tokens": 200,
                        }
                    },
                ],
            )
            _write_jsonl(
                after_p,
                [
                    {"tool": "Bash", "output": "x" * 8000},
                    {"tool": "mcp_search", "output": "y" * 2000},
                    {
                        "usage": {
                            "input_tokens": 12000,
                            "cached_input_tokens": 0,
                            "output_tokens": 400,
                        }
                    },
                    {
                        "usage": {
                            "input_tokens": 14000,
                            "cached_input_tokens": 10000,
                            "output_tokens": 400,
                        }
                    },
                    {
                        "usage": {
                            "input_tokens": 15000,
                            "cached_input_tokens": 1000,
                            "output_tokens": 400,
                        }
                    },
                ],
            )
            b = analyze_trace(before_p, prefer_tiktoken=False)
            a = analyze_trace(after_p, prefer_tiktoken=False)
            self.assertEqual(detect_trace_format([{"usage": {"input_tokens": 1}}]), "generic")

            diff = diff_traces(
                b,
                a,
                max_cost_ratio=1.2,
                max_tool_bloat_ratio=2.0,
                max_cache_breaks=0,
            )
            self.assertTrue(diff["has_regression"])
            self.assertEqual(len(diff["gate_failures"]), 3)
            self.assertEqual(diff["tool_deltas"][0]["tool"], "Bash")
            self.assertEqual(diff["tool_deltas"][0]["avg_ratio"], 5.0)
            rendered = render_trace_diff(diff, markdown=True)
            self.assertIn("5.00x", rendered)
            self.assertIn("NEW", rendered)
            self.assertIn("First-turn prompt overhead jumped", rendered)

            # Passing gate when thresholds are relaxed
            ok_diff = diff_traces(b, a, max_cost_ratio=10.0, max_tool_bloat_ratio=10.0, max_cache_breaks=5)
            self.assertFalse(ok_diff["has_regression"])

    def test_cli_trace_audit_and_diff_e2e_and_directory(self):
        with tempfile.TemporaryDirectory() as td:
            d_before = pathlib.Path(td) / "before_dir"
            d_after = pathlib.Path(td) / "after_dir"
            d_before.mkdir()
            d_after.mkdir()
            _write_jsonl(
                d_before / "s1.jsonl",
                [{"tool": "Bash", "output": "ok" * 200}, {"input_tokens": 1000, "output_tokens": 100}],
            )
            _write_jsonl(
                d_after / "s1.jsonl",
                [{"tool": "Bash", "output": "ok" * 1200}, {"input_tokens": 3000, "output_tokens": 200}],
            )
            out_json = pathlib.Path(td) / "diff.json"
            out_md = pathlib.Path(td) / "diff.md"

            env = dict(PYTHONPATH=str(pathlib.Path(__file__).resolve().parents[1] / "src"))
            r1 = subprocess.run(
                [sys.executable, "-m", "comp_guard", "trace-audit", str(d_before), "--no-tiktoken"],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertIn("comp-guard trace-audit", r1.stdout)

            r2 = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "comp_guard",
                    "trace-diff",
                    str(d_before),
                    str(d_after),
                    "--no-tiktoken",
                    "--max-tool-bloat-ratio",
                    "2.0",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(r2.returncode, 1, r2.stderr)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            self.assertIn("6.00x", out_md.read_text(encoding="utf-8"))
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(data["has_regression"])

            r3 = subprocess.run(
                [sys.executable, "-m", "comp_guard", "trace-audit", str(pathlib.Path(td) / "missing.jsonl")],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(r3.returncode, 2)


if __name__ == "__main__":
    unittest.main()
