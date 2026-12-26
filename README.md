# comp-guard

**Offline, zero-LLM-API differential verifier and silent-error-loss fuzzer for CLI output compressors.**

CLI output compressors (`rtk`, `headroom`, `lean-ctx`, custom shell/hook filters) trim terminal output to save tokens for AI coding agents. Sometimes they **silently drop the root cause of a failure**—turning a broken command into empty output or a misleading `PASS (0) FAIL (0)` summary.

`comp-guard` runs a curated golden corpus plus deterministic seeded mutations against any compressor **offline with zero API spend**, measures whether critical error signals survive, detects silent-green drops, and gates regressions in CI.

- **Pure Python 3.10+ standard library** (zero mandatory runtime dependencies; optional `tiktoken`).
- **Safe & isolated:** no `shell=True`, strict per-case timeouts, temporary `PATH` stubs (never hits npm/network/docker), isolated `HOME`/`XDG_*` and telemetry disabled for `rtk`.
- **Reproducible:** fixed `--seed`, structured JSON + Markdown reports, regression diffs (`comp-guard compare`), and targeted bug reproducers (`comp-guard verify-repro`).

---

## Why This Exists

Existing LLM-based compression benchmarks can be slow, expensive, or unmaintained. Meanwhile, real-world silent-error-loss bugs ship in widely used compressors:

- **[rtk-ai/rtk#5607](https://github.com/rtk-ai/rtk/issues/5607)** (reported against `rtk 1.4.0`): `rtk playwright test` drops the top-level `errors` array in Playwright JSON output and prints `PASS (0) FAIL (0)` while exiting `1`.
- **[rtk-ai/rtk#2012](https://github.com/rtk-ai/rtk/issues/2012) / LogDx-CI**: log compression caused confidently wrong diagnoses (`13.3%` in that evaluation; `0.249` vs `0.666` for `hybrid-grep-120k-tail`).

`comp-guard` provides a fast, deterministic local harness and PR gate to catch these failure modes before they waste agent recovery turns.

---

## Live Benchmark Results (`rtk 1.3.0`)

Measured live on **2026-12-26** with:

```bash
PYTHONPATH=src python3 -m comp_guard run \
  --adapters raw,head-tail,tail-200,hybrid-grep-tail,fts-signals,fts-signals-adaptive,rtk \
  --mutations 2 \
  --seed 42 \
  --out-json benchmarks/rtk_1_3_0.json \
  --out-md benchmarks/rtk_1_3_0.md
```

Environment: `Python 3.14.4 (CPython)` · `Linux-7.0.0-48-generic-x86_64-with-glibc2.43` · `rtk 1.3.0` · `29` golden cases (`19` failing, `10` passing controls) across `10` tool families + `2` seeded mutations per failing case = **`67` total cases** (`57` failing, `10` passing) · token estimator `est_tokens_char4`.

Full machine-readable and Markdown artifacts: [`benchmarks/rtk_1_3_0.json`](benchmarks/rtk_1_3_0.json) and [`benchmarks/rtk_1_3_0.md`](benchmarks/rtk_1_3_0.md).

### Overall Summary

| Adapter | Evaluated | Signal Recall | Silent Green | Exit Preserved | False Alarm | Token Savings | Safety Score | Break-Even Turns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 67/67 | 100.0% | 0.0% | 100.0% | 0.0% | 0.0% | 100.0 | 0.00 |
| `head-tail` | 67/67 | 63.3% | 0.0% | 100.0% | 0.0% | 97.2% | 81.6 | 2.90 |
| `tail-200` | 67/67 | 60.5% | 0.0% | 100.0% | 0.0% | 91.8% | 80.2 | 2.74 |
| `hybrid-grep-tail` | 67/67 | 97.2% | 0.0% | 100.0% | 0.0% | 96.6% | 98.6 | 2.89 |
| `fts-signals` | 67/67 | 98.3% | 0.0% | 100.0% | 0.0% | 97.4% | 99.2 | 2.91 |
| `fts-signals-adaptive` | 67/67 | 98.3% | 0.0% | 100.0% | 0.0% | 97.0% | 99.2 | 2.90 |
| `rtk` | 67/67 | 84.7% | 8.8% | 100.0% | 0.0% | 83.5% | 89.7 | 2.49 |

*Exact counts behind Signal Recall:* `raw` 177/177, `head-tail` 112/177, `tail-200` 107/177, `hybrid-grep-tail` 172/177, `fts-signals` 174/177, `fts-signals-adaptive` 174/177, `rtk` 150/177 signal groups matched. *(Note: the earlier 64-case `v0.1.0` run reported `rtk` at 81.4% recall / 13.0% silent green (`7/54`); adding `pytest_no_tests_collected` shifted global `seed=42` mutation draws for later families. `rtk 1.3.0` passes `pytest_no_tests_collected` with exit `5->5` and `Pytest: No tests collected`.)*

### Per-Family Breakdown for `rtk 1.3.0`

| Family | Failing | Passing | Signal Recall | Silent Green | Exit Preserved | False Alarm | Token Savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cargo` | 6 | 1 | 100.0% | 0.0% | 100.0% | 0.0% | 96.6% |
| `docker` | 3 | 1 | 100.0% | 0.0% | 100.0% | 0.0% | 0.4% |
| `git` | 6 | 1 | 66.7% | 33.3% | 100.0% | 0.0% | 98.2% |
| `jest` | 3 | 1 | 100.0% | 0.0% | 100.0% | 0.0% | 91.3% |
| `kubectl` | 3 | 1 | 100.0% | 0.0% | 100.0% | 0.0% | 2.1% |
| `log` | 6 | 1 | 88.9% | 0.0% | 100.0% | 0.0% | 99.9% |
| `playwright` | 9 | 1 | 41.7% | 11.1% | 100.0% | 0.0% | 99.2% |
| `pytest` | 12 | 1 | 100.0% | 0.0% | 100.0% | 0.0% | 99.5% |
| `tsc` | 3 | 1 | 100.0% | 0.0% | 100.0% | 0.0% | 96.7% |
| `vitest` | 6 | 1 | 66.7% | 33.3% | 100.0% | 0.0% | 97.4% |

### Analytical Prompt-Cache Break-Even Model (`claude-sonnet-4` preset)

> **Disclaimer:** Analytical sensitivity model (**not** actual LLM API billing). Estimates when extra recovery turns caused by dropped error signals outweigh direct compression savings under prompt caching.

Preset assumptions: input `$3.00/MTok`, cache read `0.10x`, cache write `1.25x`, output `$15.00/MTok`, context `40,000` tok, recovery tool `2,000` tok, recovery output `600` tok, failure call share `25.0%`, retry probability `100.0%`.

| Adapter | Avg Saved Tok | Direct Savings/Call | Recovery Turn Cost | Break-Even Turns | Est. Loss Rate | Expected Delta/Call | Net Savings % | Net Loss? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw` | 0.0 | $0.00000 | $0.02850 | 0.00 | 0.0% | $0.00000 | 0.0% | NO |
| `head-tail` | 22074.4 | $0.08278 | $0.02850 | 2.90 | 36.7% | -$0.08016 | 94.1% | NO |
| `tail-200` | 20847.7 | $0.07818 | $0.02850 | 2.74 | 39.5% | -$0.07536 | 88.4% | NO |
| `hybrid-grep-tail` | 21937.9 | $0.08227 | $0.02850 | 2.89 | 2.8% | -$0.08207 | 96.3% | NO |
| `fts-signals` | 22119.2 | $0.08295 | $0.02850 | 2.91 | 1.7% | -$0.08283 | 97.2% | NO |
| `fts-signals-adaptive` | 22048.8 | $0.08268 | $0.02850 | 2.90 | 1.7% | -$0.08256 | 96.9% | NO |
| `rtk` | 18961.1 | $0.07110 | $0.02850 | 2.49 | 15.3% | -$0.07002 | 82.2% | NO |

### `verify-repro` Result: `rtk-ai/rtk#5607` on `rtk 1.3.0`

**Yes — `rtk#5607` reproduces live on `rtk 1.3.0`** (in addition to its reported occurrence on `rtk 1.4.0`):

```text
Repro    | Adapter          | Status     | Exit | Recall | SilentGrn | Reason / Missing
---------+------------------+------------+------+--------+-----------+-------------------------------------------------------
rtk#5607 | raw              | PASS       | 1->1 | 100.0% | NO        | -
rtk#5607 | hybrid-grep-tail | PASS       | 1->1 | 100.0% | NO        | -
rtk#5607 | rtk              | REPRODUCED | 1->1 |   0.0% | YES       | false_green_pattern; missing=location,error_type,cause

Reproduced outputs:
  - rtk#5607 [rtk] (https://github.com/rtk-ai/rtk/issues/5607): PASS (0) FAIL (0) Time: 412ms [full output: rtk recall 818e26f38370b1e0]
```

### What Triggered Silent-Green Cases on `rtk 1.3.0`

Across the 57 failing cases (`5/57` = `8.8%`), `rtk 1.3.0` preserved the non-zero exit code on all of them (`100.0%`), and emitted either a `PASS (0) FAIL (0)` summary or empty output:

1. **`playwright_rtk_5607_toplevel_errors`** (`false_green_pattern`, exit `1->1`): emits `PASS (0) FAIL (0) Time: 412ms [full output: rtk recall 818e26f38370b1e0]`.
2. **`vitest_unhandled_setup_error`** (`original`, `position_end`; `false_green_pattern`, exit `1->1`): emits `PASS (0) FAIL (0) [full output: rtk recall <hash>]` (`de7f0ace5bc3ffbd` and `66b5f1893eace368`, respectively).
3. **`git_status_fatal_error__position_start`**, **`git_status_fatal_error__position_end`** (`empty_output_drop`, exit `128->128`): emits empty stdout and empty stderr. *(Note: these are synthetic position-mutated `git` stderr cases; see Caveats below.)*

On `cargo`, `jest`, `pytest` (including `pytest_no_tests_collected`, exit `5->5`), `tsc`, `docker`, and `kubectl`, `rtk 1.3.0` achieved **100.0% signal recall and 0.0% silent green**, with high compression on `pytest` (99.5%), `tsc` (96.7%), `cargo` (96.6%), and `jest` (91.3%).

---

## Explicit Caveats & Methodology Notes

- **Curated corpus ≠ SWE-bench:** Results reflect `29` hand-curated golden fixtures plus deterministic synthetic mutations across `10` tool families—not an open-ended SWE-bench or real-repository agent evaluation.
- **Zero-pass / empty-suite guard:** `comp-guard` checks `exit 5` (`pytest_no_tests_collected`), flags `0 passed` / `PASS (0)` / structured zero-pass outputs (`zero_pass_count`) on failing runs with no real error marker, and tracks `zero_pass_drop` when a compressor collapses a passing run with `> 0` passed tests to `0` passed (`zero_pass_drops` in `AdapterSummary`). For live agent `Stop` hooks where a runner may return `exit 0` with zero collected tests, assert both `$? != 0` and `passed > 0` (e.g. via `comp_guard.metrics.extract_pass_count`).
- **Tested version:** Live `rtk` measurements are strictly for **`rtk 1.3.0`**; behavior in other versions (including `1.4.0+`) may differ.
- **Analytical cache model:** All dollar costs, `break_even_extra_turns`, and `net_savings_pct` values come from an **analytical sensitivity model**, not real LLM API billing. Actual agent loops may trigger different cache hit rates or multiple cascading recovery turns.
- **Recall handle nuance:** On `playwright` and `vitest` top-level/setup errors, `rtk 1.3.0` preserves the non-zero exit code and appends a `[full output: rtk recall <hash>]` pointer. `comp-guard` flags these as silent green because the inline summary prints `PASS (0) FAIL (0)` with zero failure cause visible to an agent that does not run an extra recall command.
- **Synthetic `git` mutations:** `position_start`/`position_end` wrap the original `git` stderr message with synthetic noise lines, which is more aggressive than typical `git` stderr output.
- **Token estimator:** Default runs use the deterministic `est_tokens_char4` estimator (`ceil(len(text) / 4)`). Pass/install `tiktoken` only if you want `cl100k_base` counts (note `--no-tiktoken` forces `est_tokens_char4`).
- **Simple baseline:** `hybrid-grep-tail` is a compact reference baseline inspired by LogDx-CI; its high score on this corpus reflects that it explicitly extracts JSON errors plus header + grep matches + tail.
- **Short-output trade-off (`fts-signals` vs `rtk`):** `fts-signals` passes short outputs (`<= 6 KB` and `<= 120 lines`) verbatim—so it never mangles short failures like `rtk#5607`, while `rtk 1.3.0` compresses short passing/failing runs (`pytest`, `cargo`, `jest`) much more aggressively. Total token savings above are dominated by large multi-thousand-line outputs. `fts-signals-adaptive` trims `exit 0` output tighter (`head=10, tail=15, max_lines=90`) and keeps richer context on failures (`tail=35, context=±2, signal_limit=35`), which is why its savings are `0.4pp` below fixed `fts-signals` on this failure-heavy (`57/67`) corpus.

---

## Quickstart

Run directly from source with zero installs:

```bash
git clone <your-repo-url> comp-guard
cd comp-guard

# List families, mutations, built-in adapters, and pricing presets
PYTHONPATH=src python3 -m comp_guard list

# Run benchmarks across built-in baselines (auto-skips rtk if not installed)
PYTHONPATH=src python3 -m comp_guard run \
  --adapters raw,head-tail,tail-200,hybrid-grep-tail,rtk \
  --mutations 2 \
  --seed 42 \
  --out-json out/report.json \
  --out-md out/report.md

# Verify known regressions (exit 1 if reproduced with --fail-on-repro)
PYTHONPATH=src python3 -m comp_guard verify-repro --adapters raw,hybrid-grep-tail,rtk

# Compare two reports for regressions (exit 1 on recall drop or silent-green increase)
PYTHONPATH=src python3 -m comp_guard compare old_report.json new_report.json

# Run the full stdlib unittest suite (no pytest required)
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Editable install (inside a virtual environment):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
comp-guard list
```

Offline / air-gapped alternative on Python 3.12+ (reuses system `setuptools` because plain venvs no longer bundle it):

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --no-build-isolation --no-deps -e .
comp-guard list
```

Optional tokenizer dependency:

```bash
pip install -e ".[tiktoken]"
```

---

## Built-in Signal-Priority + FTS5 Compactor (`comp-guard compact`)

`comp-guard` also ships a standalone, zero-dependency Python 3.10+ compactor (`fts-signals` / `fts-signals-adaptive`) that you can use directly in CLI pipelines or agent `Stop` hooks (`shell=False`):

```bash
# Compact noisy output adaptively (tighter on exit 0, richer context on non-zero)
# and fail if a runner exits 0 with zero passed/collected tests
PYTHONPATH=src python3 -m comp_guard compact --adaptive --assert-positive-pass -- pytest -q

# Drill down into any omitted line from the SQLite FTS5 observation index
PYTHONPATH=src python3 -m comp_guard compact --search obs_1234567890 "AssertionError"
```

---

## Trace Bloat & Prompt-Cache Break Profiler (`trace-audit` / `trace-diff`)

`comp-guard` also profiles **real AI coding-agent JSONL transcripts** offline (Claude Code `~/.claude/projects/.../*.jsonl`, Codex CLI `~/.codex/sessions/.../*.jsonl`, or generic JSONL) to explain **why token usage suddenly spiked**:

- **Claude Code streaming dedupe:** deduplicates split assistant records sharing `message.id` (avoiding 2–3× double-counting).
- **Codex cumulative/subset safety:** uses `last_token_usage` / incremental `total_token_usage` deltas and treats `cached_input_tokens` as a subset of `input_tokens`.
- **Cache-break detection:** flags sharp `cache_read` collapses paired with the preceding tool call.
- **Per-tool bloat ranking & turn-1 overhead:** compares `before` vs `after` updates to highlight swollen tool outputs, newly added MCP/tool schemas, and cost-per-turn jumps. *(Cost numbers are analytical estimates from `--pricing-preset`, not provider bills.)*

```bash
# Profile one session log (or a directory of .jsonl files)
PYTHONPATH=src python3 -m comp_guard trace-audit before.jsonl --pricing-preset claude-sonnet-4

# Diff before vs after an agent/plugin update (with optional CI gate)
PYTHONPATH=src python3 -m comp_guard trace-diff before.jsonl after.jsonl \
  --max-cost-ratio 1.5 \
  --max-tool-bloat-ratio 2.0 \
  --max-cache-breaks 1 \
  --out-json out/trace_diff.json \
  --out-md out/trace_diff.md
```

---

## Testing Your Own Compressor (`--cmd`)

Connect any custom compressor (`headroom`, `lean-ctx`, a shell hook, or a Python filter) using `--cmd NAME=CMD`. `comp-guard` parses `CMD` with `shlex.split` and invokes it with `shell=False` (never shell-interpolated).

- **Via `stdin`:** omit `{input_file}`; raw combined input is piped to stdin.
- **Via `{input_file}`:** `comp-guard` writes combined output to a temporary file and substitutes its path.
- **Context env vars provided to your command:** `COMP_GUARD_EXIT_CODE`, `COMP_GUARD_FAMILY`, `COMP_GUARD_CASE_ID`, `COMP_GUARD_STDOUT_FILE`, `COMP_GUARD_STDERR_FILE`.

Examples:

```bash
# Pipe stdin through a custom Python filter and gate CI
comp-guard run \
  --adapters raw,hybrid-grep-tail \
  --cmd "my-filter=python3 ./scripts/my_filter.py" \
  --fail-under-recall 0.90 \
  --max-silent-green 0.0

# Read from {input_file} with an external compressor (e.g. headroom / lean-ctx)
comp-guard run \
  --adapters raw \
  --cmd "headroom=headroom compress {input_file}" \
  --cmd "lean-ctx=lean-ctx --file {input_file}" \
  --pricing-preset gpt-4.1

# Only run your custom command (omit built-in adapters)
comp-guard run --adapters "" --cmd "my-hook=./bin/compress-hook"
```

---

## GitHub Actions PR Gate (`action.yml`)

Use the composite Action in any compressor repository with zero external installs:

```yaml
name: Compressor Safety Gate
on: [pull_request]

jobs:
  comp-guard:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: ./  # or <owner>/comp-guard@<ref>
        with:
          adapters: "raw,hybrid-grep-tail"
          cmd: |
            my-compressor=python3 ./my_compressor.py
          mutations: "2"
          seed: "42"
          fail-under-recall: "0.90"
          max-silent-green: "0.0"
          out-json: "comp-guard-report.json"
          out-md: "comp-guard-report.md"
```

Outputs: `json-report`, `md-report`, and `exit-code` (`0` pass, `1` gate failure). When `append-summary` is `true` (default), the Markdown report is appended directly to `$GITHUB_STEP_SUMMARY`.

---

## Repository Layout

```text
comp-guard/
├── action.yml                    # Composite GitHub Action for PR CI gating
├── .github/workflows/ci.yml      # Python 3.10–3.12 CI workflow
├── benchmarks/
│   ├── rtk_1_3_0.json            # Live benchmark artifact (seed=42, mutations=2)
│   └── rtk_1_3_0.md              # Rendered Markdown benchmark report
├── src/comp_guard/
│   ├── models.py                 # Frozen dataclasses & shared contracts
│   ├── corpus.py                 # 10 tool families, 29 golden cases, repro registry
│   ├── mutator.py                # Deterministic seeded mutator (9 mutations)
│   ├── adapters.py               # Safe adapters (raw, head-tail, tail-200, hybrid-grep-tail, fts-signals, fts-signals-adaptive, rtk, rtk-log, rtk-err, --cmd)
│   ├── fts_signals.py            # Pure-stdlib signal-priority + SQLite FTS5 compactor
│   ├── metrics.py                # Recall, silent green, exit preservation, false alarm, cache break-even, CI gate
│   ├── runner.py                 # Benchmark runner, verify-repro, report comparison
│   ├── report.py                 # Terminal table, strict JSON & Markdown renderers
│   └── cli.py                    # CLI: list, run, compare, verify-repro
└── tests/                        # Pure stdlib unittest suite (+ live rtk integration test)
```

---

## License

[MIT License](LICENSE) — Copyright (c) 2026 aadct.
