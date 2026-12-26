"""Offline token-burn & prompt-cache break profiler for AI coding-agent transcripts.

Supports JSONL session logs (single file or directory of files) in:
- ``claude-code``: deduplicates streaming writes sharing ``message.id``, pairs
  ``tool_use``/``tool_result`` blocks, and tracks prompt-cache read/write spikes.
- ``codex``: handles ``event_msg`` ``token_count`` (incremental deltas or
  ``last_token_usage`` — never double-counting cumulative totals), ``turn.completed``
  events, and ``function_call``/``function_call_output`` pairs. Treats
  ``cached_input_tokens`` as a subset of ``input_tokens``.
- ``generic``: flexible fallback for custom proxies/agents emitting ``usage``
  and/or ``tool`` + ``output`` JSONL records.

Pure Python standard library (reuses ``metrics.estimate_tokens`` and
``metrics.get_pricing_preset``). Never makes network calls or dumps raw tool
output payloads into reports.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any, Sequence

from comp_guard.metrics import estimate_tokens, get_pricing_preset
from comp_guard.models import CacheModelParams
from comp_guard.report import _format_aligned_table, _sanitize_json_value

TRACE_SCHEMA_VERSION = "1.0"
VALID_TRACE_FORMATS = ("auto", "claude-code", "codex", "generic")

_DEFAULT_BREAK_PREV_TOKENS = 1000
_DEFAULT_BREAK_DROP_TOKENS = 1000
_DEFAULT_BREAK_DROP_RATIO = 0.5
_PREVIEW_MAX_CHARS = 72


@dataclasses.dataclass(frozen=True)
class ToolCallStat:
    """Aggregated tool-result size stats for one tool name."""

    name: str
    calls: int
    total_tokens: int
    avg_tokens: float
    max_tokens: int


@dataclasses.dataclass(frozen=True)
class ToolCallOffender:
    """Single largest tool-result entry (short sanitized hint only)."""

    tool: str
    session: str
    turn: int
    tokens: int
    preview: str


@dataclasses.dataclass(frozen=True)
class CacheBreakEvent:
    """Turn where prompt-cache reuse collapsed sharply vs the prior turn."""

    session: str
    turn: int
    prev_cache_read: int
    cache_read: int
    cache_write: int
    drop_tokens: int
    trigger_tool: str


@dataclasses.dataclass(frozen=True)
class TraceSummary:
    """Aggregated token-burn summary across one or more JSONL transcripts."""

    schema_version: str
    format_detected: str
    target_path: str
    files_scanned: int
    sessions: int
    turns: int
    deduped_records: int
    malformed_lines: int
    fresh_input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int
    cache_hit_rate: float
    first_turn_prompt_tokens: float
    avg_turn_prompt_tokens: float
    total_tool_tokens: int
    tool_calls: int
    cache_breaks: int
    cache_break_write_tokens: int
    estimated_cost_usd: float
    pricing_preset: str
    token_estimator: str
    by_tool: dict[str, ToolCallStat]
    top_offenders: tuple[ToolCallOffender, ...]
    break_events: tuple[CacheBreakEvent, ...]
    analytical_disclaimer: str = (
        "Estimated costs use the selected pricing preset (not actual provider billing)."
    )


@dataclasses.dataclass
class _TurnUsage:
    turn: int
    fresh_input: int = 0
    cache_read: int = 0
    cache_write: int = 0
    output: int = 0
    trigger_tool: str = "prefix_or_ttl"

    @property
    def prompt_tokens(self) -> int:
        return self.fresh_input + self.cache_read + self.cache_write


def _safe_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, (int, float)):
        return max(0, int(value))
    try:
        return max(0, int(str(value).strip()))
    except (ValueError, TypeError):
        return 0


def _sanitize_hint(raw: Any, limit: int = _PREVIEW_MAX_CHARS) -> str:
    """Produce a compact single-line hint without dumping multi-line outputs."""
    if raw is None:
        return ""
    if isinstance(raw, dict):
        for key in ("command", "cmd", "file_path", "path", "pattern", "query", "url"):
            if key in raw and raw[key]:
                return _sanitize_hint(raw[key], limit=limit)
        text = ",".join(sorted(str(k) for k in raw.keys())[:4])
    else:
        text = str(raw)
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    if len(clean) > limit:
        return clean[: limit - 3] + "..."
    return clean


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif "content" in item:
                    parts.append(_content_to_text(item.get("content")))
                elif item.get("type") == "image":
                    parts.append("[image]")
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if "output" in content:
            return _content_to_text(content.get("output"))
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _iter_jsonl_files(path: str | pathlib.Path) -> list[pathlib.Path]:
    p = pathlib.Path(path)
    if not p.exists():
        raise ValueError(f"Trace path does not exist: {p}")
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(f for f in p.rglob("*.jsonl") if f.is_file())
        if not files:
            raise ValueError(f"No .jsonl files found in directory: {p}")
        return files
    raise ValueError(f"Unsupported trace path: {p}")


def _read_jsonl_records(file_path: pathlib.Path) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    malformed = 0
    with file_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if isinstance(obj, dict):
                records.append(obj)
            else:
                malformed += 1
    return records, malformed


def detect_trace_format(records: Sequence[dict[str, Any]]) -> str:
    """Detect transcript format from parsed JSONL objects."""
    for rec in records[:200]:
        rtype = rec.get("type")
        if rtype == "event_msg" and isinstance(rec.get("payload"), dict):
            return "codex"
        if rtype == "response_item" and isinstance(rec.get("payload"), dict):
            return "codex"
        if rtype == "turn.completed" and isinstance(rec.get("usage"), dict):
            return "codex"
        msg = rec.get("message")
        if rtype == "assistant" and isinstance(msg, dict):
            usage = msg.get("usage")
            if isinstance(usage, dict) and (
                "cache_read_input_tokens" in usage
                or "cache_creation_input_tokens" in usage
                or "input_tokens" in usage
            ):
                return "claude-code"
            if isinstance(msg.get("content"), list):
                return "claude-code"
        if rtype == "user" and isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, list) and any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content
            ):
                return "claude-code"
    return "generic"


def _compute_cost_usd(
    fresh_input: int,
    cache_read: int,
    cache_write: int,
    output: int,
    params: CacheModelParams,
) -> float:
    return (
        fresh_input * params.input_per_mtok_usd
        + cache_read * params.input_per_mtok_usd * params.cache_read_multiplier
        + cache_write * params.input_per_mtok_usd * params.cache_write_multiplier
        + output * params.output_per_mtok_usd
    ) / 1_000_000.0


def _detect_cache_breaks(
    session: str,
    turns: Sequence[_TurnUsage],
    *,
    min_prev: int = _DEFAULT_BREAK_PREV_TOKENS,
    min_drop: int = _DEFAULT_BREAK_DROP_TOKENS,
    drop_ratio: float = _DEFAULT_BREAK_DROP_RATIO,
) -> list[CacheBreakEvent]:
    events: list[CacheBreakEvent] = []
    prev_read = 0
    for tu in turns:
        if tu.turn >= 2 and prev_read >= min_prev:
            drop = prev_read - tu.cache_read
            if drop >= min_drop and tu.cache_read <= prev_read * (1.0 - drop_ratio):
                events.append(
                    CacheBreakEvent(
                        session=session,
                        turn=tu.turn,
                        prev_cache_read=prev_read,
                        cache_read=tu.cache_read,
                        cache_write=tu.cache_write,
                        drop_tokens=drop,
                        trigger_tool=tu.trigger_tool or "prefix_or_ttl",
                    )
                )
        if tu.cache_read > 0 or tu.cache_write > 0:
            prev_read = tu.cache_read
    return events


def _parse_claude_code(
    session_name: str,
    records: Sequence[dict[str, Any]],
    *,
    prefer_tiktoken: bool,
) -> tuple[list[_TurnUsage], list[ToolCallOffender], int, str]:
    deduped = 0
    estimator = "est_tokens_char4"
    tool_uses: dict[str, tuple[str, str]] = {}
    turns: list[_TurnUsage] = []
    msg_index: dict[str, int] = {}
    offenders: list[ToolCallOffender] = []
    last_tool = "prefix_or_ttl"

    for rec in records:
        rtype = rec.get("type")
        msg = rec.get("message")
        if not isinstance(msg, dict):
            continue

        content = msg.get("content")
        if rtype == "assistant":
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        tid = str(block.get("id") or "")
                        tname = str(block.get("name") or "unknown")
                        hint = _sanitize_hint(block.get("input"))
                        if tid:
                            tool_uses[tid] = (tname, hint)
                        last_tool = tname

            usage = msg.get("usage")
            if isinstance(usage, dict):
                fresh = _safe_int(usage.get("input_tokens"))
                c_read = _safe_int(usage.get("cache_read_input_tokens"))
                c_write = _safe_int(usage.get("cache_creation_input_tokens"))
                out = _safe_int(usage.get("output_tokens"))
                mid = str(msg.get("id") or "")

                if mid and mid in msg_index:
                    deduped += 1
                    existing = turns[msg_index[mid]]
                    existing.fresh_input = max(existing.fresh_input, fresh)
                    existing.cache_read = max(existing.cache_read, c_read)
                    existing.cache_write = max(existing.cache_write, c_write)
                    existing.output = max(existing.output, out)
                else:
                    tu = _TurnUsage(
                        turn=len(turns) + 1,
                        fresh_input=fresh,
                        cache_read=c_read,
                        cache_write=c_write,
                        output=out,
                        trigger_tool=last_tool,
                    )
                    if mid:
                        msg_index[mid] = len(turns)
                    turns.append(tu)
                    last_tool = "prefix_or_ttl"

        elif rtype == "user" and isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tid = str(block.get("tool_use_id") or "")
                    tname, hint = tool_uses.get(tid, ("unknown", ""))
                    text = _content_to_text(block.get("content"))
                    toks, estimator = estimate_tokens(text, prefer_tiktoken=prefer_tiktoken)
                    offenders.append(
                        ToolCallOffender(
                            tool=tname,
                            session=session_name,
                            turn=len(turns),
                            tokens=toks,
                            preview=hint or _sanitize_hint(text),
                        )
                    )
                    last_tool = tname

    return turns, offenders, deduped, estimator


def _parse_codex(
    session_name: str,
    records: Sequence[dict[str, Any]],
    *,
    prefer_tiktoken: bool,
) -> tuple[list[_TurnUsage], list[ToolCallOffender], int, str]:
    deduped = 0
    estimator = "est_tokens_char4"
    turns: list[_TurnUsage] = []
    offenders: list[ToolCallOffender] = []
    call_names: dict[str, tuple[str, str]] = {}
    prev_total: tuple[int, int, int] | None = None
    last_tool = "prefix_or_ttl"

    for rec in records:
        rtype = rec.get("type")
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}

        if rtype == "response_item":
            ptype = payload.get("type")
            if ptype in ("function_call", "custom_tool_call"):
                cid = str(payload.get("call_id") or payload.get("id") or "")
                tname = str(payload.get("name") or "tool")
                raw_args = payload.get("arguments") or payload.get("input")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = raw_args
                else:
                    parsed_args = raw_args
                hint = _sanitize_hint(parsed_args)
                if cid:
                    call_names[cid] = (tname, hint)
                last_tool = tname
            elif ptype in ("function_call_output", "custom_tool_call_output"):
                cid = str(payload.get("call_id") or "")
                tname, hint = call_names.get(cid, ("unknown", ""))
                text = _content_to_text(payload.get("output"))
                toks, estimator = estimate_tokens(text, prefer_tiktoken=prefer_tiktoken)
                offenders.append(
                    ToolCallOffender(
                        tool=tname,
                        session=session_name,
                        turn=len(turns),
                        tokens=toks,
                        preview=hint or _sanitize_hint(text),
                    )
                )
                last_tool = tname

        elif rtype == "event_msg" and payload.get("type") == "token_count":
            info = payload.get("info")
            if not isinstance(info, dict):
                continue
            last_u = info.get("last_token_usage")
            tot_u = info.get("total_token_usage")
            if isinstance(last_u, dict):
                inp = _safe_int(last_u.get("input_tokens"))
                cached = min(inp, _safe_int(last_u.get("cached_input_tokens")))
                out = _safe_int(last_u.get("output_tokens"))
                cur_tot = None
                if isinstance(tot_u, dict):
                    cur_tot = (
                        _safe_int(tot_u.get("input_tokens")),
                        _safe_int(tot_u.get("cached_input_tokens")),
                        _safe_int(tot_u.get("output_tokens")),
                    )
                    if cur_tot == prev_total:
                        deduped += 1
                        continue
                    prev_total = cur_tot
                turns.append(
                    _TurnUsage(
                        turn=len(turns) + 1,
                        fresh_input=max(0, inp - cached),
                        cache_read=cached,
                        cache_write=0,
                        output=out,
                        trigger_tool=last_tool,
                    )
                )
                last_tool = "prefix_or_ttl"
            elif isinstance(tot_u, dict):
                cur_tot = (
                    _safe_int(tot_u.get("input_tokens")),
                    _safe_int(tot_u.get("cached_input_tokens")),
                    _safe_int(tot_u.get("output_tokens")),
                )
                if cur_tot == prev_total:
                    deduped += 1
                    continue
                if prev_total is None:
                    d_inp, d_cached, d_out = cur_tot
                else:
                    d_inp = max(0, cur_tot[0] - prev_total[0])
                    d_cached = max(0, cur_tot[1] - prev_total[1])
                    d_out = max(0, cur_tot[2] - prev_total[2])
                prev_total = cur_tot
                d_cached = min(d_inp, d_cached)
                if d_inp or d_out:
                    turns.append(
                        _TurnUsage(
                            turn=len(turns) + 1,
                            fresh_input=max(0, d_inp - d_cached),
                            cache_read=d_cached,
                            cache_write=0,
                            output=d_out,
                            trigger_tool=last_tool,
                        )
                    )
                    last_tool = "prefix_or_ttl"

        elif rtype == "turn.completed" and isinstance(rec.get("usage"), dict):
            u = rec["usage"]
            inp = _safe_int(u.get("input_tokens"))
            cached = min(inp, _safe_int(u.get("cached_input_tokens")))
            out = _safe_int(u.get("output_tokens"))
            turns.append(
                _TurnUsage(
                    turn=len(turns) + 1,
                    fresh_input=max(0, inp - cached),
                    cache_read=cached,
                    cache_write=0,
                    output=out,
                    trigger_tool=last_tool,
                )
            )
            last_tool = "prefix_or_ttl"

    return turns, offenders, deduped, estimator


def _parse_generic(
    session_name: str,
    records: Sequence[dict[str, Any]],
    *,
    prefer_tiktoken: bool,
) -> tuple[list[_TurnUsage], list[ToolCallOffender], int, str]:
    estimator = "est_tokens_char4"
    turns: list[_TurnUsage] = []
    offenders: list[ToolCallOffender] = []
    last_tool = "prefix_or_ttl"

    for rec in records:
        tool_name = rec.get("tool") or rec.get("tool_name")
        if tool_name:
            tname = str(tool_name)
            payload = (
                rec.get("output")
                if "output" in rec
                else (rec.get("result") if "result" in rec else rec.get("content"))
            )
            if payload is not None:
                text = _content_to_text(payload)
                toks, estimator = estimate_tokens(text, prefer_tiktoken=prefer_tiktoken)
                offenders.append(
                    ToolCallOffender(
                        tool=tname,
                        session=session_name,
                        turn=len(turns),
                        tokens=toks,
                        preview=_sanitize_hint(rec.get("command") or rec.get("hint") or text),
                    )
                )
                last_tool = tname

        usage = rec.get("usage") if isinstance(rec.get("usage"), dict) else rec
        has_usage = any(
            k in usage
            for k in (
                "input_tokens",
                "prompt_tokens",
                "cache_read_input_tokens",
                "cached_input_tokens",
                "cached_tokens",
                "cache_creation_input_tokens",
                "cache_write_tokens",
                "output_tokens",
                "completion_tokens",
            )
        )
        if has_usage:
            c_read = _safe_int(
                usage.get(
                    "cache_read_input_tokens",
                    usage.get("cached_input_tokens", usage.get("cached_tokens")),
                )
            )
            c_write = _safe_int(
                usage.get("cache_creation_input_tokens", usage.get("cache_write_tokens"))
            )
            raw_inp = _safe_int(usage.get("input_tokens", usage.get("prompt_tokens")))
            out = _safe_int(usage.get("output_tokens", usage.get("completion_tokens")))
            # If cached_input_tokens is provided (OpenAI/Codex convention), treat it
            # as a subset of input_tokens; otherwise keep Anthropic additive semantics.
            if "cached_input_tokens" in usage or "cached_tokens" in usage:
                c_read = min(raw_inp, c_read)
                fresh = max(0, raw_inp - c_read)
            else:
                fresh = raw_inp
            turns.append(
                _TurnUsage(
                    turn=len(turns) + 1,
                    fresh_input=fresh,
                    cache_read=c_read,
                    cache_write=c_write,
                    output=out,
                    trigger_tool=last_tool,
                )
            )
            last_tool = "prefix_or_ttl"

    return turns, offenders, 0, estimator


def analyze_trace(
    path: str | pathlib.Path,
    *,
    fmt: str = "auto",
    pricing_preset: str = "claude-sonnet-4",
    prefer_tiktoken: bool = True,
    top_n: int = 5,
    min_cache_break_prev: int = _DEFAULT_BREAK_PREV_TOKENS,
    min_cache_break_drop: int = _DEFAULT_BREAK_DROP_TOKENS,
) -> TraceSummary:
    """Parse and summarize token usage, tool-output bloat, and cache breaks."""
    if fmt not in VALID_TRACE_FORMATS:
        raise ValueError(
            f"Unsupported trace format {fmt!r}. Choose from: {', '.join(VALID_TRACE_FORMATS)}"
        )
    params = get_pricing_preset(pricing_preset)
    files = _iter_jsonl_files(path)

    detected_formats: set[str] = set()
    total_malformed = 0
    total_deduped = 0
    estimator = "est_tokens_char4"

    all_fresh = 0
    all_read = 0
    all_write = 0
    all_out = 0
    total_turns = 0
    first_turn_prompts: list[int] = []
    all_offenders: list[ToolCallOffender] = []
    all_breaks: list[CacheBreakEvent] = []
    tool_buckets: dict[str, list[int]] = {}
    sessions_with_data = 0

    for fp in files:
        records, malformed = _read_jsonl_records(fp)
        total_malformed += malformed
        if not records:
            continue
        cur_fmt = detect_trace_format(records) if fmt == "auto" else fmt
        detected_formats.add(cur_fmt)
        if cur_fmt == "claude-code":
            turns, offenders, deduped, est = _parse_claude_code(
                fp.name, records, prefer_tiktoken=prefer_tiktoken
            )
        elif cur_fmt == "codex":
            turns, offenders, deduped, est = _parse_codex(
                fp.name, records, prefer_tiktoken=prefer_tiktoken
            )
        else:
            turns, offenders, deduped, est = _parse_generic(
                fp.name, records, prefer_tiktoken=prefer_tiktoken
            )
        estimator = est
        total_deduped += deduped
        if turns or offenders:
            sessions_with_data += 1
        if turns:
            first_turn_prompts.append(turns[0].prompt_tokens)
            total_turns += len(turns)
            for tu in turns:
                all_fresh += tu.fresh_input
                all_read += tu.cache_read
                all_write += tu.cache_write
                all_out += tu.output
            all_breaks.extend(
                _detect_cache_breaks(
                    fp.name,
                    turns,
                    min_prev=min_cache_break_prev,
                    min_drop=min_cache_break_drop,
                )
            )
        all_offenders.extend(offenders)
        for off in offenders:
            tool_buckets.setdefault(off.tool, []).append(off.tokens)

    total_prompt = all_fresh + all_read + all_write
    cache_hit_rate = (all_read / total_prompt) if total_prompt > 0 else 0.0
    first_turn_avg = (
        sum(first_turn_prompts) / len(first_turn_prompts) if first_turn_prompts else 0.0
    )
    avg_turn_prompt = (total_prompt / total_turns) if total_turns > 0 else 0.0

    by_tool: dict[str, ToolCallStat] = {}
    for tname, vals in sorted(
        tool_buckets.items(), key=lambda kv: sum(kv[1]), reverse=True
    ):
        by_tool[tname] = ToolCallStat(
            name=tname,
            calls=len(vals),
            total_tokens=sum(vals),
            avg_tokens=sum(vals) / len(vals),
            max_tokens=max(vals),
        )

    total_tool_tokens = sum(st.total_tokens for st in by_tool.values())
    total_tool_calls = sum(st.calls for st in by_tool.values())
    break_write_tokens = sum(ev.cache_write for ev in all_breaks)
    est_cost = _compute_cost_usd(all_fresh, all_read, all_write, all_out, params)

    top_sorted = sorted(all_offenders, key=lambda o: (-o.tokens, o.tool, o.turn))
    fmt_label = (
        ",".join(sorted(detected_formats))
        if detected_formats
        else (fmt if fmt != "auto" else "unknown")
    )

    return TraceSummary(
        schema_version=TRACE_SCHEMA_VERSION,
        format_detected=fmt_label,
        target_path=str(path),
        files_scanned=len(files),
        sessions=sessions_with_data,
        turns=total_turns,
        deduped_records=total_deduped,
        malformed_lines=total_malformed,
        fresh_input_tokens=all_fresh,
        cache_read_tokens=all_read,
        cache_write_tokens=all_write,
        output_tokens=all_out,
        cache_hit_rate=cache_hit_rate,
        first_turn_prompt_tokens=first_turn_avg,
        avg_turn_prompt_tokens=avg_turn_prompt,
        total_tool_tokens=total_tool_tokens,
        tool_calls=total_tool_calls,
        cache_breaks=len(all_breaks),
        cache_break_write_tokens=break_write_tokens,
        estimated_cost_usd=est_cost,
        pricing_preset=pricing_preset,
        token_estimator=estimator,
        by_tool=by_tool,
        top_offenders=tuple(top_sorted[: max(0, top_n)]),
        break_events=tuple(all_breaks),
    )


def diff_traces(
    before: TraceSummary,
    after: TraceSummary,
    *,
    max_cost_ratio: float | None = None,
    max_tool_bloat_ratio: float | None = None,
    max_cache_breaks: int | None = None,
) -> dict[str, Any]:
    """Compare two ``TraceSummary`` objects and pinpoint sources of token bloat."""
    tool_names = sorted(set(before.by_tool) | set(after.by_tool))
    tool_deltas: list[dict[str, Any]] = []
    for name in tool_names:
        b = before.by_tool.get(name)
        a = after.by_tool.get(name)
        b_tot = b.total_tokens if b else 0
        a_tot = a.total_tokens if a else 0
        b_avg = b.avg_tokens if b else 0.0
        a_avg = a.avg_tokens if a else 0.0
        b_calls = b.calls if b else 0
        a_calls = a.calls if a else 0
        ratio = (a_avg / b_avg) if b_avg > 0 else (float("inf") if a_avg > 0 else 1.0)
        tool_deltas.append(
            {
                "tool": name,
                "before_calls": b_calls,
                "after_calls": a_calls,
                "before_total_tokens": b_tot,
                "after_total_tokens": a_tot,
                "delta_total_tokens": a_tot - b_tot,
                "before_avg_tokens": round(b_avg, 1),
                "after_avg_tokens": round(a_avg, 1),
                "avg_ratio": None if ratio == float("inf") else round(ratio, 2),
                "status": "NEW" if b is None and a is not None else ("REMOVED" if a is None else "CHANGED"),
            }
        )
    tool_deltas.sort(key=lambda d: (-d["delta_total_tokens"], d["tool"]))

    cost_ratio = (
        after.estimated_cost_usd / before.estimated_cost_usd
        if before.estimated_cost_usd > 0
        else None
    )
    b_per_turn = before.estimated_cost_usd / before.turns if before.turns > 0 else 0.0
    a_per_turn = after.estimated_cost_usd / after.turns if after.turns > 0 else 0.0
    cost_per_turn_ratio = (a_per_turn / b_per_turn) if b_per_turn > 0 else None
    first_turn_delta = after.first_turn_prompt_tokens - before.first_turn_prompt_tokens
    break_delta = after.cache_breaks - before.cache_breaks
    hit_rate_delta = after.cache_hit_rate - before.cache_hit_rate

    findings: list[str] = []
    if first_turn_delta >= 500:
        pct = (
            f" ({after.first_turn_prompt_tokens / before.first_turn_prompt_tokens:.2f}x)"
            if before.first_turn_prompt_tokens > 0
            else ""
        )
        findings.append(
            f"First-turn prompt overhead jumped +{int(round(first_turn_delta)):,} tok{pct} "
            "(likely larger instructions, MCP schemas, or plugin prompt)."
        )
    for td in tool_deltas[:5]:
        if td["status"] == "NEW" and td["after_total_tokens"] > 0:
            findings.append(
                f"New tool '{td['tool']}' added {td['after_total_tokens']:,} tok "
                f"across {td['after_calls']} call(s)."
            )
        elif (
            td["avg_ratio"] is not None
            and td["avg_ratio"] >= 1.5
            and td["delta_total_tokens"] >= 200
        ):
            findings.append(
                f"Tool '{td['tool']}' output grew {td['avg_ratio']:.2f}x "
                f"({td['before_avg_tokens']:.0f} -> {td['after_avg_tokens']:.0f} avg tok/call, "
                f"+{td['delta_total_tokens']:,} total tok)."
            )
    if break_delta > 0:
        findings.append(
            f"Cache breaks rose {before.cache_breaks} -> {after.cache_breaks} "
            f"(+{break_delta}; {after.cache_break_write_tokens:,} cache-write tok on break turns)."
        )
    if hit_rate_delta <= -0.05:
        findings.append(
            f"Cache hit rate dropped {before.cache_hit_rate * 100:.1f}% -> "
            f"{after.cache_hit_rate * 100:.1f}% ({hit_rate_delta * 100:+.1f} pp)."
        )
    if cost_per_turn_ratio is not None and cost_per_turn_ratio >= 1.25:
        findings.append(
            f"Estimated cost/turn rose {cost_per_turn_ratio:.2f}x "
            f"(${b_per_turn:.4f} -> ${a_per_turn:.4f})."
        )
    if not findings:
        findings.append("No major token bloat or cache-break regressions detected.")

    gate_failures: list[str] = []
    if max_cost_ratio is not None and cost_ratio is not None and cost_ratio > max_cost_ratio:
        gate_failures.append(
            f"estimated_cost ratio {cost_ratio:.2f}x exceeds --max-cost-ratio {max_cost_ratio:.2f}x"
        )
    if max_tool_bloat_ratio is not None:
        for td in tool_deltas:
            if (
                td["status"] == "CHANGED"
                and td["avg_ratio"] is not None
                and td["before_avg_tokens"] >= 50
                and td["avg_ratio"] > max_tool_bloat_ratio
            ):
                gate_failures.append(
                    f"tool '{td['tool']}' avg bloat {td['avg_ratio']:.2f}x exceeds "
                    f"--max-tool-bloat-ratio {max_tool_bloat_ratio:.2f}x"
                )
    if max_cache_breaks is not None and after.cache_breaks > max_cache_breaks:
        gate_failures.append(
            f"cache_breaks {after.cache_breaks} exceeds --max-cache-breaks {max_cache_breaks}"
        )

    return {
        "schema_version": TRACE_SCHEMA_VERSION,
        "before": trace_summary_to_dict(before),
        "after": trace_summary_to_dict(after),
        "deltas": {
            "turns": after.turns - before.turns,
            "fresh_input_tokens": after.fresh_input_tokens - before.fresh_input_tokens,
            "cache_read_tokens": after.cache_read_tokens - before.cache_read_tokens,
            "cache_write_tokens": after.cache_write_tokens - before.cache_write_tokens,
            "output_tokens": after.output_tokens - before.output_tokens,
            "total_tool_tokens": after.total_tool_tokens - before.total_tool_tokens,
            "first_turn_prompt_tokens": round(first_turn_delta, 1),
            "cache_hit_rate": round(hit_rate_delta, 4),
            "cache_breaks": break_delta,
            "estimated_cost_usd": round(after.estimated_cost_usd - before.estimated_cost_usd, 6),
            "estimated_cost_ratio": None if cost_ratio is None else round(cost_ratio, 3),
            "cost_per_turn_ratio": None if cost_per_turn_ratio is None else round(cost_per_turn_ratio, 3),
        },
        "tool_deltas": tool_deltas,
        "findings": findings,
        "has_regression": bool(gate_failures),
        "gate_failures": gate_failures,
        "analytical_disclaimer": before.analytical_disclaimer,
    }


def trace_summary_to_dict(summary: TraceSummary) -> dict[str, Any]:
    """Serialize a ``TraceSummary`` to strict finite JSON-safe dict."""
    return _sanitize_json_value(dataclasses.asdict(summary))


def render_trace_audit(summary: TraceSummary, *, markdown: bool = False) -> str:
    """Render a single-trace audit report for terminal or Markdown."""
    lines: list[str] = []
    if markdown:
        lines.append("# comp-guard Trace Audit")
        lines.append("")
        lines.append(f"> {summary.analytical_disclaimer}")
        lines.append("")
        lines.append(
            f"- **Path:** `{summary.target_path}` | **Format:** `{summary.format_detected}` | "
            f"**Files:** {summary.files_scanned} | **Turns:** {summary.turns} "
            f"(deduped: {summary.deduped_records})"
        )
        lines.append(
            f"- **Prompt tokens:** fresh `{summary.fresh_input_tokens:,}`, "
            f"cache_read `{summary.cache_read_tokens:,}`, "
            f"cache_write `{summary.cache_write_tokens:,}` "
            f"(hit rate **{summary.cache_hit_rate * 100:.1f}%**)"
        )
        lines.append(
            f"- **First-turn prompt:** `{summary.first_turn_prompt_tokens:,.0f}` tok | "
            f"**Output:** `{summary.output_tokens:,}` tok | "
            f"**Tool results:** `{summary.total_tool_tokens:,}` tok ({summary.tool_calls} calls)"
        )
        lines.append(
            f"- **Cache breaks:** **{summary.cache_breaks}** "
            f"(`{summary.cache_break_write_tokens:,}` write tok) | "
            f"**Est. cost ({summary.pricing_preset}):** `${summary.estimated_cost_usd:.4f}`"
        )
    else:
        lines.append(
            f"comp-guard trace-audit | format={summary.format_detected} | "
            f"files={summary.files_scanned} | turns={summary.turns} "
            f"(deduped={summary.deduped_records})"
        )
        lines.append(
            f"prompt: fresh={summary.fresh_input_tokens:,} read={summary.cache_read_tokens:,} "
            f"write={summary.cache_write_tokens:,} (hit={summary.cache_hit_rate * 100:.1f}%) | "
            f"first_turn={summary.first_turn_prompt_tokens:,.0f} tok"
        )
        lines.append(
            f"output={summary.output_tokens:,} | tool_results={summary.total_tool_tokens:,} "
            f"({summary.tool_calls} calls) | cache_breaks={summary.cache_breaks} "
            f"({summary.cache_break_write_tokens:,} write tok) | "
            f"est_cost({summary.pricing_preset})=${summary.estimated_cost_usd:.4f}"
        )

    if summary.by_tool:
        lines.append("")
        if markdown:
            lines.append("## Tool Output Breakdown")
            lines.append("")
            lines.append("| Tool | Calls | Total Tok | Avg Tok | Max Tok |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for st in summary.by_tool.values():
                lines.append(
                    f"| `{st.name}` | {st.calls} | {st.total_tokens:,} | "
                    f"{st.avg_tokens:,.1f} | {st.max_tokens:,} |"
                )
        else:
            headers = ("Tool", "Calls", "Total Tok", "Avg Tok", "Max Tok")
            rows = [
                (
                    st.name,
                    str(st.calls),
                    f"{st.total_tokens:,}",
                    f"{st.avg_tokens:,.1f}",
                    f"{st.max_tokens:,}",
                )
                for st in summary.by_tool.values()
            ]
            lines.append(_format_aligned_table(headers, rows, (False, True, True, True, True)))

    if summary.top_offenders:
        lines.append("")
        lines.append("## Top Tool-Result Offenders" if markdown else "Top tool-result offenders:")
        for off in summary.top_offenders:
            hint = f" ({off.preview})" if off.preview else ""
            lines.append(
                f"- `{off.tool}` turn {off.turn} [{off.session}]: "
                f"{off.tokens:,} tok{hint}"
                if markdown
                else f"  - {off.tool} turn {off.turn} [{off.session}]: {off.tokens:,} tok{hint}"
            )

    if summary.break_events:
        lines.append("")
        lines.append("## Cache-Break Events" if markdown else "Cache-break events:")
        for ev in summary.break_events:
            line = (
                f"{ev.session} turn {ev.turn}: read {ev.prev_cache_read:,} -> {ev.cache_read:,} "
                f"(-{ev.drop_tokens:,}), write={ev.cache_write:,}, after={ev.trigger_tool}"
            )
            lines.append(f"- {line}" if markdown else f"  - {line}")

    if not markdown:
        lines.append(f"note: {summary.analytical_disclaimer} ({summary.token_estimator})")
    return "\n".join(lines) + "\n"


def render_trace_diff(diff: dict[str, Any], *, markdown: bool = False) -> str:
    """Render a before-vs-after trace diff report for terminal or Markdown."""
    b = diff["before"]
    a = diff["after"]
    d = diff["deltas"]
    lines: list[str] = []

    if markdown:
        lines.append("# comp-guard Trace Diff")
        lines.append("")
        lines.append(f"> {diff['analytical_disclaimer']}")
        lines.append("")
        lines.append("## Summary")
        lines.append("")
        lines.append("| Metric | Before | After | Delta |")
        lines.append("| --- | ---: | ---: | ---: |")
    else:
        lines.append("comp-guard trace-diff")
        lines.append(f"before: {b['target_path']} ({b['format_detected']})")
        lines.append(f"after:  {a['target_path']} ({a['format_detected']})")
        lines.append("")

    metric_rows = [
        ("Turns", f"{b['turns']}", f"{a['turns']}", f"{d['turns']:+d}"),
        (
            "First-turn prompt tok",
            f"{b['first_turn_prompt_tokens']:,.0f}",
            f"{a['first_turn_prompt_tokens']:,.0f}",
            f"{d['first_turn_prompt_tokens']:+,.0f}",
        ),
        (
            "Fresh input tok",
            f"{b['fresh_input_tokens']:,}",
            f"{a['fresh_input_tokens']:,}",
            f"{d['fresh_input_tokens']:+,}",
        ),
        (
            "Cache read tok",
            f"{b['cache_read_tokens']:,}",
            f"{a['cache_read_tokens']:,}",
            f"{d['cache_read_tokens']:+,}",
        ),
        (
            "Cache write tok",
            f"{b['cache_write_tokens']:,}",
            f"{a['cache_write_tokens']:,}",
            f"{d['cache_write_tokens']:+,}",
        ),
        (
            "Cache hit rate",
            f"{b['cache_hit_rate'] * 100:.1f}%",
            f"{a['cache_hit_rate'] * 100:.1f}%",
            f"{d['cache_hit_rate'] * 100:+.1f} pp",
        ),
        ("Cache breaks", str(b["cache_breaks"]), str(a["cache_breaks"]), f"{d['cache_breaks']:+d}"),
        (
            "Tool-result tok",
            f"{b['total_tool_tokens']:,}",
            f"{a['total_tool_tokens']:,}",
            f"{d['total_tool_tokens']:+,}",
        ),
        (
            f"Est. cost ({a['pricing_preset']})",
            f"${b['estimated_cost_usd']:.4f}",
            f"${a['estimated_cost_usd']:.4f}",
            f"${d['estimated_cost_usd']:+.4f}",
        ),
    ]
    if markdown:
        for row in metric_rows:
            lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} |")
    else:
        lines.append(
            _format_aligned_table(
                ("Metric", "Before", "After", "Delta"),
                metric_rows,
                (False, True, True, True),
            )
        )

    if diff["tool_deltas"]:
        lines.append("")
        trows = []
        for td in diff["tool_deltas"]:
            ratio_s = "NEW" if td["status"] == "NEW" else (
                "GONE" if td["status"] == "REMOVED" else f"{td['avg_ratio']:.2f}x"
            )
            trows.append(
                (
                    td["tool"],
                    f"{td['before_calls']}->{td['after_calls']}",
                    f"{td['before_avg_tokens']:,.0f}",
                    f"{td['after_avg_tokens']:,.0f}",
                    ratio_s,
                    f"{td['delta_total_tokens']:+,}",
                )
            )
        if markdown:
            lines.append("## Per-Tool Bloat Ranking")
            lines.append("")
            lines.append("| Tool | Calls | Before Avg | After Avg | Ratio | Delta Total |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for r in trows:
                lines.append(f"| `{r[0]}` | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")
        else:
            lines.append("Per-tool bloat ranking:")
            lines.append(
                _format_aligned_table(
                    ("Tool", "Calls", "Before Avg", "After Avg", "Ratio", "Delta Total"),
                    trows,
                    (False, True, True, True, True, True),
                )
            )

    lines.append("")
    lines.append("## Findings" if markdown else "Findings:")
    for item in diff["findings"]:
        lines.append(f"- {item}" if markdown else f"  - {item}")

    if diff["gate_failures"]:
        lines.append("")
        lines.append("## Gate Failures" if markdown else "GATE FAILED:")
        for fail in diff["gate_failures"]:
            lines.append(f"- {fail}" if markdown else f"  - {fail}")
    return "\n".join(lines) + "\n"


__all__ = [
    "TRACE_SCHEMA_VERSION",
    "VALID_TRACE_FORMATS",
    "ToolCallStat",
    "ToolCallOffender",
    "CacheBreakEvent",
    "TraceSummary",
    "detect_trace_format",
    "analyze_trace",
    "diff_traces",
    "trace_summary_to_dict",
    "render_trace_audit",
    "render_trace_diff",
]
