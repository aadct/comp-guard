"""Standalone pure-stdlib signal-priority + SQLite FTS5 output compactor."""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import pathlib
import re
import sqlite3
import tempfile
import uuid

_HIGH_SIGNAL_PATTERN = (
    r"ERROR|CRITICAL|FATAL|Traceback|Exception|AssertionError|FAILED|\bFAIL\b|"
    r"panic:|panicked\s+at\b|errno|OOMKilled|CrashLoopBackOff|segfault|\bCONFLICT\b|"
    r"\btimed\s*out\b|\btimeout\b.{0,40}\bexceeded\b|"
    r"(?-i:\bTS\d{4}\b|\berror\[E\d{4}\])|"
    r"(?:status|code|http(?:/\d(?:\.\d)?)?)\s*[:=]?\s*(?:403|429|500|502|503)\b|"
    r"\b(?:403\s+forbidden|429\s+too\s+many|500\s+internal|502\s+bad\s+gateway|503\s+service\s+unavailable)\b|"
    r"\bRan \d+ tests?\b"
)
_WARN_SIGNAL_PATTERN = r"\bWARN(?:ING)?\b"

HIGH_SIGNAL_RE: re.Pattern[str] = re.compile(rf"(?:{_HIGH_SIGNAL_PATTERN})", re.IGNORECASE)
WARN_SIGNAL_RE: re.Pattern[str] = re.compile(rf"(?:{_WARN_SIGNAL_PATTERN})", re.IGNORECASE)
SIGNAL_RE: re.Pattern[str] = re.compile(
    rf"(?:{_HIGH_SIGNAL_PATTERN}|{_WARN_SIGNAL_PATTERN})",
    re.IGNORECASE,
)

_FTS_TOKEN_RE: re.Pattern[str] = re.compile(r"[\w./:-]+", re.UNICODE)


def default_obs_db_path() -> pathlib.Path:
    """Return the default cross-invocation local FTS5 observation DB path."""
    return pathlib.Path(tempfile.gettempdir()) / "comp_guard" / "obs_fts.db"


def adaptive_profile(exit_code: int | None) -> dict[str, int]:
    """Return compaction thresholds tuned to command exit status.

    Clean passes (exit 0) use tighter summary caps; failures (non-zero) keep
    richer tail, signal, and context windows to preserve root causes.
    """
    if exit_code == 0:
        return {
            "max_bytes": 5000,
            "max_lines": 90,
            "head_n": 10,
            "tail_n": 15,
            "signal_limit": 10,
            "context_lines": 0,
        }
    if exit_code is not None and exit_code != 0:
        return {
            "max_bytes": 6000,
            "max_lines": 120,
            "head_n": 18,
            "tail_n": 35,
            "signal_limit": 35,
            "context_lines": 2,
        }
    return {
        "max_bytes": 6000,
        "max_lines": 120,
        "head_n": 18,
        "tail_n": 28,
        "signal_limit": 25,
        "context_lines": 1,
    }


def extract_signals(
    lines: Sequence[str],
    limit: int = 25,
    context_lines: int = 1,
) -> list[str]:
    """Return deduplicated diagnostic lines with 1-based line numbers.

    High-severity error anchors take priority over warnings so warning floods
    cannot evict root causes. When budget remains below ``limit``, up to
    ``context_lines`` neighboring non-empty lines around high-severity anchors
    are added (preserving stack-trace frames and file:line locations).
    """
    if limit <= 0 or not lines:
        return []
    high_anchors: list[int] = []
    warn_anchors: list[int] = []
    seen: set[str] = set()
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        is_high = bool(HIGH_SIGNAL_RE.search(stripped))
        is_warn = False if is_high else bool(WARN_SIGNAL_RE.search(stripped))
        if not is_high and not is_warn:
            continue
        key = stripped[:160]
        if key in seen:
            continue
        seen.add(key)
        if is_high:
            if len(high_anchors) < limit:
                high_anchors.append(idx)
        elif len(warn_anchors) < limit:
            warn_anchors.append(idx)

    selected_list: list[int] = list(high_anchors[:limit])
    selected_set: set[int] = set(selected_list)
    if context_lines > 0 and len(selected_list) < limit:
        for anchor in high_anchors:
            for delta in range(1, context_lines + 1):
                for nb in (anchor - delta, anchor + delta):
                    if len(selected_list) >= limit:
                        break
                    if (
                        1 <= nb <= len(lines)
                        and nb not in selected_set
                        and lines[nb - 1].strip()
                    ):
                        selected_list.append(nb)
                        selected_set.add(nb)
                if len(selected_list) >= limit:
                    break
            if len(selected_list) >= limit:
                break
    if len(selected_list) < limit:
        for idx in warn_anchors:
            if len(selected_list) >= limit:
                break
            if idx not in selected_set:
                selected_list.append(idx)
                selected_set.add(idx)

    selected_list.sort()
    return [f"L{idx}: {lines[idx - 1][:300]}" for idx in selected_list]


def compact_text(
    raw_text: str,
    *,
    exit_code: int | None = None,
    label: str = "fts-signals",
    adaptive: bool = False,
    max_bytes: int = 6000,
    max_lines: int = 120,
    head_n: int = 18,
    tail_n: int = 28,
    signal_limit: int = 25,
    context_lines: int = 1,
    obs_id: str = "",
    log_path: str = "",
    search_hint: str = "",
) -> str:
    """Return ``raw_text`` verbatim when small, else a signal-prioritized digest."""
    if adaptive:
        prof = adaptive_profile(exit_code)
        max_bytes = prof["max_bytes"]
        max_lines = prof["max_lines"]
        head_n = prof["head_n"]
        tail_n = prof["tail_n"]
        signal_limit = prof["signal_limit"]
        context_lines = prof["context_lines"]

    text = raw_text or ""
    raw_bytes = len(text.encode("utf-8", errors="replace"))
    lines = text.splitlines()
    if raw_bytes <= max_bytes and len(lines) <= max_lines:
        return text

    signals = extract_signals(lines, limit=signal_limit, context_lines=context_lines)
    exit_part = f"exit={exit_code} " if exit_code is not None else ""
    obs_part = f"obs={obs_id} " if obs_id else ""
    log_part = f"-> full log: {log_path}" if log_path else ""
    header = f"[{label}] {exit_part}lines={len(lines)} bytes={raw_bytes} {obs_part}{log_part}".rstrip()
    parts: list[str] = [header]
    if obs_id and search_hint:
        parts.append(f"Search indexed sections: {search_hint.format(obs_id=obs_id)}")
    if signals:
        parts.append("--- key signals ---")
        parts.extend(signals)

    head_slice = lines[:head_n]
    tail_start = max(head_n, len(lines) - tail_n)
    tail_slice = lines[tail_start:] if tail_start < len(lines) else []
    omitted = max(0, tail_start - len(head_slice))

    parts.append(f"--- head ({len(head_slice)} lines) ---")
    parts.extend(line[:300] for line in head_slice)
    if omitted > 0:
        ref = f"obs={obs_id}" if obs_id else "full output omitted"
        parts.append(f"... ({omitted} lines omitted; {ref}) ...")
    if tail_slice:
        parts.append(f"--- tail ({len(tail_slice)} lines) ---")
        parts.extend(line[:300] for line in tail_slice)

    return "\n".join(parts) + "\n"


def _build_fts_query(query: str) -> str:
    tokens = _FTS_TOKEN_RE.findall(query or "")
    if not tokens:
        return ""
    quoted = ['"' + tok.replace('"', '""') + '"' for tok in tokens[:12]]
    return " AND ".join(quoted)


class FtsObsStore:
    """Minimal pure-stdlib SQLite FTS5 store for drill-down search over full logs."""

    def __init__(self, db_path: str | pathlib.Path) -> None:
        self.db_path = pathlib.Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS obs_fts "
            "USING fts5(obs_id UNINDEXED, source UNINDEXED, line_no UNINDEXED, content)"
        )
        return conn

    def index(self, raw_text: str, *, source: str = "compact") -> str:
        """Index ``raw_text`` line-by-line and return a short observation ID."""
        digest = hashlib.sha256(
            f"{uuid.uuid4().hex}:{len(raw_text)}".encode("utf-8")
        ).hexdigest()[:10]
        obs_id = f"obs_{digest}"
        lines = (raw_text or "").splitlines()
        rows = [
            (obs_id, source, idx, line[:2000])
            for idx, line in enumerate(lines, start=1)
            if line.strip()
        ]
        conn = self._connect()
        try:
            with conn:
                conn.executemany(
                    "INSERT INTO obs_fts(obs_id, source, line_no, content) VALUES (?, ?, ?, ?)",
                    rows,
                )
        finally:
            conn.close()
        return obs_id

    def search(
        self,
        query: str,
        *,
        obs_id: str = "all",
        limit: int = 8,
    ) -> list[dict[str, str | int]]:
        """Search indexed observations safely using quoted FTS5 terms."""
        fts_query = _build_fts_query(query)
        if not fts_query or not self.db_path.is_file() or limit <= 0:
            return []
        conn = self._connect()
        try:
            if obs_id and obs_id != "all":
                cur = conn.execute(
                    "SELECT obs_id, source, line_no, content "
                    "FROM obs_fts WHERE obs_fts MATCH ? AND obs_id = ? "
                    "ORDER BY rank LIMIT ?",
                    (fts_query, obs_id, limit),
                )
            else:
                cur = conn.execute(
                    "SELECT obs_id, source, line_no, content "
                    "FROM obs_fts WHERE obs_fts MATCH ? "
                    "ORDER BY rank LIMIT ?",
                    (fts_query, limit),
                )
            return [
                {
                    "obs_id": str(row[0]),
                    "source": str(row[1]),
                    "line_no": int(row[2]),
                    "content": str(row[3]),
                }
                for row in cur.fetchall()
            ]
        finally:
            conn.close()


def format_search_hits(
    hits: Sequence[dict[str, str | int]],
    query: str,
    *,
    obs_id: str = "all",
) -> str:
    """Format FTS5 search hits into compact readable lines."""
    if not hits:
        return f"[fts-signals] no hits for {query!r} (obs={obs_id})"
    lines = [f"[fts-signals] {len(hits)} hit(s) for {query!r} (obs={obs_id}):"]
    for hit in hits:
        lines.append(f"  {hit['obs_id']} L{hit['line_no']}: {str(hit['content'])[:300]}")
    return "\n".join(lines)


__all__ = [
    "FtsObsStore",
    "HIGH_SIGNAL_RE",
    "SIGNAL_RE",
    "WARN_SIGNAL_RE",
    "adaptive_profile",
    "compact_text",
    "default_obs_db_path",
    "extract_signals",
    "format_search_hits",
]
