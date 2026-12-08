#!/usr/bin/env python3
"""
database_update.py

Builds a SQLite FTS5 full-text search index from episode transcripts and
exports the indexed data to a JSON file for client-side JavaScript search.

Usage:
    python database_update.py [episodes_dir] [-o output_dir]

By default reads from ./episodes and writes episodes_search.json to ./public_html.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

try:
    from common import get_logger

    logger = get_logger(__name__, "database_update.log")
except ImportError:
    # Allow running without common.py (e.g. standalone usage)
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

# Regex to strip SRT-style timestamp lines like [00:00:00.000 --> 00:00:17.720]
_TIMESTAMP_RE = re.compile(r"^\s*\[\d{2}:\d{2}:\d{2}\.\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}\.\d{3}\]\s*")

# Markdown markers to strip from the AI summary so snippets read cleanly
# (#, *, `, _, >, and horizontal-rule / em-dash runs of 2+ dashes).
_MARKDOWN_RE = re.compile(r"[#*`_>]+|-{2,}")

# Max transcript characters exported per episode to the client-side JSON.
# Curated keywords are always exported in full and are not subject to this cap.
DEFAULT_MAX_TEXT_CHARS = 20000


def strip_timestamps(text: str) -> str:
    """Remove SRT-style timestamp markers from transcript text."""
    lines = text.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = _TIMESTAMP_RE.sub("", line)
        if stripped.strip():
            cleaned_lines.append(stripped.strip())
    return " ".join(cleaned_lines)


def read_text_files(episode_dir: Path) -> list[str]:
    """Read all .txt files in an episode directory and return cleaned text parts."""
    texts: list[str] = []
    txt_files = sorted(f for f in episode_dir.iterdir() if f.suffix == ".txt" and f.is_file())
    for txt_file in txt_files:
        try:
            raw = txt_file.read_text(encoding="utf-8", errors="replace")
            cleaned = strip_timestamps(raw)
            if cleaned.strip():
                texts.append(cleaned.strip())
        except Exception as e:
            logger.warning(f"Could not read {txt_file}: {e}")
    return texts


def read_keywords(episode_dir: Path) -> str | None:
    """Read keywords.json and return a space-separated string of keywords."""
    keywords_path = episode_dir / "keywords.json"
    if not keywords_path.is_file():
        return None
    try:
        with keywords_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return " ".join(str(k) for k in data)
    except Exception as e:
        logger.warning(f"Could not read {keywords_path}: {e}")
    return None


def read_summary(episode_dir: Path) -> str:
    """Read ai_show_summary.md, a short high-signal AI description, if present.

    Returns markdown-stripped, whitespace-collapsed text (or "" on any error).
    """
    summary_path = episode_dir / "ai_show_summary.md"
    if not summary_path.is_file():
        return ""
    try:
        raw = summary_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        logger.warning(f"Could not read {summary_path}: {e}")
        return ""
    return " ".join(_MARKDOWN_RE.sub(" ", raw).split())


def build_episode_text(episode_dir: Path) -> tuple[str, str, str]:
    """Return (keywords, summary, transcript_text) for an episode separately.

    Keeping curated keywords and the short AI summary distinct from the
    transcript lets the client weight them, and lets the JSON export include
    them in full while capping only the (potentially huge) transcript.
    """
    keywords = read_keywords(episode_dir) or ""
    summary = read_summary(episode_dir)
    # All .txt files (transcripts + description.txt)
    text = " ".join(read_text_files(episode_dir))

    return keywords, summary, text


def create_fts5_database(db_path: Path) -> sqlite3.Connection:
    """Create (or recreate) the SQLite database with an FTS5 virtual table."""
    # Remove existing database to start fresh
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.execute("""
        CREATE VIRTUAL TABLE episodes_fts USING fts5(
            episode_id,
            keywords,
            summary,
            text
        )
    """)
    conn.commit()
    return conn


def insert_episode(conn: sqlite3.Connection, episode_id: str, keywords: str, summary: str, text: str) -> None:
    """Insert a single episode into the FTS5 table."""
    conn.execute(
        "INSERT INTO episodes_fts (episode_id, keywords, summary, text) VALUES (?, ?, ?, ?)",
        (episode_id, keywords, summary, text),
    )


def export_to_json(
    conn: sqlite3.Connection,
    episodes_dir: Path,
    output_path: Path,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
) -> int:
    """
    Export all episodes from the FTS5 database to a JSON file.
    Returns the number of episodes exported.
    """
    cursor = conn.cursor()
    cursor.execute("SELECT episode_id, keywords, summary, text FROM episodes_fts ORDER BY episode_id DESC")

    # Compute relative base path once
    try:
        rel_base = str(episodes_dir.relative_to(Path.cwd()))
    except ValueError:
        rel_base = str(episodes_dir)

    episodes: list[dict[str, str]] = []
    for episode_id, keywords, summary, text in cursor.fetchall():
        href = os.path.join(rel_base, episode_id, "episode.html").replace("\\", "/")
        # Keywords and the short AI summary are exported in full (tiny, high
        # signal); only the transcript is capped. The summary leads so it stays
        # within reach and yields clean snippets.
        transcript = (text or "")[:max_text_chars]
        combined_text = " ".join(p for p in (summary, transcript) if p)
        episodes.append({"id": episode_id, "href": href, "kw": keywords or "", "text": combined_text})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(episodes, f, ensure_ascii=False, separators=(",", ":"))

    return len(episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FTS5 search index from episode transcripts and export to JSON.")
    parser.add_argument(
        "episodes_dir",
        nargs="?",
        type=Path,
        default=Path("./episodes"),
        help="Path to the episodes directory (default: ./episodes)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("./public_html/episodes_search.json"),
        help="Output JSON file path (default: ./public_html/episodes_search.json)",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("./episodes_fts.db"),
        help="SQLite database file path (default: ./episodes_fts.db)",
    )
    parser.add_argument(
        "--max-text-chars",
        type=int,
        default=DEFAULT_MAX_TEXT_CHARS,
        help=f"Max transcript characters per episode in the JSON (default: {DEFAULT_MAX_TEXT_CHARS}; keywords are never truncated)",
    )
    args = parser.parse_args()

    episodes_dir = args.episodes_dir
    if not episodes_dir.is_dir():
        logger.error(f"{episodes_dir} is not a directory.")
        sys.exit(1)

    # Discover episode directories
    try:
        episode_dirs = sorted(
            name for name in os.listdir(episodes_dir) if not name.startswith(".") and (episodes_dir / name).is_dir()
        )
    except PermissionError:
        logger.error(f"Permission denied while reading: {episodes_dir}")
        sys.exit(1)

    if not episode_dirs:
        logger.warning("No episode directories found.")
        return

    logger.info(f"Found {len(episode_dirs)} episode directories.")

    # Create FTS5 database
    logger.info(f"Creating FTS5 database at {args.db}...")
    conn = create_fts5_database(args.db)

    # Insert episodes
    logger.info("Indexing episodes...")
    for i, ep_name in enumerate(episode_dirs, 1):
        ep_dir = episodes_dir / ep_name
        keywords, summary, text = build_episode_text(ep_dir)
        if keywords.strip() or summary.strip() or text.strip():
            insert_episode(conn, ep_name, keywords, summary, text)
        if i % 50 == 0:
            logger.info(f"  Indexed {i}/{len(episode_dirs)} episodes...")

    conn.commit()

    # Export to JSON
    logger.info(f"Exporting search index to {args.output}...")
    count = export_to_json(conn, episodes_dir, args.output, args.max_text_chars)
    logger.info(f"Done. Exported {count} episodes to {args.output}")

    conn.close()


if __name__ == "__main__":
    main()
