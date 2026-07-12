#!/usr/bin/env python3
"""
common.py
---------
Shared helpers for the RnRGeek pipeline scripts:

* load_config(section)  - read optional overrides from config.toml
* get_logger(name, log_file) - console + file logger used by every script
* detect_ai_transcription_stutter_error() - flag whisper "stutter" loops
"""

from __future__ import annotations

import logging
import pathlib
import re
import tomllib

CONFIG_FILE = pathlib.Path(__file__).resolve().parent / "config.toml"

_config_cache: dict | None = None


def load_config(section: str) -> dict:
    """Return the given section of config.toml, or {} if the file or section is missing."""
    global _config_cache
    if _config_cache is None:
        if CONFIG_FILE.is_file():
            with open(CONFIG_FILE, "rb") as f:
                _config_cache = tomllib.load(f)
        else:
            _config_cache = {}
    return _config_cache.get(section, {})


def get_logger(name: str, log_file: str) -> logging.Logger:
    """Return a logger that writes INFO+ to both the console and *log_file*."""
    logger = logging.getLogger(name)
    if logger.handlers:  # already configured
        return logger
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Prevent propagation to root logger (avoid duplicate messages)
    logger.propagate = False
    return logger


# Skip lines with music indicators, unicode characters, or common filler words
_RE_MUSIC = re.compile(r'music|yeah|all right|[^\x00-\x7F]', re.IGNORECASE)


def detect_ai_transcription_stutter_error(
    transcript_file: pathlib.Path,
    max_duplicate_lines: int = 50,
    logger: logging.Logger | None = None,
) -> bool:
    """
    Detect AI transcription errors by checking for excessive duplicate lines.

    The function parses lines with timestamp headers in the format:
    [HH:MM:SS.mmm --> HH:MM:SS.mmm]   text content

    It skips the first 32 characters (timestamp header) and counts duplicate
    content lines. If any content string repeats more than max_duplicate_lines
    times, it flags the transcription as having errors.

    Args:
        transcript_file: Path to the transcription file
        max_duplicate_lines: Maximum allowed duplicate lines before flagging an error
        logger: Logger for diagnostics (defaults to this module's logger)

    Returns:
        True if excessive duplicates are found (error detected), False otherwise
    """
    log = logger or logging.getLogger(__name__)

    if not transcript_file.exists():
        log.warning(f"File does not exist: {transcript_file}")
        return False

    try:
        with open(transcript_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        if not lines:
            log.debug(f"Empty file: {transcript_file.name}")
            return False

        # Count occurrences of each content line (skip timestamp header)
        content_counts = {}

        for line in lines:
            if _RE_MUSIC.search(line):
                continue

            # Skip the timestamp header (first 32 characters)
            # Format: [HH:MM:SS.mmm --> HH:MM:SS.mmm]
            if len(line) > 32:
                content = line[32:].strip()
            else:
                content = line.strip()

            if content:  # Only count non-empty lines
                if content not in content_counts:
                    content_counts[content] = 1
                else:
                    content_counts[content] += 1
                    if content_counts[content] > max_duplicate_lines:
                        log.warning(
                            f"STUTTER ERROR DETECTED - {transcript_file.name}: "
                            f"*** {content} *** duplicate content lines found (threshold: {max_duplicate_lines}, count = {content_counts[content]})"
                        )
                        return True
    except KeyboardInterrupt:
        log.warning(f"Interrupted by user while processing {transcript_file}")
        raise
    except Exception as exc:
        log.error(f"Error reading {transcript_file}: {exc}")
        return False

    return False
