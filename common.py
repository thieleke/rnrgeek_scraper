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
import os
import pathlib
import re
import tomllib

CONFIG_FILE = pathlib.Path(__file__).resolve().parent / "config.toml"

# Environment variables that override config.toml values.  This is what makes
# the pipeline container-friendly: the same image can be pointed at a different
# LLM endpoint, whisper model, or episode directory without editing config.toml.
# Each entry maps an env var name to the (section, key) it overrides.
ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "LLM_API_URL": ("llm", "api_url"),
    "LLM_API_KEY": ("llm", "api_key"),
    "LLM_MODEL": ("llm", "model"),
    "WHISPER_PATH": ("transcribe", "whisper_path"),
    "MODELS_PATH": ("transcribe", "models_path"),
    "WHISPER_MODEL_FILE": ("transcribe", "model_file"),
    "EPISODES_DIR": ("transcribe", "episodes_dir"),
    "WHISPER_THREADS": ("transcribe", "threads"),
    "WHISPER_EXTRA_ARGS": ("transcribe", "extra_args"),
    "WHISPER_VAD": ("transcribe", "vad"),
    "WHISPER_VAD_MODEL": ("transcribe", "vad_model"),
    "BASE_URL": ("download", "base_url"),
    "DOWNLOAD_NUM_PAGES": ("download", "num_pages"),
    "DOWNLOAD_MAX_RSS_EPISODES": ("download", "max_rss_episodes"),
    "RSS_EPISODE_COUNT": ("rss", "episode_count"),
    "SITE_BASE_URL": ("rss", "site_base_url"),
}

# Env overrides whose config value is numeric.  Environment variables are
# always strings, so these are coerced back to int on the way in; a value that
# does not parse is left as-is and the consuming script's own default applies.
_INT_OVERRIDES: dict[str, tuple[str, str]] = {
    "WHISPER_THREADS": ("transcribe", "threads"),
    "DOWNLOAD_NUM_PAGES": ("download", "num_pages"),
    "DOWNLOAD_MAX_RSS_EPISODES": ("download", "max_rss_episodes"),
    "RSS_EPISODE_COUNT": ("rss", "episode_count"),
}

# Env overrides whose config value is a boolean.  Accepted spellings are in
# _BOOL_VALUES; anything else is ignored like an unparseable int.
_BOOL_OVERRIDES: set[str] = {"WHISPER_VAD"}
_BOOL_VALUES = {"1": True, "true": True, "yes": True, "on": True,
                "0": False, "false": False, "no": False, "off": False}

_config_cache: dict | None = None


def _apply_env_overrides(config: dict) -> None:
    """Overlay any set environment variables onto the loaded config in place.

    Only variables that are present and non-empty are applied, so an unset
    variable never clobbers a config.toml value.
    """
    for env_name, (section, key) in ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value is None or value == "":
            continue
        if env_name in _INT_OVERRIDES:
            try:
                value = int(value)
            except ValueError:
                continue
        elif env_name in _BOOL_OVERRIDES:
            value = _BOOL_VALUES.get(value.strip().lower())
            if value is None:
                continue
        config.setdefault(section, {})[key] = value


def load_config(section: str) -> dict:
    """Return the given section of config.toml, or {} if the file or section is missing.

    Precedence is: environment variables (see ENV_OVERRIDES) > config.toml >
    the built-in defaults each script falls back to.
    """
    global _config_cache
    if _config_cache is None:
        if CONFIG_FILE.is_file():
            with open(CONFIG_FILE, "rb") as f:
                _config_cache = tomllib.load(f)
        else:
            _config_cache = {}
        _apply_env_overrides(_config_cache)
    return _config_cache.get(section, {})


def get_logger(name: str, log_file: str) -> logging.Logger:
    """Return a logger that writes INFO+ to both the console and *log_file*.

    If the LOG_DIR environment variable is set, the log file is written into
    that directory (created if needed) instead of the current working
    directory.  In Docker this points at the `logs` volume, so the logs
    survive `docker compose run --rm`.
    """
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

    log_path = pathlib.Path(log_file)
    log_dir = os.environ.get("LOG_DIR")
    if log_dir:
        log_path = pathlib.Path(log_dir) / log_file
        log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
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
