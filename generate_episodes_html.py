#!/usr/bin/env python3
"""
generate_episodes_html.py
-------------------------
Standalone script to generate pretty HTML files for all episodes.

This script calls the generate_all_html() function from transcribe_episodes.py
to process all episodes and create episode.html files based on their metadata,
descriptions, and AI summaries.

Usage:
    python generate_episodes_html.py

The script will:
- Read metadata.json for episode name and date
- Read description.txt for episode description
- Read ai_show_summary.md for AI-generated summary (if available)
- Generate a styled HTML file with all content
"""

import sys

from common import get_logger
from transcribe_episodes import OUTPUT_ROOT, generate_all_html

logger = get_logger(__name__, "generate_episodes_html.log")

# --- Configuration ---
# By default, this script uses the OUTPUT_ROOT defined in transcribe_episodes.py,
# which resolves [transcribe] episodes_dir from config.toml and the EPISODES_DIR
# environment variable (see ENV_OVERRIDES in common.py). Sharing it keeps this
# stage pointed at the same directory as the rest of the pipeline.
# If you want to process a different directory, uncomment and set the path below.
# EPISODES_DIR = pathlib.Path("path/to/your/episodes")
EPISODES_DIR = OUTPUT_ROOT


def main() -> None:
    logger.info("Starting HTML generation for all episodes...")
    logger.info(f"Target episodes directory: {EPISODES_DIR.resolve()}")

    if not EPISODES_DIR.exists():
        logger.error(f"Episodes directory not found at '{EPISODES_DIR.resolve()}'")
        logger.error("Please check the EPISODES_DIR path in this script or OUTPUT_ROOT in transcribe_episodes.py.")
        sys.exit(1)

    try:
        generate_all_html(root_dir=EPISODES_DIR)
        logger.info("HTML generation complete!")
    except Exception:
        logger.exception("An unexpected error occurred.")
        sys.exit(1)


if __name__ == "__main__":
    main()
