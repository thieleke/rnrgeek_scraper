#!/usr/bin/env python3
"""
detect_transcript_errors.py
---------------------------
Standalone script to detect AI transcription errors in .txt files.

This script iterates over all subdirectories in the current working directory
and checks all .mp3.txt files for excessive duplicate lines, which indicates
an AI transcription "stutter" error.

Usage:
    python detect_transcript_errors.py
"""

import pathlib

from common import detect_ai_transcription_stutter_error, get_logger

logger = get_logger(__name__, "detect_errors.log")


def main() -> None:
    """
    Main function to iterate over subdirectories and check all .txt files.
    """
    logger.info("=" * 70)
    logger.info("Starting transcript error detection")
    logger.info("=" * 70)

    # Get current working directory
    cwd = pathlib.Path.cwd()
    logger.info(f"Working directory: {cwd}")

    # Find all .txt files in subdirectories
    txt_files = list(cwd.rglob("*.mp3.txt"))

    if not txt_files:
        logger.warning("No .txt files found in subdirectories")
        return

    logger.info(f"Found {len(txt_files)} .txt files to check")
    logger.info("=" * 70)

    error_count = 0
    ok_count = 0

    for txt_file in txt_files:
        # Get relative path for cleaner logging
        try:
            rel_path = txt_file.relative_to(cwd)
        except ValueError:
            rel_path = txt_file

        # Check for transcription errors
        if detect_ai_transcription_stutter_error(txt_file, max_duplicate_lines=40, logger=logger):
            logger.error(f"Transcription error detected in file: {rel_path}")
            error_count += 1
        else:
            ok_count += 1

    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("Detection complete")
    logger.info("=" * 70)
    logger.info(f"Total files checked: {len(txt_files)}")
    logger.info(f"Files with errors: {error_count}")
    logger.info(f"Files OK: {ok_count}")
    logger.info("=" * 70)

    if error_count > 0:
        logger.info(f"\nFound {error_count} files with transcription stutter errors")
        logger.info("These files should be re-transcribed")
    else:
        logger.info("\nNo transcription errors detected - all files look good!")


if __name__ == "__main__":
    main()
