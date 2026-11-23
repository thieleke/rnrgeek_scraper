#!/usr/bin/env python3
"""
Unit tests for the pure helper functions in the pipeline scripts.

Run with:
    uv run pytest
or, without pytest:
    python tests/test_pipeline.py
"""

import os
import pathlib
import sys
import tempfile

# Make the repo root importable when running from anywhere
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import common
import transcribe_episodes
from common import detect_ai_transcription_stutter_error
from download_episodes import filename_from_contenturl, html_to_text, sanitize_name
from transcribe_episodes import build_transcribe_command, parse_extra_args, parse_keywords_response


# --------------------------------------------------------------------------- #
# sanitize_name
# --------------------------------------------------------------------------- #
def test_sanitize_name_passthrough():
    assert sanitize_name("2006-01-08 - Rock and Roll Geek Show 134") == "2006-01-08 - Rock and Roll Geek Show 134"


def test_sanitize_name_strips_unicode():
    assert sanitize_name("Motörhead") == "Motorhead"


def test_sanitize_name_replaces_unsafe_chars_with_space():
    assert sanitize_name("Who's The Square?") == "Who s The Square"


def test_sanitize_name_truncates():
    assert len(sanitize_name("x" * 300)) <= 250


def test_sanitize_name_removes_trailing_slash():
    assert sanitize_name("abc/") == "abc"


def test_sanitize_name_empty_falls_back_to_episode():
    assert sanitize_name("???") == "episode"


def test_sanitize_name_slash_does_not_become_a_subdirectory():
    # "AC/DC Show Review" used to survive as-is and nest the episode folder.
    assert sanitize_name("2026-08-11 - AC/DC Show Review") == "2026-08-11 - AC DC Show Review"


def test_sanitize_name_strips_both_path_separators():
    result = sanitize_name("Deep Purple/yes\\Show Review")
    assert "/" not in result and "\\" not in result
    assert result == "Deep Purple yes Show Review"


def test_sanitize_name_strips_windows_forbidden_chars():
    result = sanitize_name('Who|What: Yes*No? <tag> "q"')
    assert not set(result) & set('<>:"/\\|?*')
    assert result == "Who What Yes No tag q"


def test_sanitize_name_escapes_windows_reserved_names():
    for reserved in ("CON", "nul", "COM1", "LPT9"):
        assert sanitize_name(reserved) == f"{reserved}_"
    # Only exact matches are reserved.
    assert sanitize_name("CONtinued") == "CONtinued"


def test_sanitize_name_has_no_leading_or_trailing_dot_or_space():
    for raw in (" .hidden. ", "trailing dot.", "..", "  "):
        result = sanitize_name(raw)
        assert result == result.strip(" .")


# --------------------------------------------------------------------------- #
# filename_from_contenturl
# --------------------------------------------------------------------------- #
def test_filename_from_contenturl_drops_query():
    url = "https://traffic.libsyn.com/secure/rockandrollgeek/RnRGeekShow_1033.mp3?dest-id=115736"
    assert filename_from_contenturl(url) == "RnRGeekShow_1033.mp3"


def test_filename_from_contenturl_keeps_extension_when_truncating():
    url = "https://example.com/" + ("a" * 300) + ".mp3"
    result = filename_from_contenturl(url)
    assert result.endswith(".mp3")
    assert len(result) <= 250


def test_filename_from_contenturl_sanitizes_the_extension():
    assert filename_from_contenturl("https://example.com/weird:name*.mp3") == "weird_name.mp3"


def test_filename_from_contenturl_escapes_reserved_stem():
    assert filename_from_contenturl("https://example.com/NUL.mp3") == "NUL_.mp3"


# --------------------------------------------------------------------------- #
# html_to_text
# --------------------------------------------------------------------------- #
def test_html_to_text_br_becomes_newline():
    assert html_to_text("Line one<br>Line two") == "Line one\nLine two"


def test_html_to_text_drops_iframes():
    result = html_to_text("<p>Before</p>\n<iframe src='x'>player</iframe>\n<p>After</p>")
    assert result == "Before\nAfter"


def test_html_to_text_decodes_entities():
    assert html_to_text("Tom&nbsp;&amp;&nbsp;Jerry") == "Tom & Jerry"


def test_html_to_text_collapses_blank_lines():
    assert html_to_text("A<br><br><br><br>B") == "A\n\nB"


# --------------------------------------------------------------------------- #
# parse_keywords_response
# --------------------------------------------------------------------------- #
def test_parse_keywords_plain_array():
    assert parse_keywords_response('["interview", "AC-DC"]') == ["interview", "AC-DC"]


def test_parse_keywords_strips_code_fence():
    assert parse_keywords_response('```json\n["track_by_track_review"]\n```') == ["track_by_track_review"]


def test_parse_keywords_coerces_non_strings():
    assert parse_keywords_response('[1, "x"]') == ["1", "x"]


def test_parse_keywords_rejects_non_json():
    assert parse_keywords_response("Here are the keywords: interview, rock") is None


def test_parse_keywords_rejects_non_array():
    assert parse_keywords_response('{"keywords": ["a"]}') is None


# --------------------------------------------------------------------------- #
# detect_ai_transcription_stutter_error
# --------------------------------------------------------------------------- #
_HEADER = "[00:00:00.000 --> 00:00:05.000] "


def _check_transcript(content: str, max_duplicate_lines: int) -> bool:
    with tempfile.TemporaryDirectory() as td:
        transcript = pathlib.Path(td) / "episode.mp3.txt"
        transcript.write_text(content, encoding="utf-8")
        return detect_ai_transcription_stutter_error(transcript, max_duplicate_lines=max_duplicate_lines)


def test_stutter_detected_on_repeated_lines():
    content = (_HEADER + " thanks for watching\n") * 10
    assert _check_transcript(content, max_duplicate_lines=5) is True


def test_stutter_not_detected_on_unique_lines():
    content = "".join(_HEADER + f" unique line number {i}\n" for i in range(100))
    assert _check_transcript(content, max_duplicate_lines=5) is False


def test_stutter_ignores_music_lines():
    content = (_HEADER + " [Music]\n") * 100
    assert _check_transcript(content, max_duplicate_lines=5) is False


def test_stutter_missing_file_is_ok():
    missing = pathlib.Path("does") / "not" / "exist.txt"
    assert detect_ai_transcription_stutter_error(missing) is False


# --------------------------------------------------------------------------- #
# whisper-cli command building (extra_args / VAD)
# --------------------------------------------------------------------------- #
def test_parse_extra_args_list():
    assert parse_extra_args(["-mc", 0, "-et", 2.8]) == ["-mc", "0", "-et", "2.8"]


def test_parse_extra_args_string_is_split_shell_style():
    assert parse_extra_args('-mc 0 --prompt "Rock and Roll Geek"') == ["-mc", "0", "--prompt", "Rock and Roll Geek"]


def test_parse_extra_args_empty_and_invalid():
    assert parse_extra_args(None) == []
    assert parse_extra_args("") == []
    assert parse_extra_args(42) == []


def _build(model_file: str, vad_enabled: bool, vad_model: pathlib.Path, extra_args: list[str]) -> list[str]:
    """Run build_transcribe_command() with temporarily patched settings."""
    te = transcribe_episodes
    saved = (te.MODEL_FILE, te.VAD_ENABLED, te.VAD_MODEL_FILE, te.WHISPER_EXTRA_ARGS)
    te.MODEL_FILE = pathlib.Path(model_file)
    te.VAD_ENABLED = vad_enabled
    te.VAD_MODEL_FILE = vad_model
    te.WHISPER_EXTRA_ARGS = extra_args
    try:
        return build_transcribe_command(pathlib.Path("episode.mp3"))
    finally:
        te.MODEL_FILE, te.VAD_ENABLED, te.VAD_MODEL_FILE, te.WHISPER_EXTRA_ARGS = saved


def test_build_command_adds_vad_and_extra_args_before_input():
    with tempfile.TemporaryDirectory() as td:
        vad_model = pathlib.Path(td) / "ggml-silero-v6.2.0.bin"
        vad_model.touch()
        cmd = _build("ggml-medium-q8_0.bin", True, vad_model, ["-mc", "0"])
    assert cmd[-6:] == ["--vad", "-vm", str(vad_model), "-mc", "0", "episode.mp3"]


def test_build_command_skips_missing_vad_model():
    cmd = _build("ggml-medium-q8_0.bin", True, pathlib.Path("does/not/exist.bin"), [])
    assert "--vad" not in cmd
    assert cmd[-1] == "episode.mp3"


def test_build_command_parakeet_ignores_vad_and_extra_args():
    with tempfile.TemporaryDirectory() as td:
        vad_model = pathlib.Path(td) / "ggml-silero-v6.2.0.bin"
        vad_model.touch()
        cmd = _build("ggml-parakeet-tdt-0.6b-v3-q8_0.bin", True, vad_model, ["-mc", "0"])
    assert pathlib.Path(cmd[0]).stem == "parakeet-cli"
    assert "--vad" not in cmd and "-mc" not in cmd


def test_env_bool_override_coerces_and_ignores_junk():
    saved = os.environ.get("WHISPER_VAD")
    try:
        config: dict = {}
        os.environ["WHISPER_VAD"] = "TRUE"
        common._apply_env_overrides(config)
        assert config["transcribe"]["vad"] is True

        config = {"transcribe": {"vad": True}}
        os.environ["WHISPER_VAD"] = "maybe"
        common._apply_env_overrides(config)
        assert config["transcribe"]["vad"] is True
    finally:
        if saved is None:
            os.environ.pop("WHISPER_VAD", None)
        else:
            os.environ["WHISPER_VAD"] = saved


# --------------------------------------------------------------------------- #
# Plain-python runner (no pytest required)
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    failures = 0
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {name}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    sys.exit(1 if failures else 0)
