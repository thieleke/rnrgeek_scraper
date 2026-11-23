#!/usr/bin/env python3
"""
transcribe_episodes.py
----------------------
Transcribe all audio files in episode directories using whisper-cli.exe.

For each episode folder in OUTPUT_ROOT, this script:
1. Finds the audio/video file
2. Runs whisper-cli.exe to transcribe it
3. Saves the transcription as a .txt file with the same base name

Command format:
{WHISPER_PATH}/whisper-cli.exe -m {MODELS_PATH}/{MODEL_FILE} -t {THREADS} [--vad -vm {VAD_MODEL}] [{EXTRA_ARGS}] {INPUT_FILENAME} > {OUTPUT_FILENAME}
"""

import argparse
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import time
import requests

from concurrent.futures import ThreadPoolExecutor, as_completed

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup

from common import detect_ai_transcription_stutter_error, get_logger, load_config

logger = get_logger(__name__, 'transcribe_output.log')

# Configuration - defaults may be overridden in config.toml (or environment
# variables, see ENV_OVERRIDES in common.py)
_transcribe_cfg = load_config("transcribe")
_llm_cfg = load_config("llm")

OUTPUT_ROOT = pathlib.Path(_transcribe_cfg.get("episodes_dir", "./episodes"))

# Platform-aware executable suffix: Windows builds ship .exe, POSIX builds do not.
_EXE = ".exe" if os.name == "nt" else ""

# Windows example: "C:/whisper"; macOS/Linux example: "/usr/local/bin".
# In Docker the built whisper.cpp lives at /opt/whisper.cpp (see Dockerfile).
_DEFAULT_WHISPER_PATH = "C:/dev/whisper.cpp" if os.name == "nt" else "/opt/whisper.cpp"
WHISPER_PATH = pathlib.Path(_transcribe_cfg.get("whisper_path", _DEFAULT_WHISPER_PATH))

# Windows example: "C:/whisper/models"; macOS/Linux example: "/usr/local/share/whisper/models"
_DEFAULT_MODELS_PATH = "C:/dev/whisper.cpp/models" if os.name == "nt" else "/opt/whisper.cpp/models"
MODELS_PATH = pathlib.Path(_transcribe_cfg.get("models_path", _DEFAULT_MODELS_PATH))

WHISPER_EXECUTABLE = WHISPER_PATH / f"whisper-cli{_EXE}"
PARAKEET_EXECUTABLE = WHISPER_PATH / f"parakeet-cli{_EXE}"

MODEL_FILE = MODELS_PATH / _transcribe_cfg.get("model_file", "ggml-medium-q8_0.bin")
THREADS = _transcribe_cfg.get("threads", 6)


def parse_extra_args(value) -> list[str]:
    """Normalize the [transcribe] extra_args setting to an argv list.

    Accepts a TOML list (one element per argument) or a single string, which is
    split shell-style; the WHISPER_EXTRA_ARGS environment variable arrives as a
    string.  Anything else is ignored with an error.
    """
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return shlex.split(value)
    if isinstance(value, list):
        return [str(arg) for arg in value]
    logger.error(f"Ignoring [transcribe] extra_args: expected a list or string, got {type(value).__name__}")
    return []


# Extra whisper-cli arguments appended to every whisper transcription
# (e.g. ["-mc", "0", "-et", "2.8"] to curb repeated-line loops).
WHISPER_EXTRA_ARGS = parse_extra_args(_transcribe_cfg.get("extra_args"))

# Silero Voice Activity Detection: whisper-cli strips non-speech (silence,
# instrumentals) before decoding.  A relative vad_model resolves against
# MODELS_PATH; an absolute one is used as-is.
VAD_ENABLED = bool(_transcribe_cfg.get("vad", False))
VAD_MODEL_FILE = MODELS_PATH / _transcribe_cfg.get("vad_model", "ggml-silero-v6.2.0.bin")


def is_parakeet_model() -> bool:
    """True when MODEL_FILE is a parakeet model (run by parakeet-cli, not whisper-cli)."""
    return "parakeet" in str(MODEL_FILE).lower()


def selected_executable() -> pathlib.Path:
    """The speech-to-text executable that MODEL_FILE needs."""
    return PARAKEET_EXECUTABLE if is_parakeet_model() else WHISPER_EXECUTABLE


def build_transcribe_command(media_file: pathlib.Path) -> list[str]:
    """Return the speech-to-text command line for *media_file*.

    Whisper models get Silero VAD (when enabled and the model file exists) and
    the configured extra_args.  parakeet-cli accepts none of those options, so
    parakeet models get only the model and thread arguments.
    """
    cmd = [str(selected_executable()), "-m", str(MODEL_FILE), "-t", str(THREADS)]
    if not is_parakeet_model():
        if VAD_ENABLED:
            if VAD_MODEL_FILE.exists():
                cmd += ["--vad", "-vm", str(VAD_MODEL_FILE)]
            else:
                logger.warning(f"VAD model not found: {VAD_MODEL_FILE} - transcribing without VAD")
        cmd += WHISPER_EXTRA_ARGS
    cmd.append(str(media_file))
    return cmd


# On POSIX (e.g. the Docker image) prefer a system ffmpeg on PATH (the apt
# package); on Windows keep using the copy bundled next to the whisper
# binaries so a host PATH ffmpeg never silently replaces it.
if os.name == "nt":
    FFMPEG_EXECUTABLE = WHISPER_PATH / f"ffmpeg{_EXE}"
else:
    FFMPEG_EXECUTABLE = pathlib.Path(shutil.which("ffmpeg") or (WHISPER_PATH / f"ffmpeg{_EXE}"))

# OpenAI-compatible API Configuration for AI Summarization
OPENAI_API_URL = _llm_cfg.get("api_url", "http://10.0.0.1:1234/v1/chat/completions")
OPENAI_API_KEY = _llm_cfg.get("api_key", "")  # Some servers require this, even if it's a placeholder
OPENAI_MODEL = _llm_cfg.get("model", "gemma4-26b-q4-qat-mtp")  # Model name (often ignored by local servers)
OPENAI_MAX_TOKENS = _llm_cfg.get("max_tokens", 65535 * 4)  # Maximum tokens for the summary response
OPENAI_TEMPERATURE = _llm_cfg.get("temperature", 0.5)  # Temperature for response generation (0.0 = deterministic, 1.0 = creative)

# Audio/video file extensions to process
MEDIA_EXTENSIONS = {".mp3", ".m4a", ".mp4", ".wav", ".ogg", ".flac", ".aac", ".webm", ".mov", ".avi", ".m4v"}
VIDEO_EXTENSIONS = {".mp4", ".m4a", ".mov", ".avi", ".m4v"}


def escape_html(text) -> Markup:
    """Escape HTML special characters.

    Every episode page ever generated used this exact mapping, so it stays the
    escaper for episode.html rather than Jinja's (which emits &#34; and &#39;).
    Returning Markup keeps autoescape from escaping the result a second time.
    """
    return Markup(str(text)
                  .replace('&', '&amp;')
                  .replace('<', '&lt;')
                  .replace('>', '&gt;')
                  .replace('"', '&quot;')
                  .replace("'", '&#39;'))


# Jinja2 environment for episode.html.  trim_blocks/lstrip_blocks let the block
# tags sit on their own lines without injecting whitespace the hand-built HTML
# never had.
_template_env = Environment(
    loader=FileSystemLoader(str(pathlib.Path(__file__).resolve().parent / "templates")),
    autoescape=select_autoescape(["html", "xml"]),
    trim_blocks=True,
    lstrip_blocks=True,
)
_template_env.filters["esc"] = escape_html


def find_media_file(episode_dir: pathlib.Path) -> pathlib.Path | None:
    """
    Find the first audio/video file in the episode directory.
    
    Args:
        episode_dir: Path to the episode directory
        
    Returns:
        Path to the media file, or None if not found
    """
    for file in episode_dir.iterdir():
        if file.is_file() and file.suffix.lower() in MEDIA_EXTENSIONS:
            return file
    return None


def transcription_exists(media_file: pathlib.Path) -> bool:
    """
    Check if a transcription file already exists for the given media file.
    
    Args:
        media_file: Path to the media file
        
    Returns:
        True if transcription exists, False otherwise
    """
    transcript_file = media_file.parent / (media_file.stem + '.txt')
    return transcript_file.exists() and transcript_file.stat().st_size > 0


def ai_summarize_episode(transcript_file: pathlib.Path, api_url: str = OPENAI_API_URL) -> bool:
    """
    Generate an AI summary of a podcast episode transcript using an OpenAI-compatible API.

    Reads the transcript file and sends it to the configured LLM server to generate
    a comprehensive summary including show title, number, date, guests, songs, and
    album reviews if present.

    Args:
        transcript_file: Path to the transcript text file

    Returns:
        True if summary was generated successfully, False otherwise
    """
    if not transcript_file.exists():
        logger.error(f"Transcript file not found: {transcript_file}")
        return False

    summary_file = transcript_file.parent / "ai_show_summary.md"

    # Check if summary already exists
    if summary_file.exists() and summary_file.stat().st_size > 0:
        logger.info(f"SKIP - AI summary already exists: {summary_file.name}")
        return True

    logger.info(f"Generating AI summary for: {transcript_file.name}")

    try:
        # Read the transcript
        with open(transcript_file, 'r', encoding='utf-8') as f:
            transcript_content = f.read()

        if not transcript_content.strip():
            logger.error(f"Transcript file is empty: {transcript_file.name}")
            return False

        # Prepare the prompt
        system_prompt = (
            "You are an expert podcast analyzer. Generate comprehensive, well-structured "
            "summaries of podcast episodes that capture all key information, in Markdown format. "
            "Focus on clarity and detail to provide value to listeners seeking episode insights. "
            "Write the summary for an audience of fans of the Rock and Roll Geek Show and avoid cliches "
            "or generic phrases."
        )

        user_prompt = (
            "Generate a show summary for this podcast. Highlight the show title, number, "
            "and date, as well as any special guests, and songs played on the episode. "
            "If the show includes an album review, clearly indicate the album name and "
            "the scoring for each song and overall rating.\n\n"
            f"Transcript:\n{transcript_content}"
        )

        # Prepare the API request
        headers = {
            "Content-Type": "application/json",
        }

        if OPENAI_API_KEY:
            headers["Authorization"] = f"Bearer {OPENAI_API_KEY}"

        payload = {
            "model": OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "max_tokens": OPENAI_MAX_TOKENS,
            "temperature": OPENAI_TEMPERATURE
        }

        logger.info(f"Sending request to LLM API at {api_url}")

        # Make the API request
        response = requests.post(
            api_url,
            headers=headers,
            json=payload,
            timeout=900  # 15 minute timeout for long transcripts
        )

        response.raise_for_status()

        # Parse the response
        response_data = response.json()

        # Extract the summary from the response
        # Handle both OpenAI and LM Studio response formats
        if "choices" in response_data and len(response_data["choices"]) > 0:
            summary = response_data["choices"][0]["message"]["content"]
        else:
            logger.error(f"Unexpected API response format: {response_data}")
            return False

        # Write the summary to file
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(summary)

        logger.info(f"SUCCESS - AI summary saved to: {summary_file.name}")
        return True

    except KeyboardInterrupt:
        logger.warning(f"Interrupted by user while generating AI summary for {transcript_file.name}")
        raise
    except requests.exceptions.RequestException as exc:
        logger.error(f"FAILED - API request error for {transcript_file.name}: {exc}")
        logger.info("TIP - LLM unavailable. Transcription saved; run again for a second pass to generate the AI summary.")
        return False
    except json.JSONDecodeError as exc:
        logger.error(f"FAILED - Invalid JSON response for {transcript_file.name}: {exc}")
        return False
    except Exception as exc:
        logger.exception(f"ERROR - Failed to generate AI summary for {transcript_file.name}: {exc}")
        return False


def transcribe_file(media_file: pathlib.Path) -> bool:
    """
    Transcribe a media file using whisper-cli.exe.
    
    Args:
        media_file: Path to the media file to transcribe
        
    Returns:
        True if transcription succeeded, False otherwise
    """
    output_file = media_file.with_suffix('.txt')
    temp_wav_file = None

    # Check if transcription already exists
    if transcription_exists(media_file):
        logger.info(f"SKIP - Transcription already exists: {output_file.name}")
        return True
    
    logger.info(f"Transcribing: {media_file.name}")

    if media_file.suffix in VIDEO_EXTENSIONS:
        temp_wav_file = media_file.parent / "temp_audio.wav"

        # .\ffmpeg.exe -i "T:\2007-01-03 - RnR Geek Video- American Heartbreak in Japan\rockandrollgeek-44156-01-03-2007.mp4" -ar 16000 -ac 1 -c:a pcm_s16le output.wav
        cmd = [
            str(FFMPEG_EXECUTABLE),
            "-i", str(media_file),
            "-ar",    "16000",
            "-ac",    "1",
            "-c:a",   "pcm_s16le",
            temp_wav_file
        ]

        try:
            logger.info(f"Extracting audio from media file {media_file} using ffmpeg...")
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding='utf-8'
            )
            if result.returncode != 0:
                logger.error(f"FAILED - ffmpeg returned error code {result.returncode} while extracting audio")
                if result.stderr:
                    logger.error(f"ffmpeg error output: {result.stderr}")
                return False
            else:
                logger.info(f"Audio extracted to temporary file: {temp_wav_file.name}")
                media_file = temp_wav_file  # Update media_file to point to the extracted audio
        except KeyboardInterrupt:
            logger.warning(f"Interrupted by user while extracting audio from {media_file.name}")
            if temp_wav_file and temp_wav_file.exists():
                temp_wav_file.unlink()
            raise
        except Exception as exc:
            logger.exception(f"ERROR - Failed to extract audio from video {media_file.name}: {exc}")
            if temp_wav_file and temp_wav_file.exists():
                temp_wav_file.unlink()
            return False

    cmd = build_transcribe_command(media_file)

    try:
        # Run whisper-cli and capture output
        with open(output_file, 'w', encoding='utf-8') as outf:
            result = subprocess.run(
                cmd,
                stdout=outf,
                stderr=subprocess.PIPE,
                text=True,
                encoding='utf-8'
            )
        
        if result.returncode == 0:
            # Flag (but keep) transcripts that look like whisper stutter loops;
            # detect_transcript_errors.py can be used to find them again later.
            if detect_ai_transcription_stutter_error(output_file, max_duplicate_lines=75, logger=logger):
                logger.error(f"FAILED - Detected excessive duplicate lines in transcription for {media_file.name}")
                #output_file.unlink()  # Remove faulty transcription
                #return False

            logger.info(f"SUCCESS - Transcription saved to: {output_file.name}")
            return True
        else:
            logger.error(f"FAILED - Whisper returned error code {result.returncode}")
            if result.stderr:
                logger.error(f"Error output: {result.stderr}")
            # Remove the output file if it was created but the process failed
            if output_file.exists():
                output_file.unlink()
            return False
            
    except KeyboardInterrupt:
        logger.warning(f"Interrupted by user while transcribing {media_file.name}")
        # Remove the output file if it was created
        if output_file.exists():
            output_file.unlink()
        raise
    except FileNotFoundError:
        logger.error(f"ERROR - Executable not found: {cmd[0]}")
        logger.error(f"Please update WHISPER_PATH in the script configuration")
        return False
    except Exception as exc:
        logger.exception(f"ERROR - Failed to transcribe {media_file.name}: {exc}")
        # Remove the output file if it was created but an error occurred
        if output_file.exists():
            output_file.unlink()
        return False
    finally:
        if temp_wav_file and temp_wav_file.exists():
            temp_wav_file.unlink()


# Markdown code fence (```json ... ```) that local models often wrap JSON in
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*(.*?)\s*```$", re.DOTALL)


def parse_keywords_response(raw: str) -> list[str] | None:
    """
    Parse an LLM keyword response into a list of strings.

    Local models often wrap the JSON array in a markdown code fence or return
    something that is not JSON at all; strip a fence if present and return
    None for anything that does not parse to a JSON array.
    """
    text = raw.strip()
    fence = _CODE_FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    return [str(k) for k in data]


def generate_episode_keywords(episode_dir: pathlib.Path, api_url: str = OPENAI_API_URL, api_key: str = "", model: str = "local-model") -> bool:
    """
    Generate a JSON keyword list for an episode based on its description and AI summary.

    Categorizes the episode using predefined categories and extracts artist names and guest names.
    Saves the result to keywords.json in the episode directory.

    Args:
        episode_dir: Path to the episode directory
        api_url: OpenAI-compatible API URL for LLM
        api_key: API key (optional for local servers)
        model: Model name to use

    Returns:
        True if keywords were generated successfully, False otherwise
    """
    keywords_file = episode_dir / "keywords.json"

    # Skip if keywords already exist
    if keywords_file.exists() and keywords_file.stat().st_size > 0:
        logger.info(f"SKIP - Keywords already exist: {keywords_file.name}")
        return True

    # Read description.txt
    description_file = episode_dir / "description.txt"
    if not description_file.exists():
        logger.warning(f"Missing description.txt in {episode_dir.name}")
        return False

    try:
        with open(description_file, 'r', encoding='utf-8', errors='replace') as f:
            description = f.read()
    except (OSError, IOError) as exc:
        logger.error(f"Error reading description from {episode_dir.name}: {exc}")
        return False

    # Read ai_show_summary.md (optional)
    summary_file = episode_dir / "ai_show_summary.md"
    summary = ""
    if summary_file.exists():
        try:
            with open(summary_file, 'r', encoding='utf-8', errors='replace') as f:
                summary = f.read()
        except (OSError, IOError) as exc:
            logger.warning(f"Error reading AI summary from {episode_dir.name}: {exc}")

    # Build the context string
    context = f"""The task is to categorize the following Rock and Roll Geek Show podcast episode and classify it based on the following category strings, which must be used exactly, and output the combined list of classes into a JSON string list:

Categories:
"track_by_track_review": If the episode contains an album review with a score, include this
"concert_review": If the episode contains a review of a music concert, either by the host or guests, include this
"interview": If the episode contains primarily of an interview with a guest, include this
"classic_album_revisited": If the episode contains a review of a classic music album, include this

In addition to the above categories, if music is played, include the artist's name as a category. If there is a special guest, listeners, or callers mentioned, also add their name to the category list

Description:
{description}

Show Summary:
{summary}"""
    # Prepare API request
    headers = {
        "Content-Type": "application/json",
    }

    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    system_prompt = (
        "You are an expert at analyzing podcast content and extracting structured metadata. "
        "You must respond ONLY with a valid JSON array of strings containing the categories and keywords. "
        "Do not include any other text, explanation, or markdown formatting. "
        "Return only the JSON array."
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context}
        ],
        "max_tokens": 65535,
        "temperature": 0.3
    }

    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context}
        ],
        "max_tokens": OPENAI_MAX_TOKENS,
        "temperature": OPENAI_TEMPERATURE
    }

    logger.info(f"Generating JSON keyword list to {keywords_file.name}")

    try:
        # Make API request with timeouts
        response = requests.post(
            api_url,
            headers=headers,
            json=payload,
            timeout=(30, 900)  # (connection timeout, read timeout)
        )

        response.raise_for_status()

        # Parse the response
        response_data = response.json()

        # Extract the keywords from the response
        # Handle both OpenAI and LM Studio response formats
        if "choices" in response_data and len(response_data["choices"]) > 0:
            keywords = response_data["choices"][0]["message"]["content"]
        else:
            logger.error(f"Unexpected API response format: {response_data}")
            return False

        # Validate before writing: a malformed keywords.json would silently
        # drop the episode from keyword filtering downstream. Not writing the
        # file means the next run retries.
        keyword_list = parse_keywords_response(keywords)
        if keyword_list is None:
            logger.error(f"FAILED - LLM keyword response for {episode_dir.name} is not a JSON array; not writing {keywords_file.name}")
            return False

        with open(keywords_file, 'w', encoding='utf-8') as f:
            json.dump(keyword_list, f, ensure_ascii=False, indent=2)

        logger.info(f"SUCCESS - Keywords saved: {len(keyword_list)} keywords to {keywords_file.name}")
        return True

    except KeyboardInterrupt:
        logger.warning(f"Interrupted by user while generating keywords for {episode_dir.name}")
        raise
    except requests.exceptions.RequestException as exc:
        logger.error(f"FAILED - API request error for {episode_dir.name}: {exc}")
        return False
    except json.JSONDecodeError as exc:
        logger.error(f"FAILED - Invalid JSON response for {episode_dir.name}: {exc}")
        return False
    except Exception as exc:
        logger.exception(f"ERROR - Failed to generate keywords for {episode_dir.name}: {exc}")
        return False


def generate_episode_html(episode_dir: pathlib.Path) -> bool:
    """
    Generate a pretty HTML file for an episode by combining metadata, description, and AI summary.

    Reads metadata.json to get the episode name and date, then creates an HTML file with:
    - Styled header with episode title (date - name)
    - Episode description
    - AI-generated summary (if available)

    Args:
        episode_dir: Path to the episode directory

    Returns:
        True if HTML was generated successfully, False otherwise
    """
    html_file = episode_dir / "episode.html"

    # Skip if HTML already exists
    #if html_file.exists() and html_file.stat().st_size > 0:
    #    logger.info(f"SKIP - HTML already exists: {html_file.name}")
    #    return True

    # Read metadata.json
    metadata_file = episode_dir / "metadata.json"
    if not metadata_file.exists():
        logger.warning(f"Missing metadata.json in {episode_dir.name}")
        return False

    try:
        with open(metadata_file, 'r', encoding='utf-8', errors='replace') as f:
            metadata = json.load(f)
    except (OSError, IOError, json.JSONDecodeError) as exc:
        logger.error(f"Error reading metadata from {episode_dir.name}: {exc}")
        return False

    # Extract name and date from metadata
    episode_name = metadata.get("name", "Unknown Episode")
    date_published = metadata.get("datePublished", "Unknown Date")

    # Extract audio/media URL from associatedMedia
    content_url = ""
    associated_media = metadata.get("associatedMedia", {})
    if isinstance(associated_media, dict):
        content_url = associated_media.get("contentUrl", "")

    # Read description.txt
    description_file = episode_dir / "description.txt"
    description = ""
    if description_file.exists():
        try:
            with open(description_file, 'r', encoding='utf-8', errors='replace') as f:
                description = f.read()
        except (OSError, IOError) as exc:
            logger.warning(f"Error reading description from {episode_dir.name}: {exc}")

    # Read keywords.json
    keywords_file = episode_dir / "keywords.json"
    keywords = ""
    if keywords_file.exists():
        try:
            with open(keywords_file, 'r', encoding='utf-8', errors='replace') as f:
                keywords = f.read()
        except (OSError, IOError) as exc:
            logger.warning(f"Error reading keywords.json from {episode_dir.name}: {exc}")

    # Read ai_show_summary.md (optional)
    summary_file = episode_dir / "ai_show_summary.md"
    summary = ""
    if summary_file.exists():
        try:
            with open(summary_file, 'r', encoding='utf-8', errors='replace') as f:
                summary = f.read()
        except (OSError, IOError) as exc:
            logger.warning(f"Error reading AI summary from {episode_dir.name}: {exc}")

    # Create the page title
    page_title = f"{date_published} - {episode_name}"

    # Convert markdown to HTML using pandoc
    def markdown_to_html_pandoc(markdown_text):
        """Convert markdown to HTML using pandoc command-line tool"""
        if not markdown_text:
            return ""

        try:
            # Use pandoc to convert markdown to HTML
            result = subprocess.run(
                ['pandoc', '-f', 'markdown', '-t', 'html'],
                input=markdown_text,
                capture_output=True,
                text=True,
                encoding='utf-8',
                timeout=30
            )

            if result.returncode == 0:
                return result.stdout
            else:
                logger.warning(f"Pandoc conversion failed for {episode_dir.name}, falling back to escaped text")
                # Fallback: just escape and wrap in paragraph
                return f"<p>{escape_html(markdown_text)}</p>"

        except FileNotFoundError:
            logger.warning(f"Pandoc not found, falling back to escaped text for {episode_dir.name}")
            # Fallback: just escape and wrap in paragraph
            return f"<p>{escape_html(markdown_text)}</p>"
        except subprocess.TimeoutExpired:
            logger.warning(f"Pandoc timeout for {episode_dir.name}, falling back to escaped text")
            return f"<p>{escape_html(markdown_text)}</p>"
        except Exception as exc:
            logger.warning(f"Pandoc error for {episode_dir.name}: {exc}, falling back to escaped text")
            return f"<p>{escape_html(markdown_text)}</p>"

    # Description keeps its line breaks; the escaped replacement has to stay
    # markup, or Markup.replace() would escape the <br> right back out.
    description_html = ""
    if description:
        description_html = escape_html(description).replace('\n', Markup('<br>\n'))

    summary_html = markdown_to_html_pandoc(summary) if summary else ""

    # Add transcript section if transcript file exists
    transcript_file = None
    transcript_content = ""

    # Find the media file to get its basename
    for file in episode_dir.iterdir():
        if file.is_file() and file.suffix.lower() in MEDIA_EXTENSIONS:
            transcript_file = file.with_suffix('.txt')
            break

    if transcript_file and transcript_file.exists():
        try:
            with open(transcript_file, 'r', encoding='utf-8', errors='replace') as f:
                transcript_content = f.read()
        except (OSError, IOError) as exc:
            logger.warning(f"Error reading transcript from {episode_dir.name}: {exc}")

    # Combine everything
    html_content = _template_env.get_template("episode.html").render(
        title=page_title,
        content_url=content_url,
        description_html=description_html,
        summary_html=summary_html,
        transcript=transcript_content,
        keywords=keywords,
    )

    try:
        with open(html_file, 'w+', encoding='utf-8') as f:
            f.write(html_content)
    except Exception as write_exc:
        logger.error(f"Failed to write HTML file for {episode_dir.name}: {write_exc}")
        return False

    logger.info(f"SUCCESS - HTML generated: {html_file.name}")
    return True


def generate_all_html(root_dir: pathlib.Path = OUTPUT_ROOT, max_workers: int = 16) -> None:
    """
    Generate HTML files for all episodes in the root directory.

    Episodes are independent and HTML generation is pure local file I/O,
    so the work is spread across a thread pool.

    Args:
        root_dir: Root directory containing episode folders
        max_workers: Number of worker threads
    """
    logger.info("=" * 70)
    logger.info("Generating HTML files for all episodes")
    logger.info("=" * 70)

    if not root_dir.exists():
        logger.error(f"Episode directory does not exist: {root_dir}")
        return

    # Get all episode directories
    try:
        episode_dirs = [d for d in root_dir.iterdir() if d.is_dir()]
    except KeyboardInterrupt:
        logger.warning("Interrupted by user while reading episode directories")
        raise
    except (PermissionError, OSError) as exc:
        logger.error(f"Failed to read episode directories from {root_dir}: {exc}")
        return

    logger.info(f"Found {len(episode_dirs)} episode directories")

    success_count = 0
    fail_count = 0
    done_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(generate_episode_html, d): d for d in episode_dirs}
        try:
            for future in as_completed(futures):
                episode_dir = futures[future]
                try:
                    ok = future.result()
                except Exception as exc:
                    logger.exception(f"ERROR - HTML generation failed for {episode_dir.name}: {exc}")
                    ok = False
                if ok:
                    success_count += 1
                else:
                    fail_count += 1
                done_count += 1
                if done_count % 100 == 0:
                    logger.info(f"HTML progress: {done_count}/{len(episode_dirs)}")
        except KeyboardInterrupt:
            logger.warning("\nInterrupted by user during HTML generation")
            logger.info(f"Processed {done_count}/{len(episode_dirs)} episodes before interruption")
            executor.shutdown(wait=False, cancel_futures=True)

    # Summary
    logger.info("=" * 70)
    logger.info("HTML generation complete")
    logger.info("=" * 70)
    logger.info(f"Total episodes: {len(episode_dirs)}")
    logger.info(f"Successfully generated: {success_count}")
    logger.info(f"Failed: {fail_count}")
    logger.info("=" * 70)


def generate_all_keywords(root_dir: pathlib.Path = OUTPUT_ROOT, api_url: str = OPENAI_API_URL, api_key: str = "", model: str = "local-model") -> None:
    """
    Generate keyword lists for all episodes in the root directory.

    Args:
        root_dir: Root directory containing episode folders
        api_url: OpenAI-compatible API URL for LLM
        api_key: API key (optional for local servers)
        model: Model name to use
    """
    logger.info("=" * 70)
    logger.info("Generating keyword lists for all episodes")
    logger.info("=" * 70)

    if not root_dir.exists():
        logger.error(f"Episode directory does not exist: {root_dir}")
        return

    # Get all episode directories
    try:
        episode_dirs = [d for d in root_dir.iterdir() if d.is_dir()]
    except KeyboardInterrupt:
        logger.warning("Interrupted by user while reading episode directories")
        raise
    except (PermissionError, OSError) as exc:
        logger.error(f"Failed to read episode directories from {root_dir}: {exc}")
        return

    logger.info(f"Found {len(episode_dirs)} episode directories")

    success_count = 0
    skip_count = 0
    fail_count = 0
    i = 0  # Initialize to avoid reference before assignment in KeyboardInterrupt

    try:
        for i, episode_dir in enumerate(episode_dirs, start=1):
            logger.info(f"{'='*70}")
            logger.info(f"Processing episode {i}/{len(episode_dirs)}: {episode_dir.name}")
            logger.info(f"{'='*70}")

            # Check if keywords already exist
            keywords_file = episode_dir / "keywords.json"
            if keywords_file.exists() and keywords_file.stat().st_size > 0:
                logger.info(f"SKIP - Keywords already exist")
                skip_count += 1
                continue

            # Generate keywords
            if generate_episode_keywords(episode_dir, api_url, api_key, model):
                success_count += 1
            else:
                fail_count += 1

            # Small delay to avoid overwhelming the API
            time.sleep(0.5)
    except KeyboardInterrupt:
        logger.warning("\nInterrupted by user during keyword generation")
        logger.info(f"Processed {i}/{len(episode_dirs)} episodes before interruption")

    # Summary
    logger.info("=" * 70)
    logger.info("Keyword generation complete")
    logger.info("=" * 70)
    logger.info(f"Total episodes: {len(episode_dirs)}")
    logger.info(f"Successfully generated: {success_count}")
    logger.info(f"Already existed (skipped): {skip_count}")
    logger.info(f"Failed: {fail_count}")
    logger.info("=" * 70)


def main():
    """
    Main function to iterate over all episode directories and transcribe media files.
    """
    parser = argparse.ArgumentParser(
        description="Transcribe episode media files and generate AI summaries, keywords, and HTML pages."
    )
    parser.add_argument(
        "episodes_dir",
        nargs="?",
        type=pathlib.Path,
        default=OUTPUT_ROOT,
        help=f"Path to the episodes directory (default: {OUTPUT_ROOT})"
    )
    args = parser.parse_args()
    episodes_root = args.episodes_dir

    # Initialize variables to avoid reference before assignment in KeyboardInterrupt
    i = 0
    episode_dirs = []
    success_count = 0
    skip_count = 0
    fail_count = 0
    no_media_count = 0

    try:
        logger.info("=" * 70)
        logger.info("Starting transcription process")
        logger.info("=" * 70)

        # Verify paths exist
        if not episodes_root.exists():
            logger.error(f"Episode directory does not exist: {episodes_root}")
            sys.exit(1)

        # Check the executable that will actually be invoked (whisper-cli for
        # whisper models, parakeet-cli for parakeet models) — not just
        # whisper-cli — so a parakeet model can't pass preflight and die
        # mid-run on a missing binary.
        executable = selected_executable()
        if not executable.exists():
            logger.error(f"Executable not found: {executable}")
            logger.error("Please update WHISPER_PATH in the script configuration")
            #sys.exit(1)

        if not MODEL_FILE.exists():
            logger.error(f"Model file not found: {MODEL_FILE}")
            logger.error("Please update MODELS_PATH in the script configuration")
            #sys.exit(1)

        if is_parakeet_model():
            if VAD_ENABLED or WHISPER_EXTRA_ARGS:
                logger.warning("vad and extra_args apply to whisper models only; ignored for parakeet")
        elif VAD_ENABLED and not VAD_MODEL_FILE.exists():
            logger.error(f"VAD model not found: {VAD_MODEL_FILE} - transcribing without VAD")
            logger.error("Download it with whisper.cpp's models/download-vad-model script, "
                         "or update [transcribe] vad_model")

        logger.info(f"Executable: {executable}")
        logger.info(f"Model file: {MODEL_FILE}")
        logger.info(f"Threads: {THREADS}")
        if not is_parakeet_model():
            logger.info(f"VAD: {f'enabled ({VAD_MODEL_FILE})' if VAD_ENABLED else 'disabled'}")
            logger.info(f"Extra args: {shlex.join(WHISPER_EXTRA_ARGS) if WHISPER_EXTRA_ARGS else '(none)'}")
        logger.info(f"Episode directory: {episodes_root}")
        logger.info("=" * 70)

        # Get all episode directories
        episode_dirs = [d for d in episodes_root.iterdir() if d.is_dir()]
        episode_dirs.sort(reverse=True)
        logger.info(f"Found {len(episode_dirs)} episode directories")

        for i, episode_dir in enumerate(episode_dirs, start=1):
            logger.info(f"{'='*70}")
            logger.info(f"Processing episode {i}/{len(episode_dirs)}: {episode_dir.name}")
            logger.info(f"{'='*70}")

            # Find the media file
            media_file = find_media_file(episode_dir)

            if media_file is None:
                logger.warning(f"No media file found in: {episode_dir.name}")
                no_media_count += 1
                continue

            logger.info(f"Media file: {media_file.name}")

            # Get the transcript file path
            transcript_file = media_file.with_suffix('.txt')

            # Check if already transcribed
            if transcription_exists(media_file):
                skip_count += 1
                logger.info(f"SKIP - Transcription already exists")
            elif transcribe_file(media_file):
                success_count += 1
            else:
                fail_count += 1

            # Generate derived artifacts; the summary and keyword steps skip
            # themselves when their output already exists.
            ai_summarize_episode(transcript_file)
            generate_episode_keywords(episode_dir)

        # HTML generation is fast, independent per episode, and pure file
        # I/O, so it runs as a single parallel pass after transcription.
        generate_all_html(episodes_root)

        # Summary
        logger.info("=" * 70)
        logger.info("Transcription process complete")
        logger.info("=" * 70)
        logger.info(f"Total episodes: {len(episode_dirs)}")
        logger.info(f"Successfully transcribed: {success_count}")
        logger.info(f"Already transcribed (skipped): {skip_count}")
        logger.info(f"Failed: {fail_count}")
        logger.info(f"No media file: {no_media_count}")
        logger.info("=" * 70)

    except KeyboardInterrupt:
        logger.warning("\n\nInterrupted by user (Ctrl+C)")
        logger.info("=" * 70)
        logger.info("Transcription process interrupted")
        logger.info("=" * 70)
        logger.info(f"Processed {i}/{len(episode_dirs)} episodes before interruption")
        logger.info(f"Successfully transcribed: {success_count}")
        logger.info(f"Already transcribed (skipped): {skip_count}")
        logger.info(f"Failed: {fail_count}")
        logger.info(f"No media file: {no_media_count}")
        logger.info("=" * 70)
        sys.exit(130)  # Standard exit code for Ctrl+C


if __name__ == "__main__":
    main()
