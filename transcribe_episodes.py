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
{WHISPER_PATH}/whisper-cli.exe -m {MODELS_PATH}/ggml-medium-q8_0.bin -t 6 -otxt {INPUT_FILENAME} > {OUTPUT_FILENAME}
"""

import json
import logging
import os
import pathlib
import re
import subprocess
import sys
import time
import requests

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

formatter = logging.Formatter(
    fmt='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

file_handler = logging.FileHandler('transcribe_output.log', mode='a', encoding='utf-8')
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

logger.propagate = False

# Configuration - UPDATE THESE PATHS FOR YOUR SYSTEM
OUTPUT_ROOT = pathlib.Path("./episodes")  # TODO: Update this path

# Windows example: pathlib.Path("C:/whisper")
# macOS/Linux example: pathlib.Path("/usr/local/bin")
WHISPER_PATH = pathlib.Path("C:/dev/whisper.cpp")  # TODO: Update this path

# Windows example: pathlib.Path("C:/whisper/models")
# macOS/Linux example: pathlib.Path("/usr/local/share/whisper/models")
MODELS_PATH = pathlib.Path("C:/dev/whisper.cpp/models")  # TODO: Update this path

WHISPER_EXECUTABLE = WHISPER_PATH / "whisper-cli.exe"
MODEL_FILE = MODELS_PATH / "ggml-medium-q8_0.bin"  # TODO: Replace with actual model file
THREADS = 6

FFMPEG_EXECUTABLE = WHISPER_PATH / "ffmpeg.exe"

# OpenAI-compatible API Configuration for AI Summarization
# TODO: Update these settings for your LLM server
OPENAI_API_URL = "http://10.0.0.1:1234/v1/chat/completions"  # TODO: Update with your LLM server URL or service
OPENAI_API_KEY = ""  # Some servers require this, even if it's a placeholder
OPENAI_MODEL = "gemma4-26b-q4-qat-mtp"  # Model name (often ignored by local servers)
OPENAI_MAX_TOKENS = 65535 * 4  # Maximum tokens for the summary response
OPENAI_TEMPERATURE = 0.5  # Temperature for response generation (0.0 = deterministic, 1.0 = creative)

# Audio/video file extensions to process
MEDIA_EXTENSIONS = {".mp3", ".m4a", ".mp4", ".wav", ".ogg", ".flac", ".aac", ".webm", ".mov", ".avi", ".m4v"}
VIDEO_EXTENSIONS = {".mp4", ".m4a", ".mov", ".avi", ".m4v"}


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


def detect_ai_transcription_stutter_error(transcript_file: pathlib.Path, max_duplicate_lines: int = 50) -> bool:
    """
    Detect AI transcription errors by checking for excessive duplicate lines.

    The function parses lines with timestamp headers in the format:
    [HH:MM:SS.mmm --> HH:MM:SS.mmm]   text content

    It skips the first 32 characters (timestamp header) and counts duplicate
    content lines. If more than max_duplicate_lines unique content strings
    appear more than once, it flags the transcription as having errors.

    Args:
        transcript_file: Path to the transcription file
        max_duplicate_lines: Maximum allowed duplicate lines before flagging an error (default: 30)

    Returns:
        True if excessive duplicates are found (error detected), False otherwise
    """
    if not transcript_file.exists():
        logger.warning(f"File does not exist: {transcript_file}")
        return False

    try:
        with open(transcript_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        if not lines:
            logger.debug(f"Empty file: {transcript_file.name}")
            return False

        # Count occurrences of each content line (skip timestamp header)
        content_counts = {}

        # Skip lines with music indicators, Unicode characters, dots, or common filler words
        re_music = re.compile(r'music|yeah|all right|[^\x00-\x7F]', re.IGNORECASE)

        for line in lines:
            # Skip the timestamp header (first 32 characters)
            # Format: [HH:MM:SS.mmm --> HH:MM:SS.mmm]
            if re_music.search(line):
                continue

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
                        logger.warning(
                            f"STUTTER ERROR DETECTED - {transcript_file.name}: "
                            f"*** {content} *** duplicate content lines found (threshold: {max_duplicate_lines}, count = {content_counts[content]})"
                        )
                        return True
    except KeyboardInterrupt:
        logger.warning(f"Interrupted by user while processing {transcript_file}")
        raise
    except Exception as exc:
        logger.error(f"Error reading {transcript_file}: {exc}")
        return False

    return False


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

        logger.info(f"Sending request to LLM API at {OPENAI_API_URL}")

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

    # Build the command
    cmd = [
        str(WHISPER_EXECUTABLE),
        "-m", str(MODEL_FILE),
        "-t", str(THREADS),
        str(media_file)
    ]
    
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
            # Detect AI transcription errors by looking for duplicate lines
            with open(output_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                d = {}
                for line in lines:
                    content = line[32:].strip()
                    if content not in d:
                        d[content] = 1
                    else:
                        d[content] += 1

                # Detect transcription stutter error: more than 75 duplicate lines
                if detect_ai_transcription_stutter_error(output_file, max_duplicate_lines=75):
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
        logger.error(f"ERROR - Whisper executable not found: {WHISPER_EXECUTABLE}")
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

        # Write the summary to file
        with open(keywords_file, 'w', encoding='utf-8') as f:
            f.write(keywords)

        logger.info(f"SUCCESS - Keywords saved: {len(keywords)} bytes to {keywords_file.name}")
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

    # Build the HTML content
    html_prefix = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Rock & Roll Geek Show – {title}</title>
<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;700&display=swap" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Merriweather:wght@400;700&display=swap" rel="stylesheet">
<style>
/* ------------- Theme & Basics ------------- */
:root{{
  /* Colors */
  --bg: #FAFAFA;
  --text: #3A3A3A;
  --accent: #E63946;
  --primary: #1A1A1D;
  --border: #DADADA;
  --code-bg: #F5F5F5;
}}
*, *::before, *::after{{box-sizing:border-box;}}
body{{
  margin:0 auto;
  max-width:1200px;
  padding:2rem 1rem;
  background:var(--bg);
  color:var(--text);
  line-height:1.6;
  font-family:'Roboto',sans-serif;
}}
h1,h2{{font-family:'Merriweather', serif; }}
h1{{margin:0 0 .75rem; font-size:2.5rem; color:var(--primary); }}
h2{{margin:2rem 0 .5rem; font-size:1.75rem; color:var(--primary); }}
strong{{color:var(--accent);}}
p{{margin:.75rem 0;}}
hr{{
  border:none;
  height:1px;
  background:var(--border);
  margin:2rem 0;
}}
blockquote{{
  margin:.75rem 0;
  padding:.8rem 1.2rem;
  color:var(--text);
  background:var(--code-bg);
  border-left:.25rem solid var(--accent);
  font-style:italic;
}}
blockquote p{{margin:0;}}
table{{
  width:100%;
  border-collapse:collapse;
  margin:1rem 0;
}}
th,td{{
  padding:.75rem 1rem;
  text-align:left;
}}
th{{
  background:var(--primary);
  color:white;
}}
tbody tr:nth-child(odd){{background:var(--code-bg);}}
tbody tr:hover{{background:#EEE;}}
ul{{margin:0 0 1rem 1.25rem;}}
ul li{{margin:.3rem 0;}}
ul ul{{margin-left:.75rem;}}
code{{
  font-family:'Source Code Pro',monospace,serif;
  background:var(--code-bg);
  padding:.1rem .4rem;
  border-radius:3px;
}}

/* ------------- Back Button ------------- */
.back-button{{
  display: inline-block;
  margin-bottom: 1.5rem;
  padding: 0.5rem 1rem;
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  color: var(--primary);
  font-weight: 600;
  text-decoration: none;
  cursor: pointer;
  transition: background 0.2s ease;
}}
.back-button:hover{{
  background: #E8E8E8;
}}
.back-button svg{{
  width: 1rem;
  height: 1rem;
  vertical-align: middle;
  margin-right: 0.5rem;
  fill: var(--accent);
}}

/* ------------- Audio Player ------------- */
.audio-player-container{{
  margin: 1.5rem 0;
  padding: 1.25rem;
  background: var(--code-bg);
  border-left: 4px solid var(--accent);
  border-radius: 4px;
}}
.audio-player-label{{
  font-weight: 700;
  font-size: 0.95rem;
  color: var(--primary);
  margin-bottom: 0.75rem;
  display: flex;
  align-items: center;
  gap: 0.5rem;
}}
.audio-player-label svg{{
  width: 1.5rem;
  height: 1.5rem;
  fill: var(--accent);
  flex-shrink: 0;
}}
audio{{
  width: 100%;
  margin-top: 0.5rem;
  outline: none;
}}
audio::-webkit-media-controls-panel{{
  background-color: var(--bg);
}}
audio::-webkit-media-controls-play-button,
audio::-webkit-media-controls-pause-button{{
  background-color: var(--accent);
  border-radius: 50%;
}}

/* ------------- Transcript Section ------------- */
.transcript-section{{
  margin: 2rem 0;
}}
.transcript-toggle{{
  display: flex;
  align-items: center;
  gap: 0.5rem;
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 1rem;
  cursor: pointer;
  font-weight: 700;
  color: var(--primary);
  transition: all 0.3s ease;
  user-select: none;
}}
.transcript-toggle:hover{{
  background: #E8E8E8;
}}
.transcript-toggle svg{{
  width: 1.25rem;
  height: 1.25rem;
  fill: var(--accent);
  transition: transform 0.3s ease;
  flex-shrink: 0;
}}
.transcript-toggle.active svg{{
  transform: rotate(90deg);
}}
.transcript-content{{
  max-height: 0;
  overflow: hidden;
  transition: max-height 0.3s ease;
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-top: none;
  border-radius: 0 0 4px 4px;
}}
.transcript-content.active{{
  max-height: 600px;
  overflow-y: auto;
  padding: 1rem;
}}
.transcript-content pre{{
  margin: 0;
  white-space: pre-wrap;
  word-wrap: break-word;
  font-family: 'Courier New', monospace;
  font-size: 0.85rem;
  line-height: 1.4;
  color: var(--text);
}}

/* ------------- Mobile friendly ------------- */
@media (max-width:768px){{
  body{{
    padding: 1.5rem 1rem;
  }}
  h1{{font-size:2rem;}}
  h2{{font-size:1.5rem;}}
  table,th,td{{display:block; width:100%;}}
  tr{{border-bottom:1px solid var(--border);}}
  th{{position:sticky;top:0;}}
}}
</style>
</head>

<body>
"""

    html_suffix = """</body>
</html>"""

    # Create the page title
    page_title = f"{date_published} - {episode_name}"

    # Escape HTML special characters in content
    def escape_html(text):
        """Escape HTML special characters"""
        return (text.replace('&', '&amp;')
                    .replace('<', '&lt;')
                    .replace('>', '&gt;')
                    .replace('"', '&quot;')
                    .replace("'", '&#39;'))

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

    # Build the body content
    body_content = f"""<button class="back-button" onclick="if(window.history&&window.history.length>1){{window.history.back()}}else{{var p=location.pathname.split('/');p.length=Math.max(2,p.length-3);location.href=p.join('/')+'/'}}">
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
    <path d="M20 11H7.83l5.59-5.59L12 4l-8 8 8 8 1.41-1.41L7.83 13H20v-2z"/>
  </svg>
  Back
</button>
<h1>{escape_html(page_title)}</h1>\n"""

    # Add embedded audio player if the podbean content_url is available
    if content_url:
        body_content += f"""
<div class="audio-player-container">
  <div class="audio-player-label">
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
      <path d="M12 3v10.55c-.59-.34-1.27-.55-2-.55-2.21 0-4 1.79-4 4s1.79 4 4 4 4-1.79 4-4V7h4V3h-6z"/>
    </svg>
  </div>
  <audio controls preload="metadata">
    <source src="{escape_html(content_url)}" type="audio/mpeg">
    Your browser does not support the audio player. <a href="{escape_html(content_url)}" target="_blank" rel="noopener noreferrer">Download the episode</a>
  </audio>
</div>
"""

    if description:
        body_content += f"\n<h2>Description</h2>\n"
        body_content += f"<blockquote>\n{description}\n</blockquote>\n"

    if summary:
        body_content += markdown_to_html_pandoc(summary)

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

    if transcript_content:
        body_content += f"""
<div class="transcript-section">
  <h2>Transcript</h2>
  <div class="transcript-toggle active" onclick="toggleTranscript()">
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">
      <path d="M8.59 16.59L13.17 12 8.59 7.41 10 6l6 6-6 6-1.41-1.41z"/>
    </svg>
    Hide Transcript
  </div>
  <div class="transcript-content active" id="transcriptContent">
    <pre>{escape_html(transcript_content)}</pre>
    <pre>{escape_html(keywords)}</pre>
  </div>
</div>
<script>
function toggleTranscript() {{
  const toggle = document.querySelector('.transcript-toggle');
  const content = document.getElementById('transcriptContent');
  toggle.classList.toggle('active');
  content.classList.toggle('active');

  // Update button text
  if (content.classList.contains('active')) {{
    toggle.innerHTML = toggle.innerHTML.replace('Show', 'Hide');
  }} else {{
    toggle.innerHTML = toggle.innerHTML.replace('Hide', 'Show');
  }}
}}
</script>
"""

    # Combine everything
    html_content = html_prefix.format(title=escape_html(page_title)) + body_content + html_suffix

    try:
        with open(html_file, 'w+', encoding='utf-8') as f:
            f.write(html_content)
    except Exception as write_exc:
        logger.error(f"Failed to write HTML file for {episode_dir.name}: {write_exc}")
        return False

    logger.info(f"SUCCESS - HTML generated: {html_file.name}")
    return True


def generate_all_html(root_dir: pathlib.Path = OUTPUT_ROOT) -> None:
    """
    Generate HTML files for all episodes in the root directory.

    Args:
        root_dir: Root directory containing episode folders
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
    skip_count = 0
    fail_count = 0
    i = 0  # Initialize to avoid reference before assignment in KeyboardInterrupt

    try:
        for i, episode_dir in enumerate(episode_dirs, start=1):
            logger.info(f"\n{'='*70}")
            logger.info(f"Processing episode {i}/{len(episode_dirs)}: {episode_dir.name}")
            logger.info(f"{'='*70}")

            # Check if HTML already exists
            #html_file = episode_dir / "episode.html"
            #if html_file.exists() and html_file.stat().st_size > 0:
            #    logger.info(f"SKIP - HTML already exists")
            #    skip_count += 1
            #    continue

            # Generate HTML
            if generate_episode_html(episode_dir):
                success_count += 1
            else:
                fail_count += 1
    except KeyboardInterrupt:
        logger.warning("\nInterrupted by user during HTML generation")
        logger.info(f"Processed {i}/{len(episode_dirs)} episodes before interruption")

    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("HTML generation complete")
    logger.info("=" * 70)
    logger.info(f"Total episodes: {len(episode_dirs)}")
    logger.info(f"Successfully generated: {success_count}")
    logger.info(f"Already existed (skipped): {skip_count}")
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
            logger.info(f"\n{'='*70}")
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
    logger.info("\n" + "=" * 70)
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
        if not OUTPUT_ROOT.exists():
            logger.error(f"Episode directory does not exist: {OUTPUT_ROOT}")
            sys.exit(1)

        if not WHISPER_EXECUTABLE.exists():
            logger.error(f"Whisper executable not found: {WHISPER_EXECUTABLE}")
            logger.error("Please update WHISPER_PATH in the script configuration")
            #sys.exit(1)

        if not MODEL_FILE.exists():
            logger.error(f"Model file not found: {MODEL_FILE}")
            logger.error("Please update MODELS_PATH in the script configuration")
            #sys.exit(1)

        logger.info(f"Whisper executable: {WHISPER_EXECUTABLE}")
        logger.info(f"Model file: {MODEL_FILE}")
        logger.info(f"Threads: {THREADS}")
        logger.info(f"Episode directory: {OUTPUT_ROOT}")
        logger.info("=" * 70)

        # Get all episode directories
        episode_dirs = [d for d in OUTPUT_ROOT.iterdir() if d.is_dir()]
        episode_dirs.sort(reverse=True)
        logger.info(f"Found {len(episode_dirs)} episode directories")

        for i, episode_dir in enumerate(episode_dirs, start=1):
            logger.info(f"\n{'='*70}")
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
            else:
                if transcribe_file(media_file):
                    success_count += 1
                    # Generate AI summary after successful transcription
                    ai_summarize_episode(transcript_file)
                    generate_episode_keywords(episode_dir)
                    generate_episode_html(episode_dir)
                else:
                    fail_count += 1

            # Even if transcription exists, try to generate AI summary if missing
            ai_summarize_episode(transcript_file)
            generate_episode_keywords(episode_dir)
            generate_episode_html(episode_dir)

        # Summary
        logger.info("\n" + "=" * 70)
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
