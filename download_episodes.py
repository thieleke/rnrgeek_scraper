#!/usr/bin/env python3
"""
download_episodes.py
--------------------
Complete podcast episode download workflow for the Rock and Roll Geek Show archive.

The script supports two sources, selected automatically from BASE_URL:

* Podbean (BASE_URL host is www.podbean.com) - the HTML-scraping workflow below.
* Any other host (e.g. the WordPress RSS feed at
  https://www.americanheartbreak.com/rnrgeekwp/feed/) - the feed is parsed
  directly: each <item> yields a description.txt (converted from the HTML body),
  the enclosure audio file, and a metadata.json, saved to a folder named to match
  the Podbean layout ("YYYY-MM-DD - <Show Title>"). Because the RSS and Podbean
  titles may differ slightly, any existing episode folder with the same date is
  treated as a duplicate and is not downloaded again.

Podbean workflow:

1. Download podcast list pages from Podbean
   - Downloads all HTML pages (page001.html, page002.html, etc.)
   - Saves to output_podbean/ directory

2. Extract episode URLs from HTML page files
   - Parses each downloaded HTML page
   - Extracts episode links from <div id='episode-list-content'>
   - Writes all URLs to episode_links.json

3. Download each episode's metadata, description, and audio/video file
   - Fetches the episode page and extracts JSON-LD metadata
   - Saves metadata.json with full episode data
   - Saves description.txt with episode description (or "No Description" if empty)
   - Downloads the media file using the original filename from contentUrl

All HTTP requests use a randomized User-Agent header from a predefined pool to avoid detection.

Episode folder structure:
    episodes/<datePublished> - <episode-name>/
        metadata.json
        description.txt
        <original-media-filename>.mp3

The script automatically skips episodes that already exist with all required files (metadata, description, audio/video).

Configuration:
    - BASE_URL: Podbean podcast page URL
    - NUM_PAGES: Number of podcast list pages to download
    - PAGE_DELAY_IN_SEC: Delay between downloading list pages
    - DELAY_IN_SEC: Delay between downloading individual episodes
"""

import html
import json
import os
import pathlib
import random
import re
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from common import get_logger, load_config

logger = get_logger(__name__, 'output.log')

# Podcast page download configuration - defaults may be overridden in config.toml
_download_cfg = load_config("download")

# Podbean example: "https://www.podbean.com/podcast-detail/7sk5c-20d9d/The-Rock-and-Roll-Geek-Show-Podcast?page="
BASE_URL = _download_cfg.get("base_url", "https://www.americanheartbreak.com/rnrgeekwp/feed/")
NUM_PAGES = _download_cfg.get("num_pages", 10)  # number of Podbean list pages to download
PAGE_DELAY_IN_SEC = _download_cfg.get("page_delay_sec", 1)  # delay between downloading podcast list pages

# When BASE_URL points at this host the Podbean HTML-scraping workflow is used;
# any other host is treated as an RSS feed and parsed directly.
PODBEAN_HOST = "www.podbean.com"

# Maximum number of RSS <item>s to parse per run (feeds may contain hundreds).
# Items are processed newest-first, so this keeps the most recent episodes.
MAX_RSS_EPISODES = _download_cfg.get("max_rss_episodes", 10)

# XML namespace for the WordPress feed's full-body <content:encoded> element.
CONTENT_NS = "{http://purl.org/rss/1.0/modules/content/}"

# Episode link extraction configuration
DEFAULT_INPUT_DIR = pathlib.Path("./output_podbean")
FILE_TEMPLATE = "page{num:03}.html"   # e.g. page001.html, page002.html

# Episode download configuration
INPUT_JSON   = pathlib.Path("episode_links.json")  # list of page URLs
OUTPUT_ROOT  = pathlib.Path("episodes")            # top-level folder
DELAY_IN_SEC = _download_cfg.get("episode_delay_sec", 0.5)  # pause between episode downloads
HTTP_TIMEOUT = 30                                  # timeout for HTTP requests in seconds

# User-Agent pool - randomize to avoid detection
USER_AGENTS = [
    # Chrome on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    # Chrome on macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    # Firefox on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
    # Firefox on macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:121.0) Gecko/20100101 Firefox/121.0",
    # Safari on macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15",
    # Edge on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 Edg/120.0.0.0",
    # Chrome on Linux
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    # Firefox on Linux
    "Mozilla/5.0 (X11; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0",
    # Opera on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 OPR/106.0.0.0",
    # Brave on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 Brave/120.0.0.0"
]


def get_random_user_agent() -> str:
    """Return a random user agent from the pool."""
    return random.choice(USER_AGENTS)


def download_podcast_pages(base_url: str, num_pages: int, output_dir: pathlib.Path, delay: float = 1.0) -> None:
    """
    Download all podcast list pages from Podbean.

    Args:
        base_url: Base URL with page parameter (e.g., "...?page=")
        num_pages: Number of pages to download
        output_dir: Directory to save downloaded HTML files
        delay: Seconds to wait between requests (default: 1.0)
    """
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Downloading {num_pages} podcast list pages...")

    for page_num in range(1, num_pages + 1):
        file_path = output_dir / FILE_TEMPLATE.format(num=page_num)
        url = f"{base_url}{page_num}"

        logger.info(f"Downloading page {page_num}/{num_pages} -> {file_path.name}")

        try:
            headers = {"User-Agent": get_random_user_agent()}
            resp = requests.get(url, headers=headers, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(resp.text)

        except Exception as exc:
            logger.error(f"Failed to download page {page_num}: {exc}")
            continue

        # Delay between requests (skip delay on last page)
        if page_num < num_pages and delay > 0:
            time.sleep(delay)

    logger.info(f"All {num_pages} pages downloaded to '{output_dir}'")


def extract_links_from_file(file_path: pathlib.Path) -> list[str]:
    """Return a list of URLs found inside <div id='episode-list-content'>."""
    if not file_path.is_file():
        logger.warning(f"Missing file: {file_path}")
        return []

    try:
        with file_path.open(encoding="utf-8") as fh:
            html = fh.read()
    except Exception as exc:
        logger.error(f"Could not read {file_path}: {exc}")
        return []

    soup = BeautifulSoup(html, "lxml")
    container = soup.find("div", id="episode-list-content")
    if not container:
        logger.warning(f'<div id="episode-list-content"> not found in {file_path}')
        return []

    # Grab every <a> inside that div which has a href attribute.
    return [a["href"] for a in container.find_all("a", href=True)]


def collect_episode_urls(input_dir: pathlib.Path, output_file: pathlib.Path) -> None:
    """Collect all episode URLs from HTML page files and write them to a JSON file."""
    all_links: list[str] = []
    page_num = 1

    while True:
        file_path = input_dir / FILE_TEMPLATE.format(num=page_num)

        # Stop if the page file doesn't exist
        if not file_path.is_file():
            logger.info(f"No more pages found (stopped at page{page_num:03}.html)")
            break

        page_links = extract_links_from_file(file_path)
        if page_links:
            logger.info(f"{len(page_links)} links collected from {file_path.name}")
            all_links.extend(page_links)

        page_num += 1

    logger.info(f"{len(all_links)} total links found across {page_num - 1} pages.")

    # Remove duplicates - same episode might appear on multiple pages
    unique_links = list(dict.fromkeys(all_links))  # Preserves order, removes duplicates
    if len(unique_links) < len(all_links):
        logger.info(f"Removed {len(all_links) - len(unique_links)} duplicate URLs")

    # Write output as JSON - a plain array
    try:
        with output_file.open("w", encoding="utf-8") as out:
            json.dump(unique_links, out, ensure_ascii=False, indent=2)
        logger.info(f"{len(unique_links)} unique links written to {output_file}")
    except Exception as exc:
        logger.error(f"Could not write to {output_file}: {exc}")


# Windows refuses these device names for a file or directory, with or without
# an extension, even though POSIX allows them.
_WINDOWS_RESERVED_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL"]
    + [f"COM{i}" for i in range(10)]
    + [f"LPT{i}" for i in range(10)]
)


def sanitize_name(name: str, max_length: int = 250) -> str:
    """
    Replace every character that is unsafe for a file name with an
    underscore, keep only ASCII letters, digits, hyphens, underscores, and spaces.
    Remove all unicode and non-filename safe characters.
    Collapse multiple spaces or underscores into a single space,
    and trim surrounding whitespace.
    Limit the result to max_length characters (default 250).

    The result is safe as a single path component on Windows, macOS, and Linux:
    no path separators, no characters Windows forbids, no reserved device name,
    and no leading or trailing dot or space.
    """
    import unicodedata
    name = name.strip()
    # Normalize unicode to NFKD and encode to ASCII, ignoring non-ASCII
    name = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode('ascii')
    # Replace any character not safe for filenames with underscore.  Both path
    # separators are in there: a title like "AC/DC Show Review" used to survive
    # as-is and turn the episode folder into a nested directory.
    name = re.sub(r'[^A-Za-z0-9_\- ]+', "_", name)
    # Collapse multiple spaces or underscores into a single space
    name = re.sub(r"[_\s]+", " ", name)
    name = name.strip() or "episode"
    # Truncate to max_length if needed
    if len(name) > max_length:
        name = name[:max_length].rstrip()
    # Every reserved name is short enough that this cannot exceed max_length.
    if name.upper() in _WINDOWS_RESERVED_NAMES:
        name = f"{name}_"
    return name


def filename_from_contenturl(url: str, max_length: int = 250) -> str:
    """
    Given a contentUrl (e.g.
    https://traffic.libsyn.com/secure/rockandrollgeek/RnRGeekShow_1033.mp3?dest-id=115736)
    return a safe file name:  RnRGeekShow_1033.mp3
    Limit the total filename to max_length characters (default 250) while preserving the extension.
    """
    parsed = urlparse(url)
    base = pathlib.Path(parsed.path).name  # e.g. RnRGeekShow_1033.mp3

    # Keep the extension, but sanitize only the stem
    stem, ext = os.path.splitext(base)

    # The extension comes straight off the URL path, so it needs sanitizing
    # too - keep the dot, underscore anything unsafe.
    ext = re.sub(r"[^A-Za-z0-9.]+", "_", ext)

    # Calculate how much space we have for the stem (reserve space for extension)
    available_length = max_length - len(ext)

    # Sanitize the stem without length limit first, then truncate
    safe_stem = sanitize_name(stem, max_length=available_length).replace(' ', '_').strip()

    # Build the final filename
    result = f"{safe_stem}{ext}"

    return result


def episode_already_exists(episode_dir: pathlib.Path) -> bool:
    """
    Check if the episode directory exists and contains:
    - metadata.json (valid JSON)
    - description.txt (non-empty)
    - at least one audio/video file (.mp3, .m4a, .wav, etc.)
    """
    if not episode_dir.exists():
        return False

    # Check for metadata.json
    metadata_file = episode_dir / "metadata.json"
    if not metadata_file.is_file():
        return False
    try:
        with open(metadata_file, encoding="utf-8") as f:
            json.load(f)
    except (OSError, json.JSONDecodeError):
        logger.exception(f"Invalid JSON in {metadata_file}")
        return False

    # Check for description.txt
    desc_file = episode_dir / "description.txt"
    if not desc_file.is_file():
        return False

    # Check for at least one audio/video file
    audio_extensions = {".mp3", ".m4a", ".mp4", ".wav", ".ogg", ".flac", ".aac", ".webm", ".mov", ".avi"}
    has_audio = any(
        f.suffix.lower() in audio_extensions
        for f in episode_dir.iterdir()
        if f.is_file()
    )

    return has_audio


def download_file(url: str, destination: pathlib.Path) -> None:
    """
    Stream-download *url* and write it to *destination*.

    The data is written to a temporary "<name>.part" file that is renamed to
    *destination* only after the download completes (and matches the server's
    Content-Length, when provided). This way an interrupted download never
    leaves a truncated media file that episode_already_exists() would treat
    as a finished episode.

    Raises RuntimeError on network problems or an incomplete download.
    """
    headers = {"User-Agent": get_random_user_agent()}
    temp_destination = destination.with_name(destination.name + ".part")
    try:
        with requests.get(url, headers=headers, stream=True, timeout=HTTP_TIMEOUT) as resp:
            resp.raise_for_status()
            expected_size = int(resp.headers.get("Content-Length") or 0)
            with open(temp_destination, "wb") as outf:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        outf.write(chunk)
        actual_size = temp_destination.stat().st_size
        if expected_size and actual_size != expected_size:
            raise RuntimeError(f"Incomplete download: got {actual_size} of {expected_size} bytes")
        temp_destination.replace(destination)
    except Exception as exc:
        temp_destination.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download {url}: {exc}") from exc


def process_episode(page_url: str, root_dir: pathlib.Path) -> None:
    """Download page, parse its JSON, and save all artefacts."""
    logger.info(f"Processing: {page_url}")

    # 1. Grab the episode page
    headers = {"User-Agent": get_random_user_agent()}
    try:
        resp = requests.get(page_url, headers=headers, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        html = resp.text
    except Exception as exc:
        logger.warning(f"Failed to fetch {page_url}: {exc}")
        return

    # 2. Find the JSON script
    soup = BeautifulSoup(html, "lxml")
    script_tag = soup.find("script", type="application/ld+json")
    if not script_tag:
        logger.warning(f"No <script type='application/ld+json'> in {page_url}")
        return

    try:
        js_text = (script_tag.string or script_tag.text or "").strip()
        data = json.loads(js_text)
    except Exception as exc:
        logger.warning(f"JSON error in {page_url}: {exc}")
        return

    # 3. Pull fields we care about
    name         = (data.get("name") or "").strip()
    description  = (data.get("description") or "").strip()
    content_url  = data.get("associatedMedia", {}).get("contentUrl")
    date_publish = data.get("datePublished")

    # Replace empty description with "No Description"
    if not description:
        description = "No Description"

    if not (name and content_url and date_publish):
        logger.warning(f"Missing required fields in {page_url}")
        return

    # 4. Folder name (date + safe episode name)
    raw_folder_name = f"{date_publish} - {name}"
    folder_name     = sanitize_name(raw_folder_name)
    episode_dir     = root_dir / folder_name

    # Check if episode already exists with all required files
    if episode_already_exists(episode_dir):
        logger.info(f"SKIP - Episode already exists: {episode_dir.name}")
        return
    else:
        logger.info(f"Downloading episode assets to folder: {episode_dir.name}")

    episode_dir.mkdir(parents=True, exist_ok=True)

    # 5. Write metadata.json (full dump)
    metadata_file = episode_dir / "metadata.json"
    try:
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.warning(f"Could not write metadata to {metadata_file}: {exc}")

    # 6. Write description.txt
    desc_file = episode_dir / "description.txt"
    try:
        with open(desc_file, "w", encoding="utf-8") as f:
            f.write(description)
    except Exception as exc:
        logger.warning(f"Could not write description to {desc_file}: {exc}")

    # 7. Download media using the original filename from contentUrl
    mp3_name   = filename_from_contenturl(content_url)
    media_file = episode_dir / mp3_name

    try:
        download_file(content_url, media_file)
        logger.info(f"Media saved to {media_file}")
    except Exception as exc:
        logger.exception(f"Media download failed for {content_url}: {exc}")


def is_podbean_feed(url: str) -> bool:
    """Return True when *url* points at the Podbean host (HTML-scraping workflow)."""
    return (urlparse(url).hostname or "").lower() == PODBEAN_HOST


def html_to_text(html_content: str) -> str:
    """
    Convert an RSS item's HTML body (``content:encoded`` or ``description``) into
    the plain, lightly-formatted text used for description.txt, reproducing the
    layout of the existing Podbean episode descriptions.

    Rules (derived from the Podbean descriptions):
      * ``<iframe>``/``<script>`` blocks (embedded players) are dropped entirely.
      * ``<br>`` becomes a single line break, absorbing any whitespace that
        immediately follows it (e.g. the feed's pretty-printing newline).
      * Whitespace that merely separates block tags in the source collapses to a
        single line break; tags with no whitespace between them stay joined.
      * Other inline whitespace (e.g. Apple-converted-space spans) is preserved.
      * The ``&nbsp;`` entity is rendered as an ordinary space; literal non-breaking
        spaces already present in the text are left untouched.
      * Remaining HTML entities are decoded last.
    """
    text = html_content or ""

    # Drop embedded players / scripts.
    text = re.sub(r"<iframe\b[^>]*>.*?</iframe>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<script\b[^>]*>.*?</script>", "", text, flags=re.IGNORECASE | re.DOTALL)

    # <br> -> a forced line break, consuming any trailing whitespace (including
    # the source newline that usually follows it in the feed).
    forced_break = "\x00"
    text = re.sub(r"<br\s*/?>\s*", forced_break, text, flags=re.IGNORECASE)

    # Remove every remaining tag, keeping the literal whitespace between tags so
    # block boundaries can still be detected below.
    text = re.sub(r"<[^>]+>", "", text)

    # Source newlines (plus following indentation) between blocks collapse to one
    # line break; any inline spaces before the newline are preserved.
    text = re.sub(r"\r?\n[ \t\r\n]*", "\n", text)

    # Apply the forced <br> breaks.
    text = text.replace(forced_break, "\n")

    # &nbsp; renders as a plain space; other entities decode normally.
    text = re.sub(r"&nbsp;", " ", text, flags=re.IGNORECASE)
    text = html.unescape(text)

    # Never more than one blank line; trim leading/trailing blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def existing_episode_for_date(root_dir: pathlib.Path, date_published: str) -> pathlib.Path | None:
    """
    Return an existing episode folder whose name starts with *date_published*
    (``YYYY-MM-DD``), or None. Used to treat same-date folders as duplicates even
    when the RSS and Podbean titles differ slightly.
    """
    if not root_dir.exists():
        return None
    for child in root_dir.iterdir():
        if child.is_dir() and child.name.startswith(date_published):
            return child
    return None


def process_rss_item(item: ET.Element, root_dir: pathlib.Path) -> None:
    """Save description.txt, metadata.json, and the enclosure audio for one feed <item>."""
    title    = html.unescape((item.findtext("title") or "").strip())
    link     = (item.findtext("link") or "").strip()
    guid     = (item.findtext("guid") or "").strip()
    pub_raw  = (item.findtext("pubDate") or "").strip()

    enclosure   = item.find("enclosure")
    content_url = enclosure.get("url") if enclosure is not None else None

    # Prefer the full <content:encoded> body; fall back to the (often truncated)
    # <description> excerpt if it is missing.
    body = item.findtext(CONTENT_NS + "encoded") or item.findtext("description") or ""

    if not (title and content_url and pub_raw):
        logger.warning(f"Missing required fields in item: {title or link or guid or '<unknown>'}")
        return

    try:
        date_published = parsedate_to_datetime(pub_raw).strftime("%Y-%m-%d")
    except Exception as exc:
        logger.warning(f"Could not parse pubDate '{pub_raw}' for '{title}': {exc}")
        return

    # Any existing folder for this date is the same episode - skip it.
    existing = existing_episode_for_date(root_dir, date_published)
    if existing is not None:
        logger.info(f"SKIP - Episode for {date_published} already exists: {existing.name}")
        return

    description = html_to_text(body) or "No Description"

    # Folder name (date + safe episode title), matching the Podbean layout.
    folder_name = sanitize_name(f"{date_published} - {title}")
    episode_dir = root_dir / folder_name
    logger.info(f"Downloading episode assets to folder: {episode_dir.name}")
    episode_dir.mkdir(parents=True, exist_ok=True)

    # metadata.json - same key shape as the Podbean (JSON-LD) path so the rest of
    # the tooling (episode_already_exists, get_downloaded_urls) keeps working.
    metadata = {
        "@context": "http://schema.org",
        "@type": "PodcastEpisode",
        "url": link or guid,
        "name": title,
        "datePublished": date_published,
        "description": description,
        "associatedMedia": {
            "@type": "MediaObject",
            "contentUrl": content_url,
        },
        "guid": guid,
        "pubDate": pub_raw,
    }
    metadata_file = episode_dir / "metadata.json"
    try:
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.warning(f"Could not write metadata to {metadata_file}: {exc}")

    desc_file = episode_dir / "description.txt"
    try:
        with open(desc_file, "w", encoding="utf-8") as f:
            f.write(description)
    except Exception as exc:
        logger.warning(f"Could not write description to {desc_file}: {exc}")

    # Download the enclosure using its original filename.
    media_name = filename_from_contenturl(content_url)
    media_file = episode_dir / media_name
    try:
        download_file(content_url, media_file)
        logger.info(f"Media saved to {media_file}")
    except Exception as exc:
        logger.exception(f"Media download failed for {content_url}: {exc}")


def download_rss_episodes(feed_url: str, root_dir: pathlib.Path, delay: float = DELAY_IN_SEC,
                          max_episodes: int = MAX_RSS_EPISODES) -> None:
    """
    Fetch the RSS feed at *feed_url*, then save up to *max_episodes* <item>s as
    episode folders. Items are taken in feed order (newest first); a non-positive
    *max_episodes* means no limit.
    """
    logger.info(f"Fetching RSS feed: {feed_url}")
    headers = {"User-Agent": get_random_user_agent()}
    try:
        resp = requests.get(feed_url, headers=headers, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        feed_xml = resp.content  # bytes - let ElementTree honor the XML encoding declaration
    except Exception as exc:
        logger.error(f"Failed to fetch RSS feed {feed_url}: {exc}")
        return

    try:
        root = ET.fromstring(feed_xml)
    except ET.ParseError as exc:
        logger.error(f"Could not parse RSS feed {feed_url}: {exc}")
        return

    channel = root.find("channel")
    items = channel.findall("item") if channel is not None else []
    total = len(items)
    if max_episodes > 0 and total > max_episodes:
        logger.info(f"Found {total} item(s) in feed; limiting to the first {max_episodes}")
        items = items[:max_episodes]
    else:
        logger.info(f"Found {total} item(s) in feed")

    root_dir.mkdir(parents=True, exist_ok=True)

    for i, item in enumerate(items, start=1):
        logger.info(f"{'='*70}")
        logger.info(f"Episode {i}/{len(items)}")
        logger.info(f"{'='*70}")
        process_rss_item(item, root_dir)
        if delay > 0:
            time.sleep(delay)


def get_downloaded_urls(root_dir: pathlib.Path) -> set[str]:
    """
    Scan the output directory for already downloaded episodes and return a set of their URLs.

    Args:
        root_dir: The root directory where episode folders are stored (e.g., "Episodes").

    Returns:
        A set of URLs corresponding to already downloaded episodes.
    """
    downloaded_urls = list()
    if not root_dir.exists():
        return set(downloaded_urls)

    logger.info(f"Scanning for already downloaded episodes in '{root_dir}'...")
    for episode_dir in root_dir.iterdir():
        if not episode_dir.is_dir():
            logger.warning(f"Skipping non-directory item: {episode_dir}")
            continue

        metadata_file = episode_dir / "metadata.json"
        if not metadata_file.is_file():
            logger.warning(f"Missing metadata.json in {episode_dir}, skipping.")
            continue

        try:
            with metadata_file.open(encoding="utf-8") as f:
                data = json.load(f)

            # The 'url' in the JSON-LD is the download link for the episode
            episode_url = data.get("url")
            if episode_url:
                downloaded_urls.append(episode_url)
            else:
                logger.warning(f"Skipping episode url: {episode_url}")
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(f"Could not read or parse metadata file {metadata_file}: {exc}")
            continue

    if len(set(downloaded_urls)) != len(downloaded_urls):
        logger.warning("Duplicate URLs found among downloaded episodes.")

    logger.info(f"Found {len(set(downloaded_urls))} previously downloaded episodes.")
    return set(downloaded_urls)


def main() -> None:
    """
    Complete workflow.

    When BASE_URL is not the Podbean host it is treated as an RSS feed and parsed
    directly. Otherwise the Podbean HTML-scraping workflow runs:
    1. Download podcast list pages from Podbean
    2. Extract episode URLs from downloaded pages
    3. Download each episode's metadata, description, and audio file
    """
    if not is_podbean_feed(BASE_URL):
        logger.info("=" * 70)
        logger.info("RSS MODE: parsing feed and downloading episodes")
        logger.info("=" * 70)
        download_rss_episodes(BASE_URL, OUTPUT_ROOT)
        logger.info("=" * 70)
        logger.info("COMPLETE: All episodes processed")
        logger.info("=" * 70)
        return

    # Step 1: Download podcast list pages from Podbean
    logger.info("=" * 70)
    logger.info("STEP 1: Downloading podcast list pages from Podbean")
    logger.info("=" * 70)
    download_podcast_pages(BASE_URL, NUM_PAGES, DEFAULT_INPUT_DIR, PAGE_DELAY_IN_SEC)

    # Step 2: Collect episode URLs from HTML pages and generate episode_links.json
    logger.info("=" * 70)
    logger.info("STEP 2: Extracting episode URLs from downloaded pages")
    logger.info("=" * 70)
    collect_episode_urls(DEFAULT_INPUT_DIR, INPUT_JSON)

    # Step 3: Load the list of URLs
    logger.info("=" * 70)
    logger.info("STEP 3: Downloading episodes")
    logger.info("=" * 70)
    try:
        with open(INPUT_JSON, encoding="utf-8") as f:
            urls = json.load(f)
    except Exception as exc:
        logger.error(f"Cannot read {INPUT_JSON}: {exc}")
        return

    if not isinstance(urls, list):
        logger.error(f"{INPUT_JSON} must contain a JSON array of URLs")
        return

    # Scan for already downloaded episodes and filter them out
    downloaded_urls = get_downloaded_urls(OUTPUT_ROOT)

    # Create a dictionary mapping the unique ID to the correct canonical URL
    url_map = {re.search(r'dir-[a-z0-9]+-[a-z0-9]+', url).group(0): url for url in urls if re.search(r'dir-[a-z0-9]+-[a-z0-9]+', url)}

    # Get the set of IDs that have already been downloaded
    downloaded_ids = {re.search(r'dir-[a-z0-9]+-[a-z0-9]+', url).group(0) for url in downloaded_urls if re.search(r'dir-[a-z0-9]+-[a-z0-9]+', url)}

    # Determine the IDs of episodes that need to be processed
    ids_to_process = set(url_map.keys()) - downloaded_ids

    # Build the list of URLs to process using the correct canonical URLs from the map
    urls_to_process = [url_map[id] for id in ids_to_process]

    original_url_count = len(url_map)
    removed_count = original_url_count - len(urls_to_process)

    if removed_count > 0:
        logger.info(f"Removed {removed_count} already downloaded episodes from the queue.")

    if not urls_to_process:
        logger.info("All episodes have already been downloaded. Nothing to do.")
        return

    # Randomize the order of URLs to make download pattern less predictable
    random.shuffle(urls_to_process)
    logger.info(f"Randomized {len(urls_to_process)} episode URLs for processing")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for i, url in enumerate(urls_to_process, start=1):
        logger.info(f"{'='*70}")
        logger.info(f"Episode {i}/{len(urls_to_process)}")
        logger.info(f"{'='*70}")
        process_episode(url, OUTPUT_ROOT)
        time.sleep(DELAY_IN_SEC)

    logger.info("=" * 70)
    logger.info("COMPLETE: All episodes processed")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
