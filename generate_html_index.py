#!/usr/bin/env python3
"""
generate_html_index.py

Creates an HTML index of episode directories.  By default the script
produces `index.html`.  If the optional flag ``--track_by_track`` is
given, only episodes whose `keywords.json` file contains the keyword
``track_by_track_review`` are returned and the output file defaults to
``track_by_track.html``.

Alongside the HTML, an RSS 2.0 podcast feed of the most recent episodes is
written to ``rnrgeek.rss`` (``track_by_track.rss`` in track-by-track mode);
pass ``--no-rss`` to skip it.  Feed metadata lives in the ``[rss]`` section of
`config.toml`.  Set ``site_base_url`` there (or pass ``--site-base-url``) to
the absolute URL the generated site is published under - without it the feed
has no ``<atom:link rel="self">`` and items link to each episode's canonical
URL rather than the generated ``episode.html`` pages.

The HTML is modern and responsive – 3‑line‑wide grid, subtle hover
effects, and a pleasant gray/white color palette.  No external
dependencies – just standard library modules.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from datetime import datetime, timezone
from email.utils import format_datetime
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
from urllib.parse import quote, unquote, urlsplit
from xml.sax.saxutils import escape as _sax_escape

from common import load_config


# RSS feed configuration - defaults may be overridden in config.toml
_RSS_CFG = load_config("rss")
_RSS_TITLE = _RSS_CFG.get("title", "The Rock and Roll Geek Show")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def list_episode_dirs(base_dir: Path) -> List[str]:
    """Return a sorted list of names of all non‑hidden sub‑directories inside `base_dir`."""
    try:
        entries = os.listdir(base_dir)
    except FileNotFoundError as exc:
        sys.stderr.write(f"Directory not found: {base_dir}\n")
        sys.exit(1)
    except PermissionError as exc:
        sys.stderr.write(f"Permission denied while reading: {base_dir}\n")
        sys.exit(1)

    dirs = sorted(
        name
        for name in entries
        if not name.startswith(".") and (base_dir / name).is_dir()
    )
    return dirs


def _load_key_words(json_path: Path) -> Optional[List[str]]:
    """Load the keyword list from `json_path`, if possible.
    Returns `None` on any error (missing file, JSON error, unexpected format).
    """
    try:
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    return [str(x) for x in data]


def filter_by_keyword(
    episode_dirs: Iterable[str], base_path: Path, keyword: str
) -> List[str]:
    """Return the subset of `episode_dirs` whose `keywords.json` contains `keyword`."""
    filtered: List[str] = []
    for ep in episode_dirs:
        json_path = base_path / ep / "keywords.json"
        if not json_path.is_file():
            continue
        keywords = _load_key_words(json_path)
        if keywords and keyword in keywords:
            filtered.append(ep)
    return filtered


def _load_episode_metadata(episode_dir: Path) -> Optional[dict]:
    """Load metadata.json from an episode directory, returning None on any error."""
    meta_path = episode_dir / "metadata.json"
    if not meta_path.is_file():
        return None
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# RSS feed
# --------------------------------------------------------------------------- #
ITUNES_NS = "http://www.itunes.com/dtds/podcast-1.0.dtd"

# Not every episode is an MP3 - a few are .m4a - and clients use the enclosure
# type to decide whether they can play a file at all.
_AUDIO_MIME_TYPES = {
    ".mp3": "audio/mpeg",
    ".m4a": "audio/x-m4a",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".wav": "audio/wav",
}

# Characters XML 1.0 cannot represent at all, even escaped.  Scraped WordPress
# descriptions occasionally carry one, and a single stray byte makes the whole
# feed unparseable for every aggregator, so they are dropped rather than escaped.
_ILLEGAL_XML_CHARS = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff" + chr(0xFFFE) + chr(0xFFFF) + "]"
)

_DATE_PREFIX = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _xml_escape(text: object) -> str:
    """Escape `text` for XML character data or a double-quoted attribute value."""
    return _sax_escape(
        _ILLEGAL_XML_CHARS.sub("", str(text)), {'"': "&quot;", "'": "&apos;"}
    )


def _url_join(base: str, *parts: str) -> str:
    """Join path `parts` onto `base`, percent-encoding each part individually.

    Episode directory names contain spaces and other characters that are not
    legal in a URI, so each path segment is encoded separately and the
    separators are added afterwards.
    """
    encoded = "/".join(quote(part, safe="") for part in parts)
    return f"{base.rstrip('/')}/{encoded}"


def _episode_datetime(dir_name: str) -> Optional[datetime]:
    """Publication date for an episode, from the ``YYYY-MM-DD`` directory prefix.

    The directory name is the authoritative date: `download_episodes.py` builds
    it from the episode's own publication date and treats any existing folder
    with the same date as the same episode.  Only 18 of the episodes carry a
    ``pubDate`` in their metadata, so reading it here would leave most items
    undated for no gain.

    Returns ``None`` when the prefix is missing or not a real date, so callers
    can omit ``<pubDate>`` instead of emitting an invalid empty one.
    """
    match = _DATE_PREFIX.match(dir_name)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y-%m-%d").replace(
            tzinfo=timezone.utc
        )
    except ValueError:
        return None


def _find_audio_file(episode_dir: Path) -> Optional[Path]:
    """Return the path to the first audio file found in the episode directory."""
    try:
        entries = sorted(episode_dir.iterdir())
    except OSError:
        return None
    for item in entries:
        if item.is_file() and item.suffix.lower() in _AUDIO_MIME_TYPES:
            return item
    return None


def _enclosure_type(enclosure_url: str) -> str:
    """MIME type for an enclosure, from its URL extension (query string ignored)."""
    suffix = Path(urlsplit(enclosure_url).path).suffix.lower()
    return _AUDIO_MIME_TYPES.get(suffix, "audio/mpeg")


def _enclosure_length(enclosure_url: str, audio_file: Optional[Path]) -> int:
    """Byte size to advertise for the enclosure, or 0 when it cannot be trusted.

    The enclosure URL normally points at Libsyn while the sized file is the
    local download, so the local size is only used when the two filenames agree.
    Publishing a stale size for a remotely re-uploaded or re-tagged file gives
    clients a wrong length to plan range requests and progress against.
    """
    if audio_file is None:
        return 0
    remote_name = unquote(Path(urlsplit(enclosure_url).path).name)
    if remote_name and remote_name != audio_file.name:
        return 0
    try:
        return audio_file.stat().st_size
    except OSError:
        return 0


def build_rss_feed(
    episode_dirs: Iterable[str],
    episode_dir: Path,
    *,
    title: str = "Rock and Roll Geek Show",
    description: str = "",
    link: str = "https://www.americanheartbreak.com/rnrgeekwp/",
    language: str = "en-us",
    author: str = "",
    owner_email: str = "",
    image_url: str = "",
    category: str = "Music",
    explicit: str = "false",
    episode_count: int = 40,
    site_base_url: str = "",
    feed_url: str = "",
) -> Tuple[str, int]:
    """Build an RSS 2.0 podcast feed in reverse-chronological order.

    For each episode directory, reads ``metadata.json`` to extract the episode
    title, publication date, description, MP3 URL (enclosure), and GUID.
    Episodes are sorted newest-first and limited to ``episode_count``.

    `site_base_url` is the absolute URL the generated site is published under
    (the public equivalent of the local output directory).  When it is set,
    item links point at the generated ``episode.html`` pages; otherwise they
    fall back to each episode's canonical URL from ``metadata.json``.  A feed
    element is omitted entirely rather than emitted empty whenever its value is
    unknown, since empty ``pubDate``/``guid``/``link`` elements are invalid.

    Returns the complete RSS XML string and the number of items in it.
    """

    # Collect episode data
    episodes = []
    for name in episode_dirs:
        ep_path = episode_dir / name
        meta = _load_episode_metadata(ep_path)
        if meta is None:
            continue

        ep_title = meta.get("name", name)
        description_text = meta.get("description", "")
        ep_url = meta.get("url", "")
        guid = meta.get("guid") or ep_url

        published = _episode_datetime(name)

        # Get enclosure URL from associatedMedia.contentUrl
        enclosure_url = ""
        associated_media = meta.get("associatedMedia", {})
        if isinstance(associated_media, dict):
            enclosure_url = associated_media.get("contentUrl", "")

        audio_file = _find_audio_file(ep_path)

        # With no URL in the metadata, fall back to the published copy of the
        # local audio - which is only addressable if we know the site's base URL.
        if not enclosure_url and audio_file is not None and site_base_url:
            enclosure_url = _url_join(site_base_url, "episodes", name, audio_file.name)

        if site_base_url:
            ep_link = _url_join(site_base_url, "episodes", name, "episode.html")
        else:
            ep_link = ep_url

        episodes.append(
            {
                "dir_name": name,
                "title": ep_title,
                "published": published,
                "description": description_text,
                "guid": guid,
                "link": ep_link,
                "enclosure_url": enclosure_url,
                "enclosure_type": _enclosure_type(enclosure_url),
                "enclosure_length": _enclosure_length(enclosure_url, audio_file),
            }
        )

    # Newest first.  Episodes whose date could not be determined sort last
    # rather than jumping to the top of the feed.
    _NO_DATE = datetime.min.replace(tzinfo=timezone.utc)
    episodes.sort(key=lambda ep: (ep["published"] or _NO_DATE, ep["dir_name"]), reverse=True)

    # Limit to episode_count
    episodes = episodes[:episode_count]

    # Build RSS XML with proper indentation
    lines = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append(
        '<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom"'
        f' xmlns:itunes="{ITUNES_NS}">'
    )
    lines.append("  <channel>")
    lines.append(f"    <title>{_xml_escape(title)}</title>")
    if link:
        lines.append(f"    <link>{_xml_escape(link)}</link>")
    lines.append(f"    <description>{_xml_escape(description or title)}</description>")
    if language:
        lines.append(f"    <language>{_xml_escape(language)}</language>")

    # Derive the build date from the newest episode rather than the wall clock,
    # so regenerating an unchanged set of episodes produces an identical file.
    newest = next((ep["published"] for ep in episodes if ep["published"]), None)
    if newest is not None:
        lines.append(f"    <lastBuildDate>{_xml_escape(format_datetime(newest))}</lastBuildDate>")

    # A self link has to be the absolute published URL; omit it if unknown.
    if feed_url:
        lines.append(
            f'    <atom:link href="{_xml_escape(feed_url)}" rel="self" type="application/rss+xml"/>'
        )

    if author:
        lines.append(f"    <itunes:author>{_xml_escape(author)}</itunes:author>")
    lines.append(f"    <itunes:summary>{_xml_escape(description or title)}</itunes:summary>")
    lines.append(f"    <itunes:explicit>{_xml_escape(explicit)}</itunes:explicit>")
    if category:
        lines.append(f'    <itunes:category text="{_xml_escape(category)}"/>')
    if image_url:
        lines.append(f'    <itunes:image href="{_xml_escape(image_url)}"/>')
    if author or owner_email:
        lines.append("    <itunes:owner>")
        if author:
            lines.append(f"      <itunes:name>{_xml_escape(author)}</itunes:name>")
        if owner_email:
            lines.append(f"      <itunes:email>{_xml_escape(owner_email)}</itunes:email>")
        lines.append("    </itunes:owner>")

    for ep in episodes:
        lines.append("    <item>")
        lines.append(f"      <title>{_xml_escape(ep['title'])}</title>")
        if ep["link"]:
            lines.append(f"      <link>{_xml_escape(ep['link'])}</link>")
        if ep["guid"]:
            # The GUIDs are WordPress "?p=1234" redirect stubs rather than the
            # item link, so they must not be advertised as permalinks.
            lines.append(
                f'      <guid isPermaLink="false">{_xml_escape(ep["guid"])}</guid>'
            )
        if ep["published"] is not None:
            lines.append(
                f"      <pubDate>{_xml_escape(format_datetime(ep['published']))}</pubDate>"
            )
        if ep["description"]:
            lines.append(
                f"      <description>{_xml_escape(ep['description'])}</description>"
            )
            lines.append(
                f"      <itunes:summary>{_xml_escape(ep['description'])}</itunes:summary>"
            )
        if ep["enclosure_url"]:
            enclosure_attr = f'      <enclosure url="{_xml_escape(ep["enclosure_url"])}"'
            if ep["enclosure_length"] > 0:
                enclosure_attr += f' length="{ep["enclosure_length"]}"'
            enclosure_attr += f' type="{_xml_escape(ep["enclosure_type"])}"/>'
            lines.append(enclosure_attr)
        lines.append("    </item>")

    lines.append("  </channel>")
    lines.append("</rss>")

    return "\n".join(lines), len(episodes)


def build_html(
    entries: Iterable[str],
    base_path: Path,
    *,
    title: str = "Rock and Roll Geek Show - Episode List",
    output_filename: str = "index.html",
    rss_link: Optional[str] = None,
    rss_title: Optional[str] = None,
) -> str:
    """Return the full HTML string."""
    # Build the optional RSS link element.  Its title names the *feed*, which
    # is not the same string as this page's title.
    rss_link_element = ""
    if rss_link:
        feed_title = html.escape(rss_title or title)
        rss_link_element = f'<link rel="alternate" type="application/rss+xml" title="{feed_title}" href="{html.escape(rss_link)}">\n'

    header = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
{rss_link_element}<style>
  body {{
    font-family: system-ui, sans-serif;
    background: #f4f4f9;
    margin: 0;
    padding: 2rem;
  }}
  h1 {{ color: #222; text-align: center; margin-bottom: 1.5rem; }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
    gap: 1rem;
  }}
  .card {{
    background: #fff;
    padding: 1.5rem;
    border-radius: 8px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.07);
    text-align: center;
  }}
  .card:hover {{
    transform: translateY(-4px);
    box-shadow: 0 8px 20px rgba(0,0,0,0.15);
    background: #e3f2fd;
  }}
  a {{ color: #0066cc; text-decoration: none; font-weight: 500; }}
  a:hover {{ text-decoration: none; color: #004494; }}

  /* Search styles */
  .search-container {{
    text-align: center;
    margin-bottom: 2rem;
    position: relative;
  }}
  #search-input {{
    width: 100%;
    max-width: 500px;
    padding: 0.75rem 1rem;
    font-size: 1rem;
    border: 2px solid #ccc;
    border-radius: 8px;
    outline: none;
    transition: border-color 0.2s;
  }}
  #search-input:focus {{
    border-color: #0066cc;
  }}
  #search-results {{
    position: absolute;
    top: 100%;
    left: 50%;
    transform: translateX(-50%);
    width: 90%;
    max-width: 500px;
    max-height: 400px;
    overflow-y: auto;
    background: #fff;
    border: 1px solid #ddd;
    border-radius: 8px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.15);
    z-index: 1000;
    display: none;
    margin-top: 4px;
  }}
  #search-results.active {{
    display: block;
  }}
  .search-result-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.75rem 1rem;
    border-bottom: 1px solid #eee;
  }}
  .search-result-row:last-child {{
    border-bottom: none;
  }}
  .search-result-item {{
    display: block;
    text-align: left;
    text-decoration: none;
    color: inherit;
    flex: 1;
    min-width: 0;
    cursor: pointer;
  }}
  .search-result-row:hover {{
    background: #e3f2fd;
  }}
  .search-result-title {{
    font-weight: 500;
    color: #0066cc;
    font-size: 0.9rem;
  }}
  .search-result-snippet {{
    color: #666;
    font-size: 0.8rem;
    margin-top: 4px;
  }}
  .search-no-results {{
    padding: 1rem;
    text-align: center;
    color: #999;
  }}
  .search-highlight {{
    background: #fff176;
    font-weight: bold;
  }}
  .search-copy-link {{
    display: inline-block;
    margin-left: 8px;
    vertical-align: middle;
    cursor: pointer;
    color: #999;
    font-size: 0.75rem;
    text-decoration: none;
    border: none;
    background: none;
    padding: 2px 4px;
    border-radius: 4px;
  }}
  .search-copy-link:hover {{
    color: #0066cc;
    background: #e3f2fd;
  }}
  .search-copy-link.copied {{
    color: #4caf50;
  }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<div class="search-container">
  <input type="text" id="search-input" placeholder="Search episodes..." autocomplete="off" />
  <div id="search-results"></div>
</div>
<div class="grid">
"""

    # Convert entries to list if it's an iterator
    entries_list = list(entries) if not isinstance(entries, list) else entries
    body = ""
    for name in reversed(entries_list):  # Reverse to show latest episodes first
        # Try to compute relative path, fall back to absolute if not possible
        try:
            rel_base = base_path.relative_to(Path.cwd())
            href = os.path.join(rel_base, name, "episode.html").replace("\\", "/")
        except ValueError:
            # base_path is not relative to cwd, use absolute path or just the name
            href = os.path.join(base_path, name, "episode.html").replace("\\", "/")

        body += f'  <a class="card" href="{html.escape(href)}">{html.escape(name)}</a>\n'

    footer = f"""</div>

<script>
(function() {{
  var episodes = [];
  var debounceTimer = null;
  var searchInput = document.getElementById('search-input');
  var resultsDiv = document.getElementById('search-results');
  var MAX_RESULTS = 200;

  // Load search index
  var indexReady = false;
  fetch('episodes_search.json')
    .then(function(r) {{ return r.json(); }})
    .then(function(data) {{
      episodes = data;
      indexReady = true;
    }})
    .catch(function(err) {{
      console.warn('Search index not available:', err);
      indexReady = true;
    }});

  function escapeHtml(s) {{
    return String(s).replace(/[&<>"']/g, function(c) {{
      return {{ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }}[c];
    }});
  }}

  function highlightText(text, query) {{
    if (!query) return escapeHtml(text.substring(0, 80));
    var idx = text.toLowerCase().indexOf(query.toLowerCase());
    if (idx === -1) return escapeHtml(text.substring(0, 80));
    var start = Math.max(0, idx - 30);
    var snippet = text.substring(start, start + 120);
    var before = snippet.substring(0, idx - start);
    var match = snippet.substring(idx - start, idx - start + query.length);
    var after = snippet.substring(idx - start + query.length);
    return (start > 0 ? '...' : '') + escapeHtml(before) + '<span class="search-highlight">' + escapeHtml(match) + '</span>' + escapeHtml(after) + (snippet.length >= 120 ? '...' : '');
  }}

  // Weighted score so curated keyword / title matches outrank incidental
  // transcript mentions. Returns 0 when the episode does not match at all.
  function scoreEpisode(ep, q) {{
    var score = 0;
    if (ep.id && ep.id.toLowerCase().indexOf(q) !== -1) score += 100;
    if (ep.kw && ep.kw.toLowerCase().indexOf(q) !== -1) score += 50;
    if (ep.text && ep.text.toLowerCase().indexOf(q) !== -1) score += 10;
    return score;
  }}

  // Prefer a transcript snippet; fall back to the matched keyword, then to the
  // start of whatever text is available.
  function buildSnippet(ep, query) {{
    var q = query.toLowerCase();
    if (ep.text && ep.text.toLowerCase().indexOf(q) !== -1) {{
      return highlightText(ep.text, query);
    }}
    if (ep.kw && ep.kw.toLowerCase().indexOf(q) !== -1) {{
      return 'Keywords: ' + highlightText(ep.kw, query);
    }}
    return escapeHtml((ep.text || ep.kw || '').substring(0, 80));
  }}

  function copyEpisodeLink(btn) {{
    var link = btn.getAttribute('data-link');
    var copySvg = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
    var checkSvg = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>';
    if (navigator.clipboard) {{
      navigator.clipboard.writeText(link).then(function() {{
        btn.innerHTML = checkSvg;
        btn.classList.add('copied');
        setTimeout(function() {{
          btn.innerHTML = copySvg;
          btn.classList.remove('copied');
        }}, 1500);
      }});
    }}
  }}

  function performSearch(query) {{
    if (!query || query.length < 2) {{
      resultsDiv.classList.remove('active');
      resultsDiv.innerHTML = '';
      return;
    }}
    var q = query.toLowerCase();
    var matches = [];
    for (var i = 0; i < episodes.length; i++) {{
      var ep = episodes[i];
      var score = scoreEpisode(ep, q);
      if (score > 0) matches.push({{ ep: ep, score: score }});
    }}
    // Highest score first; tie-break by id descending (newest episodes first).
    matches.sort(function(a, b) {{
      if (b.score !== a.score) return b.score - a.score;
      if (a.ep.id < b.ep.id) return 1;
      if (a.ep.id > b.ep.id) return -1;
      return 0;
    }});
    if (matches.length === 0) {{
      resultsDiv.innerHTML = '<div class="search-no-results">No episodes found</div>';
      resultsDiv.classList.add('active');
      return;
    }}
    var html = '';
    var limit = Math.min(matches.length, MAX_RESULTS);
    var encodedQuery = encodeURIComponent(query);
    for (var j = 0; j < limit; j++) {{
      var m = matches[j].ep;
      var snippet = buildSnippet(m, query);
      html += '<div class="search-result-row">';
      html += '<a class="search-result-item" href="' + escapeHtml(m.href) + '" target="_blank" rel="noopener">';
      html += '<div class="search-result-title">' + escapeHtml(m.id) + '</div>';
      html += '<div class="search-result-snippet">' + snippet + '</div>';
      html += '</a>';
      html += '<button class="search-copy-link" data-link="' + new URL(m.href, location.href).href + '" title="Copy episode link" onclick="copyEpisodeLink(this)">';
      html += '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
      html += '</button>';
      html += '</div>';
    }}
    resultsDiv.innerHTML = html;
    resultsDiv.classList.add('active');
  }}

  searchInput.addEventListener('input', function(e) {{
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(function() {{
      performSearch(e.target.value.trim());
    }}, 300);
  }});

  // Close results when clicking outside
  document.addEventListener('click', function(e) {{
    if (!e.target.closest('.search-container')) {{
      resultsDiv.classList.remove('active');
    }}
  }});

  // Close on Escape
  document.addEventListener('keydown', function(e) {{
    if (e.key === 'Escape') {{
      resultsDiv.classList.remove('active');
      searchInput.blur();
    }}
  }});

  // Handle URL fragment: prefill search and run query
  // Security: max 32 characters, alphanumeric and common punctuation only
  var MAX_QUERY_LENGTH = 32;
  var fragment = window.location.hash.replace(/^#/, '');
  if (fragment && fragment.length <= MAX_QUERY_LENGTH && /^[a-zA-Z0-9\\s\\-_.,!?'"()]+$/.test(fragment)) {{
    searchInput.value = fragment;
    // Wait for search index to load before running query
    function trySearch() {{
      if (indexReady) {{
        performSearch(fragment.trim());
      }} else {{
        setTimeout(trySearch, 50);
      }}
    }}
    trySearch();
  }}

  // Expose copyEpisodeLink globally for inline onclick handlers
  window.copyEpisodeLink = copyEpisodeLink;
}})();
</script>
</body>
</html>"""

    return header + body + footer


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate HTML index of episode directories."
    )
    parser.add_argument(
        "episodes_dir",
        nargs="?",  # Make it optional: 0 or 1 argument
        type=Path,
        default=Path("./episodes"),
        help="Path to the directory that contains episode subdirectories (default: ./episodes)",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output HTML filename (default: index.html or track_by_track.html)",
    )
    parser.add_argument(
        "--track_by_track",
        action="store_true",
        help='Include only episodes whose "keywords.json" contains "track_by_track_review"',
    )
    parser.add_argument(
        "--rss-output",
        help="Output RSS filename (default: public_html/rnrgeek.rss, or "
        "public_html/track_by_track.rss with --track_by_track)",
    )
    parser.add_argument(
        "--rss-episode-count",
        type=int,
        default=_RSS_CFG.get("episode_count", 40),
        help="Number of most recent episodes to include in the feed (default: %(default)s)",
    )
    parser.add_argument(
        "--site-base-url",
        default=_RSS_CFG.get("site_base_url", ""),
        help="Absolute URL the generated site is published under. Required for "
        "resolvable item/enclosure links and an <atom:link rel=\"self\">; "
        "without it, item links fall back to each episode's canonical URL.",
    )
    parser.add_argument(
        "--no-rss",
        action="store_true",
        help="Skip RSS feed generation",
    )
    args = parser.parse_args()

    episodes_dir = args.episodes_dir
    if not episodes_dir.is_dir():
        sys.stderr.write(f"Error: {episodes_dir} is not a directory.\n")
        sys.exit(1)

    # 1. Discover episode directories
    episode_dirs = list_episode_dirs(episodes_dir)

    # 2. Optionally filter by keyword
    if args.track_by_track:
        episode_dirs = filter_by_keyword(
            episode_dirs, episodes_dir, "track_by_track_review"
        )
        default_output = "public_html/track_by_track.html"
        # A separate feed file - sharing the default with the unfiltered run
        # would make whichever invocation runs second clobber the other's feed.
        default_rss_output = "public_html/track_by_track.rss"
        page_title = "Track-By-Track Review Episodes"
        feed_title = f"{_RSS_TITLE} - Track-By-Track Reviews"
    else:
        default_output = "public_html/index.html"
        default_rss_output = "public_html/rnrgeek.rss"
        page_title = "Rock and Roll Geek Show - Episode List"
        feed_title = _RSS_TITLE

    output_file = args.output or default_output
    rss_output = args.rss_output or default_rss_output

    # Where the feed lives relative to the HTML page, which is also its path
    # relative to the site root (site_base_url maps to the HTML output dir).
    try:
        html_dir = str(Path(output_file).parent) or "."
        rss_rel_path = os.path.relpath(rss_output, start=html_dir).replace("\\", "/")
    except ValueError:
        # Different drives on Windows - no relative path exists.
        rss_rel_path = Path(rss_output).name
    if rss_rel_path.startswith(".."):
        # Outside the published tree; the basename is the best guess available.
        rss_rel_path = Path(rss_output).name

    # The feed's absolute public URL.  The HTML <link rel="alternate">, the
    # feed's own <atom:link rel="self"> and its item links all have to agree.
    rss_public_url = (
        _url_join(args.site_base_url, *rss_rel_path.split("/"))
        if args.site_base_url
        else ""
    )

    # Link the feed from the HTML HEAD, absolute when the site URL is known.
    rss_link_for_html = None
    if not args.no_rss:
        rss_link_for_html = rss_public_url or rss_rel_path

    # 3. Build the HTML
    html_content = build_html(
        episode_dirs,
        episodes_dir,
        title=page_title,
        output_filename=output_file,
        rss_link=rss_link_for_html,
        rss_title=feed_title,
    )

    # 4. Write the HTML file
    try:
        out_parent = Path(output_file).parent
        if out_parent != Path("."):
            out_parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(html_content)
    except OSError as exc:
        sys.stderr.write(f"Could not write to {output_file}: {exc}\n")
        sys.exit(1)

    # 5. Generate RSS feed
    if not args.no_rss:
        site_base_url = args.site_base_url
        rss_content, rss_ep_count = build_rss_feed(
            episode_dirs,
            episodes_dir,
            title=feed_title,
            description=_RSS_CFG.get("description", ""),
            link=_RSS_CFG.get("link", "https://www.americanheartbreak.com/rnrgeekwp/"),
            language=_RSS_CFG.get("language", "en-us"),
            author=_RSS_CFG.get("author", ""),
            owner_email=_RSS_CFG.get("email", ""),
            image_url=_RSS_CFG.get("image_url", ""),
            category=_RSS_CFG.get("category", "Music"),
            explicit=_RSS_CFG.get("explicit", "false"),
            episode_count=args.rss_episode_count,
            site_base_url=site_base_url,
            feed_url=rss_public_url,
        )
        try:
            rss_parent = Path(rss_output).parent
            if rss_parent != Path("."):
                rss_parent.mkdir(parents=True, exist_ok=True)
            with open(rss_output, "w", encoding="utf-8") as f:
                f.write(rss_content)
        except OSError as exc:
            sys.stderr.write(f"Could not write to {rss_output}: {exc}\n")
            sys.exit(1)

        print(f"Generated {rss_output} with {rss_ep_count} episode(s).")
        if not site_base_url:
            sys.stderr.write(
                "Warning: no site base URL configured ([rss] site_base_url in "
                "config.toml or --site-base-url); the feed omits <atom:link "
                "rel=\"self\">, links to canonical episode URLs instead of the "
                "generated pages, and the HTML feed link stays relative.\n"
            )

    # 6. Summary
    count = len(episode_dirs)
    if count == 0:
        print(f"Warning: No episodes found for the requested criteria.")
    print(f"Generated {output_file} with {count} episode link{'s' if count != 1 else ''}.")


if __name__ == "__main__":
    main()
