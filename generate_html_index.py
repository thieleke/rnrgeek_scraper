#!/usr/bin/env python3
"""
generate_index.py

Creates an HTML index of episode directories.  By default the script
produces `index.html`.  If the optional flag ``--track_by_track`` is
given, only episodes whose `keywords.json` file contains the keyword
``track_by_track_review`` are returned and the output file defaults to
``track_by_track.html``.

The HTML is modern and responsive – 3‑line‑wide grid, subtle hover
effects, and a pleasant gray/white color palette.  No external
dependencies – just standard library modules.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional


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


def build_html(
    entries: Iterable[str],
    base_path: Path,
    *,
    title: str = "Rock and Roll Geek Show - Episode List",
    output_filename: str = "index.html",
) -> str:
    """Return the full HTML string."""
    header = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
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
  .search-result-item {{
    padding: 0.75rem 1rem;
    border-bottom: 1px solid #eee;
    cursor: pointer;
  }}
  .search-result-item:last-child {{
    border-bottom: none;
  }}
  .search-result-item:hover {{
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

        body += f'  <a class="card" href="{href}">{html.escape(name)}</a>\n'

    footer = """</div>

<script>
(function() {{
  var episodes = [];
  var debounceTimer = null;
  var searchInput = document.getElementById('search-input');
  var resultsDiv = document.getElementById('search-results');
  var MAX_RESULTS = 20;

  // Load search index
  fetch('episodes_search.json')
    .then(function(r) {{ return r.json(); }})
    .then(function(data) {{
      episodes = data;
    }})
    .catch(function(err) {{
      console.warn('Search index not available:', err);
    }});

  function highlightText(text, query) {{
    if (!query) return text.substring(0, 80);
    var idx = text.toLowerCase().indexOf(query.toLowerCase());
    if (idx === -1) return text.substring(0, 80);
    var start = Math.max(0, idx - 30);
    var snippet = text.substring(start, start + 120);
    var before = snippet.substring(0, idx - start);
    var match = snippet.substring(idx - start, idx - start + query.length);
    var after = snippet.substring(idx - start + query.length);
    return (start > 0 ? '...' : '') + before + '<span class="search-highlight">' + match + '</span>' + after + (snippet.length >= 120 ? '...' : '');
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
      if (ep.text.toLowerCase().indexOf(q) !== -1 || ep.id.toLowerCase().indexOf(q) !== -1) {{
        matches.push(ep);
        if (matches.length >= MAX_RESULTS) break;
      }}
    }}
    if (matches.length === 0) {{
      resultsDiv.innerHTML = '<div class="search-no-results">No episodes found</div>';
      resultsDiv.classList.add('active');
      return;
    }}
    var html = '';
    for (var j = 0; j < matches.length; j++) {{
      var m = matches[j];
      var snippet = highlightText(m.text, query);
      html += '<a class="search-result-item" href="' + m.href + '">';
      html += '<div class="search-result-title">' + m.id + '</div>';
      html += '<div class="search-result-snippet">' + snippet + '</div>';
      html += '</a>';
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
        default_output = "track_by_track.html"
        page_title = "Track‑By‑Track Review Episodes"
    else:
        default_output = "index.html"
        page_title = "Rock and Roll Geek Show - Episode List"

    output_file = args.output or default_output

    # 3. Build the HTML
    html_content = build_html(
        episode_dirs,
        episodes_dir,
        title=page_title,
        output_filename=output_file,
    )

    # 4. Write the file
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(html_content)
    except OSError as exc:
        sys.stderr.write(f"Could not write to {output_file}: {exc}\n")
        sys.exit(1)

    # 5. Summary
    count = len(episode_dirs)
    if count == 0:
        print(f"Warning: No episodes found for the requested criteria.")
    print(f"Generated {output_file} with {count} episode link{'s' if count != 1 else ''}.")


if __name__ == "__main__":
    main()
