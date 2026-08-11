# Rock and Roll Geek Show — Processing Runbook

This runbook documents the complete end-to-end pipeline for downloading podcast episodes, transcribing audio, generating AI-powered content, building HTML pages, and enabling full-text search.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Prerequisites](#2-prerequisites)
3. [Pipeline Stages](#3-pipeline-stages)
   - [Stage 1: Download Episodes](#stage-1-download-episodes)
   - [Stage 2: Transcribe & Generate AI Content](#stage-2-transcribe--generate-ai-content)
   - [Stage 3: Generate Episode HTML Pages](#stage-3-generate-episode-html-pages)
   - [Stage 4: Generate HTML Index](#stage-4-generate-html-index)
   - [Stage 5: Build Search Index](#stage-5-build-search-index)
   - [Stage 6: Generate Keyword Heatmap](#stage-6-generate-keyword-heatmap)
4. [Episode Directory Structure](#4-episode-directory-structure)
5. [Configuration Reference](#5-configuration-reference)
6. [Troubleshooting](#6-troubleshooting)
7. [Quick Reference](#7-quick-reference)

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        PIPELINE OVERVIEW                                │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  RSS Feed / Podbean                                                      │
│       │                                                                 │
│       ▼                                                                 │
│  ┌──────────────────┐                                                   │
│  │ download_episodes │  Fetch episodes, metadata, descriptions, audio   │
│  └────────┬─────────┘                                                   │
│           │                                                             │
│           ▼                                                             │
│  episodes/                                                               │
│  └── YYYY-MM-DD - Episode Name/                                         │
│       ├── metadata.json                                                  │
│       ├── description.txt                                                │
│       └── audio.mp3                                                      │
│           │                                                             │
│           ▼                                                             │
│  ┌──────────────────┐                                                   │
│  │transcribe_episodes│  Transcribe audio → Generate AI summary +        │
│  └────────┬─────────┘  keywords using LLM API                          │
│           │                                                             │
│           ▼                                                             │
│  episodes/                                                               │
│  └── YYYY-MM-DD - Episode Name/                                         │
│       ├── metadata.json                                                  │
│       ├── description.txt                                                │
│       ├── audio.mp3                                                      │
│       ├── audio.txt          ← Whisper transcription                    │
│       ├── ai_show_summary.md ← LLM-generated summary                   │
│       └── keywords.json        ← LLM-generated keyword list             │
│           │                                                             │
│           ▼                                                             │
│  ┌──────────────────────┐                                              │
│  │ generate_episodes_html│  Build styled episode.html per episode      │
│  └────────┬─────────────┘                                              │
│           │                                                             │
│           ▼                                                             │
│  episodes/                                                               │
│  └── YYYY-MM-DD - Episode Name/                                         │
│       └── episode.html           ← Styled HTML page                    │
│           │                                                             │
│           ▼                                                             │
│  ┌──────────────────────┐  ┌──────────────────┐                       │
│  │generate_html_index.py │  │database_update.py │                       │
│  └────────┬─────────────┘  └────────┬─────────┘                       │
│           │                         │                                  │
│           ▼                         ▼                                  │
│  index.html               episodes_fts.db → episodes_search.json      │
│  track_by_track.html                                           │
│                                                                 │
│  ┌──────────────────────┐                                          │
│  │ generate_heatmap.py  │                                          │
│  └────────┬─────────────┘                                          │
│           │                                                         │
│           ▼                                                         │
│  public_html/heatmap.html                                           │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Prerequisites

### System Requirements

| Requirement | Details |
|---|---|
| **Python** | >= 3.12 (see [`.python-version`](.python-version)) |
| **Package Manager** | [`uv`](https://github.com/astral-sh/uv) for dependency management |
| **Whisper.cpp** | [`whisper-cli.exe`](transcribe_episodes.py:52) and model file [`ggml-medium-q8_0.bin`](transcribe_episodes.py:56) for audio transcription |
| **FFmpeg** | Bundled with Whisper.cpp for video-to-audio extraction ([`transcribe_episodes.py:62`](transcribe_episodes.py:62)) |
| **Pandoc** | Used for Markdown-to-HTML conversion in episode pages ([`transcribe_episodes.py:861`](transcribe_episodes.py:861)) |
| **LLM Server** | OpenAI-compatible API endpoint for AI summaries and keyword generation |

### Dependencies

Install project dependencies using `uv`:

```bash
uv sync
```

The project declares these runtime dependencies in [`pyproject.toml`](pyproject.toml):

- **`bs4`** — BeautifulSoup for HTML parsing
- **`lxml`** — XML/HTML parser backend
- **`requests`** — HTTP client for downloading episodes and calling the LLM API

### Configuration

Before running the pipeline, update these configuration values:

| File | Setting | Purpose |
|---|---|---|
| [`download_episodes.py:93`](download_episodes.py:93) | `BASE_URL` | RSS feed or Podbean URL |
| [`download_episodes.py:96`](download_episodes.py:96) | `NUM_PAGES` | Number of Podbean pages to scrape |
| [`transcribe_episodes.py:52`](transcribe_episodes.py:52) | `WHISPER_PATH` | Path to whisper.cpp directory |
| [`transcribe_episodes.py:56`](transcribe_episodes.py:56) | `MODELS_PATH` | Path to Whisper model files |
| [`transcribe_episodes.py:66`](transcribe_episodes.py:66) | `OPENAI_API_URL` | LLM server endpoint |
| [`transcribe_episodes.py:67`](transcribe_episodes.py:67) | `OPENAI_API_KEY` | API key (if required) |
| [`transcribe_episodes.py:68`](transcribe_episodes.py:68) | `OPENAI_MODEL` | Model name |

---

## 3. Pipeline Stages

### Stage 1: Download Episodes

**Script:** [`download_episodes.py`](download_episodes.py)

**Purpose:** Fetch podcast episodes from the source (RSS feed or Podbean), saving metadata, descriptions, and audio files.

**Command:**

```bash
uv run download_episodes.py
```

**Workflow:**

The script detects the source type from [`BASE_URL`](download_episodes.py:93):

#### RSS Feed Mode (default)

When `BASE_URL` is not Podbean (currently set to the WordPress RSS feed):

1. Fetches the RSS feed XML from `BASE_URL`
2. Parses each `<item>` element (up to [`MAX_RSS_EPISODES`](download_episodes.py:106))
3. For each episode:
   - Extracts title, date, description, and enclosure URL
   - Converts HTML description to plain text via [`html_to_text()`](download_episodes.py:444)
   - Creates episode directory named `YYYY-MM-DD - <Episode Title>`
   - Saves [`metadata.json`](download_episodes.py:560) with structured episode data
   - Saves [`description.txt`](download_episodes.py:567) with plain-text description
   - Downloads the audio file using the original filename from `contentUrl`
4. Skips episodes where a folder with the same date already exists ([`existing_episode_for_date()`](download_episodes.py:492))

#### Podbean Mode

When `BASE_URL` points to `www.podbean.com`:

1. **Page Download** — Downloads all podcast list pages via [`download_podcast_pages()`](download_episodes.py:151) to `output_podbean/`
2. **URL Extraction** — Parses each HTML page for episode links inside `<div id='episode-list-content'>` via [`collect_episode_urls()`](download_episodes.py:214); writes to `episode_links.json`
3. **Episode Download** — For each URL:
   - Fetches the episode page and extracts JSON-LD metadata ([`process_episode()`](download_episodes.py:356))
   - Checks if the episode already exists via [`episode_already_exists()`](download_episodes.py:302) (requires valid `metadata.json`, `description.txt`, and an audio file)
   - Saves `metadata.json`, `description.txt`, and the audio file

**Key Features:**

- **Random User-Agent rotation** — Uses a pool of 10 browser User-Agent strings ([`get_random_user_agent()`](download_episodes.py:146)) to avoid detection
- **Duplicate detection** — Skips already-downloaded episodes by comparing directory URLs ([`get_downloaded_urls()`](download_episodes.py:627))
- **Rate limiting** — Configurable delays between requests ([`DELAY_IN_SEC`](download_episodes.py:118), [`PAGE_DELAY_IN_SEC`](download_episodes.py:98))
- **Logging** — Writes to both console and [`output.log`](download_episodes.py:84)

---

### Stage 2: Transcribe & Generate AI Content

**Script:** [`transcribe_episodes.py`](transcribe_episodes.py)

**Purpose:** Transcribe audio to text using Whisper.cpp, then generate AI-powered summaries and keyword lists using an LLM API.

**Command:**

```bash
# Full pipeline (transcribe + AI summary + keywords + HTML)
python transcribe_episodes.py episodes

# Or use the standalone HTML generator (skips transcription)
uv run generate_episodes_html.py
```

**Workflow:**

The [`main()`](transcribe_episodes.py:1118) function iterates over all episode directories (sorted newest-first):

#### Step 2a: Audio Transcription

For each episode:

1. Finds the audio/video file via [`find_media_file()`](transcribe_episodes.py:77)
2. If a transcription already exists ([`transcription_exists()`](transcribe_episodes.py:93)), skips to Step 2b
3. For video files (`.mp4`, `.mov`, `.avi`, `.m4v`):
   - Extracts audio to a temporary WAV file using FFmpeg ([`transcribe_file():311-350`](transcribe_episodes.py:311))
   - Converts to 16kHz, mono, PCM 16-bit format
4. Runs Whisper.cpp transcription:
   ```
   whisper-cli.exe -m <model> -t <threads> <audio_file>
   ```
   Output is captured to `<audio_file>.txt` with SRT-style timestamps
5. Validates the transcription for stutter errors via [`detect_ai_transcription_stutter_error()`](transcribe_episodes.py:107) — flags files with more than 75 duplicate content lines

#### Step 2b: AI Summary Generation

**Function:** [`ai_summarize_episode()`](transcribe_episodes.py:175)

1. Reads the transcript file
2. Sends it to the LLM API with a system prompt requesting a structured Markdown summary including:
   - Show title, number, and date
   - Special guests
   - Songs played
   - Album review scores (if applicable)
3. Saves the response to `ai_show_summary.md` in the episode directory
4. Skips if the summary already exists

**API Request Format:**

```json
{
  "model": "gemma4-26b-q4-qat-mtp",
  "messages": [
    {"role": "system", "content": "You are an expert podcast analyzer..."},
    {"role": "user", "content": "Generate a show summary...\n\nTranscript:\n<full transcript>"}
  ],
  "max_tokens": 262140,
  "temperature": 0.5
}
```

#### Step 2c: Keyword Generation

**Function:** [`generate_episode_keywords()`](transcribe_episodes.py:421)

1. Reads `description.txt` and `ai_show_summary.md` (if available)
2. Sends combined context to the LLM with a prompt requesting categorization into predefined categories:
   - `track_by_track_review` — Album review with scores
   - `concert_review` — Concert review
   - `interview` — Guest interview
   - `classic_album_revisited` — Classic album review
3. Also requests artist names and guest/caller names as additional keywords
4. Saves the response as a JSON array to `keywords.json`
5. Skips if keywords already exist

**API Request Format:**

```json
{
  "model": "gemma4-26b-q4-qat-mtp",
  "messages": [
    {"role": "system", "content": "You must respond ONLY with a valid JSON array..."},
    {"role": "user", "content": "Categorize the following episode...\n\nDescription: ...\n\nShow Summary: ..."}
  ],
  "max_tokens": 65535,
  "temperature": 0.3
}
```

#### Step 2d: Episode HTML Generation

**Function:** [`generate_episode_html()`](transcribe_episodes.py:554)

1. Reads `metadata.json` for episode name, date, and audio URL
2. Reads `description.txt`, `ai_show_summary.md`, and `keywords.json`
3. Converts the AI summary from Markdown to HTML using Pandoc ([`markdown_to_html_pandoc()`](transcribe_episodes.py:853))
4. Generates a styled HTML page containing:
   - Back navigation button
   - Episode title (date + name)
   - Embedded audio player (using the `contentUrl` from metadata)
   - Episode description (in a `<blockquote>`)
   - AI-generated summary (converted from Markdown)
   - Collapsible transcript section with keywords

---

### Stage 3: Generate Episode HTML Pages

**Script:** [`generate_episodes_html.py`](generate_episodes_html.py)

**Purpose:** Standalone entry point for generating `episode.html` files for all episodes (without re-running transcription).

**Command:**

```bash
uv run generate_episodes_html.py
```

This script imports [`generate_all_html()`](transcribe_episodes.py:982) from `transcribe_episodes.py` and calls it against the `episodes/` directory. It processes each episode directory, reading the metadata, description, AI summary, and transcript to produce a styled HTML page.

**Output:** `episodes/<episode>/episode.html`

---

### Stage 4: Generate HTML Index and RSS Feed

**Script:** [`generate_html_index.py`](generate_html_index.py)

**Purpose:** Create a browsable HTML grid of all episodes with client-side search functionality, plus an RSS 2.0 podcast feed of the most recent episodes.

**Commands:**

```bash
# Generate full episode index + rnrgeek.xml feed
uv run generate_html_index.py episodes

# Generate track-by-track review index + track_by_track.xml feed
uv run generate_html_index.py episodes --track_by_track

# Skip feed generation
uv run generate_html_index.py episodes --no-rss
```

**Workflow:**

1. Discovers all episode directories via [`list_episode_dirs()`](generate_html_index.py:30)
2. If `--track_by_track` flag is set, filters episodes by checking `keywords.json` for the `track_by_track_review` keyword via [`filter_by_keyword()`](generate_html_index.py:62)
3. Generates a responsive HTML grid with:
   - Card-based layout (auto-fill grid, 200px minimum card width)
   - Hover effects with elevation
   - Client-side search powered by `episodes_search.json`
   - Episodes displayed newest-first (reversed sort order)
   - A `<link rel="alternate">` in the `<head>` pointing at the feed
4. Builds the RSS feed via [`build_rss_feed()`](generate_html_index.py:222), reading each episode's `metadata.json` for title, description, GUID and enclosure URL

**Output Files:**

| Command | HTML | Feed |
|---|---|---|
| Default | `index.html` | `rnrgeek.xml` |
| `--track_by_track` | `track_by_track.html` | `track_by_track.xml` |

**RSS notes:**

- **Set `site_base_url`** in the `[rss]` section of `config.toml` (or pass `--site-base-url`). It is the absolute URL that `public_html/` is served from. Without it the feed omits `<atom:link rel="self">` and items link to each episode's canonical URL from `metadata.json` instead of the generated `episode.html` pages; the script prints a warning.
- Publication dates come from the `YYYY-MM-DD` prefix of the episode directory name, which [`download_episodes.py`](download_episodes.py:517) builds from the episode's own publication date and treats as the episode's identity (any existing folder with the same date is the same episode). Feed items are dated at midnight UTC; the `pubDate` in `metadata.json` is ignored, since only 18 episodes carry one. A directory without a valid date prefix sorts to the end of the feed and omits `<pubDate>` rather than emitting an empty one.
- `<enclosure length>` is taken from the local audio file, but only when its filename matches the basename of the enclosure URL — the URL normally points at Libsyn, and a re-uploaded remote file would make the local size wrong.
- `lastBuildDate` is derived from the newest episode, not the wall clock, so regenerating an unchanged episode set produces a byte-identical file.
- Apple Podcasts additionally requires `email` and `image_url` in the `[rss]` config section before the feed is submittable.

---

### Stage 5: Build Search Index

**Script:** [`database_update.py`](database_update.py)

**Purpose:** Build a full-text search index from episode transcripts and export to JSON for client-side JavaScript search.

**Command:**

```bash
python database_update.py episodes [-o public_html/episodes_search.json] [--db episodes_fts.db]
```

**Workflow:**

1. **Text Ingestion** — For each episode directory:
   - Reads `keywords.json` and prepends keywords to the searchable text ([`read_keywords()`](database_update.py:56))
   - Reads all `.txt` files (transcripts + `description.txt`) and strips SRT timestamps ([`strip_timestamps()`](database_update.py:30))
   - Combines into a single searchable string per episode ([`build_episode_text()`](database_update.py:71))

2. **FTS5 Indexing** — Creates a SQLite database with an FTS5 virtual table:
   ```sql
   CREATE VIRTUAL TABLE episodes_fts USING fts5(episode_id, text)
   ```
   Each episode is inserted as a row ([`insert_episode()`](database_update.py:105)).

3. **JSON Export** — Queries all rows ordered by `episode_id DESC`, truncates text to 5000 characters, and writes to `episodes_search.json`:
   ```json
   [
     {"id": "2025-01-15 - Episode Title", "href": "episodes/2025-01-15 - Episode Title/episode.html", "text": "..."},
     ...
   ]
   ```

**Client-Side Search:**

The generated `episodes_search.json` is consumed by the JavaScript in [`index.html`](generate_html_index.py:223) and [`track_by_track.html`](generate_html_index.py:223):

- Loaded via `fetch('episodes_search.json')`
- Search triggers on input (300ms debounce)
- Matches against episode `id` and `text` fields
- Displays up to 20 results with highlighted snippets
- Results are clickable links to the episode HTML page

**Output Files:**

| File | Purpose |
|---|---|
| `episodes_fts.db` | SQLite FTS5 database (intermediate, not git-tracked) |
| `public_html/episodes_search.json` | Client-side search index |

---

### Stage 6: Generate Keyword Heatmap

**Script:** [`generate_heatmap.py`](generate_heatmap.py)

**Purpose:** Aggregate all keywords across episodes and generate a visual heatmap showing keyword frequency.

**Command:**

```bash
python generate_heatmap.py episodes -o public_html/heatmap.html
```

**Workflow:**

1. Walks all episode directories and loads each `keywords.json` via [`collect_keywords()`](generate_heatmap.py:14)
2. Builds a frequency counter of all keywords
3. Generates a static HTML page with:
   - Dark-themed UI with gradient header
   - Searchable/filterable keyword list
   - Frequency-based color coding (heatmap visualization)
   - Sortable columns (by term or count)
   - Minimum count filter to reduce noise

**Output:** `public_html/heatmap.html`

---

## 4. Episode Directory Structure

Each episode is stored in a directory named after its publication date and title:

```
episodes/
└── YYYY-MM-DD - Episode Title/
    ├── metadata.json          # Structured episode metadata (JSON-LD format)
    ├── description.txt        # Plain-text episode description
    ├── RnRGeekShow_XXXX.mp3   # Downloaded audio file
    ├── RnRGeekShow_XXXX.txt   # Whisper transcription (SRT timestamps)
    ├── ai_show_summary.md     # LLM-generated episode summary
    ├── keywords.json          # LLM-generated keyword/category list
    └── episode.html           # Styled HTML page for browsing
```

### File Details

| File | Source | Format |
|---|---|---|
| `metadata.json` | [`download_episodes.py`](download_episodes.py:413) | JSON-LD (Schema.org `PodcastEpisode`) |
| `description.txt` | [`download_episodes.py`](download_episodes.py:421) | Plain text |
| `<audio>.mp3` | [`download_episodes.py`](download_episodes.py:433) | Original audio file |
| `<audio>.txt` | [`transcribe_episodes.py`](transcribe_episodes.py:301) | SRT-style timestamps + text |
| `ai_show_summary.md` | [`transcribe_episodes.py`](transcribe_episodes.py:270) | Markdown |
| `keywords.json` | [`transcribe_episodes.py`](transcribe_episodes.py:534) | JSON array of strings |
| `episode.html` | [`transcribe_episodes.py`](transcribe_episodes.py:972) | Styled HTML with audio player |

---

## 5. Configuration Reference

### download_episodes.py

| Variable | Default | Description |
|---|---|---|
| [`BASE_URL`](download_episodes.py:93) | `https://www.americanheartbreak.com/rnrgeekwp/feed/` | Feed URL |
| [`NUM_PAGES`](download_episodes.py:96) | `10` | Podbean pages to download |
| [`PAGE_DELAY_IN_SEC`](download_episodes.py:98) | `1` | Delay between page downloads |
| [`MAX_RSS_EPISODES`](download_episodes.py:106) | `10` | Max RSS items per run |
| [`DELAY_IN_SEC`](download_episodes.py:118) | `0.5` | Delay between episode downloads |
| [`HTTP_TIMEOUT`](download_episodes.py:119) | `30` | HTTP request timeout (seconds) |
| [`OUTPUT_ROOT`](download_episodes.py:117) | `episodes` | Output directory |

### transcribe_episodes.py

| Variable | Default | Description |
|---|---|---|
| [`OUTPUT_ROOT`](transcribe_episodes.py:48) | `./episodes` | Episode directory |
| [`WHISPER_PATH`](transcribe_episodes.py:52) | `C:/dev/whisper.cpp` | Whisper.cpp directory |
| [`MODELS_PATH`](transcribe_episodes.py:56) | `C:/dev/whisper.cpp/models` | Model file directory |
| [`MODEL_FILE`](transcribe_episodes.py:59) | `ggml-medium-q8_0.bin` | Whisper model filename |
| [`THREADS`](transcribe_episodes.py:60) | `6` | CPU threads for Whisper |
| [`OPENAI_API_URL`](transcribe_episodes.py:66) | `http://10.0.0.1:1234/v1/chat/completions` | LLM endpoint |
| [`OPENAI_API_KEY`](transcribe_episodes.py:67) | `""` | API key |
| [`OPENAI_MODEL`](transcribe_episodes.py:68) | `gemma4-26b-q4-qat-mtp` | Model name |
| [`OPENAI_MAX_TOKENS`](transcribe_episodes.py:69) | `262140` | Max response tokens |
| [`OPENAI_TEMPERATURE`](transcribe_episodes.py:70) | `0.5` | Generation temperature |

### database_update.py

| Argument | Default | Description |
|---|---|---|
| `episodes_dir` | `./episodes` | Input episode directory |
| `-o`, `--output` | `./public_html/episodes_search.json` | Output JSON path |
| `--db` | `./episodes_fts.db` | SQLite database path |

### generate_html_index.py

| Argument | Default | Description |
|---|---|---|
| `episodes_dir` | `./episodes` | Input episode directory |
| `-o`, `--output` | `index.html` / `track_by_track.html` | Output HTML file |
| `--track_by_track` | `false` | Filter to track-by-track reviews only |
| `--rss-output` | `rnrgeek.xml` / `track_by_track.xml` | Output RSS feed file |
| `--rss-episode-count` | `40` (`[rss] episode_count`) | Most recent episodes to include in the feed |
| `--site-base-url` | `[rss] site_base_url` | Absolute URL `public_html/` is published under |
| `--no-rss` | `false` | Skip RSS feed generation |

---

## 6. Troubleshooting

### Transcription Failures

| Symptom | Cause | Solution |
|---|---|---|
| `Whisper executable not found` | Wrong `WHISPER_PATH` | Update [`WHISPER_PATH`](transcribe_episodes.py:52) |
| `Model file not found` | Wrong `MODELS_PATH` | Update [`MODELS_PATH`](transcribe_episodes.py:56) |
| `Detected excessive duplicate lines` | Whisper stutter error | Check [`detect_ai_transcription_stutter_error()`](transcribe_episodes.py:107); re-run transcription |
| `ffmpeg returned error` | Video format unsupported | Ensure FFmpeg is at the correct path ([`FFMPEG_EXECUTABLE`](transcribe_episodes.py:62)) |

### AI Summary / Keyword Failures

| Symptom | Cause | Solution |
|---|---|---|
| `API request error` | LLM server unreachable | Verify [`OPENAI_API_URL`](transcribe_episodes.py:66) and server status |
| `Invalid JSON response` | LLM returned malformed output | Check model compatibility; retry |
| `TIP - LLM unavailable` | Transient server error | Re-run the script; transcription is preserved |

### Search Issues

| Symptom | Cause | Solution |
|---|---|---|
| `Search index not available` | `episodes_search.json` missing | Run [`database_update.py`](database_update.py) |
| No search results | Text truncation too short | Increase the 5000-char limit in [`export_to_json():132`](database_update.py:132) |

### Download Issues

| Symptom | Cause | Solution |
|---|---|---|
| `All episodes already downloaded` | No new episodes | Check RSS feed for new content |
| `Failed to fetch` | Network error | Check connectivity; increase [`HTTP_TIMEOUT`](download_episodes.py:119) |
| `Invalid JSON in metadata.json` | Corrupted download | Delete the episode directory and re-run |

---

## 7. Quick Reference

### Full Pipeline (Sequential)

```bash
# Step 1: Download new episodes
uv run download_episodes.py

# Step 2: Transcribe, generate AI content, and build episode HTML
python transcribe_episodes.py episodes

# Step 3: Generate episode HTML (standalone, if skipped in Step 2)
uv run generate_episodes_html.py

# Step 4: Generate index pages
uv run generate_html_index.py episodes
uv run generate_html_index.py episodes --track_by_track

# Step 5: Build search index
python database_update.py episodes

# Step 6: Generate keyword heatmap
python generate_heatmap.py episodes -o public_html/heatmap.html
```

### Partial Re-runs

All scripts are **idempotent** — they skip already-processed content:

- **`download_episodes.py`** — Skips episodes with complete `metadata.json`, `description.txt`, and audio
- **`transcribe_episodes.py`** — Skips episodes with existing transcription, AI summary, and keywords
- **`generate_episodes_html.py`** — Always regenerates (skip check is commented out)
- **`database_update.py`** — Always rebuilds from scratch (deletes existing database)

### Generated Artifacts

| Artifact | Location | Git-Tracked |
|---|---|---|
| Episode audio | `episodes/*/` | No (`.gitignore`) |
| Transcriptions | `episodes/*/*.txt` | No (`.gitignore`) |
| AI summaries | `episodes/*/ai_show_summary.md` | No (`.gitignore`) |
| Keywords | `episodes/*/keywords.json` | No (`.gitignore`) |
| Episode HTML | `episodes/*/episode.html` | No (`.gitignore`) |
| Index HTML | `index.html`, `track_by_track.html` | Yes |
| Search JSON | `public_html/episodes_search.json` | No (`.gitignore:8`) |
| FTS Database | `episodes_fts.db` | No (`.gitignore:7`) |
| Heatmap | `public_html/heatmap.html` | No (`.gitignore`) |
