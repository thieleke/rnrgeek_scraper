# --- Capture Original Location ---
$OriginalLocation = Get-Location

# --- Configuration ---
$BASE_PATH = "t:\rnrgeek"
$ENV_PATH  = Join-Path $BASE_PATH ".venv_windows"

# --- Setup ---
$env:UV_PROJECT_ENVIRONMENT = $ENV_PATH

try {
    # Change to project directory
    Set-Location -Path $BASE_PATH

    # --- Execution Pipeline ---
    # Kept in sync with the five stages in docker/entrypoint.sh (see runbook §8).
    uv sync && `
    uv run download_episodes.py && `
    uv run transcribe_episodes.py episodes && `
    uv run generate_episodes_html.py && `
    uv run generate_html_index.py episodes && `
    uv run generate_html_index.py episodes --track_by_track && `
    uv run database_update.py episodes
}
finally {
    # This block runs whether the commands succeeded OR failed
    Set-Location -Path $OriginalLocation
}
