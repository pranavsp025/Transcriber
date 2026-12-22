#!/usr/bin/env bash
# Start the Transcriber. The first run sets up Python packages.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
if ! cmp -s requirements.txt .venv/.ready; then
  echo "Installing Python packages…"
  [ -f .venv/.ready ] || rm -rf .venv
  python3 -m venv --system-site-packages .venv && .venv/bin/pip install -q -r requirements.txt && cp requirements.txt .venv/.ready || exit 1
fi
if .venv/bin/python -c 'import gi; gi.require_version("AyatanaAppIndicator3", "0.1")' 2>/dev/null; then
  exec .venv/bin/python -u tray.py
fi
echo "No tray support found (run ./install.sh for it); starting the web page only."
exec .venv/bin/python -u server.py
