# Transcriber

Records any call on this computer (mic + call audio), transcribes it locally with Whisper, tells the speakers apart, and shows it on one page at http://localhost:8765. No database: every meeting is a folder of text files in `data/`.

## Start

```bash
./install.sh     # once per device: system packages + app launcher (add --autostart to start at login)
./run.sh         # tray icon + page. The first run installs Python packages
```

The speech model (about 480 MB for `small`) downloads on first use.

| Do this | Command / where |
|---|---|
| First-time setup | `cp .env.example .env` (optional: add `GEMINI_API_KEY`, or paste it later in Settings) |
| Launch | `./run.sh`, or the **Transcriber** app in your launcher after `./install.sh` |
| Open the page | http://localhost:8765 (change with `PORT=` in `.env`) |
| Start at login | `./install.sh --autostart` |
| Stop | tray icon → **Quit**, or Ctrl+C in the terminal |
| Web page only (no tray) | `.venv/bin/python -u server.py` |

`.env`, `data/` (your meetings), `.venv/` and downloaded `models/` are git-ignored.

## Move to another device

Copy this folder without `.venv`, then run the two commands above:

```bash
rsync -a --exclude .venv --exclude __pycache__ --exclude data --exclude .env Transcriber/ other-device:Transcriber/
```

Drop `--exclude data` to take your meetings along. Needs Linux with PipeWire (Ubuntu 22.10 or newer).

## Speakers and audio

Your mic is always **You**. Voices in the call become **Speaker 1**, **Speaker 2** and so on, across the whole meeting; rename them with the pencil. Labels can change while recording as voices become clearer. A voice heard only briefly may stay **Others**.

Each chunk of audio stays in memory only until it is transcribed and matched, then it is dropped. The voiceprints used for matching are dropped when the meeting ends. To keep audio for playback, turn on "Keep the audio" in Settings.

## Gemini summaries

Paste a key in Settings (saved to `.env`). A transcript is sent to Google only when you press Summarize.

## Files

| File | Purpose |
|---|---|
| `recorder.py` | audio capture and transcription |
| `speakers.py` | telling speakers apart (models in `models/`) |
| `store.py` | reading and writing the text files |
| `gemini.py` | summaries |
| `server.py` | local page and API, reachable from this computer only |
| `tray.py` | top-bar icon |
| `ui/index.html` | the page |

`data/<date>_<time>/` holds `transcript.txt`, `summary.md`, `original.txt` (before your first edit), and `audio.ogg` and `peaks.txt` if you keep audio.

## License

MIT, see [LICENSE](LICENSE).
