"""Text files as the database. One folder per meeting:

data/2026-12-22_140200/
    transcript.txt   a few "key: value" lines, then ---, then the transcript
    summary.md       Gemini summary (plain markdown, editable)
    original.txt     the transcript before the first edit
    audio.ogg        only if "Keep the audio" is on (audio.wav while recording)
    peaks.txt        waveform heights for the player, also only then
"""
import os
import re
import shutil
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.getenv("DATA_DIR") or ROOT / "data")
ENV_FILE = ROOT / ".env"
SETTINGS_FILE = ROOT / "settings.txt"
FIELDS = ("title", "start", "end", "status", "keywords")
DEFAULTS = {"model": "small", "language": "", "chunk_sec": "30", "save_audio": "no"}
_ID = re.compile(r"\d{4}-\d\d-\d\d_\d{6}")
_lock = threading.RLock()


def write(path: Path, text: str):
    """Atomic, so a crash never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_pairs(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            k, sep, v = line.partition("=")
            if sep and not k.strip().startswith("#"):
                out[k.strip()] = v.strip()
    return out


def load_env():
    """Settings from this folder's .env. Real env vars win."""
    for k, v in read_pairs(ENV_FILE).items():
        if v:
            os.environ.setdefault(k, v)


def set_api_key(key: str):
    with _lock:
        env = read_pairs(ENV_FILE) | {"GEMINI_API_KEY": key}
        ENV_FILE.touch(mode=0o600)
        write(ENV_FILE, "".join(f"{k}={v}\n" for k, v in env.items()))
        ENV_FILE.chmod(0o600)
        os.environ["GEMINI_API_KEY"] = key


def settings() -> dict:
    return DEFAULTS | {k: v for k, v in read_pairs(SETTINGS_FILE).items() if k in DEFAULTS}


def save_settings(new: dict):
    with _lock:
        cfg = settings() | {k: _one_line(v) for k, v in new.items() if k in DEFAULTS}
        cfg["chunk_sec"] = str(min(300, max(5, int(cfg["chunk_sec"]))))
        write(SETTINGS_FILE, "".join(f"{k}={v}\n" for k, v in cfg.items()))


def _one_line(v) -> str:
    return " ".join(str(v).split())


def folder(mid: str) -> Path:
    if not _ID.fullmatch(mid) or not (DATA / mid / "transcript.txt").exists():
        raise KeyError(mid)
    return DATA / mid


def _load(d: Path) -> tuple[dict, str]:
    head, _, body = (d / "transcript.txt").read_text(encoding="utf-8").partition("\n---\n")
    meta = dict.fromkeys(FIELDS, "")
    for line in head.splitlines():
        k, _, v = line.partition(":")
        if k in meta:
            meta[k] = v.strip()
    return meta, body.strip("\n")


def _save(d: Path, meta: dict, body: str):
    head = "\n".join(f"{k}: {_one_line(meta[k])}" for k in FIELDS)
    write(d / "transcript.txt", f"{head}\n---\n{body}\n")


def create(start: datetime) -> str:
    mid = f"{start:%Y-%m-%d_%H%M%S}"
    with _lock:
        (DATA / mid).mkdir(parents=True)
        _save(DATA / mid, {"title": f"Meeting {start:%H:%M}", "start": start.isoformat(timespec="seconds"),
                           "end": "", "status": "live", "keywords": ""}, "")
    return mid


def update(mid: str, transcript: str | None = None, summary: str | None = None, edited=False, **meta):
    with _lock:
        d = folder(mid)
        m, body = _load(d)
        m.update({k: v for k, v in meta.items() if k in FIELDS})
        if transcript is not None and transcript.strip("\n") != body:
            if edited and not (d / "original.txt").exists():
                write(d / "original.txt", body)
            body = transcript.strip("\n")
        _save(d, m, body)
        if summary is not None:
            write(d / "summary.md", summary.strip() + "\n")


def restore(mid: str):
    with _lock:
        d = folder(mid)
        if (d / "original.txt").exists():
            m, _ = _load(d)
            _save(d, m, (d / "original.txt").read_text(encoding="utf-8"))
            (d / "original.txt").unlink()


def audio(mid: str) -> Path | None:
    d = folder(mid)
    return next((d / n for n in ("audio.ogg", "audio.wav") if (d / n).exists()), None)


def get(mid: str) -> dict:
    with _lock:
        d = folder(mid)
        meta, body = _load(d)
        text = lambda n: (d / n).read_text(encoding="utf-8") if (d / n).exists() else ""
        return {"id": mid, **meta, "transcript": body, "summary": text("summary.md").strip(),
                "edited": (d / "original.txt").exists(), "audio": audio(mid) is not None,
                "peaks": [float(x) for x in text("peaks.txt").split()]}


def listing(q: str = "") -> list[dict]:
    out, q = [], q.lower().strip()
    with _lock:
        for f in sorted(DATA.glob("*/transcript.txt"), reverse=True):
            if not _ID.fullmatch(f.parent.name):
                continue
            meta, body = _load(f.parent)
            if q and q not in f"{meta['title']} {meta['keywords']} {body}".lower():
                continue
            out.append({"id": f.parent.name, **meta, "summary": (f.parent / "summary.md").exists()})
    return out


def delete(mid: str):
    with _lock:
        shutil.rmtree(folder(mid))


def recover():
    """Meetings left open by a crash or power cut: keep what was saved and close them."""
    for m in listing():
        if m["status"] in ("live", "processing"):
            mtime = datetime.fromtimestamp((DATA / m["id"] / "transcript.txt").stat().st_mtime)
            update(m["id"], status="done", end=m["end"] or mtime.isoformat(timespec="seconds"))
