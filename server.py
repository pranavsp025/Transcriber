"""Local web UI + API on http://localhost:8765 (this machine only).

python server.py    run without the tray icon
"""
import json
import os
import re
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import store

store.load_env()
import gemini  # noqa: E402
from recorder import Recorder, warm_up  # noqa: E402

PORT = int(os.getenv("PORT") or 8765)
URL = f"http://localhost:{PORT}"
HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/figtree.woff2": ("figtree.woff2", "font/woff2")}
rec = Recorder()
_summarizing: set[str] = set()


class ApiError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def meeting(mid):
    return store.get(mid) | {"summarizing": mid in _summarizing}


def busy(mid):
    return rec.state != "idle" and rec.meeting_id == mid


def patch(mid, b):
    allowed = {k: str(b[k]) for k in ("title", "transcript", "summary", "keywords") if k in b}
    if "transcript" in allowed and busy(mid):
        raise ApiError(409, "Wait until the recording is finished to edit the transcript")
    store.update(mid, edited=True, **allowed)
    return meeting(mid)


def summarize(mid):
    if mid in _summarizing:
        raise ApiError(409, "Already summarizing this meeting")
    m = store.get(mid)
    _summarizing.add(mid)
    try:
        r = gemini.summarize(m)
        title = store.get(mid)["title"]
        if re.fullmatch(r"Meeting \d\d:\d\d", title):  # keep a title the user chose
            title = r["title"]
        store.update(mid, title=title, keywords=r["keywords"], summary=r["summary"])
    except gemini.GeminiError as e:
        raise ApiError(502, str(e))
    finally:
        _summarizing.discard(mid)
    return meeting(mid)


def delete(mid):
    if busy(mid):
        raise ApiError(409, "This meeting is still recording")
    store.delete(mid)
    return {}


def restore(mid):
    store.restore(mid)
    return meeting(mid)


def get_settings():
    return store.settings() | {"gemini": gemini.configured()}


def put_settings(b):
    if key := str(b.pop("gemini_key", "")).strip():
        if not re.fullmatch(r"[\w.\-]+", key):
            raise ApiError(400, "That doesn't look like an API key")
        store.set_api_key(key)
    store.save_settings(b)
    return get_settings()


def start():
    try:
        return {"id": rec.start()}
    except RuntimeError as e:
        raise ApiError(409, str(e))


def stop():
    threading.Thread(target=rec.stop, daemon=True).start()
    return {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def _send(self, code, body: bytes, ctype="application/json", **headers):
        self.send_response(code)
        for k, v in {"Content-Type": ctype, "Content-Length": len(body), "Cache-Control": "no-store", **headers}.items():
            self.send_header(k.replace("_", "-"), str(v))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _handle(self):
        try:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            # Other websites open in the browser must not be able to read meetings or start a recording.
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in HOSTS or (origin and urlsplit(origin).netloc not in HOSTS):
                raise ApiError(403, "Forbidden")
            url = urlsplit(self.path)
            if self.command == "GET" and url.path in STATIC:
                name, ctype = STATIC[url.path]
                return self._send(200, (store.ROOT / "ui" / name).read_bytes(), ctype)
            body = json.loads(raw) if raw else {}
            if not isinstance(body, dict):
                raise ApiError(400, "Expected a JSON object")
            out = self._route(self.command, url.path.strip("/").split("/"), parse_qs(url.query), body)
            if out is not None:
                self._send(200, json.dumps(out).encode())
        except ApiError as e:
            self._error(e.code, str(e))
        except KeyError:
            self._error(404, "Not found")
        except (ValueError, TypeError):
            self._error(400, "Invalid request")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:
            print(f"[server] {self.command} {self.path}: {e!r}", flush=True)
            self._error(500, "Something went wrong, see the terminal")

    do_GET = do_POST = do_PATCH = do_PUT = do_DELETE = _handle

    def _error(self, code, msg):
        self._send(code, json.dumps({"error": msg}).encode())

    def _route(self, method, path, query, body):
        match (method, *path):
            case ("GET", "api", "state"):
                return rec.snapshot()
            case ("GET", "api", "settings"):
                return get_settings()
            case ("PUT", "api", "settings"):
                return put_settings(body)
            case ("POST", "api", "record", "start"):
                return start()
            case ("POST", "api", "record", "stop"):
                return stop()
            case ("GET", "api", "meetings"):
                return store.listing(query.get("q", [""])[0])
            case ("GET", "api", "meetings", mid):
                return meeting(mid)
            case ("PATCH", "api", "meetings", mid):
                return patch(mid, body)
            case ("DELETE", "api", "meetings", mid):
                return delete(mid)
            case ("POST", "api", "meetings", mid, "summary"):
                return summarize(mid)
            case ("POST", "api", "meetings", mid, "restore"):
                return restore(mid)
            case ("GET", "api", "meetings", mid, "audio"):
                return self._audio(mid)
        raise KeyError(self.path)

    def _audio(self, mid):
        """Byte ranges, so the player can jump around without loading everything."""
        f = store.audio(mid)
        if not f:
            raise KeyError(mid)
        size = f.stat().st_size
        ctype = "audio/ogg" if f.suffix == ".ogg" else "audio/wav"
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
        a = int(m[1]) if m else 0
        if a >= size:
            return self._send(416, b"", ctype, Content_Range=f"bytes */{size}")
        b = min(int(m[2]) if m and m[2] else size - 1, a + 2_000_000 - 1 if m else size - 1, size - 1)
        with f.open("rb") as h:
            h.seek(a)
            data = h.read(b - a + 1)
        extra = {"Content_Range": f"bytes {a}-{b}/{size}"} if m else {}
        self._send(206 if m else 200, data, ctype, Accept_Ranges="bytes", **extra)


class Server(ThreadingHTTPServer):
    daemon_threads = True


def serve():
    """Start in the background. Raises OSError if the port is taken (usually: already running)."""
    httpd = Server(("127.0.0.1", PORT), Handler)
    store.DATA.mkdir(parents=True, exist_ok=True)
    store.recover()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    warm_up()
    print(f"✔ Transcriber: {URL}", flush=True)
    return httpd


if __name__ == "__main__":
    try:
        serve()
    except OSError as e:
        raise SystemExit(f"Port {PORT} is not available ({e.strerror}). Is the Transcriber already running? {URL}")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        signal.pause()
    except KeyboardInterrupt:
        print("Stopping…", flush=True)
    rec.stop()
    rec.wait()
