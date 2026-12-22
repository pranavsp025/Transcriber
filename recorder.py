"""Capture mic + system audio via PipeWire and transcribe it locally with faster-whisper.
Each chunk is transcribed, matched to a speaker and then dropped: audio is written to disk only if
"Keep the audio" is on."""
import subprocess
import threading
import queue
import wave
from collections import deque
from datetime import datetime, timedelta

import numpy as np

import speakers
import store

RATE = 16000
BLOCK = RATE // 10 * 2  # 0.1s of s16 mono
PEAKS = 400             # waveform resolution in the player
_FMT = ["--rate", str(RATE), "--channels", "1", "--format", "s16", "-"]
SOURCES = {
    "You": ["pw-record", *_FMT],
    "Others": ["pw-record", "-P", "{ stream.capture.sink=true }", *_FMT],
}

_model = None
_model_name = None
_model_lock = threading.Lock()


def get_model(name: str):
    """Load (and cache) a Whisper model; a different name replaces the cached one."""
    global _model, _model_name
    with _model_lock:
        if _model_name != name:
            from faster_whisper import WhisperModel
            print(f"[transcriber] loading model '{name}' (first run downloads it)…", flush=True)
            _model, _model_name = WhisperModel(name, device="cpu", compute_type="int8"), name
        return _model


def warm_up():
    def load():
        try:
            get_model(store.settings()["model"])
            speakers.load()
            print("[transcriber] model ready", flush=True)
        except Exception as e:
            print(f"[transcriber] could not load the model yet: {e}", flush=True)
    threading.Thread(target=load, daemon=True).start()


class Recorder:
    def __init__(self):
        self.listeners = []       # called with idle | recording | processing
        self.state = "idle"
        self.meeting_id = None
        self.error = ""
        self.levels = {k: deque([0.0] * 48, maxlen=48) for k in SOURCES}
        self._lock = threading.Lock()
        self._buf_lock = threading.Lock()
        self._stop = threading.Event()
        self._worker = None

    # ---- public ----
    def start(self) -> str:
        with self._lock:
            if self.state != "idle":
                raise RuntimeError("Already recording" if self.state == "recording" else "Still finishing the last meeting")
            self.cfg = store.settings()
            self.error = ""
            procs = {}
            try:
                for name, cmd in SOURCES.items():
                    procs[name] = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                self.start_at = self._chunk_t0 = datetime.now()
                self.meeting_id = store.create(self.start_at)
            except OSError as e:
                for p in procs.values():
                    p.terminate()
                raise RuntimeError("pw-record not found: install pipewire-bin" if isinstance(e, FileNotFoundError)
                                   else f"Could not start recording: {e}")
            self.lines = []           # (time, speaker or voice number, text)
            self._tracker = speakers.Tracker()
            self._written, self._peaks = 0, []
            self._jobs = queue.Queue()
            self._bufs = {k: bytearray() for k in SOURCES}
            self._procs = procs
            self._wav = None
            if self.cfg["save_audio"] == "yes":
                self._wav = wave.open(str(store.folder(self.meeting_id) / "audio.wav"), "wb")
                self._wav.setparams((1, 2, RATE, 0, "NONE", ""))
            self._stop.clear()
            self._readers = [threading.Thread(target=self._read, args=i, daemon=True) for i in procs.items()]
            self._ticker_t = threading.Thread(target=self._ticker, daemon=True)
            self._worker = threading.Thread(target=self._work, daemon=True)
            for t in (*self._readers, self._ticker_t, self._worker):
                t.start()
            self._set("recording")
            return self.meeting_id

    def stop(self):
        with self._lock:
            if self.state != "recording":
                return
            self._set("processing")
            self._stop.set()
            for p in self._procs.values():
                p.terminate()
            for t in (*self._readers, self._ticker_t):
                t.join(timeout=5)
            for p in self._procs.values():
                p.wait(timeout=5)
            self.end_at = datetime.now()
            self._flush_chunk()        # last partial chunk
            store.update(self.meeting_id, status="processing", end=self.end_at.isoformat(timespec="seconds"))
            self._jobs.put(None)       # worker finalises

    def wait(self):
        if self._worker:
            self._worker.join()

    def snapshot(self) -> dict:
        live = self.state == "recording"
        return {"state": self.state, "meeting_id": self.meeting_id if self.state != "idle" else None,
                "elapsed": (datetime.now() - self.start_at).total_seconds() if live else 0,
                "levels": [round(max(p), 3) for p in zip(*self.levels.values())] if live else [],
                "error": self.error}

    # ---- internals ----
    def _set(self, state):
        self.state = state
        for fn in self.listeners:
            fn(state)

    def _read(self, name, proc):
        while data := proc.stdout.read(BLOCK):
            with self._buf_lock:
                self._bufs[name].extend(data)
            pcm = np.frombuffer(data[: len(data) // 2 * 2], np.int16)
            if pcm.size:
                self.levels[name].append(min(1.0, float(np.abs(pcm.astype(np.int32)).max()) / 20000))

    def _ticker(self):
        while not self._stop.wait(1):
            for name, p in self._procs.items():
                if p.poll() is not None and not self._stop.is_set():
                    what = "Your microphone" if name == "You" else "The call audio"
                    self.error = f"{what} is not being recorded. Stop and start again."
            if datetime.now() - self._chunk_t0 >= timedelta(seconds=int(self.cfg["chunk_sec"])):
                self._flush_chunk()

    def _flush_chunk(self):
        with self._buf_lock:
            now = datetime.now()
            chunk = {k: bytes(v[: len(v) // 2 * 2]) for k, v in self._bufs.items()}
            for v in self._bufs.values():
                v.clear()
        t0, self._chunk_t0 = self._chunk_t0, now
        self._jobs.put((t0, chunk))
        if self._wav:
            try:
                self._write_audio(chunk, now)
            except OSError as e:
                self.error = f"Audio not saved: {e}"
                self._wav = None

    def _write_audio(self, chunk, now):
        """Mix both sources; pad to wall-clock time so audio stays in step with the transcript."""
        target = int((now - self.start_at).total_seconds() * RATE)
        parts = [np.frombuffer(raw, np.int16) for raw in chunk.values()]
        mix = np.zeros(max(0, target - self._written, *(p.size for p in parts)), np.int32)
        for p in parts:
            mix[: p.size] += p
        self._wav.writeframes(np.clip(mix, -32768, 32767).astype(np.int16).tobytes())
        self._written += mix.size
        self._peaks += [int(np.abs(mix[i:i + RATE // 5]).max()) for i in range(0, mix.size, RATE // 5)]

    def _work(self):
        try:
            model = get_model(self.cfg["model"])
        except Exception as e:
            self.error, model = f"Speech model could not load: {e}", None
        while (job := self._jobs.get()) is not None:
            if model:
                try:
                    self._transcribe(model, *job)
                except Exception as e:
                    self.error = f"Part of the audio was not transcribed: {e}"
                    print(f"[transcriber] {self.error}", flush=True)
        try:
            self._finish()
        except Exception as e:
            self.error = f"Could not finish the meeting cleanly: {e}"
            print(f"[transcriber] {self.error}", flush=True)
        finally:
            self._set("idle")

    def _transcribe(self, model, t0, chunk):
        segs = []
        for speaker, raw in chunk.items():
            if len(raw) < RATE:  # < 0.5s
                continue
            audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
            if np.abs(audio).max() < 0.003:  # silence
                continue
            remote = speaker == "Others"
            result, _ = model.transcribe(audio, language=self.cfg["language"] or None, vad_filter=True, beam_size=5,
                                         word_timestamps=remote)
            result = [s for s in result if s.text.strip()]
            turns = self._turns(audio) if remote and result else []
            for s in result:
                parts = speakers.split(s, turns) if remote else [(s.start, None, s.text.strip())]
                segs += [(t0 + timedelta(seconds=float(t)), speaker if v is None else v, txt) for t, v, txt in parts]
        if segs:
            self.lines += sorted(segs, key=lambda s: s[0])
            names = self._tracker.labels()  # earlier lines are relabelled too as voices become clearer
            store.update(self.meeting_id, transcript="\n".join(
                f"[{t:%H:%M:%S}] {who if isinstance(who, str) else names[who]}: {txt}" for t, who, txt in self.lines))

    def _turns(self, audio):
        try:
            return self._tracker.turns(audio)
        except Exception as e:
            self.error = f"Speakers could not be told apart: {e}"
            print(f"[transcriber] {self.error}", flush=True)
            return []

    def _finish(self):
        self._tracker = None  # forget the voiceprints
        store.update(self.meeting_id, status="done")
        if not self._wav:
            return
        self._wav.close()
        d = store.folder(self.meeting_id)
        if self._peaks:
            groups = np.array_split(np.array(self._peaks, float), min(PEAKS, len(self._peaks)))
            top = max(max(self._peaks), 1)
            store.write(d / "peaks.txt", " ".join(f"{g.max() / top:.2f}" for g in groups))
        compress(d / "audio.wav", d / "audio.ogg")


def compress(src, dst):
    """WAV (115 MB/hour) → Opus (about 14 MB/hour). The WAV is removed only once that worked."""
    import av  # comes with faster-whisper
    tmp = dst.with_name("audio.tmp")
    with av.open(str(src)) as i, av.open(str(tmp), "w", format="ogg") as o:
        s = o.add_stream("libopus", rate=RATE, layout="mono")
        s.bit_rate = 32000
        for frame in i.decode(audio=0):
            frame.pts = None
            o.mux(s.encode(frame))
        o.mux(s.encode(None))
    tmp.rename(dst)
    src.unlink()
