"""Tell remote speakers apart, one chunk of audio at a time.

Each voice in a chunk becomes a small list of numbers (a voiceprint) so it can be recognised in later
chunks after the audio is gone. Voiceprints stay in memory and are dropped when the meeting ends."""
import hashlib
import io
import tarfile
import threading
import urllib.request

import numpy as np

import store

RATE = 16000
SAME_VOICE = 0.45   # similarity above which two voiceprints are one person
WEAK_MATCH = 0.30   # enough for a very short remark to join a known voice
MIN_SPEECH = 2.0    # seconds of speech needed to introduce a new speaker
_REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
MODELS = {
    "segmentation.onnx": (f"{_REL}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
                          "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"),
    "voice.onnx": (f"{_REL}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
                   "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"),
}
_engine = None
_lock = threading.Lock()


def _model(name: str) -> str:
    """Path to a model file; downloads it (about 33 MB in total) if the folder came without it."""
    path = store.ROOT / "models" / name
    if not path.exists():
        url, digest = MODELS[name]
        print(f"[speakers] downloading {name}…", flush=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        if url.endswith(".tar.bz2"):
            with tarfile.open(fileobj=io.BytesIO(data)) as t:
                member = next(m for m in t.getmembers() if m.name.endswith("/model.onnx"))
                data = t.extractfile(member).read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"{name} did not download correctly")
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return str(path)


def load():
    global _engine
    with _lock:
        if _engine is None:
            import sherpa_onnx as so
            voice = so.SpeakerEmbeddingExtractorConfig(model=_model("voice.onnx"), num_threads=4)
            seg = so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=_model("segmentation.onnx")), num_threads=4)
            _engine = (so.OfflineSpeakerDiarization(so.OfflineSpeakerDiarizationConfig(
                segmentation=seg, embedding=voice, clustering=so.FastClusteringConfig(num_clusters=-1, threshold=0.5),
                min_duration_on=0.3, min_duration_off=0.5)), so.SpeakerEmbeddingExtractor(voice))
        return _engine


class Tracker:
    """One per meeting. A "voice" is one person within one chunk; labels() links voices across chunks."""

    def __init__(self):
        self.voices: list[tuple[np.ndarray, float]] = []  # voiceprint, seconds of speech

    def turns(self, audio: np.ndarray) -> list[tuple[float, float, int]]:
        """→ [(start, end, voice)] in seconds within this chunk."""
        diarizer, extractor = load()
        found = diarizer.process(audio).sort_by_start_time()
        ids = {}
        for who in dict.fromkeys(s.speaker for s in found):
            speech = np.concatenate([audio[int(s.start * RATE):int(s.end * RATE)] for s in found if s.speaker == who])
            stream = extractor.create_stream()
            stream.accept_waveform(RATE, speech)
            stream.input_finished()
            if not extractor.is_ready(stream):
                continue
            v = np.array(extractor.compute(stream), dtype=np.float32)
            ids[who] = len(self.voices)
            self.voices.append((v / max(np.linalg.norm(v), 1e-9), len(speech) / RATE))
        return [(s.start, s.end, ids[s.speaker]) for s in found if s.speaker in ids]

    def labels(self) -> list[str]:
        """A name per voice, from everything heard so far: "Speaker 1", … or "Others" when unsure."""
        groups = [([i], v * sec) for i, (v, sec) in enumerate(self.voices) if sec >= MIN_SPEECH]
        unit = lambda x: x / max(np.linalg.norm(x), 1e-9)
        if groups:
            mat = np.stack([unit(c) for _, c in groups])
            sim = mat @ mat.T
            np.fill_diagonal(sim, -1)
            while len(groups) > 1:
                a, b = sorted(divmod(int(sim.argmax()), len(groups)))
                if sim[a, b] < SAME_VOICE:
                    break
                groups[a] = (groups[a][0] + groups[b][0], groups[a][1] + groups[b][1])
                del groups[b]
                mat = np.delete(mat, b, 0)
                sim = np.delete(np.delete(sim, b, 0), b, 1)
                mat[a] = unit(groups[a][1])
                sim[a] = sim[:, a] = mat @ mat[a]
                sim[a, a] = -1
            for i, (v, sec) in enumerate(self.voices):
                if sec < MIN_SPEECH:
                    score = mat @ v
                    if score.max() >= WEAK_MATCH:
                        groups[int(score.argmax())][0].append(i)
        out = ["Others"] * len(self.voices)
        for n, members in enumerate(sorted((g[0] for g in groups), key=min), 1):
            for i in members:
                out[i] = f"Speaker {n}"
        return out


def split(segment, turns) -> list[tuple[float, int | None, str]]:
    """Cut one Whisper segment where the speaker changes → [(start, voice, text)]."""
    def voice_at(t):
        return min(turns, key=lambda x: max(x[0] - t, t - x[1], 0))[2]
    words = segment.words or []
    if not turns or not words:
        return [(segment.start, None, segment.text.strip())]
    who = [voice_at((w.start + w.end) / 2) for w in words]
    for i in range(1, len(who) - 1):  # a lone word between two of the same speaker is noise
        if who[i - 1] == who[i + 1] != who[i]:
            who[i] = who[i - 1]
    for i in range(len(who) - 1, 0, -1):  # "You | could put it" → a sentence's first word belongs with the rest
        starts = i == 1 or who[i - 2] != who[i - 1]
        if starts and who[i - 1] != who[i] and words[i - 1].word.strip()[-1:] not in ".?!,…":
            who[i - 1] = who[i]
    out = []
    for w, v in zip(words, who):
        if out and out[-1][1] == v:
            out[-1][2] += w.word
        else:
            out.append([w.start, v, w.word])
    return [(t, v, text.strip()) for t, v, text in out if text.strip()]
