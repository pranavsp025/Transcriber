"""Meeting summary with Gemini. Only the transcript text is sent, and only when asked."""
import json
import os
import time
import urllib.error
import urllib.request

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
_strings = {"type": "ARRAY", "items": {"type": "STRING"}}


def _obj(**props):
    return {"type": "OBJECT", "properties": props, "required": list(props)}


SCHEMA = _obj(
    title={"type": "STRING", "description": "Short meeting title (max 6 words)"},
    keywords={**_strings, "description": "5-8 short topic keywords"},
    summary={"type": "STRING", "description": "3-5 sentence overview"},
    key_points={"type": "ARRAY", "items": _obj(topic={"type": "STRING"}, details=_strings)},
    decisions=_strings,
    action_items={"type": "ARRAY", "items": _obj(task={"type": "STRING"}, owner={"type": "STRING"}, due={"type": "STRING"})},
    open_questions=_strings,
)

PROMPT = """You write concise, accurate minutes of meeting from an automatic transcript.
The transcript lines look like "[HH:MM:SS] Speaker: text". "You" is the person who recorded it;
"Speaker 1", "Speaker 2" and so on are remote participants told apart by voice, which can be wrong at times;
other names were filled in by the user. "Others" is a remote participant who could not be identified.
The transcript was produced by speech recognition and may contain misheard words; infer intent sensibly
but never invent facts, names, numbers or dates that are not supported by the transcript.
Use "" for unknown owner/due. Write in English even if the meeting mixed languages.
Keep it skimmable: short bullet-style strings, no filler.

Meeting: {title}
Date: {start}

Transcript:
{transcript}"""


class GeminiError(Exception):
    pass


def configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


def _call(body: dict) -> dict:
    """Retry overload/rate-limit errors with backoff, then try the fallback model."""
    models = [os.getenv("GEMINI_MODEL") or "gemini-flash-latest",
              os.getenv("GEMINI_FALLBACK_MODEL") or "gemini-flash-lite-latest"]
    last = ""
    for model in dict.fromkeys(models):
        for attempt in range(3):
            req = urllib.request.Request(URL.format(model=model), data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "x-goog-api-key": os.environ["GEMINI_API_KEY"]})
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                try:
                    msg = json.load(e)["error"]["message"]
                except Exception:
                    msg = e.reason
                last = f"Gemini error {e.code}: {msg}"[:300]
                if e.code not in (429, 500, 503, 504):
                    raise GeminiError(last)
                time.sleep(2 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError) as e:
                raise GeminiError(f"Could not reach Gemini: {getattr(e, 'reason', e)}")
    raise GeminiError(last)


def summarize(meeting: dict) -> dict:
    """→ {title, keywords, summary (markdown)}"""
    if not configured():
        raise GeminiError("Add a Gemini API key in Settings first")
    if not meeting["transcript"].strip():
        raise GeminiError("There is no transcript to summarize yet")
    res = _call({"contents": [{"parts": [{"text": PROMPT.format(**{k: meeting[k] for k in ("title", "start", "transcript")})}]}],
                 "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json", "responseSchema": SCHEMA}})
    try:
        m = json.loads("".join(p.get("text", "") for p in res["candidates"][0]["content"]["parts"]))
        return {"title": m["title"], "keywords": ", ".join(m["keywords"]), "summary": _markdown(m)}
    except (KeyError, IndexError, ValueError, TypeError):
        raise GeminiError("Gemini returned an unusable answer, please try again")


def _markdown(m: dict) -> str:
    out = ["## Overview", m["summary"]]
    if m["key_points"]:
        out.append("\n## Discussion")
        for k in m["key_points"]:
            out += [f"### {k['topic']}", *(f"- {d}" for d in k["details"])]
    if m["decisions"]:
        out += ["\n## Decisions", *(f"- {d}" for d in m["decisions"])]
    if m["action_items"]:
        out.append("\n## Action items")
        for a in m["action_items"]:
            extra = " · ".join(x for x in (a["owner"], a["due"]) if x)
            out.append(f"- [ ] {a['task']}" + (f" ({extra})" if extra else ""))
    if m["open_questions"]:
        out += ["\n## Open questions", *(f"- {q}" for q in m["open_questions"])]
    return "\n".join(out)
