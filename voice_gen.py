# voice_gen.py — Content Engine Pro
# TTS pipeline with automatic fallback chain:
#   1. edge-tts  (neural, free, needs internet — Microsoft sometimes blocks)
#   2. pyttsx3   (Windows SAPI / macOS / Linux — fully offline, no internet)
#
# Install: pip install edge-tts nest_asyncio pyttsx3

import asyncio
import io
import tempfile
import os
import nest_asyncio
from openai import OpenAI
from config import GROQ_API_KEY, GROQ_BASE_URL, TEXT_MODEL, TTS_VOICE

nest_asyncio.apply()

def _get_client():
    return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)

SCRIPT_ADAPTER_SYSTEM = """
Rewrite this blog intro as a voiceover script.
- Add commas for breath pauses, ellipses (...) for dramatic pauses.
- Short sentences only — max 15 words each.
- Remove all visual references ("as you can see", "pictured here", etc.).
- No headers, no bullet points — flowing spoken prose only.
Output the script text only, nothing else.
"""


def adapt_script(blog: str) -> str:
    """Step 1 — rewrite blog intro as a TTS-ready voiceover script."""
    resp = _get_client().chat.completions.create(
        model=TEXT_MODEL,
        messages=[
            {"role": "system", "content": SCRIPT_ADAPTER_SYSTEM},
            {"role": "user",   "content": blog},
        ],
        max_tokens=400,
        temperature=0.6,
    )
    return resp.choices[0].message.content.strip()


# ── Option 1: edge-tts (neural, online) ───────────────────────────────────────

async def _edge_tts_async(script: str, tmp_path: str) -> None:
    import edge_tts
    communicate = edge_tts.Communicate(script, TTS_VOICE)
    await communicate.save(tmp_path)


def _generate_via_edge_tts(script: str) -> bytes:
    """Try edge-tts; raises RuntimeError on any failure."""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        asyncio.run(_edge_tts_async(script, tmp_path))
        with open(tmp_path, "rb") as f:
            return f.read()
    except Exception as e:
        raise RuntimeError(f"edge-tts failed: {e}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ── Option 2: pyttsx3 (offline, Windows SAPI / macOS NSSpeech / Linux espeak) ─

def _generate_via_pyttsx3(script: str) -> bytes:
    """
    Use pyttsx3 to synthesise speech offline.
    Saves a WAV file and returns its bytes.
    Raises RuntimeError if pyttsx3 is not installed or fails.
    """
    try:
        import pyttsx3
    except ImportError:
        raise RuntimeError(
            "pyttsx3 is not installed. Run: pip install pyttsx3"
        )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        engine = pyttsx3.init()

        # Pick a decent voice — prefer female on Windows (voice index 1)
        voices = engine.getProperty("voices")
        if voices:
            # Try to find an English female voice
            female = next(
                (v for v in voices if "female" in v.name.lower() or "zira" in v.name.lower() or "hazel" in v.name.lower()),
                None,
            )
            if female:
                engine.setProperty("voice", female.id)
            elif len(voices) > 1:
                engine.setProperty("voice", voices[1].id)

        engine.setProperty("rate",   165)   # words per minute (default ~200 is fast)
        engine.setProperty("volume", 1.0)

        engine.save_to_file(script, tmp_path)
        engine.runAndWait()
        engine.stop()

        with open(tmp_path, "rb") as f:
            return f.read()
    except Exception as e:
        raise RuntimeError(f"pyttsx3 failed: {e}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ── Public API ────────────────────────────────────────────────────────────────

def generate_voiceover(script: str) -> tuple[bytes, str]:
    """
    Try edge-tts first; fall back to pyttsx3 if blocked or unavailable.
    Returns (audio_bytes, engine_used).
    """
    # Attempt 1 — edge-tts (neural quality)
    try:
        audio = _generate_via_edge_tts(script)
        return audio, "edge-tts · neural"
    except Exception:
        pass  # fall through to pyttsx3

    # Attempt 2 — pyttsx3 (offline SAPI)
    audio = _generate_via_pyttsx3(script)
    return audio, "pyttsx3 · offline"


def generate_voiceover_from_blog(blog: str):
    """
    Full pipeline: blog → adapted script → audio bytes.
    Returns (audio_bytes, script_used).
    Raises RuntimeError only if both TTS engines fail.
    """
    script = adapt_script(blog)
    audio, engine = generate_voiceover(script)
    # Annotate script with which engine was used (shown in UI expander)
    annotated_script = f"[{engine}]\n\n{script}"
    return audio, annotated_script
