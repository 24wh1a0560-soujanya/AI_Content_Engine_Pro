# config.py — Content Engine Pro
import os
from dotenv import load_dotenv

load_dotenv()

# ── OpenRouter (fallback text) ─────────────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE    = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# ── Groq (primary text — fast, free) ──────────────────────────────────────────
GROQ_API_KEY  = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
TEXT_MODEL    = "llama-3.3-70b-versatile"   # best free model on Groq

# ── Image — Pollinations.ai (completely free, no API key) ─────────────────────
IMAGE_MODEL = "pollinations"   # handled in image_gen.py via HTTP

# ── Video — moviepy local Ken Burns animation (free, no API key) ───────────────
VIDEO_MODEL    = "moviepy-local"   # local animation from hero image
VIDEO_DURATION = 6                 # seconds (increase for longer clip)
VIDEO_FPS      = 24                # frames per second

# ── TTS — edge-tts (free, no API key needed) ──────────────────────────────────
TTS_VOICE = "en-US-JennyNeural"
