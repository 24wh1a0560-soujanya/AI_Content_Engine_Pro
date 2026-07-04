# text_gen.py — AI Content Engine · Day 3
# Three text generation calls:
#   1. generate_tagline   — few-shot prompting
#   2. generate_blog      — role-based prompting (content strategist)
#   3. generate_social    — structured output (JSON with platform variants)

import json
import re
from openai import OpenAI
from config import GROQ_API_KEY, GROQ_BASE_URL, TEXT_MODEL, OPENROUTER_API_KEY, OPENROUTER_BASE

def _get_client():
    """Primary: Groq. Fallback: OpenRouter."""
    if GROQ_API_KEY:
        return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL), TEXT_MODEL
    return OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE), "google/gemma-4-31b-it:free"

# Fallback models on OpenRouter if Groq fails
_OR_FALLBACKS = [
    "google/gemma-4-31b-it:free",
    "openai/gpt-oss-20b:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "openrouter/auto",
]

def _extract_clean(text: str) -> str:
    """Strip reasoning model chain-of-thought, return only the final answer."""
    # Remove <think>...</think> blocks
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
    # Remove lines that are clearly reasoning preamble
    reasoning_starts = (
        "we need", "let me", "i will", "i'll", "i should", "going to",
        "must match", "must be", "should be", "the tagline", "examples:", "note:",
        "here is", "here's", "okay", "alright", "sure", "of course",
    )
    lines = text.splitlines()
    clean_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        low = stripped.lower()
        if any(low.startswith(w) for w in reasoning_starts):
            continue
        if len(stripped) > 200:  # reasoning paragraphs tend to be long
            continue
        clean_lines.append(stripped)
    if clean_lines:
        return clean_lines[-1]
    # fallback — return last non-empty line
    return lines[-1].strip() if lines else text


def _call(system: str, user: str, max_tokens: int = 600) -> str:
    client, model = _get_client()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            max_tokens=max_tokens,
            temperature=0.7,
        )
        raw = resp.choices[0].message.content or ""
        return _extract_clean(raw.strip())
    except Exception as groq_err:
        or_client = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE)
        for fb_model in _OR_FALLBACKS:
            try:
                resp = or_client.chat.completions.create(
                    model=fb_model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                    max_tokens=max_tokens,
                    temperature=0.7,
                )
                raw = resp.choices[0].message.content or ""
                return _extract_clean(raw.strip())
            except Exception:
                continue
        raise RuntimeError(f"All models failed. Last Groq error: {groq_err}")


def _call_raw(system: str, user: str, max_tokens: int = 600) -> str:
    """Same as _call but skips _extract_clean — use for JSON responses."""
    client, model = _get_client()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            max_tokens=max_tokens,
            temperature=0.7,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as groq_err:
        or_client = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE)
        for fb_model in _OR_FALLBACKS:
            try:
                resp = or_client.chat.completions.create(
                    model=fb_model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                    max_tokens=max_tokens,
                    temperature=0.7,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception:
                continue
        raise RuntimeError(f"All models failed. Last Groq error: {groq_err}")


# ══════════════════════════════════════════════════════════════════════════════
# PROMPT 1 — Campaign Tagline  (few-shot)
# ══════════════════════════════════════════════════════════════════════════════

# Few-shot example banks keyed by tone
_FEW_SHOT = {
    "playful": [
        ("SplashKids water shoes | kids ages 4-10 | playful",
         "Puddles Are Kind of the Point."),
        ("BubbleWrap packaging | eco shoppers | playful",
         "Wrap It Up. Save the Planet. Pop Pop Pop."),
        ("ZoomBot toy robot | tech-curious kids | playful",
         "Think Big. Play Bigger."),
    ],
    "premium": [
        ("Lumière skincare | luxury consumers | premium",
         "Crafted for the Skin You Were Born In."),
        ("VaultX watch | high-net-worth professionals | premium",
         "Time, Elevated."),
        ("AeroPure air purifier | discerning homeowners | premium",
         "Breathe Nothing Less Than Perfect."),
    ],
    "eco": [
        ("TerraBottle reusable bottle | eco-conscious millennials | eco",
         "Refill. Rethink. Repeat."),
        ("LeafWear sustainable fashion | conscious consumers | eco",
         "Wear the Change You Wish to See."),
        ("SeedKit home garden | urban plant parents | eco",
         "Grow Small. Live Large."),
    ],
    "professional": [
        ("DataFlow analytics | enterprise teams | professional",
         "Decisions Backed by Truth."),
        ("ShieldVPN security | remote-first businesses | professional",
         "Secure by Default. Private by Design."),
        ("SyncDesk project tool | distributed teams | professional",
         "One Source. Every Team. Zero Confusion."),
    ],
    "inspirational": [
        ("PeakTrail running shoes | endurance athletes | inspirational",
         "The Summit Starts Here."),
        ("MindSpark learning app | lifelong learners | inspirational",
         "Every Day, a Little Further."),
        ("RiseCoach fitness app | people starting their journey | inspirational",
         "You Already Have What It Takes."),
    ],
}

_DEFAULT_SHOTS = [
    ("Product X | general audience | neutral", "Quality You Can Feel."),
    ("Product Y | busy professionals | neutral", "Built for the Way You Work."),
]


def generate_tagline(product: str, audience: str, tone: str) -> str:
    """Prompt 1 — few-shot tagline generation."""
    shots = _FEW_SHOT.get(tone.lower(), _DEFAULT_SHOTS)

    examples_block = "\n".join(
        f"Input: {inp}\nTagline: {tag}" for inp, tag in shots
    )

    system = (
        "You are a creative director who writes punchy campaign taglines.\n"
        "Study the examples below and match their voice exactly.\n"
        "Output ONLY the tagline itself — no explanation, no reasoning, no preamble, no quotes.\n"
        "Maximum 10 words. One line only.\n\n"
        f"--- EXAMPLES ---\n{examples_block}\n--- END EXAMPLES ---"
    )
    user = f"Input: {product} | {audience} | {tone}\nTagline:"

    raw = _call(system, user, max_tokens=60)
    # Strip any model reasoning/thinking — take only the last non-empty line
    lines = [l.strip() for l in raw.strip().splitlines() if l.strip()]
    # Find the shortest line that looks like a tagline (no "we need", "should", etc.)
    thinking_words = ("we need", "should", "must", "going to", "let me", "i will", "produce", "similar", "matching")
    tagline_lines = [l for l in lines if not any(w in l.lower() for w in thinking_words)]
    return tagline_lines[-1] if tagline_lines else lines[-1]


# ══════════════════════════════════════════════════════════════════════════════
# PROMPT 2 — Blog Introduction  (role-based, ~200 words)
# ══════════════════════════════════════════════════════════════════════════════

def generate_blog(product: str, audience: str, tone: str, tagline: str) -> str:
    """Prompt 2 — role-based blog intro (~200 words, tagline woven in)."""
    system = (
        f"You are a senior content strategist writing for {audience}.\n"
        f"Your style is {tone}, engaging, and sharply focused on value.\n"
        "Write a blog introduction of exactly ~200 words for the product below.\n"
        f"Weave in the campaign tagline \"{tagline}\" naturally — do not quote it in isolation.\n"
        "No headers, no bullet points — flowing prose only.\n"
        "End with a hook that makes the reader want to keep reading."
    )
    user = f"Product: {product}\nAudience: {audience}\nTone: {tone}"
    return _call(system, user, max_tokens=350)


# ══════════════════════════════════════════════════════════════════════════════
# PROMPT 3 — Social Media Post  (structured output — JSON)
# ══════════════════════════════════════════════════════════════════════════════

def generate_social(product: str, audience: str, tone: str, tagline: str) -> dict:
    """Prompt 3 — structured output with per-platform variants."""
    system = (
        "You are a social media copywriter. Generate platform-specific posts.\n"
        "Return ONLY a valid JSON object — no markdown fences, no extra text:\n"
        "{\n"
        "  \"twitter\":   \"string (max 280 chars, punchy, 1-2 hashtags)\",\n"
        "  \"instagram\": \"string (max 2200 chars, visual, 5-10 hashtags, emoji-friendly)\",\n"
        "  \"linkedin\":  \"string (max 700 chars, professional value-focused, 2-3 hashtags)\"\n"
        "}\n"
        f"Tone: {tone}. Weave in the tagline naturally where it fits."
    )
    user = (
        f"Product: {product}\n"
        f"Audience: {audience}\n"
        f"Tagline: {tagline}"
    )
    raw = _call_raw(system, user, max_tokens=600)

    # Parse JSON — strip fences if model added them
    clean = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        fix = _call_raw(
            "Fix the JSON below — return ONLY valid JSON, no fences, no explanation.",
            f"Broken JSON:\n{raw}",
            max_tokens=600,
        )
        clean2 = re.sub(r"```(?:json)?", "", fix).replace("```", "").strip()
        try:
            return json.loads(clean2)
        except json.JSONDecodeError:
            return {
                "twitter":   f"{tagline} — {product} ({tone})",
                "instagram": f"{tagline}\n\n{product} is here for {audience}. #launch",
                "linkedin":  f"Excited to share {product} — {tagline}",
            }
