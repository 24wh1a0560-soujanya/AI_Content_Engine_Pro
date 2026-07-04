# adapt.py — Content Engine Pro
# Addition 3: Multi-channel adaptation
# Rewrites tagline, blog, and social posts for a target channel.
# Image and video stay unchanged.

import json
import re
from openai import OpenAI
from config import GROQ_API_KEY, GROQ_BASE_URL, TEXT_MODEL

def _get_client():
    return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)

CHANNELS = [
    "B2B LinkedIn",
    "Gen-Z TikTok",
    "Parents Facebook",
]

ADAPT_SYSTEM = """
You are an expert copywriter. Rewrite the three campaign assets below for {channel}.
Adapt tone, vocabulary, sentence length, emoji usage, and hashtag style for that platform and audience.
Return ONLY valid JSON — no fences, no explanation:
{{
  "tagline": "...",
  "blog":    "...",
  "social":  {{ "twitter": "...", "instagram": "...", "linkedin": "..." }}
}}
Image and video are unchanged — do NOT mention them.
"""


def adapt_for_channel(channel: str, tagline: str, blog: str, social: dict) -> dict:
    """
    Rewrite text assets for the given channel.
    Returns dict with keys: tagline, blog, social.
    """
    system = ADAPT_SYSTEM.format(channel=channel)
    user = (
        f"Channel: {channel}\n\n"
        f"Tagline: {tagline}\n\n"
        f"Blog intro: {blog}\n\n"
        f"Social JSON: {json.dumps(social)}"
    )
    resp = _get_client().chat.completions.create(
        model=TEXT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        max_tokens=800,
        temperature=0.75,
    )
    raw   = resp.choices[0].message.content.strip()
    clean = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        # Fallback — return originals unchanged
        return {"tagline": tagline, "blog": blog, "social": social}
