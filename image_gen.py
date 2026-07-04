# image_gen.py — AI Content Engine
# Uses Pollinations.ai — completely free, no API key required.
# Endpoint: https://image.pollinations.ai/prompt/{encoded_prompt}

import httpx
import urllib.parse
from config import IMAGE_MODEL

_STYLE_MAP = {
    "playful":       "vibrant flat illustration, bold saturated colours, fun geometric shapes, playful lighting",
    "premium":       "ultra-photorealistic product photography, elegant studio lighting, shallow depth of field, luxury feel",
    "eco":           "soft watercolour painting, natural earthy tones, organic textures, gentle diffused light",
    "professional":  "clean minimal corporate photography, crisp white background, sharp focus, modern design",
    "inspirational": "cinematic wide-angle photography, golden hour sunlight, epic dramatic scale, aspirational mood",
}
_DEFAULT_STYLE = "clean modern product photography, neutral background, highly detailed"


def build_image_prompt(product: str, tagline: str, tone: str) -> str:
    style = _STYLE_MAP.get(tone.lower(), _DEFAULT_STYLE)
    return (
        f"A {style} hero campaign image for {product}. "
        f"Visual mood: {tagline}. "
        f"Centred subject, square composition. "
        f"No text, no logos, no watermarks. "
        f"Professional campaign quality, ultra-detailed, 4K."
    )


def generate_image(product: str, tagline: str, tone: str):
    """
    Generate image via Pollinations.ai (free, no API key).
    Returns (image_bytes, prompt_used).
    """
    prompt = build_image_prompt(product, tagline, tone)
    encoded = urllib.parse.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=1024&height=1024&nologo=true&enhance=true"

    resp = httpx.get(url, timeout=120.0, follow_redirects=True)
    if resp.status_code != 200:
        raise RuntimeError(f"Pollinations image error {resp.status_code}: {resp.text[:200]}")

    return resp.content, prompt
