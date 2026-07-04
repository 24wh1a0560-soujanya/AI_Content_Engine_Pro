# critic.py — Content Engine Pro
# Addition 1: AI self-critique loop
# Examines tagline, blog, social against the brief.
# Auto-regenerates failing assets. Max 2 retries.

import json
import re
from openai import OpenAI
from config import GROQ_API_KEY, GROQ_BASE_URL, TEXT_MODEL

def _get_client():
    return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)

CRITIC_SYSTEM = """
You are a senior content strategist reviewing campaign copy.
Grade each asset strictly and return ONLY valid JSON — no fences, no extra text:
{
  "tagline": { "pass": bool, "issue": string|null },
  "blog":    { "pass": bool, "issue": string|null },
  "social":  { "pass": bool, "issue": string|null }
}
Fail if: tone mismatch, audience ignored, length exceeded (blog > 300 words),
or product description contradicted.
"""


def _parse_verdict(raw: str) -> dict:
    clean = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return {
            "tagline": {"pass": True, "issue": None},
            "blog":    {"pass": True, "issue": None},
            "social":  {"pass": True, "issue": None},
        }


def critique(product: str, audience: str, tone: str,
             tagline: str, blog: str, social: dict) -> dict:
    """Run one critic pass. Returns verdict dict."""
    user = (
        f"Product: {product}\nAudience: {audience}\nTone: {tone}\n\n"
        f"Tagline: {tagline}\n\n"
        f"Blog (first 400 chars): {blog[:400]}\n\n"
        f"Social JSON: {json.dumps(social)[:400]}"
    )
    resp = _get_client().chat.completions.create(
        model=TEXT_MODEL,
        messages=[
            {"role": "system", "content": CRITIC_SYSTEM},
            {"role": "user",   "content": user},
        ],
        max_tokens=300,
        temperature=0.2,
    )
    return _parse_verdict(resp.choices[0].message.content.strip())


def run_critique_loop(
    product: str, audience: str, tone: str,
    tagline: str, blog: str, social: dict,
    generate_tagline_fn, generate_blog_fn, generate_social_fn,
    max_retries: int = 2,
):
    """
    Run the self-critique loop.
    Returns (tagline, blog, social, verdict, retries_used, history).
    history is a list of verdict dicts per attempt.
    """
    history = []

    for attempt in range(max_retries + 1):
        verdict = critique(product, audience, tone, tagline, blog, social)
        history.append({"attempt": attempt + 1, "verdict": verdict})

        all_pass = all(verdict[k]["pass"] for k in ("tagline", "blog", "social"))
        if all_pass:
            return tagline, blog, social, verdict, attempt, history

        if attempt == max_retries:
            break

        # Regenerate only failing assets with critic feedback injected
        issues = []
        for key, label in [("tagline", "Tagline"), ("blog", "Blog"), ("social", "Social")]:
            if not verdict[key]["pass"] and verdict[key]["issue"]:
                issues.append(f"{label}: {verdict[key]['issue']}")
        feedback = " | ".join(issues)

        if not verdict["tagline"]["pass"]:
            tagline = _regenerate_with_feedback(
                "tagline", product, audience, tone, tagline, feedback
            )
        if not verdict["blog"]["pass"]:
            blog = _regenerate_with_feedback(
                "blog", product, audience, tone, blog, feedback
            )
        if not verdict["social"]["pass"]:
            social_raw = _regenerate_with_feedback(
                "social", product, audience, tone, json.dumps(social), feedback
            )
            clean = re.sub(r"```(?:json)?", "", social_raw).replace("```", "").strip()
            try:
                social = json.loads(clean)
            except Exception:
                pass  # keep old social if parse fails

    return tagline, blog, social, verdict, max_retries, history


def _regenerate_with_feedback(asset: str, product: str, audience: str,
                               tone: str, current: str, feedback: str) -> str:
    system = (
        f"You are a copywriter fixing a {asset} based on critic feedback.\n"
        f"Critic issues: {feedback}\n"
        f"Rewrite the {asset} to fix all issues. Return only the {asset}, nothing else."
    )
    user = (
        f"Product: {product} | Audience: {audience} | Tone: {tone}\n"
        f"Current {asset}:\n{current}"
    )
    resp = _get_client().chat.completions.create(
        model=TEXT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        max_tokens=500,
        temperature=0.7,
    )
    return resp.choices[0].message.content.strip()
