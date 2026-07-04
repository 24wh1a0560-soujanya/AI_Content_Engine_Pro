# app.py — Content Engine Pro · Premium UI
# Run: streamlit run app.py
# Three additions vs Day 3 lab:
#   1. AI self-critique loop  (critic.py)
#   2. Voiceover via edge-tts (voice_gen.py)
#   3. Multi-channel adaptation (adapt.py)

import time
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st

load_dotenv(Path(__file__).parent / ".env")

from text_gen  import generate_tagline, generate_blog, generate_social
from image_gen import generate_image, build_image_prompt
from video_gen import generate_video, build_motion_prompt
from critic    import run_critique_loop
from voice_gen import generate_voiceover_from_blog
from adapt     import adapt_for_channel, CHANNELS
from config    import TEXT_MODEL, IMAGE_MODEL, VIDEO_MODEL, OPENROUTER_API_KEY

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Content Engine Pro",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600&display=swap');
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif;
    background: #05050d;
    color: #e2e8f0;
}
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
.block-container { padding: 0 2.5rem 5rem !important; max-width: 1380px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #07080f 0%, #0a0b15 100%) !important;
    border-right: 1px solid rgba(255,215,0,0.1) !important;
}
[data-testid="stSidebar"] * { color: #7c8a9e !important; font-family: 'Inter', sans-serif !important; }
[data-testid="stSidebar"] strong { color: #c4cdd9 !important; }

/* ── Inputs ── */
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    background: #0c0e1a !important;
    border: 1px solid rgba(255,215,0,0.15) !important;
    color: #e2e8f0 !important; border-radius: 10px !important;
    font-size: 0.875rem !important; transition: border-color 0.2s !important;
}
[data-baseweb="input"] input:focus,
[data-baseweb="textarea"] textarea:focus {
    border-color: rgba(255,215,0,0.5) !important;
    box-shadow: 0 0 0 3px rgba(255,215,0,0.08) !important;
}
[data-baseweb="select"] > div {
    background: #0c0e1a !important;
    border: 1px solid rgba(255,215,0,0.15) !important;
    border-radius: 10px !important; color: #e2e8f0 !important;
}
label { color: #94a3b8 !important; font-size: 0.72rem !important; font-weight: 600 !important;
        letter-spacing: 0.06em !important; text-transform: uppercase !important; }

/* ── Generate button ── */
[data-testid="stButton"] button {
    background: #0f0a1e !important; color: #ffd700 !important;
    border: 1px solid rgba(255,215,0,0.5) !important;
    border-radius: 12px !important; font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important; font-size: 0.9rem !important;
    letter-spacing: 0.08em !important; text-transform: uppercase !important;
    padding: 0.72rem 1.4rem !important; width: 100% !important;
    transition: all 0.25s !important; box-shadow: 0 0 16px rgba(255,215,0,0.12) !important;
}
[data-testid="stButton"] button:hover {
    background: rgba(255,215,0,0.07) !important;
    border-color: rgba(255,215,0,0.85) !important;
    box-shadow: 0 0 28px rgba(255,215,0,0.28) !important;
    transform: translateY(-2px) !important; color: #fff7cc !important;
}

/* ── Download button ── */
[data-testid="stDownloadButton"] button {
    background: rgba(255,215,0,0.06) !important;
    border: 1px solid rgba(255,215,0,0.25) !important;
    color: #ffd700 !important; border-radius: 10px !important;
    font-size: 0.82rem !important; font-weight: 600 !important;
    width: 100% !important; padding: 0.55rem !important; transition: all 0.2s !important;
}
[data-testid="stDownloadButton"] button:hover {
    background: rgba(255,215,0,0.14) !important;
    border-color: rgba(255,215,0,0.6) !important;
}

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #0c0e1a !important;
    border: 1px solid rgba(255,215,0,0.1) !important;
    border-radius: 12px !important; padding: 14px 18px !important;
}
[data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 0.65rem !important;
    text-transform: uppercase; letter-spacing: 0.1em; }
[data-testid="stMetricValue"] { color: #ffd700 !important;
    font-family: 'Syne', sans-serif !important; font-size: 1.1rem !important; font-weight: 700 !important; }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #080a14 !important;
    border: 1px solid rgba(255,255,255,0.04) !important; border-radius: 10px !important;
}
[data-testid="stExpander"] summary { color: #94a3b8 !important; font-size: 0.78rem !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #05050d; }
::-webkit-scrollbar-thumb { background: #1a1d30; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


# ── Component styles ───────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Hero */
.ce-hero {
    background: linear-gradient(135deg, #0a0614 0%, #0c0a1e 40%, #080e1c 100%);
    border-bottom: 1px solid rgba(255,215,0,0.15);
    padding: 48px 0 44px; margin: 0 -2.5rem 40px;
    text-align: center; position: relative; overflow: hidden;
}
.ce-hero::before {
    content:''; position:absolute; top:-80px; left:50%; transform:translateX(-50%);
    width:700px; height:360px;
    background: radial-gradient(ellipse, rgba(255,215,0,0.12) 0%, transparent 70%);
    pointer-events:none;
}
.ce-hero-title {
    font-family:'Syne',sans-serif; font-size:3.4rem; font-weight:800; line-height:1.08;
    background: linear-gradient(120deg, #ffd700 0%, #fff7e6 45%, #ffe566 75%, #ffd700 100%);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text;
    filter: drop-shadow(0 0 40px rgba(255,215,0,0.3));
    letter-spacing:-0.01em;
}

/* Section headings */
.ce-section {
    font-family:'Syne',sans-serif; font-size:0.75rem; font-weight:700;
    color:#c4cdd9; letter-spacing:0.14em; text-transform:uppercase;
    display:flex; align-items:center; gap:8px;
    margin-bottom:18px; padding-bottom:10px;
    border-bottom:1px solid rgba(255,255,255,0.05);
}

/* Asset cards */
.ce-card {
    background: linear-gradient(135deg,#0b0d1a,#0d0f1e);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius:16px; padding:22px 24px; margin-bottom:16px;
    transition: border-color 0.25s, box-shadow 0.25s;
}
.ce-card:hover { border-color:rgba(255,215,0,0.2); box-shadow:0 4px 28px rgba(255,215,0,0.06); }
.ce-card-label {
    font-size:0.63rem; font-weight:700; letter-spacing:0.14em;
    text-transform:uppercase; color:#94a3b8;
    display:flex; align-items:center; gap:8px; margin-bottom:14px;
}

/* Badges */
.ce-badge {
    background:rgba(255,215,0,0.08); border:1px solid rgba(255,215,0,0.25);
    color:#ffd700; border-radius:999px; padding:2px 9px;
    font-size:0.6rem; font-weight:700; letter-spacing:0.07em;
}
.ce-badge-pass { background:rgba(74,222,128,0.1); border-color:rgba(74,222,128,0.3); color:#4ade80; }
.ce-badge-fail { background:rgba(248,113,113,0.1); border-color:rgba(248,113,113,0.3); color:#f87171; }
.ce-badge-warn { background:rgba(251,191,36,0.1); border-color:rgba(251,191,36,0.3); color:#fbbf24; }
.ce-badge-flux { background:rgba(236,72,153,0.1); border-color:rgba(236,72,153,0.3); color:#f472b6; }
.ce-badge-wan  { background:rgba(6,182,212,0.1);  border-color:rgba(6,182,212,0.3);  color:#22d3ee; }
.ce-badge-tts  { background:rgba(167,139,250,0.1);border-color:rgba(167,139,250,0.3);color:#a78bfa; }

/* Text display */
.ce-tagline { font-family:'Syne',sans-serif; font-size:1.85rem; font-weight:800; line-height:1.2;
    background:linear-gradient(135deg,#ffd700,#fff7e6); -webkit-background-clip:text;
    -webkit-text-fill-color:transparent; background-clip:text; }
.ce-blog   { font-size:0.875rem; color:#94a3b8; line-height:1.9; white-space:pre-line; }
.ce-social-label { font-size:0.66rem; font-weight:700; letter-spacing:0.1em; text-transform:uppercase; margin:14px 0 6px; }
.tw { color:#38bdf8; } .ig { color:#f472b6; } .li { color:#60a5fa; }
.ce-social-box { background:#06080f; border:1px solid rgba(255,255,255,0.05); border-radius:10px;
    padding:12px 14px; font-size:0.84rem; color:#94a3b8; line-height:1.7; white-space:pre-line; }
.ce-char { font-size:0.65rem; color:#475569; margin-top:4px; text-align:right; }
.ce-prompt { background:#06080f; border:1px solid rgba(255,255,255,0.04); border-radius:8px;
    padding:10px 14px; font-family:'Courier New',monospace; font-size:0.74rem;
    color:#64748b; line-height:1.6; margin-top:8px; }

/* Critic verdict rows */
.ce-verdict-row { display:flex; align-items:flex-start; gap:10px; margin-bottom:10px; }
.ce-verdict-label { font-size:0.72rem; font-weight:600; color:#94a3b8; min-width:60px; text-transform:uppercase; letter-spacing:0.06em; margin-top:3px; }
.ce-verdict-issue { font-size:0.8rem; color:#f87171; font-style:italic; }

/* Sidebar brand */
.sb-brand {
    background:linear-gradient(135deg,#0f0a1e,#1a0f2e);
    border:1px solid rgba(255,215,0,0.25);
    border-radius:14px; padding:18px 20px; margin-bottom:22px; text-align:center;
}
.sb-brand-title {
    font-family:'Syne',sans-serif !important; font-size:1.05rem !important;
    font-weight:800 !important; letter-spacing:0.04em !important;
    background:linear-gradient(120deg,#ffd700,#fff7e6,#ffd700);
    -webkit-background-clip:text !important; -webkit-text-fill-color:transparent !important;
    background-clip:text !important;
}
.sb-div  { height:1px; background:rgba(255,255,255,0.05); margin:14px 0; }
.sb-chip { background:rgba(255,215,0,0.07); border:1px solid rgba(255,215,0,0.18);
    border-radius:7px; padding:4px 10px; font-size:0.7rem !important;
    color:#b89b3a !important; font-family:monospace !important; word-break:break-all; margin-bottom:6px; }

/* Idle */
.ce-idle { text-align:center; padding:70px 20px;
    border:1px dashed rgba(255,215,0,0.15); border-radius:20px; margin-top:20px;
    background:rgba(255,215,0,0.01); }
.ce-idle-title { font-family:'Syne',sans-serif; font-size:1.25rem; font-weight:700; color:#94a3b8; margin-bottom:10px; }
.ce-idle-sub   { font-size:0.86rem; color:#64748b; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="sb-brand"><div class="sb-brand-title">AI Content Engine</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("**PRODUCT BRIEF**")
    product  = st.text_input("Product name",    placeholder="e.g. EcoSip bamboo bottle")
    audience = st.text_input("Target audience", placeholder="e.g. eco-conscious millennials")
    tone     = st.selectbox("Brand tone", ["playful", "premium", "eco", "professional", "inspirational"])

    st.markdown('<div class="sb-div"></div>', unsafe_allow_html=True)
    generate_btn = st.button("Generate Campaign Suite")

    st.markdown('<div class="sb-div"></div>', unsafe_allow_html=True)
    st.markdown("**PIPELINE**")
    for step in [
        "① Tagline · few-shot",
        "② Blog intro · role-based",
        "③ Social · structured JSON",
        "④ Hero image · Flux.2 Pro",
        "⑤ Video clip · moviepy local",
        "⑥ Voiceover · edge-tts / pyttsx3",
        "⑦ Critic · self-critique loop",
        "⑧ Channel adaptation",
    ]:
        st.markdown(f'<div style="font-size:0.75rem;padding:3px 0;color:#64748b;">{step}</div>', unsafe_allow_html=True)

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="ce-hero"><div class="ce-hero-title">AI Content Engine</div></div>',
    unsafe_allow_html=True,
)

# ── Idle ───────────────────────────────────────────────────────────────────────
if not generate_btn:
    st.markdown(
        '<div class="ce-idle">'
        '<div style="font-size:2.8rem;margin-bottom:16px;">⚡</div>'
        '<div class="ce-idle-title">Ready to generate</div>'
        '<div class="ce-idle-sub">Fill in the product brief on the left<br>'
        'then click <strong style="color:#ffd700;">Generate Campaign Suite</strong></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()

if not product.strip() or not audience.strip():
    st.error("⚠️  Please enter both a **product name** and **target audience** before generating.")
    st.stop()

# ── Pipeline — generate everything, then display ───────────────────────────────
t_start = time.time()
tagline = blog = social = img_bytes = img_prompt_used = video_bytes = motion_used = None
audio_bytes = voiceover_script = None
final_verdict = {"tagline":{"pass":True,"issue":None},"blog":{"pass":True,"issue":None},"social":{"pass":True,"issue":None}}
retries = 0
errors = {}

with st.spinner("Generating your campaign suite — please wait…"):
    try: tagline = generate_tagline(product, audience, tone)
    except Exception as e: st.error(f"Tagline failed: {e}"); st.stop()

    try: blog = generate_blog(product, audience, tone, tagline)
    except Exception as e: st.error(f"Blog failed: {e}"); st.stop()

    try: social = generate_social(product, audience, tone, tagline)
    except Exception as e: st.error(f"Social failed: {e}"); st.stop()

    try: img_bytes, img_prompt_used = generate_image(product, tagline, tone)
    except Exception as e: errors["image"] = str(e); img_bytes = None

    if img_bytes:
        try: video_bytes, motion_used = generate_video(img_bytes, product, tone)
        except Exception as e: errors["video"] = str(e); video_bytes = None

    try: audio_bytes, voiceover_script = generate_voiceover_from_blog(blog)
    except Exception as e: errors["voice"] = str(e); audio_bytes = None

# ── Display ─────────────────────────────────────────────────────────────────────

col_text, col_visual = st.columns([1, 1], gap="large")

# ── LEFT COLUMN: Tagline · Blog · Social ─────────────────────────────────────
with col_text:

    # 1. Tagline
    st.markdown('<div class="ce-section">✍️ Campaign Tagline</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ce-card"><div class="ce-card-label">Tagline <span class="ce-badge">few-shot</span></div>'
        f'<div class="ce-tagline">{tagline}</div></div>',
        unsafe_allow_html=True,
    )

    # 2. Blog
    st.markdown('<div class="ce-section">📝 Blog Introduction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ce-card"><div class="ce-card-label">Blog Intro <span class="ce-badge">role-based</span></div>'
        f'<div class="ce-blog">{blog}</div></div>',
        unsafe_allow_html=True,
    )

    # 3. Social Media
    st.markdown('<div class="ce-section">📲 Social Media Posts</div>', unsafe_allow_html=True)
    if social is None:
        social = {}
    tw = social.get("twitter", ""); ig = social.get("instagram", ""); li = social.get("linkedin", "")
    st.markdown(
        '<div class="ce-card"><div class="ce-card-label">Platform Posts <span class="ce-badge">structured output</span></div>'
        '<div class="ce-social-label tw">𝕏 Twitter / X</div>'
        f'<div class="ce-social-box">{tw}</div><div class="ce-char">{len(tw)}/280</div>'
        '<div class="ce-social-label ig">◎ Instagram</div>'
        f'<div class="ce-social-box">{ig}</div><div class="ce-char">{len(ig)}/2200</div>'
        '<div class="ce-social-label li">in LinkedIn</div>'
        f'<div class="ce-social-box">{li}</div><div class="ce-char">{len(li)}/700</div>'
        '</div>',
        unsafe_allow_html=True,
    )

# ── RIGHT COLUMN: Hero Image · Video ─────────────────────────────────────────
with col_visual:

    # 4. Hero Image
    st.markdown('<div class="ce-section">🎨 Hero Image</div>', unsafe_allow_html=True)
    if img_bytes:
        st.markdown(
            '<div class="ce-card"><div class="ce-card-label">Campaign Hero Image '
            '<span class="ce-badge ce-badge-flux">Flux Free</span></div>',
            unsafe_allow_html=True,
        )
        st.image(img_bytes, use_column_width=True)
        with st.expander("🔍 Image prompt"):
            st.markdown(f'<div class="ce-prompt">{img_prompt_used}</div>', unsafe_allow_html=True)
        st.download_button("⬇  Download Hero Image (.png)", data=img_bytes,
            file_name=f"{product.replace(' ','_')}_hero.png", mime="image/png",
            use_container_width=True)
    else:
        err = errors.get("image", "")
        if "402" in err or "credits" in err.lower():
            st.warning("⚠️ **Insufficient OpenRouter credits.** Top up at [openrouter.ai/settings/credits](https://openrouter.ai/settings/credits) then re-run.")
        elif err:
            st.error(f"**Image error:** {err}")
        else:
            st.markdown(
                '<div class="ce-card" style="text-align:center;padding:44px 20px;">'
                '<div style="font-size:2.8rem;margin-bottom:12px;">🎨</div>'
                '<div style="color:#2a2f45;font-size:0.84rem;">Image unavailable</div></div>',
                unsafe_allow_html=True,
            )

    # 5. Video
    st.markdown('<div class="ce-section" style="margin-top:24px;">🎬 Promotional Video</div>', unsafe_allow_html=True)
    if video_bytes:
        st.markdown(
            '<div class="ce-card"><div class="ce-card-label">Video Clip '
            '<span class="ce-badge ce-badge-wan">moviepy · local</span></div>',
            unsafe_allow_html=True,
        )
        st.video(video_bytes)
        with st.expander("🔍 Motion prompt"):
            st.markdown(f'<div class="ce-prompt">{motion_used}</div>', unsafe_allow_html=True)
        st.download_button("⬇  Download Video (.mp4)", data=video_bytes,
            file_name=f"{product.replace(' ','_')}_clip.mp4", mime="video/mp4",
            use_container_width=True)
    elif img_bytes:
        st.error(f"**Video error:** {errors.get('video', 'unknown error')}")
    else:
        st.markdown(
            '<div class="ce-card" style="text-align:center;padding:44px 20px;">'
            '<div style="font-size:2.8rem;margin-bottom:12px;">🎬</div>'
            '<div style="color:#64748b;font-size:0.84rem;">Video unavailable — install moviepy to enable</div></div>',
            unsafe_allow_html=True,
        )

# ── FULL WIDTH: Voiceover → Self-Critique → Channel Adaptation ───────────────

# 6. Voiceover
st.markdown("---")
st.markdown('<div class="ce-section">🔊 Voiceover Script & Audio</div>', unsafe_allow_html=True)
if audio_bytes:
    # Detect engine from annotated script prefix; strip prefix for clean display
    _vo_engine = "edge-tts · neural"
    _vo_fmt    = "audio/mp3"
    _vo_ext    = "mp3"
    _vo_mime   = "audio/mpeg"
    _vo_script = voiceover_script or ""
    if _vo_script.startswith("[pyttsx3"):
        _vo_engine = "pyttsx3 · offline"
        _vo_fmt    = "audio/wav"
        _vo_ext    = "wav"
        _vo_mime   = "audio/wav"
    # Strip the [engine] prefix line so only the clean script text is shown
    _vo_script_display = "\n".join(
        line for line in _vo_script.splitlines()
        if not (line.strip().startswith("[") and line.strip().endswith("]"))
    ).strip()

    st.markdown(
        f'<div class="ce-card">'
        f'<div class="ce-card-label">Voiceover '
        f'<span class="ce-badge ce-badge-tts">{_vo_engine}</span></div>'
        f'<div style="font-size:0.72rem;font-weight:700;letter-spacing:0.08em;'
        f'text-transform:uppercase;color:#7c8a9e;margin-bottom:8px;">📄 Script</div>'
        f'<div class="ce-blog" style="background:#06080f;border:1px solid rgba(255,255,255,0.05);'
        f'border-radius:8px;padding:14px 16px;font-size:0.83rem;line-height:1.8;color:#94a3b8;">'
        f'{_vo_script_display}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.audio(audio_bytes, format=_vo_fmt)
    st.download_button(f"⬇ Download Voiceover (.{_vo_ext})", data=audio_bytes,
        file_name=f"{product.replace(' ','_')}_voiceover.{_vo_ext}", mime=_vo_mime,
        use_container_width=True)
else:
    st.warning(f"Voiceover unavailable: {errors.get('voice', 'unknown error')}")

# ── 7. AI Self-Critique ───────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="ce-section">🔍 AI Self-Critique</div>', unsafe_allow_html=True)

with st.status("Running AI self-critique on all text assets…", expanded=False) as s:
    t0 = time.time()
    try:
        tagline, blog, social, final_verdict, retries, critique_history = run_critique_loop(
            product, audience, tone, tagline, blog, social,
            generate_tagline, generate_blog, generate_social,
        )
        all_pass = all(final_verdict[k]["pass"] for k in ("tagline", "blog", "social"))
        lbl = f"✅ All assets passed · {retries} retr{'y' if retries==1 else 'ies'} · {round(time.time()-t0,1)}s" if all_pass \
            else f"⚠️ Some assets still failing after {retries} retries · {round(time.time()-t0,1)}s"
        s.update(label=lbl, state="complete" if all_pass else "error")
    except Exception as e:
        s.update(label="❌ Critique error", state="error")
        st.warning(f"Critique error: {e}")

all_pass = all(final_verdict[k]["pass"] for k in ("tagline", "blog", "social"))
overall_badge = '<span class="ce-badge ce-badge-pass">ALL PASS</span>' if all_pass \
    else '<span class="ce-badge ce-badge-warn">NEEDS REVIEW</span>'
verdict_html = (
    f'<div class="ce-card"><div class="ce-card-label">'
    f'Critic Verdict · {retries} retr{"y" if retries==1 else "ies"} used {overall_badge}</div>'
)
for key, lbl in [("tagline", "Tagline"), ("blog", "Blog"), ("social", "Social")]:
    v = final_verdict[key]
    badge = '<span class="ce-badge ce-badge-pass">PASS</span>' if v["pass"] \
        else '<span class="ce-badge ce-badge-fail">FAIL</span>'
    issue = f'<div class="ce-verdict-issue">↳ {v["issue"]}</div>' if not v["pass"] and v.get("issue") else ""
    verdict_html += (
        f'<div class="ce-verdict-row">'
        f'<span class="ce-verdict-label">{lbl}</span>'
        f'<div>{badge}{issue}</div></div>'
    )
verdict_html += "</div>"
st.markdown(verdict_html, unsafe_allow_html=True)

if retries > 0:
    with st.expander("📋 View critic-improved text assets"):
        st.markdown(f"**Tagline (revised):** {tagline}")
        st.markdown(f"**Blog (revised):**\n\n{blog}")

# ── 8. Channel Adaptation ─────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="ce-section">📡 Channel Adaptation</div>', unsafe_allow_html=True)
selected_channel = st.selectbox("Adapt for channel", CHANNELS, key="channel_select")
if st.button("Adapt Text Assets", key="adapt_btn"):
    with st.spinner(f"Adapting for {selected_channel}…"):
        try:
            adapted = adapt_for_channel(selected_channel, tagline, blog, social)
            a_social = adapted.get("social", {})
            a_tw = a_social.get("twitter", ""); a_ig = a_social.get("instagram", ""); a_li = a_social.get("linkedin", "")
            st.markdown(
                f'<div class="ce-card"><div class="ce-card-label">Adapted for {selected_channel} '
                f'<span class="ce-badge">channel adaptation</span></div>'
                f'<div class="ce-tagline" style="font-size:1.3rem;">{adapted.get("tagline","")}</div>'
                f'<div class="ce-blog" style="margin-top:14px;">{adapted.get("blog","")}</div>'
                '<div class="ce-social-label tw" style="margin-top:14px;">𝕏 Twitter / X</div>'
                f'<div class="ce-social-box">{a_tw}</div>'
                '<div class="ce-social-label ig">◎ Instagram</div>'
                f'<div class="ce-social-box">{a_ig}</div>'
                '<div class="ce-social-label li">in LinkedIn</div>'
                f'<div class="ce-social-box">{a_li}</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        except Exception as e:
            st.error(f"Adaptation error: {e}")

# ── 9. Summary bar ────────────────────────────────────────────────────────────
total_time  = round(time.time() - t_start, 1)
assets_done = sum([tagline is not None, blog is not None, social is not None,
                   audio_bytes is not None, img_bytes is not None, video_bytes is not None])

st.markdown("---")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Total Time",   f"{total_time}s")
c2.metric("Assets",       f"{assets_done} / 6")
c3.metric("Critic",       f"{retries} retr{'y' if retries==1 else 'ies'}")
c4.metric("Product",      product[:14] + ("…" if len(product)>14 else ""))
c5.metric("Audience",     audience[:14] + ("…" if len(audience)>14 else ""))
c6.metric("Tone",         tone.capitalize())
