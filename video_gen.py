# video_gen.py — AI Content Engine Pro
# Promotional Video — local moviepy 2.x animation (free, no API key needed)
#
# Uses moviepy 2.x API (import directly from moviepy, NOT moviepy.editor)
# Animates the hero image with a smooth Ken Burns zoom/pan → MP4
#
# Requirements: pip install moviepy pillow numpy

import io
import tempfile
import os
import numpy as np
from PIL import Image
from config import VIDEO_DURATION

# ── Motion descriptions keyed by tone (shown in UI) ──────────────────────────
_MOTION_MAP = {
    "playful":       "Gentle bouncy zoom-in, bright colours pop, playful light pulses, camera drifts slowly sideways.",
    "premium":       "Slow cinematic push-in, elegant light shifts, background bokeh shimmers softly, luxurious pace.",
    "eco":           "Peaceful drift forward, soft natural light filters through, subtle breeze movement, organic feel.",
    "professional":  "Clean steady zoom-in, crisp constant lighting, confident minimal motion, precise and sharp.",
    "inspirational": "Epic slow push toward horizon, golden light flares gently, camera tilts upward, uplifting scale.",
}
_DEFAULT_MOTION = "Slow cinematic push-in, soft light shifts gently, background mostly still, smooth and professional."


def build_motion_prompt(product: str, tone: str) -> str:
    motion = _MOTION_MAP.get(tone.lower(), _DEFAULT_MOTION)
    return (
        f"Product showcase for {product}. "
        f"{motion} "
        f"No text overlays, no logos. Smooth, high-quality, {VIDEO_DURATION} seconds. "
        f"[Generated locally with moviepy Ken Burns animation]"
    )


def _get_zoom_params(tone: str):
    """Return (zoom_start, zoom_end, pan_x_end, pan_y_end) per tone."""
    params = {
        "playful":       (1.05, 1.22,  20,  10),
        "premium":       (1.00, 1.18,   0,  -8),
        "eco":           (1.02, 1.15,  10,  12),
        "professional":  (1.00, 1.14,   0,   0),
        "inspirational": (1.02, 1.20,   0, -15),
    }
    return params.get(tone.lower(), (1.02, 1.16, 0, 0))


def generate_video(image_bytes: bytes, product: str, tone: str):
    """
    Animate the hero image with Ken Burns zoom/pan using moviepy 2.x.
    Returns (mp4_bytes, motion_description).
    """
    # moviepy 2.x: import directly from moviepy, not moviepy.editor
    from moviepy import VideoClip

    motion_desc = build_motion_prompt(product, tone)

    fps          = 24
    duration     = float(VIDEO_DURATION)
    out_w, out_h = 512, 512

    # Load & upscale image to give zoom headroom
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((1024, 1024), Image.LANCZOS)
    src_w, src_h = img.size
    img_np = np.array(img)   # shape: (H, W, 3) uint8

    zoom_start, zoom_end, pan_x_end, pan_y_end = _get_zoom_params(tone)

    def make_frame(t: float) -> np.ndarray:
        """Return one RGB frame (H×W×3 uint8) at time t seconds."""
        progress = t / duration
        # Smooth ease-in-out (cubic Hermite)
        ease = progress * progress * (3.0 - 2.0 * progress)

        zoom  = zoom_start + (zoom_end - zoom_start) * ease
        pan_x = pan_x_end * ease
        pan_y = pan_y_end * ease

        crop_w = int(src_w / zoom)
        crop_h = int(src_h / zoom)

        cx = src_w / 2.0 + pan_x
        cy = src_h / 2.0 + pan_y

        x1 = int(cx - crop_w / 2)
        y1 = int(cy - crop_h / 2)
        x1 = max(0, min(x1, src_w - crop_w))
        y1 = max(0, min(y1, src_h - crop_h))
        x2 = x1 + crop_w
        y2 = y1 + crop_h

        cropped   = img_np[y1:y2, x1:x2]
        frame_img = Image.fromarray(cropped).resize((out_w, out_h), Image.LANCZOS)
        return np.array(frame_img)

    clip = VideoClip(make_frame, duration=duration)
    clip = clip.with_fps(fps)   # moviepy 2.x uses with_fps() not set_fps()

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        clip.write_videofile(
            tmp_path,
            fps=fps,
            codec="libx264",
            audio=False,
            preset="ultrafast",
            ffmpeg_params=["-crf", "28"],
            logger=None,
        )
        with open(tmp_path, "rb") as f:
            mp4_bytes = f.read()
    finally:
        clip.close()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return mp4_bytes, motion_desc
