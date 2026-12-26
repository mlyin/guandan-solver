"""
3Blue1Brown-style 1920x1080 @ 30fps vector animation renderer for
"How an AI Learns Guan Dan" — tailored for a college-ML refresher.

Uses:
- STIXGeneral (Computer Modern / publication math serif) + Avenir Next typography
- matplotlib.mathtext (300 DPI transparent LaTeX equations, zero TeXLive required)
- Smooth Manim-style cubic easing, progressive arrow/curve drawing, neural pulses,
  animated cards, 2v2 duplicate seat-swap animation, and CRN rollout trees
- 10-core parallel frame rendering piped straight into ffmpeg H.264 + AAC muxing
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build"
MATH_DIR = BUILD_DIR / "math_cache"
MATH_DIR.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
FPS = 30

# Iconic 3Blue1Brown color palette
BG = (12, 15, 22)
BG_PANEL = (20, 26, 38)
GRID_COL = (24, 34, 48)
CREAM = (242, 244, 248)
MUTED = (152, 163, 182)
TEAL = (88, 196, 221)       # 3B1B Blue/Teal (inputs / state / Team A)
GOLD = (244, 208, 63)       # 3B1B Yellow/Gold (weights / highlights / wilds)
PURPLE = (177, 137, 214)    # 3B1B Lavender/Purple (hidden layers)
GREEN = (131, 193, 103)     # 3B1B Green (wins / skip connections / viable)
CORAL = (252, 98, 85)       # 3B1B Red/Coral (loss / blunders / Team B)
WHITE = (255, 255, 255)

FONT_SERIF = "/System/Library/Fonts/Supplemental/STIXGeneral.otf"
FONT_SERIF_BOLD = "/System/Library/Fonts/Supplemental/STIXGeneralBol.otf"
FONT_SERIF_ITALIC = "/System/Library/Fonts/Supplemental/STIXGeneralItalic.otf"
FONT_SANS = "/System/Library/Fonts/Avenir Next.ttc"
FONT_MONO = "/System/Library/Fonts/Menlo.ttc"


def load_font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size, index=index)
    except Exception:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Georgia.ttf", size)


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def smooth(t: float) -> float:
    t = clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def smoother(t: float) -> float:
    t = clamp01(t)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend_col(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = clamp01(t)
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def fade(col: Tuple[int, int, int], alpha: float, bg: Tuple[int, int, int] = BG) -> Tuple[int, int, int]:
    return blend_col(bg, col, clamp01(alpha))


# ==============================================================================
# Pre-render crisp Computer Modern LaTeX equations with matplotlib.mathtext
# ==============================================================================
EQUATION_SPECS = {
    "x_vec": (r"$\mathbf{x} \in \mathbb{R}^{112}$", "#58C4DD", 34),
    "fc1_eq": (r"$\mathbf{h}_1 = \mathrm{SiLU}(W_1 \mathbf{x} + \mathbf{b}_1)$", "#F4D03F", 30),
    "res_eq": (r"$\mathbf{h}_2 = \mathrm{SiLU}(W_2 \mathbf{h}_1 + \mathbf{b}_2) + \mathbf{h}_1$", "#83C167", 30),
    "q_eq": (r"$Q_\theta(s, a) \in [-4, +4]$", "#F4D03F", 30),
    "loss_eq": (
        r"$\mathcal{L} = \mathcal{L}_{\mathrm{SmoothL1}} + 0.50\,\mathcal{L}_{\mathrm{CE}} + 1.55\,\mathcal{L}_{\mathrm{ListNet}}$",
        "#F2F4F8",
        28,
    ),
    "bt_eq": (
        r"$\mathcal{L}_{\mathrm{BT}} = \log\!\left(1 + e^{-1.4\,(Q(a_{\mathrm{win}}) - Q(a_{\mathrm{lose}}))}\right)$",
        "#B189D6",
        25,
    ),
    "crn_eq": (
        r"$\Delta_{\mathrm{CRN}}(a_i) = \frac{1}{14}\sum_{k=1}^{14} R(\mathrm{deal}_k, a_i) - \bar{R}$",
        "#58C4DD",
        26,
    ),
}


def build_math_cache() -> Dict[str, Path]:
    plt.rcParams["mathtext.fontset"] = "cm"
    paths: Dict[str, Path] = {}
    for key, (tex, color, pt) in EQUATION_SPECS.items():
        out = MATH_DIR / f"{key}.png"
        fig = plt.figure(figsize=(10, 1.8), dpi=220)
        fig.patch.set_alpha(0.0)
        fig.text(0.5, 0.5, tex, color=color, fontsize=pt, ha="center", va="center")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", transparent=True, bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGBA")
        # Crop tightly to non-transparent pixels
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)
        img.save(out)
        paths[key] = out
    return paths


# Global caches inside worker processes
_FONTS: Dict[str, ImageFont.FreeTypeFont] = {}
_MATH_IMGS: Dict[str, Image.Image] = {}
_BG_BASE: Image.Image | None = None


def init_worker() -> None:
    global _FONTS, _MATH_IMGS, _BG_BASE
    _FONTS = {
        "hero": load_font(FONT_SERIF_BOLD, 74),
        "title": load_font(FONT_SERIF_BOLD, 44),
        "h2": load_font(FONT_SERIF_BOLD, 34),
        "h3": load_font(FONT_SERIF_BOLD, 27),
        "body": load_font(FONT_SANS, 23, index=0),
        "body_b": load_font(FONT_SANS, 23, index=5),
        "sm": load_font(FONT_SANS, 19, index=0),
        "sm_b": load_font(FONT_SANS, 19, index=5),
        "xs": load_font(FONT_SANS, 16, index=5),
        "mono": load_font(FONT_MONO, 19),
        "mono_lg": load_font(FONT_MONO, 25),
        "caption": load_font(FONT_SANS, 25, index=5),
        "pill": load_font(FONT_SANS, 15, index=5),
        "card_r": load_font(FONT_SANS, 24, index=5),
        "card_s": load_font(FONT_SERIF, 32),
    }
    for key in EQUATION_SPECS:
        p = MATH_DIR / f"{key}.png"
        if p.exists():
            _MATH_IMGS[key] = Image.open(p).convert("RGBA")

    # Pre-render subtle midnight background with radial vignette & faint coordinate grid
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W * 0.5) / (W * 0.65)
    dy = (yy - H * 0.46) / (H * 0.65)
    r2 = np.clip(dx * dx + dy * dy, 0.0, 1.5)
    glow = np.exp(-r2 * 1.45)

    arr = np.zeros((H, W, 3), dtype=np.float32)
    arr[:, :, 0] = BG[0] + 10.0 * glow
    arr[:, :, 1] = BG[1] + 14.0 * glow
    arr[:, :, 2] = BG[2] + 22.0 * glow

    # Faint 3B1B grid lines
    grid_alpha = 0.25 * np.exp(-r2 * 0.85)
    for gx in range(60, W, 60):
        arr[:, gx, 0] = arr[:, gx, 0] * (1 - grid_alpha[:, gx]) + 45 * grid_alpha[:, gx]
        arr[:, gx, 1] = arr[:, gx, 1] * (1 - grid_alpha[:, gx]) + 72 * grid_alpha[:, gx]
        arr[:, gx, 2] = arr[:, gx, 2] * (1 - grid_alpha[:, gx]) + 95 * grid_alpha[:, gx]
    for gy in range(60, H, 60):
        arr[gy, :, 0] = arr[gy, :, 0] * (1 - grid_alpha[gy, :]) + 45 * grid_alpha[gy, :]
        arr[gy, :, 1] = arr[gy, :, 1] * (1 - grid_alpha[gy, :]) + 72 * grid_alpha[gy, :]
        arr[gy, :, 2] = arr[gy, :, 2] * (1 - grid_alpha[gy, :]) + 95 * grid_alpha[gy, :]

    _BG_BASE = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def paste_math(
    img: Image.Image,
    key: str,
    cx: int,
    cy: int,
    alpha: float = 1.0,
    max_w: int | None = None,
    max_h: int | None = None,
    scale: float = 1.0,
) -> None:
    if alpha <= 0.01 or key not in _MATH_IMGS:
        return
    m = _MATH_IMGS[key]
    eff_scale = scale
    if max_w is not None and m.width * eff_scale > max_w:
        eff_scale = min(eff_scale, max_w / m.width)
    if max_h is not None and m.height * eff_scale > max_h:
        eff_scale = min(eff_scale, max_h / m.height)
    if abs(eff_scale - 1.0) > 0.01:
        nw = max(1, int(m.width * eff_scale))
        nh = max(1, int(m.height * eff_scale))
        m = m.resize((nw, nh), Image.Resampling.LANCZOS)
    if alpha < 0.99:
        r, g, b, a = m.split()
        a = a.point(lambda v: int(v * alpha))
        m = Image.merge("RGBA", (r, g, b, a))
    img.paste(m, (int(cx - m.width / 2), int(cy - m.height / 2)), m)


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((cx - tw / 2, cy - th / 2 - bbox[1]), text, font=font, fill=fill)


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: Tuple[int, int, int],
    progress: float = 1.0,
    width: int = 4,
    head_len: float = 15.0,
) -> None:
    p = smooth(progress)
    if p <= 0.01:
        return
    ex = lerp(x0, x1, p)
    ey = lerp(y0, y1, p)
    draw.line((x0, y0, ex, ey), fill=color, width=width)
    if p > 0.72:
        hp = smooth((p - 0.72) / 0.28)
        ang = math.atan2(y1 - y0, x1 - x0)
        hl = head_len * hp
        a1 = ang + math.pi * 0.82
        a2 = ang - math.pi * 0.82
        pts = [
            (ex, ey),
            (ex + math.cos(a1) * hl, ey + math.sin(a1) * hl),
            (ex + math.cos(a2) * hl, ey + math.sin(a2) * hl),
        ]
        draw.polygon(pts, fill=color)


def draw_card(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    rank: str,
    suit: str,
    w: float = 88,
    h: float = 122,
    wild: bool = False,
    red: bool = False,
    alpha: float = 1.0,
    highlight_col: Tuple[int, int, int] | None = None,
) -> None:
    if alpha <= 0.02:
        return
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    card_bg = fade((254, 246, 214) if wild else (248, 246, 240), alpha)
    border = fade(highlight_col if highlight_col else (GOLD if wild else (195, 198, 205)), alpha)
    ink = fade((196, 38, 48) if red else (22, 28, 38), alpha)

    draw.rounded_rectangle((x0, y0, x1, y1), radius=12, fill=card_bg, outline=border, width=3 if (wild or highlight_col) else 2)
    draw.text((x0 + 10, y0 + 7), rank, font=_FONTS["card_r"], fill=ink)
    draw_centered_text(draw, cx, cy + 12, suit, _FONTS["card_s"], ink)
    if wild:
        draw.rounded_rectangle((x1 - 46, y0 + 8, x1 - 6, y0 + 28), radius=5, fill=fade((180, 80, 12), alpha))
        draw_centered_text(draw, x1 - 26, y0 + 18, "WILD", _FONTS["xs"], fade(WHITE, alpha))


def draw_box(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    outline: Tuple[int, int, int],
    alpha: float = 1.0,
    fill: Tuple[int, int, int] = BG_PANEL,
    radius: int = 16,
    width: int = 2,
) -> None:
    if alpha <= 0.02:
        return
    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=radius,
        fill=fade(fill, alpha),
        outline=fade(outline, alpha),
        width=width,
    )


def draw_header_and_caption(
    draw: ImageDraw.ImageDraw,
    ch_idx: int,
    ch_title: str,
    total_progress: float,
    caption: str,
    caption_alpha: float,
    show_header: bool = True,
) -> None:
    # Sleek top progress bar
    pw = int(W * clamp01(total_progress))
    draw.rectangle((0, 0, W, 5), fill=(22, 28, 40))
    if pw > 0:
        draw.rectangle((0, 0, pw, 5), fill=TEAL)

    if show_header:
        pill = f"CHAPTER {ch_idx} / 5" if 1 <= ch_idx <= 5 else ("OVERVIEW" if ch_idx == 0 else "SUMMARY")
        draw.rounded_rectangle((84, 34, 240, 68), radius=14, fill=(20, 42, 54), outline=TEAL, width=1)
        draw_centered_text(draw, 162, 51, pill, _FONTS["pill"], TEAL)
        draw.text((262, 28), ch_title, font=_FONTS["title"], fill=CREAM)
        draw.line((84, 92, W - 84, 92), fill=(36, 48, 66), width=1)

    # Clean bottom subtitle bar
    if caption and caption_alpha > 0.02:
        bbox = draw.textbbox((0, 0), caption, font=_FONTS["caption"])
        tw = bbox[2] - bbox[0]
        pad_x = 34
        bx0 = max(60, W / 2 - tw / 2 - pad_x)
        bx1 = min(W - 60, W / 2 + tw / 2 + pad_x)
        draw.rounded_rectangle(
            (bx0, 968, bx1, 1036),
            radius=18,
            fill=fade((16, 22, 33), caption_alpha * 0.92),
            outline=fade((58, 78, 102), caption_alpha * 0.7),
            width=1,
        )
        draw_centered_text(draw, W / 2, 1002, caption, _FONTS["caption"], fade(CREAM, caption_alpha))


# ==============================================================================
# SCENE RENDERERS (7 Chapters synchronized cleanly to timeline beats!)
# ==============================================================================

def render_intro(img: Image.Image, draw: ImageDraw.ImageDraw, lt: float, beats: list) -> None:
    # Fade in main 3Blue1Brown hero title
    a_title = smooth(lt / 1.4)
    draw_centered_text(draw, W / 2, 225, "How an AI Learns Guan Dan", _FONTS["hero"], fade(CREAM, a_title))
    draw_centered_text(
        draw,
        W / 2,
        305,
        "A visual refresher on neural networks, Q-values & Monte Carlo search",
        _FONTS["h3"],
        fade(TEAL, smooth((lt - 0.5) / 1.2)),
    )

    # Floating Guan Dan cards in center
    cards = [
        ("RJ", "★", False, True, -330),
        ("4", "♥", True, True, -110),
        ("8", "♠", False, False, 110),
        ("8", "♣", False, False, 330),
    ]
    for i, (r, s, wld, rd, dx) in enumerate(cards):
        ca = smooth((lt - 0.9 - i * 0.2) / 0.8)
        bob = math.sin(lt * 1.8 + i * 1.1) * 7.0
        draw_card(draw, W / 2 + dx, 485 + bob, r, s, w=110, h=152, wild=wld, red=rd, alpha=ca)

    # Beat 1 -> 3-pill core ML recipe banner
    b1_t = lt - (beats[1]["start"] - beats[0]["start"])
    steps = [
        ("1. Numbers", "112D state vector", TEAL, -440),
        ("2. Matrices", "127,687 weights", GOLD, 0),
        ("3. Self-Play", "Nudge to win more", GREEN, 440),
    ]
    for idx, (head, sub, col, dx) in enumerate(steps):
        sa = smooth((b1_t - idx * 0.65) / 0.7)
        if sa > 0.01:
            cx = W / 2 + dx
            draw_box(draw, cx - 175, 685, cx + 175, 810, col, alpha=sa)
            draw_centered_text(draw, cx, 725, head, _FONTS["h2"], fade(col, sa))
            draw_centered_text(draw, cx, 773, sub, _FONTS["body"], fade(CREAM, sa))
            if idx < 2:
                draw_arrow(draw, cx + 185, 748, cx + 255, 748, fade(MUTED, sa), progress=sa)


def render_features(img: Image.Image, draw: ImageDraw.ImageDraw, lt: float, beats: list) -> None:
    t0 = beats[0]["start"]
    b1 = lt - (beats[1]["start"] - t0)
    b2 = lt - (beats[2]["start"] - t0)
    b3 = lt - (beats[3]["start"] - t0)
    b4 = lt - (beats[4]["start"] - t0)

    # Left: Your Hand + Candidate Move
    a_left = smooth(lt / 0.9)
    draw_box(draw, 84, 136, 560, 560, TEAL, alpha=a_left)
    draw.text((112, 156), "Table State  (Level 4)", font=_FONTS["h3"], fill=fade(TEAL, a_left))

    hand_cards = [
        ("RJ", "★", False, True, 165, 290),
        ("4", "♥", True, True, 270, 290),
        ("A", "♠", False, False, 375, 290),
        ("K", "♦", False, True, 480, 290),
        ("8", "♠", False, False, 215, 455),
        ("8", "♣", False, False, 320, 455),
        ("9", "♦", False, True, 425, 455),
    ]
    for r, s, wld, rd, cx, cy in hand_cards:
        draw_card(draw, cx, cy, r, s, w=82, h=114, wild=wld, red=rd, alpha=a_left)

    # Candidate Move box below
    a_cand = smooth(b1 / 0.8)
    draw_box(draw, 84, 595, 560, 885, GOLD, alpha=a_cand)
    draw.text((112, 616), "+ Candidate Action", font=_FONTS["h3"], fill=fade(GOLD, a_cand))
    draw.text((112, 668), "Play:  Straight 5–9", font=_FONTS["h2"], fill=fade(CREAM, a_cand))
    draw.text((112, 728), "• Reduces turns: 9 to 8", font=_FONTS["body"], fill=fade(GREEN, a_cand))
    draw.text((112, 768), "• Keeps 4-Bomb intact", font=_FONTS["body"], fill=fade(CREAM, a_cand))
    draw.text((112, 808), "• Preserves Red Joker", font=_FONTS["body"], fill=fade(CREAM, a_cand))

    # Sweeping arrows into 112D vector column
    draw_arrow(draw, 575, 360, 725, 440, fade(TEAL, a_cand), progress=b1 / 0.9)
    draw_arrow(draw, 575, 730, 725, 580, fade(GOLD, a_cand), progress=b1 / 0.9)

    # Center: 112-number vertical feature bar column
    vx0, vx1 = 755, 895
    vy0, vy1 = 195, 875
    a_vec = smooth(b1 / 0.8)
    paste_math(img, "x_vec", (vx0 + vx1) // 2, 154, alpha=a_vec, max_w=200, max_h=48)
    draw_box(draw, vx0, vy0, vx1, vy1, TEAL, alpha=a_vec, fill=(14, 20, 30), radius=12)

    # Draw 36 crisp colored horizontal feature bars representing the 112 slots
    rng_bars = [0.25, 0.5, 0.12, 0.37, 0.75, 0.25, 0.5, 0.88, 0.37, 0.62,
                0.78, 0.45, 0.82, 0.66, 0.3, 0.92, 0.4, 0.15, 0.6, 0.8, 0.55, 0.7, 0.2, 0.95,
                0.6, 0.45, 0.85, 0.7, 0.3, 0.9, 0.5, 0.4, 0.75, 0.2, 0.88, 0.65]
    bar_h = (vy1 - vy0 - 24) / len(rng_bars)
    for bi, val in enumerate(rng_bars):
        if bi < 10:
            col = TEAL
            active = smooth((b2 - bi * 0.04) / 0.4)
        elif bi < 24:
            col = GOLD
            active = smooth((b3 - (bi - 10) * 0.03) / 0.4)
        else:
            col = GREEN
            active = smooth((b4 - (bi - 24) * 0.03) / 0.4)
        by = vy0 + 12 + bi * bar_h
        bw = (vx1 - vx0 - 26) * val * (0.35 + 0.65 * active)
        draw.rounded_rectangle(
            (vx0 + 13, by + 2, vx0 + 13 + max(4, bw), by + bar_h - 3),
            radius=3,
            fill=fade(col, a_vec * (0.4 + 0.6 * active)),
        )

    # Right: 3 Annotated Block Cards syncing with Beats 2, 3, 4
    blocks = [
        (
            b2, 165, 375, TEAL,
            "Slots 0 – 29   (Card Counting)",
            "• 15 bins: your hand in Level Order",
            "• 15 bins: remaining unseen cards",
            "Level 4 or Level 8  always maps to slot 14!",
        ),
        (
            b3, 405, 615, GOLD,
            "Slots 30 – 73   (Context & Action)",
            "• Card counts for Partner & Opponents",
            "• Active trick target & candidate combo",
            "Flags: PASS?  Bomb?  Breaks 4-kind?",
        ),
        (
            b4, 645, 865, GREEN,
            "Slots 74 – 111   (Strategy & Threats)",
            "• Hand Partition: turns before vs. after",
            "• Unseen Red Jokers, Level cards, 4+ threats",
            "Endgame: 1-turn checkmate detector!",
        ),
    ]
    for bt, y0, y1, col, head, l1, l2, l3 in blocks:
        ba = smooth(bt / 0.8)
        if ba > 0.01:
            ymid = (y0 + y1) / 2
            draw_arrow(draw, vx1 + 14, ymid, 985, ymid, fade(col, ba), progress=ba)
            draw_box(draw, 998, y0, 1835, y1, col, alpha=ba)
            draw.text((1028, y0 + 20), head, font=_FONTS["h3"], fill=fade(col, ba))
            draw.text((1028, y0 + 68), l1, font=_FONTS["body"], fill=fade(CREAM, ba))
            draw.text((1028, y0 + 106), l2, font=_FONTS["body"], fill=fade(CREAM, ba))
            draw.text((1028, y0 + 148), l3, font=_FONTS["sm_b"], fill=fade(col, ba))


def render_mlp(img: Image.Image, draw: ImageDraw.ImageDraw, lt: float, beats: list) -> None:
    t0 = beats[0]["start"]
    b1 = lt - (beats[1]["start"] - t0)
    b2 = lt - (beats[2]["start"] - t0)
    b3 = lt - (beats[3]["start"] - t0)
    b4 = lt - (beats[4]["start"] - t0)

    # Layer column x-coordinates
    cols = [
        (240, 7, TEAL, "Input x", "112 dims"),
        (580, 9, PURPLE, "Hidden 1", "224 units"),
        (920, 9, PURPLE, "Hidden 2", "224 units"),
        (1260, 9, PURPLE, "Hidden 3", "224 units"),
    ]
    cy_center = 475
    node_r = 13

    def node_positions(x: int, count: int) -> List[Tuple[float, float]]:
        span = 410
        step = span / max(1, count - 1)
        return [(x, cy_center - span / 2 + i * step) for i in range(count)]

    all_nodes = [node_positions(x, n) for x, n, _, _, _ in cols]
    # Output heads at x = 1600
    val_node = (1595, 340)
    out_nodes = [(1595, 480 + i * 42) for i in range(6)]

    a_net = smooth(lt / 1.0)

    # Draw neural connections with traveling signal wave!
    pulse_x = (lt * 320) % 1900

    for li in range(3):
        src_pts = all_nodes[li]
        dst_pts = all_nodes[li + 1]
        highlight = 1.0 if (li == 0 and b1 > 0 and b2 < 0) or (li >= 1 and b2 > 0 and b3 < 0) else 0.35
        for si, (x0, y0) in enumerate(src_pts):
            for di, (x1, y1) in enumerate(dst_pts):
                if (si + di) % 2 == 0 or li == 0:
                    dist_pulse = abs((x0 + x1) / 2 - pulse_x)
                    glow = math.exp(-(dist_pulse / 160.0) ** 2)
                    base_c = GOLD if li == 0 and b1 > 0 and b2 < 0 else (PURPLE if li >= 1 else TEAL)
                    col = blend_col((30, 38, 54), base_c, a_net * (0.22 + 0.35 * highlight + 0.4 * glow))
                    draw.line((x0, y0, x1, y1), fill=col, width=1 if glow < 0.5 else 2)

    # Connections from Hidden 3 -> Value Head & Outcome Head
    a_heads = smooth(b3 / 0.8)
    for x0, y0 in all_nodes[3]:
        c_v = blend_col((30, 38, 54), GOLD, a_net * (0.25 + 0.55 * a_heads))
        draw.line((x0, y0, val_node[0], val_node[1]), fill=c_v, width=2 if a_heads > 0.4 else 1)
        for ox, oy in out_nodes[::2]:
            c_o = blend_col((30, 38, 54), GREEN, a_net * (0.18 + 0.45 * a_heads))
            draw.line((x0, y0, ox, oy), fill=c_o, width=1)

    # Residual Skip Connection Arcs over Hidden 2 and Hidden 3 (Beat 2!)
    a_skip = smooth(b2 / 0.9)
    if a_skip > 0.01:
        for sx0, sx1 in [(580, 920), (920, 1260)]:
            pts = []
            steps = 32
            n_draw = max(2, int(steps * a_skip))
            for k in range(n_draw + 1):
                u = k / steps
                px = lerp(sx0, sx1, u)
                py = 240 - math.sin(u * math.pi) * 90
                pts.append((px, py))
            draw.line(pts, fill=fade(GREEN, a_skip), width=5)
            if a_skip > 0.85:
                draw_centered_text(draw, (sx0 + sx1) / 2, 134, "+ skip (h)", _FONTS["sm_b"], fade(GREEN, a_skip))

    # Draw nodes cleanly on top of edges
    for li, (x, _n, col, title, sub) in enumerate(cols):
        for nx, ny in all_nodes[li]:
            draw.ellipse(
                (nx - node_r, ny - node_r, nx + node_r, ny + node_r),
                fill=fade((16, 22, 34), a_net),
                outline=fade(col, a_net),
                width=3,
            )
        draw_centered_text(draw, x, 725, title, _FONTS["h3"], fade(col, a_net))
        draw_centered_text(draw, x, 758, sub, _FONTS["sm"], fade(MUTED, a_net))

    # Draw Output Head nodes & labels
    draw.ellipse(
        (val_node[0] - 20, val_node[1] - 20, val_node[0] + 20, val_node[1] + 20),
        fill=fade((38, 32, 14), a_net),
        outline=fade(GOLD, a_net),
        width=4,
    )
    draw.text((1635, 310), "Value Head", font=_FONTS["h3"], fill=fade(GOLD, a_net))
    draw.text((1635, 345), "Q(s,a) = +1.74", font=_FONTS["mono"], fill=fade(CREAM, a_net))

    labels_6 = ["1-2W", "1-3W", "1-4W", "1-4L", "1-3L", "1-2L"]
    probs_6 = [0.42, 0.24, 0.14, 0.09, 0.06, 0.05]
    for oi, ((ox, oy), lbl, pr) in enumerate(zip(out_nodes, labels_6, probs_6)):
        oc = GREEN if oi < 3 else CORAL
        draw.ellipse((ox - 10, oy - 10, ox + 10, oy + 10), fill=fade((18, 26, 32), a_net), outline=fade(oc, a_net), width=3)
        draw.text((1622, oy - 11), lbl, font=_FONTS["mono"], fill=fade(MUTED, a_net))
        bw = int(155 * pr * (0.2 + 0.8 * a_heads))
        draw.rounded_rectangle((1688, oy - 8, 1688 + max(4, bw), oy + 8), radius=4, fill=fade(oc, a_net))

    # Dynamic Equation Overlay & Per-Layer Parameter Badges (sized cleanly above bottom bar!)
    if b1 > 0 and b2 < 0.2:
        a_e1 = smooth(b1 / 0.6) * (1.0 - smooth((b2 + 0.2) / 0.4))
        paste_math(img, "fc1_eq", 920, 155, alpha=a_e1, max_w=640, max_h=52)
    elif b2 >= 0.2 and b3 < 0.2:
        a_e2 = smooth((b2 - 0.2) / 0.6) * (1.0 - smooth((b3 + 0.2) / 0.4))
        paste_math(img, "res_eq", 920, 798, alpha=a_e2, max_w=680, max_h=48)
    elif b3 >= 0.2 and b4 < 0.2:
        a_e3 = smooth((b3 - 0.2) / 0.6) * (1.0 - smooth((b4 + 0.2) / 0.4))
        paste_math(img, "q_eq", 920, 798, alpha=a_e3, max_w=520, max_h=46)

    # Parameter count breakdown bar along bottom (Beat 1..4 progressively lights up!)
    param_items = [
        ("fc1", "25,312", TEAL, smooth(b1 / 0.7)),
        ("fc2", "50,400", PURPLE, smooth(b2 / 0.7)),
        ("fc3", "50,400", PURPLE, smooth((b2 - 0.8) / 0.7)),
        ("value", "225", GOLD, smooth(b3 / 0.7)),
        ("outcome", "1,350", GREEN, smooth((b3 - 0.6) / 0.7)),
    ]
    px_start = 150
    for idx, (nm, cnt, col, pa) in enumerate(param_items):
        if pa > 0.01:
            bx = px_start + idx * 240
            draw_box(draw, bx, 845, bx + 205, 922, col, alpha=pa, radius=12)
            draw_centered_text(draw, bx + 102, 868, nm, _FONTS["sm"], fade(MUTED, pa))
            draw_centered_text(draw, bx + 102, 898, cnt, _FONTS["mono_lg"], fade(col, pa))
            if idx < len(param_items) - 1:
                draw_centered_text(draw, bx + 222, 884, "+", _FONTS["h2"], fade(MUTED, pa))

    a_tot = smooth(b4 / 0.8)
    if a_tot > 0.01:
        draw_centered_text(draw, 1372, 884, "=", _FONTS["h2"], fade(CREAM, a_tot))
        draw_box(draw, 1405, 840, 1815, 926, GOLD, alpha=a_tot, fill=(36, 32, 16), radius=14, width=3)
        draw_centered_text(draw, 1610, 883, "127,687 params", _FONTS["h2"], fade(GOLD, a_tot))


def render_training(img: Image.Image, draw: ImageDraw.ImageDraw, lt: float, beats: list) -> None:
    t0 = beats[0]["start"]
    b1 = lt - (beats[1]["start"] - t0)
    b2 = lt - (beats[2]["start"] - t0)
    b3 = lt - (beats[3]["start"] - t0)

    # LEFT PANEL: Gradient Descent Valley -> Out-of-Distribution Hallucination Pitfall
    a_l = smooth(lt / 0.8)
    draw_box(draw, 84, 136, 920, 560, TEAL if b1 < 0 else CORAL, alpha=a_l)

    if b1 < 0.2:
        draw.text((118, 160), "Gradient Descent on Prediction Error", font=_FONTS["h3"], fill=fade(TEAL, a_l))
        # Draw smooth quadratic valley y = a*(x-cx)^2 + base
        pts = []
        for k in range(80):
            u = k / 79.0
            x = lerp(155, 850, u)
            y = 485 - ((u - 0.55) ** 2) * 860
            pts.append((x, y))
        draw.line(pts, fill=fade(TEAL, a_l), width=5)
        # Golden ball rolling down the valley!
        u_ball = lerp(0.14, 0.55, smoother(lt / 4.2))
        bx = lerp(155, 850, u_ball)
        by = 485 - ((u_ball - 0.55) ** 2) * 860
        draw.ellipse((bx - 16, by - 16, bx + 16, by + 16), fill=GOLD, outline=WHITE, width=2)
        draw.text((155, 505), "Random Weights", font=_FONTS["sm"], fill=MUTED)
        draw.text((645, 505), "Low-Loss Weights", font=_FONTS["sm_b"], fill=GREEN)
    else:
        a_ood = smooth((b1 - 0.2) / 0.7)
        draw.text((118, 160), "The Naive Q-Learning Pitfall (Extrapolation)", font=_FONTS["h3"], fill=fade(CORAL, a_ood))
        # Bar chart showing Good Moves vs Unseen Blunder hallucinating +3.0!
        bars = [
            ("Single 6 (seen)", 0.45, TEAL),
            ("Full House (seen)", 0.62, TEAL),
            ("PASS (seen)", 0.30, TEAL),
            ("Trick-1 Bomb (UNSEEN!)", 0.94, CORAL),
        ]
        for i, (lbl, frac, col) in enumerate(bars):
            by = 230 + i * 74
            draw.text((125, by), lbl, font=_FONTS["sm_b"], fill=fade(CREAM if i < 3 else CORAL, a_ood))
            bw = int(420 * frac * smooth((b1 - 0.4 - i * 0.25) / 0.6))
            draw.rounded_rectangle((435, by - 2, 435 + max(4, bw), by + 30), radius=6, fill=fade(col, a_ood))
        draw.text(
            (125, 520),
            "Fix: train on BOTH good & bad moves inside the same state!",
            font=_FONTS["sm_b"],
            fill=fade(GOLD, a_ood),
        )

    # BOTTOM-LEFT PANEL: Multi-task Stage 1 Loss (Beat 2)
    a_loss = smooth(b2 / 0.8)
    if a_loss > 0.01:
        draw_box(draw, 84, 596, 920, 912, GOLD, alpha=a_loss)
        draw.text((118, 618), "Stage 1 Multi-Task Loss  (1,000 Hands)", font=_FONTS["h3"], fill=fade(GOLD, a_loss))
        paste_math(img, "loss_eq", 502, 706, alpha=a_loss, max_w=760, max_h=54)
        draw.text((118, 768), "• SmoothL1: calibrates expected level gain [-4, +4]", font=_FONTS["sm"], fill=fade(CREAM, a_loss))
        draw.text((118, 806), "• Cross-Entropy: calibrates 6 Pagat outcome probs", font=_FONTS["sm"], fill=fade(CREAM, a_loss))
        draw.text((118, 844), "• ListNet Ranking: forces Q(best) > Q(blunder)", font=_FONTS["sm_b"], fill=fade(GREEN, a_loss))

    # RIGHT PANEL: Real ML Lab Progression Chart + Checkpoint Selection (Beat 3)
    a_chart = smooth((b2 - 0.5) / 0.9)
    if a_chart > 0.01:
        draw_box(draw, 965, 136, 1835, 912, PURPLE, alpha=a_chart)
        draw.text((1000, 162), "Real ML Lab Training Curve (vs. Strong Heuristic)", font=_FONTS["h3"], fill=fade(CREAM, a_chart))
        paste_math(img, "bt_eq", 1400, 244, alpha=smooth(b3 / 0.7), max_w=760, max_h=56)

        # Axes
        ax0, ay0, ax1, ay1 = 1045, 700, 1785, 340
        draw.line((ax0, ay0, ax1, ay0), fill=fade(MUTED, a_chart), width=2)
        draw.line((ax0, ay0, ax0, ay1), fill=fade(MUTED, a_chart), width=2)
        # 50% dashed reference line
        y50 = lerp(ay0, ay1, (50 - 35) / 25.0)
        for gx in range(ax0, ax1, 18):
            draw.line((gx, y50, min(gx + 10, ax1), y50), fill=fade(GREEN, a_chart * 0.6), width=2)
        draw.text((ax0 - 54, y50 - 11), "50%", font=_FONTS["xs"], fill=fade(GREEN, a_chart))
        draw.text((ax0 - 54, ay0 - 11), "35%", font=_FONTS["xs"], fill=fade(MUTED, a_chart))
        draw.text((ax0 - 54, ay1 - 11), "60%", font=_FONTS["xs"], fill=fade(MUTED, a_chart))

        # Plot real DanZero-v2 checkpoints!
        pts_data = [
            ("WarmStart\n1,000 ep", 48.5, GOLD),
            ("RL Iter 1\n1,180 ep", 46.0, PURPLE),
            ("RL Iter 2\n1,360 ep", 42.0, PURPLE),
            ("RL Iter 3\n1,560 ep", 40.5, CORAL),
        ]
        coords = []
        for idx, (lbl, wr, col) in enumerate(pts_data):
            px = lerp(ax0 + 75, ax1 - 75, idx / 3.0)
            py = lerp(ay0, ay1, (wr - 35.0) / 25.0)
            coords.append((px, py, lbl, wr, col))

        prog_line = smooth(b3 / 1.4)
        for i in range(len(coords) - 1):
            seg_p = clamp01(prog_line * 3.0 - i)
            if seg_p > 0.01:
                x0, y0 = coords[i][0], coords[i][1]
                x1, y1 = coords[i + 1][0], coords[i + 1][1]
                draw.line((x0, y0, lerp(x0, x1, seg_p), lerp(y0, y1, seg_p)), fill=PURPLE, width=4)

        for idx, (px, py, lbl, wr, col) in enumerate(coords):
            da = smooth((b3 + 0.4 - idx * 0.35) / 0.5) if idx > 0 else a_chart
            if da > 0.01:
                r = 14 if idx == 0 else 10
                draw.ellipse((px - r, py - r, px + r, py + r), fill=fade(col, da), outline=fade(WHITE, da), width=2)
                draw_centered_text(draw, px, py - 30, f"{wr:.1f}%", _FONTS["sm_b"], fade(col, da))
                for li, line in enumerate(lbl.split("\n")):
                    draw_centered_text(draw, px, ay0 + 26 + li * 22, line, _FONTS["xs"], fade(MUTED, da))

        # Best Checkpoint Saved Callout Box
        a_best = smooth((b3 - 1.5) / 0.8)
        if a_best > 0.01:
            draw_box(draw, 1005, 780, 1795, 882, GOLD, alpha=a_best, fill=(32, 30, 18))
            draw_centered_text(
                draw,
                1400,
                814,
                "Best Checkpoint Automatically Kept  (No Drift Shipped!)",
                _FONTS["body_b"],
                fade(GOLD, a_best),
            )
            draw_centered_text(
                draw,
                1400,
                852,
                "Held-out 200-game test -> 51.0% WR vs. Heuristic  |  98.5% WR vs. Greedy",
                _FONTS["sm"],
                fade(CREAM, a_best),
            )


def render_tournament(img: Image.Image, draw: ImageDraw.ImageDraw, lt: float, beats: list) -> None:
    t0 = beats[0]["start"]
    b1 = lt - (beats[1]["start"] - t0)
    b2 = lt - (beats[2]["start"] - t0)
    b3 = lt - (beats[3]["start"] - t0)
    b4 = lt - (beats[4]["start"] - t0)

    # Center-left 2v2 Guan Dan Table
    tcx, tcy = 580, 515
    a_tbl = smooth(lt / 0.9)
    draw.ellipse((tcx - 275, tcy - 275, tcx + 275, tcy + 275), fill=fade((16, 40, 34), a_tbl), outline=fade((64, 118, 96), a_tbl), width=4)

    # Seat swap rotation angle! 0 deg in Game 1 -> smoothly rotates 90 deg in Beat 3 (Game 2)!
    swap_t = smoother(b3 / 1.6)
    ang_shift = swap_t * (math.pi / 2.0)

    # Draw Partner Link Lines FIRST so they sit cleanly BEHIND the 4 hand boxes!
    a_teams = smooth(b1 / 0.8)
    team_specs = [
        (TEAL, "DanZero-v2", math.pi / 2),
        (CORAL, "Baseline AI", 0.0),
    ]
    if a_teams > 0.01:
        for col, _label, base_ang in team_specs:
            a1 = base_ang + ang_shift
            a2 = base_ang + math.pi + ang_shift
            rx, ry = 230, 210
            p1 = (tcx + math.cos(a1) * rx, tcy + math.sin(a1) * ry)
            p2 = (tcx + math.cos(a2) * rx, tcy + math.sin(a2) * ry)
            draw.line((p1[0], p1[1], p2[0], p2[1]), fill=fade(col, a_teams * 0.55), width=4)

    # Hands stay FIXED at South/North/East/West!
    fixed_seats = [
        ("SOUTH HAND", 0, 210, True),
        ("NORTH HAND", 0, -210, True),
        ("EAST HAND", 230, 0, False),
        ("WEST HAND", -230, 0, False),
    ]
    a_lucky = smooth(b2 / 0.8)
    for lbl, dx, dy, lucky in fixed_seats:
        sx, sy = tcx + dx, tcy + dy
        draw_box(draw, sx - 96, sy - 42, sx + 96, sy + 42, GOLD if (lucky and a_lucky > 0.2) else (70, 90, 96), alpha=a_tbl, radius=12)
        draw_centered_text(draw, sx, sy - 10, lbl, _FONTS["xs"], fade(MUTED, a_tbl))
        if lucky and a_lucky > 0.05:
            draw_centered_text(draw, sx, sy + 16, "3 Lucky Bombs!", _FONTS["xs"], fade(GOLD, a_lucky))
        else:
            draw_centered_text(draw, sx, sy + 16, "Ordinary Cards", _FONTS["xs"], fade(CREAM, a_tbl * 0.7))

    # Moving Partnership Halos & Labels ON TOP of fixed hands
    if a_teams > 0.01:
        for col, label, base_ang in team_specs:
            a1 = base_ang + ang_shift
            a2 = base_ang + math.pi + ang_shift
            rx, ry = 230, 210
            p1 = (tcx + math.cos(a1) * rx, tcy + math.sin(a1) * ry)
            p2 = (tcx + math.cos(a2) * rx, tcy + math.sin(a2) * ry)
            for px, py in (p1, p2):
                draw.rounded_rectangle((px - 102, py - 48, px + 102, py + 48), radius=14, outline=fade(col, a_teams), width=4)
                draw.rounded_rectangle((px - 62, py - 64, px + 62, py - 38), radius=10, fill=fade(col, a_teams))
                draw_centered_text(draw, px, py - 51, label, _FONTS["xs"], BG)

        game_tag = "GAME 1:  DanZero sits N/S" if swap_t < 0.5 else "GAME 2 (SWAPPED):  DanZero sits E/W"
        draw_box(draw, tcx - 235, 136, tcx + 235, 190, GOLD if swap_t >= 0.5 else TEAL, alpha=a_teams)
        draw_centered_text(draw, tcx, 163, game_tag, _FONTS["body_b"], fade(CREAM, a_teams))

    # RIGHT PANEL: Duplicate Math & Final 200-Game Scoreboard
    a_right = smooth((b2 - 0.3) / 0.8)
    if a_right > 0.01:
        draw_box(draw, 1020, 145, 1835, 420, TEAL, alpha=a_right)
        draw.text((1055, 170), "Why Duplicate Seat-Swapping Works", font=_FONTS["h3"], fill=fade(TEAL, a_right))
        draw.text((1055, 224), "• 100 random deals across levels 2 to A", font=_FONTS["body"], fill=fade(CREAM, a_right))
        draw.text((1055, 268), "• Every deal played TWICE (teams swap seats)", font=_FONTS["body"], fill=fade(CREAM, a_right))
        draw.text((1055, 312), "• Card luck cancels to zero across 200 games", font=_FONTS["body_b"], fill=fade(GOLD, a_right))
        draw.text((1055, 358), "  Win Rate > 50%  =  genuine skill edge", font=_FONTS["body_b"], fill=fade(GREEN, a_right))

    a_res = smooth(b4 / 0.8)
    if a_res > 0.01:
        draw_box(draw, 1020, 455, 1835, 895, GOLD, alpha=a_res)
        draw.text((1055, 482), "Verified 200-Game Duplicate Results", font=_FONTS["h3"], fill=fade(GOLD, a_res))

        # Bar 1: vs Greedy (98.5%)
        p_bar = smoother((b4 - 0.3) / 1.4)
        draw.text((1055, 550), "vs. Greedy Baseline  (200 duplicate games)", font=_FONTS["body_b"], fill=fade(CREAM, a_res))
        draw.rounded_rectangle((1055, 592, 1685, 636), radius=10, fill=(28, 36, 50))
        draw.rounded_rectangle((1055, 592, 1055 + int(630 * 0.985 * p_bar), 636), radius=10, fill=fade(GREEN, a_res))
        draw.text((1702, 598), "98.5%", font=_FONTS["h3"], fill=fade(GREEN, a_res))
        draw.text((1055, 650), "Avg Level Gain: +3.79 lv   |   1-2 Double Wins: 93.0%", font=_FONTS["sm"], fill=fade(MUTED, a_res))

        # Bar 2: vs Strong Heuristic (51.0%)
        draw.text((1055, 720), "vs. Strong Partition-Heuristic  (200 duplicate games)", font=_FONTS["body_b"], fill=fade(CREAM, a_res))
        draw.rounded_rectangle((1055, 762, 1685, 806), radius=10, fill=(28, 36, 50))
        draw.rounded_rectangle((1055, 762, 1055 + int(630 * 0.510 * p_bar), 806), radius=10, fill=fade(TEAL, a_res))
        # 50% marker line
        x50 = 1055 + int(630 * 0.50)
        draw.line((x50, 756, x50, 812), fill=GOLD, width=2)
        draw.text((1702, 768), "51.0%", font=_FONTS["h3"], fill=fade(TEAL, a_res))
        draw.text((1055, 820), "Avg Level Gain: +0.06 lv   |   Pure neural inference (< 0.2 ms)", font=_FONTS["sm"], fill=fade(MUTED, a_res))


def render_inference(img: Image.Image, draw: ImageDraw.ImageDraw, lt: float, beats: list) -> None:
    t0 = beats[0]["start"]
    b1 = lt - (beats[1]["start"] - t0)
    b2 = lt - (beats[2]["start"] - t0)
    b3 = lt - (beats[3]["start"] - t0)

    # LEFT: Step A — Fast Neural Intuition + Pagat Guardrails (2 ms)
    a_left = smooth(lt / 0.8)
    draw_box(draw, 84, 145, 820, 895, TEAL, alpha=a_left)
    draw.text((118, 172), "Step A: Fast Intuition  (~2 ms)", font=_FONTS["h2"], fill=fade(TEAL, a_left))
    draw.text((118, 222), "DanZero-v2 Q-Net + Pagat Bomb Conservation", font=_FONTS["sm"], fill=fade(MUTED, a_left))

    moves = [
        ("Full House 3s over 9s", "+0.28", True, GREEN),
        ("Straight 5–9", "+0.16", True, GREEN),
        ("Single 6", "+0.09", True, GREEN),
        ("4-Bomb of Js (Trick 1!)", "-2.85", False, CORAL),
    ]
    for i, (lbl, sc, viable, col) in enumerate(moves):
        ma = smooth((b1 - i * 0.3) / 0.6)
        if ma > 0.01:
            my = 295 + i * 128
            draw_box(draw, 118, my, 785, my + 100, col, alpha=ma, fill=(18, 34, 28) if viable else (42, 20, 22))
            draw.text((146, my + 18), lbl, font=_FONTS["h3"], fill=fade(CREAM if viable else CORAL, ma))
            status = "VIABLE  -  send to CRN search" if viable else "PRUNED  (early bomb blunder)"
            draw.text((146, my + 60), status, font=_FONTS["sm"], fill=fade(col, ma))
            draw.text((668, my + 30), sc, font=_FONTS["mono_lg"], fill=fade(col, ma))

    # RIGHT: Step B — Common-Random-Numbers (CRN) Rollouts on Identical Deals
    a_right = smooth(b2 / 0.8)
    if a_right > 0.01:
        draw_box(draw, 910, 145, 1835, 895, GOLD, alpha=a_right)
        draw.text((945, 172), "Step B: CRN Monte Carlo Search", font=_FONTS["h2"], fill=fade(GOLD, a_right))
        draw.text((945, 220), "Every viable move tested on the EXACT SAME 14 imagined deals", font=_FONTS["sm"], fill=fade(MUTED, a_right))

        paste_math(img, "crn_eq", 1372, 294, alpha=a_right, max_w=760, max_h=68)

        # Draw 3 branching rollout lanes from the 3 viable moves
        lane_specs = [
            (345, "Full House 3s", "+0.23", "55% W", True),
            (473, "Straight 5–9", "+0.16", "53% W", False),
            (601, "Single 6", "+0.04", "49% W", False),
        ]
        for li, (src_y, name, final_q, winp, is_best) in enumerate(lane_specs):
            la = smooth((b2 - 0.5 - li * 0.35) / 0.7)
            draw_arrow(draw, 825, src_y, 945, 395 + li * 135, fade(GREEN if is_best else TEAL, la), progress=la)
            ry = 395 + li * 135
            draw_box(draw, 955, ry - 48, 1795, ry + 48, GOLD if (is_best and b3 > 0) else (65, 82, 102), alpha=la, radius=12)
            draw.text((980, ry - 30), name, font=_FONTS["body_b"], fill=fade(GOLD if (is_best and b3 > 0) else CREAM, la))
            # Mini identical deal chips (D1..D7) showing Common Random Numbers!
            for dk in range(7):
                da = smooth((b2 - 0.8 - dk * 0.14) / 0.4)
                dx = 1215 + dk * 52
                draw.rounded_rectangle(
                    (dx, ry - 18, dx + 42, ry + 18),
                    radius=6,
                    fill=fade((26, 46, 62), da),
                    outline=fade(TEAL, da),
                    width=1,
                )
                draw_centered_text(draw, dx + 21, ry, f"D{dk+1}", _FONTS["xs"], fade(TEAL, da))
            draw.text((1605, ry - 24), final_q, font=_FONTS["mono_lg"], fill=fade(GOLD if is_best else CREAM, la))
            draw.text((1605, ry + 12), winp, font=_FONTS["sm"], fill=fade(GREEN if is_best else MUTED, la))

        # Final takeaway banner inside right box
        a_win = smooth(b3 / 0.7)
        if a_win > 0.01:
            draw_box(draw, 955, 765, 1795, 862, GREEN, alpha=a_win, fill=(20, 38, 28), width=3)
            draw_centered_text(
                draw,
                1375,
                814,
                "Recommended Play:  Full House 3s over 9s   (Best on identical deals)",
                _FONTS["body_b"],
                fade(GREEN, a_win),
            )


def render_outro(img: Image.Image, draw: ImageDraw.ImageDraw, lt: float, beats: list) -> None:
    a = smooth(lt / 0.9)
    draw_centered_text(draw, W / 2, 220, "From College ML to the Guan Dan Table", _FONTS["hero"], fade(CREAM, a))

    cards = [
        ("1. Encode", "112D Vector", "Level-invariant\ncards + turns", TEAL),
        ("2. Predict", "127,687 Params", "3-Layer ResMLP\nQ + 6 Outcomes", PURPLE),
        ("3. Verify", "2v2 Duplicate", "98.5% vs Greedy\n51.0% vs Heuristic", GOLD),
        ("4. Search", "CRN Rollouts", "14 identical deals\n+ Pagat guardrails", GREEN),
    ]
    start_x = 135
    card_w = 370
    gap = 56
    for i, (step, big, desc, col) in enumerate(cards):
        ca = smooth((lt - 0.35 - i * 0.4) / 0.7)
        if ca > 0.01:
            x0 = start_x + i * (card_w + gap)
            cx = x0 + card_w / 2
            draw_box(draw, x0, 360, x0 + card_w, 690, col, alpha=ca, width=3)
            draw_centered_text(draw, cx, 415, step, _FONTS["h3"], fade(col, ca))
            draw_centered_text(draw, cx, 495, big, _FONTS["h2"], fade(CREAM, ca))
            for li, line in enumerate(desc.split("\n")):
                draw_centered_text(draw, cx, 575 + li * 36, line, _FONTS["body"], fade(MUTED, ca))
            if i < 3:
                draw_arrow(draw, x0 + card_w + 8, 525, x0 + card_w + gap - 8, 525, fade(MUTED, ca), progress=ca)

    b1 = lt - (beats[1]["start"] - beats[0]["start"])
    a_end = smooth(b1 / 0.8)
    if a_end > 0.01:
        draw_centered_text(
            draw,
            W / 2,
            815,
            "Open the Rules & ML Lab tab anytime to explore the live model telemetry.",
            _FONTS["h3"],
            fade(TEAL, a_end),
        )


RENDERERS = {
    "intro": render_intro,
    "features": render_features,
    "mlp": render_mlp,
    "training": render_training,
    "tournament": render_tournament,
    "inference": render_inference,
    "outro": render_outro,
}


def render_frame_bytes(args) -> Tuple[int, bytes]:
    frame_idx, t_sec, timeline = args
    img = _BG_BASE.copy()
    draw = ImageDraw.Draw(img)

    total_dur = timeline["totalDuration"]
    chapters = timeline["chapters"]

    # Locate active chapter
    ch_idx = 0
    ch = chapters[0]
    for i, c in enumerate(chapters):
        if t_sec >= c["start"]:
            ch_idx = i
            ch = c

    lt = max(0.0, t_sec - ch["start"])

    # Locate active caption beat with smooth fade-in/out
    caption = ""
    cap_alpha = 0.0
    for b in ch["beats"]:
        if b["start"] <= t_sec <= b["end"]:
            caption = b["caption"]
            fi = smooth((t_sec - b["start"]) / 0.25)
            fo = smooth((b["end"] - t_sec) / 0.25)
            cap_alpha = min(fi, fo)
            break

    # Cross-fade cleanly at chapter boundaries
    ch_fade_in = smooth(lt / 0.35)
    ch_fade_out = smooth((ch["end"] - t_sec) / 0.30) if ch_idx < len(chapters) - 1 else smooth((total_dur - t_sec) / 0.9)
    master_alpha = min(ch_fade_in, ch_fade_out)

    RENDERERS[ch["id"]](img, draw, lt, ch["beats"])
    draw_header_and_caption(
        draw,
        ch_idx=ch_idx,
        ch_title=ch["title"],
        total_progress=t_sec / max(1.0, total_dur),
        caption=caption,
        caption_alpha=cap_alpha,
        show_header=(ch["id"] != "intro"),
    )

    if master_alpha < 0.99:
        arr = np.asarray(img, dtype=np.float32) * master_alpha
        img = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    return frame_idx, img.tobytes()


def main() -> None:
    t_start = time.time()
    tl_path = BUILD_DIR / "timeline.json"
    audio_path = BUILD_DIR / "master_audio.wav"
    with open(tl_path, "r", encoding="utf-8") as fp:
        timeline = json.load(fp)

    print("[Video] Pre-rendering Computer Modern LaTeX equations...")
    build_math_cache()

    total_dur = float(timeline["totalDuration"])
    n_frames = int(math.ceil(total_dur * FPS))
    n_workers = min(10, max(2, (os.cpu_count() or 4) - 2))
    out_mp4 = ROOT / "how_guandan_ai_works_3b1b.mp4"

    print(f"[Video] Rendering {n_frames} frames ({total_dur:.1f}s @ {FPS}fps, 1920x1080) across {n_workers} CPU workers...")

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    # Stream frames in ordered batches of 120 to keep memory tiny while keeping all 10 cores saturated!
    batch_size = 120
    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as executor:
        for start_f in range(0, n_frames, batch_size):
            end_f = min(n_frames, start_f + batch_size)
            tasks = [(f, f / FPS, timeline) for f in range(start_f, end_f)]
            for _fidx, raw_rgb in executor.map(render_frame_bytes, tasks):
                proc.stdin.write(raw_rgb)
            if start_f % (batch_size * 5) == 0 or end_f == n_frames:
                pct = end_f / n_frames * 100.0
                print(f"  Rendered {end_f}/{n_frames} frames ({pct:5.1f}%) | {time.time() - t_start:.1f}s")

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
    print(f"\n[Video] Done! Wrote {out_mp4} ({size_mb:.2f} MB) in {time.time() - t_start:.1f}s!")

    # Also copy into artifact directory so user can view/play directly!
    artifact_dir = Path("/Users/mlyin/.gemini/antigravity/brain/c6f41f2f-d7e4-42ae-99c4-5be08c4b834f")
    if artifact_dir.exists():
        dst = artifact_dir / "how_guandan_ai_works_3b1b.mp4"
        shutil.copy2(out_mp4, dst)
        print(f"[Video] Copied to artifact directory: {dst}")


if __name__ == "__main__":
    main()
