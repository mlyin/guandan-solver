"""
Authentic 3Blue1Brown-style Manim film: "How an AI Learns Guan Dan"
- Pure #000000 infinite black canvas — ZERO UI chrome, ZERO dashboard boxes, ZERO bullet slides.
- True Computer Modern vector SVG math via matplotlib -> Manim SVGMobject with stroke-by-stroke Write().
- Continuous mathematical choreography: cards morphing into bracketed column vectors, animated level-invariance
  rank arc, single-neuron dot product zoom, live ReLU vs SiLU Axes plot, green CurvedArrow residual skips,
  live gradient-descent tangent vector, OOD extrapolation curve bending down as negative dots drop in,
  90-degree Rotate() 2v2 duplicate seat swap, and Common-Random-Numbers Monte Carlo tree sweep.
- Synced to exact millisecond cue timestamps from build_manim/audio_manifest.json (Kokoro am_michael).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from manim import (
    BLACK,
    BLUE_B,
    BLUE_C,
    BLUE_D,
    DARK_GRAY,
    DOWN,
    GOLD_C,
    GRAY_A,
    GRAY_B,
    GRAY_C,
    GRAY_D,
    GREEN_C,
    LEFT,
    ORIGIN,
    PI,
    PURPLE_B,
    PURPLE_C,
    RED_C,
    RIGHT,
    TEAL_C,
    UP,
    WHITE,
    YELLOW_C,
    ArcBetweenPoints,
    Arrow,
    Axes,
    Brace,
    Circle,
    Circumscribe,
    Create,
    Cross,
    CurvedArrow,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    Line,
    MoveAlongPath,
    NumberLine,
    Rectangle,
    ReplacementTransform,
    Rotate,
    RoundedRectangle,
    Scene,
    ShowPassingFlash,
    SurroundingRectangle,
    SVGMobject,
    Text,
    Transform,
    UL,
    UR,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
    config,
    smooth,
)

# Pure 3Blue1Brown pitch-black canvas!
config.background_color = "#000000"

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build_manim"
SVG_CACHE = BUILD_DIR / "svg_math"
SVG_CACHE.mkdir(parents=True, exist_ok=True)
MANIFEST = json.loads((BUILD_DIR / "audio_manifest.json").read_text(encoding="utf-8"))

# Iconic 3Blue1Brown colors
C_TEAL = "#58C4DD"
C_GOLD = "#F4D03F"
C_PURPLE = "#B189D6"
C_GREEN = "#83C167"
C_RED = "#FC6255"
C_CREAM = "#F0F2F5"
C_DIM = "#7A8496"


def tex(expr: str, color: str = C_CREAM, height: float = 0.55) -> SVGMobject:
    """Render any LaTeX math expression as pure transparent Computer Modern SVG glyph paths for real Manim Write()."""
    key = hashlib.md5(f"v3|{expr}|{color}".encode("utf-8")).hexdigest()[:12]
    svg_path = SVG_CACHE / f"eq_{key}.svg"
    if not svg_path.exists():
        tmp_path = SVG_CACHE / f"eq_{key}.{os.getpid()}.tmp.svg"
        plt.rcParams["mathtext.fontset"] = "cm"
        plt.rcParams["svg.fonttype"] = "path"
        fig = plt.figure(figsize=(10, 1.8))
        fig.patch.set_visible(False)
        fig.text(0.5, 0.5, expr, color=color, fontsize=34, ha="center", va="center")
        fig.savefig(tmp_path, format="svg", transparent=True, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        # Strip matplotlib's root background patch_1 if present so only pure glyph paths remain!
        raw_svg = tmp_path.read_text(encoding="utf-8")
        raw_svg = re.sub(r'<g id="patch_1">.*?</g>', "", raw_svg, flags=re.S)
        tmp_path.write_text(raw_svg, encoding="utf-8")
        tmp_path.replace(svg_path)
    mob = SVGMobject(str(svg_path))
    mob.set_color(color)
    mob.set_fill(color, opacity=1.0)
    mob.set_stroke(color, width=0.35, opacity=0.9)
    mob.scale_to_fit_height(height)
    return mob


def serif(label: str, size: int = 30, color: str = C_CREAM, italic: bool = False) -> Text:
    return Text(
        label,
        font="STIX Two Text",
        font_size=size,
        color=color,
        slant="ITALIC" if italic else "NORMAL",
    )


def make_card(rank: str, suit: str, wild: bool = False, red: bool = False, scale: float = 1.0) -> VGroup:
    """Minimal, crisp geometric playing card tailored for pure #000000 canvas."""
    w, h = 0.92 * scale, 1.32 * scale
    stroke_col = C_GOLD if wild else "#D8DEE9"
    fill_col = "#1D190C" if wild else "#0E121A"
    ink_col = C_RED if red else C_CREAM
    rect = RoundedRectangle(
        corner_radius=0.1 * scale,
        width=w,
        height=h,
        stroke_color=stroke_col,
        stroke_width=2.5 if wild else 1.8,
        fill_color=fill_col,
        fill_opacity=1.0,
    )
    r_txt = Text(rank, font="STIX Two Text", font_size=int(24 * scale), color=C_GOLD if wild else ink_col, weight="BOLD")
    r_txt.move_to(rect.get_corner(UL) + RIGHT * (0.20 * scale) + DOWN * (0.22 * scale))
    s_txt = Text(suit, font="STIX Two Text", font_size=int(34 * scale), color=ink_col)
    s_txt.move_to(rect.get_center() + DOWN * (0.08 * scale))
    grp = VGroup(rect, r_txt, s_txt)
    if wild:
        tag = Text("WILD", font="STIX Two Text", font_size=int(12 * scale), color=C_GOLD, weight="BOLD")
        tag.move_to(rect.get_bottom() + UP * (0.15 * scale))
        grp.add(tag)
    return grp


class TimedScene(Scene):
    """Base scene with exact millisecond cue synchronization against Kokoro audio."""
    scene_id: str = ""

    def setup_timing(self) -> dict:
        self._elapsed = 0.0
        sc = next(s for s in MANIFEST["scenes"] if s["id"] == self.scene_id)
        self._scene_meta = sc
        self._cues = {c["id"]: c for c in sc["cues"]}
        return sc

    def play_t(self, *anims, run_time: float = 1.0, **kwargs):
        self.play(*anims, run_time=run_time, **kwargs)
        self._elapsed += run_time

    def wait_t(self, dt: float):
        if dt > 0.02:
            self.wait(dt)
            self._elapsed += dt

    def sync_to_cue_end(self, cue_id: str, lead: float = 0.0):
        target = self._cues[cue_id]["end"] - lead
        self.wait_t(target - self._elapsed)

    def finish_scene(self, fade_dur: float = 0.7):
        target = self._scene_meta["duration"] - fade_dur
        self.wait_t(target - self._elapsed)
        if self.mobjects:
            self.play_t(*[FadeOut(m) for m in self.mobjects], run_time=fade_dur)
        else:
            self.wait_t(fade_dur)


# ==============================================================================
# SCENE 1: The Question & Mental Model (Cards -> Vector -> f_theta -> NumberLine)
# ==============================================================================
class Scene01_Intuition(TimedScene):
    scene_id = "Scene01_Intuition"

    def construct(self):
        self.setup_timing()
        self.wait_t(0.5)

        # Cue 1: Six crisp geometric Guan Dan cards fan into center
        cards = VGroup(
            make_card("4", "♥", wild=True, red=True),
            make_card("4", "♥", wild=True, red=True),
            make_card("8", "♠", red=False),
            make_card("8", "♣", red=False),
            make_card("9", "♦", red=True),
            make_card("9", "♠", red=False),
        ).arrange(RIGHT, buff=0.16).move_to(UP * 0.9)

        self.play_t(LaggedStart(*[FadeIn(c, shift=UP * 0.4) for c in cards], lag_ratio=0.12), run_time=1.8)

        # Three strategic options float cleanly underneath (no boxes — just braces & pure math text!)
        b_cards = Brace(cards, DOWN, color=C_DIM)
        opt_tube = serif("Tube  7-7-8-8-9-9", size=28, color=C_TEAL)
        opt_plate = serif("Plate  8-8-8-9-9-9", size=28, color=C_PURPLE)
        opt_bomb = serif("Save wilds for Bomb ?", size=28, color=C_GOLD)
        opts = VGroup(opt_tube, opt_plate, opt_bomb).arrange(RIGHT, buff=0.9).next_to(b_cards, DOWN, buff=0.35)

        self.play_t(Create(b_cards), run_time=0.8)
        self.play_t(LaggedStart(*[Write(o) for o in opts], lag_ratio=0.35), run_time=2.6)
        self.play_t(Indicate(opt_tube, color=C_TEAL), Indicate(opt_plate, color=C_PURPLE), run_time=1.4)
        self.sync_to_cue_end("hook")

        # Cue 2: Morph cards smoothly into a tall bracketed column vector x in R^112 -> f_theta
        self.play_t(FadeOut(b_cards), FadeOut(opts), run_time=0.7)
        self.play_t(cards.animate.scale(0.62).to_edge(LEFT, buff=0.7).shift(UP * 0.2), run_time=1.0)

        # Build clean bracketed vector x
        entries = VGroup(
            tex(r"$0.25$", C_TEAL, 0.28),
            tex(r"$0.50$", C_TEAL, 0.28),
            tex(r"$0.00$", C_TEAL, 0.28),
            tex(r"$\vdots$", C_DIM, 0.42),
            tex(r"$1.00$", C_GOLD, 0.28),
            tex(r"$0.67$", C_GREEN, 0.28),
        ).arrange(DOWN, buff=0.22).move_to(LEFT * 1.1)

        x_l = entries.get_left()[0] - 0.18
        x_r = entries.get_right()[0] + 0.18
        y_t = entries.get_top()[1] + 0.18
        y_b = entries.get_bottom()[1] - 0.18
        l_br = Line([x_l, y_t, 0], [x_l, y_b, 0], color=C_CREAM, stroke_width=2.5)
        l_top = Line([x_l, y_t, 0], [x_l + 0.16, y_t, 0], color=C_CREAM, stroke_width=2.5)
        l_bot = Line([x_l, y_b, 0], [x_l + 0.16, y_b, 0], color=C_CREAM, stroke_width=2.5)
        r_br = Line([x_r, y_t, 0], [x_r, y_b, 0], color=C_CREAM, stroke_width=2.5)
        r_top = Line([x_r, y_t, 0], [x_r - 0.16, y_t, 0], color=C_CREAM, stroke_width=2.5)
        r_bot = Line([x_r, y_b, 0], [x_r - 0.16, y_b, 0], color=C_CREAM, stroke_width=2.5)
        vec_grp = VGroup(entries, l_br, l_top, l_bot, r_br, r_top, r_bot)

        vec_lbl = tex(r"$\mathbf{x} \in \mathbb{R}^{112}$", C_TEAL, 0.46).next_to(vec_grp, UP, buff=0.32)
        arr1 = Arrow(cards.get_right() + RIGHT * 0.1, vec_grp.get_left() + LEFT * 0.15, color=C_TEAL, stroke_width=3)

        self.play_t(Create(arr1), FadeIn(vec_grp), Write(vec_lbl), run_time=1.8)

        # Tunable function f_theta
        fn_circle = Circle(radius=0.82, color=C_PURPLE, stroke_width=3.5, fill_color="#120E1D", fill_opacity=1.0).move_to(RIGHT * 2.0)
        fn_tex = tex(r"$f_\theta(\mathbf{x})$", C_CREAM, 0.46).move_to(fn_circle.get_center())
        arr2 = Arrow(vec_grp.get_right() + RIGHT * 0.15, fn_circle.get_left() + LEFT * 0.12, color=C_CREAM, stroke_width=3)

        self.play_t(Create(arr2), Create(fn_circle), Write(fn_tex), run_time=1.6)
        self.play_t(Indicate(fn_circle, color=C_GOLD), run_time=1.1)
        self.sync_to_cue_end("refresher")

        # Cue 3: NumberLine(-4, +4) + sliding golden score dot!
        self.play_t(
            FadeOut(cards),
            FadeOut(arr1),
            VGroup(vec_grp, vec_lbl, arr2, fn_circle, fn_tex).animate.shift(LEFT * 3.1 + UP * 1.15).scale(0.82),
            run_time=1.2,
        )

        nl = NumberLine(
            x_range=[-4, 4, 1],
            length=10.4,
            color=GRAY_B,
            include_numbers=False,
        ).move_to(DOWN * 1.65)
        nl_nums = VGroup(*[
            serif(f"{k:+d}" if k > 0 else str(k), size=22, color=GRAY_B).next_to(nl.n2p(k), DOWN, buff=0.22)
            for k in range(-4, 5)
        ])
        lbl_loss = serif("1-2 Loss", size=24, color=C_RED).next_to(nl.n2p(-4), DOWN, buff=0.65)
        lbl_even = serif("Even", size=24, color=C_DIM).next_to(nl.n2p(0), DOWN, buff=0.65)
        lbl_win = serif("1-2 Win", size=24, color=C_GREEN).next_to(nl.n2p(4), DOWN, buff=0.65)

        q_tracker = ValueTracker(-2.4)
        q_dot = always_redraw(lambda: Dot(nl.n2p(q_tracker.get_value()), radius=0.14, color=C_GOLD))
        q_readout = always_redraw(
            lambda: serif(
                f"Q = {q_tracker.get_value():+.2f} levels",
                size=30,
                color=C_GREEN if q_tracker.get_value() > 0 else C_RED,
            ).next_to(q_dot, UP, buff=0.35)
        )
        arr_out = Arrow(fn_circle.get_right() + RIGHT * 0.15, nl.n2p(1.74) + UP * 1.2, color=C_GOLD, stroke_width=3)

        self.play_t(Create(nl), FadeIn(nl_nums), FadeIn(lbl_loss), FadeIn(lbl_even), FadeIn(lbl_win), run_time=1.4)
        self.play_t(Create(arr_out), FadeIn(q_dot), FadeIn(q_readout), run_time=1.0)
        self.play_t(q_tracker.animate.set_value(1.74), run_time=3.2, rate_func=smooth)
        self.play_t(q_tracker.animate.set_value(3.20), run_time=2.2, rate_func=smooth)
        self.play_t(q_tracker.animate.set_value(1.74), run_time=2.0, rate_func=smooth)
        self.finish_scene()


# ==============================================================================
# SCENE 2: Inside the 112-Number Vector & Animated Level-Invariance Arc
# ==============================================================================
class Scene02_LevelInvariance(TimedScene):
    scene_id = "Scene02_LevelInvariance"

    def construct(self):
        self.setup_timing()
        self.wait_t(0.5)

        # Build sleek vertical color-coded 112-bar vector strip on the left
        n_bars = 28
        bars = VGroup()
        heights = np.linspace(0.25, 0.92, n_bars)
        np.random.seed(7)
        vals = np.random.uniform(0.2, 1.0, n_bars)
        for i in range(n_bars):
            col = C_TEAL if i < 8 else (C_GOLD if i < 19 else C_GREEN)
            bar = Rectangle(
                width=vals[i] * 1.1,
                height=0.14,
                fill_color=col,
                fill_opacity=0.88,
                stroke_width=0,
            )
            bar.move_to(LEFT * 5.2 + UP * (2.6 - i * 0.195))
            bar.align_to(LEFT * 5.75, LEFT)
            bars.add(bar)

        l_line = Line(
            [bars.get_left()[0] - 0.14, bars.get_top()[1] + 0.14, 0],
            [bars.get_left()[0] - 0.14, bars.get_bottom()[1] - 0.14, 0],
            color=C_CREAM,
            stroke_width=2.5,
        )
        r_line = Line(
            [bars.get_right()[0] + 0.14, bars.get_top()[1] + 0.14, 0],
            [bars.get_right()[0] + 0.14, bars.get_bottom()[1] - 0.14, 0],
            color=C_CREAM,
            stroke_width=2.5,
        )
        x_lbl = tex(r"$\mathbf{x} \in \mathbb{R}^{112}$", C_TEAL, 0.44).next_to(bars, UP, buff=0.35)

        self.play_t(Create(l_line), Create(r_line), Write(x_lbl), LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in bars], lag_ratio=0.03), run_time=2.2)

        # Cue 1: Highlight State + Candidate Play merging
        both_lbl = serif("Table State  +  One Candidate Play", size=34, color=C_CREAM).move_to(RIGHT * 1.8 + UP * 2.5)
        self.play_t(Write(both_lbl), run_time=1.4)
        self.sync_to_cue_end("vector")

        # Cue 2: Brace slots 0..29 + Draw horizontal Rank Track
        top_slice = VGroup(*bars[:8])
        br1 = Brace(top_slice, RIGHT, color=C_TEAL)
        t1 = serif("Slots 0–29:  Hand & Unseen Deck", size=25, color=C_TEAL).next_to(br1, RIGHT, buff=0.22)
        self.play_t(FadeOut(both_lbl), Create(br1), Write(t1), run_time=1.4)

        # Live horizontal rank line for Level-Invariance demo (positioned cleanly below t1!)
        ranks_lv4 = ["2", "3", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "4", "BJ", "RJ"]
        xs = np.linspace(-2.5, 6.2, len(ranks_lv4))
        y_rank = -0.35

        slot_nodes = {}
        rank_group = VGroup()
        for idx, (rk, xp) in enumerate(zip(ranks_lv4, xs)):
            is_lv = idx == 12
            col = C_GOLD if is_lv else (C_RED if rk == "RJ" else C_CREAM)
            txt = serif(rk, size=27, color=col).move_to([xp, y_rank, 0])
            slot_nodes[rk] = txt
            rank_group.add(txt)

        slot14_ring = SurroundingRectangle(slot_nodes["4"], color=C_GOLD, buff=0.14, corner_radius=0.1)
        slot14_tag = serif("Slot 14 (Level)", size=21, color=C_GOLD).next_to(slot14_ring, UP, buff=0.24)
        lv_caption = serif("Active Level: 4", size=30, color=C_GOLD).move_to([1.9, 1.05, 0])

        self.play_t(
            LaggedStart(*[FadeIn(m, shift=UP * 0.2) for m in rank_group], lag_ratio=0.05),
            Create(slot14_ring),
            Write(slot14_tag),
            Write(lv_caption),
            run_time=2.2,
        )
        self.sync_to_cue_end("level_inv")

        # Cue 3: ANIMATE Level 4 -> Level 8 cleanly! (1 animation per mobject so nothing conflicts!)
        lv_caption_8 = serif("Active Level: 8", size=30, color=C_GOLD).move_to([1.9, 1.05, 0])
        pos_slot14 = np.array([xs[12], y_rank, 0])
        pos_4_new = np.array([xs[2], y_rank, 0])
        pos_8_old = np.array([xs[5], y_rank, 0])
        arc_4_down = ArcBetweenPoints(pos_slot14, pos_4_new, angle=-PI * 0.55)
        arc_8_up = ArcBetweenPoints(pos_8_old, pos_slot14, angle=PI * 0.55)

        self.play_t(
            ReplacementTransform(lv_caption, lv_caption_8),
            MoveAlongPath(slot_nodes["4"], arc_4_down),
            MoveAlongPath(slot_nodes["8"], arc_8_up),
            slot_nodes["5"].animate.move_to([xs[3], y_rank, 0]),
            slot_nodes["6"].animate.move_to([xs[4], y_rank, 0]),
            slot_nodes["7"].animate.move_to([xs[5], y_rank, 0]),
            run_time=2.3,
            rate_func=smooth,
        )
        self.play_t(
            slot_nodes["4"].animate.set_color(C_CREAM),
            slot_nodes["8"].animate.set_color(C_GOLD),
            Indicate(slot14_ring, color=C_GOLD, scale_factor=1.18),
            run_time=0.9,
        )
        inv_note = serif("Level-invariant: 1 brain masters all 13 levels", size=26, color=C_TEAL).move_to([1.9, -1.55, 0])
        self.play_t(Write(inv_note), run_time=1.4)
        self.sync_to_cue_end("level_flip")

        # Cue 4: Sweep Braces down to Slots 30-73 and Slots 74-111
        mid_slice = VGroup(*bars[8:19])
        bot_slice = VGroup(*bars[19:])
        br2 = Brace(mid_slice, RIGHT, color=C_GOLD)
        t2 = serif("Slots 30–73:  Counts, Trick & Action Flags", size=26, color=C_GOLD).next_to(br2, RIGHT, buff=0.25)
        br3 = Brace(bot_slice, RIGHT, color=C_GREEN)
        t3 = serif("Slots 74–111:  Hand Turns (9 → 8) & 4+ Bomb Threats", size=26, color=C_GREEN).next_to(br3, RIGHT, buff=0.25)

        self.play_t(
            FadeOut(rank_group),
            FadeOut(slot14_ring),
            FadeOut(slot14_tag),
            FadeOut(lv_caption_8),
            FadeOut(inv_note),
            run_time=0.8,
        )
        self.play_t(Create(br2), Write(t2), run_time=1.5)
        self.wait_t(2.2)
        self.play_t(Create(br3), Write(t3), run_time=1.5)
        self.play_t(Indicate(t3, color=C_GREEN), run_time=1.2)
        self.finish_scene()


# ==============================================================================
# SCENE 3: Zooming Into One Neuron, SiLU vs ReLU, Residual Skips & 127,687 Params
# ==============================================================================
class Scene03_SingleNeuronAndSkip(TimedScene):
    scene_id = "Scene03_SingleNeuronAndSkip"

    def construct(self):
        self.setup_timing()
        self.wait_t(0.5)

        # Build classic 3Blue1Brown glowing neural network across the black plane!
        layer_specs = [
            (-5.0, 6, C_TEAL, "112"),
            (-2.3, 8, C_PURPLE, "224"),
            (0.4, 8, C_PURPLE, "224"),
            (3.1, 8, C_PURPLE, "224"),
        ]
        layers = []
        layer_labels = VGroup()
        for lx, cnt, col, dim_lbl in layer_specs:
            nodes = VGroup(*[
                Circle(radius=0.14, color=col, stroke_width=2.4, fill_color=BLACK, fill_opacity=1.0)
                for _ in range(cnt)
            ]).arrange(DOWN, buff=0.28).move_to([lx, 0.25, 0])
            layers.append(nodes)
            lbl = serif(dim_lbl, size=24, color=col).next_to(nodes, DOWN, buff=0.32)
            layer_labels.add(lbl)

        # Output heads at x = 5.4
        val_node = Circle(radius=0.20, color=C_GOLD, stroke_width=3.2, fill_color=BLACK, fill_opacity=1.0).move_to([5.4, 1.35, 0])
        out_nodes = VGroup(*[
            Circle(radius=0.11, color=C_GREEN if i < 3 else C_RED, stroke_width=2.4, fill_color=BLACK, fill_opacity=1.0)
            for i in range(6)
        ]).arrange(DOWN, buff=0.18).move_to([5.4, -0.75, 0])
        val_lbl = tex(r"$Q(s,a)$", C_GOLD, 0.34).next_to(val_node, RIGHT, buff=0.2)
        out_lbl = serif("6 outcomes", size=22, color=C_GREEN).next_to(out_nodes, DOWN, buff=0.25)

        # Edges
        edge_groups = []
        for li in range(3):
            eg = VGroup()
            for n0 in layers[li]:
                for n1 in layers[li + 1]:
                    ln = Line(n0.get_center(), n1.get_center(), stroke_width=0.9, color=GRAY_C, stroke_opacity=0.28)
                    eg.add(ln)
            edge_groups.append(eg)

        eg_out = VGroup()
        for n0 in layers[3]:
            eg_out.add(Line(n0.get_center(), val_node.get_center(), stroke_width=1.1, color=C_GOLD, stroke_opacity=0.35))
            for n1 in out_nodes[::2]:
                eg_out.add(Line(n0.get_center(), n1.get_center(), stroke_width=0.9, color=C_GREEN, stroke_opacity=0.25))

        all_edges = VGroup(*edge_groups, eg_out)
        all_nodes = VGroup(*layers, val_node, out_nodes)
        full_net = VGroup(all_edges, all_nodes, layer_labels, val_lbl, out_lbl)

        self.play_t(
            LaggedStart(*[Create(eg) for eg in edge_groups], Create(eg_out), lag_ratio=0.18),
            LaggedStart(*[FadeIn(l) for l in layers], FadeIn(val_node), FadeIn(out_nodes), lag_ratio=0.15),
            FadeIn(layer_labels),
            FadeIn(val_lbl),
            FadeIn(out_lbl),
            run_time=2.6,
        )
        # Signature 3B1B ShowPassingFlash pulse sweeping through the edges!
        self.play_t(
            ShowPassingFlash(edge_groups[0].copy().set_color(C_TEAL).set_stroke(width=2.0, opacity=0.9), time_width=0.45),
            run_time=1.1,
        )
        self.play_t(
            ShowPassingFlash(edge_groups[1].copy().set_color(C_PURPLE).set_stroke(width=2.0, opacity=0.9), time_width=0.45),
            ShowPassingFlash(eg_out.copy().set_color(C_GOLD).set_stroke(width=2.0, opacity=0.9), time_width=0.45),
            run_time=1.3,
        )
        self.sync_to_cue_end("network")

        # Cue 2: Zoom in on ONE single purple neuron!
        target_neuron = layers[1][2]
        self.play_t(Circumscribe(target_neuron, color=C_GOLD, fade_out=True), run_time=1.0)
        self.play_t(full_net.animate.set_opacity(0.10), run_time=0.8)

        # Draw crisp single-neuron dot-product diagram right in the center!
        in_x = VGroup(
            tex(r"$x_1$", C_TEAL, 0.36),
            tex(r"$x_2$", C_TEAL, 0.36),
            tex(r"$\vdots$", C_DIM, 0.45),
            tex(r"$x_{112}$", C_TEAL, 0.36),
        ).arrange(DOWN, buff=0.45).move_to(LEFT * 4.2 + UP * 0.2)

        big_neuron = Circle(radius=0.72, color=C_PURPLE, stroke_width=4, fill_color="#140D22", fill_opacity=1.0).move_to(LEFT * 0.4 + UP * 0.2)
        sum_sym = tex(r"$z$", C_CREAM, 0.45).move_to(big_neuron.get_center())

        w_arrows = VGroup()
        w_labels = VGroup()
        rim_angles = [148 * PI / 180, 174 * PI / 180, None, 212 * PI / 180]
        lbl_dirs = [UP * 0.24 + RIGHT * 0.08, UP * 0.22, None, DOWN * 0.30 + RIGHT * 0.06]
        for idx, (xi, wtex, ang, ldir) in enumerate(zip(in_x, [r"$w_1$", r"$w_2$", None, r"$w_{112}$"], rim_angles, lbl_dirs)):
            if wtex is None:
                continue
            dst = big_neuron.point_at_angle(ang) + LEFT * 0.06
            arr = Arrow(xi.get_right() + RIGHT * 0.15, dst, color=C_GOLD, stroke_width=2.5, buff=0)
            wl = tex(wtex, C_GOLD, 0.32).move_to(arr.get_center() + ldir)
            w_arrows.add(arr)
            w_labels.add(wl)

        dot_eq = tex(r"$z = \sum_{i=1}^{112} w_i x_i + b$", C_GOLD, 0.92).move_to(LEFT * 2.35 + DOWN * 2.45)

        self.play_t(FadeIn(in_x), Create(big_neuron), Write(sum_sym), run_time=1.3)
        self.play_t(LaggedStart(*[Create(a) for a in w_arrows], lag_ratio=0.15), FadeIn(w_labels), run_time=1.5)
        self.play_t(Write(dot_eq), run_time=1.8)
        self.sync_to_cue_end("one_neuron")

        # Cue 3: Live Manim Axes comparing ReLU (dashed gray) vs SiLU (glowing teal)!
        axes = Axes(
            x_range=[-4, 4, 1],
            y_range=[-1, 4, 1],
            x_length=4.6,
            y_length=3.4,
            axis_config={"color": GRAY_B, "stroke_width": 2},
            tips=False,
        ).move_to(RIGHT * 3.8 + UP * 0.45)

        relu_graph = axes.plot(lambda z: max(0.0, z), color=GRAY_C, stroke_width=2.5)
        silu_graph = axes.plot(lambda z: z / (1.0 + math.exp(-z)), color=C_TEAL, stroke_width=4.2)
        relu_lbl = serif("ReLU (classic)", size=22, color=GRAY_B).move_to(axes.c2p(-1.4, 3.35))
        silu_lbl = tex(r"$\mathrm{SiLU}(z) = \frac{z}{1 + e^{-z}}$", C_TEAL, 0.78).next_to(axes, DOWN, buff=0.32)

        z_tr = ValueTracker(-3.2)
        s_dot = always_redraw(lambda: Dot(axes.c2p(z_tr.get_value(), z_tr.get_value() / (1.0 + math.exp(-z_tr.get_value()))), color=C_GOLD, radius=0.10))

        self.play_t(Create(axes), Create(relu_graph), FadeIn(relu_lbl), run_time=1.8)
        self.play_t(Create(silu_graph), Write(silu_lbl), FadeIn(s_dot), run_time=2.0)
        self.play_t(z_tr.animate.set_value(3.1), run_time=2.8, rate_func=smooth)
        self.sync_to_cue_end("silu")

        # Cue 4: Fade out neuron zoom, restore full network, draw glowing GREEN Residual Skip Connections!
        zoom_objs = VGroup(in_x, big_neuron, sum_sym, w_arrows, w_labels, dot_eq, axes, relu_graph, silu_graph, relu_lbl, silu_lbl, s_dot)
        self.play_t(FadeOut(zoom_objs), full_net.animate.set_opacity(1.0), run_time=1.1)

        skip1 = CurvedArrow(
            layers[1].get_top() + UP * 0.14,
            layers[2].get_top() + UP * 0.14,
            angle=-PI * 0.40,
            color=C_GREEN,
            stroke_width=4.5,
        )
        skip2 = CurvedArrow(
            layers[2].get_top() + UP * 0.14,
            layers[3].get_top() + UP * 0.14,
            angle=-PI * 0.40,
            color=C_GREEN,
            stroke_width=4.5,
        )
        res_eq = tex(r"$\mathbf{h}_2 = \mathrm{SiLU}(W_2 \mathbf{h}_1 + \mathbf{b}_2) + \mathbf{h}_1$", C_GREEN, 0.50).move_to(DOWN * 3.1)

        self.play_t(Create(skip1), Create(skip2), run_time=1.8)
        self.play_t(Write(res_eq), run_time=1.8)
        self.sync_to_cue_end("skip")

        # Cue 5: Per-layer parameter counts morph directly into 127,687!
        p_counts = VGroup(
            serif("25,312", size=26, color=C_TEAL).move_to([-3.65, 2.75, 0]),
            serif("50,400", size=26, color=C_PURPLE).move_to([-0.95, 3.42, 0]),
            serif("50,400", size=26, color=C_PURPLE).move_to([1.75, 3.42, 0]),
            serif("225", size=26, color=C_GOLD).move_to([4.35, 2.15, 0]),
            serif("1,350", size=26, color=C_GREEN).move_to([4.35, -2.0, 0]),
        )
        self.play_t(LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in p_counts], lag_ratio=0.22), run_time=2.4)
        self.wait_t(1.2)

        total_tex = serif("127,687 trainable parameters", size=46, color=C_GOLD).move_to(DOWN * 3.05)
        self.play_t(
            FadeOut(res_eq),
            ReplacementTransform(p_counts, total_tex),
            run_time=1.8,
        )
        self.play_t(Indicate(total_tex, color=C_GOLD, scale_factor=1.08), run_time=1.2)
        self.finish_scene()


# ==============================================================================
# SCENE 4: Gradient Descent, Extrapolation Hallucination & Honest ML Lab Curve
# ==============================================================================
class Scene04_ExtrapolationAndLoss(TimedScene):
    scene_id = "Scene04_ExtrapolationAndLoss"

    def construct(self):
        self.setup_timing()
        self.wait_t(0.5)

        # Cue 1: Live Gradient Descent Valley with live tangent arrow!
        ax1 = Axes(
            x_range=[-3, 3, 1],
            y_range=[0, 5, 1],
            x_length=7.8,
            y_length=4.5,
            axis_config={"color": GRAY_B, "stroke_width": 2},
            tips=False,
        ).move_to(DOWN * 0.2)
        loss_fn = lambda x: 0.48 * x * x + 0.55
        loss_curve = ax1.plot(loss_fn, x_range=[-2.8, 2.8], color=C_TEAL, stroke_width=4)
        ax1_y = tex(r"$\mathcal{L}(\theta)$", C_TEAL, 0.44).next_to(ax1.y_axis.get_top(), LEFT, buff=0.25)
        ax1_x = tex(r"$\theta$", C_CREAM, 0.40).next_to(ax1.x_axis.get_right(), DOWN, buff=0.25)

        x_ball = ValueTracker(-2.3)
        ball = always_redraw(lambda: Dot(ax1.c2p(x_ball.get_value(), loss_fn(x_ball.get_value())), color=C_GOLD, radius=0.14))
        grad_arr = always_redraw(
            lambda: Arrow(
                ax1.c2p(x_ball.get_value(), loss_fn(x_ball.get_value())),
                ax1.c2p(x_ball.get_value() - 0.35 * 0.96 * x_ball.get_value(), loss_fn(x_ball.get_value())),
                color=C_GOLD,
                buff=0,
                stroke_width=4,
            )
        )

        self.play_t(Create(ax1), Write(ax1_y), Write(ax1_x), Create(loss_curve), run_time=1.8)
        self.play_t(FadeIn(ball), FadeIn(grad_arr), run_time=0.7)
        self.play_t(x_ball.animate.set_value(0.05), run_time=3.5, rate_func=smooth)
        self.sync_to_cue_end("grad_desc")

        # Cue 2: Out-of-Distribution Extrapolation Pitfall!
        self.play_t(FadeOut(ball), FadeOut(grad_arr), FadeOut(loss_curve), FadeOut(ax1_y), FadeOut(ax1_x), run_time=0.8)

        ax2 = Axes(
            x_range=[0, 5, 1],
            y_range=[-3.5, 4, 1],
            x_length=9.2,
            y_length=4.8,
            axis_config={"color": GRAY_B, "stroke_width": 2},
            tips=False,
        ).move_to(DOWN * 0.2)
        q_y_lbl = tex(r"$Q(s, a)$", C_CREAM, 0.42).next_to(ax2.y_axis.get_top(), LEFT, buff=0.2)

        # Seen good moves on left (x=0.7, 1.5, 2.3)
        seen_pts = [(0.7, 0.25, "Single 6"), (1.5, 0.55, "Full House"), (2.3, -0.15, "PASS")]
        seen_dots = VGroup()
        seen_lbls = VGroup()
        for px, py, nm in seen_pts:
            d = Dot(ax2.c2p(px, py), color=C_TEAL, radius=0.12)
            l = serif(nm, size=22, color=C_TEAL).next_to(d, DOWN, buff=0.22)
            seen_dots.add(d)
            seen_lbls.add(l)

        # Naive curve fits seen points then ROCKETS UP over unseen Trick-1 Bomb at x=4.1!
        bad_curve = ax2.plot(
            lambda x: 0.25 + 0.18 * math.sin(2.0 * x) + 0.42 * max(0.0, x - 2.3) ** 2.2,
            x_range=[0.3, 4.5],
            color=C_RED,
            stroke_width=4,
        )
        halluc_dot = Dot(ax2.c2p(4.1, 0.25 + 0.18 * math.sin(8.2) + 0.42 * (1.8 ** 2.2)), color=C_RED, radius=0.15)
        halluc_lbl = serif("Trick-1 Bomb  (unseen!)", size=24, color=C_RED).next_to(halluc_dot, UP, buff=0.38)
        halluc_ring = SurroundingRectangle(VGroup(halluc_dot, halluc_lbl), color=C_RED, buff=0.14)

        self.play_t(ReplacementTransform(ax1, ax2), Write(q_y_lbl), FadeIn(seen_dots), FadeIn(seen_lbls), run_time=1.5)
        self.play_t(Create(bad_curve), run_time=2.0)
        self.play_t(FadeIn(halluc_dot), Write(halluc_lbl), Create(halluc_ring), run_time=1.4)
        self.sync_to_cue_end("extrapolation")

        # Cue 3: Negative blunder samples drop in -> curve physically bends DOWN!
        neg_pts = [(3.4, -1.6), (4.1, -2.75)]
        neg_dots = VGroup(*[Dot(ax2.c2p(px, py), color=C_GOLD, radius=0.13) for px, py in neg_pts])
        fixed_curve = ax2.plot(
            lambda x: 0.25 + 0.18 * math.sin(2.0 * x) - 0.72 * max(0.0, x - 2.3) ** 1.75,
            x_range=[0.3, 4.5],
            color=C_GREEN,
            stroke_width=4,
        )
        loss_eq = tex(
            r"$\mathcal{L} = \mathcal{L}_{\mathrm{SmoothL1}} + 0.50\,\mathcal{L}_{\mathrm{CE}} + 1.55\,\mathcal{L}_{\mathrm{ListNet}}$",
            C_CREAM,
            0.46,
        ).to_edge(UP, buff=0.45)

        self.play_t(FadeOut(halluc_ring), FadeOut(halluc_dot), FadeIn(neg_dots, shift=DOWN * 0.4), run_time=1.2)
        self.play_t(
            Transform(bad_curve, fixed_curve),
            halluc_lbl.animate.next_to(neg_dots[1], DOWN, buff=0.22).set_color(C_GOLD),
            run_time=2.0,
            rate_func=smooth,
        )
        self.play_t(Write(loss_eq), run_time=2.0)
        self.sync_to_cue_end("fix_curve")

        # Cue 4: Honest ML Lab Progression Chart (WarmStart 48.5% saved as best checkpoint!)
        self.play_t(
            FadeOut(ax2),
            FadeOut(q_y_lbl),
            FadeOut(seen_dots),
            FadeOut(seen_lbls),
            FadeOut(neg_dots),
            FadeOut(bad_curve),
            FadeOut(halluc_lbl),
            FadeOut(loss_eq),
            run_time=0.9,
        )

        ax3 = Axes(
            x_range=[0, 4, 1],
            y_range=[35, 58, 5],
            x_length=9.6,
            y_length=4.5,
            axis_config={"color": GRAY_B, "stroke_width": 2},
            tips=False,
        ).move_to(DOWN * 0.25)
        y_50 = DashedLine(ax3.c2p(0, 50), ax3.c2p(4, 50), color=C_GREEN, stroke_width=2)
        lbl_50 = serif("50% parity", size=22, color=C_GREEN).next_to(y_50, RIGHT, buff=0.18)
        chart_title = serif("ML Lab Checkpoints  (vs. Strong Heuristic)", size=32, color=C_CREAM).to_edge(UP, buff=0.5)

        pts = [(0.5, 48.5, "WarmStart\n48.5%", C_GOLD), (1.5, 46.0, "RL 1\n46.0%", C_PURPLE), (2.5, 42.0, "RL 2\n42.0%", C_PURPLE), (3.5, 40.5, "RL 3\n40.5%", C_RED)]
        p_coords = [ax3.c2p(x, y) for x, y, _, _ in pts]
        segs = VGroup(*[Line(p_coords[i], p_coords[i + 1], color=C_PURPLE, stroke_width=3.5) for i in range(3)])
        dots3 = VGroup()
        lbls3 = VGroup()
        for (x, y, txt, col), c in zip(pts, p_coords):
            dots3.add(Dot(c, color=col, radius=0.14 if x < 1 else 0.10))
            if x < 1:
                lbls3.add(serif(txt, size=22, color=col).next_to(c, UP, buff=0.52))
            else:
                lbls3.add(serif(txt, size=22, color=col).next_to(c, DOWN, buff=0.26))

        best_ring = Circle(radius=0.35, color=C_GOLD, stroke_width=3).move_to(p_coords[0])
        best_note = serif("Best checkpoint restored  (held-out test: 51.0% WR)", size=26, color=C_GOLD).to_edge(DOWN, buff=0.5)

        self.play_t(Write(chart_title), Create(ax3), Create(y_50), FadeIn(lbl_50), run_time=1.5)
        self.play_t(Create(segs), LaggedStart(*[FadeIn(d) for d in dots3], lag_ratio=0.2), FadeIn(lbls3), run_time=2.4)
        self.play_t(Create(best_ring), Write(best_note), run_time=1.8)
        self.play_t(Indicate(best_ring, color=C_GOLD, scale_factor=1.18), run_time=1.2)
        self.finish_scene()


# ==============================================================================
# SCENE 5: 2v2 Duplicate Seat-Swapping Rotation & 200-Game Bars
# ==============================================================================
class Scene05_Duplicate2v2(TimedScene):
    scene_id = "Scene05_Duplicate2v2"

    def construct(self):
        self.setup_timing()
        self.wait_t(0.5)

        # Clean geometric circle on pure #000000
        table_c = ORIGIN
        ring = Circle(radius=2.35, color=GRAY_B, stroke_width=2.5).move_to(table_c)

        # Fixed hand positions at S, N, E, W
        pos_s = table_c + DOWN * 2.35
        pos_n = table_c + UP * 2.35
        pos_e = table_c + RIGHT * 2.35
        pos_w = table_c + LEFT * 2.35

        hand_dots = VGroup(*[Dot(p, radius=0.16, color=GRAY_A) for p in (pos_s, pos_n, pos_e, pos_w)])
        hand_lbls = VGroup(
            serif("S", size=24, color=C_DIM).next_to(pos_s, DOWN, buff=0.55),
            serif("N", size=24, color=C_DIM).next_to(pos_n, UP, buff=0.55),
            serif("E", size=24, color=C_DIM).next_to(pos_e, RIGHT, buff=0.55),
            serif("W", size=24, color=C_DIM).next_to(pos_w, LEFT, buff=0.55),
        )

        # Partnership cross (rotates 90 deg during duplicate seat swap!)
        ns_line = Line(pos_s, pos_n, color=C_TEAL, stroke_width=4, stroke_opacity=0.65)
        ew_line = Line(pos_w, pos_e, color=C_RED, stroke_width=4, stroke_opacity=0.65)
        ns_rings = VGroup(
            Circle(radius=0.40, color=C_TEAL, stroke_width=3.5).move_to(pos_s),
            Circle(radius=0.40, color=C_TEAL, stroke_width=3.5).move_to(pos_n),
        )
        ew_rings = VGroup(
            Circle(radius=0.40, color=C_RED, stroke_width=3.5).move_to(pos_e),
            Circle(radius=0.40, color=C_RED, stroke_width=3.5).move_to(pos_w),
        )
        teams_rot = VGroup(ns_line, ew_line, ns_rings, ew_rings)

        leg_nn = serif("Blue = DanZero-v2  (2 copies)", size=26, color=C_TEAL).to_corner(UL, buff=0.55)
        leg_bl = serif("Red  = Baseline AI (2 copies)", size=26, color=C_RED).next_to(leg_nn, DOWN, aligned_edge=LEFT, buff=0.18)

        self.play_t(Create(ring), FadeIn(hand_dots), FadeIn(hand_lbls), run_time=1.4)
        self.play_t(Create(teams_rot), Write(leg_nn), Write(leg_bl), run_time=1.8)
        self.sync_to_cue_end("what_is_h2h")

        # Cue 2: Lucky 3 Bombs land on fixed S & N hands!
        bombs_n = serif("3 Lucky Bombs", size=22, color=C_GOLD).next_to(pos_n, RIGHT, buff=0.72)
        bombs_s = serif("3 Lucky Bombs", size=22, color=C_GOLD).next_to(pos_s, RIGHT, buff=0.72)
        self.play_t(FadeIn(bombs_n, shift=DOWN * 0.2), FadeIn(bombs_s, shift=UP * 0.2), run_time=1.2)
        self.play_t(Indicate(bombs_n, color=C_GOLD), Indicate(bombs_s, color=C_GOLD), run_time=1.1)
        self.sync_to_cue_end("lucky_deal")

        # Cue 3: PURE MANIM 90-DEGREE SEAT SWAP ROTATION!
        swap_banner = serif("Game 2: Same 4 hands, teams rotated 90°", size=30, color=C_GOLD).to_edge(DOWN, buff=0.45)
        self.play_t(
            Rotate(teams_rot, angle=PI / 2, about_point=table_c),
            Write(swap_banner),
            run_time=2.6,
            rate_func=smooth,
        )
        self.wait_t(1.2)
        self.sync_to_cue_end("seat_swap")

        # Cue 4: Slide table left, animate clean 200-game duplicate win-rate bars!
        table_all = VGroup(ring, hand_dots, hand_lbls, teams_rot, bombs_n, bombs_s)
        self.play_t(FadeOut(swap_banner), table_all.animate.scale(0.75).to_edge(LEFT, buff=0.8), run_time=1.1)

        ax_x0 = 0.2
        bar_max_w = 5.4
        y_g = 1.05
        y_h = -1.25

        # Dashed 50% line
        x_50 = ax_x0 + bar_max_w * 0.50
        dash_50 = DashedLine([x_50, 2.0, 0], [x_50, -2.2, 0], color=C_GOLD, stroke_width=2, stroke_opacity=0.50).set_z_index(-1)
        lbl_50 = serif("50%", size=22, color=C_GOLD).next_to(dash_50, UP, buff=0.15)

        t_greedy = serif("vs. Greedy Baseline  (200 games)", size=26, color=C_CREAM).move_to([ax_x0, y_g + 0.55, 0], aligned_edge=LEFT)
        t_heur = serif("vs. Strong Heuristic  (200 games)", size=26, color=C_CREAM).move_to([ax_x0, y_h + 0.55, 0], aligned_edge=LEFT)

        p_tr = ValueTracker(0.01)
        bar_g = always_redraw(lambda: Rectangle(width=max(0.05, bar_max_w * 0.985 * p_tr.get_value()), height=0.46, fill_color=C_GREEN, fill_opacity=0.9, stroke_width=0).move_to([ax_x0, y_g, 0], aligned_edge=LEFT))
        bar_h = always_redraw(lambda: Rectangle(width=max(0.05, bar_max_w * 0.510 * p_tr.get_value()), height=0.46, fill_color=C_TEAL, fill_opacity=0.9, stroke_width=0).move_to([ax_x0, y_h, 0], aligned_edge=LEFT))

        pct_g = serif("98.5%", size=32, color=C_GREEN).move_to([ax_x0 + bar_max_w + 0.65, y_g, 0])
        sub_g = serif("+3.79 avg levels  |  93% double wins", size=21, color=C_DIM).move_to([ax_x0, y_g - 0.5, 0], aligned_edge=LEFT)
        pct_h = serif("51.0%", size=32, color=C_TEAL).move_to([ax_x0 + bar_max_w * 0.51 + 0.72, y_h, 0])
        sub_h = serif("+0.06 avg levels  |  < 0.2 ms per move", size=21, color=C_DIM).move_to([ax_x0, y_h - 0.5, 0], aligned_edge=LEFT)

        self.play_t(Create(dash_50), FadeIn(lbl_50), Write(t_greedy), Write(t_heur), FadeIn(bar_g), FadeIn(bar_h), run_time=1.2)
        self.play_t(p_tr.animate.set_value(1.0), run_time=2.4, rate_func=smooth)
        self.play_t(FadeIn(pct_g), FadeIn(sub_g), FadeIn(pct_h), FadeIn(sub_h), run_time=1.0)
        self.play_t(Indicate(pct_g, color=C_GREEN), Indicate(pct_h, color=C_TEAL), run_time=1.2)
        self.finish_scene()


# ==============================================================================
# SCENE 6: Fast Neural Intuition + Common-Random-Numbers Monte Carlo Tree
# ==============================================================================
class Scene06_CRNSearch(TimedScene):
    scene_id = "Scene06_CRNSearch"

    def construct(self):
        self.setup_timing()
        self.wait_t(0.5)

        # Root state node on the left
        root_pos = LEFT * 5.6
        root = Circle(radius=0.32, color=C_TEAL, stroke_width=3.5, fill_color=BLACK, fill_opacity=1.0).move_to(root_pos)
        root_lbl = serif("Your Turn", size=24, color=C_TEAL).next_to(root, DOWN, buff=0.25)

        # Four candidate branches
        cand_specs = [
            (2.2, "Full House 3s", "+0.28", C_GREEN, True),
            (0.75, "Straight 5–9", "+0.16", C_TEAL, True),
            (-0.75, "Single 6", "+0.09", C_TEAL, True),
            (-2.25, "Trick-1 4-Bomb", "-2.85", C_RED, False),
        ]
        cand_nodes = []
        cand_lines = VGroup()
        cand_lbls = VGroup()
        for cy, name, score, col, _viable in cand_specs:
            p = np.array([-2.2, cy, 0])
            ln = Line(root.get_right(), p + LEFT * 0.22, color=col, stroke_width=2.5)
            nd = Dot(p, radius=0.14, color=col)
            lb = serif(f"{name}  ({score})", size=24, color=col).next_to(nd, UP, buff=0.16)
            cand_lines.add(ln)
            cand_nodes.append(nd)
            cand_lbls.add(lb)

        self.play_t(Create(root), Write(root_lbl), run_time=1.1)
        self.play_t(
            LaggedStart(*[Create(l) for l in cand_lines], lag_ratio=0.15),
            LaggedStart(*[FadeIn(n) for n in cand_nodes], lag_ratio=0.15),
            FadeIn(cand_lbls),
            run_time=2.0,
        )
        self.sync_to_cue_end("two_systems")

        # Cue 2: Prune the Trick-1 4-Bomb immediately!
        pruned_grp = VGroup(cand_lines[3], cand_nodes[3], cand_lbls[3])
        x_mark = Cross(cand_lbls[3], stroke_color=C_RED, stroke_width=4)
        prune_note = serif("Pruned in 2 ms  (DanZero + Pagat guardrails)", size=24, color=C_RED).next_to(cand_nodes[3], RIGHT, buff=0.6)
        self.play_t(Create(x_mark), Write(prune_note), run_time=1.4)
        self.play_t(pruned_grp.animate.set_opacity(0.22), x_mark.animate.set_opacity(0.5), run_time=1.0)
        self.sync_to_cue_end("prune")

        # Cue 3: Common-Random-Numbers parallel rollout trees fanning right from the 3 surviving moves!
        self.play_t(FadeOut(prune_note), run_time=0.5)
        rollout_lines = VGroup()
        term_dots = VGroup()
        rng = np.random.default_rng(11)
        x_deals = [0.4, 2.0, 3.6, 5.1]

        for bi in range(3):
            start_p = cand_nodes[bi].get_center()
            base_y = cand_specs[bi][0]
            col = C_GREEN if bi == 0 else C_TEAL
            for r_off in [-0.38, -0.13, 0.13, 0.38]:
                prev = start_p + RIGHT * 0.14
                for xi in x_deals:
                    nxt = np.array([xi, base_y + r_off + rng.uniform(-0.08, 0.08), 0])
                    rollout_lines.add(Line(prev, nxt, color=col, stroke_width=1.4, stroke_opacity=0.55))
                    prev = nxt
                term_dots.add(Dot(prev, radius=0.06, color=C_GOLD if bi == 0 else col))

        # Sweeping vertical gold CRN slice showing IDENTICAL deals across all 3 moves!
        crn_x = ValueTracker(0.4)
        crn_band = always_redraw(
            lambda: DashedLine([crn_x.get_value(), 2.65, 0], [crn_x.get_value(), -1.35, 0], color=C_GOLD, stroke_width=2.8)
        )
        crn_lbl = serif("Identical Deal k  (Common Random Numbers)", size=25, color=C_GOLD).move_to([2.4, 3.18, 0])
        crn_deal_tag = always_redraw(
            lambda: serif("Deal k", size=20, color=C_GOLD).next_to(crn_band, UP, buff=0.12)
        )

        self.play_t(LaggedStart(*[Create(l) for l in rollout_lines], lag_ratio=0.015), FadeIn(term_dots), run_time=2.8)
        self.play_t(FadeIn(crn_band), Write(crn_lbl), FadeIn(crn_deal_tag), run_time=0.8)
        self.play_t(crn_x.animate.set_value(4.9), run_time=3.2, rate_func=smooth)
        self.sync_to_cue_end("crn")

        # Cue 4: Winning branch glows bright gold -> clean minimal closing line!
        win_tag = serif("Best Play: +0.23 lv  (55% Win)", size=24, color=C_GOLD).move_to([4.1, -2.25, 0])
        self.play_t(
            FadeOut(crn_band),
            FadeOut(crn_lbl),
            FadeOut(crn_deal_tag),
            cand_lines[0].animate.set_color(C_GOLD).set_stroke(width=5),
            cand_nodes[0].animate.set_color(C_GOLD).scale(1.35),
            cand_lbls[0].animate.set_color(C_GOLD),
            FadeIn(win_tag),
            run_time=1.6,
        )
        self.wait_t(1.8)

        closing = serif("Intuition filters noise.  Search breaks close ties.", size=42, color=C_CREAM).move_to(ORIGIN)
        self.play_t(*[FadeOut(m) for m in self.mobjects], run_time=1.0)
        self.play_t(Write(closing), run_time=1.8)
        self.finish_scene(fade_dur=1.2)
