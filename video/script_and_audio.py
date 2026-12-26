"""
Generates the synchronized voiceover narration (macOS Daniel voice),
gentle minimalist 3Blue1Brown-style ambient piano underscore,
and exact millisecond timeline JSON for every chapter and subtitle beat.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import wave

import numpy as np

BUILD_DIR = Path(__file__).resolve().parent / "build"
CLIPS_DIR = BUILD_DIR / "clips"
BUILD_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

# Each chapter has beats: (spoken_text_for_tts, clean_caption_text, pause_after_sec)
CHAPTERS = [
    {
        "id": "intro",
        "title": "How an AI Learns Guan Dan",
        "beats": [
            (
                "If you took a machine learning class back in college, you probably remember the core recipe.",
                "If you took ML back in college, you probably remember the core recipe.",
                0.55,
            ),
            (
                "Turn a messy problem into numbers, pass them through layers of matrix multiplication, and nudge the weights until the predictions get better.",
                "Turn a messy problem into numbers, pass them through matrices, and nudge the weights.",
                0.65,
            ),
            (
                "Let's dust off those ideas and see, step by step, how our neural network actually learns to play Gwan Dahn.",
                "Let's see how that exact recipe learns to play Guan Dan.",
                1.0,
            ),
        ],
    },
    {
        "id": "features",
        "title": "Step 1: Turning Cards into a 112-Number Vector",
        "beats": [
            (
                "First, a neural network can't see hearts, spades, or wild cards. It only understands lists of numbers — vectors.",
                "A neural network can't see suits or cards — only vectors of numbers.",
                0.55,
            ),
            (
                "So whenever it's our turn, we translate both the table state AND one candidate move into a vector of 112 numbers.",
                "We encode both the table state AND one candidate move into a vector x ∈ ℝ¹¹².",
                0.6,
            ),
            (
                "The first 30 numbers count how many of each rank are in your hand, and how many are still unseen in the deck — all sorted in level order, so the active level card always sits right below the jokers.",
                "Slots 0–29: Your hand & unseen deck counts in level-invariant order (Level card = slot 14).",
                0.65,
            ),
            (
                "Next come table context and the move you're considering: is it a pass, a straight, or a bomb? Does it break a four-of-a-kind?",
                "Slots 30–73: Seat card counts, active trick target, and candidate action properties.",
                0.6,
            ),
            (
                "And the final 38 numbers come from our hand partitioner: how many turns your hand takes before and after the move, plus hidden bomb threats.",
                "Slots 74–111: Hand partition turns before vs. after, control count, and hidden 4+ bomb threats.",
                1.0,
            ),
        ],
    },
    {
        "id": "mlp",
        "title": "Step 2: Inside the 127,687-Parameter Residual MLP",
        "beats": [
            (
                "Now we feed that 112-number vector into a multi-layer perceptron — the classic neural network from your college textbook, with one modern twist.",
                "Now x enters a Residual Multi-Layer Perceptron (MLP).",
                0.55,
            ),
            (
                "Layer one multiplies our 112 inputs by a 224-by-112 matrix of learned weights, adds 224 biases, and passes the result through a smooth curve called Sigh-loo.",
                "Layer 1: h₁ = SiLU(W₁x + b₁)  →  224×112 weights + 224 biases = 25,312 parameters.",
                0.65,
            ),
            (
                "Layers two and three each map 224 neurons to 224 neurons — 50,400 parameters apiece — with a residual skip connection that adds the layer's input right back to its output.",
                "Layers 2 & 3: 50,400 params each, with green residual skip connections (+ h) for clean gradients.",
                0.65,
            ),
            (
                "Finally, two small output heads read those 224 hidden features: a Value Head predicting expected team level gain from minus 4 to plus 4, and an Outcome Head predicting the exact 6 Pagat finishes.",
                "Output Heads: Value Head Q(s,a) ∈ [-4, +4] (225 params) + 6-Outcome Head (1,350 params).",
                0.65,
            ),
            (
                "Add all five layers together, and you get 127,687 trainable knobs. Every single one is just a floating-point number inside weights dot j-son.",
                "25,312 + 50,400 + 50,400 + 225 + 1,350 = 127,687 total learned parameters.",
                1.0,
            ),
        ],
    },
    {
        "id": "training",
        "title": "Step 3: How Those 127,687 Knobs Learn",
        "beats": [
            (
                "At the start, all 127,687 weights are random noise, so the network plays terribly. To train it, we simulate full four-player Gwan Dahn hands and use gradient descent to push the loss downhill.",
                "Training starts from random weights and uses gradient descent to minimize prediction error.",
                0.6,
            ),
            (
                "Here's the classic catch in reinforcement learning: if the network only trains on moves it actually chose, it never sees why terrible moves are bad, so it hallucinates wild positive scores for blunders.",
                "Naive Q-learning pitfall: unseen blunders extrapolate wildly to fake high Q-values.",
                0.65,
            ),
            (
                "So in Stage One, we play 1,000 hands and grade groups of legal moves side-by-side in the exact same state — combining a value loss, an outcome cross-entropy loss, and a ListNet ranking loss.",
                "Stage 1 (1,000 hands): Group-wise Value + Outcome Cross-Entropy + ListNet Ranking loss.",
                0.65,
            ),
            (
                "In Stage Two, we test Bradley-Terry self-play rounds. And notice something honest in the ML Lab chart: when noisy self-play drifted slightly from 48.5 percent down to 40.5 percent, our trainer automatically restored the best checkpoint.",
                "Honest ML Lab telemetry: RL rounds drifted on noisy rollouts, so best-checkpoint selection kept the peak model.",
                1.0,
            ),
        ],
    },
    {
        "id": "tournament",
        "title": "Step 4: Fair 2v2 Duplicate Tournaments",
        "beats": [
            (
                "You might wonder: Gwan Dahn is a 2-versus-2 partnership game, so what does a head-to-head tournament mean?",
                "Guan Dan is 2v2 — so 'head-to-head' means Partnership A vs. Partnership B.",
                0.55,
            ),
            (
                "It means two copies of our neural network sit opposite each other at South and North, playing against two copies of a baseline AI at East and West.",
                "Two copies of DanZero-v2 (South & North) team up against two copies of the baseline (East & West).",
                0.6,
            ),
            (
                "To eliminate card luck, we use duplicate seat-swapping, just like tournament bridge. Suppose South and North get dealt three lucky bombs on Deal One.",
                "Duplicate seat-swapping cancels deal luck: every deal is played twice with identical hands.",
                0.6,
            ),
            (
                "We immediately replay the exact same four hands, except now the neural network takes the East-West seats and has to defend against those three bombs.",
                "Game 2 swaps the teams onto the exact same cards — luck cancels out cleanly.",
                0.6,
            ),
            (
                "Across 200 duplicate games, our neural network crushed the greedy AI at 98.5 percent — with 93 percent double wins — and edged past our strong hand-crafted heuristic at 51 percent.",
                "200 duplicate games: 98.5% WR vs. Greedy (+3.79 lv) and 51.0% WR vs. Strong Heuristic (+0.06 lv).",
                1.0,
            ),
        ],
    },
    {
        "id": "inference",
        "title": "Step 5: Intuition Meets Monte Carlo Lookahead",
        "beats": [
            (
                "Finally, when you click M L Coach or run the Strategy Calculator at play time, the AI combines fast neural intuition with slow deliberate search.",
                "At play time: Fast Neural Intuition + Pagat Guardrails + Slow Monte Carlo Search.",
                0.55,
            ),
            (
                "First, DanZero-v2 scores every legal move in a few milliseconds, paired with Pagat tactical guardrails that keep you from wasting bombs on trick one.",
                "Step A (2 ms): DanZero-v2 + Pagat bomb-conservation rules prune away blunders immediately.",
                0.65,
            ),
            (
                "Next, for only the top close contenders, we sample 14 consistent unseen deals using Common Random Numbers — meaning every candidate move is tested on the exact same imagined opponent hands.",
                "Step B (CRN Rollouts): Top contenders are simulated to the end on the EXACT same imagined deals.",
                0.65,
            ),
            (
                "Intuition filters out the nonsense, and apples-to-apples simulation breaks the close ties.",
                "Neural intuition filters noise; Common-Random-Numbers lookahead breaks close ties.",
                1.0,
            ),
        ],
    },
    {
        "id": "outro",
        "title": "The Complete Loop",
        "beats": [
            (
                "Put it all together: cards become a 112-number vector, 127,687 trained weights score each move, duplicate 2v2 matches verify real progress, and Monte Carlo rollouts double-check the toughest spots.",
                "112D Vector → 127,687-Param ResMLP → 2v2 Duplicate Eval → CRN Monte Carlo Search.",
                0.65,
            ),
            (
                "That's the whole brain behind the ML Lab — classic college machine learning, brought to life at the Gwan Dahn table.",
                "Classic machine learning foundations — brought to life at the Guan Dan table.",
                1.5,
            ),
        ],
    },
]


def synthesize_clip(text: str, out_wav: Path, voice: str = "Daniel", rate: int = 166) -> float:
    aiff_path = out_wav.with_suffix(".aiff")
    subprocess.run(
        ["say", "-v", voice, "-r", str(rate), "-o", str(aiff_path), text],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(aiff_path),
            "-ar",
            "44100",
            "-ac",
            "2",
            "-af",
            "highpass=f=80,acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120,volume=1.15",
            str(out_wav),
        ],
        check=True,
    )
    aiff_path.unlink(missing_ok=True)
    dur_str = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(out_wav),
        ],
        text=True,
    ).strip()
    return float(dur_str)


def read_wav_float(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        return arr.reshape(-1, wf.getnchannels())


def generate_ambient_piano_bed(total_sec: float, sr: int = 44100) -> np.ndarray:
    """
    Synthesize a gentle, contemplative 3Blue1Brown-style minimalist felt-piano chord bed
    (Cmaj9 -> Am9 -> Fmaj7 -> G6) with soft harmonic decay and warm stereo shimmer.
    """
    n_samples = int(total_sec * sr)
    bed = np.zeros((n_samples, 2), dtype=np.float32)

    # Frequencies in Hz for a warm C-major / A-minor contemplative progression
    chords = [
        [130.81, 196.00, 246.94, 293.66, 329.63],  # Cmaj9
        [110.00, 164.81, 220.00, 246.94, 329.63],  # Am9
        [174.61, 220.00, 261.63, 329.63, 392.00],  # Fmaj9
        [196.00, 246.94, 293.66, 329.63, 440.00],  # G6(9)
    ]

    chord_dur = 6.0  # 6 seconds per chord -> unhurried, reflective
    t_now = 0.0
    c_idx = 0

    while t_now < total_sec:
        notes = chords[c_idx % len(chords)]
        start_s = int(t_now * sr)
        dur_s = min(int((chord_dur + 1.5) * sr), n_samples - start_s)
        if dur_s <= 0:
            break
        t = np.arange(dur_s, dtype=np.float32) / sr

        # Arpeggiate notes very gently (0.18s stagger) with soft felt-piano attack/decay
        for ni, freq in enumerate(notes):
            delay = ni * 0.22
            local_t = t - delay
            mask = local_t >= 0
            lt = np.where(mask, local_t, 0.0)
            env = np.where(
                mask,
                (1.0 - np.exp(-lt / 0.045)) * np.exp(-lt / 2.9),
                0.0,
            ).astype(np.float32)
            # Fundamental + soft 2nd & 3rd harmonics (warm Rhodes / felt piano tone)
            tone = (
                0.72 * np.sin(2.0 * np.pi * freq * lt)
                + 0.20 * np.sin(2.0 * np.pi * (freq * 2.0) * lt) * np.exp(-lt / 1.1)
                + 0.06 * np.sin(2.0 * np.pi * (freq * 3.0) * lt) * np.exp(-lt / 0.6)
            ).astype(np.float32)
            pan = 0.35 + 0.30 * (ni / max(1, len(notes) - 1))
            amp = 0.055 if ni == 0 else 0.036
            bed[start_s : start_s + dur_s, 0] += tone * env * amp * (1.0 - pan * 0.4)
            bed[start_s : start_s + dur_s, 1] += tone * env * amp * (0.6 + pan * 0.4)

        t_now += chord_dur
        c_idx += 1

    # Gentle fade-in (1.5s) and fade-out (2.5s)
    fi = min(n_samples, int(1.5 * sr))
    fo = min(n_samples, int(2.5 * sr))
    bed[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    bed[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]
    return bed


def main() -> None:
    sr = 44100
    timeline = {"fps": 30, "width": 1920, "height": 1080, "chapters": []}
    audio_segments: list[np.ndarray] = []

    # 0.8s opening title breath
    lead_in = 0.8
    audio_segments.append(np.zeros((int(lead_in * sr), 2), dtype=np.float32))
    cursor = lead_in

    for ch_idx, ch in enumerate(CHAPTERS):
        ch_start = cursor
        ch_beats = []
        for b_idx, (spoken, caption, pause_s) in enumerate(ch["beats"]):
            clip_path = CLIPS_DIR / f"ch{ch_idx:02d}_b{b_idx:02d}.wav"
            dur = synthesize_clip(spoken, clip_path)
            pcm = read_wav_float(clip_path)
            pad = np.zeros((int(pause_s * sr), 2), dtype=np.float32)

            beat_start = cursor
            beat_end = cursor + dur + pause_s
            ch_beats.append(
                {
                    "index": b_idx,
                    "start": round(beat_start, 3),
                    "speechEnd": round(cursor + dur, 3),
                    "end": round(beat_end, 3),
                    "caption": caption,
                }
            )
            audio_segments.append(pcm)
            audio_segments.append(pad)
            cursor = beat_end

        timeline["chapters"].append(
            {
                "id": ch["id"],
                "title": ch["title"],
                "start": round(ch_start, 3),
                "end": round(cursor, 3),
                "beats": ch_beats,
            }
        )

    total_sec = cursor + 0.6
    audio_segments.append(np.zeros((int(0.6 * sr), 2), dtype=np.float32))
    voice_track = np.concatenate(audio_segments, axis=0)
    total_sec = len(voice_track) / sr
    timeline["totalDuration"] = round(total_sec, 3)

    # Mix warm ambient piano bed underneath narration
    piano_bed = generate_ambient_piano_bed(total_sec, sr)
    n = min(len(voice_track), len(piano_bed))
    mixed = np.clip(voice_track[:n] * 0.92 + piano_bed[:n] * 0.42, -0.98, 0.98)

    out_wav = BUILD_DIR / "master_audio.wav"
    pcm16 = (mixed * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    tl_path = BUILD_DIR / "timeline.json"
    with open(tl_path, "w", encoding="utf-8") as fp:
        json.dump(timeline, fp, indent=2)

    print(f"Synthesized {len(CHAPTERS)} chapters, total duration = {total_sec:.2f}s -> {out_wav}")


if __name__ == "__main__":
    main()
