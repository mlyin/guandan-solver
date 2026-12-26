"""
Synthesizes warm, conversational Grant-Sanderson-style narration using
local Kokoro neural TTS (am_michael) + soft minimalist felt-piano underscore.
Outputs per-scene audio tracks and exact cue durations in build_manim/audio_manifest.json
so Manim scenes stay locked to the exact millisecond of every spoken phrase.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import wave

from kokoro_onnx import Kokoro
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "build_manim"
CLIPS_DIR = OUT_DIR / "clips"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

# 6 scenes, each a list of (cue_id, spoken_text, pause_after_sec)
SCENES = [
    {
        "id": "Scene01_Intuition",
        "cues": [
            (
                "hook",
                "Suppose you're sitting at a Gwan Dahn table holding twenty-seven cards, including two wild four of hearts, a pair of eights, and a pair of nines. Should you play a tube, a plate, or save those wild cards for a bomb?",
                0.75,
            ),
            (
                "refresher",
                "If you took a machine learning class back in college, you might remember the central idea — even if the equations are a little rusty. We turn a messy decision into a vector of numbers, feed it into a tunable mathematical function, and ask it for a single score.",
                0.75,
            ),
            (
                "score",
                "Here, that score lives on a simple number line from minus four to plus four: the exact number of levels our team expects to gain or lose if we play that move. Let's open the hood and watch how it actually works.",
                0.9,
            ),
        ],
    },
    {
        "id": "Scene02_LevelInvariance",
        "cues": [
            (
                "vector",
                "Everything starts with a single column of one hundred and twelve numbers. Notice what's clever here: this vector encodes BOTH the cards on the table AND the specific candidate play we are considering.",
                0.7,
            ),
            (
                "level_inv",
                "The first thirty entries count your hand and the remaining unseen cards in the deck. Now pause and notice a neat trick. In Gwan Dahn, whichever rank matches the current level jumps right above the aces.",
                0.65,
            ),
            (
                "level_flip",
                "If we switch from level four to level eight, the four drops back down and the eight flies up into slot fourteen. Because the active level card ALWAYS lives in slot fourteen, the neural network never has to re-learn the game thirteen separate times.",
                0.75,
            ),
            (
                "rest_slots",
                "The middle slots describe the table counts and the candidate action itself — is it a pass, a straight, or a bomb? And the last slots come from our hand partitioner: how many turns your hand takes before and after the play, plus hidden four-of-a-kind bomb threats.",
                0.9,
            ),
        ],
    },
    {
        "id": "Scene03_SingleNeuronAndSkip",
        "cues": [
            (
                "network",
                "Now that one hundred and twelve number vector enters our neural network — a three-layer residual multi-layer perceptron with two hundred and twenty-four neurons per hidden layer.",
                0.65,
            ),
            (
                "one_neuron",
                "If it's been a while since college linear algebra, let's zoom all the way in on just ONE single neuron. All it does is take a weighted sum of the one hundred and twelve inputs — multiplying each entry by a learned weight, adding them up, and shifting by a bias.",
                0.7,
            ),
            (
                "silu",
                "Then it passes that single number through an activation curve. In college you probably saw ReLU — flat on the left, straight line on the right. We use Sigh-loo, its smooth differentiable cousin with a gentle dip below zero so gradients flow cleanly.",
                0.75,
            ),
            (
                "skip",
                "For layers two and three, we add one more modern trick: a green residual skip connection that adds the layer's input directly back to its output. Instead of forcing a layer to reinvent the whole representation, it only has to learn a small refinement.",
                0.75,
            ),
            (
                "params",
                "At the far right, two small output heads read those hidden features: a Value Head predicting expected level gain, and an Outcome Head predicting the six exact Pagat finishes. Add every weight and bias across all five layers, and you get one hundred and twenty-seven thousand, six hundred and eighty-seven trainable knobs.",
                0.95,
            ),
        ],
    },
    {
        "id": "Scene04_ExtrapolationAndLoss",
        "cues": [
            (
                "grad_desc",
                "At first, all one hundred and twenty-seven thousand knobs are random noise. During training, we measure prediction error with a loss function, compute the slope, and roll downhill with gradient descent.",
                0.65,
            ),
            (
                "extrapolation",
                "Wait — here is where card games quietly break naive reinforcement learning. Suppose we only train on good moves the policy actually played, shown as these blue dots. Because the network has never seen an absurd blunder like bombing on trick one, its learned curve can wildly extrapolate straight up into the sky.",
                0.75,
            ),
            (
                "fix_curve",
                "To prevent those hallucinations, Stage One plays a thousand full hands and evaluates both good AND bad legal moves inside the exact same state — pulling that curve right back down where blunders belong, while a ListNet ranking loss keeps the best plays sharply on top.",
                0.75,
            ),
            (
                "ml_lab_honest",
                "Then in Stage Two, we test Bradley-Terry self-play rounds. And look closely at our ML Lab chart: those self-play rounds actually drifted slightly downward from forty-eight point five percent to forty point five percent because ten rollouts from a twenty-seven card opening hand are still noisy. So automatic checkpoint selection kept the peak model instead of shipping the drift.",
                0.95,
            ),
        ],
    },
    {
        "id": "Scene05_Duplicate2v2",
        "cues": [
            (
                "what_is_h2h",
                "Now, since Gwan Dahn is always two versus two, what does a head-to-head tournament actually mean? It means two copies of our neural network team up at South and North, facing two copies of a baseline AI at East and West.",
                0.7,
            ),
            (
                "lucky_deal",
                "Of course, in a card game, luck is huge. Maybe on Deal One, South and North simply got dealt three monster bombs.",
                0.65,
            ),
            (
                "seat_swap",
                "So we steal a classic idea from tournament bridge: duplicate seat-swapping. We freeze those exact four hands in place, rotate both teams ninety degrees around the table, and replay the identical deal. Now the neural network has to defend against those exact same three bombs.",
                0.75,
            ),
            (
                "results",
                "Across two hundred duplicate games, deal luck cancels out cleanly. Our pure neural network crushed the greedy baseline at ninety-eight point five percent — with ninety-three percent double wins — and edged past our strong hand-crafted heuristic at fifty-one percent, in under a fifth of a millisecond per move.",
                0.95,
            ),
        ],
    },
    {
        "id": "Scene06_CRNSearch",
        "cues": [
            (
                "two_systems",
                "Finally, when you ask the ML Coach or Strategy Calculator for advice during a real game, it pairs fast neural intuition with slow, deliberate Monte Carlo lookahead.",
                0.65,
            ),
            (
                "prune",
                "First, in about two milliseconds, DanZero plus Pagat bomb-conservation guardrails score every legal play and immediately prune away early blunders — like wasting a four-bomb on trick one.",
                0.7,
            ),
            (
                "crn",
                "Then, for only the top close contenders, we imagine fourteen consistent hands for the hidden cards and simulate each move to the end of the hand. The crucial detail is Common Random Numbers: every contender is tested against the EXACT SAME fourteen imagined deals, so deal luck can't flip the winner.",
                0.75,
            ),
            (
                "closing",
                "Fast neural intuition filters out the noise; apples-to-apples simulation breaks the close ties. That's the entire brain behind the ML Lab — classic college machine learning, brought to life at the Gwan Dahn table.",
                1.4,
            ),
        ],
    },
]


def resample_to_44100_stereo(in_wav: Path, out_wav: Path) -> float:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(in_wav),
            "-ar",
            "44100",
            "-ac",
            "2",
            "-af",
            "highpass=f=75,acompressor=threshold=-16dB:ratio=2.2:attack=12:release=140,volume=1.18",
            str(out_wav),
        ],
        check=True,
    )
    dur_s = subprocess.check_output(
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
    return float(dur_s)


def read_wav_float(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        return arr.reshape(-1, wf.getnchannels())


def generate_ambient_piano(total_sec: float, sr: int = 44100) -> np.ndarray:
    """Gentle Vincent-Rubinetti-inspired minimalist felt-piano chords beneath the voiceover."""
    n_samples = int(total_sec * sr)
    bed = np.zeros((n_samples, 2), dtype=np.float32)
    chords = [
        [130.81, 196.00, 246.94, 293.66, 329.63],  # Cmaj9
        [110.00, 164.81, 220.00, 246.94, 329.63],  # Am9
        [174.61, 220.00, 261.63, 329.63, 392.00],  # Fmaj9
        [196.00, 246.94, 293.66, 329.63, 440.00],  # G6(9)
    ]
    chord_dur = 6.5
    t_now = 0.0
    c_idx = 0
    while t_now < total_sec:
        notes = chords[c_idx % len(chords)]
        start_s = int(t_now * sr)
        dur_s = min(int((chord_dur + 2.0) * sr), n_samples - start_s)
        if dur_s <= 0:
            break
        t = np.arange(dur_s, dtype=np.float32) / sr
        for ni, freq in enumerate(notes):
            delay = ni * 0.24
            lt = np.maximum(0.0, t - delay)
            mask = (t - delay) >= 0
            env = np.where(mask, (1.0 - np.exp(-lt / 0.05)) * np.exp(-lt / 3.1), 0.0).astype(np.float32)
            tone = (
                0.76 * np.sin(2.0 * np.pi * freq * lt)
                + 0.18 * np.sin(2.0 * np.pi * (freq * 2.0) * lt) * np.exp(-lt / 1.0)
            ).astype(np.float32)
            amp = 0.048 if ni == 0 else 0.030
            pan = 0.35 + 0.30 * (ni / max(1, len(notes) - 1))
            bed[start_s : start_s + dur_s, 0] += tone * env * amp * (1.0 - pan * 0.35)
            bed[start_s : start_s + dur_s, 1] += tone * env * amp * (0.65 + pan * 0.35)
        t_now += chord_dur
        c_idx += 1

    fi = min(n_samples, int(1.8 * sr))
    fo = min(n_samples, int(2.8 * sr))
    bed[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    bed[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]
    return bed


def main() -> None:
    sr = 44100
    kokoro = Kokoro(str(ROOT / "models/kokoro-v1.0.onnx"), str(ROOT / "models/voices-v1.0.bin"))
    manifest = {"voice": "am_michael", "scenes": []}
    all_voice: list[np.ndarray] = []

    for s_idx, sc in enumerate(SCENES):
        scene_chunks: list[np.ndarray] = []
        # 0.5s clean breath at scene opening
        lead = 0.5
        scene_chunks.append(np.zeros((int(lead * sr), 2), dtype=np.float32))
        cursor = lead
        cue_meta = []

        for c_idx, (cid, text, pause_s) in enumerate(sc["cues"]):
            raw_wav = CLIPS_DIR / f"{sc['id']}_{c_idx:02d}_{cid}_raw.wav"
            clean_wav = CLIPS_DIR / f"{sc['id']}_{c_idx:02d}_{cid}.wav"
            samples, k_sr = kokoro.create(text, voice="am_michael", speed=0.97, lang="en-us")
            sf.write(str(raw_wav), samples, k_sr)
            dur = resample_to_44100_stereo(raw_wav, clean_wav)
            raw_wav.unlink(missing_ok=True)

            pcm = read_wav_float(clean_wav)
            pad = np.zeros((int(pause_s * sr), 2), dtype=np.float32)
            scene_chunks.append(pcm)
            scene_chunks.append(pad)

            cue_meta.append(
                {
                    "id": cid,
                    "start": round(cursor, 3),
                    "speechDur": round(dur, 3),
                    "totalDur": round(dur + pause_s, 3),
                    "end": round(cursor + dur + pause_s, 3),
                }
            )
            cursor += dur + pause_s

        scene_pcm = np.concatenate(scene_chunks, axis=0)
        all_voice.append(scene_pcm)
        scene_dur = len(scene_pcm) / sr
        manifest["scenes"].append(
            {
                "id": sc["id"],
                "duration": round(scene_dur, 3),
                "cues": cue_meta,
            }
        )
        print(f"  [{sc['id']}] synthesized ({scene_dur:.2f}s, {len(cue_meta)} cues)")

    full_voice = np.concatenate(all_voice, axis=0)
    total_sec = len(full_voice) / sr
    manifest["totalDuration"] = round(total_sec, 3)

    piano = generate_ambient_piano(total_sec, sr)
    n = min(len(full_voice), len(piano))
    mixed = np.clip(full_voice[:n] * 0.94 + piano[:n] * 0.36, -0.98, 0.98)

    out_wav = OUT_DIR / "master_audio_kokoro.wav"
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((mixed * 32767.0).astype(np.int16).tobytes())

    manifest_path = OUT_DIR / "audio_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nMaster Kokoro audio ready: {out_wav} ({total_sec:.2f}s total)")


if __name__ == "__main__":
    main()
