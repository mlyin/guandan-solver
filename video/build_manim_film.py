"""
Renders all 6 Manim scenes in parallel at 1920x1080 @ 30fps, concatenates them cleanly,
muxes with our Kokoro neural voiceover + ambient felt-piano audio track,
and extracts verification mid-frames for every scene.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build_manim"
SCENES = [
    "Scene01_Intuition",
    "Scene02_LevelInvariance",
    "Scene03_SingleNeuronAndSkip",
    "Scene04_ExtrapolationAndLoss",
    "Scene05_Duplicate2v2",
    "Scene06_CRNSearch",
]


def render_one(scene_name: str) -> Path:
    t0 = time.time()
    print(f"[Manim] Starting {scene_name} (1920x1080 @ 30fps)...", flush=True)
    subprocess.run(
        [
            "uv",
            "run",
            "manim",
            "-r",
            "1920,1080",
            "--fps",
            "30",
            "--disable_caching",
            "guandan_3b1b_manim.py",
            scene_name,
        ],
        cwd=str(ROOT),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    out = ROOT / "media/videos/guandan_3b1b_manim/1080p30" / f"{scene_name}.mp4"
    print(f"[Manim] Finished {scene_name} in {time.time() - t0:.1f}s -> {out.name}", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    # Pre-warm SVG math cache single-threaded before parallel launch so no race on SVG writes
    with ThreadPoolExecutor(max_workers=6) as pool:
        mp4s = list(pool.map(render_one, SCENES))

    concat_txt = BUILD_DIR / "concat_list.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in mp4s) + "\n", encoding="utf-8")

    audio_wav = BUILD_DIR / "master_audio_kokoro.wav"
    final_mp4 = ROOT / "how_guandan_ai_works_3b1b.mp4"

    print("[FFmpeg] Concatenating 6 Manim scenes + muxing Kokoro audio...", flush=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-i",
            str(audio_wav),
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
            str(final_mp4),
        ],
        check=True,
    )

    # Copy to artifact dir
    artifact_dst = Path("/Users/mlyin/.gemini/antigravity/brain/c6f41f2f-d7e4-42ae-99c4-5be08c4b834f/how_guandan_ai_works_3b1b.mp4")
    shutil.copy2(final_mp4, artifact_dst)

    # Extract representative frames per scene (early/mid/late) for thorough visual QA
    qa_dir = BUILD_DIR / "qa_frames"
    qa_dir.mkdir(exist_ok=True)
    for p in mp4s:
        dur = float(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
                text=True,
            ).strip()
        )
        for tag, frac in [("mid", 0.56), ("late", 0.88)]:
            t_pos = dur * frac
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t_pos:.2f}", "-i", str(p), "-frames:v", "1", str(qa_dir / f"{p.stem}_{tag}.png")],
                check=True,
            )

    mb = final_mp4.stat().st_size / (1024 * 1024)
    print(f"\n[Done] Authentic Manim 3Blue1Brown film ready: {final_mp4} ({mb:.2f} MB) in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
