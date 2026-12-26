"""Build docs/demo_video.mp4 (<=3 min): app screenshots + TTS narration + captions.

Narration uses the offline Windows en-US voice (Microsoft David) via
System.Speech - no paid APIs, consistent with the project's cost story.
Re-run anytime: python scripts/build_video.py
"""
from __future__ import annotations

import subprocess
import textwrap
import wave
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "docs" / "screenshots"
WORK = ROOT / "docs" / "video_work"
OUT = ROOT / "docs" / "demo_video.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
W, H = 1920, 1080

SEGMENTS = [
    ("docs/cover.png", "FurGood Booster",
     "Every pet deserves a great photo, and every great photo deserves funding. This is FurGood Booster."),
    ("docs/screenshots/02_booster_form.png", "1. A rescuer pastes a weak listing",
     "A rescuer pastes a listing: blurry cover, two photos, a two-line description. Our models, trained on PetFinder.my's Adoption Prediction and Pawpularity data, predict pawpularity, the adoption window, and the chance of adoption within thirty days."),
    ("docs/screenshots/03_booster_scored.png", "2. Scores + top fixes (free)",
     "Free shows the top fixes. This weak profile scores twenty-seven out of one hundred: thirty-two pawpularity, twenty-five percent chance of adoption within thirty days."),
    ("docs/screenshots/04_booster_pro.png", "3. Pro ranks every fix (honest gains)",
     "Pro, simulated RM12 and free for shelters with this code, ranks every fix by predicted gain. Unblurring tops the list at about plus four points. Small, and honestly so: our notebook shows photo metadata alone barely predicts engagement, so the composite leans on the adoption model, which validated at AUC zero point six eight."),
    ("docs/screenshots/05_sponsor.png", "4. Sponsor that pet (sandbox checkout)",
     "Now a donor funds that pet's food and vet care. Sandbox checkout: nothing real is charged. The booster score is right there before they give, and the receipt shows where every sen goes: ninety-two percent to care."),
    ("docs/screenshots/06_community.png", "5. Community points + bot filter",
     "Everyday actions earn Fur Points that unlock a sponsor pool. But claims are screened by a bot classifier: burst-like, repetitive sessions score as automated and earn nothing, while human-paced activity is awarded."),
    ("docs/screenshots/07_dashboard.png", "6. Unit economics per 1,000 users",
     "And the economics: four CPU models, no paid APIs, about twelve US cents per thousand users, against conservative funds of roughly sixty dollars per thousand at just one percent donating. Same validation numbers as our notebook, on the dashboard."),
    ("docs/screenshots/01_home.png", "FurGood Booster",
     "FurGood Booster: better listings, funded pets, faster adoptions, at a cost shelters can actually afford. Thank you."),
]


def font(name: str, size: int):
    return ImageFont.truetype(rf"C:\Windows\Fonts\{name}", size)


def make_frame(image_rel: str, title: str, narration: str, out_path: Path) -> None:
    canvas = Image.new("RGB", (W, H), (255, 243, 236))
    shot = Image.open(ROOT / image_rel).convert("RGB")
    shot.thumbnail((W - 40, H - 255))
    canvas.paste(shot, ((W - shot.width) // 2, 15))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, H - 230, W, H], fill=(23, 125, 120))
    d.text((40, H - 220), title, font=font("arialbd.ttf", 34), fill=(255, 199, 120))
    lines = textwrap.wrap(narration, width=100)
    y = H - 178
    for line in lines[:4]:
        d.text((40, y), line, font=font("arial.ttf", 30), fill=(255, 255, 255))
        y += 40
    canvas.save(out_path)


def tts_all(wavs: list[Path]) -> None:
    lines = ["Add-Type -AssemblyName System.Speech",
             "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
             '$s.SelectVoice("Microsoft David Desktop")',
             "$s.Rate = 1; $s.Volume = 100"]
    for (_, _, narration), wav in zip(SEGMENTS, wavs):
        esc = narration.replace("'", "''")
        lines.append(f"$s.SetOutputToWaveFile('{wav}')")
        lines.append(f"$s.Speak('{esc}')")
    lines.append("$s.Dispose()")
    script = WORK / "tts.ps1"
    script.write_text("\n".join(lines), encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)], check=True)


def wav_duration(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    wavs = [WORK / f"seg{i}.wav" for i in range(len(SEGMENTS))]
    tts_all(wavs)
    seg_mp4s = []
    total = 0.0
    for i, ((img, title, narration), wav) in enumerate(zip(SEGMENTS, wavs)):
        dur = wav_duration(wav)
        total += dur + 0.4
        frame = WORK / f"frame{i}.png"
        make_frame(img, title, narration, frame)
        seg = WORK / f"seg{i}.mp4"
        subprocess.run([FFMPEG, "-y", "-loop", "1", "-framerate", "30", "-i", str(frame),
                        "-i", str(wav), "-filter:a", "apad=pad_dur=0.4",
                        "-t", f"{dur + 0.4:.2f}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-r", "30", "-c:a", "aac", "-b:a", "128k", "-shortest", str(seg)],
                       check=True, capture_output=True)
        seg_mp4s.append(seg)
        print(f"segment {i}: {title} ({dur:.1f}s)")
    listfile = WORK / "concat.txt"
    listfile.write_text("".join(f"file '{s.as_posix()}'\n" for s in seg_mp4s), encoding="utf-8")
    print(f"total narration+padding ~{total:.1f}s")
    subprocess.run([FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(listfile),
                    "-c", "copy", str(OUT)], check=True, capture_output=True)
    probe = subprocess.run([FFMPEG, "-i", str(OUT)], capture_output=True, text=True)
    dur_line = [ln for ln in probe.stderr.splitlines() if "Duration" in ln]
    print("Wrote", OUT, OUT.stat().st_size, "bytes")
    print(dur_line[0].strip() if dur_line else "duration probe unavailable")


if __name__ == "__main__":
    main()
