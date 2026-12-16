"""Build a narrated <= 3-minute MP4 walkthrough video for PawFund using Windows TTS + ffmpeg."""

from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
FFMPEG = Path(imageio_ffmpeg.get_ffmpeg_exe())
OUT_MP4 = REPO_ROOT / "reports" / "demo_video" / "pawfund_demo_walkthrough.mp4"

W, H = 1280, 800

SCENES: list[dict[str, str]] = [
    {
        "id": "01_intro",
        "title": "PawFund: digital fundraising for rescue pets",
        "subtitle": "AI Fur Good hackathon  ·  28% of listed pets are not adopted within 100 days",
        "image": "reports/screenshots/01_photo_booster.png",
        "crop": "top",
        "narration": (
            "Rescue shelters and individual rescuers struggle to fundraise online because a lonely Donate button "
            "rarely inspires action, and paid AI APIs cost more to run than small rescues raise. "
            "In PetFinder's historical dataset, twenty-eight percent of listed pets, over four thousand animals, "
            "remain unadopted after one hundred days. "
            "Meet PawFund: a purely digital fundraising system backed by client-side machine learning "
            "that runs directly in the user's browser at zero inference cost."
        ),
    },
    {
        "id": "02_photo_booster",
        "title": "Photo Booster: pick the best cover photo in the browser",
        "subtitle": "4.6 MB quantized model on the user's device  ·  framing tips  ·  pay-what-you-want unlock",
        "image": "reports/screenshots/01_photo_booster.png",
        "crop": "full",
        "narration": (
            "First, Photo Booster helps rescuers choose a stronger cover photo. "
            "Here we upload three fresh photos of the same dog: one close and sharp, one far away behind kennel bars, "
            "and one dark and blurred. A four point six megabyte quantized MobileNet model runs on the user's own device, "
            "with no server or paid API, ranks the three photos, and flags framing problems such as blur or a hidden face. "
            "These tips reflect historical page-view patterns; we do not claim they increase donations. "
            "After three free checks a day, users can unlock unlimited checks with a pay-what-you-want gift, "
            "and the net amount goes to the verified shelter they pick."
        ),
    },
    {
        "id": "03_sponsor",
        "title": "Sponsor a Pet: fund the pets most likely to wait longest",
        "subtitle": "0.38 MB LightGBM risk model in the browser  ·  blank-field defaults  ·  scam text blocked",
        "image": "reports/screenshots/02_sponsor_long_stayer.png",
        "crop": "top",
        "narration": (
            "Second, the Sponsor a Pet page ranks pets by their predicted risk of staying in a shelter past one hundred days. "
            "A rescuer can check a new pet profile in the browser with a zero point three eight megabyte LightGBM model, "
            "even when optional fields such as age are left blank, and get a long-stay risk and a monthly care estimate. "
            "To prevent off-platform scams, the API rejects campaign stories that contain external links or personal "
            "bank account numbers. A clean story joins the feed, where supporters can give once or every month."
        ),
    },
    {
        "id": "04_ledger",
        "title": "Shelter Ledger: every completed gift, by verified shelter",
        "subtitle": "Flagged gifts held for review and excluded  ·  10% partner match simulated  ·  test-mode payments",
        "image": "reports/screenshots/03_transparent_ledger.png",
        "crop": "top",
        "narration": (
            "The Shelter Ledger shows gross and net totals for each verified shelter, plus a simulated ten percent "
            "partner match. All payments in this demo run in test mode with no real charges. "
            "The API enforces per-IP and per-account rate limits, a daily demo quota, and fraud rules: "
            "bursts of tiny gifts or many accounts on one device are held for review and left out of shelter totals."
        ),
    },
    {
        "id": "05_validation_a",
        "title": "Model A: Pawpularity, 5-fold StratifiedKFold",
        "subtitle": "RMSE 19.27 vs 20.59 mean and Ridge baselines  ·  Spearman 0.303  ·  pairwise accuracy 60.4%",
        "image": "reports/pawpularity_error_analysis.png",
        "crop": "fit",
        "narration": (
            "Every metric in our public Kaggle Notebook is validated honestly with zero leakage. "
            "Model A reaches nineteen point two seven RMSE across five-fold Stratified K-Fold, "
            "beating both the twenty point five nine mean baseline and Ridge on twelve ground-truth flags, "
            "with sixty point four percent pairwise cover-selection accuracy."
        ),
    },
    {
        "id": "06_validation_b",
        "title": "Model B: long-stay risk, 5-fold GroupKFold by RescuerID",
        "subtitle": "Full model ROC-AUC 0.728, QWK 0.347, Brier 0.175  ·  Browser model ROC-AUC 0.734, Brier 0.187",
        "image": "reports/adoption_calibration.png",
        "crop": "fit",
        "narration": (
            "Model B uses five-fold Group K-Fold by Rescuer ID, with an automated check that no rescuer appears "
            "in both training and validation. The full research model beats Logistic Regression on ROC-AUC, PR-AUC, "
            "Brier score, and ordinal QWK. The smaller browser model keeps a similar ROC-AUC of zero point seven three, "
            "with a slightly weaker Brier score, which we report as a trade-off."
        ),
    },
    {
        "id": "07_cost_closing",
        "title": "Running cost: about $1 a month per 1,000 users",
        "subtitle": "Projected $95 to $683 gross per month  ·  10,000 Monte Carlo runs  ·  MIT code, CC BY 4.0 docs",
        "image": "reports/fundraising_simulation.png",
        "crop": "fit",
        "narration": (
            "Because ML inference runs inside the user's browser and hosting stays within Cloudflare's free tier, "
            "fixed operating cost is roughly one dollar per month for one thousand monthly active users, "
            "compared to ninety-five to six hundred eighty-three dollars in simulated monthly fundraising "
            "across low, base, and high scenarios. "
            "We openly document limitations including historical dataset drift and synthetic fraud benchmarks. "
            "Thank you for watching PawFund."
        ),
    },
]


def synthesize_wav(text: str, wav_path: Path) -> float:
    safe_text = text.replace("'", "''")
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "try { $s.SelectVoice('Microsoft Zira Desktop') } catch {}; "
        "$s.Rate = 2; "
        f"$s.SetOutputToWaveFile('{wav_path}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose();"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        check=True,
        capture_output=True,
        text=True,
    )
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def render_slide(scene: dict[str, str], out_png: Path) -> None:
    canvas = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)

    # Top header banner
    header_h = 92
    draw.rectangle([0, 0, W, header_h], fill=(15, 118, 110))
    try:
        font_title = ImageFont.truetype("arialbd.ttf", 26)
        font_sub = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    draw.text((28, 16), scene["title"], fill=(255, 255, 255), font=font_title)
    draw.text((28, 54), scene["subtitle"], fill=(204, 251, 241), font=font_sub)

    src = Image.open(REPO_ROOT / scene["image"]).convert("RGB")
    box_w, box_h = W - 40, H - header_h - 32

    if scene["crop"] == "top":
        # Show the top viewport slice cleanly at 1280 width
        scale = box_w / src.width
        resized = src.resize((box_w, int(src.height * scale)), Image.Resampling.LANCZOS)
        cropped = resized.crop((0, 0, box_w, min(box_h, resized.height)))
        paste_x = 20
        paste_y = header_h + 16
        canvas.paste(cropped, (paste_x, paste_y))
    else:
        src.thumbnail((box_w, box_h), Image.Resampling.LANCZOS)
        paste_x = (W - src.width) // 2
        paste_y = header_h + 16 + (box_h - src.height) // 2
        canvas.paste(src, (paste_x, paste_y))

    canvas.save(out_png)


def main() -> None:
    if not FFMPEG.exists():
        raise FileNotFoundError(f"FFmpeg not found at {FFMPEG}")

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    total_sec = 0.0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        seg_paths: list[Path] = []

        for scene in SCENES:
            wav_path = tmp_dir / f"{scene['id']}.wav"
            png_path = tmp_dir / f"{scene['id']}.png"
            seg_mp4 = tmp_dir / f"{scene['id']}.mp4"

            dur = synthesize_wav(scene["narration"], wav_path)
            seg_dur = dur + 0.6
            total_sec += seg_dur
            render_slide(scene, png_path)

            subprocess.run(
                [
                    str(FFMPEG),
                    "-y",
                    "-loop",
                    "1",
                    "-i",
                    str(png_path),
                    "-i",
                    str(wav_path),
                    "-t",
                    f"{seg_dur:.2f}",
                    "-vf",
                    "fps=25,format=yuv420p",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "23",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-shortest",
                    str(seg_mp4),
                ],
                check=True,
                capture_output=True,
            )
            seg_paths.append(seg_mp4)
            print(f"Rendered {scene['id']}: {seg_dur:.1f}s")

        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in seg_paths) + "\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                str(FFMPEG),
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(OUT_MP4),
            ],
            check=True,
            capture_output=True,
        )

    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"Built {OUT_MP4} | duration={total_sec:.1f}s ({total_sec/60:.2f} min) | size={size_mb:.2f} MB")
    assert total_sec <= 180.0, f"Video exceeds Kaggle 3-minute limit: {total_sec:.1f}s"


if __name__ == "__main__":
    main()
