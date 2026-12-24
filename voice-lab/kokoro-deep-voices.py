#!/usr/bin/env python3
"""Generate natural-timbre Kokoro male auditions for the philosophical script."""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "voice-lab"
SCRIPT = LAB / "script.txt"
AUDIO_DIR = LAB / "audio"
MODEL_DIR = LAB / "models"
MANIFEST = LAB / "manifest.json"

MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.int8.onnx"
VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin"

# These voice IDs were already confirmed present in this repository's Kokoro run.
# Keep the model's native timbre: no synthetic pitch shifting.
VOICE_CHOICES = [
    {
        "id": "deep_kokoro_am_michael",
        "voice": "am_michael",
        "label": "Natural deep · Michael",
        "accent": "American English",
        "gender": "Male",
        "lang": "en-us",
        "character": "Warm, steady American male voice",
    },
    {
        "id": "deep_kokoro_am_fenrir",
        "voice": "am_fenrir",
        "label": "Natural deep · Fenrir",
        "accent": "American English",
        "gender": "Male",
        "lang": "en-us",
        "character": "Lower, weightier American male voice",
    },
    {
        "id": "deep_kokoro_bm_george",
        "voice": "bm_george",
        "label": "Natural deep · George",
        "accent": "British English",
        "gender": "Male",
        "lang": "en-gb",
        "character": "Measured British male voice",
    },
]

SPEED = 0.96
PARAGRAPH_PAUSE_SECONDS = 0.72


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def download(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 1_000_000:
        print(f"Using cached {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "philosophical-voice-audition/1.0"},
    )
    with urllib.request.urlopen(request, timeout=150) as response, path.open("wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
    if path.stat().st_size < 1_000_000:
        raise RuntimeError(f"Incomplete model download: {path.name}")


def load_manifest() -> dict[str, Any]:
    if MANIFEST.exists():
        try:
            value = json.loads(MANIFEST.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                return value
        except (OSError, json.JSONDecodeError):
            pass
    return {"version": 1, "items": []}


def generate_one(tts: Kokoro, paragraphs: list[str], meta: dict[str, str]) -> dict[str, Any]:
    started = time.monotonic()
    chunks: list[np.ndarray] = []
    sample_rate: int | None = None

    for index, paragraph in enumerate(paragraphs):
        audio, current_rate = tts.create(
            paragraph,
            voice=meta["voice"],
            speed=SPEED,
            lang=meta["lang"],
        )
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            raise RuntimeError(f"{meta['voice']} returned empty audio.")
        if sample_rate is not None and sample_rate != current_rate:
            raise RuntimeError("Sample rate changed between narration paragraphs.")
        sample_rate = int(current_rate)
        chunks.append(samples)
        if index < len(paragraphs) - 1:
            pause = np.zeros(int(sample_rate * PARAGRAPH_PAUSE_SECONDS), dtype=np.float32)
            chunks.append(pause)

    if sample_rate is None or not chunks:
        raise RuntimeError(f"No audio was generated for {meta['voice']}.")

    combined = np.concatenate(chunks)
    output = AUDIO_DIR / (meta["id"] + ".wav")
    sf.write(str(output), combined, sample_rate, subtype="PCM_16")
    if not output.exists() or output.stat().st_size < 1000:
        raise RuntimeError(f"Output file is unexpectedly small: {output.name}")

    duration = round(len(combined) / sample_rate, 2)
    record = {
        "id": meta["id"],
        "label": meta["label"],
        "engine": "Kokoro-ONNX",
        "voice": meta["voice"],
        "accent": meta["accent"],
        "gender": meta["gender"],
        "file": output.relative_to(ROOT).as_posix(),
        "format": "WAV",
        "duration_seconds": duration,
        "generation_seconds": round(time.monotonic() - started, 2),
        "status": "ready",
        "error": None,
        "generated_at": utc_now(),
        "delivery": f"Native voice timbre · speed {SPEED:.2f} · {PARAGRAPH_PAUSE_SECONDS:.2f}s paragraph pauses · no pitch shift",
        "character": meta["character"],
    }
    print(f"READY {meta['voice']}: {duration:.2f}s ({output.stat().st_size} bytes)")
    return record


def main() -> None:
    text = SCRIPT.read_text(encoding="utf-8").strip()
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    if not paragraphs:
        raise SystemExit("The philosophical audition script is empty.")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "kokoro-v1.0.int8.onnx"
    voices_path = MODEL_DIR / "voices-v1.0.bin"

    print(f"Script: {len(text.split())} words across {len(paragraphs)} paragraphs")
    print("Downloading or reusing Kokoro model and voice pack...")
    download(MODEL_URL, model_path)
    download(VOICES_URL, voices_path)

    tts = Kokoro(str(model_path), str(voices_path))
    available = set(tts.get_voices())
    records: list[dict[str, Any]] = []
    for meta in VOICE_CHOICES:
        if meta["voice"] not in available:
            records.append({
                "id": meta["id"], "label": meta["label"], "engine": "Kokoro-ONNX",
                "voice": meta["voice"], "accent": meta["accent"], "gender": meta["gender"],
                "file": None, "format": None, "duration_seconds": None,
                "status": "error", "error": "Voice not found in downloaded Kokoro voice pack.",
                "generated_at": utc_now(),
            })
            print(f"FAILED {meta['voice']}: voice not found in pack")
            continue
        try:
            records.append(generate_one(tts, paragraphs, meta))
        except Exception as exc:
            records.append({
                "id": meta["id"], "label": meta["label"], "engine": "Kokoro-ONNX",
                "voice": meta["voice"], "accent": meta["accent"], "gender": meta["gender"],
                "file": None, "format": None, "duration_seconds": None,
                "status": "error", "error": f"{type(exc).__name__}: {exc}"[:500],
                "generated_at": utc_now(),
            })
            print(f"FAILED {meta['voice']}: {exc}")

    previous = load_manifest()
    baseline = []
    for item in previous.get("items", []):
        if isinstance(item, dict) and item.get("id") == "deep_edge_christopher":
            item = dict(item)
            item["label"] = "Pitch-shifted baseline · Christopher"
            baseline.append(item)

    manifest = {
        "version": 1,
        "generated_at": utc_now(),
        "script_file": "voice-lab/script.txt",
        "script_word_count": len(text.split()),
        "items": baseline + records,
    }
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    ready = sum(1 for item in records if item["status"] == "ready")
    failed = len(records) - ready
    print(f"Finished: {ready} Kokoro voices ready, {failed} failed.")
    if ready == 0:
        raise SystemExit("All Kokoro voice auditions failed.")


if __name__ == "__main__":
    main()
