#!/usr/bin/env python3
"""Create one carefully paced, lower-pitched philosophical voice audition."""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import edge_tts
from mutagen.mp3 import MP3

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "voice-lab" / "script.txt"
MANIFEST = ROOT / "voice-lab" / "manifest.json"
OUTPUT = ROOT / "voice-lab" / "audio" / "deep_edge_christopher.mp3"

VOICE = "en-US-ChristopherNeural"
RATE = "-7%"
PITCH = "-8Hz"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


async def main() -> None:
    text = SCRIPT.read_text(encoding="utf-8").strip()
    if not text:
        raise RuntimeError("The philosophical audition script is empty.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    print(f"Generating one deep audition: {VOICE}")
    print(f"Delivery settings: rate={RATE}, pitch={PITCH}, volume=+0%")
    await edge_tts.Communicate(
        text,
        VOICE,
        rate=RATE,
        pitch=PITCH,
        volume="+0%",
    ).save(str(OUTPUT))

    if not OUTPUT.exists() or OUTPUT.stat().st_size < 1000:
        raise RuntimeError("TTS returned an empty or unusually small MP3.")

    duration = round(MP3(str(OUTPUT)).info.length, 2)
    manifest_data = {"version": 1, "items": []}
    if MANIFEST.exists():
        try:
            manifest_data = json.loads(MANIFEST.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

    items = manifest_data.get("items", [])
    if not isinstance(items, list):
        items = []
    items = [item for item in items if item.get("id") != "deep_edge_christopher"]

    items.append({
        "id": "deep_edge_christopher",
        "label": "Deep audition · Christopher",
        "engine": "Edge TTS",
        "voice": f"{VOICE} · rate {RATE} · pitch {PITCH}",
        "accent": "American English",
        "gender": "Male",
        "file": "voice-lab/audio/deep_edge_christopher.mp3",
        "format": "MP3",
        "duration_seconds": duration,
        "generation_seconds": round(time.monotonic() - started, 2),
        "status": "ready",
        "error": None,
        "generated_at": utc_now(),
    })

    manifest_data.update({
        "version": 1,
        "generated_at": utc_now(),
        "script_file": "voice-lab/script.txt",
        "script_word_count": len(text.split()),
        "items": items,
    })
    MANIFEST.write_text(
        json.dumps(manifest_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Created {OUTPUT.name}: {duration:.2f} seconds, {OUTPUT.stat().st_size} bytes.")


if __name__ == "__main__":
    asyncio.run(main())
