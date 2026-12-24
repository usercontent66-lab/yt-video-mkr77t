#!/usr/bin/env python3
"""Generate comparable short wildlife-documentary voice auditions."""
from __future__ import annotations
import argparse
import asyncio
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "voice-lab"
AUDIO_DIR = LAB / "audio"
SCRIPT_PATH = LAB / "script.txt"
MANIFEST_PATH = LAB / "manifest.json"

EDGE_VOICES = [
    {"id":"edge_us_guy","voice":"en-US-GuyNeural","label":"US English · Guy","accent":"American English","gender":"Male"},
    {"id":"edge_us_aria","voice":"en-US-AriaNeural","label":"US English · Aria","accent":"American English","gender":"Female"},
    {"id":"edge_us_christopher","voice":"en-US-ChristopherNeural","label":"US English · Christopher","accent":"American English","gender":"Male"},
    {"id":"edge_us_jenny","voice":"en-US-JennyNeural","label":"US English · Jenny","accent":"American English","gender":"Female"},
    {"id":"edge_uk_ryan","voice":"en-GB-RyanNeural","label":"UK English · Ryan","accent":"British English","gender":"Male"},
    {"id":"edge_uk_sonia","voice":"en-GB-SoniaNeural","label":"UK English · Sonia","accent":"British English","gender":"Female"},
    {"id":"edge_in_prabhat","voice":"en-IN-PrabhatNeural","label":"Indian English · Prabhat","accent":"Indian English","gender":"Male"},
    {"id":"edge_in_neerja","voice":"en-IN-NeerjaNeural","label":"Indian English · Neerja","accent":"Indian English","gender":"Female"},
]
KOKORO_VOICES = [
    {"id":"kokoro_af_heart","voice":"af_heart","label":"Kokoro · Heart","accent":"American English","gender":"Female","lang":"en-us"},
    {"id":"kokoro_af_bella","voice":"af_bella","label":"Kokoro · Bella","accent":"American English","gender":"Female","lang":"en-us"},
    {"id":"kokoro_af_nicole","voice":"af_nicole","label":"Kokoro · Nicole","accent":"American English","gender":"Female","lang":"en-us"},
    {"id":"kokoro_am_michael","voice":"am_michael","label":"Kokoro · Michael","accent":"American English","gender":"Male","lang":"en-us"},
    {"id":"kokoro_am_fenrir","voice":"am_fenrir","label":"Kokoro · Fenrir","accent":"American English","gender":"Male","lang":"en-us"},
    {"id":"kokoro_bm_george","voice":"bm_george","label":"Kokoro · George","accent":"British English","gender":"Male","lang":"en-gb"},
    {"id":"kokoro_bf_emma","voice":"bf_emma","label":"Kokoro · Emma","accent":"British English","gender":"Female","lang":"en-gb"},
]
MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.int8.onnx"
VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin"

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def read_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.exists():
        try:
            value = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(value, dict) and isinstance(value.get("items"), list):
                return value
        except (OSError, json.JSONDecodeError):
            pass
    return {"version":1,"items":[]}

def audio_duration(path: Path) -> float | None:
    try:
        if path.suffix.lower() == ".wav":
            import soundfile as sf
            info = sf.info(str(path))
            return round(info.frames / info.samplerate, 2)
        from mutagen.mp3 import MP3
        return round(MP3(path).info.length, 2)
    except Exception:
        return None

def ready_record(meta: dict[str, Any], path: Path, engine: str, started: float) -> dict[str, Any]:
    return {
        "id":meta["id"],"label":meta["label"],"engine":engine,"voice":meta["voice"],
        "accent":meta["accent"],"gender":meta["gender"],"file":path.relative_to(ROOT).as_posix(),
        "format":path.suffix.lstrip(".").upper(),"duration_seconds":audio_duration(path),
        "status":"ready","error":None,"generated_at":now_iso(),
        "generation_seconds":round(time.monotonic()-started,2),
    }

def failed_record(meta: dict[str, Any], engine: str, exc: Exception) -> dict[str, Any]:
    return {
        "id":meta["id"],"label":meta["label"],"engine":engine,"voice":meta["voice"],
        "accent":meta["accent"],"gender":meta["gender"],"file":None,"format":None,
        "duration_seconds":None,"status":"error",
        "error":(type(exc).__name__+": "+str(exc))[:500],"generated_at":now_iso(),
    }

async def generate_edge(text: str, items: dict[str, dict[str, Any]]) -> None:
    import edge_tts
    try:
        available = await edge_tts.list_voices()
        available_names = {v.get("ShortName") or v.get("Name") for v in available if isinstance(v,dict)}
    except Exception as exc:
        print("Could not refresh Edge voice list; trying configured voices:", exc)
        available_names = set()
    for meta in EDGE_VOICES:
        started = time.monotonic()
        output = AUDIO_DIR / (meta["id"]+".mp3")
        try:
            if available_names and meta["voice"] not in available_names:
                raise RuntimeError("Voice is not present in the current Edge voice list.")
            print("Edge TTS:",meta["voice"])
            await edge_tts.Communicate(
                text,meta["voice"],rate="+0%",volume="+0%",pitch="+0Hz"
            ).save(str(output))
            if not output.exists() or output.stat().st_size < 1000:
                raise RuntimeError("TTS returned an empty or unusually small audio file.")
            items[meta["id"]] = ready_record(meta,output,"Edge TTS",started)
        except Exception as exc:
            print("FAILED",meta["voice"],exc)
            items[meta["id"]] = failed_record(meta,"Edge TTS",exc)

def download_file(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 1_000_000:
        return
    destination.parent.mkdir(parents=True,exist_ok=True)
    request = urllib.request.Request(url,headers={"User-Agent":"voice-audition-lab/1.0"})
    with urllib.request.urlopen(request,timeout=120) as response, destination.open("wb") as output:
        while True:
            chunk = response.read(1024*1024)
            if not chunk:
                break
            output.write(chunk)
    if destination.stat().st_size < 1_000_000:
        raise RuntimeError("Download was incomplete: "+destination.name)

def generate_kokoro(text: str, items: dict[str, dict[str, Any]]) -> None:
    import numpy as np
    import soundfile as sf
    from kokoro_onnx import Kokoro
    model_path = LAB/"models"/"kokoro-v1.0.int8.onnx"
    voices_path = LAB/"models"/"voices-v1.0.bin"
    print("Downloading the Kokoro INT8 model and voice pack when not cached...")
    download_file(MODEL_URL,model_path)
    download_file(VOICES_URL,voices_path)
    tts = Kokoro(str(model_path),str(voices_path))
    try:
        available = set(tts.get_voices())
        for meta in KOKORO_VOICES:
            started = time.monotonic()
            output = AUDIO_DIR/(meta["id"]+".wav")
            try:
                if meta["voice"] not in available:
                    raise RuntimeError("Voice not included in the downloaded Kokoro voice pack.")
                print("Kokoro:",meta["voice"])
                samples,sample_rate = tts.create(text,voice=meta["voice"],speed=1.0,lang=meta["lang"])
                audio = np.asarray(samples,dtype=np.float32)
                if audio.size == 0:
                    raise RuntimeError("Kokoro returned empty audio.")
                sf.write(str(output),audio,sample_rate,subtype="PCM_16")
                if output.stat().st_size < 1000:
                    raise RuntimeError("Generated audio file is unexpectedly small.")
                items[meta["id"]] = ready_record(meta,output,"Kokoro-ONNX",started)
            except Exception as exc:
                print("FAILED",meta["voice"],exc)
                items[meta["id"]] = failed_record(meta,"Kokoro-ONNX",exc)
    finally:
        close = getattr(getattr(tts,"voices",None),"close",None)
        if callable(close):
            close()

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine",choices=("all","edge","kokoro"),default="all")
    args = parser.parse_args()
    if not SCRIPT_PATH.exists():
        raise SystemExit("Missing narration script: "+str(SCRIPT_PATH))
    text = SCRIPT_PATH.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("The narration script is empty.")
    AUDIO_DIR.mkdir(parents=True,exist_ok=True)
    existing = read_manifest()
    items = {v["id"]:v for v in existing.get("items",[]) if isinstance(v,dict) and v.get("id")}
    print("Audition script:",len(text.split()),"words; engine:",args.engine)
    if args.engine in ("all","edge"):
        try:
            asyncio.run(generate_edge(text,items))
        except Exception as exc:
            print("Edge TTS setup failed:",exc)
            for meta in EDGE_VOICES:
                if meta["id"] not in items or items[meta["id"]].get("status") != "ready":
                    items[meta["id"]] = failed_record(meta,"Edge TTS",exc)
    if args.engine in ("all","kokoro"):
        try:
            generate_kokoro(text,items)
        except Exception as exc:
            print("Kokoro setup failed:",exc)
            for meta in KOKORO_VOICES:
                if meta["id"] not in items or items[meta["id"]].get("status") != "ready":
                    items[meta["id"]] = failed_record(meta,"Kokoro-ONNX",exc)
    order = [v["id"] for v in EDGE_VOICES+KOKORO_VOICES]
    ordered = [items[key] for key in order if key in items]
    ordered.extend(v for key,v in items.items() if key not in order)
    manifest = {
        "version":1,"generated_at":now_iso(),"script_file":"voice-lab/script.txt",
        "script_word_count":len(text.split()),"items":ordered,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    ready = sum(1 for v in ordered if v.get("status")=="ready")
    failed = sum(1 for v in ordered if v.get("status")=="error")
    print("Finished:",ready,"ready,",failed,"failed.")
    return 0 if ready else 1

if __name__ == "__main__":
    sys.exit(main())
