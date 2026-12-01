"""Generate compact real neural MP3 audition clips for GitHub Pages (`jarvis/web/static/voice_samples/`).

Bundles 20 flagship Indian voices (Prabhat, Madhur, Pratham, Rohan, Kokoro Omega/Psi/Arjun/Kabir/Dev/Meera/Alpha/Beta,
Salman, Manohar, Microsoft Ravi, Google Indian English, Google Punjabi, Swara, Neerja Expressive, Priyamvada)
so users on GitHub Pages can audition every real Indian voice directly in any browser with avatar lip-sync.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import imageio_ffmpeg

from jarvis.config import JarvisConfig
from jarvis.voice.tts import TTSEngine

OUT_DIR = ROOT / "jarvis" / "web" / "static" / "voice_samples"

FLAGSHIP_STATIC_IDS: list[str] = [
    "en-IN-PrabhatNeural",
    "hi-IN-MadhurNeural",
    "piper:hi_IN-pratham-medium",
    "piper:hi_IN-rohan-medium",
    "kokoro:hm_omega",
    "kokoro:hm_psi",
    "kokoro:in_arjun",
    "kokoro:in_kabir",
    "kokoro:in_dev",
    "ur-IN-SalmanNeural",
    "mr-IN-ManoharNeural",
    "win:Ravi",
    "gtts:en-IN",
    "gtts:pa",
    "hi-IN-SwaraNeural",
    "en-IN-NeerjaExpressiveNeural",
    "piper:hi_IN-priyamvada-medium",
    "kokoro:hf_alpha",
    "kokoro:hf_beta",
    "kokoro:in_meera",
]


def _slug(vid: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", vid).strip("_").lower()


def _to_compact_mp3(raw_bytes: bytes, mime: str, dst_mp3: Path) -> None:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ext = ".wav" if "wav" in mime else ".mp3"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
        tf.write(raw_bytes)
        src_path = Path(tf.name)
    try:
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(src_path),
                "-ac",
                "1",
                "-ar",
                "22050",
                "-b:a",
                "48k",
                str(dst_mp3),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
    finally:
        src_path.unlink(missing_ok=True)


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = JarvisConfig()
    tts = TTSEngine(cfg)
    all_voices = await tts.list_all_voices()
    by_id = {v["id"]: v for v in all_voices}

    catalog: list[dict] = []
    total_kb = 0.0
    for vid in FLAGSHIP_STATIC_IDS:
        meta = by_id.get(vid)
        if not meta:
            print(f"SKIP (not available): {vid}")
            continue
        res = await tts.preview_voice(vid)
        b64 = res.get("audio_base64")
        if not b64:
            print(f"FAIL (no audio): {vid}")
            continue
        raw = base64.b64decode(b64)
        fname = f"{_slug(vid)}.mp3"
        dst = OUT_DIR / fname
        _to_compact_mp3(raw, str(res.get("mime") or "audio/mpeg"), dst)
        kb = dst.stat().st_size / 1024.0
        total_kb += kb
        print(f"OK: {vid:32s} -> {fname:36s} ({kb:.1f} KB)")
        entry = {k: v for k, v in meta.items() if not k.startswith("_")}
        entry["sample_url"] = f"./voice_samples/{fname}"
        catalog.append(entry)

    (OUT_DIR / "catalog.json").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Generated {len(catalog)} voice samples ({total_kb:.1f} KB total) in {OUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
