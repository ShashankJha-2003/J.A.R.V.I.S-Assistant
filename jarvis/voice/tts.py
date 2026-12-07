"""Multi-Engine Text-to-Speech (TTS) with Neural Edge-TTS, Offline pyttsx3, and Barge-In Interrupt.

- Edge-TTS (`en-GB-RyanNeural`): Lifelike neural voice played natively via Windows WinMM MCI
  (no external ffmpeg/pygame required, instant stop/interrupt support).
- pyttsx3 (Windows SAPI5): 100% offline fallback on a dedicated COM-safe worker thread.
"""

from __future__ import annotations

import asyncio
import base64
import ctypes
import inspect
import io
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from jarvis.ai.supervisor import detect_language_style
from jarvis.config import JarvisConfig
from jarvis.voice.voice_cloner import NeuralVoiceCloner, get_emotion_voice_profile

logger = logging.getLogger(__name__)

try:
    import edge_tts  # type: ignore
except ImportError:
    edge_tts = None

try:
    from piper import PiperVoice, SynthesisConfig  # type: ignore
    from piper.download_voices import download_voice as piper_download_voice  # type: ignore
except ImportError:
    PiperVoice = None
    SynthesisConfig = None
    piper_download_voice = None

try:
    from kokoro_onnx import Kokoro  # type: ignore
except ImportError:
    Kokoro = None

try:
    import pyttsx3  # type: ignore
except ImportError:
    pyttsx3 = None


def master_voice_wav_bytes(wav_bytes: bytes) -> bytes:
    """Apply studio broadcast vocal mastering to mono 16-bit PCM WAV bytes (pure NumPy):
    - DC removal + 70 Hz smooth high-pass rumble cut
    - Warm chest resonance (+1.8 dB @ 210 Hz) + crisp speech presence (+2.2 dB @ 3.1 kHz) + gentle de-harshness above 7.8 kHz
    - Adaptive RMS loudness leveling + soft-knee analog limiter (ceiling -0.7 dBFS, zero harsh digital clipping)
    - 15 ms raised-cosine fade-in / 22 ms fade-out for zero clicks/pops
    """
    if not wav_bytes or wav_bytes[:4] != b"RIFF":
        return wav_bytes
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nf = wf.getnframes()
            raw = wf.readframes(nf)
        if ch != 1 or sw != 2 or nf < 64 or sr < 8000:
            return wav_bytes

        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        x = x - float(np.mean(x))

        # Trim excessive leading/trailing dead silence while preserving natural breath padding
        abs_x = np.abs(x)
        active = np.where(abs_x > 0.004)[0]
        if active.size > 128:
            pad_pre = int(sr * 0.03)
            pad_post = int(sr * 0.08)
            start = max(0, int(active[0]) - pad_pre)
            end = min(x.size, int(active[-1]) + pad_post)
            x = x[start:end]

        # Zero-phase FFT Broadcast Vocal EQ
        n_fft = 1 << (x.size - 1).bit_length()
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
        spec = np.fft.rfft(x, n=n_fft)

        # Smooth high-pass (cut below 70 Hz)
        hp = np.clip((freqs - 45.0) / 40.0, 0.0, 1.0)
        hp = 0.5 - 0.5 * np.cos(np.pi * hp)

        # Broadcast vocal EQ curve in dB: warm chest (+1.8dB @ 210Hz), clarity (+2.2dB @ 3.1kHz), gentle air/de-ess (-1.6dB > 7.8kHz)
        eq_db = (
            1.8 * np.exp(-0.5 * ((freqs - 210.0) / 95.0) ** 2)
            + 2.2 * np.exp(-0.5 * ((freqs - 3100.0) / 1150.0) ** 2)
            - 1.6 * np.clip((freqs - 7400.0) / 2200.0, 0.0, 1.0)
        )
        eq_gain = hp * (10.0 ** (eq_db / 20.0))
        y = np.fft.irfft(spec * eq_gain, n=n_fft)[: x.size].astype(np.float32)

        # Adaptive loudness targeting (-14.5 dBFS RMS) + soft-knee analog limiter (ceiling 0.92)
        rms = float(np.sqrt(np.mean(y * y) + 1e-12))
        if rms > 1e-4:
            target_rms = 0.195
            gain = min(2.4, max(0.55, target_rms / rms))
            y = y * gain
        y = np.tanh(y * 1.18) / np.tanh(1.18)
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 0.92:
            y = y * (0.92 / peak)

        # Raised-cosine fade-in (15 ms) & fade-out (22 ms)
        fi = min(int(sr * 0.015), y.size // 4)
        fo = min(int(sr * 0.022), y.size // 4)
        if fi > 2:
            y[:fi] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi, dtype=np.float32)))
        if fo > 2:
            y[-fo:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo, dtype=np.float32)))

        pcm16 = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
        out = io.BytesIO()
        with wave.open(out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm16.tobytes())
        return out.getvalue()
    except Exception:
        return wav_bytes


def _piper_synthesis_config(speed_mult: float) -> Any:
    """Create a studio-tuned Piper SynthesisConfig compatible across piper-tts versions."""
    if SynthesisConfig is None:
        return None
    params = inspect.signature(SynthesisConfig).parameters
    kwargs: dict[str, Any] = {}
    if "length_scale" in params:
        kwargs["length_scale"] = round(1.0 / speed_mult, 3)
    if "noise_scale" in params:
        kwargs["noise_scale"] = 0.58  # Cleaner, warmer timbre with less metallic buzz
    if "noise_w_scale" in params:
        kwargs["noise_w_scale"] = 0.72
    elif "noise_w" in params:
        kwargs["noise_w"] = 0.72
    return SynthesisConfig(**kwargs)


# Kokoro-82M Indian-English neural speaker-vector blends: key -> (voice_a, weight_a, voice_b, default_lang)
_KOKORO_BLENDS: dict[str, tuple[str, float, str, str]] = {
    "in_arjun": ("hm_omega", 0.55, "bm_george", "en-gb"),
    "in_kabir": ("hm_psi", 0.55, "am_michael", "en-us"),
    "in_dev": ("hm_omega", 0.50, "bm_daniel", "en-gb"),
    "in_meera": ("hf_alpha", 0.55, "bf_emma", "en-gb"),
}


FEATURED_NEURAL_VOICES: list[dict[str, Any]] = [
    # --- Top Indian Male & Female Voices (Pratham Default + Edge Neural + Kokoro 82M + Piper ONNX + Google India + Windows Offline) ---
    {"id": "piper:hi_IN-pratham-medium", "name": "Pratham (Piper)", "gender": "Male", "locale": "hi-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Piper Local", "style": "Default Voice — Warm local ONNX neural Indian Hindi & Hinglish male (100% offline)", "sample": "नमस्ते भाई! मैं प्रथम हूँ — बताइए आज क्या काम करना है?"},
    {"id": "en-IN-PrabhatNeural", "name": "Prabhat", "gender": "Male", "locale": "en-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Edge Neural", "style": "Flagship warm, clear Indian English studio male", "sample": "Hey there! I'm Prabhat — your Indian male voice for J.A.R.V.I.S. How does this sound?"},
    {"id": "hi-IN-MadhurNeural", "name": "Madhur", "gender": "Male", "locale": "hi-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Edge Neural", "style": "Natural conversational Hindi & Hinglish male", "sample": "नमस्ते भाई! सब बढ़िया चल रहा है — ये आवाज़ कैसी लग रही है?"},
    {"id": "piper:hi_IN-rohan-medium", "name": "Rohan (Piper)", "gender": "Male", "locale": "hi-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Piper Local", "style": "Crisp local ONNX neural Hindi & Hinglish male (100% offline)", "sample": "नमस्ते दोस्त! मैं रोहन हूँ — यह लोकल न्यूरल आवाज़ कैसी लग रही है?"},
    {"id": "kokoro:hm_omega", "name": "Omega (Kokoro Hindi)", "gender": "Male", "locale": "hi-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Kokoro 82M", "style": "Rich local 82M neural Hindi male (24kHz offline CPU)", "sample": "नमस्ते भाई! मैं कोकोरो ओमेगा हूँ — यह हिंदी न्यूरल आवाज़ कैसी लग रही है?"},
    {"id": "kokoro:hm_psi", "name": "Psi (Kokoro Hindi)", "gender": "Male", "locale": "hi-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Kokoro 82M", "style": "Smooth local 82M neural Hindi male (24kHz offline CPU)", "sample": "नमस्ते दोस्त! मैं साई हूँ — आज मैं आपकी क्या मदद कर सकता हूँ?"},
    {"id": "kokoro:in_arjun", "name": "Arjun Blend (Kokoro)", "gender": "Male", "locale": "en-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Kokoro 82M", "style": "Warm studio Indian-English blended neural male (Kokoro 82M offline)", "sample": "Hey there! I'm Arjun — testing this blended Indian English Kokoro voice."},
    {"id": "kokoro:in_kabir", "name": "Kabir Blend (Kokoro)", "gender": "Male", "locale": "en-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Kokoro 82M", "style": "Deep modern Indian-English blended neural male (Kokoro 82M offline)", "sample": "Hey! I'm Kabir — all systems are online and ready whenever you are."},
    {"id": "kokoro:in_dev", "name": "Dev Blend (Kokoro)", "gender": "Male", "locale": "en-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Kokoro 82M", "style": "Calm poised Indian-English blended neural male (Kokoro 82M offline)", "sample": "Good evening! Everything is running smoothly on my side today."},
    {"id": "ur-IN-SalmanNeural", "name": "Salman", "gender": "Male", "locale": "ur-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Edge Neural", "style": "Deep, smooth North Indian Hindustani male (speaks English & Urdu/Hindi)", "sample": "Hey brother! All systems are ready — how does this North Indian male voice sound?"},
    {"id": "win:Ravi", "name": "Microsoft Ravi", "gender": "Male", "locale": "en-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Windows Offline", "style": "Built-in Windows 11 Indian English male (100% offline, instant)", "sample": "Hey there! I'm Ravi — testing this offline Indian English male voice for J.A.R.V.I.S."},
    {"id": "gtts:en-IN", "name": "Google Indian English", "gender": "Female", "locale": "en-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Google India", "style": "Iconic Google Assistant Indian English voice", "sample": "Hey there! Everything is ready — how does this Google Indian English voice sound?"},
    {"id": "hi-IN-SwaraNeural", "name": "Swara", "gender": "Female", "locale": "hi-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Edge Neural", "style": "Expressive Hindi & Hinglish female", "sample": "नमस्ते! मैं जार्विस हूँ — बताइए, आज मैं आपकी क्या मदद कर सकती हूँ?"},
    {"id": "en-IN-NeerjaExpressiveNeural", "name": "Neerja Expressive", "gender": "Female", "locale": "en-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Edge Neural", "style": "Expressive, warm Indian English female", "sample": "Hey there! Everything is ready — how does this voice feel?"},
    {"id": "kokoro:hf_alpha", "name": "Alpha (Kokoro Hindi)", "gender": "Female", "locale": "hi-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Kokoro 82M", "style": "Natural local 82M neural Hindi female (24kHz offline CPU)", "sample": "नमस्ते! मैं अल्फा हूँ — यह हिंदी न्यूरल आवाज़ आपको कैसी लगी?"},
    {"id": "kokoro:hf_beta", "name": "Beta (Kokoro Hindi)", "gender": "Female", "locale": "hi-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Kokoro 82M", "style": "Clear local 82M neural Hindi female (24kHz offline CPU)", "sample": "नमस्ते! सब तैयार है — बताइए आज क्या करना है?"},
    {"id": "kokoro:in_meera", "name": "Meera Blend (Kokoro)", "gender": "Female", "locale": "en-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Kokoro 82M", "style": "Warm Indian-English blended neural female (Kokoro 82M offline)", "sample": "Hey there! I'm Meera — testing this warm Kokoro Indian English voice."},
    {"id": "piper:hi_IN-priyamvada-medium", "name": "Priyamvada (Piper)", "gender": "Female", "locale": "hi-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Piper Local", "style": "Natural local ONNX neural Hindi female (100% offline)", "sample": "नमस्ते! मैं प्रियम्वदा हूँ — आज मैं आपकी क्या मदद कर सकती हूँ?"},
    {"id": "win:Heera", "name": "Microsoft Heera", "gender": "Female", "locale": "en-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Windows Offline", "style": "Built-in Windows 11 Indian English female (100% offline, instant)", "sample": "Hey there! I'm Heera — testing this offline Indian English voice for J.A.R.V.I.S."},
    {"id": "mr-IN-ManoharNeural", "name": "Manohar", "gender": "Male", "locale": "mr-IN", "accent": "Indian", "flag": "🇮🇳", "featured": True, "engine": "Edge Neural", "style": "Warm Maharashtrian male (speaks Indian English & Marathi)", "sample": "Hey there! I'm Manohar — testing this warm Maharashtrian Indian voice."},
    # --- Top Global Voices (UK / US / AU / IE / CA) ---
    {"id": "en-GB-RyanNeural", "name": "Ryan", "gender": "Male", "locale": "en-GB", "accent": "British", "flag": "🇬🇧", "featured": True, "engine": "Edge Neural", "style": "Classic J.A.R.V.I.S. poised British male", "sample": "Good evening. All systems are online and ready whenever you are."},
    {"id": "en-GB-ThomasNeural", "name": "Thomas", "gender": "Male", "locale": "en-GB", "accent": "British", "flag": "🇬🇧", "featured": True, "engine": "Edge Neural", "style": "Crisp, refined British male", "sample": "Right away! Everything looks sharp and ready for your next command."},
    {"id": "en-GB-SoniaNeural", "name": "Sonia", "gender": "Female", "locale": "en-GB", "accent": "British", "flag": "🇬🇧", "featured": True, "engine": "Edge Neural", "style": "Articulate British female (F.R.I.D.A.Y. vibe)", "sample": "All systems nominal. Tell me what we are building today."},
    {"id": "en-US-AndrewMultilingualNeural", "name": "Andrew", "gender": "Male", "locale": "en-US", "accent": "American", "flag": "🇺🇸", "featured": True, "engine": "Edge Neural", "style": "Warm, confident, natural multilingual male", "sample": "Hey! Good to see you — how is your day going so far?"},
    {"id": "en-US-BrianMultilingualNeural", "name": "Brian", "gender": "Male", "locale": "en-US", "accent": "American", "flag": "🇺🇸", "featured": True, "engine": "Edge Neural", "style": "Approachable, casual, friendly multilingual male", "sample": "Hey there! Sounds like a busy day — want to unwind or build something cool?"},
    {"id": "en-US-ChristopherNeural", "name": "Christopher", "gender": "Male", "locale": "en-US", "accent": "American", "flag": "🇺🇸", "featured": True, "engine": "Edge Neural", "style": "Deep, grounded, authoritative studio male", "sample": "Standing by. Give me the word and I will handle it right away."},
    {"id": "en-US-GuyNeural", "name": "Guy", "gender": "Male", "locale": "en-US", "accent": "American", "flag": "🇺🇸", "featured": True, "engine": "Edge Neural", "style": "Upbeat, expressive American male", "sample": "Hey! Love the energy today — what are we working on?"},
    {"id": "en-US-SteffanNeural", "name": "Steffan", "gender": "Male", "locale": "en-US", "accent": "American", "flag": "🇺🇸", "featured": True, "engine": "Edge Neural", "style": "Smooth, modern analytical male", "sample": "Everything is running cleanly. Ask me anything whenever you're ready."},
    {"id": "en-US-AvaMultilingualNeural", "name": "Ava", "gender": "Female", "locale": "en-US", "accent": "American", "flag": "🇺🇸", "featured": True, "engine": "Edge Neural", "style": "Expressive, caring, ultra-natural multilingual female", "sample": "Hey there! Tell me how your day has been, or let's get started."},
    {"id": "en-US-EmmaMultilingualNeural", "name": "Emma", "gender": "Female", "locale": "en-US", "accent": "American", "flag": "🇺🇸", "featured": True, "engine": "Edge Neural", "style": "Cheerful, clear conversational multilingual female", "sample": "Hi! I'm all ears — what are we getting into today?"},
    {"id": "en-AU-WilliamMultilingualNeural", "name": "William", "gender": "Male", "locale": "en-AU", "accent": "Australian", "flag": "🇦🇺", "featured": True, "engine": "Edge Neural", "style": "Friendly, upbeat Australian male", "sample": "Hey mate! Good to see you — what's on the agenda today?"},
    {"id": "en-IE-ConnorNeural", "name": "Connor", "gender": "Male", "locale": "en-IE", "accent": "Irish", "flag": "🇮🇪", "featured": True, "engine": "Edge Neural", "style": "Warm, charming Irish male", "sample": "Hey there! Always glad to chat or lend a hand."},
    {"id": "en-CA-LiamNeural", "name": "Liam", "gender": "Male", "locale": "en-CA", "accent": "Canadian", "flag": "🇨🇦", "featured": True, "engine": "Edge Neural", "style": "Friendly, crisp Canadian male", "sample": "Hey! Everything's ready to go — what's on your mind?"},
]

EXTRA_INDIAN_VOICES: list[dict[str, Any]] = [
    # --- All Remaining Microsoft Edge Regional Indian Neural Voices (15 more -> 21 total Edge India) ---
    {"id": "en-IN-NeerjaNeural", "name": "Neerja", "gender": "Female", "locale": "en-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Crisp, clear Indian English studio female", "sample": "Hey there! I'm Neerja — how does this clean Indian English voice sound?"},
    {"id": "ur-IN-GulNeural", "name": "Gul", "gender": "Female", "locale": "ur-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Soft, poetic North Indian Hindustani female", "sample": "Hey there! I'm Gul — testing this smooth North Indian voice for J.A.R.V.I.S."},
    {"id": "mr-IN-AarohiNeural", "name": "Aarohi", "gender": "Female", "locale": "mr-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Clear Maharashtrian Indian female (English & Marathi)", "sample": "Hey there! I'm Aarohi — how does this Indian voice feel to you?"},
    {"id": "gu-IN-NiranjanNeural", "name": "Niranjan", "gender": "Male", "locale": "gu-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Calm Gujarati Indian male (English & Gujarati)", "sample": "Hey brother! I'm Niranjan — testing this calm Indian male voice."},
    {"id": "gu-IN-DhwaniNeural", "name": "Dhwani", "gender": "Female", "locale": "gu-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Bright Gujarati Indian female (English & Gujarati)", "sample": "Hey there! I'm Dhwani — testing this bright Indian voice for you."},
    {"id": "bn-IN-BashkarNeural", "name": "Bashkar", "gender": "Male", "locale": "bn-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Rich Bengali Indian male (English & Bengali)", "sample": "Hey there! I'm Bashkar — testing this warm Bengali Indian male voice."},
    {"id": "bn-IN-TanishaaNeural", "name": "Tanishaa", "gender": "Female", "locale": "bn-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Melodic Bengali Indian female (English & Bengali)", "sample": "Hey there! I'm Tanishaa — how does this Indian voice sound?"},
    {"id": "ta-IN-ValluvarNeural", "name": "Valluvar", "gender": "Male", "locale": "ta-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Grounded South Indian Tamil male (English & Tamil)", "sample": "Hey there! I'm Valluvar — testing this grounded South Indian male voice."},
    {"id": "ta-IN-PallaviNeural", "name": "Pallavi", "gender": "Female", "locale": "ta-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Articulate South Indian Tamil female (English & Tamil)", "sample": "Hey there! I'm Pallavi — how does this South Indian voice sound?"},
    {"id": "te-IN-MohanNeural", "name": "Mohan", "gender": "Male", "locale": "te-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Clear South Indian Telugu male (English & Telugu)", "sample": "Hey there! I'm Mohan — testing this clear South Indian male voice."},
    {"id": "te-IN-ShrutiNeural", "name": "Shruti", "gender": "Female", "locale": "te-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Warm South Indian Telugu female (English & Telugu)", "sample": "Hey there! I'm Shruti — testing this warm Indian voice for J.A.R.V.I.S."},
    {"id": "kn-IN-GaganNeural", "name": "Gagan", "gender": "Male", "locale": "kn-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Crisp South Indian Kannada male (English & Kannada)", "sample": "Hey there! I'm Gagan — testing this crisp South Indian male voice."},
    {"id": "kn-IN-SapnaNeural", "name": "Sapna", "gender": "Female", "locale": "kn-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Friendly South Indian Kannada female (English & Kannada)", "sample": "Hey there! I'm Sapna — how does this Indian voice sound to you?"},
    {"id": "ml-IN-MidhunNeural", "name": "Midhun", "gender": "Male", "locale": "ml-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Smooth South Indian Malayalam male (English & Malayalam)", "sample": "Hey there! I'm Midhun — testing this smooth South Indian male voice."},
    {"id": "ml-IN-SobhanaNeural", "name": "Sobhana", "gender": "Female", "locale": "ml-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Edge Neural", "style": "Expressive South Indian Malayalam female (English & Malayalam)", "sample": "Hey there! I'm Sobhana — how does this Indian voice sound?"},
    # --- Piper Local Offline ONNX Neural Regional Indian Voices (11 more -> 14 total Piper India) ---
    {"id": "piper:ml_IN-arjun-medium", "name": "Arjun (Piper)", "gender": "Male", "locale": "ml-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Piper Local", "style": "Local ONNX neural South Indian male (Malayalam / Indian accent)", "sample": "നമസ്കാരം! ഞാൻ അർജുൻ ആണ് — ഈ ശബ്ദം എങ്ങനെയുണ്ട്?"},
    {"id": "piper:ml_IN-meera-medium", "name": "Meera (Piper)", "gender": "Female", "locale": "ml-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Piper Local", "style": "Local ONNX neural South Indian female (Malayalam)", "sample": "നമസ്കാരം! ഞാൻ മീര ആണ് — ഇന്ന് എന്ത് സഹായം വേണം?"},
    {"id": "piper:te_IN-venkatesh-medium", "name": "Venkatesh (Piper)", "gender": "Male", "locale": "te-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Piper Local", "style": "Local ONNX neural South Indian male (Telugu)", "sample": "నమస్కారం! నేను వెంకటేష్ — ఈ వాయిస్ ఎలా ఉంది?"},
    {"id": "piper:te_IN-maya-medium", "name": "Maya (Piper)", "gender": "Female", "locale": "te-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Piper Local", "style": "Local ONNX neural South Indian female (Telugu)", "sample": "నమస్కారం! నేను మాయ — మీకు ఏ విధంగా సహాయం చేయగలను?"},
    {"id": "piper:te_IN-padmavathi-medium", "name": "Padmavathi (Piper)", "gender": "Female", "locale": "te-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Piper Local", "style": "Local ONNX neural South Indian female (Telugu)", "sample": "నమస్కారం! నేను పద్మావతి — ఈ వాయిస్ ఎలా అనిపిస్తుంది?"},
    {"id": "piper:mr_IN-google-medium", "name": "Marathi (Piper)", "gender": "Female", "locale": "mr-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Piper Local", "style": "Local ONNX neural Marathi Indian voice (100% offline)", "sample": "नमस्कार! कसं चाललंय? हा मराठी न्यूरल आवाज कसा वाटतोय?"},
    {"id": "piper:gu_IN-google-medium", "name": "Gujarati (Piper)", "gender": "Female", "locale": "gu-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Piper Local", "style": "Local ONNX neural Gujarati Indian voice (100% offline)", "sample": "નમસ્તે! કેમ છો? આ ગુજરાતી ન્યूरલ અવાજ કેવો લાગે છે?"},
    {"id": "piper:kn_IN-google-medium", "name": "Kannada (Piper)", "gender": "Female", "locale": "kn-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Piper Local", "style": "Local ONNX neural Kannada Indian voice (100% offline)", "sample": "ನಮಸ್ಕಾರ! ಹೇಗಿದ್ದೀರಾ? ಈ ಕನ್ನಡ ಧ್ವನಿ ಹೇಗೆ ಅನಿಸುತ್ತಿದೆ?"},
    {"id": "piper:ta_IN-google-medium", "name": "Tamil (Piper)", "gender": "Female", "locale": "ta-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Piper Local", "style": "Local ONNX neural Tamil Indian voice (100% offline)", "sample": "வணக்கம்! எப்படி இருக்கீங்க? இந்த தமிழ் குரல் எப்படி இருக்கு?"},
    {"id": "piper:bn_BD-google-medium", "name": "Bengali (Piper)", "gender": "Female", "locale": "bn-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Piper Local", "style": "Local ONNX neural Bengali voice (100% offline)", "sample": "নমস্কার! কেমন আছেন? এই বাংলা কণ্ঠস্বর কেমন লাগছে?"},
    {"id": "piper:ne_NP-chitwan-medium", "name": "Chitwan (Piper)", "gender": "Male", "locale": "ne-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Piper Local", "style": "Local ONNX neural Devanagari male voice (Nepali / Himalayan India)", "sample": "नमस्ते! सब ठीक छ? यो आवाज कस्तो लाग्यो?"},
    # --- Google India TTS Voices (9 more -> 10 total Google India, incl. Punjabi!) ---
    {"id": "gtts:hi", "name": "Google Hindi", "gender": "Female", "locale": "hi-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Google India", "style": "Classic Google Hindi & Hinglish voice", "sample": "नमस्ते भाई! यह गूगल की हिंदी आवाज़ कैसी लग रही है?"},
    {"id": "gtts:pa", "name": "Google Punjabi", "gender": "Female", "locale": "pa-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Google India", "style": "Authentic Google Punjabi voice (India)", "sample": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ! ਕੀ ਹਾਲ ਚਾਲ ਨੇ? ਇਹ ਪੰਜਾਬੀ ਆਵਾਜ਼ ਕਿਵੇਂ ਲੱਗ ਰਹੀ ਹੈ?"},
    {"id": "gtts:mr", "name": "Google Marathi", "gender": "Female", "locale": "mr-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Google India", "style": "Google Marathi voice (India)", "sample": "नमस्कार! कसं चाललंय? हा मराठी आवाज कसा वाटतोय?"},
    {"id": "gtts:bn", "name": "Google Bengali", "gender": "Female", "locale": "bn-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Google India", "style": "Google Bengali voice (India)", "sample": "নমস্কার! কেমন আছেন? এই বাংলা কণ্ঠস্বর কেমন লাগছে?"},
    {"id": "gtts:gu", "name": "Google Gujarati", "gender": "Female", "locale": "gu-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Google India", "style": "Google Gujarati voice (India)", "sample": "નમસ્તે! કેમ છો? આ ગુજરાતી અવાજ કેવો લાગે છે?"},
    {"id": "gtts:ta", "name": "Google Tamil", "gender": "Female", "locale": "ta-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Google India", "style": "Google Tamil voice (India)", "sample": "வணக்கம்! எப்படி இருக்கீங்க? இந்த தமிழ் குரல் எப்படி இருக்கு?"},
    {"id": "gtts:te", "name": "Google Telugu", "gender": "Female", "locale": "te-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Google India", "style": "Google Telugu voice (India)", "sample": "నమస్కారం! ఎలా ఉన్నారు? ఈ తెలుగు వాయిస్ ఎలా ఉంది?"},
    {"id": "gtts:kn", "name": "Google Kannada", "gender": "Female", "locale": "kn-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Google India", "style": "Google Kannada voice (India)", "sample": "ನಮಸ್ಕಾರ! ಹೇಗಿದ್ದೀರಾ? ಈ ಕನ್ನಡ ಧ್ವನಿ ಹೇಗೆ ಅನಿಸುತ್ತಿದೆ?"},
    {"id": "gtts:ml", "name": "Google Malayalam", "gender": "Female", "locale": "ml-IN", "accent": "Indian", "flag": "🇮🇳", "featured": False, "engine": "Google India", "style": "Google Malayalam voice (India)", "sample": "നമസ്കാരം! സുഖമാണോ? ഈ മലയാളം ശബ്ദം എങ്ങനെയുണ്ട്?"},
]

_LOCALE_FLAGS: dict[str, tuple[str, str]] = {
    "IN": ("🇮🇳", "Indian"),
    "GB": ("🇬🇧", "British"),
    "US": ("🇺🇸", "American"),
    "AU": ("🇦🇺", "Australian"),
    "IE": ("🇮🇪", "Irish"),
    "CA": ("🇨🇦", "Canadian"),
    "NZ": ("🇳🇿", "New Zealand"),
    "ZA": ("🇿🇦", "South African"),
    "SG": ("🇸🇬", "Singapore"),
    "JP": ("🇯🇵", "Japanese"),
    "KR": ("🇰🇷", "Korean"),
    "FR": ("🇫🇷", "French"),
    "DE": ("🇩🇪", "German"),
    "ES": ("🇪🇸", "Spanish"),
    "IT": ("🇮🇹", "Italian"),
    "BR": ("🇧🇷", "Brazilian"),
    "CN": ("🇨🇳", "Chinese"),
    "AE": ("🇦🇪", "Arabic"),
    "RU": ("🇷🇺", "Russian"),
}


def _normalize_rate(rate: str | None) -> str:
    raw = (rate or "+0%").strip()
    if re.match(r"^[+-]?\d{1,2}%$", raw):
        return raw if raw.startswith(("+", "-")) else f"+{raw}"
    return "+0%"


def _normalize_pitch(pitch: str | None) -> str:
    raw = (pitch or "+0Hz").strip()
    if re.match(r"^[+-]?\d{1,2}Hz$", raw, re.IGNORECASE):
        val = raw[:-2]
        return f"{val if val.startswith(('+', '-')) else '+' + val}Hz"
    return "+0Hz"


def _combine_delta(base_str: str, emo_str: str, unit: str, lo: int, hi: int) -> str:
    def _num(s: str) -> int:
        m = re.match(r"^([+-]?\d+)", (s or "0").strip())
        return int(m.group(1)) if m else 0

    total = max(lo, min(hi, _num(base_str) + _num(emo_str)))
    return f"{'+' if total >= 0 else ''}{total}{unit}"


def clean_text_for_speech(text: str) -> str:
    """Strip markdown formatting, code fences, and raw URLs for crisp spoken output."""
    cleaned = re.sub(r"```[\s\S]*?```", " code snippet omitted ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "the link", cleaned)
    cleaned = re.sub(r"[*_#~>|]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# Ordered digraphs + single letters -> (viseme, relative_weight)
_VISEME_RULES: list[tuple[str, str, float]] = [
    ("oo", "OO", 1.8), ("ou", "OO", 1.7), ("ow", "OO", 1.7), ("qu", "OO", 1.2),
    ("ee", "EE", 1.8), ("ea", "EE", 1.6), ("ie", "EE", 1.6), ("ei", "EE", 1.5),
    ("ai", "AA", 1.7), ("ay", "AA", 1.6), ("ar", "AA", 1.7), ("au", "AA", 1.6), ("aw", "AA", 1.6),
    ("ph", "FV", 0.8), ("th", "MID", 0.75), ("sh", "OO", 0.85), ("ch", "EE", 0.8),
    ("wh", "OO", 1.0), ("ck", "MID", 0.6), ("ng", "MID", 0.65),
    ("a", "AA", 1.65), ("e", "EE", 1.35), ("i", "EE", 1.4), ("y", "EE", 1.2),
    ("o", "OO", 1.65), ("u", "OO", 1.45), ("w", "OO", 1.05),
    ("m", "MBP", 0.7), ("b", "MBP", 0.65), ("p", "MBP", 0.65),
    ("f", "FV", 0.8), ("v", "FV", 0.8),
    ("s", "EE", 0.75), ("z", "EE", 0.75), ("c", "EE", 0.65),
    ("r", "OO", 0.75), ("t", "MID", 0.6), ("d", "MID", 0.6),
    ("n", "MID", 0.65), ("l", "MID", 0.7), ("k", "MID", 0.6),
    ("g", "MID", 0.65), ("h", "MID", 0.55), ("j", "EE", 0.7), ("x", "EE", 0.7),
]


_DEVANAGARI_VISEMES: dict[str, tuple[str, float]] = {
    "अ": ("AA", 1.5), "आ": ("AA", 1.7), "ा": ("AA", 1.6),
    "इ": ("EE", 1.4), "ई": ("EE", 1.6), "ि": ("EE", 1.3), "ी": ("EE", 1.5),
    "ए": ("EE", 1.4), "ऐ": ("AA", 1.4), "े": ("EE", 1.3), "ै": ("AA", 1.4),
    "उ": ("OO", 1.5), "ऊ": ("OO", 1.7), "ु": ("OO", 1.4), "ू": ("OO", 1.6),
    "ओ": ("OO", 1.6), "औ": ("OO", 1.6), "ो": ("OO", 1.5), "ौ": ("OO", 1.5),
    "प": ("MBP", 0.7), "फ": ("FV", 0.8), "ब": ("MBP", 0.7), "भ": ("MBP", 0.7), "म": ("MBP", 0.75),
    "व": ("FV", 0.8),
}


def word_to_visemes(word: str) -> list[tuple[str, float]]:
    """Convert an English or Devanagari Hindi word into weighted articulatory visemes."""
    if re.search(r"[\u0900-\u097F]", word):
        seq_hi: list[tuple[str, float]] = []
        for ch in word:
            if "\u0900" <= ch <= "\u097F":
                vis, wt = _DEVANAGARI_VISEMES.get(ch, ("MID", 0.65))
                if seq_hi and seq_hi[-1][0] == vis:
                    seq_hi[-1] = (vis, min(2.2, seq_hi[-1][1] + wt * 0.35))
                else:
                    seq_hi.append((vis, wt))
        return seq_hi or [("MID", 1.0)]

    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return [("REST", 1.0)]
    # Silent trailing 'e' on longer words (e.g., "time", "make")
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiou":
        w = w[:-1]

    seq: list[tuple[str, float]] = []
    i = 0
    while i < len(w):
        matched = False
        for token, vis, weight in _VISEME_RULES:
            if w.startswith(token, i):
                if seq and seq[-1][0] == vis:
                    seq[-1] = (vis, min(2.4, seq[-1][1] + weight * 0.45))
                else:
                    seq.append((vis, weight))
                i += len(token)
                matched = True
                break
        if not matched:
            i += 1
    return seq or [("MID", 1.0)]


def build_viseme_timeline(word_boundaries: list[tuple[int, int, str]]) -> list[dict[str, object]]:
    """Build millisecond-accurate [{t, d, v}] viseme timeline from Edge-TTS WordBoundary tuples."""
    timeline: list[dict[str, object]] = []
    prev_end = 0
    for offset_ms, dur_ms, word in word_boundaries:
        if offset_ms - prev_end >= 45:
            timeline.append({"t": prev_end, "d": offset_ms - prev_end, "v": "REST"})
        visemes = word_to_visemes(word)
        total_w = sum(wt for _, wt in visemes) or 1.0
        cur_t = float(offset_ms)
        safe_dur = max(40, dur_ms)
        for vis, wt in visemes:
            seg_d = (wt / total_w) * safe_dur
            timeline.append({"t": round(cur_t), "d": max(25, round(seg_d)), "v": vis})
            cur_t += seg_d
        prev_end = offset_ms + safe_dur
    if prev_end > 0:
        timeline.append({"t": prev_end, "d": 200, "v": "REST"})
    return timeline


def _estimate_visemes(spoken: str) -> list[dict[str, object]]:
    """Fallback timed viseme estimation (~62ms/char) for engines without native word boundaries."""
    words: list[tuple[int, int, str]] = []
    cur = 60
    for word in spoken.split():
        dur = max(110, min(520, len(word) * 62))
        words.append((cur, dur, word))
        cur += dur + (160 if word.endswith((".", "!", "?")) else (90 if word.endswith(",") else 45))
    return build_viseme_timeline(words)


def _mci_send(command: str) -> tuple[int, str]:
    buf = ctypes.create_unicode_buffer(256)
    err = ctypes.windll.winmm.mciSendStringW(command, buf, 255, 0)
    return int(err), buf.value


class TTSEngine:
    """Interruptible Neural + Offline Speech Synthesizer."""

    def __init__(self, config: JarvisConfig) -> None:
        self.config = config
        self._stop_flag = threading.Event()
        self._speaking = False
        self._active_mci_alias: str | None = None
        self._pyttsx_engine = None
        self._lock = asyncio.Lock()
        self._all_voices_cache: list[dict[str, Any]] | None = None
        self._piper_cache: dict[str, Any] = {}
        self._piper_locks: dict[str, threading.Lock] = {}
        self._kokoro_engine: Any = None
        self._kokoro_lock = threading.Lock()
        self._win_onecore_cache: set[str] | None = None
        self.cloner = NeuralVoiceCloner(
            reference_audio_path=config.cloned_voice_path,
            models_dir=config.data_dir / "models" / "openvoice_v2",
        )

    def _available_win_onecore_names(self) -> set[str]:
        """Return installed Windows OneCore voice descriptions (e.g. Microsoft Ravi, Heera)."""
        if self._win_onecore_cache is not None:
            return self._win_onecore_cache
        found: set[str] = set()
        if os.name == "nt":
            com_init = False
            try:
                import comtypes  # type: ignore
                import comtypes.client  # type: ignore

                comtypes.CoInitialize()
                com_init = True
                cat = comtypes.client.CreateObject("SAPI.SpObjectTokenCategory")
                cat.SetId(r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices", False)
                tokens = cat.EnumerateTokens()
                for i in range(tokens.Count):
                    desc = str(tokens.Item(i).GetDescription() or "")
                    if desc:
                        found.add(desc)
            except Exception as exc:
                logger.debug("Windows OneCore voice scan skipped: %s", exc)
            finally:
                if com_init:
                    try:
                        import comtypes  # type: ignore

                        comtypes.CoUninitialize()
                    except Exception:
                        pass
        self._win_onecore_cache = found
        return found

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def available_engines(self) -> list[str]:
        engines: list[str] = []
        if self.config.cloned_voice_enabled and edge_tts is not None and self.cloner.is_available:
            engines.append("cloned")
        if self.config.elevenlabs_api_key:
            engines.append("elevenlabs")
        if self.config.cartesia_api_key:
            engines.append("cartesia")
        if edge_tts is not None:
            engines.append("edge")
        if self.config.piper_model_path and Path(self.config.piper_model_path).exists() and shutil.which("piper"):
            engines.append("piper")
        if pyttsx3 is not None:
            engines.append("pyttsx3")
        engines.append("none")
        return engines

    def active_engine_name(self) -> str:
        if not self.config.speak_responses:
            return "none"
        choice = self.config.tts_engine.lower().strip()
        avail = self.available_engines()
        if choice == "none":
            return "none"
        if choice != "auto" and choice in avail:
            return choice
        for pref in ("cloned", "elevenlabs", "cartesia", "edge", "piper", "pyttsx3"):
            if pref in avail:
                return pref
        return "none"

    async def warmup_cloner(self) -> None:
        """Warm up OpenVoice v2 ONNX sessions & cache neutral base speaker timbre in background."""
        if not (self.config.cloned_voice_enabled and self.cloner.is_available):
            return
        try:
            neutral_mp3: bytes | None = None
            if edge_tts is not None and not self.cloner.source_se_cache.exists():
                comm = edge_tts.Communicate(
                    "Hello there! Everything is working smoothly and clearly on my side today. Tell me what you would like to do next.",
                    voice="en-IN-PrabhatNeural",
                )
                buf = bytearray()
                async for ch in comm.stream():
                    if ch.get("type") == "audio" and ch.get("data"):
                        buf.extend(ch["data"])
                if buf:
                    neutral_mp3 = bytes(buf)
            await asyncio.to_thread(self.cloner.warmup, neutral_mp3)
        except Exception as exc:
            logger.debug("Voice cloner warmup skipped: %s", exc)

    def stop(self) -> None:
        """Immediately interrupt any ongoing speech (barge-in)."""
        self._stop_flag.set()
        if self._active_mci_alias and os.name == "nt":
            try:
                _mci_send(f"stop {self._active_mci_alias}")
                _mci_send(f"close {self._active_mci_alias}")
            except Exception:
                pass
            self._active_mci_alias = None
        if self._pyttsx_engine is not None:
            try:
                self._pyttsx_engine.stop()
            except Exception:
                pass

    async def list_all_voices(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        """Return ALL voices: My Cloned Voice + 41 Indian voices (Edge, Piper ONNX, Google India, Windows) + 300+ global neural voices."""
        if self._all_voices_cache is not None and not refresh:
            return list(self._all_voices_cache)

        voices: list[dict[str, Any]] = []
        seen: set[str] = set()
        win_names = await asyncio.to_thread(self._available_win_onecore_names)

        def _is_curated_available(item: dict[str, Any]) -> bool:
            vid = str(item.get("id") or "")
            if vid.startswith("piper:"):
                return PiperVoice is not None
            if vid.startswith("kokoro:"):
                return Kokoro is not None
            if vid.startswith("win:"):
                needle = vid.split(":", 1)[1].lower()
                return any(needle in name.lower() for name in win_names)
            return True

        if self.cloner.is_available:
            voices.append(
                {
                    "id": "cloned",
                    "name": "My Real Voice (Cloned)",
                    "gender": "Male",
                    "locale": "en-IN / hi-IN",
                    "accent": "Indian",
                    "flag": "🎙",
                    "featured": True,
                    "engine": "OpenVoice Clone",
                    "style": "OpenVoice v2 neural clone of My Voice.mpeg (multi-emotional)",
                    "sample": "Hey there! This is my own real cloned voice speaking live.",
                }
            )
            seen.add("cloned")

        for item in FEATURED_NEURAL_VOICES:
            if item["id"] not in seen and _is_curated_available(item):
                voices.append(dict(item))
                seen.add(item["id"])

        for item in EXTRA_INDIAN_VOICES:
            if item["id"] not in seen and _is_curated_available(item):
                voices.append(dict(item))
                seen.add(item["id"])

        if edge_tts is not None:
            try:
                raw_list = await edge_tts.list_voices()
                for rv in raw_list:
                    vid = str(rv.get("ShortName") or "").strip()
                    if not vid or vid in seen:
                        continue
                    seen.add(vid)
                    locale = str(rv.get("Locale") or "")
                    region = locale.split("-")[1].upper() if "-" in locale else ""
                    flag, accent = _LOCALE_FLAGS.get(region, ("🌐", locale or "Global"))
                    parts = vid.split("-")
                    short_name = parts[-1].replace("Neural", "").replace("Multilingual", " Multi") if parts else vid
                    gender = str(rv.get("Gender") or "Neutral")
                    tags = (rv.get("VoiceTag") or {}).get("VoicePersonalities") or []
                    friendly = str(rv.get("FriendlyName") or "")
                    style = ", ".join(tags[:4]) if tags else (friendly.replace("Microsoft ", "").replace(" Online (Natural)", "") or f"{locale} {gender} neural")
                    is_hi = locale.lower().startswith("hi-")
                    sample = (
                        f"नमस्ते! मैं {short_name} हूँ — यह आवाज़ कैसी लग रही है?"
                        if is_hi
                        else f"Hello! I'm {short_name} — testing this voice for J.A.R.V.I.S."
                    )
                    voices.append(
                        {
                            "id": vid,
                            "name": short_name,
                            "gender": gender,
                            "locale": locale,
                            "accent": accent,
                            "flag": flag,
                            "featured": False,
                            "engine": "Edge Neural",
                            "style": style,
                            "sample": sample,
                        }
                    )
            except Exception as exc:
                logger.warning("Could not fetch full Edge voice catalog (%s); returning curated list.", exc)

        self._all_voices_cache = voices
        return list(voices)

    async def preview_voice(
        self,
        voice_id: str,
        text: str = "",
        rate: str | None = None,
        pitch: str | None = None,
    ) -> dict[str, Any]:
        """Audition ANY neural voice (or My Cloned Voice) live without changing saved settings."""
        vid = (voice_id or "").strip()
        catalog = await self.list_all_voices()
        meta = next((v for v in catalog if v["id"] == vid), None)
        sample_text = (text or "").strip() or (
            str(meta["sample"]) if meta else "Hey there! I'm J.A.R.V.I.S. — how does this voice sound to you?"
        )
        res = await self.synthesize_speech_with_visemes(
            sample_text,
            expression="smiling",
            voice_override=vid,
            rate_override=rate,
            pitch_override=pitch,
        )
        return {
            "ok": bool(res.get("audio_base64")),
            "voice": vid,
            "name": str(meta["name"]) if meta else vid,
            "flag": str(meta["flag"]) if meta else "🎧",
            "text": sample_text,
            "rate": _normalize_rate(rate if rate is not None else self.config.edge_tts_rate),
            "pitch": _normalize_pitch(pitch if pitch is not None else self.config.edge_tts_pitch),
            **res,
        }

    async def _synth_edge_raw(
        self,
        spoken: str,
        *,
        voice: str,
        expression: str = "neutral",
        rate_override: str | None = None,
        pitch_override: str | None = None,
    ) -> tuple[bytes, list[tuple[int, int, str]]]:
        """Generate expressive Edge-TTS MP3 bytes + WordBoundary timestamps for a given emotion."""
        prof = get_emotion_voice_profile(expression)
        base_rate = _normalize_rate(rate_override if rate_override is not None else self.config.edge_tts_rate)
        base_pitch = _normalize_pitch(pitch_override if pitch_override is not None else self.config.edge_tts_pitch)
        eff_rate = _combine_delta(base_rate, prof.rate, "%", -35, 45)
        eff_pitch = _combine_delta(base_pitch, prof.pitch, "Hz", -12, 14)
        communicate = edge_tts.Communicate(
            spoken,
            voice=voice,
            rate=eff_rate,
            pitch=eff_pitch,
            volume=prof.volume,
            boundary="WordBoundary",
        )
        chunks: list[bytes] = []
        boundaries: list[tuple[int, int, str]] = []
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio" and chunk.get("data"):
                chunks.append(chunk["data"])
            elif ctype == "WordBoundary":
                off_ms = int(chunk.get("offset", 0)) // 10000
                dur_ms = int(chunk.get("duration", 0)) // 10000
                word = str(chunk.get("text", ""))
                if word:
                    boundaries.append((off_ms, dur_ms, word))
        return b"".join(chunks), boundaries

    async def synthesize_speech_with_visemes(
        self,
        text: str,
        *,
        expression: str = "neutral",
        voice_override: str | None = None,
        rate_override: str | None = None,
        pitch_override: str | None = None,
    ) -> dict[str, object]:
        """Generate multi-emotional speech audio + millisecond viseme timeline."""
        spoken = clean_text_for_speech(text)
        if not spoken:
            return {"audio_base64": None, "visemes": [], "mime": "audio/mpeg"}

        if not voice_override:
            engine = self.active_engine_name()
            if engine == "elevenlabs" and self.config.elevenlabs_api_key:
                res = await self._synth_elevenlabs(spoken)
                if res.get("audio_base64"):
                    return res
            if engine == "cartesia" and self.config.cartesia_api_key:
                res = await self._synth_cartesia(spoken)
                if res.get("audio_base64"):
                    return res
            if engine == "piper":
                res = await asyncio.to_thread(self._synth_piper, spoken)
                if res.get("audio_base64"):
                    return res
        else:
            engine = "cloned" if voice_override == "cloned" else "edge"

        use_cloner = (
            (voice_override == "cloned" and self.cloner.is_available)
            or (not voice_override and engine == "cloned" and self.config.cloned_voice_enabled and self.cloner.is_available)
        )
        effective_voice = (
            voice_override
            if voice_override
            else ("cloned" if use_cloner else (self.config.edge_tts_voice or "piper:hi_IN-pratham-medium"))
        )

        # Route Piper Local ONNX Neural Indian voices (`piper:hi_IN-rohan-medium`, etc.)
        if effective_voice.startswith("piper:"):
            model_name = effective_voice.split(":", 1)[1].strip()
            return await asyncio.to_thread(
                self._synth_piper_voice,
                model_name,
                spoken,
                expression=expression,
                rate_override=rate_override,
            )

        # Route Kokoro-82M Local ONNX Neural Indian voices (`kokoro:hm_omega`, `kokoro:in_arjun`, etc.)
        if effective_voice.startswith("kokoro:"):
            voice_key = effective_voice.split(":", 1)[1].strip()
            return await asyncio.to_thread(
                self._synth_kokoro_voice,
                voice_key,
                spoken,
                expression=expression,
                rate_override=rate_override,
            )

        # Route Google India TTS voices (`gtts:en-IN`, `gtts:hi`, `gtts:pa`, etc.)
        if effective_voice.startswith("gtts:"):
            lang_code = effective_voice.split(":", 1)[1].strip() or "en-IN"
            return await self._synth_google_tts(lang_code, spoken, expression=expression)

        # Route Windows 11 OneCore Offline Indian voices (`win:Ravi`, `win:Heera`)
        if effective_voice.startswith("win:"):
            token_match = effective_voice.split(":", 1)[1].strip() or "Ravi"
            return await asyncio.to_thread(
                self._synth_win_onecore,
                token_match,
                spoken,
                expression=expression,
                rate_override=rate_override,
            )

        if edge_tts is None:
            return {"audio_base64": None, "visemes": [], "mime": "audio/mpeg"}

        lang_style = detect_language_style(spoken)
        is_hi = lang_style in ("hindi", "hinglish")
        hi_voice = self.config.hindi_tts_voice or "hi-IN-MadhurNeural"
        if not hi_voice or hi_voice.startswith(("piper:", "kokoro:", "gtts:", "win:")):
            hi_voice = "hi-IN-MadhurNeural"

        if voice_override and voice_override != "cloned":
            base_voice = voice_override
            source_key = "hi" if voice_override.lower().startswith("hi-") else "en"
        elif use_cloner:
            base_voice = hi_voice if is_hi else "en-IN-PrabhatNeural"
            source_key = "hi" if is_hi else "en"
        else:
            # Honour user's chosen favourite voice; auto-switch Prabhat -> Madhur on Hindi/Hinglish
            if effective_voice == "en-IN-PrabhatNeural" and is_hi:
                base_voice = hi_voice
            else:
                base_voice = effective_voice
            source_key = "hi" if base_voice.lower().startswith("hi-") else "en"
        try:
            mp3_bytes, boundaries = await self._synth_edge_raw(
                spoken,
                voice=base_voice,
                expression=expression,
                rate_override=rate_override,
                pitch_override=pitch_override,
            )
            # Graceful fallback if a non-Devanagari voice returns silence on Hindi script
            if not mp3_bytes and is_hi and base_voice != hi_voice:
                base_voice = hi_voice
                mp3_bytes, boundaries = await self._synth_edge_raw(
                    spoken,
                    voice=base_voice,
                    expression=expression,
                    rate_override=rate_override,
                    pitch_override=pitch_override,
                )
            if not mp3_bytes:
                return {"audio_base64": None, "visemes": [], "mime": "audio/mpeg"}

            if use_cloner:
                try:
                    mp3_bytes = await asyncio.to_thread(
                        self.cloner.convert_mp3_bytes,
                        mp3_bytes,
                        expression=expression,
                        source_key=source_key,
                    )
                except Exception as exc:
                    logger.warning("Neural voice clone conversion failed (%s); using expressive base voice.", exc)

            return {
                "audio_base64": base64.b64encode(mp3_bytes).decode("ascii"),
                "visemes": build_viseme_timeline(boundaries),
                "mime": "audio/mpeg",
                "voice": f"My Voice (Cloned/{source_key})" if use_cloner else base_voice,
                "base_voice": base_voice,
                "language": lang_style,
                "expression": expression,
            }
        except Exception as exc:
            logger.debug("TTS synthesis skipped: %s", exc)
            return {"audio_base64": None, "visemes": [], "mime": "audio/mpeg"}

    def _synth_piper_voice(
        self,
        model_name: str,
        spoken: str,
        *,
        expression: str = "neutral",
        rate_override: str | None = None,
    ) -> dict[str, object]:
        """Synthesize offline local ONNX neural speech via Piper (auto-downloads model once)."""
        if PiperVoice is None or piper_download_voice is None:
            return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}
        if not re.match(r"^[a-zA-Z0-9_\-]+$", model_name):
            return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}
        piper_dir = self.config.data_dir / "models" / "piper"
        piper_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = piper_dir / f"{model_name}.onnx"
        lock = self._piper_locks.setdefault(model_name, threading.Lock())
        try:
            with lock:
                if not onnx_path.exists():
                    logger.info("Downloading Piper Indian neural voice '%s' to %s...", model_name, piper_dir)
                    piper_download_voice(model_name, piper_dir)
                voice = self._piper_cache.get(model_name)
                if voice is None:
                    voice = PiperVoice.load(onnx_path)
                    self._piper_cache[model_name] = voice

            prof = get_emotion_voice_profile(expression)
            base_rate = _normalize_rate(rate_override if rate_override is not None else self.config.edge_tts_rate)
            eff_rate = _combine_delta(base_rate, prof.rate, "%", -35, 45)
            pct = int(eff_rate.replace("%", "").replace("+", "") or "0")
            speed_mult = max(0.65, min(1.5, 1.0 + pct / 100.0))
            syn_cfg = _piper_synthesis_config(speed_mult)

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                voice.synthesize_wav(spoken, wf, syn_config=syn_cfg)
            wav_bytes = master_voice_wav_bytes(buf.getvalue())
            if not wav_bytes:
                return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}
            return {
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                "visemes": _estimate_visemes(spoken),
                "mime": "audio/wav",
                "voice": f"piper:{model_name}",
                "language": detect_language_style(spoken),
                "expression": expression,
            }
        except Exception as exc:
            logger.warning("Piper neural voice '%s' failed: %s", model_name, exc)
            return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}

    def _ensure_kokoro(self) -> Any:
        """Load (and auto-download once if absent) the local Kokoro-82M INT8 ONNX engine."""
        if Kokoro is None:
            return None
        with self._kokoro_lock:
            if self._kokoro_engine is not None:
                return self._kokoro_engine
            k_dir = self.config.data_dir / "models" / "kokoro"
            k_dir.mkdir(parents=True, exist_ok=True)
            model_p = k_dir / "kokoro-v1.0.int8.onnx"
            voices_p = k_dir / "voices-v1.0.bin"
            for fname, target in (("kokoro-v1.0.int8.onnx", model_p), ("voices-v1.0.bin", voices_p)):
                if target.exists() and target.stat().st_size > 1_000_000:
                    continue
                for tag in ("model-files-v1.0", "model-files-v1.1"):
                    url = f"https://github.com/thewh1teagle/kokoro-onnx/releases/download/{tag}/{fname}"
                    try:
                        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as r:
                            if r.status_code == 200:
                                tmp = target.with_suffix(".tmp")
                                with open(tmp, "wb") as fh:
                                    for ch in r.iter_bytes(65536):
                                        fh.write(ch)
                                tmp.replace(target)
                                break
                    except Exception:
                        continue
            if not (model_p.exists() and voices_p.exists()):
                return None
            self._kokoro_engine = Kokoro(str(model_p), str(voices_p))
            return self._kokoro_engine

    def _synth_kokoro_voice(
        self,
        voice_key: str,
        spoken: str,
        *,
        expression: str = "neutral",
        rate_override: str | None = None,
    ) -> dict[str, object]:
        """Synthesize 24kHz local neural speech via Kokoro-82M (native Hindi + Indian-English blends)."""
        try:
            kokoro = self._ensure_kokoro()
            if kokoro is None:
                return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}

            prof = get_emotion_voice_profile(expression)
            base_rate = _normalize_rate(rate_override if rate_override is not None else self.config.edge_tts_rate)
            eff_rate = _combine_delta(base_rate, prof.rate, "%", -35, 45)
            pct = int(eff_rate.replace("%", "").replace("+", "") or "0")
            speed = round(max(0.7, min(1.45, 1.0 + pct / 100.0)), 3)

            has_devanagari = bool(re.search(r"[\u0900-\u097F]", spoken))
            if voice_key in _KOKORO_BLENDS:
                va, wa, vb, def_lang = _KOKORO_BLENDS[voice_key]
                voice_arg: Any = wa * kokoro.get_voice_style(va) + (1.0 - wa) * kokoro.get_voice_style(vb)
                lang = "hi" if has_devanagari else def_lang
            else:
                voice_arg = voice_key
                lang = "hi" if (has_devanagari or voice_key.startswith(("hm_", "hf_"))) else "en-gb"

            samples, sr = kokoro.create(spoken, voice=voice_arg, speed=speed, lang=lang)
            pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sr))
                wf.writeframes(pcm16.tobytes())
            wav_bytes = master_voice_wav_bytes(buf.getvalue())
            if not wav_bytes:
                return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}
            return {
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                "visemes": _estimate_visemes(spoken),
                "mime": "audio/wav",
                "voice": f"kokoro:{voice_key}",
                "language": detect_language_style(spoken),
                "expression": expression,
            }
        except Exception as exc:
            logger.warning("Kokoro-82M voice '%s' failed: %s", voice_key, exc)
            return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}

    async def _synth_google_tts(
        self,
        lang_code: str,
        spoken: str,
        *,
        expression: str = "neutral",
    ) -> dict[str, object]:
        """Synthesize instant Indian speech via Google Translate India TTS (zero API key)."""
        # Chunk on sentence/word boundaries <= 180 chars
        chunks_txt: list[str] = []
        cur = ""
        for part in re.split(r"(?<=[.!?।,])\s+", spoken):
            part = part.strip()
            if not part:
                continue
            if len(cur) + len(part) + 1 <= 180:
                cur = f"{cur} {part}".strip()
            else:
                if cur:
                    chunks_txt.append(cur)
                if len(part) <= 180:
                    cur = part
                else:
                    words = part.split()
                    sub = ""
                    for w in words:
                        if len(sub) + len(w) + 1 <= 180:
                            sub = f"{sub} {w}".strip()
                        else:
                            if sub:
                                chunks_txt.append(sub)
                            sub = w[:180]
                    cur = sub
        if cur:
            chunks_txt.append(cur)

        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        audio_parts: list[bytes] = []
        try:
            async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers=headers) as client:
                for seg in chunks_txt[:8]:
                    r = await client.get(
                        "https://translate.google.co.in/translate_tts",
                        params={"ie": "UTF-8", "client": "tw-ob", "tl": lang_code, "q": seg},
                    )
                    if r.status_code == 200 and r.content:
                        audio_parts.append(r.content)
            mp3_bytes = b"".join(audio_parts)
            if not mp3_bytes:
                return {"audio_base64": None, "visemes": [], "mime": "audio/mpeg"}
            return {
                "audio_base64": base64.b64encode(mp3_bytes).decode("ascii"),
                "visemes": _estimate_visemes(spoken),
                "mime": "audio/mpeg",
                "voice": f"gtts:{lang_code}",
                "language": detect_language_style(spoken),
                "expression": expression,
            }
        except Exception as exc:
            logger.warning("Google India TTS (%s) failed: %s", lang_code, exc)
            return {"audio_base64": None, "visemes": [], "mime": "audio/mpeg"}

    def _synth_win_onecore(
        self,
        token_match: str,
        spoken: str,
        *,
        expression: str = "neutral",
        rate_override: str | None = None,
    ) -> dict[str, object]:
        """Synthesize offline WAV speech via Windows 11 OneCore voices (Microsoft Ravi / Heera)."""
        if os.name != "nt":
            return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}
        tmp_wav = Path(tempfile.gettempdir()) / f"jarvis_winoc_{uuid.uuid4().hex[:8]}.wav"
        com_init = False
        try:
            import comtypes  # type: ignore
            import comtypes.client  # type: ignore

            comtypes.CoInitialize()
            com_init = True
            sp = comtypes.client.CreateObject("SAPI.SpVoice")
            cat = comtypes.client.CreateObject("SAPI.SpObjectTokenCategory")
            cat.SetId(r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices", False)
            tokens = cat.EnumerateTokens()
            chosen = None
            needle = token_match.lower()
            for i in range(tokens.Count):
                t = tokens.Item(i)
                if needle in str(t.GetDescription() or "").lower():
                    chosen = t
                    break
            if chosen is None:
                return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}

            prof = get_emotion_voice_profile(expression)
            base_rate = _normalize_rate(rate_override if rate_override is not None else self.config.edge_tts_rate)
            eff_rate = _combine_delta(base_rate, prof.rate, "%", -35, 45)
            pct = int(eff_rate.replace("%", "").replace("+", "") or "0")
            sp.Rate = max(-6, min(6, round(pct / 8)))
            sp.Voice = chosen

            fs = comtypes.client.CreateObject("SAPI.SpFileStream")
            fs.Open(str(tmp_wav), 3)
            sp.AudioOutputStream = fs
            sp.Speak(spoken)
            fs.Close()

            wav_bytes = tmp_wav.read_bytes() if tmp_wav.exists() else b""
            if not wav_bytes:
                return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}
            return {
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                "visemes": _estimate_visemes(spoken),
                "mime": "audio/wav",
                "voice": f"win:{token_match}",
                "language": detect_language_style(spoken),
                "expression": expression,
            }
        except Exception as exc:
            logger.warning("Windows OneCore voice '%s' failed: %s", token_match, exc)
            return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}
        finally:
            tmp_wav.unlink(missing_ok=True)
            if com_init:
                try:
                    import comtypes  # type: ignore

                    comtypes.CoUninitialize()
                except Exception:
                    pass

    async def _synth_elevenlabs(self, spoken: str) -> dict[str, object]:
        url = (
            f"https://api.elevenlabs.io/v1/text-to-speech/"
            f"{self.config.elevenlabs_voice_id}/with-timestamps"
        )
        headers = {
            "xi-api-key": self.config.elevenlabs_api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "text": spoken,
            "model_id": "eleven_turbo_v2_5",
            "voice_settings": {"stability": 0.45, "similarity_boost": 0.78},
        }
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                r = await client.post(url, headers=headers, json=payload)
                r.raise_for_status()
                data = r.json()
            audio_b64 = data.get("audio_base64")
            align = data.get("alignment") or {}
            chars = align.get("characters") or []
            starts = align.get("character_start_times_seconds") or []
            ends = align.get("character_end_times_seconds") or []
            # Convert character-level timestamps into word boundaries for 6-viseme lip-sync
            words: list[tuple[int, int, str]] = []
            cur_word, w_start, w_end = "", None, 0.0
            for ch, st, en in zip(chars, starts, ends):
                if ch.isalpha() or ch == "'":
                    if w_start is None:
                        w_start = float(st)
                    cur_word += ch
                    w_end = float(en)
                elif cur_word and w_start is not None:
                    words.append((int(w_start * 1000), max(40, int((w_end - w_start) * 1000)), cur_word))
                    cur_word, w_start = "", None
            if cur_word and w_start is not None:
                words.append((int(w_start * 1000), max(40, int((w_end - w_start) * 1000)), cur_word))
            return {"audio_base64": audio_b64, "visemes": build_viseme_timeline(words), "mime": "audio/mpeg"}
        except Exception as exc:
            logger.warning("ElevenLabs TTS failed (%s); falling back.", exc)
            return {"audio_base64": None, "visemes": [], "mime": "audio/mpeg"}

    async def _synth_cartesia(self, spoken: str) -> dict[str, object]:
        headers = {
            "X-API-Key": self.config.cartesia_api_key,
            "Cartesia-Version": "2024-06-10",
            "Content-Type": "application/json",
        }
        payload = {
            "model_id": "sonic-english",
            "transcript": spoken,
            "voice": {"mode": "id", "id": self.config.cartesia_voice_id},
            "output_format": {"container": "mp3", "bit_rate": 128000, "sample_rate": 44100},
        }
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                r = await client.post("https://api.cartesia.ai/tts/bytes", headers=headers, json=payload)
                r.raise_for_status()
                return {
                    "audio_base64": base64.b64encode(r.content).decode("ascii"),
                    "visemes": _estimate_visemes(spoken),
                    "mime": "audio/mpeg",
                }
        except Exception as exc:
            logger.warning("Cartesia TTS failed (%s); falling back.", exc)
            return {"audio_base64": None, "visemes": [], "mime": "audio/mpeg"}

    def _synth_piper(self, spoken: str) -> dict[str, object]:
        piper_bin = shutil.which("piper")
        if not piper_bin or not self.config.piper_model_path:
            return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}
        tmp_wav = Path(tempfile.gettempdir()) / f"jarvis_piper_{uuid.uuid4().hex[:8]}.wav"
        try:
            subprocess.run(
                [piper_bin, "--model", self.config.piper_model_path, "--output_file", str(tmp_wav)],
                input=spoken.encode("utf-8"),
                check=True,
                capture_output=True,
                timeout=15,
            )
            wav_bytes = tmp_wav.read_bytes()
            return {
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                "visemes": _estimate_visemes(spoken),
                "mime": "audio/wav",
            }
        except Exception as exc:
            logger.warning("Piper TTS failed (%s); falling back.", exc)
            return {"audio_base64": None, "visemes": [], "mime": "audio/wav"}
        finally:
            tmp_wav.unlink(missing_ok=True)

    async def synthesize_mp3_base64(self, text: str) -> str | None:
        """Generate Edge-TTS neural MP3 bytes encoded as base64 (for Web HUD audio)."""
        result = await self.synthesize_speech_with_visemes(text)
        return result.get("audio_base64")  # type: ignore[return-value]

    async def speak(self, text: str, expression: str = "neutral") -> None:
        """Speak text aloud on local speakers using the active TTS engine."""
        engine = self.active_engine_name()
        if engine == "none":
            return
        spoken = clean_text_for_speech(text)
        if not spoken:
            return

        async with self._lock:
            self._stop_flag.clear()
            self._speaking = True
            try:
                active_vid = "cloned" if (engine == "cloned") else (self.config.edge_tts_voice or "")
                if active_vid.startswith(("piper:", "kokoro:", "gtts:", "win:")):
                    res = await self.synthesize_speech_with_visemes(spoken, expression=expression)
                    b64 = str(res.get("audio_base64") or "")
                    if b64 and os.name == "nt" and not self._stop_flag.is_set():
                        ext = ".wav" if "wav" in str(res.get("mime") or "") else ".mp3"
                        tmp_path = Path(tempfile.gettempdir()) / f"jarvis_tts_{uuid.uuid4().hex[:10]}{ext}"
                        try:
                            tmp_path.write_bytes(base64.b64decode(b64))
                            await asyncio.to_thread(self._play_mp3_winmm, tmp_path)
                        finally:
                            tmp_path.unlink(missing_ok=True)
                    elif pyttsx3 is not None and not self._stop_flag.is_set():
                        await asyncio.to_thread(self._speak_pyttsx3, spoken)
                elif engine in ("cloned", "edge"):
                    ok = await self._speak_edge(spoken, expression=expression, clone=(engine == "cloned"))
                    if not ok and pyttsx3 is not None and not self._stop_flag.is_set():
                        await asyncio.to_thread(self._speak_pyttsx3, spoken)
                elif engine == "pyttsx3":
                    await asyncio.to_thread(self._speak_pyttsx3, spoken)
            finally:
                self._speaking = False

    async def _speak_edge(self, text: str, *, expression: str = "neutral", clone: bool = False) -> bool:
        if edge_tts is None:
            return False
        tmp_path = Path(tempfile.gettempdir()) / f"jarvis_tts_{uuid.uuid4().hex[:10]}.mp3"
        try:
            lang_style = detect_language_style(text)
            is_hi = lang_style in ("hindi", "hinglish")
            hi_voice = self.config.hindi_tts_voice or "hi-IN-MadhurNeural"
            if hi_voice.startswith(("piper:", "kokoro:", "gtts:", "win:")):
                hi_voice = "hi-IN-MadhurNeural"
            sel_voice = self.config.edge_tts_voice or "en-IN-PrabhatNeural"
            if clone:
                base_voice = hi_voice if is_hi else "en-IN-PrabhatNeural"
            elif sel_voice == "en-IN-PrabhatNeural" and is_hi:
                base_voice = hi_voice
            else:
                base_voice = sel_voice
            source_key = "hi" if base_voice.lower().startswith("hi-") else "en"
            mp3_bytes, _ = await self._synth_edge_raw(text, voice=base_voice, expression=expression)
            if not mp3_bytes and is_hi and base_voice != hi_voice:
                mp3_bytes, _ = await self._synth_edge_raw(text, voice=hi_voice, expression=expression)
            if not mp3_bytes:
                return False
            if clone and self.cloner.is_available:
                try:
                    mp3_bytes = await asyncio.to_thread(
                        self.cloner.convert_mp3_bytes,
                        mp3_bytes,
                        expression=expression,
                        source_key=source_key,
                    )
                except Exception as exc:
                    logger.warning("Cloned playback fallback (%s).", exc)
            tmp_path.write_bytes(mp3_bytes)
            if self._stop_flag.is_set():
                return True
            if os.name == "nt":
                await asyncio.to_thread(self._play_mp3_winmm, tmp_path)
                return True
            return False
        except Exception as exc:
            logger.warning("Edge-TTS playback failed (%s); falling back to offline TTS.", exc)
            return False
        finally:
            tmp_path.unlink(missing_ok=True)

    def _play_mp3_winmm(self, mp3_path: Path) -> None:
        alias = f"jarvis_{uuid.uuid4().hex[:8]}"
        self._active_mci_alias = alias
        err, _ = _mci_send(f'open "{mp3_path}" type mpegvideo alias {alias}')
        if err != 0:
            self._active_mci_alias = None
            raise RuntimeError(f"WinMM MCI failed to open audio (code {err}).")
        try:
            _mci_send(f"play {alias}")
            while not self._stop_flag.is_set():
                code, mode = _mci_send(f"status {alias} mode")
                if code != 0 or mode.lower() != "playing":
                    break
                time.sleep(0.05)
        finally:
            _mci_send(f"stop {alias}")
            _mci_send(f"close {alias}")
            if self._active_mci_alias == alias:
                self._active_mci_alias = None

    def _speak_pyttsx3(self, text: str) -> None:
        if pyttsx3 is None or self._stop_flag.is_set():
            return
        com_initialized = False
        if os.name == "nt":
            try:
                import pythoncom  # type: ignore

                pythoncom.CoInitialize()
                com_initialized = True
            except Exception:
                pass
        try:
            engine = pyttsx3.init()
            self._pyttsx_engine = engine
            engine.setProperty("rate", int(self.config.tts_rate))
            engine.setProperty("volume", max(0.0, min(1.0, float(self.config.tts_volume))))
            engine.say(text)
            engine.runAndWait()
        except Exception as exc:
            logger.warning("pyttsx3 playback error: %s", exc)
        finally:
            self._pyttsx_engine = None
            if com_initialized:
                try:
                    import pythoncom  # type: ignore

                    pythoncom.CoUninitialize()
                except Exception:
                    pass
