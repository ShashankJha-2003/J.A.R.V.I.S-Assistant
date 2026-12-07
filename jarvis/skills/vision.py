"""Multimodal Vision skills: Screen Capture & Webcam Inspection with Vision LLMs."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageGrab

from jarvis.ai.providers import OllamaProvider, resolve_llm_provider
from jarvis.core.safety import RiskLevel
from jarvis.skills.registry import SkillContext, SkillRegistry, SkillResult

try:
    import mss  # type: ignore
except ImportError:
    mss = None

try:
    import pygetwindow as gw  # type: ignore
except ImportError:
    gw = None

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

_FACE_CASCADE: Any = None
_SMILE_CASCADE: Any = None
_CASCADES_LOADED = False


def _ensure_opencv_cascades() -> tuple[Any, Any]:
    global _FACE_CASCADE, _SMILE_CASCADE, _CASCADES_LOADED
    if _CASCADES_LOADED:
        return _FACE_CASCADE, _SMILE_CASCADE
    _CASCADES_LOADED = True
    if cv2 is None or not hasattr(cv2, "CascadeClassifier"):
        return None, None
    try:
        cdir = Path(cv2.data.haarcascades)
        f_path = cdir / "haarcascade_frontalface_default.xml"
        s_path = cdir / "haarcascade_smile.xml"
        if f_path.exists():
            fc = cv2.CascadeClassifier(str(f_path))
            if not fc.empty():
                _FACE_CASCADE = fc
        if s_path.exists():
            sc = cv2.CascadeClassifier(str(s_path))
            if not sc.empty():
                _SMILE_CASCADE = sc
    except Exception:
        pass
    return _FACE_CASCADE, _SMILE_CASCADE


def opencv_status() -> dict[str, Any]:
    """Return live OpenCV runtime diagnostics (compatible with both OpenCV 4.x and 5.x)."""
    if cv2 is None:
        return {
            "available": False,
            "version": None,
            "clahe": False,
            "video_capture": False,
            "face_detector_yn": False,
            "face_cascade": False,
            "smile_cascade": False,
        }
    fc, sc = _ensure_opencv_cascades()
    return {
        "available": True,
        "version": str(getattr(cv2, "__version__", "installed")),
        "clahe": hasattr(cv2, "createCLAHE"),
        "video_capture": hasattr(cv2, "VideoCapture"),
        "face_detector_yn": hasattr(cv2, "FaceDetectorYN"),
        "face_cascade": fc is not None,
        "smile_cascade": sc is not None,
    }


def enhance_frame_opencv(jpeg_bytes: bytes, *, enhance_low_light: bool = True) -> tuple[bytes, dict[str, Any]]:
    """Run real OpenCV preprocessing on a camera/screen JPEG before Vision LLM analysis:
    - Adaptive CLAHE low-light illumination boost on LAB L-channel (when dim or low-contrast)
    - Gentle low-light gamma lift + unsharp-mask clarity sharpening so faces, gestures, and held objects read cleanly
    - Laplacian focus sharpness, edge density, brightness telemetry, and optional Haar face/smile detection
    """
    info: dict[str, Any] = {
        "opencv_active": False,
        "enhanced": False,
        "brightness": None,
        "enhanced_brightness": None,
        "sharpness": None,
        "focus_quality": None,
        "edge_density": None,
        "face_count": 0,
        "smile_detected": False,
    }
    if cv2 is None or not jpeg_bytes:
        return jpeg_bytes, info
    try:
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return jpeg_bytes, info

        info["opencv_active"] = True
        h, w = bgr.shape[:2]
        info["resolution"] = f"{w}x{h}"

        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        mean_l = float(np.mean(l_ch))
        std_l = float(np.std(l_ch))
        info["brightness"] = round(mean_l, 1)

        out_bgr = bgr
        if enhance_low_light and (mean_l < 118.0 or std_l < 38.0):
            # Mild shadow gamma lift when very dim, followed by local-contrast CLAHE on LAB L-channel
            l_work = l_ch
            if mean_l < 85.0:
                gamma = 0.72
                lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
                l_work = cv2.LUT(l_ch, lut)
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
            l_eq = clahe.apply(l_work)
            l_blend = cv2.addWeighted(l_eq, 0.75, l_work, 0.25, 0)
            out_bgr = cv2.cvtColor(cv2.merge((l_blend, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
            info["enhanced"] = True
            info["enhanced_brightness"] = round(float(np.mean(l_blend)), 1)
        else:
            info["enhanced_brightness"] = info["brightness"]

        # Subtle clarity unsharp mask (helps Gemini read fine details, text, and hand gestures)
        blur = cv2.GaussianBlur(out_bgr, (0, 0), sigmaX=1.2)
        out_bgr = cv2.addWeighted(out_bgr, 1.20, blur, -0.20, 0)

        gray = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        info["sharpness"] = round(lap_var, 1)
        info["focus_quality"] = "sharp" if lap_var >= 110.0 else ("clear" if lap_var >= 35.0 else "soft")
        edges = cv2.Canny(gray, 70, 150)
        info["edge_density"] = round(float(np.count_nonzero(edges)) / float(max(1, edges.size)), 4)

        fc, sc = _ensure_opencv_cascades()
        if fc is not None:
            faces = fc.detectMultiScale(gray, scaleFactor=1.18, minNeighbors=5, minSize=(42, 42))
            info["face_count"] = int(len(faces))
            if sc is not None and len(faces) > 0:
                for fx, fy, fw, fh in faces[:2]:
                    lower_face = gray[fy + fh // 2 : fy + fh, fx : fx + fw]
                    if lower_face.size > 0:
                        smiles = sc.detectMultiScale(lower_face, scaleFactor=1.5, minNeighbors=16, minSize=(22, 14))
                        if len(smiles) > 0:
                            info["smile_detected"] = True
                            break

        ok, enc = cv2.imencode(".jpg", out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            return enc.tobytes(), info
        return jpeg_bytes, info
    except Exception:
        return jpeg_bytes, info


def capture_screen_jpeg(save_dir: Path, max_dim: int = 1280) -> tuple[Path, str, tuple[int, int]]:
    """Capture primary display via `mss` (fastest) or `PIL.ImageGrab`, returning `(path, base64_jpeg, (w, h))`."""
    save_dir.mkdir(parents=True, exist_ok=True)
    img: Image.Image
    if mss is not None:
        with mss.mss() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            raw = sct.grab(mon)
            img = Image.frombytes("RGB", raw.size, raw.rgb)
    else:
        img = ImageGrab.grab().convert("RGB")

    orig_size = img.size
    out_path = save_dir / f"vision_screen_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    img.save(out_path, format="JPEG", quality=82)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return out_path, b64, orig_size


def capture_webcam_jpeg(save_dir: Path) -> tuple[Path, str] | None:
    """Capture an OpenCV-enhanced live webcam snapshot (uses fast DirectShow on Windows)."""
    if cv2 is None:
        return None
    backend = getattr(cv2, "CAP_DSHOW", 0) if os.name == "nt" else 0
    cap = cv2.VideoCapture(0, backend) if backend else cv2.VideoCapture(0)
    if not cap.isOpened() and backend:
        cap.release()
        cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        frame = None
        # Warm up 3 frames so auto-exposure settles cleanly
        for _ in range(3):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        if frame is None:
            return None
        ok_enc, raw_jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok_enc:
            return None
        enhanced_jpg, _ = enhance_frame_opencv(raw_jpg.tobytes(), enhance_low_light=True)
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_dir / f"vision_cam_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        out_path.write_bytes(enhanced_jpg)
        return out_path, base64.b64encode(enhanced_jpg).decode("ascii")
    finally:
        cap.release()


def _active_windows_context() -> dict[str, Any]:
    if gw is None:
        return {"active": "", "open": []}
    try:
        active = gw.getActiveWindow()
        active_title = (active.title or "").strip() if active else ""
        titles = [t.strip() for t in gw.getAllTitles() if t and t.strip()][:10]
        return {"active": active_title, "open": titles}
    except Exception:
        return {"active": "", "open": []}


def register_vision_skills(registry: SkillRegistry) -> None:
    @registry.register(
        name="analyze_screen",
        description=(
            "Capture the user's current screen (and active windows) and analyze it using a vision-capable LLM "
            "(Gemini / OpenAI / Ollama vision) to explain errors, summarize open apps, or answer visual questions."
        ),
        category="vision",
        risk=RiskLevel.SAFE,
        parameters={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Question about what is currently on the user's screen.",
                }
            },
        },
        examples=[
            "what's on my screen",
            "what's wrong with this error on my screen",
            "summarize what's open right now",
        ],
    )
    async def analyze_screen(ctx: SkillContext, question: str = "Summarize what is currently open on my screen.") -> SkillResult:
        win_ctx = _active_windows_context()
        snap_path: Path | None = None
        img_b64 = ""
        size = (0, 0)
        capture_err = ""
        try:
            snap_path, img_b64, size = capture_screen_jpeg(ctx.config.captures_dir)
        except Exception as exc:
            capture_err = str(exc)

        if img_b64:
            provider = resolve_llm_provider(ctx.config)
            if isinstance(provider, OllamaProvider) and not await provider.is_available():
                provider = None

            if provider is not None:
                try:
                    prompt = (
                        f"User question: {question}\n"
                        f"Active window title: {win_ctx['active'] or 'Unknown'}\n"
                        f"Open windows: {', '.join(win_ctx['open'][:6])}\n"
                        "Describe clearly and concisely (2-3 spoken sentences) what you see and answer the user's question."
                    )
                    resp = await provider.chat_with_image(prompt=prompt, image_b64=img_b64, mime_type="image/jpeg")
                    if resp.text:
                        return SkillResult(
                            ok=True,
                            message=resp.text,
                            data={
                                "path": str(snap_path),
                                "resolution": f"{size[0]}x{size[1]}",
                                "active_window": win_ctx["active"],
                                "vision_provider": f"{resp.provider}/{resp.model}",
                            },
                        )
                except Exception as exc:
                    win_ctx["vision_error"] = str(exc)

            active = win_ctx["active"] or "your desktop"
            others = ", ".join(t for t in win_ctx["open"][:5] if t != active)
            extra = f" Other open windows include: {others}." if others else ""
            msg = (
                f"I captured your screen ({size[0]}x{size[1]}). Your active window is '{active}'.{extra} "
                "Connect Gemini, OpenAI, or Ollama Vision in the AI Brain panel at top-right for deep visual code and error reading."
            )
            return SkillResult(
                ok=True,
                message=msg,
                data={
                    "path": str(snap_path),
                    "resolution": f"{size[0]}x{size[1]}",
                    "active_window": active,
                    "open_windows": win_ctx["open"],
                },
            )

        # Graceful fallback when backend runs on a headless/background Windows desktop session
        active = win_ctx["active"]
        open_list = ", ".join(win_ctx["open"][:5])
        if active or open_list:
            detail = f"Your active window is '{active or win_ctx['open'][0]}'." + (f" Open windows: {open_list}." if open_list else "")
        else:
            detail = "Direct OS screen capture isn't available from this background runner session."
        return SkillResult(
            ok=True,
            message=f"{detail} Click the 👁 Screen button in the dock to share a browser screen frame directly, or run `python main.py` from your desktop terminal.",
            data={"active_window": active, "open_windows": win_ctx["open"], "capture_error": capture_err, "use_browser_capture": True},
        )

    @registry.register(
        name="analyze_camera",
        description="Capture a live frame from the user's webcam and analyze it with a vision-capable model.",
        category="vision",
        risk=RiskLevel.MODERATE,
        parameters={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "What the user wants analyzed in the webcam frame.",
                }
            },
        },
        examples=["look through my camera", "what do you see on my webcam"],
    )
    async def analyze_camera(ctx: SkillContext, question: str = "Describe what you see in front of the camera.") -> SkillResult:
        cap = capture_webcam_jpeg(ctx.config.captures_dir)
        if cap is None:
            return SkillResult(
                ok=False,
                message="Webcam capture requires `opencv-python` and an accessible camera (or check camera permissions).",
                data={"opencv_installed": cv2 is not None},
            )
        snap_path, img_b64 = cap
        provider = resolve_llm_provider(ctx.config)
        if isinstance(provider, OllamaProvider) and not await provider.is_available():
            provider = None
        if provider is not None:
            try:
                resp = await provider.chat_with_image(prompt=question, image_b64=img_b64, mime_type="image/jpeg")
                if resp.text:
                    return SkillResult(
                        ok=True,
                        message=resp.text,
                        data={"path": str(snap_path), "vision_provider": f"{resp.provider}/{resp.model}"},
                    )
            except Exception as exc:
                return SkillResult(ok=False, message=f"Captured camera snapshot to {snap_path.name}, but vision model failed: {exc}")

        return SkillResult(
            ok=True,
            message=f"Captured webcam frame to {snap_path.name}. Connect Gemini or OpenAI in AI Brain to describe live camera visuals.",
            data={"path": str(snap_path)},
        )
