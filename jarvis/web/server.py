"""FastAPI + WebSocket server powering the J.A.R.V.I.S. Holographic Web HUD & REST API."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from jarvis import __version__
from jarvis.core.engine import JarvisEngine
from jarvis.core.events import Event, EventType
from jarvis.core.mcp_client import MCPServerConfig
from jarvis.skills.web_intelligence import open_url_on_os

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class CommandRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    source: str = "web_hud"
    session_id: str | None = None
    speak: bool | None = None
    browser_audio: bool = False


class ConfirmRequest(BaseModel):
    token: str
    approved: bool


class LocalVoiceRequest(BaseModel):
    action: str = Field(..., pattern="^(start|stop|once)$")
    require_wake_word: bool = True


class ToggleSkillRequest(BaseModel):
    enabled: bool


class NoteCreateRequest(BaseModel):
    title: str = ""
    content: str = Field(..., min_length=1)
    tags: str = ""


class TaskCreateRequest(BaseModel):
    title: str = Field(..., min_length=1)
    priority: str = "normal"


class MemoryCreateRequest(BaseModel):
    content: str = Field(..., min_length=1)
    namespace: str = "fact"


class LLMConfigureRequest(BaseModel):
    llm_provider: str = "auto"
    gemini_api_key: str | None = None
    gemini_model: str | None = None
    openai_api_key: str | None = None
    openai_model: str | None = None
    openai_base_url: str | None = None
    groq_api_key: str | None = None
    groq_model: str | None = None
    ollama_url: str | None = None
    ollama_model: str | None = None
    test_connection: bool = False


class MCPServerCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    transport: str = Field(default="http", pattern="^(http|stdio)$")
    url: str = ""
    command: str = ""
    args: list[str] = Field(default_factory=list)


class TurnCheckRequest(BaseModel):
    transcript: str = ""
    silence_ms: int = 0
    vad_active: bool = False


class VisionFrameRequest(BaseModel):
    image_base64: str = Field(..., min_length=20)
    mime_type: str = "image/jpeg"
    question: str = "Describe what you see concisely and naturally."
    speak: bool = True
    source: str = Field(default="camera", max_length=32)
    detected_objects: list[str] = Field(default_factory=list)
    scene_summary: str = Field(default="", max_length=500)
    language: str = Field(default="english", max_length=24)


class VoicePreviewRequest(BaseModel):
    voice: str = Field(..., min_length=3, max_length=100)
    text: str = Field(default="", max_length=1600)
    rate: str | None = None
    pitch: str | None = None


class VoiceSelectRequest(BaseModel):
    voice: str = Field(..., min_length=3, max_length=100)
    rate: str | None = None
    pitch: str | None = None
    speak_confirmation: bool = True


class ConnectionManager:
    """Tracks active WebSocket HUD clients and broadcasts EventBus updates."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._connections.discard(ws)

    async def broadcast(self, message: dict[str, Any]) -> None:
        if not self._connections:
            return
        # Send raw UTF-8 JSON (ensure_ascii=False) so Hindi Devanagari subtitles never arrive as \uXXXX escapes
        encoded = json.dumps(message, ensure_ascii=False, default=str)
        dead: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_text(encoded)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._connections.discard(ws)


def create_app(engine: JarvisEngine | None = None, start_background_tasks: bool = True) -> FastAPI:
    """Create and wire the FastAPI application around a JarvisEngine instance."""
    jarvis_engine = engine or JarvisEngine()
    ws_manager = ConnectionManager()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async def _forward_event(ev: Event) -> None:
            await ws_manager.broadcast(ev.to_dict())

        unsub = jarvis_engine.event_bus.subscribe(None, _forward_event)
        await jarvis_engine.start(start_background_tasks=start_background_tasks)
        warmup_task: asyncio.Task | None = None
        if start_background_tasks and jarvis_engine.tts is not None:
            active_v = str(jarvis_engine.config.edge_tts_voice or "").strip()
            if active_v.startswith("piper:"):
                async def _warm_piper() -> None:
                    try:
                        await asyncio.sleep(0.4)
                        await jarvis_engine.tts.synthesize_audio_bytes("Ready.", voice_override=active_v)
                    except Exception:
                        pass
                warmup_task = asyncio.create_task(_warm_piper())
        try:
            yield
        finally:
            if warmup_task is not None and not warmup_task.done():
                warmup_task.cancel()
            unsub()
            await jarvis_engine.stop()

    app = FastAPI(
        title="J.A.R.V.I.S. AI Voice Control Assistant",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.engine = jarvis_engine
    app.state.ws_manager = ws_manager

    import inspect as _inspect

    cors_kwargs: dict[str, Any] = {
        "allow_origins": ["*"],
        "allow_methods": ["*"],
        "allow_headers": ["*"],
    }
    if "allow_private_network" in _inspect.signature(CORSMiddleware.__init__).parameters:
        cors_kwargs["allow_private_network"] = True
    app.add_middleware(CORSMiddleware, **cors_kwargs)

    @app.middleware("http")
    async def add_private_network_access_header(request, call_next):
        resp = await call_next(request)
        resp.headers["Access-Control-Allow-Private-Network"] = "true"
        resp.headers["Permissions-Policy"] = "camera=(self), microphone=(self), display-capture=(self)"
        return resp

    @app.middleware("http")
    async def no_cache_static(request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return response

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_hud() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="HUD frontend not found.")
        return FileResponse(index_path)

    # ------------------------------------------------------------------
    # Core Engine & Voice Control REST Endpoints
    # ------------------------------------------------------------------
    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        return jarvis_engine.get_status()

    @app.post("/api/command")
    async def run_command_api(req: CommandRequest) -> dict[str, Any]:
        return await jarvis_engine.handle_command(
            text=req.text,
            source=req.source,
            session_id=req.session_id,
            speak=req.speak,
            include_browser_audio=req.browser_audio,
        )

    @app.post("/api/confirm")
    async def confirm_action(req: ConfirmRequest) -> dict[str, Any]:
        return await jarvis_engine.resolve_confirmation(req.token, req.approved)

    @app.post("/api/interrupt")
    async def interrupt_speech() -> dict[str, Any]:
        jarvis_engine.tts.stop()
        return {"ok": True, "message": "Speech interrupted."}

    @app.post("/api/voice/local")
    async def control_local_voice(req: LocalVoiceRequest) -> dict[str, Any]:
        if req.action == "start":
            return await jarvis_engine.start_local_voice_loop(require_wake_word=req.require_wake_word)
        if req.action == "stop":
            return await jarvis_engine.stop_local_voice_loop()
        return await jarvis_engine.listen_once()

    # ------------------------------------------------------------------
    # Skills, History, Notes, Tasks, Reminders, Memory/RAG, Audit, Settings
    # ------------------------------------------------------------------
    @app.get("/api/skills")
    async def list_skills() -> dict[str, Any]:
        return {"skills": [s.to_public_dict() for s in jarvis_engine.registry.list_skills()]}

    @app.post("/api/skills/{name}/toggle")
    async def toggle_skill(name: str, req: ToggleSkillRequest) -> dict[str, Any]:
        if not jarvis_engine.registry.set_enabled(name, req.enabled):
            raise HTTPException(status_code=404, detail=f"Skill '{name}' not found.")
        return {"ok": True, "name": name, "enabled": req.enabled}

    @app.get("/api/history")
    async def get_history(session_id: str = "main", limit: int = 40) -> dict[str, Any]:
        return {"messages": jarvis_engine.db.get_recent_messages(session_id, limit=limit)}

    @app.delete("/api/history")
    async def clear_history(session_id: str = "main") -> dict[str, Any]:
        deleted = jarvis_engine.db.clear_session(session_id)
        return {"ok": True, "deleted": deleted}

    @app.get("/api/notes")
    async def list_notes(q: str = "") -> dict[str, Any]:
        return {"notes": jarvis_engine.db.list_notes(query=q)}

    @app.post("/api/notes")
    async def create_note(req: NoteCreateRequest) -> dict[str, Any]:
        title = req.title.strip() or req.content.strip()[:45]
        return {"note": jarvis_engine.db.add_note(title=title, content=req.content, tags=req.tags)}

    @app.delete("/api/notes/{note_id}")
    async def delete_note(note_id: int) -> dict[str, Any]:
        return {"ok": jarvis_engine.db.delete_note(note_id)}

    @app.get("/api/tasks")
    async def list_tasks() -> dict[str, Any]:
        return {"tasks": jarvis_engine.db.list_tasks(include_completed=True)}

    @app.post("/api/tasks")
    async def create_task(req: TaskCreateRequest) -> dict[str, Any]:
        return {"task": jarvis_engine.db.add_task(title=req.title, priority=req.priority)}

    @app.post("/api/tasks/{task_id}/complete")
    async def complete_task(task_id: int) -> dict[str, Any]:
        return {"ok": jarvis_engine.db.complete_task(task_id)}

    @app.delete("/api/tasks/{task_id}")
    async def delete_task(task_id: int) -> dict[str, Any]:
        return {"ok": jarvis_engine.db.delete_task(task_id)}

    @app.get("/api/reminders")
    async def list_reminders() -> dict[str, Any]:
        return {"reminders": jarvis_engine.db.list_reminders(status="pending")}

    @app.delete("/api/reminders/{reminder_id}")
    async def cancel_reminder(reminder_id: int) -> dict[str, Any]:
        return {"ok": jarvis_engine.db.cancel_reminder(reminder_id)}

    @app.get("/api/memories")
    async def list_memories(namespace: str | None = None) -> dict[str, Any]:
        return {
            "memories": jarvis_engine.vector_store.list_memories(namespace=namespace),
            "stats": jarvis_engine.db.memory_stats(),
        }

    @app.post("/api/memories")
    async def add_memory(req: MemoryCreateRequest) -> dict[str, Any]:
        item = jarvis_engine.vector_store.add_memory(content=req.content, namespace=req.namespace, source="hud")
        return {"memory": item}

    @app.post("/api/memories/ingest")
    async def ingest_knowledge() -> dict[str, Any]:
        summary = await asyncio.to_thread(
            jarvis_engine.vector_store.ingest_directory, jarvis_engine.config.knowledge_dir
        )
        return {"ok": True, **summary}

    @app.delete("/api/memories/{memory_id}")
    async def delete_memory(memory_id: int) -> dict[str, Any]:
        return {"ok": jarvis_engine.vector_store.delete_memory(memory_id)}

    @app.get("/api/audit")
    async def get_audit_logs(limit: int = 40) -> dict[str, Any]:
        return {"logs": jarvis_engine.db.list_audit_logs(limit=limit)}

    @app.get("/api/llm/status")
    async def get_llm_status() -> dict[str, Any]:
        return await jarvis_engine.llm_diagnostics()

    @app.post("/api/llm/configure")
    async def configure_llm_api(req: LLMConfigureRequest) -> dict[str, Any]:
        return await jarvis_engine.configure_llm(req.model_dump())

    @app.get("/api/mcp/servers")
    async def get_mcp_servers() -> dict[str, Any]:
        return jarvis_engine.mcp.status()

    @app.post("/api/mcp/servers")
    async def add_mcp_server(req: MCPServerCreateRequest) -> dict[str, Any]:
        jarvis_engine.mcp.add_server(
            MCPServerConfig(
                name=req.name.strip(),
                transport=req.transport,
                url=req.url.strip(),
                command=req.command.strip(),
                args=req.args,
            )
        )
        disc = await jarvis_engine.mcp.discover_and_register(jarvis_engine.registry)
        return {"ok": True, "discovery": disc, "mcp": jarvis_engine.mcp.status()}

    @app.delete("/api/mcp/servers/{name}")
    async def delete_mcp_server(name: str) -> dict[str, Any]:
        return {"ok": jarvis_engine.mcp.remove_server(name), "mcp": jarvis_engine.mcp.status()}

    @app.post("/api/turn/check")
    async def check_turn_endpoint(req: TurnCheckRequest) -> dict[str, Any]:
        return jarvis_engine.turn_detector.evaluate(req.transcript, req.silence_ms, req.vad_active).to_dict()

    @app.post("/api/proactive/check")
    async def trigger_proactive_check() -> dict[str, Any]:
        alerts = await jarvis_engine.proactive.check_once()
        return {"ok": True, "alerts": alerts}

    @app.get("/api/vision/opencv/status")
    async def get_opencv_status() -> dict[str, Any]:
        from jarvis.skills.vision import opencv_status

        return {"ok": True, "opencv": opencv_status()}

    @app.post("/api/vision/opencv/capture")
    async def capture_opencv_camera_frame() -> dict[str, Any]:
        from jarvis.skills.vision import capture_webcam_jpeg, opencv_status

        cap = await asyncio.to_thread(capture_webcam_jpeg, jarvis_engine.config.captures_dir)
        if cap is None:
            return {"ok": False, "error": "No native OpenCV webcam accessible.", "opencv": opencv_status()}
        snap_path, b64 = cap
        return {
            "ok": True,
            "path": str(snap_path),
            "image_base64": f"data:image/jpeg;base64,{b64}",
            "opencv": opencv_status(),
        }

    @app.post("/api/vision/analyze")
    async def analyze_browser_vision_frame(req: VisionFrameRequest) -> dict[str, Any]:
        import time as _time
        from jarvis.ai.providers import FreeOpenAIProvider, GeminiProvider, OllamaProvider, resolve_llm_provider
        from jarvis.ai.supervisor import detect_language_style
        from jarvis.skills.vision import enhance_frame_opencv

        is_camera = (req.source or "camera").strip().lower() != "screen"
        skill_name = "analyze_camera" if is_camera else "analyze_screen"
        prefix = "vision_cam" if is_camera else "vision_screen"

        raw_b64 = req.image_base64.split(",", 1)[-1].strip()
        cv_info: dict[str, Any] = {"opencv_active": False, "enhanced": False, "face_count": 0, "smile_detected": False}
        snap_path = jarvis_engine.config.captures_dir / f"{prefix}_{_time.strftime('%Y%m%d_%H%M%S')}.jpg"
        try:
            raw_bytes = base64.b64decode(raw_b64)
            enhanced_bytes, cv_info = await asyncio.to_thread(
                enhance_frame_opencv, raw_bytes, enhance_low_light=is_camera
            )
            if enhanced_bytes and enhanced_bytes != raw_bytes:
                raw_b64 = base64.b64encode(enhanced_bytes).decode("ascii")
            jarvis_engine.config.captures_dir.mkdir(parents=True, exist_ok=True)
            snap_path.write_bytes(enhanced_bytes or raw_bytes)
        except Exception:
            pass

        detected = [str(o).strip() for o in (req.detected_objects or []) if str(o).strip()][:12]
        if cv_info.get("face_count", 0) > 0 and not any(o.lower() == "person" for o in detected):
            detected.insert(0, "person")
        scene_summary = (req.scene_summary or "").strip()
        if cv_info.get("smile_detected") and "smiling" not in scene_summary.lower():
            scene_summary = f"{scene_summary}; OpenCV smile detected".strip("; ")
        lang_hint = (req.language or "").strip().lower()
        detected_lang = detect_language_style(req.question)
        if lang_hint not in ("hindi", "hinglish", "english"):
            lang_hint = detected_lang
        elif detected_lang in ("hindi", "hinglish"):
            lang_hint = detected_lang

        lang_rule = {
            "hindi": "Respond naturally in Hindi (Devanagari) in 1-2 short, conversational sentences.",
            "hinglish": "Respond naturally in friendly Hinglish in 1-2 short, conversational sentences.",
        }.get(lang_hint, "Respond naturally in clear English in 1-2 short, conversational sentences.")

        provider = resolve_llm_provider(jarvis_engine.config)
        if isinstance(provider, OllamaProvider) and not await provider.is_available():
            provider = None

        ollama_is_vision = False
        if isinstance(provider, OllamaProvider):
            m_low = (provider.model or "").lower()
            ollama_is_vision = any(
                tag in m_low
                for tag in ("llava", "bakllava", "moondream", "vision", "minicpm-v", "qwen2-vl", "qwen2.5vl", "pixtral", "gemma3")
            )

        supports_image_vision = (
            provider is not None
            and not isinstance(provider, FreeOpenAIProvider)
            and (not isinstance(provider, OllamaProvider) or ollama_is_vision)
        )
        reply = ""
        prov_label, mod_label = "vision", "live-camera" if is_camera else "browser-capture"

        if supports_image_vision and provider is not None:
            sensor_ctx = ""
            if detected or scene_summary:
                sensor_ctx = f"\nLive sensor hints: objects={', '.join(detected) or 'none'}; {scene_summary}"
            vision_prompt = (
                f"You are J.A.R.V.I.S. looking live through the user's {'OpenCV-enhanced webcam camera' if is_camera else 'screen'}.\n"
                f"User asks: {req.question}{sensor_ctx}\n"
                f"{lang_rule} Speak directly to the user ('you' / 'aap') without robotic filler."
            )
            try:
                if isinstance(provider, GeminiProvider):
                    recent_hist = jarvis_engine.db.get_recent_messages(jarvis_engine.default_session_id, limit=4)
                    resp = await provider.chat_with_image(
                        prompt=vision_prompt,
                        image_b64=raw_b64,
                        mime_type=req.mime_type,
                        history=recent_hist,
                    )
                else:
                    resp = await provider.chat_with_image(
                        prompt=vision_prompt,
                        image_b64=raw_b64,
                        mime_type=req.mime_type,
                    )
                reply = (resp.text or "").strip()
                if reply:
                    prov_label, mod_label = resp.provider, resp.model
            except Exception as exc:
                if not detected and not scene_summary:
                    reply = f"I captured the {'camera' if is_camera else 'screen'} frame, but the vision model hit an error: {exc}"
                    prov_label, mod_label = "vision", "error"

        # Zero-API-key live camera/screen understanding using COCO-SSD detections + live pixel scene analysis
        if not reply and (detected or scene_summary):
            if isinstance(provider, FreeOpenAIProvider):
                try:
                    obs_lines = []
                    if detected:
                        obs_lines.append(f"Detected objects in view: {', '.join(detected)}")
                    if scene_summary:
                        obs_lines.append(f"Scene details: {scene_summary}")
                    sys_prompt = (
                        f"You are J.A.R.V.I.S., a warm futuristic AI assistant actively seeing through the user's "
                        f"{'live camera' if is_camera else 'shared screen'}. "
                        f"Answer ONLY from the real live visual sensor observations provided — never invent unseen details. "
                        f"{lang_rule}"
                    )
                    user_obs = "Live visual observation:\n" + "\n".join(obs_lines) + f"\n\nUser asks: {req.question}"
                    resp = await asyncio.wait_for(
                        provider.chat(
                            messages=[{"role": "user", "content": user_obs}],
                            system_prompt=sys_prompt,
                            openai_tools=[],
                            gemini_declarations=[],
                            temperature=0.45,
                        ),
                        timeout=3.5,
                    )
                    if resp.text and resp.text.strip():
                        reply = resp.text.strip()
                        prov_label, mod_label = f"vision+{resp.provider}", "coco-ssd"
                except Exception:
                    reply = ""

            if not reply:
                has_person = any(o.lower() == "person" for o in detected)
                non_person = [o for o in detected if o.lower() != "person"]
                obj_text = ", ".join(non_person[:5])
                if lang_hint == "hindi":
                    if has_person and obj_text:
                        reply = f"जी, मैं आपको कैमरे में साफ़ देख पा रहा हूँ, और आपके पास {obj_text} भी दिख रहा है।"
                    elif has_person:
                        reply = "जी, मैं आपको लाइव कैमरे में साफ़ देख पा रहा हूँ!" + (f" {scene_summary}" if scene_summary else "")
                    elif obj_text:
                        reply = f"मुझे कैमरे में {obj_text} दिखाई दे रहा है।"
                    else:
                        reply = f"कैमरा लाइव है! {scene_summary}"
                elif lang_hint == "hinglish":
                    if has_person and obj_text:
                        reply = f"Haan, main aapko camera mein clearly dekh pa raha hoon, aur aapke saath {obj_text} bhi dikh raha hai!"
                    elif has_person:
                        reply = "Haan, main aapko live camera mein clearly dekh pa raha hoon!" + (f" {scene_summary}" if scene_summary else "")
                    elif obj_text:
                        reply = f"Mujhe live camera mein {obj_text} dikh raha hai."
                    else:
                        reply = f"Camera live hai! {scene_summary}"
                else:
                    if has_person and obj_text:
                        reply = f"I can see you clearly on camera along with {obj_text}." + (f" {scene_summary}" if scene_summary else "")
                    elif has_person:
                        reply = "I can see you clearly right in front of the camera!" + (f" {scene_summary}" if scene_summary else "")
                    elif obj_text:
                        reply = f"Through your {'camera' if is_camera else 'screen'}, I can see {obj_text}." + (f" {scene_summary}" if scene_summary else "")
                    else:
                        reply = f"Your {'camera' if is_camera else 'screen'} feed is live — {scene_summary}"
                prov_label, mod_label = "vision", "coco-ssd-local"

        if not reply:
            if is_camera:
                reply = (
                    "Your live camera feed is active and I captured a frame! "
                    "Hold something up to the lens or connect Gemini Vision in AI Brain for deep scene reading."
                )
            else:
                reply = (
                    f"Captured your screen frame cleanly ({snap_path.name}). "
                    "Connect Gemini, OpenAI, or Ollama Vision in the AI Brain panel at top-right so I can read and explain what's on your screen!"
                )
            prov_label, mod_label = "vision", "browser-capture"

        expr = "smiling" if (is_camera and (any(o.lower() == "person" for o in detected) or "see you" in reply.lower())) else "thinking"
        audio_b64 = await jarvis_engine._deliver_reply(
            text=reply,
            session_id=jarvis_engine.default_session_id,
            provider=prov_label,
            model=mod_label,
            tool_events=[
                {
                    "skill": skill_name,
                    "arguments": {"question": req.question, "source": "camera" if is_camera else "screen"},
                    "result": {
                        "ok": True,
                        "message": reply,
                        "data": {
                            "path": str(snap_path),
                            "resolution": "LIVE CAM" if is_camera else "BROWSER",
                            "vision_provider": f"{prov_label}/{mod_label}",
                            "detected_objects": detected,
                        },
                    },
                }
            ],
            speak=req.speak,
            include_browser_audio=True,
            expression=expr,
        )
        return {
            "ok": True,
            "reply": reply,
            "path": str(snap_path),
            "provider": prov_label,
            "model": mod_label,
            "source": "camera" if is_camera else "screen",
            "detected_objects": detected,
            "opencv": cv_info,
            "expression": expr,
            "audio_base64": audio_b64,
        }

    @app.get("/api/voices")
    async def list_voices_api(refresh: bool = False) -> dict[str, Any]:
        voices = await jarvis_engine.tts.list_all_voices(refresh=refresh)
        active = "cloned" if jarvis_engine.config.cloned_voice_enabled else jarvis_engine.config.edge_tts_voice
        return {
            "voices": voices,
            "total": len(voices),
            "active_voice": active,
            "edge_tts_voice": jarvis_engine.config.edge_tts_voice,
            "hindi_tts_voice": jarvis_engine.config.hindi_tts_voice,
            "rate": jarvis_engine.config.edge_tts_rate,
            "pitch": jarvis_engine.config.edge_tts_pitch,
            "tts_engine": jarvis_engine.tts.active_engine_name(),
        }

    @app.post("/api/voices/preview")
    async def preview_voice_api(req: VoicePreviewRequest) -> dict[str, Any]:
        return await jarvis_engine.tts.preview_voice(
            voice_id=req.voice.strip(),
            text=req.text,
            rate=req.rate,
            pitch=req.pitch,
        )

    @app.post("/api/voices/select")
    async def select_voice_api(req: VoiceSelectRequest) -> dict[str, Any]:
        vid = req.voice.strip()
        updates: dict[str, Any] = {}
        if vid == "cloned":
            updates["cloned_voice_enabled"] = True
            updates["edge_tts_voice"] = "en-IN-PrabhatNeural"
        else:
            updates["cloned_voice_enabled"] = False
            updates["edge_tts_voice"] = vid
            # If user explicitly chooses a Hindi voice (Edge, Piper, Kokoro, or Google India), sync hindi_tts_voice too
            if vid.lower().startswith(("hi-", "piper:hi_", "kokoro:hm_", "kokoro:hf_", "gtts:hi")):
                updates["hindi_tts_voice"] = vid
        if req.rate is not None:
            updates["edge_tts_rate"] = req.rate.strip()
        if req.pitch is not None:
            updates["edge_tts_pitch"] = req.pitch.strip()
        applied = jarvis_engine.update_settings(updates)
        await jarvis_engine.event_bus.publish(
            EventType.SETTINGS_UPDATED,
            {"applied": applied, "status": jarvis_engine.get_status()},
            source="voice_studio",
        )
        voices = await jarvis_engine.tts.list_all_voices()
        meta = next((v for v in voices if v["id"] == vid), None)
        label = str(meta["name"]) if meta else vid
        is_hi_voice = vid.lower().startswith(("hi-", "piper:hi_", "kokoro:hm_", "kokoro:hf_", "gtts:hi"))
        confirm_text = (
            f"बहुत बढ़िया! अब मैं {label} की आवाज़ में बात करूँगा।"
            if is_hi_voice
            else f"Awesome! I will keep {label}'s voice as my favourite voice from now on."
        )
        audio_payload: dict[str, Any] = {"audio_base64": None, "mime": "audio/mpeg", "visemes": []}
        if req.speak_confirmation:
            audio_payload = await jarvis_engine.tts.synthesize_speech_with_visemes(
                confirm_text,
                expression="happy",
                voice_override=vid,
            )
        return {
            "ok": True,
            "active_voice": vid,
            "name": label,
            "rate": jarvis_engine.config.edge_tts_rate,
            "pitch": jarvis_engine.config.edge_tts_pitch,
            "text": confirm_text,
            **audio_payload,
        }

    @app.post("/api/settings")
    async def update_settings(updates: dict[str, Any]) -> dict[str, Any]:
        applied = jarvis_engine.update_settings(updates)
        await jarvis_engine.event_bus.publish(
            EventType.SETTINGS_UPDATED,
            {"applied": applied, "status": jarvis_engine.get_status()},
            source="settings",
        )
        return {"ok": True, "applied": applied, "status": jarvis_engine.get_status()}

    # ------------------------------------------------------------------
    # Real-Time Bidirectional WebSocket HUD Stream
    # ------------------------------------------------------------------
    @app.websocket("/ws")
    async def websocket_hud(ws: WebSocket) -> None:
        await ws_manager.connect(ws)
        try:
            hello_payload = {**jarvis_engine.get_status(), "ui_version": 48}
            await ws.send_text(json.dumps({"type": "hello", "payload": hello_payload}, ensure_ascii=False, default=str))
            while True:
                msg = await ws.receive_json()
                mtype = str(msg.get("type", "")).lower()

                if mtype == "ping":
                    await ws.send_json({"type": "pong"})
                elif mtype == "command":
                    text = str(msg.get("text", "")).strip()
                    if text:
                        asyncio.create_task(
                            jarvis_engine.handle_command(
                                text=text,
                                source=str(msg.get("source", "web_voice")),
                                speak=msg.get("speak"),
                                include_browser_audio=bool(msg.get("browser_audio", False)),
                            )
                        )
                elif mtype == "audio_pcm":
                    b64 = str(msg.get("pcm16_base64", "")).strip()
                    sr_val = int(msg.get("sample_rate", 16000))
                    if b64:
                        pcm_bytes = base64.b64decode(b64)
                        asyncio.create_task(
                            jarvis_engine.handle_audio_pcm(
                                pcm16_bytes=pcm_bytes,
                                sample_rate=sr_val,
                                speak=bool(msg.get("speak", True)),
                                include_browser_audio=bool(msg.get("browser_audio", True)),
                            )
                        )
                elif mtype == "interrupt":
                    jarvis_engine.tts.stop()
                elif mtype == "open_url_os":
                    url = str(msg.get("url", "")).strip()
                    if url.startswith(("http://", "https://")):
                        await asyncio.to_thread(open_url_on_os, url)
                elif mtype == "turn_check":
                    decision = jarvis_engine.turn_detector.evaluate(
                        str(msg.get("transcript", "")),
                        int(msg.get("silence_ms", 0)),
                        bool(msg.get("vad_active", False)),
                    )
                    await ws.send_json({"type": "turn_decision", "payload": decision.to_dict()})
                elif mtype == "confirm":
                    token = str(msg.get("token", ""))
                    approved = bool(msg.get("approved", False))
                    asyncio.create_task(jarvis_engine.resolve_confirmation(token, approved))
                elif mtype == "voice_local":
                    action = str(msg.get("action", "stop"))
                    if action == "start":
                        res = await jarvis_engine.start_local_voice_loop(
                            require_wake_word=bool(msg.get("require_wake_word", True))
                        )
                    elif action == "once":
                        res = await jarvis_engine.listen_once()
                    else:
                        res = await jarvis_engine.stop_local_voice_loop()
                    await ws.send_json({"type": "local_voice_status", "payload": res})
        except WebSocketDisconnect:
            ws_manager.disconnect(ws)
        except Exception as exc:
            logger.debug("WebSocket disconnected: %s", exc)
            ws_manager.disconnect(ws)

    return app
