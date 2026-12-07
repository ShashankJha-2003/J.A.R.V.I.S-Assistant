/* J.A.R.V.I.S. Real-Time Expressive 360° Avatar + Direct Real-Video Talking Lips
 * - All 10 expressions active while listening, thinking, and talking (plus manual preview strip).
 * - Face & lips stay 100% static on Neutral standby AND throughout all 360° manual rotation.
 * - ONLY when J.A.R.V.I.S. is actively speaking, plays the exact chronological 30fps real-video
 *   mouth motion from `talking me.mp4` composited cleanly into the lower-face over any active expression
 *   (zero double-chin, zero seam, zero synthetic viseme jumping).
 */

(() => {
  const $ = (id) => document.getElementById(id);
  const canvas = $("avatarCanvas");
  const ctx = canvas.getContext("2d");

  const ASSET_VER = "48";
  const DEFAULT_VOICE_ID = "piper:hi_IN-pratham-medium";
  const STATIC_VOICE_KEY = "jarvis_static_voice_uri_v42";
  const STATIC_GEMINI_KEY_STORAGE = "jarvis_browser_gemini_key";
  const STATIC_GEMINI_MODEL_STORAGE = "jarvis_browser_gemini_model";
  const voiceDebug = (window.__JARVIS_VOICE_DEBUG__ = {
    activeVoice: DEFAULT_VOICE_ID,
    lastVoiceId: null,
    lastSource: null,
    lastMime: null,
    lastBlobSize: 0,
    lastError: null,
    playbackEngine: null,
    audioCtxState: null,
    decodedDuration: 0,
    outputPeak: 0,
    outputRms: 0,
    audibleConfirmed: false,
    studioMastered: false,
    playCount: 0,
    fallbackCount: 0,
  });
  const TURNTABLE_COUNT = 72;
  const IS_STATIC_DEMO =
    Boolean(window.JARVIS_STATIC_MODE) ||
    /github\.io$/i.test(location.hostname) ||
    location.protocol === "file:";
  const ASSET_BASE = IS_STATIC_DEMO ? "./" : "/static/";

  const EXPRESSIONS = [
    "neutral",
    "listening",
    "thinking",
    "smiling",
    "happy",
    "laughing",
    "serious",
    "sad",
    "angry",
    "surprised",
  ];

  const MOOD_PROFILE = {
    neutral: { hex: "#22d3ee", rgb: "34, 211, 238", tint: "rgba(0,0,0,0)", dur: 420, tilt: 0.000, zoom: 1.000, driftX: 0.0, driftY: 0.0 },
    listening: { hex: "#38bdf8", rgb: "56, 189, 248", tint: "rgba(56,189,248,0.018)", dur: 380, tilt: 0.004, zoom: 1.008, driftX: 0.6, driftY: -0.8 },
    thinking: { hex: "#a78bfa", rgb: "167, 139, 250", tint: "rgba(139,92,246,0.03)", dur: 480, tilt: -0.008, zoom: 1.004, driftX: -1.1, driftY: -1.3 },
    smiling: { hex: "#34d399", rgb: "52, 211, 153", tint: "rgba(52,211,153,0.018)", dur: 400, tilt: 0.003, zoom: 1.007, driftX: 0.4, driftY: -0.6 },
    happy: { hex: "#fbbf24", rgb: "251, 191, 36", tint: "rgba(251,191,36,0.025)", dur: 360, tilt: 0.006, zoom: 1.012, driftX: 0.5, driftY: -1.2 },
    laughing: { hex: "#f59e0b", rgb: "245, 158, 11", tint: "rgba(245,158,11,0.035)", dur: 320, tilt: 0.008, zoom: 1.014, driftX: 0.4, driftY: -1.8 },
    serious: { hex: "#94a3b8", rgb: "148, 163, 184", tint: "rgba(15,23,42,0.065)", dur: 460, tilt: 0.000, zoom: 1.012, driftX: 0.0, driftY: 0.3 },
    sad: { hex: "#60a5fa", rgb: "96, 165, 250", tint: "rgba(30,58,138,0.08)", dur: 560, tilt: 0.007, zoom: 0.996, driftX: -0.5, driftY: 1.8 },
    angry: { hex: "#ef4444", rgb: "239, 68, 68", tint: "rgba(185,28,28,0.06)", dur: 380, tilt: -0.005, zoom: 1.016, driftX: 0.0, driftY: 0.6 },
    surprised: { hex: "#e879f9", rgb: "232, 121, 249", tint: "rgba(217,70,239,0.025)", dur: 240, tilt: -0.004, zoom: 1.018, driftX: 0.0, driftY: -1.8 },
  };

  const DEFAULT_MOUTH_MANIFEST = {
    version: 15,
    fps: 30,
    baseWidth: 600,
    baseHeight: 848,
    crop: { x: 190, y: 358, w: 220, h: 174 },
    frames: [
      8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
      284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301,
    ],
    reel: [
      284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301,
      8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 22, 19, 16, 14, 12, 10, 8,
    ],
    closedFrame: 8,
  };

  // Offscreen compositing buffers
  const portraitCanvas = document.createElement("canvas");
  const portraitCtx = portraitCanvas.getContext("2d");
  const splitCanvas = document.createElement("canvas");
  const splitCtx = splitCanvas.getContext("2d");
  const lowerFaceCanvas = document.createElement("canvas");
  const lowerFaceCtx = lowerFaceCanvas.getContext("2d");
  const mouthCanvas = document.createElement("canvas");
  const mouthCtx = mouthCanvas.getContext("2d");
  const blinkCanvas = document.createElement("canvas");
  const blinkCtx = blinkCanvas.getContext("2d");

  // =========================================================================
  // 1. Math Utilities: Critically-Damped Spring + Smoothstep + Organic Noise
  // =========================================================================
  function smoothstep(x) {
    const t = Math.max(0, Math.min(1, x));
    return t * t * (3 - 2 * t);
  }

  function smootherstep(x) {
    const t = Math.max(0, Math.min(1, x));
    return t * t * t * (t * (t * 6 - 15) + 10);
  }

  function springStep(obj, key, target, smoothTime, dt) {
    const st = Math.max(0.001, smoothTime);
    const omega = 2.0 / st;
    const x = omega * dt;
    const exp = 1.0 / (1.0 + x + 0.48 * x * x + 0.235 * x * x * x);
    const change = obj[key] - target;
    const vKey = key + "Vel";
    const vel = obj[vKey] || 0;
    const temp = (vel + omega * change) * dt;
    obj[vKey] = (vel - omega * temp) * exp;
    obj[key] = target + (change + temp) * exp;
    return obj[key];
  }

  function organicNoise(t, seed = 0) {
    return (
      Math.sin(t * 0.71 + seed) * 0.50 +
      Math.sin(t * 1.63 + seed * 2.1) * 0.32 +
      Math.sin(t * 2.89 + seed * 0.7) * 0.18
    );
  }

  // =========================================================================
  // 2. Avatar State (All 10 Expressions + Static Neutral 360° + Video Lips)
  // =========================================================================
  const avatar = {
    images: {},
    loaded: {},
    turntable: new Array(TURNTABLE_COUNT).fill(null),
    turntableLoaded: 0,

    // Exact chronological 30fps video mouth frames from talking me.mp4
    mouthManifest: DEFAULT_MOUTH_MANIFEST,
    mouthSprites: {},
    mouthLoadedCount: 0,

    // Visual UI Mode: 'face' | 'orb' | 'halo' | 'pill'
    uiMode: "face",
    labBgEnabled: true,
    parallax: {
      targetX: 0,
      targetY: 0,
      bgX: 0, bgXVel: 0,
      bgY: 0, bgYVel: 0,
      fgX: 0, fgXVel: 0,
      fgY: 0, fgYVel: 0,
    },
    cardTimer: null,
    lastOpenedUrl: "",
    lastOpenedAt: 0,

    // Manual 360° Turntable Rotation (100% static closed neutral across all 72 angles)
    targetAngleDeg: 0,
    angleDeg: 0,
    angleVel: 0,
    isDragging: false,
    dragStartX: 0,
    dragLastX: 0,
    dragMovedPx: 0,

    // Clean 2-state expression transition
    prevExpr: "neutral",
    targetExpr: "neutral",
    transStart: 0,
    transDur: 420,
    exprHoldUntil: 0,

    // Runtime voice & WebSocket
    state: "idle",
    ws: null,
    connected: false,
    speakEnabled: true,
    handsFree: false,
    pttActive: false,
    localVoiceActive: false,
    pausedForSpeech: false,
    pendingToken: null,
    recognition: null,
    audioCtx: null,
    audioUnlocked: false,
    micAnalyser: null,
    ttsAnalyser: null,
    activeAudioEl: null,
    activeBufferSource: null,
    speechSeq: 0,
    pendingAudioReplay: null,
    freqBins: new Uint8Array(64),
    timeBuf: new Uint8Array(256),
    agcPeakRms: 0.16,

    // Direct 30fps real-video playback state (ONLY moves while AI is actively speaking!)
    videoLips: {
      reelPos: 0,       // continuous frame index inside manifest.reel (advances at exact 30 FPS)
      mix: 0,           // 0 = pure expression/neutral, 1 = upper expression + real-video talking lower-face
      silenceSec: 0,    // brief hold across tiny inter-syllable dips before closing on real pauses
    },

    anim: {
      tilt: 0, tiltVel: 0,
      zoom: 1, zoomVel: 0,
      x: 0, xVel: 0,
      y: 0, yVel: 0,
      nod: 0, nodVel: 0,
      audioLevel: 0, audioLevelVel: 0,
    },

    // Natural eye blinking & micro-life (paused when idle static neutral or rotating)
    blinkAmount: 0,
    blinkStartAt: 0,
    blinkDur: 180,
    nextBlinkAt: performance.now() + 2800,
    doubleBlinkPending: false,
    laughEnergy: 0,
    userSpeakingSince: 0,
    userLastLoudAt: 0,
    nodTarget: 0,
    nodResetAt: 0,
    lastFrameAt: performance.now(),
    elapsedSec: 0,
    toolTimer: null,
    turnBuffer: "",
    turnTimer: null,
    turnSource: "ptt_voice",
    sttLang: "en-IN",
  };

  // Preload all 10 calibrated expressions + blinking
  [...EXPRESSIONS, "blinking"].forEach((name) => {
    const img = new Image();
    img.src = `${ASSET_BASE}avatar/${name}.jpg?v=${ASSET_VER}`;
    img.onload = () => {
      avatar.images[name] = img;
      avatar.loaded[name] = true;
    };
  });

  // Preload 72 closed-neutral 360° turntable frames in staggered low-priority batches
  // so high-priority voice audio & core expressions never queue behind 72 rotation frames!
  function loadTurntableFrame(i) {
    if (avatar.turntable[i]) return;
    const tImg = new Image();
    try { tImg.fetchPriority = "low"; } catch (_) { }
    tImg.src = `${ASSET_BASE}turntable/frame_${String(i).padStart(2, "0")}.jpg?v=${ASSET_VER}`;
    tImg.onload = () => {
      avatar.turntable[i] = tImg;
      avatar.turntableLoaded++;
    };
  }
  loadTurntableFrame(0);
  (function scheduleTurntableBatches() {
    let cursor = 1;
    function loadNextBatch() {
      const end = Math.min(TURNTABLE_COUNT, cursor + 8);
      for (; cursor < end; cursor++) loadTurntableFrame(cursor);
      if (cursor < TURNTABLE_COUNT) setTimeout(loadNextBatch, 260);
    }
    setTimeout(loadNextBatch, IS_STATIC_DEMO ? 1600 : 300);
  })();

  // Preload all 35 exact chronological 30fps video mouth frames from talking me.mp4
  function preloadMouthSprites(manifest) {
    avatar.mouthManifest = manifest || DEFAULT_MOUTH_MANIFEST;
    const frames = avatar.mouthManifest.frames || DEFAULT_MOUTH_MANIFEST.frames;
    let idx = 0;
    function batch() {
      const end = Math.min(frames.length, idx + 8);
      for (; idx < end; idx++) {
        const fi = frames[idx];
        if (avatar.mouthSprites[fi]) continue;
        const img = new Image();
        try { img.fetchPriority = "low"; } catch (_) { }
        img.src = `${ASSET_BASE}mouth_seq/f_${String(fi).padStart(3, "0")}.jpg?v=${ASSET_VER}`;
        img.onload = () => {
          avatar.mouthSprites[fi] = img;
          avatar.mouthLoadedCount++;
        };
      }
      if (idx < frames.length) setTimeout(batch, IS_STATIC_DEMO ? 180 : 60);
    }
    setTimeout(batch, IS_STATIC_DEMO ? 500 : 120);
  }

  preloadMouthSprites(DEFAULT_MOUTH_MANIFEST);
  fetch(`${ASSET_BASE}mouth_seq/manifest.json?v=${ASSET_VER}`)
    .then((r) => (r.ok ? r.json() : null))
    .then((m) => {
      if (m && Array.isArray(m.reel) && m.crop) preloadMouthSprites(m);
    })
    .catch(() => { });

  // =========================================================================
  // 3. Expression Transitions, Blinking & Conversational Nods
  // =========================================================================
  function triggerBlink(soft = false) {
    const now = performance.now();
    if (!avatar.loaded["blinking"] || avatar.blinkStartAt > 0) return;
    if (avatar.targetExpr === "laughing" || avatar.targetExpr === "surprised") return;
    avatar.blinkStartAt = now;
    avatar.blinkDur = soft ? 155 : 185;
  }

  function triggerNod(strength = 3.8, durationMs = 230) {
    avatar.nodTarget = strength;
    avatar.nodResetAt = performance.now() + durationMs;
  }

  function inferInterimExpression(text) {
    const low = (text || "").toLowerCase();
    if (!low.trim()) return null;
    if (/\b(haha|hehe|lol|funny|joke|hilarious|laugh)\b/.test(low)) return "laughing";
    if (/\b(angry|mad|furious|hate|stupid|frustrat|annoying|shut up)\b/.test(low)) return "angry";
    if (/\b(sad|lonely|cry|bad day|feel down|upset|sorry|depress|tired)\b/.test(low)) return "sad";
    if (/\b(wow|whoa|omg|no way|shock|unbelievable|surprise|really\?)\b/.test(low)) return "surprised";
    if (/\b(shutdown|restart|danger|warning|serious|urgent|security|lock)\b/.test(low)) return "serious";
    if (/\b(awesome|amazing|fantastic|great|love|congrats|happy|thank|thanks)\b/.test(low)) return "happy";
    if (/\b(hello|hi\b|hey\b|good morning|good evening|smile)\b/.test(low)) return "smiling";
    if (/\b(think|why|how does|explain|calculate|quantum|search)\b/.test(low)) return "thinking";
    return null;
  }

  function setExpression(expr, holdMs = 0) {
    if (!EXPRESSIONS.includes(expr)) expr = "neutral";
    const now = performance.now();
    if (holdMs > 0) avatar.exprHoldUntil = now + holdMs;

    if (expr !== avatar.targetExpr) {
      const oldExpr = avatar.targetExpr;
      avatar.prevExpr = oldExpr;
      avatar.targetExpr = expr;
      avatar.transStart = now;
      avatar.transDur = (MOOD_PROFILE[expr] || MOOD_PROFILE.neutral).dur;

      const isGazeShift = oldExpr === "thinking" || expr === "thinking";
      const isBigMoodJump =
        (oldExpr === "angry" || oldExpr === "sad" || oldExpr === "serious") &&
        (expr === "smiling" || expr === "happy" || expr === "neutral");
      if (isGazeShift || isBigMoodJump || Math.random() < 0.25) {
        triggerBlink(true);
      }
      if (expr === "laughing") avatar.laughEnergy = 1.0;
      if (expr === "smiling" || expr === "listening" || expr === "happy") {
        triggerNod(2.4, 200);
      }
    }

    $("exprLabel").textContent = expr.toUpperCase();
    document.querySelectorAll(".expr-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.expr === expr);
    });
  }

  function setState(newState) {
    avatar.state = newState || "idle";
    document.body.dataset.jarvisState = avatar.state;
    const labels = {
      idle: avatar.handsFree ? "HANDS-FREE READY" : "STANDBY",
      listening: "LISTENING...",
      processing: "THINKING...",
      executing: "EXECUTING...",
      speaking: "SPEAKING",
      awaiting_confirmation: "CONFIRM",
      error: "ALERT",
    };
    $("stateLabel").textContent = labels[avatar.state] || avatar.state.toUpperCase();
    $("btnTalk").classList.toggle("listening", avatar.pttActive || avatar.state === "listening");
  }

  // =========================================================================
  // 4. Direct Real-Video 30 FPS Mouth Playback + Expression/Rotation Physics
  // =========================================================================
  let vw = window.innerWidth;
  let vh = window.innerHeight;

  function resize() {
    vw = window.innerWidth;
    vh = window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(vw * dpr);
    canvas.height = Math.round(vh * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resize();
  window.addEventListener("resize", resize);

  function updatePhysics(now) {
    const dt = Math.min(0.05, Math.max(0.001, (now - avatar.lastFrameAt) / 1000));
    avatar.lastFrameAt = now;
    avatar.elapsedSec += dt;
    const t = avatar.elapsedSec;

    // 1. Manual 360° turntable rotation spring (100% static unless manually rotated)
    const rotSmooth = avatar.isDragging ? 0.045 : 0.14;
    springStep(avatar, "angleDeg", avatar.targetAngleDeg, rotSmooth, dt);

    const normDeg = ((avatar.angleDeg % 360) + 360) % 360;
    const distFromFront = Math.min(normDeg, 360 - normDeg);
    const resetBtn = $("btnResetAngle");
    if (resetBtn) {
      if (distFromFront > 3) {
        resetBtn.classList.remove("hidden");
        resetBtn.textContent = `⟲ ${Math.round(normDeg)}° Front`;
      } else {
        resetBtn.classList.add("hidden");
      }
    }

    // 2. Audio level & direct chronological real-video mouth playback (ONLY when speaking & facing front!)
    let tgtLevel = 0;
    let voiceSounding = false;
    const facingFront = distFromFront <= 4 && !avatar.isDragging;

    if (avatar.state === "speaking") {
      const hasRealAudio = !!(avatar.ttsAnalyser && avatar.activeAudioEl && !avatar.activeAudioEl.paused);
      if (hasRealAudio) {
        avatar.ttsAnalyser.getByteTimeDomainData(avatar.timeBuf);
        avatar.ttsAnalyser.getByteFrequencyData(avatar.freqBins);
        let sq = 0;
        for (let i = 0; i < avatar.timeBuf.length; i++) {
          const s = (avatar.timeBuf[i] - 128) / 128;
          sq += s * s;
        }
        const rms = Math.sqrt(sq / avatar.timeBuf.length);
        avatar.agcPeakRms = Math.max(0.12, avatar.agcPeakRms * Math.pow(0.72, dt), rms * 1.10);
        const rmsNorm = Math.min(1.0, Math.max(0.0, (rms / avatar.agcPeakRms - 0.05) / 0.85));
        tgtLevel = rmsNorm;
        voiceSounding = rmsNorm > 0.045;
      } else {
        tgtLevel = 0.62;
        voiceSounding = true;
        for (let i = 0; i < avatar.freqBins.length; i++) {
          avatar.freqBins[i] = Math.floor(Math.max(0, 120 + Math.sin(t * 9 + i * 0.45) * 35));
        }
      }
    } else if (avatar.micAnalyser && (avatar.handsFree || avatar.pttActive) && !avatar.pausedForSpeech) {
      avatar.micAnalyser.getByteFrequencyData(avatar.freqBins);
      let sum = 0;
      for (let i = 1; i < 24; i++) sum += avatar.freqBins[i];
      tgtLevel = Math.min(1, (sum / (23 * 255)) * 2.8);

      // Empathetic listening nod when user finishes a phrase
      if (tgtLevel > 0.18) {
        if (avatar.userSpeakingSince === 0) avatar.userSpeakingSince = now;
        avatar.userLastLoudAt = now;
      } else if (
        avatar.userSpeakingSince > 0 &&
        now - avatar.userLastLoudAt > 380 &&
        now - avatar.userSpeakingSince > 750
      ) {
        triggerNod(3.2, 220);
        avatar.userSpeakingSince = 0;
      }
    } else {
      for (let i = 0; i < avatar.freqBins.length; i++) {
        avatar.freqBins[i] = Math.floor(avatar.freqBins[i] * Math.pow(0.08, dt));
      }
    }

    const reel = avatar.mouthManifest.reel || DEFAULT_MOUTH_MANIFEST.reel;
    const fps = avatar.mouthManifest.fps || 30;

    if (avatar.state === "speaking" && facingFront) {
      if (voiceSounding) {
        avatar.videoLips.silenceSec = 0;
        avatar.videoLips.mix = Math.min(1.0, avatar.videoLips.mix + dt / 0.045);
        // Play exact chronological 30fps frames of `talking me.mp4` as-is!
        avatar.videoLips.reelPos = (avatar.videoLips.reelPos + dt * fps) % reel.length;
      } else {
        // Real pause/breath between sentences: hold briefly (110ms), then smoothly close lips
        avatar.videoLips.silenceSec += dt;
        if (avatar.videoLips.silenceSec > 0.11) {
          avatar.videoLips.mix = Math.max(0.0, avatar.videoLips.mix - dt / 0.070);
          if (avatar.videoLips.mix <= 0.005) avatar.videoLips.reelPos = 0;
        } else {
          avatar.videoLips.reelPos = (avatar.videoLips.reelPos + dt * fps * 0.6) % reel.length;
        }
      }
    } else {
      // Idle Neutral, listening, thinking, OR rotating: strictly ZERO lip movement!
      avatar.videoLips.silenceSec = 0;
      avatar.videoLips.mix = Math.max(0.0, avatar.videoLips.mix - dt / 0.055);
      if (avatar.videoLips.mix <= 0.005) avatar.videoLips.reelPos = 0;
    }

    springStep(avatar.anim, "audioLevel", tgtLevel, 0.075, dt);

    // 3. Relax expression smoothly back to Neutral after hold expires when idle
    if (avatar.state === "idle" && avatar.exprHoldUntil > 0 && now > avatar.exprHoldUntil) {
      avatar.exprHoldUntil = 0;
      setExpression(avatar.handsFree ? "listening" : "neutral", 0);
    }

    // 4. Normal Human Eye Blinking (active on Neutral standby AND across expressions; paused when rotated!)
    const isStaticNeutral = avatar.state === "idle" && avatar.targetExpr === "neutral";
    const canBlink =
      facingFront &&
      avatar.loaded["blinking"] &&
      avatar.targetExpr !== "laughing" &&
      avatar.targetExpr !== "surprised";
    if (canBlink && avatar.blinkStartAt === 0 && now >= avatar.nextBlinkAt) {
      avatar.blinkStartAt = now;
      avatar.blinkDur = 195 + Math.random() * 35; // ~210ms normal human blink
      avatar.doubleBlinkPending = Math.random() < 0.12;
    }
    if (avatar.blinkStartAt > 0) {
      const el = now - avatar.blinkStartAt;
      const dur = avatar.blinkDur;
      if (el >= dur || !facingFront) {
        avatar.blinkAmount = 0;
        avatar.blinkStartAt = 0;
        if (avatar.doubleBlinkPending && facingFront) {
          avatar.doubleBlinkPending = false;
          avatar.nextBlinkAt = now + 140;
        } else {
          avatar.nextBlinkAt = now + 2600 + Math.random() * 3000;
        }
      } else {
        const u = el / dur;
        // Asymmetric real-human eyelid curve: brisk 30% drop -> 12% full shut hold -> smooth 58% lift
        if (u < 0.30) {
          avatar.blinkAmount = smootherstep(u / 0.30);
        } else if (u < 0.42) {
          avatar.blinkAmount = 1.0;
        } else {
          avatar.blinkAmount = smootherstep(1.0 - (u - 0.42) / 0.58);
        }
      }
    } else {
      avatar.blinkAmount = 0;
    }

    // 5. Normal Upright Human Posture + Calm Breathing & Subtle Micro-Life
    // Active across all front-facing states (including Neutral standby) for natural living presence;
    // smoothly zeroed during 360° manual rotation so turntable stays rock-solid & closed-lip static.
    const prof = MOOD_PROFILE[avatar.targetExpr] || MOOD_PROFILE.neutral;
    const frontFactor = smoothstep(1 - Math.min(1, distFromFront / 12));
    const postureFactor = avatar.isDragging ? 0 : frontFactor;

    // Natural calm resting human breathing (~14 breaths/min: gentle inhale rise + chest-fill expansion)
    const breathPhase = t * 1.45;
    const breathWave = Math.sin(breathPhase) * 0.72 + Math.sin(breathPhase * 2.0 - 0.9) * 0.20;
    const breathY = -breathWave * 1.85;
    const breathZoom = breathWave * 0.0032;

    // Subtle relaxed upright human posture balance (micro-drift only, never awkward sideways lean)
    const swayX = organicNoise(t * 0.42, 0.4) * 1.25;
    const swayTilt = organicNoise(t * 0.36, 2.7) * 0.0036;

    const speakTilt =
      avatar.state === "speaking"
        ? organicNoise(t * 1.85, 5.1) * (0.0045 + avatar.anim.audioLevel * 0.008)
        : 0;
    const speakLift =
      avatar.state === "speaking"
        ? -avatar.anim.audioLevel * 1.2 + organicNoise(t * 2.2, 3.3) * avatar.anim.audioLevel * 1.0
        : 0;

    avatar.laughEnergy = Math.max(0, avatar.laughEnergy - dt * 0.32);
    const laughMotion =
      avatar.targetExpr === "laughing"
        ? -Math.abs(Math.sin(t * 8.2)) * (0.8 + avatar.laughEnergy * 2.6 + avatar.anim.audioLevel * 1.5)
        : 0;

    if (avatar.nodResetAt > 0 && now > avatar.nodResetAt) {
      avatar.nodTarget = 0;
      avatar.nodResetAt = 0;
    }
    springStep(avatar.anim, "nod", avatar.nodTarget, 0.14, dt);

    springStep(avatar.anim, "tilt", (prof.tilt + swayTilt + speakTilt) * postureFactor, 0.36, dt);
    springStep(avatar.anim, "zoom", 1 + (prof.zoom - 1 + breathZoom + avatar.anim.audioLevel * 0.0035) * postureFactor, 0.40, dt);
    springStep(avatar.anim, "x", (prof.driftX + swayX) * postureFactor, 0.42, dt);
    springStep(avatar.anim, "y", (prof.driftY + breathY + speakLift + laughMotion + avatar.anim.nod) * postureFactor, 0.32, dt);

    // 6. Keep assistant & lab room firmly grounded on hover (zero floating/detachment illusion)
    const p = avatar.parallax;
    p.bgX = 0;
    p.bgY = 0;
    p.fgX = 0;
    p.fgY = 0;

    const rootStyle = document.documentElement.style;
    rootStyle.setProperty("--lab-parallax-x", "0px");
    rootStyle.setProperty("--lab-parallax-y", "0px");
    rootStyle.setProperty("--lab-audio-boost", avatar.anim.audioLevel.toFixed(3));
  }

  // =========================================================================
  // 5. Seamless Compositors (Staggered Expression + Clean Lower-Face Video Lips + Blink)
  // =========================================================================
  /**
   * Realistic top-down anatomical eyelid sweep (no ghost alpha fade, zero eyebrow jump!).
   * Sweeps the Poisson-locked closed-eyelids sprite smoothly downward across the eye sockets
   * (y = 0.268..0.333) as amount moves 0 -> 1, and lifts cleanly back up 1 -> 0.
   */
  function drawNaturalBlink(pCtx, blinkImg, drawX, drawY, drawW, drawH, amount, frontAlpha) {
    if (!blinkImg || amount <= 0.015 || frontAlpha <= 0.015) return;
    const bw = Math.ceil(drawW);
    const bh = Math.ceil(drawH);
    if (blinkCanvas.width !== bw || blinkCanvas.height !== bh) {
      blinkCanvas.width = bw;
      blinkCanvas.height = bh;
    }

    const bc = blinkCtx;
    bc.clearRect(0, 0, bw, bh);
    bc.globalCompositeOperation = "source-over";
    bc.globalAlpha = 1.0;
    bc.drawImage(blinkImg, 0, 0, bw, bh);

    // 1. Top-down sweeping eyelid curtain strictly below eyebrows (y=0.258..0.348)
    const yTop = bh * 0.268;
    const yBot = bh * 0.333;
    const feather = bh * 0.017;
    const curtainY = yTop + amount * (yBot - yTop + feather);
    const bandTop = bh * 0.256;
    const bandBot = bh * 0.350;

    bc.globalCompositeOperation = "destination-in";
    const sweepGrad = bc.createLinearGradient(0, Math.max(bandTop, curtainY - feather), 0, curtainY);
    sweepGrad.addColorStop(0.0, "rgba(255,255,255,1)");
    sweepGrad.addColorStop(1.0, "rgba(255,255,255,0)");
    bc.fillStyle = sweepGrad;
    bc.fillRect(0, bandTop, bw, Math.max(0, curtainY - bandTop));

    // 2. Soft top & bottom socket bounds so eyebrows and upper cheeks remain 100% locked
    const vBounds = bc.createLinearGradient(0, bandTop, 0, bandBot);
    vBounds.addColorStop(0.00, "rgba(255,255,255,0)");
    vBounds.addColorStop(0.14, "rgba(255,255,255,1)");
    vBounds.addColorStop(0.84, "rgba(255,255,255,1)");
    vBounds.addColorStop(1.00, "rgba(255,255,255,0)");
    bc.fillStyle = vBounds;
    bc.fillRect(0, bandTop, bw, bandBot - bandTop);

    // 3. Horizontal eye-region bounds (x = 0.22..0.77) keeping outer temples untouched
    const hBounds = bc.createLinearGradient(bw * 0.22, 0, bw * 0.77, 0);
    hBounds.addColorStop(0.00, "rgba(255,255,255,0)");
    hBounds.addColorStop(0.10, "rgba(255,255,255,1)");
    hBounds.addColorStop(0.90, "rgba(255,255,255,1)");
    hBounds.addColorStop(1.00, "rgba(255,255,255,0)");
    bc.fillStyle = hBounds;
    bc.fillRect(0, 0, bw, bh);
    bc.globalCompositeOperation = "source-over";

    pCtx.save();
    pCtx.globalAlpha = Math.min(1, frontAlpha);
    pCtx.drawImage(blinkCanvas, drawX, drawY, drawW, drawH);
    pCtx.restore();
  }

  function drawStaggeredExpression(pCtx, fromImg, toImg, drawX, drawY, drawW, drawH, now) {
    if (!toImg && !fromImg) return;
    if (!fromImg || fromImg === toImg) {
      pCtx.globalAlpha = 1;
      pCtx.drawImage(toImg, drawX, drawY, drawW, drawH);
      return;
    }
    const elapsed = now - avatar.transStart;
    const dur = Math.max(120, avatar.transDur);
    const staggerMs = Math.min(85, dur * 0.22);
    const upperP = smootherstep(elapsed / dur);
    const lowerP = smootherstep((elapsed - staggerMs) / Math.max(100, dur - staggerMs * 0.4));

    if (upperP >= 0.995 && lowerP >= 0.995) {
      pCtx.globalAlpha = 1;
      pCtx.drawImage(toImg, drawX, drawY, drawW, drawH);
      return;
    }

    pCtx.globalAlpha = 1;
    pCtx.drawImage(fromImg, drawX, drawY, drawW, drawH);
    if (lowerP > 0.005) {
      pCtx.globalAlpha = lowerP;
      pCtx.drawImage(toImg, drawX, drawY, drawW, drawH);
    }

    const upperExtra = Math.max(0, upperP - lowerP) / Math.max(0.001, 1 - lowerP);
    if (upperExtra > 0.015) {
      const bw = Math.ceil(drawW);
      const bh = Math.ceil(drawH);
      if (splitCanvas.width !== bw || splitCanvas.height !== bh) {
        splitCanvas.width = bw;
        splitCanvas.height = bh;
      }
      splitCtx.clearRect(0, 0, bw, bh);
      splitCtx.globalCompositeOperation = "source-over";
      splitCtx.drawImage(toImg, 0, 0, bw, bh);
      splitCtx.globalCompositeOperation = "destination-in";
      const g = splitCtx.createLinearGradient(0, bh * 0.38, 0, bh * 0.49);
      g.addColorStop(0, "rgba(255,255,255,1)");
      g.addColorStop(1, "rgba(255,255,255,0)");
      splitCtx.fillStyle = g;
      splitCtx.fillRect(0, 0, bw, bh * 0.50);
      splitCtx.globalCompositeOperation = "source-over";

      pCtx.globalAlpha = Math.min(1, upperExtra);
      pCtx.drawImage(splitCanvas, drawX, drawY, drawW, drawH);
    }
    pCtx.globalAlpha = 1;
  }

  /**
   * Composites the exact chronological 30fps real-video mouth reel from `talking me.mp4`
   * onto a coherent lower-face buffer (neutral.jpg + exact video mouth frame), feathered cleanly
   * below the nose tip (y=0.425..0.480) and covering the full chin/jaw (y=0.640..0.720) inside
   * the outer cheeks (x=0.14..0.86). Keeps 100% of upper-face expressions intact with ZERO double-chin!
   */
  function drawExactVideoTalkingLowerFace(pCtx, drawX, drawY, drawW, drawH, alpha) {
    if (alpha <= 0.01) return;

    const m = avatar.mouthManifest || DEFAULT_MOUTH_MANIFEST;
    const crop = m.crop || DEFAULT_MOUTH_MANIFEST.crop;
    const reel = m.reel || DEFAULT_MOUTH_MANIFEST.reel;
    const neutralImg = avatar.images["neutral"];
    if (!neutralImg || !reel.length) return;

    const bw = Math.ceil(drawW);
    const bh = Math.ceil(drawH);
    if (lowerFaceCanvas.width !== bw || lowerFaceCanvas.height !== bh) {
      lowerFaceCanvas.width = bw;
      lowerFaceCanvas.height = bh;
    }

    // 1. Render exact chronological 30fps video mouth frame into mouthCanvas
    const mw = crop.w;
    const mh = crop.h;
    if (mouthCanvas.width !== mw || mouthCanvas.height !== mh) {
      mouthCanvas.width = mw;
      mouthCanvas.height = mh;
    }

    const pos = ((avatar.videoLips.reelPos % reel.length) + reel.length) % reel.length;
    const idx0 = Math.floor(pos) % reel.length;
    const idx1 = (idx0 + 1) % reel.length;
    const frac = pos - Math.floor(pos);

    const img0 = avatar.mouthSprites[reel[idx0]];
    const img1 = avatar.mouthSprites[reel[idx1]];
    if (!img0) return;

    mouthCtx.clearRect(0, 0, mw, mh);
    mouthCtx.globalCompositeOperation = "source-over";
    mouthCtx.globalAlpha = 1.0;
    mouthCtx.drawImage(img0, 0, 0, mw, mh);
    if (img1 && img1 !== img0 && frac > 0.02) {
      mouthCtx.globalAlpha = frac;
      mouthCtx.drawImage(img1, 0, 0, mw, mh);
    }
    mouthCtx.globalAlpha = 1.0;

    mouthCtx.globalCompositeOperation = "destination-in";
    mouthCtx.save();
    mouthCtx.translate(mw * 0.5, mh * 0.455);
    mouthCtx.scale(1, (mh * 0.455) / (mw * 0.48));
    const rx = mw * 0.48;
    const grad = mouthCtx.createRadialGradient(0, 0, rx * 0.78, 0, 0, rx);
    grad.addColorStop(0.0, "rgba(255,255,255,1)");
    grad.addColorStop(0.75, "rgba(255,255,255,0.96)");
    grad.addColorStop(1.0, "rgba(255,255,255,0)");
    mouthCtx.fillStyle = grad;
    mouthCtx.beginPath();
    mouthCtx.arc(0, 0, rx, 0, Math.PI * 2);
    mouthCtx.fill();
    mouthCtx.restore();
    mouthCtx.globalCompositeOperation = "source-over";

    // 2. Composite exact video mouth onto clean neutral lower-face (locks jaw/chin -> zero double-chin!)
    const lc = lowerFaceCtx;
    lc.clearRect(0, 0, bw, bh);
    lc.globalCompositeOperation = "source-over";
    lc.globalAlpha = 1.0;
    lc.drawImage(neutralImg, 0, 0, bw, bh);

    const destX = (crop.x / m.baseWidth) * bw;
    const destY = (crop.y / m.baseHeight) * bh;
    const destW = (crop.w / m.baseWidth) * bw;
    const destH = (crop.h / m.baseHeight) * bh;
    lc.drawImage(mouthCanvas, destX, destY, destW, destH);

    // 3. Visually-verified coherent lower-face 2D feather mask (keeps 100% of upper-face emotions!)
    lc.globalCompositeOperation = "destination-in";
    const vMask = lc.createLinearGradient(0, bh * 0.425, 0, bh * 0.72);
    vMask.addColorStop(0.00, "rgba(255,255,255,0)");
    vMask.addColorStop(0.19, "rgba(255,255,255,1)");
    vMask.addColorStop(0.73, "rgba(255,255,255,1)");
    vMask.addColorStop(1.00, "rgba(255,255,255,0)");
    lc.fillStyle = vMask;
    lc.fillRect(0, bh * 0.42, bw, bh * 0.31);

    const hMask = lc.createLinearGradient(bw * 0.14, 0, bw * 0.86, 0);
    hMask.addColorStop(0.00, "rgba(255,255,255,0)");
    hMask.addColorStop(0.20, "rgba(255,255,255,1)");
    hMask.addColorStop(0.80, "rgba(255,255,255,1)");
    hMask.addColorStop(1.00, "rgba(255,255,255,0)");
    lc.fillStyle = hMask;
    lc.fillRect(0, 0, bw, bh);
    lc.globalCompositeOperation = "source-over";

    pCtx.save();
    pCtx.globalAlpha = Math.min(1, alpha);
    pCtx.drawImage(lowerFaceCanvas, drawX, drawY, drawW, drawH);
    pCtx.restore();
  }

  // =========================================================================
  // 5b. Alternative Visual Modes (Liquid Glass Orb, Spatial Halo, Floating Pill)
  // =========================================================================
  function renderLiquidOrb(cx, cy, prof) {
    const t = avatar.elapsedSec;
    const lvl = avatar.anim.audioLevel;
    const R = Math.min(vw * 0.24, vh * 0.24, 175);

    const aura = ctx.createRadialGradient(cx, cy, R * 0.2, cx, cy, R * 1.9);
    aura.addColorStop(0, `rgba(${prof.rgb}, ${0.32 + lvl * 0.35})`);
    aura.addColorStop(0.5, `rgba(99, 102, 241, ${0.12 + lvl * 0.16})`);
    aura.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = aura;
    ctx.beginPath();
    ctx.arc(cx, cy, R * 1.9, 0, Math.PI * 2);
    ctx.fill();

    const shells = [
      { scale: 1.06, speed: 1.4, amp: 14 + lvl * 28, alpha: 0.26, fill: prof.hex },
      { scale: 0.96, speed: -1.9, amp: 10 + lvl * 22, alpha: 0.48, fill: "#60a5fa" },
      { scale: 0.86, speed: 2.3, amp: 8 + lvl * 18, alpha: 0.82, fill: prof.hex },
    ];
    for (const sh of shells) {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.beginPath();
      const pts = 84;
      for (let i = 0; i <= pts; i++) {
        const a = (i / pts) * Math.PI * 2;
        const bin = avatar.freqBins[i % 32] / 255;
        const deform =
          Math.sin(a * 3 + t * sh.speed) * sh.amp * 0.55 +
          Math.cos(a * 5 - t * sh.speed * 1.3) * sh.amp * 0.35 +
          bin * (10 + lvl * 22);
        const r = R * sh.scale + deform;
        const x = Math.cos(a) * r;
        const y = Math.sin(a) * r;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      const grad = ctx.createRadialGradient(-R * 0.28, -R * 0.32, R * 0.08, 0, 0, R * 1.25);
      grad.addColorStop(0, "rgba(255,255,255,0.95)");
      grad.addColorStop(0.28, sh.fill);
      grad.addColorStop(0.75, `rgba(${prof.rgb}, 0.28)`);
      grad.addColorStop(1, "rgba(8, 16, 32, 0.12)");
      ctx.globalAlpha = sh.alpha;
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = "rgba(255,255,255,0.32)";
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.translate(cx - R * 0.24, cy - R * 0.26);
    ctx.rotate(-0.6);
    ctx.fillStyle = "rgba(255,255,255,0.38)";
    ctx.beginPath();
    ctx.ellipse(0, 0, R * 0.26, R * 0.11, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  function renderSpatialHalo(cx, cy, prof) {
    const t = avatar.elapsedSec;
    const lvl = avatar.anim.audioLevel;
    const R = Math.min(vw * 0.30, vh * 0.28, 220);

    const rings = [
      { tiltX: 0.42, rot: t * 0.55, r: R * 1.05, alpha: 0.85, width: 3.0 },
      { tiltX: 0.58, rot: -t * 0.78 + 1.1, r: R * 0.88, alpha: 0.65, width: 2.2 },
      { tiltX: 0.34, rot: t * 1.05 + 2.4, r: R * 0.72, alpha: 0.55, width: 1.8 },
    ];
    for (const rg of rings) {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(rg.rot * 0.35);
      ctx.scale(1, rg.tiltX + lvl * 0.08);
      ctx.strokeStyle = `rgba(${prof.rgb}, ${rg.alpha})`;
      ctx.lineWidth = rg.width;
      ctx.shadowColor = prof.hex;
      ctx.shadowBlur = 18;
      ctx.beginPath();
      const segs = 72;
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        const bin = avatar.freqBins[i % 36] / 255;
        const rr = rg.r + Math.sin(a * 6 + t * 4) * (4 + lvl * 18) + bin * 20;
        const x = Math.cos(a) * rr;
        const y = Math.sin(a) * rr;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
    }

    const core = ctx.createRadialGradient(cx, cy, 2, cx, cy, R * (0.42 + lvl * 0.16));
    core.addColorStop(0, "#ffffff");
    core.addColorStop(0.28, prof.hex);
    core.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = core;
    ctx.beginPath();
    ctx.arc(cx, cy, R * (0.42 + lvl * 0.16), 0, Math.PI * 2);
    ctx.fill();
  }

  function renderFloatingPill(cx, cy, prof) {
    const lvl = avatar.anim.audioLevel;
    const pillW = Math.min(440, vw * 0.82);
    const pillH = 74;
    const x0 = cx - pillW / 2;
    const y0 = cy - pillH / 2;

    ctx.save();
    ctx.shadowColor = prof.hex;
    ctx.shadowBlur = 22 + lvl * 18;
    ctx.fillStyle = "rgba(12, 18, 30, 0.82)";
    ctx.strokeStyle = `rgba(${prof.rgb}, ${0.48 + lvl * 0.45})`;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.roundRect(x0, y0, pillW, pillH, pillH / 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    const orbX = x0 + 38;
    const orbGrad = ctx.createRadialGradient(orbX, cy, 2, orbX, cy, 18 + lvl * 6);
    orbGrad.addColorStop(0, "#ffffff");
    orbGrad.addColorStop(0.45, prof.hex);
    orbGrad.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = orbGrad;
    ctx.beginPath();
    ctx.arc(orbX, cy, 18 + lvl * 6, 0, Math.PI * 2);
    ctx.fill();

    const bars = 28;
    const waveW = pillW - 110;
    const step = waveW / bars;
    const startX = x0 + 78;
    ctx.save();
    for (let i = 0; i < bars; i++) {
      const env = Math.sin((i / (bars - 1)) * Math.PI);
      const bin = avatar.freqBins[i % 32] / 255;
      const h = Math.max(4, env * (6 + (bin * 0.8 + lvl * 0.6) * 38));
      ctx.strokeStyle = `rgba(${prof.rgb}, ${0.35 + bin * 0.65})`;
      ctx.lineWidth = 3.2;
      ctx.lineCap = "round";
      const bx = startX + i * step;
      ctx.beginPath();
      ctx.moveTo(bx, cy - h / 2);
      ctx.lineTo(bx, cy + h / 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  // =========================================================================
  // 6. Main 60 FPS Cinema Studio Render Loop
  // =========================================================================
  function render() {
    const now = performance.now();
    updatePhysics(now);

    const prof = MOOD_PROFILE[avatar.targetExpr] || MOOD_PROFILE.neutral;
    const cx = vw / 2;

    if (avatar.uiMode !== "face") {
      ctx.clearRect(0, 0, vw, vh);
      const midX = cx + avatar.parallax.fgX * 1.15;
      const midY = vh * 0.42 + avatar.parallax.fgY * 1.15;
      if (avatar.uiMode === "orb") renderLiquidOrb(midX, midY, prof);
      else if (avatar.uiMode === "halo") renderSpatialHalo(midX, midY, prof);
      else renderFloatingPill(midX, midY, prof);
      requestAnimationFrame(render);
      return;
    }

    const aspect = 600 / 848;
    const baseH = Math.min(vh * 0.82, 740);
    const baseW = Math.min(baseH * aspect, vw * 0.92);
    const finalH = baseW / aspect;
    const finalW = baseW;
    const portraitTop = Math.max(8, (vh - 180 - finalH) * 0.42);
    const fgCx = cx + avatar.parallax.fgX;
    const fgTop = portraitTop + avatar.parallax.fgY;
    const cy = fgTop + finalH * 0.44;

    ctx.clearRect(0, 0, vw, vh);

    // 1. Cinematic Cool-Slate Lab Rim Light + State-Reactive Halo Behind Head & Shoulders
    const stateRgb =
      avatar.state === "listening"
        ? "56, 189, 248"
        : avatar.state === "processing" || avatar.state === "executing"
          ? "167, 139, 250"
          : avatar.state === "speaking"
            ? "45, 212, 191"
            : prof.rgb;

    // 1a. Soft cool-slate architectural rim light around head & upper shoulders
    ctx.save();
    ctx.translate(fgCx, fgTop + finalH * 0.43);
    ctx.scale(1.08, 1.0);
    const rimR = finalW * 0.62;
    const rimGlow = ctx.createRadialGradient(0, 0, rimR * 0.24, 0, 0, rimR);
    rimGlow.addColorStop(0.0, `rgba(158, 206, 232, ${0.13 + avatar.anim.audioLevel * 0.08})`);
    rimGlow.addColorStop(0.45, `rgba(${stateRgb}, ${0.095 + avatar.anim.audioLevel * 0.14})`);
    rimGlow.addColorStop(0.78, `rgba(${stateRgb}, 0.025)`);
    rimGlow.addColorStop(1.0, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = rimGlow;
    ctx.beginPath();
    ctx.arc(0, 0, rimR, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // 1b. Subtle wide shoulder backlight separating leather jacket cleanly from dark lab wall
    ctx.save();
    ctx.translate(fgCx, fgTop + finalH * 0.66);
    ctx.scale(1.38, 0.72);
    const shR = finalW * 0.46;
    const shGlow = ctx.createRadialGradient(0, 0, shR * 0.18, 0, 0, shR);
    shGlow.addColorStop(0.0, `rgba(148, 197, 224, ${0.085 + avatar.anim.audioLevel * 0.06})`);
    shGlow.addColorStop(0.55, `rgba(${stateRgb}, 0.035)`);
    shGlow.addColorStop(1.0, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = shGlow;
    ctx.beginPath();
    ctx.arc(0, 0, shR, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // 2. Render Expressive Portrait / Static Closed-Neutral 360° Turntable
    const pw = Math.ceil(finalW * 1.12);
    const ph = Math.ceil(finalH * 1.12);
    if (portraitCanvas.width !== pw || portraitCanvas.height !== ph) {
      portraitCanvas.width = pw;
      portraitCanvas.height = ph;
    }

    const pCtx = portraitCtx;
    pCtx.clearRect(0, 0, pw, ph);
    pCtx.globalCompositeOperation = "source-over";

    const drawW = finalW * avatar.anim.zoom;
    const drawH = finalH * avatar.anim.zoom;
    const drawX = -drawW / 2;
    const drawY = -drawH / 2;

    pCtx.save();
    pCtx.translate(pw / 2 + avatar.anim.x, ph / 2 + avatar.anim.y);
    pCtx.rotate(avatar.anim.tilt);

    const normDeg = ((avatar.angleDeg % 360) + 360) % 360;
    const distFromFront = Math.min(normDeg, 360 - normDeg);
    const frontFactor = smootherstep(1 - Math.min(1, distFromFront / 9));

    // 2a. Static 100%-Closed-Neutral 360° Turntable Angle (zero lip movement while rotating!)
    if (frontFactor < 0.995) {
      const exactIdx = (normDeg / 360) * TURNTABLE_COUNT;
      const idxA = Math.floor(exactIdx) % TURNTABLE_COUNT;
      const idxB = (idxA + 1) % TURNTABLE_COUNT;
      const frac = exactIdx - Math.floor(exactIdx);
      const imgA = avatar.turntable[idxA] || avatar.images["neutral"];
      const imgB = avatar.turntable[idxB] || imgA;
      if (imgA) {
        pCtx.globalAlpha = 1;
        pCtx.drawImage(imgA, drawX, drawY, drawW, drawH);
      }
      if (imgB && imgB !== imgA && frac > 0.01) {
        pCtx.globalAlpha = frac;
        pCtx.drawImage(imgB, drawX, drawY, drawW, drawH);
      }
      pCtx.globalAlpha = 1;
    }

    // 2b. Front-Facing Expressions + Direct Real-Video Talking Lips (ONLY while speaking!)
    if (frontFactor > 0.01) {
      pCtx.save();
      if (frontFactor < 0.995) pCtx.globalAlpha = frontFactor;

      const fromImg = avatar.images[avatar.prevExpr] || avatar.images["neutral"];
      const toImg = avatar.images[avatar.targetExpr] || avatar.images["neutral"];
      if (frontFactor >= 0.995) {
        drawStaggeredExpression(pCtx, fromImg, toImg, drawX, drawY, drawW, drawH, now);
      } else if (toImg) {
        pCtx.drawImage(toImg, drawX, drawY, drawW, drawH);
      }

      // ONLY while actively speaking & facing front: real-video 30fps lips over any expression!
      if (avatar.videoLips.mix > 0.01 && frontFactor > 0.85) {
        drawExactVideoTalkingLowerFace(pCtx, drawX, drawY, drawW, drawH, avatar.videoLips.mix * frontFactor);
      }

      // Natural top-down human eye blinking (on Neutral standby AND across expressions)
      if (avatar.blinkAmount > 0.015 && avatar.images["blinking"]) {
        drawNaturalBlink(
          pCtx,
          avatar.images["blinking"],
          drawX,
          drawY,
          drawW,
          drawH,
          avatar.blinkAmount,
          frontFactor
        );
      }
      pCtx.restore();
    }

    pCtx.restore();

    // True organic 3-layer seamless studio dissolve (ZERO rectangular corners, ZERO jacket/edge cutoffs!)
    const imgL = (pw - finalW) / 2;
    const imgT = (ph - finalH) / 2;

    pCtx.globalCompositeOperation = "destination-in";

    // Layer 1: Wide bust-centered corner-dissolve oval — keeps face, hair, collar, zippers & leather shoulders 100% solid & crisp!
    pCtx.save();
    pCtx.translate(pw * 0.50, imgT + finalH * 0.51);
    const ellRx = finalW * 0.61;
    const ellRy = finalH * 0.62;
    pCtx.scale(1, ellRy / ellRx);
    const ellGrad = pCtx.createRadialGradient(0, 0, ellRx * 0.64, 0, 0, ellRx);
    ellGrad.addColorStop(0.00, "rgba(255,255,255,1)");
    ellGrad.addColorStop(0.32, "rgba(255,255,255,0.92)");
    ellGrad.addColorStop(0.60, "rgba(255,255,255,0.64)");
    ellGrad.addColorStop(0.82, "rgba(255,255,255,0.26)");
    ellGrad.addColorStop(0.94, "rgba(255,255,255,0.05)");
    ellGrad.addColorStop(1.00, "rgba(255,255,255,0)");
    pCtx.fillStyle = ellGrad;
    pCtx.beginPath();
    pCtx.arc(0, 0, ellRx, 0, Math.PI * 2);
    pCtx.fill();
    pCtx.restore();

    // Layer 2: Lower-hem mist taper — preserves full upper leather jacket & chest, then melts bottom smoothly into studio floor
    const botGrad = pCtx.createLinearGradient(0, imgT + finalH * 0.76, 0, imgT + finalH * 0.99);
    botGrad.addColorStop(0.00, "rgba(255,255,255,1)");
    botGrad.addColorStop(0.28, "rgba(255,255,255,0.88)");
    botGrad.addColorStop(0.58, "rgba(255,255,255,0.52)");
    botGrad.addColorStop(0.82, "rgba(255,255,255,0.15)");
    botGrad.addColorStop(1.00, "rgba(255,255,255,0)");
    pCtx.fillStyle = botGrad;
    pCtx.fillRect(0, 0, pw, ph);

    // Layer 3: Gentle top & outer-shoulder edge feather so jacket sleeves melt seamlessly with zero photo boundary
    const topGrad = pCtx.createLinearGradient(0, imgT, 0, imgT + finalH * 0.07);
    topGrad.addColorStop(0.00, "rgba(255,255,255,0)");
    topGrad.addColorStop(0.45, "rgba(255,255,255,0.68)");
    topGrad.addColorStop(1.00, "rgba(255,255,255,1)");
    pCtx.fillStyle = topGrad;
    pCtx.fillRect(0, 0, pw, ph);

    const sideGrad = pCtx.createLinearGradient(imgL, 0, imgL + finalW, 0);
    sideGrad.addColorStop(0.00, "rgba(255,255,255,0)");
    sideGrad.addColorStop(0.035, "rgba(255,255,255,0.14)");
    sideGrad.addColorStop(0.095, "rgba(255,255,255,0.64)");
    sideGrad.addColorStop(0.165, "rgba(255,255,255,1)");
    sideGrad.addColorStop(0.835, "rgba(255,255,255,1)");
    sideGrad.addColorStop(0.905, "rgba(255,255,255,0.64)");
    sideGrad.addColorStop(0.965, "rgba(255,255,255,0.14)");
    sideGrad.addColorStop(1.00, "rgba(255,255,255,0)");
    pCtx.fillStyle = sideGrad;
    pCtx.fillRect(0, 0, pw, ph);
    pCtx.globalCompositeOperation = "source-over";

    ctx.drawImage(portraitCanvas, fgCx - pw / 2, fgTop - (ph - finalH) / 2, pw, ph);

    // 3. Clean Horizontal Voice Wave Bar Clearly Above State Chip
    const stageEl = document.querySelector(".voice-stage");
    const stageTop = stageEl ? stageEl.getBoundingClientRect().top : vh - 190;
    const waveY = stageTop - 16;
    const barCount = 36;
    const totalWaveW = Math.min(280, vw * 0.50);
    const step = totalWaveW / barCount;
    const startX = cx - totalWaveW / 2;

    ctx.save();
    for (let i = 0; i < barCount; i++) {
      const normPos = (i / (barCount - 1)) * 2 - 1;
      const env = Math.cos(normPos * Math.PI * 0.5);
      const bin = avatar.freqBins[Math.floor(Math.abs(normPos) * 26)] / 255;
      const active =
        avatar.state === "listening" || avatar.state === "speaking" || avatar.state === "processing";
      const boost = active ? 1 : 0.16;
      const barH = Math.max(2, env * (2 + (bin * 0.75 + avatar.anim.audioLevel * 0.55) * 20) * boost);
      ctx.strokeStyle = `rgba(${prof.rgb}, ${(0.22 + bin * 0.72) * Math.max(0.28, boost)})`;
      ctx.lineWidth = 2.3;
      ctx.lineCap = "round";
      const x = startX + i * step;
      ctx.beginPath();
      ctx.moveTo(x, waveY - barH / 2);
      ctx.lineTo(x, waveY + barH / 2);
      ctx.stroke();
    }
    ctx.restore();

    requestAnimationFrame(render);
  }
  requestAnimationFrame(render);

  // =========================================================================
  // 7. Neural Audio Playback (Globally Unlocked WebAudio BufferSource Engine)
  // =========================================================================
  function isAudioPlaying() {
    return Boolean(avatar.activeBufferSource || avatar.activeAudioEl);
  }

  function ensureAudioContext() {
    if (!avatar.audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      avatar.audioCtx = new AC();
    }
    if (avatar.audioCtx.state === "suspended") {
      avatar.audioCtx.resume().catch(() => { });
    }
    voiceDebug.audioCtxState = avatar.audioCtx.state;
    return avatar.audioCtx;
  }

  function unlockAudioSession() {
    try {
      const ac = ensureAudioContext();
      if (ac.state === "suspended") {
        ac.resume().catch(() => { });
      }
      if (!avatar.audioUnlocked) {
        const buf = ac.createBuffer(1, 1, 22050);
        const src = ac.createBufferSource();
        src.buffer = buf;
        src.connect(ac.destination);
        src.start(0);
        avatar.audioUnlocked = true;
      }
      voiceDebug.audioCtxState = ac.state;
      if ($("btnUnlockAudio")) $("btnUnlockAudio").classList.add("hidden");
      if (avatar.pendingAudioReplay) {
        const queued = avatar.pendingAudioReplay;
        avatar.pendingAudioReplay = null;
        playAudioBlobReliably(queued.blob, queued.onDone, avatar.speechSeq);
      }
    } catch (_) { }
  }
  ["pointerdown", "touchstart", "click", "keydown"].forEach((evtName) => {
    window.addEventListener(evtName, unlockAudioSession, { passive: true, capture: true });
  });
  if ($("btnUnlockAudio")) {
    $("btnUnlockAudio").addEventListener("click", (e) => {
      e.stopPropagation();
      unlockAudioSession();
    });
  }

  function stopBrowserAudio() {
    avatar.speechSeq += 1;
    avatar.pendingAudioReplay = null;
    if (avatar.activeBufferSource) {
      try {
        avatar.activeBufferSource.onended = null;
        avatar.activeBufferSource.stop();
        avatar.activeBufferSource.disconnect();
      } catch (_) { }
      avatar.activeBufferSource = null;
    }
    if (avatar.activeAudioEl) {
      try {
        avatar.activeAudioEl.onended = null;
        avatar.activeAudioEl.onerror = null;
        avatar.activeAudioEl.pause();
        avatar.activeAudioEl.currentTime = 0;
      } catch (_) { }
      avatar.activeAudioEl = null;
    }
    if (avatar.activeAudioBlobUrl) {
      try {
        URL.revokeObjectURL(avatar.activeAudioBlobUrl);
      } catch (_) { }
      avatar.activeAudioBlobUrl = null;
    }
    if ("speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (_) { }
    }
    avatar.ttsAnalyser = null;
    avatar.pausedForSpeech = false;
  }

  // Bundled instant genuine Pratham MP3 clips (loads once, ~15KB per clip = <100ms speech on GitHub Pages!)
  let instantPrathamClips = null;
  let instantPrathamClipsPromise = null;

  function normalizeClipKey(text) {
    return String(text || "")
      .replace(/360°/g, "360 degrees")
      .replace(/[—–]+/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .toLowerCase();
  }

  async function ensureInstantPrathamClips() {
    if (instantPrathamClips) return instantPrathamClips;
    if (instantPrathamClipsPromise) return instantPrathamClipsPromise;
    instantPrathamClipsPromise = (async () => {
      const map = new Map();
      try {
        const r = await fetch(`${ASSET_BASE}voice_samples/clips/manifest.json?v=${ASSET_VER}`, { priority: "high" });
        if (r.ok) {
          const obj = await r.json();
          for (const [k, relUrl] of Object.entries(obj || {})) {
            map.set(normalizeClipKey(k), `${ASSET_BASE}${relUrl}?v=${ASSET_VER}`);
          }
        }
      } catch (_) { }
      instantPrathamClips = map;
      return map;
    })();
    return instantPrathamClipsPromise;
  }
  ensureInstantPrathamClips();

  const prathamClipBlobCache = new Map();

  async function fetchInstantPrathamClipBlob(text) {
    const map = await ensureInstantPrathamClips();
    const key = normalizeClipKey(text);
    const url = map.get(key);
    if (!url) return null;
    if (prathamClipBlobCache.has(key)) return prathamClipBlobCache.get(key);
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 8000);
    try {
      const r = await fetch(url, { priority: "high", signal: ctrl.signal });
      clearTimeout(timer);
      if (!r.ok) return null;
      const blob = await r.blob();
      if (blob && blob.size > 1000) {
        prathamClipBlobCache.set(key, blob);
        return blob;
      }
      return null;
    } catch (_) {
      clearTimeout(timer);
      return null;
    }
  }

  async function playAudioBlobReliably(audioBlob, onDone, mySeq) {
    if (!audioBlob || audioBlob.size <= 44) return false;
    if (mySeq !== avatar.speechSeq) return false;

    const ac = ensureAudioContext();
    if (ac.state === "suspended") {
      await Promise.race([
        ac.resume().catch(() => { }),
        new Promise((r) => setTimeout(r, 300)),
      ]);
    }
    voiceDebug.audioCtxState = ac.state;
    if (mySeq !== avatar.speechSeq) return false;

    // Engine 1 (PRIMARY): WebAudio AudioBufferSourceNode -> GainNode(1.0) -> AnalyserNode -> Speakers!
    // Never blocked by Chrome autoplay after initial gesture, zero MediaElementSource silence bug!
    if (ac.state === "running") {
      try {
        const rawAb = await audioBlob.arrayBuffer();
        if (mySeq !== avatar.speechSeq) return false;
        const decoded = await ac.decodeAudioData(rawAb.slice(0));
        if (mySeq !== avatar.speechSeq) return false;

        // Measure actual PCM audio signal energy to guarantee non-silent audible output
        const ch0 = decoded.getChannelData(0);
        let peak = 0;
        let sq = 0;
        const step = Math.max(1, Math.floor(ch0.length / 8000));
        let count = 0;
        for (let i = 0; i < ch0.length; i += step) {
          const v = ch0[i];
          const a = Math.abs(v);
          if (a > peak) peak = a;
          sq += v * v;
          count++;
        }
        const rms = Math.sqrt(sq / Math.max(1, count));
        voiceDebug.decodedDuration = Math.round(decoded.duration * 100) / 100;
        voiceDebug.outputPeak = Math.round(peak * 10000) / 10000;
        voiceDebug.outputRms = Math.round(rms * 10000) / 10000;

        if (peak < 0.005 || decoded.duration < 0.08) {
          voiceDebug.lastError = "decoded-audio-silent";
          return false;
        }

        const src = ac.createBufferSource();
        src.buffer = decoded;

        // Real-Time Studio Broadcast Vocal Mastering Chain (WebAudio DSP):
        // High-pass sub-rumble filter -> Chest warmth -> Vocal clarity -> Gentle broadcast compressor
        const hpf = ac.createBiquadFilter();
        hpf.type = "highpass";
        hpf.frequency.value = 75;
        hpf.Q.value = 0.7;

        const warmth = ac.createBiquadFilter();
        warmth.type = "lowshelf";
        warmth.frequency.value = 210;
        warmth.gain.value = 1.8;

        const presence = ac.createBiquadFilter();
        presence.type = "peaking";
        presence.frequency.value = 3100;
        presence.Q.value = 1.1;
        presence.gain.value = 2.0;

        const comp = ac.createDynamicsCompressor();
        comp.threshold.value = -18;
        comp.knee.value = 18;
        comp.ratio.value = 3.0;
        comp.attack.value = 0.008;
        comp.release.value = 0.18;

        const gain = ac.createGain();
        gain.gain.value = 1.06;

        const analyser = ac.createAnalyser();
        analyser.fftSize = 256;
        analyser.smoothingTimeConstant = 0.50;

        src.connect(hpf);
        hpf.connect(warmth);
        warmth.connect(presence);
        presence.connect(comp);
        comp.connect(gain);
        gain.connect(analyser);
        analyser.connect(ac.destination);

        avatar.activeBufferSource = src;
        avatar.ttsAnalyser = analyser;
        avatar.timeBuf = new Uint8Array(analyser.fftSize);
        voiceDebug.playbackEngine = "webaudio-studio-dsp";
        voiceDebug.studioMastered = true;
        voiceDebug.audibleConfirmed = true;
        voiceDebug.lastError = null;
        if ($("btnUnlockAudio")) $("btnUnlockAudio").classList.add("hidden");

        src.onended = () => {
          if (avatar.activeBufferSource === src) {
            avatar.activeBufferSource = null;
          }
          onDone();
        };
        src.start(0);
        return true;
      } catch (err) {
        voiceDebug.lastError = `webaudio-decode: ${String(err)}`;
      }
    }

    // Engine 2 (SECONDARY): Direct unrouted HTMLAudioElement (never piped into a suspended AudioContext!)
    try {
      const blobUrl = URL.createObjectURL(audioBlob);
      avatar.activeAudioBlobUrl = blobUrl;
      const audio = new Audio(blobUrl);
      audio.volume = 1.0;
      audio.muted = false;
      avatar.activeAudioEl = audio;
      avatar.ttsAnalyser = null;
      audio.onended = onDone;
      audio.onerror = () => onDone();
      await audio.play();
      voiceDebug.playbackEngine = "html-audio";
      voiceDebug.audibleConfirmed = true;
      voiceDebug.lastError = null;
      if ($("btnUnlockAudio")) $("btnUnlockAudio").classList.add("hidden");
      return true;
    } catch (err2) {
      const errStr = String(err2 || "");
      voiceDebug.lastError = `html-audio-play: ${errStr}`;
      voiceDebug.audibleConfirmed = false;
      // If browser blocked autoplay before user's first tap, queue instant replay on first click!
      if (/NotAllowedError|autoplay|user\s+didn't\s+interact/i.test(errStr)) {
        avatar.pendingAudioReplay = { blob: audioBlob, onDone };
        if ($("btnUnlockAudio")) $("btnUnlockAudio").classList.remove("hidden");
      }
      return false;
    }
  }

  function base64ToAudioBlob(base64Str, mimeType = "audio/mpeg") {
    const binStr = atob(base64Str);
    const len = binStr.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) bytes[i] = binStr.charCodeAt(i);
    return new Blob([bytes], { type: mimeType || "audio/mpeg" });
  }

  function base64ToAudioBlobUrl(base64Str, mimeType = "audio/mpeg") {
    return URL.createObjectURL(base64ToAudioBlob(base64Str, mimeType));
  }

  const LOCAL_TTS_ORIGIN = "http://127.0.0.1:8765";
  let localBridgeRetryAfter = 0;

  async function synthesizeViaBackend(text, explicitVoiceId = null) {
    const vid = (explicitVoiceId || voiceStudio.activeVoice || DEFAULT_VOICE_ID).trim();
    if (!text || !vid) return null;
    const meta = voiceStudio.voices.find((v) => v.id === vid);
    if (meta && meta._browserVoice) return null;

    if (IS_STATIC_DEMO && Date.now() < localBridgeRetryAfter) return null;
    const url = IS_STATIC_DEMO ? `${LOCAL_TTS_ORIGIN}/api/voices/preview` : "/api/voices/preview";
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), IS_STATIC_DEMO ? 1000 : 20000);
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          voice: vid,
          text,
          rate: getStudioRateStr(),
          pitch: getStudioPitchStr(),
        }),
        signal: ctrl.signal,
      });
      clearTimeout(timer);
      if (!resp.ok) return null;
      const data = await resp.json();
      if (data && data.ok && data.audio_base64) return data;
      return null;
    } catch (_) {
      clearTimeout(timer);
      if (IS_STATIC_DEMO) localBridgeRetryAfter = Date.now() + 30000;
      return null;
    }
  }

  async function synthesizePiperInBrowser(voiceId, text) {
    const vid = String(voiceId || DEFAULT_VOICE_ID).trim();
    if (!vid.startsWith("piper:")) return null;
    const modelId = vid.slice(vid.indexOf(":") + 1).trim();
    if (!window.JarvisPiperBrowser || !window.JarvisPiperBrowser.isSupportedModel(modelId)) return null;
    const rPct = $("voiceRateRange") ? parseInt($("voiceRateRange").value, 10) || 0 : 0;
    const speedMult = Math.max(0.65, Math.min(1.5, 1.0 + rPct / 100));
    const pill = $("voiceActivePill");
    const prevPillText = pill ? pill.textContent : "";
    try {
      const wavBlob = await window.JarvisPiperBrowser.synthesizeWavBlob(
        modelId,
        text,
        speedMult,
        (prog) => {
          if (prog && prog.pct > 0 && prog.pct < 100) {
            const shortV = (modelId.split("-")[1] || "voice").toUpperCase();
            if (pill) pill.textContent = `⏳ Loading ${shortV} ${prog.pct}%`;
            if ($("stateLabel") && avatar.state === "speaking") {
              $("stateLabel").textContent = `LOADING ${shortV} ${prog.pct}%`;
            }
          }
        }
      );
      if ($("stateLabel") && avatar.state === "speaking") $("stateLabel").textContent = "SPEAKING";
      if (pill && prevPillText) updateVoiceHeaderPills();
      return wavBlob;
    } catch (err) {
      if (pill && prevPillText) updateVoiceHeaderPills();
      voiceDebug.lastError = `piper-wasm: ${String(err)}`;
      console.warn("In-browser Piper WASM synthesis failed:", err);
      return null;
    }
  }

  async function speakInBrowser(text, base64Audio, expression, audioMime = "audio/mpeg", prebuiltBlob = null, explicitVoiceId = null) {
    if (!avatar.speakEnabled || !text) return;
    stopBrowserAudio();
    const mySeq = avatar.speechSeq;
    avatar.pausedForSpeech = true;
    avatar.agcPeakRms = 0.16;
    avatar.videoLips.reelPos = 0;
    avatar.videoLips.silenceSec = 0;
    stopRecognitionOnly();
    if (expression) setExpression(expression, 10000);
    setState("speaking");

    const activeId = (explicitVoiceId || voiceStudio.activeVoice || DEFAULT_VOICE_ID).trim();
    voiceDebug.activeVoice = activeId;

    const onDone = () => {
      if (mySeq !== avatar.speechSeq) return;
      avatar.ttsAnalyser = null;
      avatar.activeAudioEl = null;
      avatar.activeBufferSource = null;
      if (avatar.activeAudioBlobUrl) {
        try { URL.revokeObjectURL(avatar.activeAudioBlobUrl); } catch (_) { }
        avatar.activeAudioBlobUrl = null;
      }
      avatar.pausedForSpeech = false;
      avatar.exprHoldUntil = performance.now() + 2400;
      if (avatar.state === "speaking") setState("idle");
      if (avatar.handsFree) startRecognition({ continuous: true });
    };

    let audioBlob = prebuiltBlob || null;
    let finalMime = audioMime || (audioBlob ? audioBlob.type : "audio/mpeg");
    let sourceLabel = prebuiltBlob ? "piper-wasm" : (base64Audio ? "backend-ws" : "");

    if (!audioBlob && base64Audio) {
      try {
        audioBlob = base64ToAudioBlob(base64Audio, finalMime);
      } catch (err) {
        voiceDebug.lastError = `base64-decode: ${String(err)}`;
      }
    }

    // If caller didn't pre-attach audio (GitHub Pages replies, gestures, reminders), synthesize audibly with ZERO multi-minute stalls!
    if (!audioBlob) {
      const meta = voiceStudio.voices.find((v) => v.id === activeId);
      if (meta && meta._browserVoice) {
        voiceDebug.lastVoiceId = activeId;
        voiceDebug.lastSource = "browser-explicit";
        voiceDebug.lastMime = "speech-synthesis";
        voiceDebug.lastBlobSize = 0;
        voiceDebug.playbackEngine = "speech-synthesis";
        voiceDebug.audibleConfirmed = true;
        voiceDebug.playCount++;
        speakFallbackSynth(text, onDone, meta._browserVoice);
        return;
      }

      // 1. Instant bundled genuine Pratham MP3 clip (<80ms on BOTH Localhost + GitHub Pages for camera, gestures & greetings!)
      if (!audioBlob && activeId === DEFAULT_VOICE_ID) {
        const clipBlob = await fetchInstantPrathamClipBlob(text);
        if (mySeq !== avatar.speechSeq) return;
        if (clipBlob && clipBlob.size > 1000) {
          audioBlob = clipBlob;
          finalMime = "audio/mpeg";
          sourceLabel = "pratham-clip";
        }
      }

      // 2. Try backend/local server for any dynamic reply (localhost always; GitHub Pages fast 1s check if local PC server is running)
      if (!audioBlob) {
        const liveSynth = await synthesizeViaBackend(text, activeId);
        if (mySeq !== avatar.speechSeq) return;
        if (liveSynth && liveSynth.audio_base64) {
          finalMime = liveSynth.mime || "audio/mpeg";
          audioBlob = base64ToAudioBlob(liveSynth.audio_base64, finalMime);
          sourceLabel = IS_STATIC_DEMO ? "local-bridge" : "backend-api";
        }
      }

      // 3. Native in-browser Piper WebAssembly (ONLY block if already loaded/cached; never stall 3+ minutes on cold 63MB HF download!)
      if (!audioBlob && activeId.startsWith("piper:") && window.JarvisPiperBrowser) {
        const mId = activeId.slice(activeId.indexOf(":") + 1).trim();
        const readyNow = window.JarvisPiperBrowser.isReady(mId) || (await window.JarvisPiperBrowser.isCached(mId));
        if (mySeq !== avatar.speechSeq) return;
        if (readyNow) {
          const wasmBlob = await synthesizePiperInBrowser(activeId, text);
          if (mySeq !== avatar.speechSeq) return;
          if (wasmBlob && wasmBlob.size > 44) {
            audioBlob = wasmBlob;
            finalMime = "audio/wav";
            sourceLabel = "piper-wasm";
          }
        } else {
          // Kick off silent background caching so future replies use genuine Pratham ONNX automatically!
          window.JarvisPiperBrowser.warmup(mId).catch(() => { });
        }
      }

      // 4. If user picked a server-only voice on GitHub Pages with no local server, use cached Pratham WASM if ready
      if (!audioBlob && IS_STATIC_DEMO && !activeId.startsWith("piper:") && window.JarvisPiperBrowser) {
        const defId = DEFAULT_VOICE_ID.slice(DEFAULT_VOICE_ID.indexOf(":") + 1).trim();
        const defReady = window.JarvisPiperBrowser.isReady(defId) || (await window.JarvisPiperBrowser.isCached(defId));
        if (mySeq !== avatar.speechSeq) return;
        if (defReady) {
          const defaultWasmBlob = await synthesizePiperInBrowser(DEFAULT_VOICE_ID, text);
          if (mySeq !== avatar.speechSeq) return;
          if (defaultWasmBlob && defaultWasmBlob.size > 44) {
            audioBlob = defaultWasmBlob;
            finalMime = "audio/wav";
            sourceLabel = "piper-wasm-default";
          }
        } else {
          window.JarvisPiperBrowser.warmup(defId).catch(() => { });
        }
      }
    }

    if (mySeq !== avatar.speechSeq) return;

    if (audioBlob && audioBlob.size > 44) {
      voiceDebug.lastVoiceId = activeId;
      voiceDebug.lastSource = sourceLabel || "audio-blob";
      voiceDebug.lastMime = finalMime;
      voiceDebug.lastBlobSize = audioBlob.size;
      voiceDebug.playCount++;

      const played = await playAudioBlobReliably(audioBlob, onDone, mySeq);
      if (played || avatar.pendingAudioReplay) {
        return;
      }
    }

    if (mySeq !== avatar.speechSeq) return;
    voiceDebug.lastVoiceId = activeId;
    voiceDebug.lastSource = "browser-fallback";
    voiceDebug.playbackEngine = "speech-synthesis";
    voiceDebug.audibleConfirmed = "speechSynthesis" in window;
    voiceDebug.playCount++;
    voiceDebug.fallbackCount++;
    speakFallbackSynth(text, onDone);
  }

  let cachedBrowserVoices = [];
  if ("speechSynthesis" in window) {
    const refreshVoices = () => {
      try {
        cachedBrowserVoices = window.speechSynthesis.getVoices() || [];
      } catch (_) { }
    };
    refreshVoices();
    window.speechSynthesis.onvoiceschanged = refreshVoices;
  }

  function pickIndianMaleBrowserVoice(isHindi) {
    const voices = cachedBrowserVoices.length
      ? cachedBrowserVoices
      : (window.speechSynthesis.getVoices() || []);
    if (!voices.length) return null;
    // Honour user's saved favourite voice on static/GitHub Pages mode first
    try {
      const savedUri = localStorage.getItem("jarvis_static_voice_uri");
      if (savedUri) {
        const chosen = voices.find((v) => v.voiceURI === savedUri || v.name === savedUri);
        if (chosen) return chosen;
      }
    } catch (_) { }
    const isFemaleName = (n) => /female|swara|neerja|heera|kalpana|zira|samantha|aria|jenny|sonia|libby|natasha|ava|emma|veena/i.test(n);
    const isMaleName = (n) => /prabhat|madhur|ravi|hemant|male|ryan|daniel|george|andrew|guy|david|mark|arjun/i.test(n);
    const score = (v) => {
      const lang = String(v.lang || "");
      const name = String(v.name || "");
      let s = 0;
      if (isHindi) {
        if (/^hi-IN$/i.test(lang)) s += 60;
        else if (/^en-IN$/i.test(lang)) s += 42;
        else if (/^hi/i.test(lang)) s += 35;
      } else {
        if (/^en-IN$/i.test(lang)) s += 60;
        else if (/^hi-IN$/i.test(lang)) s += 45;
        else if (/^en-GB$/i.test(lang)) s += 20;
        else if (/^en/i.test(lang)) s += 12;
      }
      if (/prabhat|madhur|ravi|hemant/i.test(name)) s += 50;
      else if (isMaleName(name)) s += 28;
      if (isFemaleName(name)) s -= 45;
      if (/natural|online|google/i.test(name)) s += 10;
      return s;
    };
    return [...voices].sort((a, b) => score(b) - score(a))[0] || null;
  }

  function speakFallbackSynth(text, onDone, explicitVoice = null, rateOverride = null, pitchOverride = null) {
    if (!("speechSynthesis" in window)) {
      onDone();
      return;
    }
    try {
      const utter = new SpeechSynthesisUtterance(text);
      const isHindi = /[\u0900-\u097F]/.test(text);
      const preferred = explicitVoice || pickIndianMaleBrowserVoice(isHindi);
      utter.lang = (preferred && preferred.lang) || (isHindi ? "hi-IN" : "en-IN");
      if (preferred) utter.voice = preferred;
      utter.volume = 1.0;
      utter.rate = rateOverride != null ? rateOverride : 0.98;
      utter.pitch = pitchOverride != null ? pitchOverride : 0.92;
      utter.onend = onDone;
      utter.onerror = onDone;
      window.speechSynthesis.speak(utter);
      try { window.speechSynthesis.resume(); } catch (_) { }
    } catch (_) {
      onDone();
    }
  }

  // =========================================================================
  // 8. WebSocket Real-Time Engine Bridge
  // =========================================================================
  function openBrowserUrl(url) {
    if (!url || !/^https?:\/\//i.test(url)) return false;
    const now = performance.now();
    if (avatar.lastOpenedUrl === url && now - avatar.lastOpenedAt < 2500) {
      return true;
    }
    avatar.lastOpenedUrl = url;
    avatar.lastOpenedAt = now;

    // Do NOT pass "noopener" in features string, otherwise browsers return null even on success
    const win = window.open(url, "_blank");
    if (win) {
      try { win.opener = null; } catch (_) { }
      return true;
    }
    // Popup blocker blocked auto-open (e.g. Hands-Free without recent click): trigger OS fallback + show button
    if (!IS_STATIC_DEMO && avatar.ws && avatar.connected) {
      avatar.ws.send(JSON.stringify({ type: "open_url_os", url }));
    }
    return false;
  }

  function showBentoCard(card) {
    if (!card) return;
    const el = $("bentoCard");
    if (!el) return;
    el.classList.remove("hidden", "blocked");
    if (card.status === "blocked" || card.status === "error") el.classList.add("blocked");
    $("bentoIcon").textContent = card.icon || "⚙";
    $("bentoTitle").textContent = card.title || "Action";
    $("bentoSub").textContent = card.subtitle || "";

    const barWrap = $("bentoBarWrap");
    if (typeof card.progress === "number") {
      barWrap.classList.remove("hidden");
      $("bentoBarFill").style.width = `${Math.max(0, Math.min(100, card.progress))}%`;
    } else {
      barWrap.classList.add("hidden");
    }

    const metricsEl = $("bentoMetrics");
    const metrics = Array.isArray(card.metrics) ? card.metrics : [];
    metricsEl.innerHTML = metrics
      .map(
        (m) =>
          `<div class="bento-metric"><div class="bento-metric-label">${String(m.label || "")}</div><div class="bento-metric-val">${String(m.value || "")}</div></div>`
      )
      .join("");

    const openBtn = $("bentoOpenBtn");
    if (openBtn) {
      const targetUrl = card.url || card.open_url;
      if (targetUrl && /^https?:\/\//i.test(targetUrl)) {
        openBtn.href = targetUrl;
        openBtn.textContent = `↗ Open ${card.title || "Link"}`;
        openBtn.classList.remove("hidden");
      } else {
        openBtn.classList.add("hidden");
      }
    }

    clearTimeout(avatar.cardTimer);
    avatar.cardTimer = setTimeout(() => el.classList.add("hidden"), 9000);
  }

  function flashTool(skillName) {
    const badge = $("toolBadge");
    badge.textContent = `⚙ ${skillName}`;
    badge.classList.remove("hidden");
    clearTimeout(avatar.toolTimer);
    avatar.toolTimer = setTimeout(() => badge.classList.add("hidden"), 4500);
  }

  function showConfirm(data) {
    avatar.pendingToken = data.token;
    $("confirmText").textContent = data.description || `Confirm ${data.skill_name}?`;
    $("confirmBar").classList.remove("hidden");
    setExpression("serious", 15000);
  }

  function hideConfirm() {
    avatar.pendingToken = null;
    $("confirmBar").classList.add("hidden");
  }

  // =========================================================================
  // 8a. Standalone Live Web Engine (Runs Automatically on GitHub Pages)
  // =========================================================================
  const staticChatHistory = [];
  const STATIC_SITES = {
    google: "https://www.google.com",
    youtube: "https://www.youtube.com",
    gmail: "https://mail.google.com",
    github: "https://github.com",
    instagram: "https://www.instagram.com",
    linkedin: "https://www.linkedin.com",
    chatgpt: "https://chatgpt.com",
    gemini: "https://gemini.google.com",
    reddit: "https://www.reddit.com",
    netflix: "https://www.netflix.com",
    spotify: "https://open.spotify.com",
    whatsapp: "https://web.whatsapp.com",
    wikipedia: "https://en.wikipedia.org",
    twitter: "https://x.com",
    x: "https://x.com",
  };
  const STATIC_JOKES = [
    "Why do programmers prefer dark mode? Because light attracts bugs! Ha ha!",
    "Why did the neural network go to therapy? It had too many deep issues and kept overfitting its past! Ha ha!",
    "I told my Python script a joke about recursion, and it's still laughing... and laughing... and laughing!",
  ];

  async function deliverStaticReply(replyText, expression = "smiling", provider = "web-ai", card = null) {
    setChatTyping(false);
    $("liveJarvis").textContent = replyText;
    appendChatMessage("assistant", replyText, provider);
    staticChatHistory.push({ role: "assistant", content: replyText });
    if (staticChatHistory.length > 16) staticChatHistory.splice(0, staticChatHistory.length - 16);
    if (card) showBentoCard(card);
    setExpression(expression, 6000);
    if (avatar.speakEnabled) {
      await speakInBrowser(replyText, null, expression);
    } else {
      setState("idle");
    }
  }

  async function handleStaticCommand(rawText) {
    const cleaned = rawText.replace(/^(?:hey\s+jarvis|ok\s+jarvis|jarvis)[,\s.!?]*/i, "").trim();
    const low = cleaned.toLowerCase().replace(/[.!?]+$/g, "").trim();
    staticChatHistory.push({ role: "user", content: rawText });

    if (!cleaned || /^(?:hi|hello|hey|yo|namaste)(?:\s+(?:there|jarvis|buddy|bud|man|bro|friend))*$/i.test(low)) {
      const lines = [
        "Hey there! Good to see you — what's on your mind today?",
        "Hey! I'm live right here in your browser. Talk, type, or drag to rotate me 360°!",
      ];
      return deliverStaticReply(lines[Math.floor(Math.random() * lines.length)], "smiling", "jarvis");
    }
    if (/\b(?:what'?s up|whats up|what'?s going on|how are you|how'?s it going)\b/i.test(low)) {
      return deliverStaticReply("Doing great and running smoothly right here in your browser! How's your day going?", "happy", "jarvis");
    }
    if (/\b(?:tell me a joke|make me laugh|say something funny)\b/i.test(low)) {
      return deliverStaticReply(STATIC_JOKES[Math.floor(Math.random() * STATIC_JOKES.length)], "laughing", "jarvis");
    }
    if (/\b(?:flip a coin|toss a coin|heads or tails)\b/i.test(low)) {
      return deliverStaticReply(`I flipped a coin — it landed on ${Math.random() < 0.5 ? "Heads" : "Tails"}!`, "happy", "jarvis");
    }
    if (/\b(?:roll a dice|roll a die|roll dice)\b/i.test(low)) {
      return deliverStaticReply(`You rolled a ${1 + Math.floor(Math.random() * 6)}!`, "happy", "jarvis");
    }
    if (/^(?:क्या\s+हाल\s+है|क्या\s+हाल|कैसे\s+हो|नमस्ते|नमस्कार|और\s+भाई|सब\s+बढ़िया)$/.test(cleaned.replace(/[.!?।]+$/g, "").trim())) {
      return deliverStaticReply("सब बढ़िया है भाई! आप बताओ, आज क्या चल रहा है?", "smiling", "jarvis");
    }
    if (/^(?:kya\s+haal\s+hai|kya\s+haal|kaise\s+ho|aur\s+bhai|sab\s+badhiya|kya\s+chal\s+raha\s+hai)(?:\s+(?:bhai|yaar|bro|dost))?$/i.test(low)) {
      return deliverStaticReply("Sab badhiya hai bhai! Tum batao, aaj kya chal raha hai?", "smiling", "jarvis");
    }
    if (/\b(?:what time|current time|today'?s date|what date|kitne\s+baje|time\s+kya\s+hua)\b|(?:कितने\s+बजे|समय\s+क्या\s+हुआ)/i.test(low)) {
      const now = new Date();
      return deliverStaticReply(`It is ${now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })} on ${now.toDateString()}.`, "smiling", "clock");
    }
    if (/^(?:smile|be happy|laugh|be serious|look angry|look sad|be surprised|neutral)$/i.test(low)) {
      const map = { smile: "smiling", "be happy": "happy", laugh: "laughing", "be serious": "serious", "look angry": "angry", "look sad": "sad", "be surprised": "surprised", neutral: "neutral" };
      const expr = map[low] || "smiling";
      return deliverStaticReply(`Switching to ${expr} mode!`, expr, "expression");
    }

    // Open websites / YouTube / Google directly (English + Hinglish)
    const openMatch =
      cleaned.match(/^(?:open|launch|go\s+to|visit)\s+(?:the\s+)?(.+)$/i) ||
      cleaned.match(/^(.+?)\s+(?:khol\s+do|kholo|open\s+karo)$/i);
    if (openMatch) {
      const target = openMatch[1].trim().replace(/[.!?]+$/, "");
      const tLow = target.toLowerCase();
      const url = STATIC_SITES[tLow] || (/^https?:\/\//i.test(target) ? target : /\.[a-z]{2,}$/i.test(tLow) ? `https://${tLow}` : null);
      if (url) {
        openBrowserUrl(url);
        return deliverStaticReply(`Opening ${target} now.`, "smiling", "web", {
          icon: "🌐", title: target.toUpperCase(), subtitle: url, status: "ok", url,
          metrics: [{ label: "MODE", value: "DIRECT OPEN" }],
        });
      }
    }
    const ytMatch = cleaned.match(/\b(?:play|search)\s+(.+?)\s+on\s+youtube\b/i);
    if (ytMatch) {
      const q = ytMatch[1].trim();
      const url = `https://www.youtube.com/results?search_query=${encodeURIComponent(q)}`;
      openBrowserUrl(url);
      return deliverStaticReply(`Opening YouTube for "${q}".`, "happy", "youtube", {
        icon: "▶", title: `YouTube: ${q}`, subtitle: "Direct Browser Launch", status: "ok", url,
      });
    }

    // Live Weather via Open-Meteo (English + Hinglish, CORS-enabled, zero API key)
    const wxMatch =
      low.match(/^(?:(?:bhai|yaar|jarvis)[\s,]+)?([a-z\s,]+?)\s+(?:ka|ki|mein|me)\s+(?:weather|temperature|mausam)(?:\s+(?:batao|kaisa\s+hai|kya\s+hai))?$/i) ||
      low.match(/\b(?:weather|temperature|forecast|mausam)(?:\s+(?:in|for|at)\s+([a-z\s,]+?))?(?:\s+(?:right\s+now|currently|today|now|outside|batao|kaisa\s+hai))?$/i);
    if (wxMatch) {
      const city = ((wxMatch[1] || "Jabalpur").replace(/\s+(?:right\s+now|currently|today|now|outside|batao|kaisa\s+hai|kya\s+hai)$/i, "")).trim();
      try {
        const geo = await fetch(`https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=1&language=en&format=json`).then((r) => r.json());
        const loc = (geo.results || [])[0];
        if (loc) {
          const wx = await fetch(`https://api.open-meteo.com/v1/forecast?latitude=${loc.latitude}&longitude=${loc.longitude}&current=temperature_2m,relative_humidity_2m,wind_speed_10m`).then((r) => r.json());
          const cur = wx.current || {};
          const place = `${loc.name}${loc.country ? ", " + loc.country : ""}`;
          return deliverStaticReply(
            `In ${place}, it's currently ${cur.temperature_2m}°C with ${cur.relative_humidity_2m}% humidity and ${cur.wind_speed_10m} km/h wind.`,
            "smiling",
            "open-meteo",
            {
              icon: "🌤", title: place, subtitle: "Live Weather", status: "ok",
              metrics: [
                { label: "TEMP", value: `${cur.temperature_2m}°C` },
                { label: "HUMIDITY", value: `${cur.relative_humidity_2m}%` },
                { label: "WIND", value: `${cur.wind_speed_10m} km/h` },
              ],
            }
          );
        }
      } catch (_) { }
    }

    // Explicit Wikipedia lookup
    const wikiMatch = cleaned.match(/^(?:who\s+(?:is|was)|tell\s+(?:me\s+)?about|explain|define|wikipedia)\s+(.+)$/i);
    if (wikiMatch) {
      const topic = wikiMatch[1].trim().replace(/[?.!]+$/, "");
      try {
        const osr = await fetch(`https://en.wikipedia.org/w/api.php?action=opensearch&search=${encodeURIComponent(topic)}&limit=1&format=json&origin=*`).then((r) => r.json());
        const title = (osr[1] || [])[0] || topic;
        const sum = await fetch(`https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title.replace(/ /g, "_"))}`).then((r) => r.json());
        if (sum && sum.extract) {
          const short = sum.extract.split(/(?<=[.!?])\s+/).slice(0, 2).join(" ");
          return deliverStaticReply(short, "thinking", "wikipedia", {
            icon: "📚", title: sum.title || title, subtitle: "Wikipedia Live", status: "ok",
            url: (sum.content_urls && sum.content_urls.desktop && sum.content_urls.desktop.page) || "",
          });
        }
      } catch (_) { }
    }

    // Primary Multimodal Cloud Brain (Google Gemini 2.5 Flash + Search Grounding + Live Camera Frame)
    const gem = getBrowserGeminiConfig();
    if (gem.key && window.JarvisCameraVision && window.JarvisCameraVision.askGeminiChat) {
      try {
        const vid = $("cameraVideo");
        const cv = window.JarvisCameraVision;
        const liveImg = cameraState.active && vid && vid.videoWidth > 0 ? captureVideoFrameJpeg(vid, 640) : null;
        const sensorHints = liveImg
          ? cv.summarizeScene(cameraState.detections, cameraState.metrics, {
              faceExpression: cameraState.faceExpression,
              handGesture: cameraState.handGesture,
            })
          : "";
        const gemRes = await cv.askGeminiChat(gem.key, gem.model, staticChatHistory, {
          imageB64: liveImg,
          sensorHints,
          useSearch: true,
        });
        if (gemRes && gemRes.text) {
          return deliverStaticReply(
            gemRes.text,
            inferInterimExpression(gemRes.text) || "smiling",
            `gemini/${gemRes.model || gem.model}`
          );
        }
      } catch (_) { }
    }

    // Live Conversational AI Chat (Pollinations anonymous GPT-OSS 20B — mirrors English/Hindi/Hinglish!)
    try {
      const sysPrompt =
        "You are JARVIS, a personal voice assistant. Mirror the user's language naturally (Devanagari Hindi for Hindi, casual Roman Hinglish for Hinglish, English for English). Keep replies warm and concise (1-2 short sentences like talking to a sharp friend). Never dump encyclopedia facts on casual chat.";
      const msgs = [{ role: "system", content: sysPrompt }, ...staticChatHistory.slice(-12)];
      const resp = await fetch("https://text.pollinations.ai/openai", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "openai-fast", messages: msgs, temperature: 0.7, max_tokens: 420 }),
      });
      if (resp.ok) {
        const data = await resp.json();
        const txt = String((((data.choices || [])[0] || {}).message || {}).content || "")
          .replace(/<think>[\s\S]*?<\/think>/gi, "")
          .trim();
        if (txt) return deliverStaticReply(txt, inferInterimExpression(txt) || "smiling", "live-ai");
      }
    } catch (_) { }

    return deliverStaticReply("Good point — tell me more! For full local PC control & cloned voice, run `python main.py` locally.", "smiling", "jarvis");
  }

  function connectWebSocket() {
    if (IS_STATIC_DEMO) {
      avatar.connected = true;
      $("connDot").classList.add("online");
      setState("idle");
      updateBrainBadge({ provider: "free-ai", model: "live-web-demo" });
      if ($("btnLocalMic")) $("btnLocalMic").classList.add("hidden");
      if ($("brainPillLabel")) {
        let hasGem = false;
        try { hasGem = Boolean(localStorage.getItem(STATIC_GEMINI_KEY_STORAGE)); } catch (_) { }
        $("brainPillLabel").textContent = hasGem ? "🧠 Gemini Vision AI" : "🌐 Live Web AI";
      }
      if (!chatHistoryLoaded) {
        chatHistoryLoaded = true;
        appendChatMessage("assistant", "Hey there! You're viewing J.A.R.V.I.S. live — talk, type, open 📷 Camera so I can see and interact with you, or drag my face 360°!", "jarvis");
      }
      loadAllVoices();
      return;
    }

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    avatar.ws = ws;

    ws.onopen = () => {
      avatar.connected = true;
      $("connDot").classList.add("online");
      setState("idle");
      loadChatHistory();
    };

    ws.onclose = () => {
      avatar.connected = false;
      $("connDot").classList.remove("online");
      $("stateLabel").textContent = "RECONNECTING...";
      setTimeout(connectWebSocket, 1800);
    };

    ws.onmessage = (evt) => {
      const { type, payload } = JSON.parse(evt.data);
      switch (type) {
        case "hello":
          if (payload && payload.ui_version && String(payload.ui_version) !== ASSET_VER) {
            window.location.reload();
            return;
          }
          applyStatus(payload);
          break;
        case "state_changed":
          if (isAudioPlaying() && payload.state === "idle") break;
          setState(payload.state);
          if (payload.state === "listening") setExpression("listening", 0);
          else if (payload.state === "processing") setExpression("thinking", 0);
          break;
        case "expression_changed":
          if (payload.expression) setExpression(payload.expression, 6000);
          break;
        case "audio_level":
          avatar.anim.audioLevel = Math.min(1, Number(payload.level || 0));
          break;
        case "transcript_final":
          $("liveYou").textContent = `"${payload.text}"`;
          appendChatMessage("user", payload.text, "voice");
          setChatTyping(true);
          triggerNod(3.4, 220);
          break;
        case "tool_called":
          setState("executing");
          setExpression("thinking", 0);
          flashTool(payload.skill);
          break;
        case "action_card":
          showBentoCard(payload);
          if (payload && payload.open_url) {
            const opened = openBrowserUrl(payload.open_url);
            if (!opened && $("bentoSub")) {
              $("bentoSub").textContent = "Allow pop-ups once in address bar for instant auto-open, or click below.";
            }
          }
          break;
        case "response_final": {
          $("liveJarvis").textContent = payload.text || "";
          setChatTyping(false);
          if (payload.text) appendChatMessage("assistant", payload.text, payload.provider || "jarvis");
          hideConfirm();
          if (payload.card) showBentoCard(payload.card);
          if (payload.open_url) {
            const opened = openBrowserUrl(payload.open_url);
            if (!opened && $("bentoSub")) {
              $("bentoSub").textContent = "Allow pop-ups once in address bar for instant auto-open, or click below.";
            }
          }
          const expr = payload.expression || "smiling";
          setExpression(expr, 5500);
          if (avatar.speakEnabled && payload.text) {
            speakInBrowser(payload.text, payload.audio_base64, expr, payload.audio_mime);
          }
          break;
        }
        case "confirmation_requested":
          showConfirm(payload);
          break;
        case "reminder_triggered":
          $("liveJarvis").textContent = payload.alert || `Reminder: ${payload.message}`;
          appendChatMessage("assistant", payload.alert || `Reminder: ${payload.message}`, "reminder");
          setExpression("surprised", 4500);
          if (avatar.speakEnabled) speakInBrowser(payload.alert || payload.message, null, "surprised");
          break;
        case "proactive_alert": {
          const alertMsg = payload.message || payload.title || "Proactive system alert.";
          appendChatMessage("assistant", alertMsg, "proactive");
          showBentoCard({
            icon: payload.icon || "⚡",
            title: payload.title || "Proactive Alert",
            subtitle: alertMsg.slice(0, 110),
            status: payload.kind === "battery_low" || payload.kind === "memory_pressure" ? "blocked" : "ok",
            metrics: [{ label: "TRIGGER", value: String(payload.kind || "EVENT").toUpperCase() }],
          });
          if (avatar.state === "idle" && !isAudioPlaying()) {
            $("liveJarvis").textContent = alertMsg;
            setExpression(payload.expression || "serious", 5500);
            if (avatar.speakEnabled && payload.speak) {
              speakInBrowser(alertMsg, null, payload.expression || "serious");
            }
          }
          break;
        }
        case "local_voice_status":
          $("liveJarvis").textContent = payload.message || "";
          fetch("/api/status")
            .then((r) => r.json())
            .then(applyStatus)
            .catch(() => { });
          break;
        case "settings_updated":
          if (payload && payload.status) applyStatus(payload.status);
          break;
        case "error":
          setChatTyping(false);
          setExpression("sad", 4000);
          $("liveJarvis").textContent = payload.message || "An error occurred.";
          if (payload.message) appendChatMessage("assistant", payload.message, "error");
          break;
      }
    };
  }

  function updateBrainBadge(llmInfo) {
    const label = $("brainPillLabel");
    const dot = $("brainDot");
    if (!label || !llmInfo) return;
    const prov = String(llmInfo.provider || "web-knowledge").toLowerCase();
    const isCloud =
      prov === "gemini" ||
      prov === "openai" ||
      prov === "groq" ||
      prov === "ollama" ||
      prov === "free-ai";
    const names = {
      gemini: "Gemini AI",
      openai: "OpenAI",
      groq: "Groq AI",
      ollama: "Ollama AI",
      "free-ai": "Live Chat AI",
      "web-knowledge": "Knowledge AI",
      offline: "Offline Chat",
    };
    label.textContent = `🧠 ${names[prov] || prov.toUpperCase()}`;
    if (dot) dot.classList.toggle("cloud", isCloud);
  }

  function applyStatus(status) {
    if (!status) return;
    avatar.localVoiceActive = !!status.local_voice_active;
    $("btnLocalMic").classList.toggle("live", avatar.localVoiceActive);
    $("btnLocalMic").textContent = avatar.localVoiceActive ? "🖥 Py Mic ON" : "🖥 Py Mic";
    if (status.llm) updateBrainBadge(status.llm);
    if (status.config) {
      avatar.speakEnabled = !!status.config.speak_responses;
      $("btnVoice").classList.toggle("active", avatar.speakEnabled);
      $("btnVoice").textContent = avatar.speakEnabled ? "🔊 Voice ON" : "🔇 Voice OFF";
      const cfgVoice = status.config.cloned_voice_enabled
        ? "cloned"
        : (status.config.edge_tts_voice || "piper:hi_IN-pratham-medium");
      if (cfgVoice) {
        voiceStudio.activeVoice = cfgVoice;
        updateVoiceHeaderPills();
        if ($("voiceDrawer") && !$("voiceDrawer").classList.contains("hidden")) {
          renderVoiceStudio();
        }
      }
      if (status.config.language) {
        avatar.sttLang = status.config.language;
        if ($("btnLangToggle")) {
          $("btnLangToggle").textContent = avatar.sttLang.toLowerCase().startsWith("hi") ? "🌐 HI-IN" : "🌐 EN-IN";
        }
      }
    }
    if (status.pending_confirmation) showConfirm(status.pending_confirmation);
    setState(status.state || "idle");
  }

  // =========================================================================
  // 8b. Translucent Liquid-Glass Typing Chat Drawer (Unified Voice + Text Log)
  // =========================================================================
  let lastChatUserText = "";
  let lastChatUserAt = 0;
  let chatHistoryLoaded = false;

  function setChatTyping(isTyping) {
    const el = $("chatTyping");
    if (el) el.classList.toggle("hidden", !isTyping);
  }

  function appendChatMessage(role, text, metaLabel = "", timeStr = "") {
    const list = $("chatMessages");
    const content = String(text || "").trim();
    if (!list || !content) return;

    // Deduplicate immediate echo when sendCommand already pushed the typed user message
    const now = performance.now();
    if (role === "user") {
      if (content === lastChatUserText && now - lastChatUserAt < 2500) return;
      lastChatUserText = content;
      lastChatUserAt = now;
    }

    const wrap = document.createElement("div");
    wrap.className = `chat-msg ${role === "user" ? "user" : "assistant"}`;

    const body = document.createElement("div");
    body.textContent = content;
    wrap.appendChild(body);

    const stamp =
      timeStr ||
      new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    const meta = document.createElement("div");
    meta.className = "chat-meta";
    meta.textContent = metaLabel ? `${metaLabel} • ${stamp}` : stamp;
    wrap.appendChild(meta);

    list.appendChild(wrap);
    list.scrollTop = list.scrollHeight;
  }

  async function loadChatHistory() {
    if (chatHistoryLoaded) return;
    chatHistoryLoaded = true;
    const list = $("chatMessages");
    if (!list) return;
    try {
      const data = await fetch("/api/history?limit=30").then((r) => r.json());
      const msgs = Array.isArray(data.messages) ? data.messages : [];
      list.innerHTML = "";
      if (!msgs.length) {
        appendChatMessage("assistant", "Hey there! You can speak or type right here anytime.", "jarvis");
        return;
      }
      for (const m of msgs) {
        const role = m.role === "user" ? "user" : "assistant";
        appendChatMessage(role, m.content, role === "user" ? "you" : "jarvis");
      }
    } catch (_) {
      appendChatMessage("assistant", "Hey there! You can speak or type right here anytime.", "jarvis");
    }
  }

  function toggleChatDrawer(forceState) {
    const drawer = $("chatDrawer");
    const btn = $("btnChatToggle");
    if (!drawer) return;
    const shouldOpen =
      typeof forceState === "boolean" ? forceState : drawer.classList.contains("hidden");
    drawer.classList.toggle("hidden", !shouldOpen);
    if (btn) btn.classList.toggle("active", shouldOpen);
    if (shouldOpen) {
      loadChatHistory();
      const inp = $("chatInput");
      if (inp) {
        inp.focus();
        const list = $("chatMessages");
        if (list) list.scrollTop = list.scrollHeight;
      }
    }
  }

  function sendCommand(text, source = "avatar_voice") {
    const cleaned = (text || "").trim();
    if (!cleaned) return;
    stopBrowserAudio();
    $("liveYou").textContent = `"${cleaned}"`;
    appendChatMessage("user", cleaned, source === "chat_text" ? "typed" : "voice");
    setChatTyping(true);
    setState("processing");
    const preExpr = inferInterimExpression(cleaned);
    setExpression(preExpr || "thinking", 3000);
    triggerNod(3.0, 200);

    // Interactive Browser Camera & Live Vision Commands (Works identically on Localhost + GitHub Pages)
    if (window.JarvisCameraVision) {
      const camIntent = window.JarvisCameraVision.classifyCameraIntent(cleaned, cameraState.active);
      if (camIntent) {
        handleCameraVoiceOrChatIntent(camIntent);
        return;
      }
    }

    if (IS_STATIC_DEMO) {
      handleStaticCommand(cleaned);
      return;
    }

    if (avatar.ws && avatar.connected) {
      avatar.ws.send(
        JSON.stringify({
          type: "command",
          text: cleaned,
          source,
          speak: avatar.speakEnabled,
          browser_audio: true,
        })
      );
    }
  }

  // =========================================================================
  // 9. Browser Voice Recognition
  // =========================================================================
  const SpeechRecognitionAPI = window.SpeechRecognition || window.webkitSpeechRecognition;

  async function ensureMicAnalyser() {
    if (avatar.micAnalyser) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ac = ensureAudioContext();
      const src = ac.createMediaStreamSource(stream);
      const analyser = ac.createAnalyser();
      analyser.fftSize = 128;
      analyser.smoothingTimeConstant = 0.68;
      src.connect(analyser);
      avatar.micAnalyser = analyser;
      avatar.freqBins = new Uint8Array(analyser.frequencyBinCount);
    } catch (_) { }
  }

  const TURN_INCOMPLETE_TAIL = new Set([
    "a", "an", "the", "and", "or", "but", "so", "because", "if", "when", "while",
    "that", "which", "who", "to", "for", "of", "in", "on", "at", "with", "about",
    "from", "into", "by", "um", "uh", "erm", "hmm", "like", "well", "open",
    "launch", "search", "remind", "remember", "explain", "define", "tell", "play",
    "set", "change", "adjust", "turn", "switch", "run", "delete", "kill", "thinking", "want",
    "aur", "ya", "lekin", "par", "kyunki", "toh", "phir", "mein", "ka", "ki", "ke", "ko", "se", "khol", "batao",
    "और", "या", "लेकिन", "क्योंकि", "तो", "फिर", "में", "का", "की", "के", "को", "से",
  ]);
  const TURN_SHORT_COMPLETE = new Set([
    "stop", "cancel", "yes", "no", "confirm", "abort", "help", "mute", "unmute",
    "hi", "hello", "hey", "jarvis", "hey jarvis", "ok jarvis", "bye", "goodbye",
    "pause", "resume", "next", "previous",
    "namaste", "नमस्ते", "रुको", "हाँ", "नहीं",
  ]);
  const TURN_NOISE_FILLERS = new Set(["uh", "um", "erm", "hm", "hmm", "ah", "oh", "eh", "mm", "mhm"]);

  function clearTurnBuffer() {
    if (avatar.turnTimer) {
      clearTimeout(avatar.turnTimer);
      avatar.turnTimer = null;
    }
    avatar.turnBuffer = "";
  }

  function computeTurnWaitMs(text) {
    // Unicode-aware strip preserves Devanagari Hindi & English characters cleanly
    const clean = (text || "").toLowerCase().replace(/[^\p{L}\p{M}\p{N}\s']/gu, "").trim();
    if (!clean) return 850;
    if (TURN_SHORT_COMPLETE.has(clean)) return 420;
    const words = clean.split(/\s+/);
    const last = words[words.length - 1] || "";
    if (TURN_INCOMPLETE_TAIL.has(last) || /[,\-:]$/.test((text || "").trim())) {
      return 1650;
    }
    return 850; // 700-900ms natural pause window before finalizing a spoken turn
  }

  function flushTurnBuffer() {
    if (avatar.turnTimer) {
      clearTimeout(avatar.turnTimer);
      avatar.turnTimer = null;
    }
    const text = (avatar.turnBuffer || "").trim();
    avatar.turnBuffer = "";
    if (!text) return;
    const norm = text.toLowerCase().replace(/[^\p{L}\p{M}\p{N}\s]/gu, "").trim();
    if (!norm || (norm.length < 2 && !/^\d+$/.test(norm)) || TURN_NOISE_FILLERS.has(norm)) {
      $("liveYou").textContent = "";
      return;
    }
    sendCommand(text, avatar.turnSource || "ptt_voice");
  }

  function stopRecognitionOnly() {
    clearTurnBuffer();
    if (avatar.recognition) {
      try {
        avatar.recognition.onend = null;
        avatar.recognition.stop();
      } catch (_) { }
      avatar.recognition = null;
    }
  }

  async function startRecognition({ continuous }) {
    if (!SpeechRecognitionAPI) {
      $("liveJarvis").textContent =
        "Use Chrome or Edge for browser voice, or click Py Mic / ⌨.";
      return;
    }
    stopBrowserAudio();
    stopRecognitionOnly();
    await ensureMicAnalyser();

    const rec = new SpeechRecognitionAPI();
    rec.lang = avatar.sttLang || "en-IN";
    rec.interimResults = true;
    rec.continuous = continuous;
    avatar.turnSource = continuous ? "hands_free_voice" : "ptt_voice";

    rec.onstart = () => {
      setState("listening");
      setExpression("listening", 0);
    };

    rec.onresult = (event) => {
      let interim = "";
      let finalChunk = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        if (res.isFinal) finalChunk += " " + res[0].transcript;
        else interim += res[0].transcript;
      }

      if (finalChunk.trim()) {
        avatar.turnBuffer = (avatar.turnBuffer + " " + finalChunk.trim()).trim();
      }

      const combinedPreview = (avatar.turnBuffer + (interim ? " " + interim.trim() : "")).trim();
      if (combinedPreview) {
        $("liveYou").textContent = combinedPreview;
        const liveMood = inferInterimExpression(combinedPreview);
        if (liveMood) setExpression(liveMood, 2600);
      }

      // While interim speech is actively arriving, keep waiting so we never cut off mid-sentence
      if (interim.trim()) {
        if (avatar.turnTimer) {
          clearTimeout(avatar.turnTimer);
          avatar.turnTimer = null;
        }
        return;
      }

      // Schedule semantic end-of-turn flush (850ms normal / 1650ms mid-thought pause / 420ms short command)
      if (avatar.turnBuffer.trim()) {
        if (avatar.turnTimer) clearTimeout(avatar.turnTimer);
        const waitMs = computeTurnWaitMs(avatar.turnBuffer);
        avatar.turnTimer = setTimeout(flushTurnBuffer, waitMs);
      }
    };

    rec.onerror = (ev) => {
      if (ev.error === "not-allowed") {
        $("liveJarvis").textContent = "Microphone access blocked — allow mic in your browser address bar.";
        avatar.handsFree = false;
        avatar.pttActive = false;
        $("btnHandsFree").classList.remove("live");
        setExpression("sad", 4000);
        setState("error");
      }
    };

    rec.onend = () => {
      if (!continuous && avatar.turnBuffer.trim()) {
        flushTurnBuffer();
      }
      if (avatar.handsFree && !avatar.pausedForSpeech) {
        try {
          rec.start();
        } catch (_) { }
      } else {
        avatar.pttActive = false;
        if (avatar.state === "listening") {
          setState("idle");
          setExpression("neutral", 0);
        }
      }
    };

    avatar.recognition = rec;
    try {
      rec.start();
    } catch (_) { }
  }

  // =========================================================================
  // 10. Manual 360° Drag-to-Rotate + Controls + Shortcuts
  // =========================================================================
  function triggerTalk() {
    ensureAudioContext();
    if (avatar.state === "speaking") interruptAll();
    if (avatar.handsFree) {
      triggerNod(3.0, 200);
      return;
    }
    avatar.pttActive = true;
    $("liveYou").textContent = "Listening...";
    startRecognition({ continuous: false });
  }

  function interruptAll() {
    stopBrowserAudio();
    if (avatar.ws && avatar.connected) avatar.ws.send(JSON.stringify({ type: "interrupt" }));
    setState("idle");
    setExpression("neutral", 0);
  }

  function resetToFront() {
    avatar.targetAngleDeg = Math.round(avatar.angleDeg / 360) * 360;
  }

  canvas.addEventListener("pointerdown", (e) => {
    avatar.isDragging = true;
    avatar.dragStartX = e.clientX;
    avatar.dragLastX = e.clientX;
    avatar.dragMovedPx = 0;
    canvas.classList.add("dragging");
    canvas.setPointerCapture(e.pointerId);
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!avatar.isDragging) return;
    const dx = e.clientX - avatar.dragLastX;
    avatar.dragLastX = e.clientX;
    avatar.dragMovedPx += Math.abs(dx);
    avatar.targetAngleDeg += dx * 0.85;
  });

  function endDrag(e) {
    if (!avatar.isDragging) return;
    avatar.isDragging = false;
    canvas.classList.remove("dragging");
    try {
      canvas.releasePointerCapture(e.pointerId);
    } catch (_) { }
    if (avatar.dragMovedPx < 6) triggerTalk();
  }
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("dblclick", resetToFront);

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
      avatar.targetAngleDeg += delta * 0.14;
    },
    { passive: false }
  );

  if ($("btnResetAngle")) $("btnResetAngle").addEventListener("click", resetToFront);
  $("btnTalk").addEventListener("click", triggerTalk);

  $("btnHandsFree").addEventListener("click", () => {
    ensureAudioContext();
    avatar.handsFree = !avatar.handsFree;
    $("btnHandsFree").classList.toggle("live", avatar.handsFree);
    $("btnHandsFree").textContent = avatar.handsFree ? "⚡ Hands-Free ON" : "⚡ Hands-Free";
    if (avatar.handsFree) {
      $("liveJarvis").textContent = "Hands-free live conversation active — talk naturally anytime.";
      startRecognition({ continuous: true });
    } else {
      stopRecognitionOnly();
      setState("idle");
      setExpression("neutral", 0);
      $("liveJarvis").textContent = "Hands-free paused. Drag face to rotate or press Talk to speak.";
    }
  });

  $("btnLocalMic").addEventListener("click", () => {
    if (IS_STATIC_DEMO) return;
    const action = avatar.localVoiceActive ? "stop" : "start";
    if (avatar.ws && avatar.connected) {
      avatar.ws.send(JSON.stringify({ type: "voice_local", action, require_wake_word: true }));
    }
  });

  $("btnVoice").addEventListener("click", async () => {
    avatar.speakEnabled = !avatar.speakEnabled;
    if (!avatar.speakEnabled) stopBrowserAudio();
    $("btnVoice").classList.toggle("active", avatar.speakEnabled);
    $("btnVoice").textContent = avatar.speakEnabled ? "🔊 Voice ON" : "🔇 Voice OFF";
    if (!IS_STATIC_DEMO) {
      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ speak_responses: avatar.speakEnabled }),
      }).catch(() => { });
    }
  });

  if ($("btnLangToggle")) {
    $("btnLangToggle").addEventListener("click", async () => {
      avatar.sttLang = avatar.sttLang === "hi-IN" ? "en-IN" : "hi-IN";
      $("btnLangToggle").textContent = avatar.sttLang === "hi-IN" ? "🌐 HI-IN" : "🌐 EN-IN";
      $("liveJarvis").textContent =
        avatar.sttLang === "hi-IN"
          ? "Hindi / Hinglish voice recognition active (hi-IN) — बोलिए भाई!"
          : "Indian English & Hinglish voice recognition active (en-IN).";
      if (!IS_STATIC_DEMO) {
        await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ language: avatar.sttLang }),
        }).catch(() => { });
      }
      if (avatar.handsFree) startRecognition({ continuous: true });
    });
  }

  $("btnStop").addEventListener("click", interruptAll);

  if ($("btnChatToggle")) {
    $("btnChatToggle").addEventListener("click", () => toggleChatDrawer());
  }
  // =========================================================================
  // 10b. Live Tab Camera Access, Real-Time Vision AI & Interactive Watch Mode
  // =========================================================================
  const cameraState = {
    active: false,
    stream: null,
    facingMode: "user",
    gesturesEnabled: true,
    watchEnabled: false,
    detectTimer: null,
    hudRafId: null,
    hudFrames: 0,
    hudFpsStart: 0,
    detecting: false,
    analyzing: false,
    analyzeSeq: 0,
    tickCount: 0,
    opencvInfo: null,
    detections: [],
    hands: [],
    handGesture: null,
    faceLandmarks: null,
    faceExpression: null,
    metrics: null,
    prevSample: null,
    lastWatchSpokenAt: 0,
    lastSeenObjects: new Set(),
    pendingNewObj: null,
    pendingNewObjHits: 0,
    hadPerson: false,
    // Hand & Face gesture debouncing + natural cooldowns
    pendingHandGesture: null,
    pendingHandHits: 0,
    pendingFaceExpr: "neutral",
    pendingFaceSince: 0,
    lastMirroredFaceExpr: "neutral",
    lastGlobalReactionAt: 0,
    lastGestureCooldown: {},
    lastFaceCooldown: {},
  };

  const cameraDebug = (window.__JARVIS_CAMERA_DEBUG__ = {
    active: false,
    permissionState: "prompt",
    facingMode: "user",
    videoWidth: 0,
    videoHeight: 0,
    modelStatus: "idle",
    gestureStatus: "idle",
    gestureDelegate: "CPU",
    gesturesEnabled: true,
    motionHudActive: false,
    hudFps: 0,
    opencvAvailable: false,
    opencvVersion: null,
    lastObjects: [],
    lastHandGesture: null,
    lastFaceExpression: null,
    lastMetrics: null,
    lastReply: null,
    lastProvider: null,
    lastReaction: null,
    reactionCount: 0,
    lastError: null,
    watchEnabled: false,
    captureCount: 0,
  });

  function getBrowserGeminiConfig() {
    try {
      const key = (localStorage.getItem(STATIC_GEMINI_KEY_STORAGE) || "").trim();
      const model = (localStorage.getItem(STATIC_GEMINI_MODEL_STORAGE) || "gemini-2.5-flash").trim();
      return { key, model };
    } catch (_) {
      return { key: "", model: "gemini-2.5-flash" };
    }
  }

  function syncCameraDebug() {
    const vid = $("cameraVideo");
    cameraDebug.active = cameraState.active;
    cameraDebug.facingMode = cameraState.facingMode;
    cameraDebug.videoWidth = vid ? vid.videoWidth || 0 : 0;
    cameraDebug.videoHeight = vid ? vid.videoHeight || 0 : 0;
    cameraDebug.modelStatus = window.JarvisCameraVision ? window.JarvisCameraVision.status : "unavailable";
    cameraDebug.gestureStatus = window.JarvisCameraVision ? window.JarvisCameraVision.gestureStatus : "unavailable";
    cameraDebug.gestureDelegate = window.JarvisCameraVision ? window.JarvisCameraVision.gestureDelegate : "CPU";
    cameraDebug.gesturesEnabled = cameraState.gesturesEnabled;
    cameraDebug.motionHudActive = Boolean(cameraState.hudRafId);
    cameraDebug.opencvAvailable = Boolean(cameraState.opencvInfo && cameraState.opencvInfo.available);
    cameraDebug.opencvVersion = (cameraState.opencvInfo && cameraState.opencvInfo.version) || null;
    cameraDebug.lastObjects = cameraState.detections.map((d) => d.label);
    cameraDebug.lastHandGesture = cameraState.handGesture ? cameraState.handGesture.gesture : null;
    cameraDebug.lastFaceExpression = cameraState.faceExpression ? cameraState.faceExpression.expression : null;
    cameraDebug.lastMetrics = cameraState.metrics
      ? {
        lighting: cameraState.metrics.lighting,
        centerColor: cameraState.metrics.centerColor,
        overallTone: cameraState.metrics.overallTone,
        brightness: cameraState.metrics.brightness,
      }
      : null;
    cameraDebug.watchEnabled = cameraState.watchEnabled;
  }

  function renderGestureReadouts(faceExpr, handGest) {
    const faceEl = $("camFaceReadout");
    const handEl = $("camHandReadout");
    if (faceEl) {
      if (faceExpr) {
        faceEl.textContent = `${faceExpr.emoji} Face: ${faceExpr.label}`;
        faceEl.classList.toggle("active", faceExpr.expression !== "neutral");
      } else {
        const gSt = window.JarvisCameraVision ? window.JarvisCameraVision.gestureStatus : "idle";
        faceEl.textContent = gSt === "loading" ? "⏳ Face: Loading..." : "😐 Face: Scanning";
        faceEl.classList.remove("active");
      }
    }
    if (handEl) {
      if (handGest) {
        handEl.textContent = `${handGest.emoji} ${handGest.label}!`;
        handEl.classList.toggle("namaste", handGest.gesture === "namaste");
        handEl.classList.toggle("active", handGest.gesture !== "namaste");
      } else {
        handEl.textContent = cameraState.gesturesEnabled ? "✋ Hands: Ready" : "✋ Gestures OFF";
        handEl.classList.remove("active", "namaste");
      }
    }
  }

  function renderCameraTags(detections, metrics) {
    const wrap = $("cameraTags");
    const badge = $("cameraVisionBadge");
    if (badge && window.JarvisCameraVision) {
      const objSt = window.JarvisCameraVision.status;
      const gSt = window.JarvisCameraVision.gestureStatus;
      const hasCv = Boolean(cameraState.opencvInfo && cameraState.opencvInfo.available);
      badge.classList.toggle("ready", gSt === "ready" || objSt === "ready" || hasCv);
      badge.textContent =
        gSt === "ready"
          ? (hasCv ? "OPENCV + HUD" : "MOTION HUD")
          : objSt === "ready"
            ? (hasCv ? "OPENCV READY" : "VISION READY")
            : gSt === "loading" || objSt === "loading"
              ? "LOADING AI..."
              : hasCv
                ? "OPENCV LIVE"
                : "LIVE FEED";
    }
    if (!wrap) return;
    const list = Array.isArray(detections) ? detections : [];
    const seen = new Set();
    const chips = [];
    for (const d of list) {
      if (seen.has(d.label)) continue;
      seen.add(d.label);
      const cls = d.label === "person" ? "camera-tag person" : "camera-tag";
      chips.push(`<span class="${cls}">${d.label} ${Math.round((d.score || 0) * 100)}%</span>`);
      if (chips.length >= 4) break;
    }
    if (!chips.length) {
      const gSt = window.JarvisCameraVision ? window.JarvisCameraVision.gestureStatus : "idle";
      const statusText =
        gSt === "loading"
          ? "Loading Hand & Face AI..."
          : cameraState.gesturesEnabled
            ? "Wave, do 🙏 Namaste, or smile at me!"
            : metrics
              ? `Live • ${metrics.lighting} light • ${metrics.centerColor}`
              : "Camera ON — ask me what I see!";
      chips.push(`<span class="camera-tag muted">${statusText}</span>`);
    }
    wrap.innerHTML = chips.join("");
  }

  function captureVideoFrameJpeg(videoEl, maxDim = 768) {
    if (!videoEl || !(videoEl.videoWidth > 0 && videoEl.videoHeight > 0)) return null;
    const cap = document.createElement("canvas");
    const w0 = videoEl.videoWidth;
    const h0 = videoEl.videoHeight;
    const scale = Math.min(1, maxDim / Math.max(w0, h0));
    cap.width = Math.max(160, Math.round(w0 * scale));
    cap.height = Math.max(120, Math.round(h0 * scale));
    cap.getContext("2d").drawImage(videoEl, 0, 0, cap.width, cap.height);
    cameraDebug.captureCount += 1;
    return cap.toDataURL("image/jpeg", 0.82);
  }

  function buildGestureReactionCopy(kind, isHindiMode) {
    const replies = {
      namaste: {
        hi: "नमस्ते! आपको देखकर बहुत अच्छा लगा — बताइए, आज क्या हाल है?",
        en: "Namaste! So good to see you — how are you doing today?",
        expr: "smiling",
        nod: [5.4, 340],
        card: { icon: "🙏", title: "Namaste Detected", subtitle: "Joined hands gesture recognized", status: "ok" },
      },
      wave: {
        hi: "अरे हेलो! आपको वेव करते देख अच्छा लगा — कैसे हैं आप?",
        en: "Hey there! Great to see you waving — hello! How's your day going?",
        expr: "happy",
        nod: [4.0, 260],
        card: { icon: "👋", title: "Wave Detected", subtitle: "Friendly wave gesture recognized", status: "ok" },
      },
      thumbs_up: {
        hi: "बढ़िया! थम्स अप — सब एकदम परफेक्ट लग रहा है!",
        en: "Awesome, thumbs up! Glad everything is looking great!",
        expr: "happy",
        nod: [3.2, 220],
        card: { icon: "👍", title: "Thumbs Up", subtitle: "Positive hand gesture recognized", status: "ok" },
      },
      peace: {
        hi: "पीस! शानदार एनर्जी लग रही है आज!",
        en: "Peace! Love that positive energy!",
        expr: "happy",
        nod: [3.2, 220],
        card: { icon: "✌️", title: "Peace Sign", subtitle: "Victory hand gesture recognized", status: "ok" },
      },
      smiling: {
        hi: "आपकी मुस्कान बहुत अच्छी लग रही है! आज मूड काफी बढ़िया लग रहा है!",
        en: "Love that smile! You look really happy right now!",
        expr: "smiling",
        nod: [2.8, 220],
        card: { icon: "😊", title: "Smile Detected", subtitle: "Reading your live facial expression", status: "ok" },
      },
      laughing: {
        hi: "अरे वाह, खुलकर हँस रहे हैं! बहुत अच्छा लगा देखकर!",
        en: "Haha, love seeing you laugh like that — what's making you so happy?",
        expr: "laughing",
        nod: [3.4, 240],
        card: { icon: "😄", title: "Laugh Detected", subtitle: "Reading your live facial expression", status: "ok" },
      },
      serious: {
        hi: "आप काफ़ी गंभीर और फोकस्ड लग रहे हैं — क्या किसी ज़रूरी काम पर ध्यान लगा रहे हैं?",
        en: "You look pretty serious and focused right now — working on something important?",
        expr: "serious",
        nod: [2.4, 240],
        card: { icon: "🧐", title: "Serious Expression", subtitle: "Focused / serious facial expression detected", status: "ok" },
      },
      sad: {
        hi: "अरे, आप थोड़े उदास लग रहे हैं — सब ठीक है ना? अगर बात करनी हो तो मैं यहीं हूँ।",
        en: "Hey, you seem a little sad or down right now — is everything okay? I'm right here if you want to talk.",
        expr: "sad",
        nod: [2.2, 280],
        card: { icon: "😔", title: "Mood Check-In", subtitle: "Sad facial expression detected", status: "ok" },
      },
      surprised: {
        hi: "अरे वाह, आप काफ़ी हैरान लग रहे हैं — क्या बात हो गई?",
        en: "Whoa, you look surprised! What just caught your eye?",
        expr: "surprised",
        nod: [2.6, 200],
        card: { icon: "😮", title: "Surprised Expression", subtitle: "Surprised facial expression detected", status: "ok" },
      },
    };
    const item = replies[kind];
    if (!item) return null;
    return {
      text: isHindiMode ? item.hi : item.en,
      expr: item.expr,
      nod: item.nod,
      card: item.card,
    };
  }

  async function processLiveGestureReactions(handGesture, faceExpression, nowMs = performance.now(), { forceImmediate = false } = {}) {
    cameraState.handGesture = handGesture || null;
    cameraState.faceExpression = faceExpression || null;
    renderGestureReadouts(faceExpression, handGesture);
    syncCameraDebug();

    if (!cameraState.gesturesEnabled || cameraState.analyzing) return false;
    const isBusy = !forceImmediate && (avatar.state !== "idle" || isAudioPlaying());
    const isHindiMode = avatar.sttLang === "hi-IN";

    // 1. Hand Gestures (highest priority: Namaste, Wave, Thumbs Up, Peace)
    if (handGesture && handGesture.gesture) {
      const gKey = handGesture.gesture;
      if (cameraState.pendingHandGesture === gKey) {
        cameraState.pendingHandHits += 1;
      } else {
        cameraState.pendingHandGesture = gKey;
        cameraState.pendingHandHits = 1;
      }

      const requiredHits = forceImmediate ? 1 : gKey === "wave" ? 1 : 2;
      const lastThis = cameraState.lastGestureCooldown[gKey] || 0;
      const cooldownOk =
        forceImmediate ||
        (nowMs - lastThis > 10000 && nowMs - cameraState.lastGlobalReactionAt > 5000);

      if (!isBusy && cameraState.pendingHandHits >= requiredHits && cooldownOk) {
        const copy = buildGestureReactionCopy(gKey, isHindiMode);
        if (copy) {
          cameraState.lastGestureCooldown[gKey] = nowMs;
          cameraState.lastGlobalReactionAt = nowMs;
          cameraState.pendingHandHits = 0;
          cameraDebug.lastReaction = `hand:${gKey}`;
          cameraDebug.reactionCount += 1;
          if (window.JarvisCameraVision && window.JarvisCameraVision.triggerGestureBurst) {
            const h0 = (cameraState.hands && cameraState.hands[0] && cameraState.hands[0][9]) || { x: 0.5, y: 0.5 };
            window.JarvisCameraVision.triggerGestureBurst(gKey, h0.x, h0.y, `${handGesture.emoji || ""} ${handGesture.label || gKey}`.trim());
          }
          triggerNod(copy.nod[0], copy.nod[1]);
          await deliverCameraLocalReply(copy.text, copy.expr, `gesture:${gKey}`, copy.card);
          return true;
        }
      }
    } else {
      cameraState.pendingHandGesture = null;
      cameraState.pendingHandHits = 0;
    }

    // 2. Facial Expressions (live visual mirroring + warm spoken check-in when held steadily)
    if (faceExpression && faceExpression.expression) {
      const fKey = faceExpression.expression;
      if (fKey !== cameraState.pendingFaceExpr) {
        cameraState.pendingFaceExpr = fKey;
        cameraState.pendingFaceSince = nowMs;
      }
      const heldMs = forceImmediate ? 1500 : nowMs - cameraState.pendingFaceSince;

      // Instant gentle visual mirroring (non-intrusive even between spoken cooldowns)
      if (!isBusy && heldMs >= 380 && fKey !== cameraState.lastMirroredFaceExpr) {
        cameraState.lastMirroredFaceExpr = fKey;
        if (fKey === "neutral") {
          setExpression("neutral", 0);
        } else {
          setExpression(fKey === "laughing" ? "happy" : fKey, 4500);
        }
      }

      // Spoken empathetic response after holding a clear non-neutral expression (~1.1s)
      if (!isBusy && fKey !== "neutral" && heldMs >= 1100) {
        const lastThisFace = cameraState.lastFaceCooldown[fKey] || 0;
        const cooldownOk =
          forceImmediate ||
          (nowMs - lastThisFace > 22000 && nowMs - cameraState.lastGlobalReactionAt > 7500);
        if (cooldownOk) {
          const copy = buildGestureReactionCopy(fKey, isHindiMode);
          if (copy) {
            cameraState.lastFaceCooldown[fKey] = nowMs;
            cameraState.lastGlobalReactionAt = nowMs;
            cameraDebug.lastReaction = `face:${fKey}`;
            cameraDebug.reactionCount += 1;
            if (window.JarvisCameraVision && window.JarvisCameraVision.triggerGestureBurst) {
              const fpt = (cameraState.faceLandmarks && cameraState.faceLandmarks[1]) || { x: 0.5, y: 0.42 };
              window.JarvisCameraVision.triggerGestureBurst(fKey, fpt.x, fpt.y, `${faceExpression.emoji || ""} ${faceExpression.label || fKey}`.trim());
            }
            triggerNod(copy.nod[0], copy.nod[1]);
            await deliverCameraLocalReply(copy.text, copy.expr, `face:${fKey}`, copy.card);
            return true;
          }
        }
      }
    }
    return false;
  }

  window.__JARVIS_CAMERA_TEST_REACT__ = processLiveGestureReactions;

  async function probeOpenCvStatus() {
    if (IS_STATIC_DEMO) return;
    try {
      const r = await fetch("/api/vision/opencv/status");
      if (r.ok) {
        const d = await r.json();
        cameraState.opencvInfo = (d && d.opencv) || null;
        syncCameraDebug();
      }
    } catch (_) { }
  }
  probeOpenCvStatus();

  function startCameraHudLoop() {
    stopCameraHudLoop();
    cameraState.hudFrames = 0;
    cameraState.hudFpsStart = performance.now();
    const renderFrame = (now) => {
      if (!cameraState.active) {
        cameraState.hudRafId = null;
        cameraDebug.motionHudActive = false;
        return;
      }
      cameraState.hudFrames += 1;
      if (now - cameraState.hudFpsStart >= 1000) {
        cameraDebug.hudFps = Math.min(60, Math.round((cameraState.hudFrames * 1000) / Math.max(1, now - cameraState.hudFpsStart)));
        cameraState.hudFrames = 0;
        cameraState.hudFpsStart = now;
      }
      const vid = $("cameraVideo");
      const overlay = $("cameraOverlayCanvas");
      const cv = window.JarvisCameraVision;
      if (cv && overlay && vid && vid.videoWidth > 0) {
        cv.drawDetections(
          overlay,
          cameraState.detections,
          vid.videoWidth,
          vid.videoHeight,
          cameraState.facingMode === "user",
          {
            hands: cameraState.hands,
            faceLandmarks: cameraState.faceLandmarks,
            handGesture: cameraState.handGesture,
            faceExpression: cameraState.faceExpression,
          }
        );
      }
      cameraState.hudRafId = requestAnimationFrame(renderFrame);
    };
    cameraState.hudRafId = requestAnimationFrame(renderFrame);
    cameraDebug.motionHudActive = true;
  }

  function stopCameraHudLoop() {
    if (cameraState.hudRafId) {
      cancelAnimationFrame(cameraState.hudRafId);
      cameraState.hudRafId = null;
    }
    cameraDebug.motionHudActive = false;
    cameraDebug.hudFps = 0;
  }

  function scheduleNextCameraTick(delayMs = 220) {
    if (cameraState.detectTimer) {
      clearTimeout(cameraState.detectTimer);
      cameraState.detectTimer = null;
    }
    if (!cameraState.active) return;
    cameraState.detectTimer = setTimeout(async () => {
      await runCameraDetectionTick();
      if (cameraState.active) {
        const nextDelay = cameraState.gesturesEnabled ? 220 : 900;
        scheduleNextCameraTick(nextDelay);
      }
    }, delayMs);
  }

  async function runCameraDetectionTick() {
    if (!cameraState.active || cameraState.detecting || cameraState.analyzing) return;
    const vid = $("cameraVideo");
    const overlay = $("cameraOverlayCanvas");
    if (!vid || vid.readyState < 2 || !(vid.videoWidth > 0)) return;

    cameraState.detecting = true;
    cameraState.tickCount += 1;
    try {
      const cv = window.JarvisCameraVision;
      if (cv) {
        const nowMs = performance.now();
        // 1. Real-time MediaPipe Hand & Face Landmarks (~4.5 FPS)
        let mpRes = {
          hands: cameraState.hands,
          handGesture: cameraState.handGesture,
          faceLandmarks: cameraState.faceLandmarks,
          faceExpression: cameraState.faceExpression,
        };
        if (cameraState.gesturesEnabled && cv.gestureStatus === "ready") {
          mpRes = await cv.analyzeGesturesAndFace(vid, nowMs);
          if (!cameraState.active) return;
          cameraState.hands = mpRes.hands || [];
          cameraState.faceLandmarks = mpRes.faceLandmarks || null;
        } else {
          cameraState.hands = [];
          cameraState.faceLandmarks = null;
          mpRes.handGesture = null;
          mpRes.faceExpression = null;
        }

        // 2. Pixel lighting/color metrics + periodic COCO-SSD object recognition (~every 1.8s)
        const shouldRunObj = cameraState.tickCount === 1 || cameraState.tickCount % 8 === 0;
        let metrics = cameraState.metrics;
        let dets = cameraState.detections;
        if (shouldRunObj) {
          metrics = cv.analyzeFrameMetrics(vid, cameraState.prevSample);
          cameraState.prevSample = metrics.sample;
          cameraState.metrics = metrics;
          if (cv.computeAdaptiveVideoFilter) {
            vid.style.filter = cv.computeAdaptiveVideoFilter(metrics);
          }
          if (cv.status === "ready" && avatar.state !== "speaking") {
            dets = await cv.detectObjects(vid, 0.46);
            if (!cameraState.active) return;
            cameraState.detections = dets;
          }
        }

        if (!cameraState.hudRafId) {
          cv.drawDetections(
            overlay,
            dets,
            vid.videoWidth,
            vid.videoHeight,
            cameraState.facingMode === "user",
            {
              hands: cameraState.hands,
              faceLandmarks: cameraState.faceLandmarks,
              handGesture: mpRes.handGesture,
              faceExpression: mpRes.faceExpression,
            }
          );
        }
        renderCameraTags(dets, metrics);

        // Process hand & face gesture reactions (Namaste, Wave, Thumbs Up, Peace, Smiling, Serious, Sad, Surprised)
        const reacted = await processLiveGestureReactions(mpRes.handGesture, mpRes.faceExpression, nowMs);

        // Proactive ✨ Watch mode: react naturally when user holds up a new object
        if (
          !reacted &&
          shouldRunObj &&
          cameraState.watchEnabled &&
          !cameraState.analyzing &&
          avatar.state === "idle" &&
          !isAudioPlaying() &&
          performance.now() - cameraState.lastWatchSpokenAt > 14000
        ) {
          const nonPerson = Array.from(new Set(dets.filter((d) => d.label !== "person").map((d) => d.label)));
          const hasPerson = dets.some((d) => d.label === "person") || Boolean(mpRes.faceExpression);
          const freshObj = nonPerson.find((o) => !cameraState.lastSeenObjects.has(o));

          if (freshObj) {
            if (cameraState.pendingNewObj === freshObj) {
              cameraState.pendingNewObjHits += 1;
            } else {
              cameraState.pendingNewObj = freshObj;
              cameraState.pendingNewObjHits = 1;
            }
            if (cameraState.pendingNewObjHits >= 2) {
              cameraState.lastWatchSpokenAt = performance.now();
              cameraState.pendingNewObj = null;
              cameraState.pendingNewObjHits = 0;
              nonPerson.forEach((o) => cameraState.lastSeenObjects.add(o));
              const watchMsg = `Hey, I just spotted a ${freshObj} in your camera view! Want to ask me anything about it?`;
              await deliverCameraLocalReply(watchMsg, "surprised", "camera-watch");
            }
          } else {
            cameraState.pendingNewObj = null;
            cameraState.pendingNewObjHits = 0;
            if (hasPerson && !cameraState.hadPerson) {
              cameraState.lastWatchSpokenAt = performance.now();
              await deliverCameraLocalReply("Welcome back! I can see you right on camera.", "smiling", "camera-watch");
            }
          }
          cameraState.hadPerson = hasPerson;
          if (!nonPerson.length) cameraState.lastSeenObjects.clear();
        }
      }
    } finally {
      cameraState.detecting = false;
    }
  }

  async function deliverCameraLocalReply(replyText, expression = "smiling", provider = "camera-vision", card = null) {
    cameraDebug.lastReply = replyText;
    cameraDebug.lastProvider = provider;
    setChatTyping(false);
    $("liveJarvis").textContent = replyText;
    appendChatMessage("assistant", replyText, provider);
    if (card) showBentoCard(card);
    setExpression(expression, 6000);
    if (avatar.speakEnabled) {
      await speakInBrowser(replyText, null, expression);
    } else {
      setState("idle");
    }
  }

  async function startCamera({ silent = false, facingMode } = {}) {
    ensureAudioContext();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const msg = "Camera access requires a secure browser tab (HTTPS or localhost) with getUserMedia support.";
      cameraDebug.lastError = msg;
      cameraDebug.permissionState = "unsupported";
      if (!silent) await deliverCameraLocalReply(msg, "sad", "camera");
      return false;
    }

    const targetFacing = facingMode || cameraState.facingMode || "user";
    if (cameraState.stream) {
      cameraState.stream.getTracks().forEach((t) => { try { t.stop(); } catch (_) { } });
      cameraState.stream = null;
    }

    let stream = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: targetFacing },
          width: { ideal: 960 },
          height: { ideal: 720 },
        },
        audio: false,
      });
    } catch (firstErr) {
      // Retry with minimal constraints in case facingMode/resolution is unsupported
      if (firstErr && (firstErr.name === "OverconstrainedError" || firstErr.name === "ConstraintNotSatisfiedError")) {
        try {
          stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        } catch (secondErr) {
          firstErr = secondErr;
        }
      }
      if (!stream) {
        const errName = (firstErr && firstErr.name) || "CameraError";
        cameraDebug.lastError = `${errName}: ${(firstErr && firstErr.message) || firstErr}`;
        cameraDebug.permissionState = errName === "NotAllowedError" || errName === "PermissionDeniedError" ? "denied" : "error";
        const msg =
          cameraDebug.permissionState === "denied"
            ? "Camera permission was blocked — click the camera/lock icon in your browser address bar, allow Camera for this tab, and click 📷 Camera again."
            : errName === "NotFoundError" || errName === "DevicesNotFoundError"
              ? "No webcam was detected on this device. Connect a camera and try again."
              : `Could not open your camera (${errName}). Check if another app is using it.`;
        if (!silent) await deliverCameraLocalReply(msg, "sad", "camera");
        return false;
      }
    }

    cameraState.stream = stream;
    cameraState.facingMode = targetFacing;
    cameraState.active = true;
    cameraState.detections = [];
    cameraState.prevSample = null;
    cameraState.lastSeenObjects.clear();
    cameraDebug.permissionState = "granted";
    cameraDebug.lastError = null;

    const vid = $("cameraVideo");
    if (vid) {
      vid.classList.toggle("mirrored", targetFacing === "user");
      vid.srcObject = stream;
      try {
        await new Promise((resolve) => {
          if (vid.readyState >= 1 && vid.videoWidth > 0) return resolve();
          const done = () => resolve();
          vid.addEventListener("loadedmetadata", done, { once: true });
          setTimeout(done, 1500);
        });
        await vid.play();
      } catch (_) { }
    }

    if ($("cameraPreviewCard")) $("cameraPreviewCard").classList.remove("hidden");
    if ($("btnCameraToggle")) {
      $("btnCameraToggle").classList.add("live");
      $("btnCameraToggle").setAttribute("aria-pressed", "true");
    }
    if ($("btnCameraLabel")) $("btnCameraLabel").textContent = "📷 Camera ON";
    if ($("btnCamGestures")) {
      $("btnCamGestures").classList.toggle("active", cameraState.gesturesEnabled);
      $("btnCamGestures").setAttribute("aria-pressed", cameraState.gesturesEnabled ? "true" : "false");
      $("btnCamGestures").textContent = cameraState.gesturesEnabled ? "✋ Gestures ON" : "✋ Gestures OFF";
    }
    cameraState.tickCount = 0;
    renderGestureReadouts(null, null);
    renderCameraTags([], null);
    startCameraHudLoop();
    syncCameraDebug();

    // Start Camera ON audio clip first so the 21MB MediaPipe download doesn't starve the 41KB audio clip!
    if (!silent) {
      await deliverCameraLocalReply(
        "Camera is ON! Wave, show Namaste, or smile — I can read your hand gestures and facial expressions live!",
        "smiling",
        "camera"
      );
    }

    // Load MediaPipe Hand+Face Landmarkers immediately after audio begins (lazy-load COCO-SSD on Describe/Watch)
    if (window.JarvisCameraVision) {
      setTimeout(() => {
        if (!cameraState.active) return;
        window.JarvisCameraVision.ensureGestureModels().then(() => {
          if (cameraState.active) {
            renderGestureReadouts(cameraState.faceExpression, cameraState.handGesture);
            renderCameraTags(cameraState.detections, cameraState.metrics);
            syncCameraDebug();
          }
        });
      }, silent ? 50 : 650);
    }
    scheduleNextCameraTick(220);
    return true;
  }

  function stopCamera({ silent = false } = {}) {
    stopCameraHudLoop();
    if (cameraState.detectTimer) {
      clearTimeout(cameraState.detectTimer);
      cameraState.detectTimer = null;
    }
    if (cameraState.stream) {
      cameraState.stream.getTracks().forEach((t) => { try { t.stop(); } catch (_) { } });
      cameraState.stream = null;
    }
    const vid = $("cameraVideo");
    if (vid) {
      try { vid.pause(); } catch (_) { }
      vid.srcObject = null;
      vid.style.filter = "";
    }
    const overlay = $("cameraOverlayCanvas");
    if (overlay) {
      const octx = overlay.getContext("2d");
      if (octx) octx.clearRect(0, 0, overlay.width, overlay.height);
    }
    cameraState.active = false;
    cameraState.analyzing = false;
    cameraState.analyzeSeq += 1;
    cameraState.watchEnabled = false;
    cameraState.detections = [];
    cameraState.hands = [];
    cameraState.handGesture = null;
    cameraState.faceLandmarks = null;
    cameraState.faceExpression = null;
    cameraState.pendingHandGesture = null;
    cameraState.pendingHandHits = 0;
    cameraState.pendingFaceExpr = "neutral";
    cameraState.lastMirroredFaceExpr = "neutral";
    cameraState.prevSample = null;
    cameraState.lastSeenObjects.clear();

    if ($("cameraPreviewCard")) $("cameraPreviewCard").classList.add("hidden");
    if ($("btnCameraToggle")) {
      $("btnCameraToggle").classList.remove("live");
      $("btnCameraToggle").setAttribute("aria-pressed", "false");
    }
    if ($("btnCameraLabel")) $("btnCameraLabel").textContent = "📷 Camera OFF";
    if ($("btnCamWatch")) {
      $("btnCamWatch").classList.remove("active");
      $("btnCamWatch").setAttribute("aria-pressed", "false");
      $("btnCamWatch").textContent = "✨ Watch";
    }
    syncCameraDebug();

    if (!silent) {
      deliverCameraLocalReply("Camera is now OFF. Click Camera anytime to turn it back on!", "neutral", "camera");
    }
  }

  function toggleCameraGestures(force) {
    const next = typeof force === "boolean" ? force : !cameraState.gesturesEnabled;
    cameraState.gesturesEnabled = next;
    if (!next) {
      cameraState.hands = [];
      cameraState.handGesture = null;
      cameraState.faceLandmarks = null;
      cameraState.faceExpression = null;
      cameraState.pendingHandGesture = null;
      cameraState.pendingHandHits = 0;
    }
    if ($("btnCamGestures")) {
      $("btnCamGestures").classList.toggle("active", next);
      $("btnCamGestures").setAttribute("aria-pressed", next ? "true" : "false");
      $("btnCamGestures").textContent = next ? "✋ Gestures ON" : "✋ Gestures OFF";
    }
    renderGestureReadouts(cameraState.faceExpression, cameraState.handGesture);
    syncCameraDebug();
    return next;
  }

  async function flipCamera({ silent = false } = {}) {
    const next = cameraState.facingMode === "user" ? "environment" : "user";
    const ok = await startCamera({ silent: true, facingMode: next });
    if (ok && !silent) {
      await deliverCameraLocalReply(
        `Switched to ${next === "user" ? "front" : "rear"} camera.`,
        "smiling",
        "camera"
      );
    }
    return ok;
  }

  function toggleCameraWatch(force) {
    const next = typeof force === "boolean" ? force : !cameraState.watchEnabled;
    cameraState.watchEnabled = next;
    if ($("btnCamWatch")) {
      $("btnCamWatch").classList.toggle("active", next);
      $("btnCamWatch").textContent = next ? "✨ Watching" : "✨ Watch";
    }
    syncCameraDebug();
    return next;
  }

  async function analyzeLiveCamera(
    question = "Describe what you see right now.",
    { autoOpen = true, announceUser = false } = {}
  ) {
    ensureAudioContext();
    const mySeq = ++cameraState.analyzeSeq;
    cameraState.analyzing = true;

    try {
      if (!cameraState.active) {
        if (!autoOpen) return;
        const started = await startCamera({ silent: true });
        if (!started || mySeq !== cameraState.analyzeSeq) {
          setChatTyping(false);
          setState("idle");
          return;
        }
        await new Promise((r) => setTimeout(r, 300));
      }
      if (mySeq !== cameraState.analyzeSeq) return;

      if (announceUser) {
        $("liveYou").textContent = `"${question}"`;
        appendChatMessage("user", question, "camera");
      }
      setChatTyping(true);
      setState("processing");
      setExpression("thinking", 4500);

      const vid = $("cameraVideo");
      const cv = window.JarvisCameraVision;
      if (cv && cv.setHudScanning) cv.setHudScanning(true);
      let dets = cameraState.detections || [];
      let metrics = cameraState.metrics;
      if (cv && vid && vid.videoWidth > 0) {
        metrics = cv.analyzeFrameMetrics(vid, cameraState.prevSample);
        cameraState.prevSample = metrics.sample;
        cameraState.metrics = metrics;
        // Run fresh object detection with a tight 1.8s cap so "See & Describe" is ALWAYS snappy
        if (cv.status === "ready") {
          const freshDets = await Promise.race([
            cv.detectObjects(vid, 0.44),
            new Promise((r) => setTimeout(() => r(null), 1800)),
          ]);
          if (Array.isArray(freshDets)) {
            dets = freshDets;
            cameraState.detections = freshDets;
          }
        }
        cv.drawDetections($("cameraOverlayCanvas"), dets, vid.videoWidth, vid.videoHeight, cameraState.facingMode === "user");
        renderCameraTags(dets, metrics);
        syncCameraDebug();
      }

      const dataUrl = captureVideoFrameJpeg(vid, 768);
      const detectedLabels = Array.from(new Set(dets.map((d) => d.label)));
      const gestureCtx = {
        faceExpression: cameraState.faceExpression,
        handGesture: cameraState.handGesture,
      };
      const sceneSummary = cv ? cv.summarizeScene(dets, metrics, gestureCtx) : "";
      const langStyle = cv ? cv.detectLangStyle(question) : "english";

      // Path 1: Localhost Backend (/api/vision/analyze) — uses Vision LLM or COCO-SSD + speaks via Pratham WS audio
      if (!IS_STATIC_DEMO && dataUrl) {
        try {
          const resp = await fetch("/api/vision/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              image_base64: dataUrl,
              mime_type: "image/jpeg",
              question,
              speak: avatar.speakEnabled,
              source: "camera",
              detected_objects: detectedLabels,
              scene_summary: sceneSummary,
              language: langStyle,
            }),
          });
          if (resp.ok) {
            const payload = await resp.json();
            cameraDebug.lastReply = payload.reply || null;
            cameraDebug.lastProvider = `${payload.provider || "vision"}/${payload.model || "live"}`;
            syncCameraDebug();
            return payload;
          }
        } catch (err) {
          cameraDebug.lastError = String(err && err.message ? err.message : err);
        }
      }

      // Path 2: Browser-Native Vision (GitHub Pages OR Offline Fallback)
      let reply = "";
      let prov = "vision-live";
      const gem = getBrowserGeminiConfig();
      if (cv && gem.key && dataUrl) {
        try {
          const gemReply = await cv.askGeminiVision(gem.key, gem.model, question, dataUrl, "camera", {
            history: staticChatHistory.slice(-4),
            sensorHints: sceneSummary,
          });
          if (gemReply) {
            reply = gemReply;
            prov = `gemini/${gem.model}`;
          }
        } catch (_) { }
      }
      if (!reply && cv) {
        reply = cv.buildNaturalVisualReply(question, dets, metrics, "camera", gestureCtx);
        prov = cv.gestureStatus === "ready" ? "mediapipe+vision" : cv.status === "ready" ? "coco-ssd" : "camera-live";
      }
      if (!reply) {
        reply = "Your camera feed is live and clear! Ask me anything or connect Gemini in AI Brain for deep scene reading.";
      }

      const hasPerson = detectedLabels.includes("person");
      const expr = hasPerson || /see you|sharp|looking/i.test(reply) ? "smiling" : "happy";
      const card = {
        icon: "📷",
        title: "Camera Vision",
        subtitle: detectedLabels.length ? `Detected: ${detectedLabels.slice(0, 4).join(", ")}` : (sceneSummary || "Live Camera Feed").slice(0, 100),
        status: "ok",
        metrics: [
          { label: "ENGINE", value: prov.toUpperCase().slice(0, 14) },
          { label: "OBJECTS", value: String(detectedLabels.length) },
        ],
      };
      await deliverCameraLocalReply(reply, expr, prov, card);
      return { ok: true, reply, provider: prov, detected_objects: detectedLabels };
    } finally {
      if (window.JarvisCameraVision && window.JarvisCameraVision.setHudScanning) {
        window.JarvisCameraVision.setHudScanning(false);
      }
      if (mySeq === cameraState.analyzeSeq) {
        cameraState.analyzing = false;
      }
      syncCameraDebug();
    }
  }

  async function handleCameraVoiceOrChatIntent(intent) {
    if (!intent) return;
    if (intent.action === "open") {
      if (cameraState.active) {
        await analyzeLiveCamera("Describe what you see right now.", { autoOpen: false });
      } else {
        const ok = await startCamera({ silent: true });
        if (ok) {
          await new Promise((r) => setTimeout(r, 340));
          await analyzeLiveCamera("Your camera just opened — greet me warmly and tell me briefly what you see.", { autoOpen: false });
        } else {
          setChatTyping(false);
          setState("idle");
        }
      }
      return;
    }
    if (intent.action === "close") {
      stopCamera({ silent: false });
      return;
    }
    if (intent.action === "flip") {
      await flipCamera({ silent: false });
      return;
    }
    if (intent.action === "watch_on") {
      if (!cameraState.active) {
        const ok = await startCamera({ silent: true });
        if (!ok) { setChatTyping(false); setState("idle"); return; }
      }
      toggleCameraWatch(true);
      await deliverCameraLocalReply("Watch mode is ON — I'll keep an eye on the camera and react whenever you hold something up!", "happy", "camera");
      return;
    }
    if (intent.action === "watch_off") {
      toggleCameraWatch(false);
      await deliverCameraLocalReply("Watch mode paused — your camera preview stays open whenever you want to ask me something.", "smiling", "camera");
      return;
    }
    if (intent.action === "gestures_on") {
      if (!cameraState.active) {
        const ok = await startCamera({ silent: true });
        if (!ok) { setChatTyping(false); setState("idle"); return; }
      }
      toggleCameraGestures(true);
      await deliverCameraLocalReply("Hand and face gesture reactions are ON! Wave, do Namaste, or smile at me anytime.", "smiling", "camera");
      return;
    }
    if (intent.action === "gestures_off") {
      toggleCameraGestures(false);
      await deliverCameraLocalReply("Hand and face gesture reactions are paused. Your camera stays ready whenever you ask.", "neutral", "camera");
      return;
    }
    // "describe" / contextual live visual question
    await analyzeLiveCamera(intent.question || "What do you see right now?", { autoOpen: true });
  }

  async function captureAndAnalyzeBrowserScreen() {
    ensureAudioContext();
    if (navigator.mediaDevices && navigator.mediaDevices.getDisplayMedia) {
      try {
        const stream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 5 }, audio: false });
        const video = document.createElement("video");
        video.srcObject = stream;
        await video.play();
        const cap = document.createElement("canvas");
        const scale = Math.min(1, 1280 / Math.max(1, video.videoWidth || 1280));
        cap.width = Math.max(320, Math.round((video.videoWidth || 1280) * scale));
        cap.height = Math.max(180, Math.round((video.videoHeight || 720) * scale));
        cap.getContext("2d").drawImage(video, 0, 0, cap.width, cap.height);
        stream.getTracks().forEach((tr) => tr.stop());

        const dataUrl = cap.toDataURL("image/jpeg", 0.82);
        const question = "Summarize what is on my screen and point out any errors or important details.";
        $("liveYou").textContent = '"Analyze my screen"';
        appendChatMessage("user", "Analyze my screen", "vision");
        setChatTyping(true);
        setState("processing");
        setExpression("thinking", 4000);

        const cv = window.JarvisCameraVision;
        const dets = cv ? await cv.detectObjects(cap, 0.45) : [];
        const metrics = cv ? cv.analyzeFrameMetrics(cap) : null;
        const detectedLabels = Array.from(new Set(dets.map((d) => d.label)));
        const sceneSummary = cv ? cv.summarizeScene(dets, metrics) : "";

        if (!IS_STATIC_DEMO) {
          await fetch("/api/vision/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              image_base64: dataUrl,
              mime_type: "image/jpeg",
              question,
              speak: avatar.speakEnabled,
              source: "screen",
              detected_objects: detectedLabels,
              scene_summary: sceneSummary,
            }),
          });
          return;
        }

        // Static / GitHub Pages Screen Vision
        let reply = "";
        let prov = "screen-vision";
        const gem = getBrowserGeminiConfig();
        if (cv && gem.key) {
          const gemReply = await cv.askGeminiVision(gem.key, gem.model, question, dataUrl, "screen", {
            sensorHints: sceneSummary,
          });
          if (gemReply) { reply = gemReply; prov = `gemini/${gem.model}`; }
        }
        if (!reply && cv) {
          reply = cv.buildNaturalVisualReply(question, dets, metrics, "screen");
        }
        await deliverCameraLocalReply(
          reply || "Captured your screen frame! Add a Gemini API key in AI Brain for deep text and code analysis.",
          "thinking",
          prov,
          { icon: "👁", title: "Screen Vision", subtitle: `${cap.width}×${cap.height} Frame Analyzed`, status: "ok" }
        );
        return;
      } catch (_) { }
    }
    if (!IS_STATIC_DEMO) {
      sendCommand("what's on my screen", "vision_btn");
    } else {
      await deliverCameraLocalReply("Screen sharing was cancelled — click 👁 Screen again and choose a tab or window to share.", "neutral", "vision");
    }
  }

  if ($("btnCameraToggle")) {
    $("btnCameraToggle").addEventListener("click", () => {
      if (cameraState.active) stopCamera({ silent: false });
      else startCamera({ silent: false });
    });
  }
  if ($("btnCamClose")) {
    $("btnCamClose").addEventListener("click", () => stopCamera({ silent: false }));
  }
  if ($("btnCamFlip")) {
    $("btnCamFlip").addEventListener("click", () => flipCamera({ silent: true }));
  }
  if ($("btnCamDescribe")) {
    $("btnCamDescribe").addEventListener("click", () => {
      analyzeLiveCamera("What do you see right now?", { autoOpen: true, announceUser: true });
    });
  }
  if ($("btnCamGestures")) {
    $("btnCamGestures").addEventListener("click", () => {
      const enabled = toggleCameraGestures();
      $("liveJarvis").textContent = enabled
        ? "Hand & face gestures ON — wave, show Namaste, or smile at the camera!"
        : "Hand & face gestures OFF — click Describe or ask me anytime.";
    });
  }
  if ($("btnCamWatch")) {
    $("btnCamWatch").addEventListener("click", () => {
      const enabled = toggleCameraWatch();
      $("btnCamWatch").setAttribute("aria-pressed", enabled ? "true" : "false");
      $("liveJarvis").textContent = enabled
        ? "Watch mode active — hold up anything to the camera and I'll react!"
        : "Watch mode paused — click Describe or ask me anytime.";
    });
  }
  window.addEventListener("beforeunload", () => {
    if (cameraState.active) stopCamera({ silent: true });
  });

  if ($("btnVisionScreen")) {
    $("btnVisionScreen").addEventListener("click", captureAndAnalyzeBrowserScreen);
  }
  if ($("btnCloseChat")) {
    $("btnCloseChat").addEventListener("click", () => toggleChatDrawer(false));
  }
  if ($("btnClearChat")) {
    $("btnClearChat").addEventListener("click", async () => {
      await fetch("/api/history", { method: "DELETE" }).catch(() => { });
      const list = $("chatMessages");
      if (list) list.innerHTML = "";
      appendChatMessage("assistant", "Chat cleared! Hey there — what's next?", "jarvis");
    });
  }
  if ($("chatForm")) {
    $("chatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      ensureAudioContext();
      const inp = $("chatInput");
      const val = inp ? inp.value.trim() : "";
      if (!val) return;
      inp.value = "";
      sendCommand(val, "chat_text");
      inp.focus();
    });
  }

  if ($("exprStrip")) {
    $("exprStrip").addEventListener("click", (e) => {
      const btn = e.target.closest(".expr-pill");
      if (!btn || !btn.dataset.expr) return;
      setExpression(btn.dataset.expr, 6000);
    });
  }

  // Gentle 2.5D mouse/gaze parallax across the full viewport (recenters smoothly on leave)
  window.addEventListener("pointermove", (e) => {
    if (!vw || !vh) return;
    avatar.parallax.targetX = Math.max(-1, Math.min(1, (e.clientX / vw) * 2 - 1));
    avatar.parallax.targetY = Math.max(-1, Math.min(1, (e.clientY / vh) * 2 - 1));
  }, { passive: true });
  window.addEventListener("pointerleave", () => {
    avatar.parallax.targetX = 0;
    avatar.parallax.targetY = 0;
  });

  function applyLabBgState(enabled) {
    avatar.labBgEnabled = !!enabled;
    document.body.classList.toggle("lab-off", !avatar.labBgEnabled);
    const btn = $("btnLabBgToggle");
    if (btn) {
      btn.classList.toggle("active", avatar.labBgEnabled);
      btn.textContent = avatar.labBgEnabled ? "🏛 Lab" : "🌑 Studio";
    }
    try {
      localStorage.setItem("jarvis_lab_bg", avatar.labBgEnabled ? "1" : "0");
    } catch (_) { }
  }
  try {
    const savedLab = localStorage.getItem("jarvis_lab_bg");
    if (savedLab === "0") applyLabBgState(false);
    else applyLabBgState(true);
  } catch (_) { }

  if ($("btnLabBgToggle")) {
    $("btnLabBgToggle").addEventListener("click", (e) => {
      e.stopPropagation();
      applyLabBgState(!avatar.labBgEnabled);
    });
  }

  if ($("modeSwitcher")) {
    $("modeSwitcher").addEventListener("click", (e) => {
      const btn = e.target.closest(".mode-pill[data-mode]");
      if (!btn || !btn.dataset.mode) return;
      avatar.uiMode = btn.dataset.mode;
      document.body.dataset.uiMode = avatar.uiMode;
      document.querySelectorAll(".mode-pill[data-mode]").forEach((p) => p.classList.toggle("active", p === btn));
      if ($("exprStrip")) $("exprStrip").classList.toggle("hidden", avatar.uiMode !== "face");
      if ($("btnResetAngle") && avatar.uiMode !== "face") $("btnResetAngle").classList.add("hidden");
    });
  }

  if ($("bentoClose")) {
    $("bentoClose").addEventListener("click", () => $("bentoCard").classList.add("hidden"));
  }

  // Live AI Brain & LLM Setup Modal
  function syncLlmModalFields() {
    const sel = $("llmProviderSelect");
    if (!sel) return;
    const v = sel.value;
    $("groupGemini").classList.toggle("hidden", v !== "gemini" && v !== "auto");
    $("groupOpenai").classList.toggle("hidden", v !== "openai");
    $("groupGroq").classList.toggle("hidden", v !== "groq");
    $("groupOllama").classList.toggle("hidden", v !== "ollama");
  }

  async function openLlmModal() {
    const modal = $("llmModal");
    if (!modal) return;
    modal.classList.remove("hidden");
    $("llmFeedback").textContent = "";
    $("llmFeedback").classList.remove("error");

    if (IS_STATIC_DEMO) {
      const gem = getBrowserGeminiConfig();
      $("llmProviderSelect").value = "gemini";
      $("inputGeminiModel").value = gem.model || "gemini-2.5-flash";
      $("badgeGemini").textContent = gem.key ? "✓ Saved in browser" : "Optional for deep Vision AI";
      $("llmCurrentStatus").textContent = gem.key
        ? `Gemini Vision active (${gem.model}) + Built-in Live Camera Vision`
        : "Built-in Live Camera Vision (COCO-SSD) + Web AI active — add an optional Gemini key for deep visual scene reading";
      syncLlmModalFields();
      return;
    }

    try {
      const [diag, st] = await Promise.all([
        fetch("/api/llm/status").then((r) => r.json()),
        fetch("/api/status").then((r) => r.json()).catch(() => null),
      ]);
      if (st && st.persona && $("llmPersonaSelect")) {
        $("llmPersonaSelect").value = st.persona.name || "calm";
      }
      if (st && st.config && $("llmVoiceSelect")) {
        $("llmVoiceSelect").value = st.config.cloned_voice_enabled
          ? "cloned"
          : (st.config.edge_tts_voice || "piper:hi_IN-pratham-medium");
      }
      if (diag.active) {
        updateBrainBadge(diag.active);
        $("llmCurrentStatus").textContent = `Active: ${diag.active.provider} (${diag.active.model}) • Web Knowledge always ready`;
      }
      if (diag.llm_provider) $("llmProviderSelect").value = diag.llm_provider;
      if (diag.models) {
        if (diag.models.gemini) $("inputGeminiModel").value = diag.models.gemini;
        if (diag.models.openai) $("inputOpenaiModel").value = diag.models.openai;
        if (diag.models.groq) $("inputGroqModel").value = diag.models.groq;
        if (diag.models.ollama) $("inputOllamaModel").value = diag.models.ollama;
      }
      if (diag.ollama_url) $("inputOllamaUrl").value = diag.ollama_url;
      if (diag.configured) {
        $("badgeGemini").textContent = diag.configured.gemini ? "✓ Saved" : "";
        $("badgeOpenai").textContent = diag.configured.openai ? "✓ Saved" : "";
        $("badgeGroq").textContent = diag.configured.groq ? "✓ Saved" : "";
        $("badgeOllama").textContent = diag.configured.ollama
          ? `✓ Running (${(diag.ollama_models || []).length} models)`
          : "Not detected";
      }
      syncLlmModalFields();
    } catch (_) { }
  }

  async function submitLlmConfig(testConnection) {
    const fb = $("llmFeedback");
    fb.classList.remove("error");

    if (IS_STATIC_DEMO) {
      const gemKey = $("inputGeminiKey").value.trim();
      const gemModel = ($("inputGeminiModel").value || "gemini-2.5-flash").trim();
      try {
        if (gemKey) localStorage.setItem(STATIC_GEMINI_KEY_STORAGE, gemKey);
        localStorage.setItem(STATIC_GEMINI_MODEL_STORAGE, gemModel);
      } catch (_) { }
      const saved = getBrowserGeminiConfig();
      if ($("badgeGemini")) $("badgeGemini").textContent = saved.key ? "✓ Saved in browser" : "Optional for deep Vision AI";
      if ($("brainPillLabel")) $("brainPillLabel").textContent = saved.key ? "🧠 Gemini Vision AI" : "🌐 Live Web AI";
      $("llmCurrentStatus").textContent = saved.key
        ? `Gemini Vision active (${saved.model}) + Built-in Live Camera Vision`
        : "Built-in Live Camera Vision (COCO-SSD) + Web AI active";
      if ($("llmVoiceSelect")) {
        const vChoice = $("llmVoiceSelect").value;
        if (vChoice && vChoice !== "cloned") selectFavouriteVoice(vChoice);
      }
      $("inputGeminiKey").value = "";
      if (testConnection) {
        if (!saved.key) {
          fb.textContent = "Enter a Gemini API key first to test live Gemini AI (built-in Vision & Web AI already work with zero key!).";
          fb.classList.add("error");
          return;
        }
        fb.textContent = `Testing live Gemini (${saved.model})...`;
        const res = window.JarvisCameraVision && window.JarvisCameraVision.testGeminiConnection
          ? await window.JarvisCameraVision.testGeminiConnection(saved.key, saved.model)
          : { ok: false, message: "Gemini client unavailable." };
        fb.textContent = res.message || (res.ok ? "Gemini connected!" : "Gemini test failed.");
        fb.classList.toggle("error", !res.ok);
        return;
      }
      fb.textContent = saved.key
        ? "Saved in your browser! Chat, Google Search grounding, and Live Camera/Screen Vision now use Gemini."
        : "Settings saved! Built-in Live Camera Vision works with zero API keys.";
      return;
    }

    fb.textContent = testConnection ? "Testing live AI connection..." : "Saving configuration...";
    const body = {
      llm_provider: $("llmProviderSelect").value,
      gemini_api_key: $("inputGeminiKey").value.trim() || null,
      gemini_model: $("inputGeminiModel").value.trim() || null,
      openai_api_key: $("inputOpenaiKey").value.trim() || null,
      openai_model: $("inputOpenaiModel").value.trim() || null,
      groq_api_key: $("inputGroqKey").value.trim() || null,
      groq_model: $("inputGroqModel").value.trim() || null,
      ollama_url: $("inputOllamaUrl").value.trim() || null,
      ollama_model: $("inputOllamaModel").value.trim() || null,
      test_connection: !!testConnection,
    };
    try {
      const settingsPayload = {};
      if ($("llmPersonaSelect")) settingsPayload.persona = $("llmPersonaSelect").value;
      if ($("llmVoiceSelect")) {
        const vChoice = $("llmVoiceSelect").value;
        if (vChoice === "cloned") {
          settingsPayload.cloned_voice_enabled = true;
          settingsPayload.edge_tts_voice = "en-IN-PrabhatNeural";
        } else {
          settingsPayload.cloned_voice_enabled = false;
          settingsPayload.edge_tts_voice = vChoice;
        }
      }
      if (Object.keys(settingsPayload).length) {
        await fetch("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(settingsPayload),
        }).catch(() => { });
      }
      const res = await fetch("/api/llm/configure", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }).then((r) => r.json());
      if (res.diagnostics && res.diagnostics.active) {
        updateBrainBadge(res.diagnostics.active);
        $("llmCurrentStatus").textContent = `Active: ${res.diagnostics.active.provider} (${res.diagnostics.active.model})`;
      }
      fb.textContent = res.message || "Saved!";
      fb.classList.toggle("error", !res.ok);
      if (res.ok) {
        $("inputGeminiKey").value = "";
        $("inputOpenaiKey").value = "";
        $("inputGroqKey").value = "";
      }
    } catch (err) {
      fb.textContent = `Failed to save: ${err}`;
      fb.classList.add("error");
    }
  }

  if ($("btnAiBrain")) $("btnAiBrain").addEventListener("click", openLlmModal);
  if ($("btnCloseLlm")) $("btnCloseLlm").addEventListener("click", () => $("llmModal").classList.add("hidden"));
  if ($("llmModal")) {
    $("llmModal").addEventListener("click", (e) => {
      if (e.target === $("llmModal")) $("llmModal").classList.add("hidden");
    });
  }
  if ($("llmProviderSelect")) $("llmProviderSelect").addEventListener("change", syncLlmModalFields);
  if ($("llmForm")) {
    $("llmForm").addEventListener("submit", (e) => {
      e.preventDefault();
      submitLlmConfig(false);
    });
  }
  if ($("btnTestLlm")) $("btnTestLlm").addEventListener("click", () => submitLlmConfig(true));

  // =========================================================================
  // 11. Interactive All-Voices Studio (Play & Select Favourite — Local + Pages)
  // =========================================================================
  const voiceStudio = {
    voices: [],
    activeVoice: "piper:hi_IN-pratham-medium",
    filter: "Indian",
    query: "",
    loadingId: null,
    playingId: null,
  };

  function getStudioRateStr() {
    const el = $("voiceRateRange");
    const v = el ? parseInt(el.value, 10) || 0 : 0;
    return `${v >= 0 ? "+" : ""}${v}%`;
  }

  function getStudioPitchStr() {
    const el = $("voicePitchRange");
    const v = el ? parseInt(el.value, 10) || 0 : 0;
    return `${v >= 0 ? "+" : ""}${v}Hz`;
  }

  function syncStudioSliders() {
    const r = $("voiceRateRange") ? parseInt($("voiceRateRange").value, 10) || 0 : 0;
    const p = $("voicePitchRange") ? parseInt($("voicePitchRange").value, 10) || 0 : 0;
    if ($("voiceRateVal")) $("voiceRateVal").textContent = r === 0 ? "Normal" : `${r > 0 ? "+" : ""}${r}%`;
    if ($("voicePitchVal")) $("voicePitchVal").textContent = p === 0 ? "Natural" : `${p > 0 ? "+" : ""}${p}Hz`;
  }

  function updateVoiceHeaderPills() {
    if ($("voiceCountPill")) $("voiceCountPill").textContent = `${voiceStudio.voices.length}`;
    const indiaPill = $("indiaFilterPill");
    if (indiaPill) {
      const inCount = voiceStudio.voices.filter((v) => v.accent === "Indian").length;
      indiaPill.textContent = inCount > 0 ? `🇮🇳 India (${inCount})` : "🇮🇳 India";
    }
    const pill = $("voiceActivePill");
    if (!pill) return;
    const found = voiceStudio.voices.find((v) => v.id === voiceStudio.activeVoice);
    if (found) {
      pill.textContent = `${found.flag} ${found.name}`;
    } else if (voiceStudio.activeVoice === DEFAULT_VOICE_ID) {
      pill.textContent = "🇮🇳 Pratham (Piper)";
    } else {
      pill.textContent = voiceStudio.activeVoice;
    }
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function buildBrowserVoiceCatalog() {
    const raw = (window.speechSynthesis && window.speechSynthesis.getVoices()) || [];
    const list = cachedBrowserVoices.length ? cachedBrowserVoices : raw;
    const isFemale = (n) => /female|swara|neerja|heera|kalpana|zira|samantha|aria|jenny|sonia|libby|natasha|ava|emma|veena|lekha|aarohi|dhwani|tanishaa|pallavi|shruti|sapna|sobhana|gul/i.test(n);
    const isMale = (n) => /prabhat|madhur|ravi|hemant|rishi|salman|manohar|niranjan|bashkar|valluvar|mohan|gagan|midhun|male|ryan|daniel|george|andrew|guy|david|mark|arjun|brian|thomas/i.test(n);
    const isIndianHint = (lang, name) =>
      /-IN\b|^hi\b|^mr\b|^gu\b|^bn\b|^ta\b|^te\b|^kn\b|^ml\b|^pa\b/i.test(lang) ||
      /india|hindi|ravi|heera|hemant|kalpana|prabhat|madhur|swara|neerja|rishi|veena|lekha|salman|manohar|aarohi|niranjan|dhwani|bashkar|tanishaa|valluvar|pallavi|mohan|shruti|gagan|sapna|midhun|sobhana/i.test(name);
    const flagMap = { IN: ["🇮🇳", "Indian"], GB: ["🇬🇧", "British"], US: ["🇺🇸", "American"], AU: ["🇦🇺", "Australian"], CA: ["🇨🇦", "Canadian"], IE: ["🇮🇪", "Irish"] };
    const mapped = list.map((v) => {
      const lang = String(v.lang || "en-US");
      const region = (lang.split("-")[1] || "").toUpperCase();
      const indian = isIndianHint(lang, String(v.name || ""));
      const [flag, accent] = indian ? ["🇮🇳", "Indian"] : (flagMap[region] || ["🌐", lang]);
      const name = String(v.name || "Voice").replace(/^Microsoft\s+/i, "").replace(/\s+Online\s*\(Natural\)/i, "").trim();
      const gender = isFemale(v.name) ? "Female" : isMale(v.name) ? "Male" : "Neutral";
      const featured = indian || (/GB$|US$/i.test(lang) && /ryan|aria|guy|andrew|david|zira|google/i.test(v.name));
      return {
        id: v.voiceURI || v.name,
        name,
        gender,
        locale: lang,
        accent,
        flag,
        featured,
        engine: "Browser",
        style: `${v.name} (${lang})`,
        sample: /^hi/i.test(lang)
          ? `नमस्ते भाई! मैं ${name} हूँ — यह आवाज़ कैसी लग रही है?`
          : `Hey there! I'm ${name} — how does this voice sound for J.A.R.V.I.S.?`,
        _browserVoice: v,
      };
    });
    // Sort Indian voices first so they appear right at the top
    return mapped.sort((a, b) => (b.accent === "Indian" ? 1 : 0) - (a.accent === "Indian" ? 1 : 0));
  }

  function renderVoiceStudio() {
    const listEl = $("voiceList");
    if (!listEl) return;
    const q = (voiceStudio.query || "").toLowerCase().trim();
    const f = voiceStudio.filter;
    const filtered = voiceStudio.voices.filter((v) => {
      if (q) {
        const hay = `${v.name} ${v.id} ${v.accent} ${v.locale} ${v.gender} ${v.engine || ""} ${v.style}`.toLowerCase();
        if (!hay.includes(q)) return false;
      } else if (f === "featured") {
        if (!v.featured) return false;
      } else if (f === "Male" || f === "Female") {
        if (v.gender !== f) return false;
      } else if (f !== "all") {
        if (v.accent !== f) return false;
      }
      return true;
    });

    if (!filtered.length) {
      listEl.innerHTML = `<div class="voice-empty">No voices matched "${escapeHtml(q || f)}". Try clicking <strong>🌍 All</strong> or searching another accent.</div>`;
      return;
    }

    // Cap initial DOM render smoothly to 120 items if unfiltered All (or full search results)
    const shown = filtered.slice(0, q ? 160 : 120);
    const extraNote =
      filtered.length > shown.length
        ? `<div class="voice-empty">Showing ${shown.length} of ${filtered.length} voices — type in the search bar above to find any language or name instantly.</div>`
        : IS_STATIC_DEMO
          ? `<div class="voice-empty">Audition all <strong>20 bundled Indian neural voices</strong> (Prabhat, Pratham, Rohan, Kokoro Omega/Arjun/Kabir, Salman, Ravi, Punjabi &amp; more) + your browser voices right here! Run locally (<code>python main.py</code>) for all <strong>56 Indian voices</strong> (353 total) live on every reply.</div>`
          : "";

    listEl.innerHTML =
      shown
        .map((v) => {
          const isActive = v.id === voiceStudio.activeVoice;
          const isLoading = v.id === voiceStudio.loadingId;
          const isPlaying = v.id === voiceStudio.playingId;
          const playLbl = isLoading
            ? (String(v.id || "").startsWith("piper:") || String(v.id || "").startsWith("kokoro:") ? "⏳ Preparing..." : "⏳ Loading...")
            : isPlaying
              ? "🔊 Playing..."
              : "▶ Play";
          const selLbl = isActive ? "★ Selected" : "✓ Select";
          const engBadge = v.engine ? `<span class="voice-engine-badge">${escapeHtml(v.engine)}</span>` : "";
          return `
            <div class="voice-card ${isActive ? "active" : ""}" data-voice-id="${escapeHtml(v.id)}">
              <div class="voice-card-top">
                <div class="voice-card-name"><span>${escapeHtml(v.flag)}</span><span>${escapeHtml(v.name)}</span></div>
                <div class="voice-card-meta-group">
                  ${engBadge}
                  <span class="voice-card-meta">${escapeHtml(v.locale)} • ${escapeHtml(v.gender)}</span>
                </div>
              </div>
              <div class="voice-card-style">${escapeHtml(v.style)}</div>
              <div class="voice-card-actions">
                <button type="button" class="voice-btn ${isPlaying ? "playing" : ""}" data-action="play" data-voice-id="${escapeHtml(v.id)}">${playLbl}</button>
                <button type="button" class="voice-btn ${isActive ? "kept" : "keep"}" data-action="select" data-voice-id="${escapeHtml(v.id)}">${selLbl}</button>
              </div>
            </div>
          `;
        })
        .join("") + extraNote;
  }

  async function playUrlWithLipSync(url, text, expression = "smiling", onEndedCb = null) {
    stopBrowserAudio();
    const mySeq = avatar.speechSeq;
    avatar.pausedForSpeech = true;
    avatar.agcPeakRms = 0.16;
    avatar.videoLips.reelPos = 0;
    avatar.videoLips.silenceSec = 0;
    stopRecognitionOnly();
    if (expression) setExpression(expression, 10000);
    setState("speaking");

    const onDone = () => {
      if (mySeq !== avatar.speechSeq) return;
      avatar.ttsAnalyser = null;
      avatar.activeAudioEl = null;
      avatar.activeBufferSource = null;
      avatar.pausedForSpeech = false;
      avatar.exprHoldUntil = performance.now() + 2400;
      if (avatar.state === "speaking") setState("idle");
      if (onEndedCb) onEndedCb();
      if (avatar.handsFree) startRecognition({ continuous: true });
    };

    try {
      const resp = await fetch(url, { priority: "high" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      if (mySeq !== avatar.speechSeq) return;
      voiceDebug.lastSource = "sample-url";
      voiceDebug.lastBlobSize = blob.size;
      voiceDebug.playCount++;
      const played = await playAudioBlobReliably(blob, onDone, mySeq);
      if (played || avatar.pendingAudioReplay) return;
    } catch (_) { }
    if (mySeq === avatar.speechSeq) speakFallbackSynth(text, onDone);
  }

  async function loadAllVoices() {
    const listEl = $("voiceList");
    if (listEl && !voiceStudio.voices.length) {
      listEl.innerHTML = `<div class="voice-empty">Loading all available neural voices...</div>`;
    }
    if (IS_STATIC_DEMO) {
      // If user has their local J.A.R.V.I.S. server running on this PC, load all 353 live voices directly!
      let bridgeAvailable = false;
      try {
        const ctrl = new AbortController();
        const t = setTimeout(() => ctrl.abort(), 1200);
        const liveRes = await fetch(`${LOCAL_TTS_ORIGIN}/api/voices`, { signal: ctrl.signal });
        clearTimeout(t);
        if (liveRes.ok) {
          const data = await liveRes.json();
          if (Array.isArray(data.voices) && data.voices.length) {
            bridgeAvailable = true;
            voiceStudio.voices = data.voices;
            voiceStudio.activeVoice = data.active_voice || DEFAULT_VOICE_ID;
            voiceDebug.activeVoice = voiceStudio.activeVoice;
            try {
              localStorage.setItem(STATIC_VOICE_KEY, voiceStudio.activeVoice);
            } catch (_) { }
            localBridgeRetryAfter = 0;
            syncStudioSliders();
            updateVoiceHeaderPills();
            renderVoiceStudio();
            return;
          }
        }
      } catch (_) {
        localBridgeRetryAfter = Date.now() + 30000;
      }

      let bundled = [];
      try {
        const res = await fetch(`./voice_samples/catalog.json?v=${ASSET_VER}`);
        if (res.ok) bundled = await res.json();
      } catch (_) { }
      const browserList = buildBrowserVoiceCatalog();
      const seenIds = new Set(bundled.map((v) => v.id));
      voiceStudio.voices = [
        ...bundled,
        ...browserList.filter((v) => !seenIds.has(v.id)),
      ];
      try {
        const saved = localStorage.getItem(STATIC_VOICE_KEY);
        if (saved && voiceStudio.voices.some((v) => v.id === saved)) {
          voiceStudio.activeVoice = saved;
        } else {
          voiceStudio.activeVoice = DEFAULT_VOICE_ID;
          localStorage.setItem(STATIC_VOICE_KEY, DEFAULT_VOICE_ID);
        }
      } catch (_) {
        voiceStudio.activeVoice = DEFAULT_VOICE_ID;
      }
      voiceDebug.activeVoice = voiceStudio.activeVoice;
      if (!voiceStudio.voices.some((v) => v.accent === "Indian")) {
        voiceStudio.filter = "all";
        document.querySelectorAll(".voice-filter-pill").forEach((p) => p.classList.toggle("active", p.dataset.filter === "all"));
      }
      syncStudioSliders();
      updateVoiceHeaderPills();
      renderVoiceStudio();

      // Pre-warm Pratham (or selected Piper voice) quietly after initial UI & instant clips finish loading
      if (!bridgeAvailable && voiceStudio.activeVoice.startsWith("piper:") && window.JarvisPiperBrowser) {
        const mId = voiceStudio.activeVoice.slice(voiceStudio.activeVoice.indexOf(":") + 1).trim();
        if (window.JarvisPiperBrowser.isSupportedModel(mId)) {
          setTimeout(() => {
            window.JarvisPiperBrowser.warmup(mId).catch(() => { });
          }, 8000);
        }
      }
      return;
    }

    try {
      const data = await fetch("/api/voices").then((r) => r.json());
      voiceStudio.voices = Array.isArray(data.voices) ? data.voices : [];
      if (data.active_voice) voiceStudio.activeVoice = data.active_voice;
      if (data.rate && $("voiceRateRange")) {
        $("voiceRateRange").value = String(parseInt(String(data.rate).replace("%", ""), 10) || 0);
      }
      if (data.pitch && $("voicePitchRange")) {
        $("voicePitchRange").value = String(parseInt(String(data.pitch).replace(/hz/i, ""), 10) || 0);
      }
      syncStudioSliders();
      updateVoiceHeaderPills();
      renderVoiceStudio();
    } catch (_) {
      voiceStudio.voices = buildBrowserVoiceCatalog();
      updateVoiceHeaderPills();
      renderVoiceStudio();
    }
  }

  async function playVoiceSample(voiceId) {
    ensureAudioContext();
    if (!avatar.speakEnabled) {
      avatar.speakEnabled = true;
      $("btnVoice").classList.add("active");
      $("btnVoice").textContent = "🔊 Voice ON";
    }
    stopBrowserAudio();
    const meta = voiceStudio.voices.find((v) => v.id === voiceId);
    const customLine = $("voiceSampleInput") ? $("voiceSampleInput").value.trim() : "";

    if (IS_STATIC_DEMO && !(meta && meta._browserVoice)) {
      const liveText = customLine || (meta && meta.sample) || `Hey there! I'm ${meta ? meta.name : voiceId}.`;
      // Instant bundled MP3 audition when no custom sentence was typed
      if (meta && meta.sample_url && !customLine) {
        voiceStudio.playingId = voiceId;
        renderVoiceStudio();
        $("liveJarvis").textContent = `🎧 ${meta.flag} ${meta.name} (${meta.engine}): "${liveText}"`;
        await playUrlWithLipSync(`${meta.sample_url}?v=${ASSET_VER}`, liveText, "smiling", () => {
          voiceStudio.playingId = null;
          renderVoiceStudio();
        });
        return;
      }
      // Custom sentence (or non-bundled Piper voice): try local server bridge, then native in-browser Piper WASM!
      voiceStudio.loadingId = voiceId;
      renderVoiceStudio();
      const liveRes = await synthesizeViaBackend(liveText, voiceId);
      let wasmBlob = null;
      if (!(liveRes && liveRes.audio_base64) && voiceId.startsWith("piper:")) {
        wasmBlob = await synthesizePiperInBrowser(voiceId, liveText);
      }
      voiceStudio.loadingId = null;
      if ((liveRes && liveRes.audio_base64) || wasmBlob) {
        voiceStudio.playingId = voiceId;
        renderVoiceStudio();
        $("liveJarvis").textContent = `🎧 ${meta ? `${meta.flag} ${meta.name}` : voiceId}: "${(liveRes && liveRes.text) || liveText}"`;
        await speakInBrowser(
          (liveRes && liveRes.text) || liveText,
          liveRes ? liveRes.audio_base64 : null,
          "smiling",
          (liveRes && liveRes.mime) || "audio/wav",
          wasmBlob,
          voiceId
        );
        const activeSrc = avatar.activeBufferSource || avatar.activeAudioEl;
        if (activeSrc) {
          const prevEnded = activeSrc.onended;
          activeSrc.onended = () => {
            voiceStudio.playingId = null;
            renderVoiceStudio();
            if (prevEnded) prevEnded();
          };
        }
        return;
      }
    }

    if (IS_STATIC_DEMO || (meta && meta._browserVoice)) {
      const text = customLine || (meta && meta.sample) || "Hey there! How does this voice sound?";
      const rPct = $("voiceRateRange") ? parseInt($("voiceRateRange").value, 10) || 0 : 0;
      const pHz = $("voicePitchRange") ? parseInt($("voicePitchRange").value, 10) || 0 : 0;
      voiceStudio.playingId = voiceId;
      renderVoiceStudio();
      $("liveJarvis").textContent = `🎧 ${meta ? `${meta.flag} ${meta.name}` : voiceId}: "${text}"`;
      setExpression("smiling", 8000);
      setState("speaking");
      speakFallbackSynth(
        text,
        () => {
          voiceStudio.playingId = null;
          renderVoiceStudio();
          if (avatar.state === "speaking") setState("idle");
        },
        meta ? meta._browserVoice : null,
        Math.max(0.65, Math.min(1.5, 1.0 + rPct / 100)),
        Math.max(0.65, Math.min(1.4, 0.96 + pHz * 0.04))
      );
      return;
    }

    voiceStudio.loadingId = voiceId;
    voiceStudio.playingId = null;
    renderVoiceStudio();
    try {
      const res = await fetch("/api/voices/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          voice: voiceId,
          text: customLine,
          rate: getStudioRateStr(),
          pitch: getStudioPitchStr(),
        }),
      }).then((r) => r.json());
      voiceStudio.loadingId = null;
      if (res.ok && res.audio_base64) {
        voiceStudio.playingId = voiceId;
        renderVoiceStudio();
        $("liveJarvis").textContent = `🎧 ${meta ? `${meta.flag} ${meta.name}` : voiceId}: "${res.text}"`;
        await speakInBrowser(res.text, res.audio_base64, "smiling", res.mime || "audio/mpeg");
        const activeSrc = avatar.activeBufferSource || avatar.activeAudioEl;
        if (activeSrc) {
          const prevEnded = activeSrc.onended;
          activeSrc.onended = () => {
            voiceStudio.playingId = null;
            renderVoiceStudio();
            if (prevEnded) prevEnded();
          };
        }
      } else {
        $("liveJarvis").textContent = "Could not synthesize that voice right now — try another voice.";
        renderVoiceStudio();
      }
    } catch (_) {
      voiceStudio.loadingId = null;
      voiceStudio.playingId = null;
      renderVoiceStudio();
    }
  }

  async function selectFavouriteVoice(voiceId) {
    ensureAudioContext();
    stopBrowserAudio();
    const meta = voiceStudio.voices.find((v) => v.id === voiceId);

    if (IS_STATIC_DEMO || (meta && meta._browserVoice)) {
      voiceStudio.activeVoice = voiceId;
      voiceDebug.activeVoice = voiceId;
      try {
        localStorage.setItem("jarvis_static_voice_uri", voiceId);
        localStorage.setItem(STATIC_VOICE_KEY, voiceId);
      } catch (_) { }
      updateVoiceHeaderPills();
      renderVoiceStudio();
      // Sync live selection with local J.A.R.V.I.S. server if running on this PC
      if (IS_STATIC_DEMO && !(meta && meta._browserVoice)) {
        try {
          const ctrl = new AbortController();
          const t = setTimeout(() => ctrl.abort(), 2000);
          const liveSel = await fetch(`${LOCAL_TTS_ORIGIN}/api/voices/select`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              voice: voiceId,
              rate: getStudioRateStr(),
              pitch: getStudioPitchStr(),
              speak_confirmation: avatar.speakEnabled,
            }),
            signal: ctrl.signal,
          });
          clearTimeout(t);
          if (liveSel.ok) {
            const data = await liveSel.json();
            if (data && data.ok) {
              localBridgeRetryAfter = 0;
              $("liveJarvis").textContent = data.text || `Selected ${data.name || voiceId}!`;
              if (avatar.speakEnabled && data.audio_base64) {
                await speakInBrowser(data.text, data.audio_base64, "happy", data.mime || "audio/mpeg", null, voiceId);
              }
              return;
            }
          }
        } catch (_) { }
      }
      const isPiperWasm = voiceId.startsWith("piper:");
      const isNeuralSample = Boolean(meta && meta.sample_url && !meta._browserVoice);
      const confirmMsg = isPiperWasm
        ? `बहुत बढ़िया! अब मैं ${meta ? meta.name : "Pratham"} की आवाज़ में बात करूँगा।`
        : isNeuralSample
          ? `Selected ${meta.flag} ${meta.name} (${meta.engine})!`
          : `Selected ${meta ? meta.name : voiceId} as your favourite voice!`;
      $("liveJarvis").textContent = confirmMsg;
      if (avatar.speakEnabled) {
        if (isPiperWasm && window.JarvisPiperBrowser) {
          const mId = voiceId.slice(voiceId.indexOf(":") + 1).trim();
          const ready = window.JarvisPiperBrowser.isReady(mId) || (await window.JarvisPiperBrowser.isCached(mId));
          if (ready) {
            await speakInBrowser(confirmMsg, null, "happy", "audio/wav", null, voiceId);
          } else if (isNeuralSample) {
            window.JarvisPiperBrowser.warmup(mId).catch(() => { });
            await playUrlWithLipSync(`${meta.sample_url}?v=${ASSET_VER}`, confirmMsg, "happy");
          } else {
            await speakInBrowser(confirmMsg, null, "happy", "audio/wav", null, voiceId);
          }
        } else if (isNeuralSample) {
          await playUrlWithLipSync(`${meta.sample_url}?v=${ASSET_VER}`, confirmMsg, "happy");
        } else {
          setExpression("happy", 6000);
          setState("speaking");
          speakFallbackSynth(confirmMsg, () => {
            if (avatar.state === "speaking") setState("idle");
          }, meta ? meta._browserVoice : null);
        }
      }
      return;
    }

    try {
      const res = await fetch("/api/voices/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          voice: voiceId,
          rate: getStudioRateStr(),
          pitch: getStudioPitchStr(),
          speak_confirmation: avatar.speakEnabled,
        }),
      }).then((r) => r.json());
      if (res.ok) {
        voiceStudio.activeVoice = res.active_voice || voiceId;
        voiceStudio.playingId = null;
        updateVoiceHeaderPills();
        renderVoiceStudio();
        $("liveJarvis").textContent = res.text || `Selected ${res.name || voiceId} as your favourite voice!`;
        if (avatar.speakEnabled && res.audio_base64) {
          await speakInBrowser(res.text, res.audio_base64, "happy", res.mime || "audio/mpeg");
        }
      }
    } catch (_) { }
  }

  function toggleVoiceDrawer(force) {
    const drawer = $("voiceDrawer");
    const btn = $("btnVoicesToggle");
    if (!drawer) return;
    const shouldOpen = typeof force === "boolean" ? force : drawer.classList.contains("hidden");
    drawer.classList.toggle("hidden", !shouldOpen);
    document.body.classList.toggle("voice-drawer-open", shouldOpen);
    if (btn) btn.classList.toggle("active", shouldOpen);
    if (shouldOpen) loadAllVoices();
  }

  if ($("btnVoicesToggle")) $("btnVoicesToggle").addEventListener("click", () => toggleVoiceDrawer());
  if ($("btnCloseVoices")) $("btnCloseVoices").addEventListener("click", () => toggleVoiceDrawer(false));
  if ($("voiceRateRange")) $("voiceRateRange").addEventListener("input", syncStudioSliders);
  if ($("voicePitchRange")) $("voicePitchRange").addEventListener("input", syncStudioSliders);
  if ($("voiceSearchInput")) {
    $("voiceSearchInput").addEventListener("input", (e) => {
      voiceStudio.query = e.target.value || "";
      renderVoiceStudio();
    });
  }
  if ($("voiceFilters")) {
    $("voiceFilters").addEventListener("click", (e) => {
      const btn = e.target.closest(".voice-filter-pill");
      if (!btn || !btn.dataset.filter) return;
      voiceStudio.filter = btn.dataset.filter;
      document.querySelectorAll(".voice-filter-pill").forEach((p) => p.classList.toggle("active", p === btn));
      renderVoiceStudio();
    });
  }
  if ($("voiceList")) {
    $("voiceList").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-action]");
      if (!btn) return;
      const vid = btn.dataset.voiceId;
      if (!vid) return;
      if (btn.dataset.action === "play") playVoiceSample(vid);
      else if (btn.dataset.action === "select") selectFavouriteVoice(vid);
    });
  }

  $("btnConfirmYes").addEventListener("click", () => {
    if (avatar.pendingToken && avatar.ws) {
      avatar.ws.send(JSON.stringify({ type: "confirm", token: avatar.pendingToken, approved: true }));
    }
  });
  $("btnConfirmNo").addEventListener("click", () => {
    if (avatar.pendingToken && avatar.ws) {
      avatar.ws.send(JSON.stringify({ type: "confirm", token: avatar.pendingToken, approved: false }));
    }
  });

  window.addEventListener("keydown", (e) => {
    const tag = document.activeElement ? document.activeElement.tagName : "";
    const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
    if (e.code === "Escape") {
      if ($("llmModal") && !$("llmModal").classList.contains("hidden")) $("llmModal").classList.add("hidden");
      else if ($("voiceDrawer") && !$("voiceDrawer").classList.contains("hidden")) toggleVoiceDrawer(false);
      else if ($("chatDrawer") && !$("chatDrawer").classList.contains("hidden")) toggleChatDrawer(false);
      else interruptAll();
      return;
    }
    if (typing) return;
    if (e.code === "Space" && !e.repeat) {
      e.preventDefault();
      triggerTalk();
    } else if (e.code === "ArrowLeft") {
      e.preventDefault();
      avatar.targetAngleDeg -= 15;
    } else if (e.code === "ArrowRight") {
      e.preventDefault();
      avatar.targetAngleDeg += 15;
    } else if (e.key === "0" || e.key === "r" || e.key === "R") {
      resetToFront();
    } else if (e.key === "/" || e.key === "c" || e.key === "C") {
      e.preventDefault();
      toggleChatDrawer(true);
    } else if (e.key === "v" || e.key === "V") {
      e.preventDefault();
      captureAndAnalyzeBrowserScreen();
    } else if (e.key === "k" || e.key === "K") {
      e.preventDefault();
      if (cameraState.active) stopCamera({ silent: false });
      else startCamera({ silent: false });
    }
  });

  connectWebSocket();
})();
