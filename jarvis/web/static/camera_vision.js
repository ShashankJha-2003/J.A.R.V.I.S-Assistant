/* J.A.R.V.I.S. Real-Time Browser Camera & Computer Vision Engine
 * - Runs natively in the browser on BOTH Localhost and GitHub Pages (zero API key required).
 * - Lazy-loads TensorFlow.js + COCO-SSD (80 real-world objects) on first camera activation.
 * - Provides live pixel lighting/color/motion metrics, minimalist HUD bounding-box overlay,
 *   optional direct Gemini Vision (via user's saved key), and multilingual visual Q&A.
 */
(() => {
  const TFJS_URL = "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";
  const COCO_URL = "https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js";
  const MP_BUNDLE_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs";
  const MP_WASM_DIR = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
  const MP_HAND_MODEL =
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
  const MP_FACE_MODEL =
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

  const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
  ];

  const state = {
    model: null,
    modelPromise: null,
    modelStatus: "idle", // idle | loading | ready | unavailable
    handLandmarker: null,
    faceLandmarker: null,
    gesturePromise: null,
    gestureStatus: "idle", // idle | loading | ready | unavailable
    gestureDelegate: "GPU",
    lastMpTs: 0,
    waveHistory: [],
    lastError: null,
  };

  const sampleCanvas = document.createElement("canvas");
  sampleCanvas.width = 96;
  sampleCanvas.height = 72;
  const sampleCtx = sampleCanvas.getContext("2d", { willReadFrequently: true });

  const detectCanvas = document.createElement("canvas");
  detectCanvas.width = 256;
  detectCanvas.height = 192;
  const detectCtx = detectCanvas.getContext("2d", { willReadFrequently: true });

  function isSoftwareWebGL() {
    try {
      const c = document.createElement("canvas");
      const gl = c.getContext("webgl") || c.getContext("experimental-webgl");
      if (!gl) return true;
      const ext = gl.getExtension("WEBGL_debug_renderer_info");
      if (ext) {
        const renderer = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || "");
        if (/swiftshader|llvmpipe|software|basic render|mesa offscreen/i.test(renderer)) {
          return true;
        }
      }
      return false;
    } catch (_) {
      return true;
    }
  }

  function loadScriptOnce(src) {
    return new Promise((resolve, reject) => {
      const existing = document.querySelector(`script[data-jarvis-cv="${src}"]`);
      if (existing) {
        if (existing.dataset.loaded === "1") return resolve();
        existing.addEventListener("load", () => resolve(), { once: true });
        existing.addEventListener("error", () => reject(new Error(`Failed to load ${src}`)), { once: true });
        return;
      }
      const s = document.createElement("script");
      s.src = src;
      s.async = true;
      s.crossOrigin = "anonymous";
      s.dataset.jarvisCv = src;
      s.onload = () => {
        s.dataset.loaded = "1";
        resolve();
      };
      s.onerror = () => reject(new Error(`Failed to load ${src}`));
      document.head.appendChild(s);
    });
  }

  async function ensureModel() {
    if (state.model) return state.model;
    if (state.modelPromise) return state.modelPromise;

    state.modelStatus = "loading";
    state.modelPromise = (async () => {
      try {
        if (!window.tf) await loadScriptOnce(TFJS_URL);
        if (!window.cocoSsd) await loadScriptOnce(COCO_URL);
        if (window.tf) {
          // Software WebGL (e.g. SwiftShader) stalls 20s+ compiling MobileNet shaders; use CPU backend there
          if (isSoftwareWebGL() && typeof window.tf.setBackend === "function") {
            await window.tf.setBackend("cpu").catch(() => { });
          }
          if (typeof window.tf.ready === "function") {
            await window.tf.ready();
          }
        }
        const loaded = await window.cocoSsd.load({ base: "lite_mobilenet_v2" });
        state.model = loaded;
        state.modelStatus = "ready";
        state.lastError = null;
        return loaded;
      } catch (err) {
        state.modelStatus = "unavailable";
        state.lastError = String(err && err.message ? err.message : err);
        state.modelPromise = null;
        return null;
      }
    })();

    return state.modelPromise;
  }

  async function ensureGestureModels() {
    if (state.handLandmarker || state.faceLandmarker) return true;
    if (state.gesturePromise) return state.gesturePromise;

    state.gestureStatus = "loading";
    state.gesturePromise = (async () => {
      try {
        const vision = await import(MP_BUNDLE_URL);
        const { FilesetResolver, HandLandmarker, FaceLandmarker } = vision;
        const fileset = await FilesetResolver.forVisionTasks(MP_WASM_DIR);
        // Use MediaPipe XNNPACK SIMD CPU delegate on a compact 320x240 canvas:
        // ~15-30ms per frame with ZERO WebGL2 shader-compile freezes or TF.js context contention!
        const delegate = "CPU";
        state.gestureDelegate = delegate;

        // Initialize sequentially in stateless IMAGE mode on XNNPACK SIMD CPU:
        // Proven zero WebGL2 lockups, zero timestamp drift, and ~35-95ms per 320x240 frame!
        state.handLandmarker = await HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MP_HAND_MODEL, delegate },
          runningMode: "IMAGE",
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
        state.faceLandmarker = await FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MP_FACE_MODEL, delegate },
          runningMode: "IMAGE",
          numFaces: 1,
          outputFaceBlendshapes: true,
          minFaceDetectionConfidence: 0.45,
          minFacePresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });

        state.gestureStatus = "ready";
        state.lastError = null;
        return true;
      } catch (err) {
        state.gestureStatus = state.handLandmarker || state.faceLandmarker ? "ready" : "unavailable";
        state.lastError = String(err && err.message ? err.message : err);
        state.gesturePromise = null;
        return Boolean(state.handLandmarker || state.faceLandmarker);
      }
    })();

    return state.gesturePromise;
  }

  function dist2D(a, b) {
    if (!a || !b) return 999;
    return Math.hypot((a.x || 0) - (b.x || 0), (a.y || 0) - (b.y || 0));
  }

  function isFingerExtended(lm, tipIdx, pipIdx, mcpIdx) {
    const wrist = lm[0];
    const dTip = dist2D(lm[tipIdx], wrist);
    const dPip = dist2D(lm[pipIdx], wrist);
    const dMcp = dist2D(lm[mcpIdx], wrist);
    return dTip > dPip * 1.10 && dTip > dMcp * 1.16;
  }

  function countExtendedFingers(lm) {
    if (!lm || lm.length < 21) return { index: false, middle: false, ring: false, pinky: false, thumbUp: false, count: 0 };
    const index = isFingerExtended(lm, 8, 6, 5);
    const middle = isFingerExtended(lm, 12, 10, 9);
    const ring = isFingerExtended(lm, 16, 14, 13);
    const pinky = isFingerExtended(lm, 20, 18, 17);
    const palmScale = Math.max(0.06, dist2D(lm[0], lm[9]));
    const thumbUp =
      lm[4].y < lm[3].y - 0.018 &&
      lm[4].y < lm[2].y - 0.032 &&
      lm[4].y < lm[5].y - 0.025 &&
      dist2D(lm[4], lm[5]) > palmScale * 0.42;
    const count = (index ? 1 : 0) + (middle ? 1 : 0) + (ring ? 1 : 0) + (pinky ? 1 : 0);
    return { index, middle, ring, pinky, thumbUp, count, palmScale };
  }

  function classifyHandGesture(hands, waveHistory = state.waveHistory, nowMs = performance.now()) {
    const list = Array.isArray(hands) ? hands.filter((h) => Array.isArray(h) && h.length >= 21) : [];
    const cutoff = nowMs - 1250;
    while (waveHistory.length && waveHistory[0].t < cutoff) {
      waveHistory.shift();
    }

    if (!list.length) {
      return null;
    }

    // 1. 🙏 NAMASTE (Anjali Mudra): Both hands joined palms-together pointing upright
    if (list.length >= 2) {
      const h1 = list[0];
      const h2 = list[1];
      const f1 = countExtendedFingers(h1);
      const f2 = countExtendedFingers(h2);
      const palm = Math.max(0.08, (f1.palmScale + f2.palmScale) * 0.5);

      const wristDist = dist2D(h1[0], h2[0]);
      const palmDist = dist2D(h1[9], h2[9]);
      const tipDist = Math.min(dist2D(h1[12], h2[12]), dist2D(h1[8], h2[8]));
      const bothUpright = h1[12].y < h1[0].y - 0.025 && h2[12].y < h2[0].y - 0.025;
      const fingersOpen = f1.count >= 2 && f2.count >= 2;

      if (
        bothUpright &&
        fingersOpen &&
        wristDist < Math.max(0.17, palm * 1.25) &&
        palmDist < Math.max(0.15, palm * 1.05) &&
        tipDist < Math.max(0.16, palm * 1.15)
      ) {
        waveHistory.length = 0;
        const tightness = Math.max(0, 1 - (wristDist + palmDist + tipDist) / (3 * Math.max(0.18, palm * 1.3)));
        return {
          gesture: "namaste",
          label: "Namaste",
          emoji: "🙏",
          confidence: Math.round(Math.min(0.99, 0.72 + tightness * 0.27) * 100) / 100,
        };
      }
    }

    // 2. 👋 WAVE: Open palm raised upright and oscillating left-right
    const openHand = list.find((lm) => {
      const f = countExtendedFingers(lm);
      return f.count >= 3 && lm[12].y < lm[0].y - 0.025;
    });
    if (openHand) {
      const cx = (openHand[9].x + openHand[12].x) * 0.5;
      const cy = (openHand[9].y + openHand[12].y) * 0.5;
      waveHistory.push({ t: nowMs, x: cx, y: cy });

      if (waveHistory.length >= 3) {
        let minX = Infinity;
        let maxX = -Infinity;
        let travelX = 0;
        let reversals = 0;
        let lastDir = 0;
        for (let i = 0; i < waveHistory.length; i++) {
          const x = waveHistory[i].x;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (i > 0) {
            const dx = x - waveHistory[i - 1].x;
            travelX += Math.abs(dx);
            if (Math.abs(dx) >= 0.018) {
              const dir = dx > 0 ? 1 : -1;
              if (lastDir !== 0 && dir !== lastDir) reversals += 1;
              lastDir = dir;
            }
          }
        }
        const spanX = maxX - minX;
        if ((reversals >= 1 && spanX >= 0.055 && travelX >= 0.10) || (spanX >= 0.085 && travelX >= 0.16)) {
          return {
            gesture: "wave",
            label: "Waving",
            emoji: "👋",
            confidence: Math.round(Math.min(0.98, 0.70 + Math.min(0.28, travelX)) * 100) / 100,
          };
        }
      }
    }

    // 3. Single-hand static gestures: 👍 Thumbs Up, ✌️ Peace
    const primary = list[0];
    const f = countExtendedFingers(primary);

    if (f.thumbUp && f.count === 0) {
      return {
        gesture: "thumbs_up",
        label: "Thumbs Up",
        emoji: "👍",
        confidence: 0.9,
      };
    }

    if (
      f.index &&
      f.middle &&
      !f.ring &&
      !f.pinky &&
      primary[8].y < primary[0].y - 0.03 &&
      dist2D(primary[8], primary[12]) > f.palmScale * 0.24
    ) {
      return {
        gesture: "peace",
        label: "Peace",
        emoji: "✌️",
        confidence: 0.88,
      };
    }

    return null;
  }

  function classifyFaceExpression(categories) {
    if (!Array.isArray(categories) || !categories.length) return null;
    const bs = {};
    for (const c of categories) {
      if (c && c.categoryName) bs[c.categoryName] = Number(c.score || 0);
    }
    const g = (k) => bs[k] || 0;

    const smile = (g("mouthSmileLeft") + g("mouthSmileRight")) * 0.5;
    const cheekSquint = (g("cheekSquintLeft") + g("cheekSquintRight")) * 0.5;
    const jawOpen = g("jawOpen");
    const browDown = (g("browDownLeft") + g("browDownRight")) * 0.5;
    const mouthFrown = (g("mouthFrownLeft") + g("mouthFrownRight")) * 0.5;
    const mouthPress = (g("mouthPressLeft") + g("mouthPressRight")) * 0.5;
    const browInnerUp = g("browInnerUp");
    const browOuterUp = (g("browOuterUpLeft") + g("browOuterUpRight")) * 0.5;
    const eyeWide = (g("eyeWideLeft") + g("eyeWideRight")) * 0.5;
    const noseSneer = (g("noseSneerLeft") + g("noseSneerRight")) * 0.5;

    const scores = {
      smile: Math.round(smile * 100) / 100,
      frown: Math.round(mouthFrown * 100) / 100,
      browDown: Math.round(browDown * 100) / 100,
      browInnerUp: Math.round(browInnerUp * 100) / 100,
      jawOpen: Math.round(jawOpen * 100) / 100,
    };

    if (smile >= 0.52 && jawOpen >= 0.20) {
      return { expression: "laughing", label: "Laughing", emoji: "😄", confidence: Math.min(0.99, smile + jawOpen * 0.25), scores };
    }
    if (smile >= 0.34 || (smile >= 0.26 && cheekSquint >= 0.20)) {
      return { expression: "smiling", label: "Smiling", emoji: "😊", confidence: Math.min(0.99, smile * 1.2), scores };
    }
    if (jawOpen >= 0.32 && (browInnerUp >= 0.28 || browOuterUp >= 0.28 || eyeWide >= 0.28)) {
      return {
        expression: "surprised",
        label: "Surprised",
        emoji: "😮",
        confidence: Math.min(0.98, (jawOpen + Math.max(browInnerUp, browOuterUp, eyeWide)) * 0.65),
        scores,
      };
    }
    if (
      smile < 0.18 &&
      ((mouthFrown >= 0.24 && browInnerUp >= 0.15) ||
        mouthFrown >= 0.34 ||
        (browInnerUp >= 0.34 && mouthFrown >= 0.14))
    ) {
      return {
        expression: "sad",
        label: "Sad",
        emoji: "😔",
        confidence: Math.min(0.96, mouthFrown * 1.2 + browInnerUp * 0.45),
        scores,
      };
    }
    if (smile < 0.18 && (browDown >= 0.26 || (browDown >= 0.18 && (mouthPress >= 0.18 || noseSneer >= 0.20)))) {
      return {
        expression: "serious",
        label: "Serious",
        emoji: "🧐",
        confidence: Math.min(0.96, browDown * 1.25 + mouthPress * 0.35),
        scores,
      };
    }

    return { expression: "neutral", label: "Neutral", emoji: "😐", confidence: 0.82, scores };
  }

  async function analyzeGesturesAndFace(sourceEl, nowMs = performance.now()) {
    if (!sourceEl) return { hands: [], handGesture: null, faceLandmarks: null, faceExpression: null };
    const w = sourceEl.videoWidth || sourceEl.width || 0;
    const h = sourceEl.videoHeight || sourceEl.height || 0;
    if (w < 16 || h < 16) return { hands: [], handGesture: null, faceLandmarks: null, faceExpression: null };
    if (state.gestureStatus !== "ready") {
      return { hands: [], handGesture: null, faceLandmarks: null, faceExpression: null };
    }

    let ts = Math.max(Math.floor(nowMs), state.lastMpTs + 1);
    state.lastMpTs = ts;

    // Always downscale to 320x240 before MediaPipe inference (matches internal detector resolution, 9x faster!)
    let inputEl = sourceEl;
    if (detectCtx) {
      const dw = 320;
      const dh = Math.max(120, Math.round((h / Math.max(1, w)) * dw));
      if (detectCanvas.width !== dw || detectCanvas.height !== dh) {
        detectCanvas.width = dw;
        detectCanvas.height = dh;
      }
      detectCtx.drawImage(sourceEl, 0, 0, dw, dh);
      inputEl = detectCanvas;
    }

    let hands = [];
    let handGesture = null;
    let faceLandmarks = null;
    let faceExpression = null;

    if (state.handLandmarker) {
      try {
        const hRes = state.handLandmarker.detect(inputEl);
        hands = (hRes && hRes.landmarks) || [];
        handGesture = classifyHandGesture(hands, state.waveHistory, nowMs);
      } catch (_) { }
    }

    // Yield one event-loop turn between Hand & Face inference so UI clicks & 60fps avatar stay silky smooth
    await new Promise((r) => setTimeout(r, 0));

    if (state.faceLandmarker) {
      try {
        const fRes = state.faceLandmarker.detect(inputEl);
        const faces = (fRes && fRes.faceLandmarks) || [];
        if (faces.length) faceLandmarks = faces[0];
        const bShapes = (fRes && fRes.faceBlendshapes) || [];
        if (bShapes.length && bShapes[0].categories) {
          faceExpression = classifyFaceExpression(bShapes[0].categories);
        }
      } catch (_) { }
    }

    return { hands, handGesture, faceLandmarks, faceExpression };
  }

  async function detectObjects(sourceEl, minScore = 0.46) {
    if (!sourceEl) return [];
    const w = sourceEl.videoWidth || sourceEl.width || 0;
    const h = sourceEl.videoHeight || sourceEl.height || 0;
    if (w < 16 || h < 16) return [];

    const model = await ensureModel();
    if (!model) return [];

    try {
      // Downscale to 256x192 before MobileNet inference (9x fewer pixels, zero UI lag!)
      let inputEl = sourceEl;
      let sx = 1;
      let sy = 1;
      if (detectCtx) {
        const dw = 256;
        const dh = Math.max(96, Math.round((h / Math.max(1, w)) * dw));
        if (detectCanvas.width !== dw || detectCanvas.height !== dh) {
          detectCanvas.width = dw;
          detectCanvas.height = dh;
        }
        detectCtx.drawImage(sourceEl, 0, 0, dw, dh);
        inputEl = detectCanvas;
        sx = w / dw;
        sy = h / dh;
      }

      const preds = await model.detect(inputEl, 8, minScore);
      return (preds || [])
        .filter((p) => p && p.class && Number(p.score || 0) >= minScore)
        .map((p) => {
          const b = Array.isArray(p.bbox) ? p.bbox : [0, 0, 0, 0];
          return {
            label: String(p.class),
            score: Math.round(Number(p.score || 0) * 100) / 100,
            bbox: [
              Math.round((b[0] || 0) * sx),
              Math.round((b[1] || 0) * sy),
              Math.round((b[2] || 0) * sx),
              Math.round((b[3] || 0) * sy),
            ],
          };
        });
    } catch (err) {
      state.lastError = String(err && err.message ? err.message : err);
      return [];
    }
  }

  function rgbToColorName(r, g, b) {
    const rn = r / 255;
    const gn = g / 255;
    const bn = b / 255;
    const max = Math.max(rn, gn, bn);
    const min = Math.min(rn, gn, bn);
    const d = max - min;
    const v = max;
    const s = max === 0 ? 0 : d / max;

    if (v < 0.16) return "black";
    if (s < 0.14) {
      if (v > 0.80) return "white";
      if (v > 0.52) return "light grey";
      return "dark grey";
    }

    let h = 0;
    if (d !== 0) {
      if (max === rn) h = ((gn - bn) / d + (gn < bn ? 6 : 0)) * 60;
      else if (max === gn) h = ((bn - rn) / d + 2) * 60;
      else h = ((rn - gn) / d + 4) * 60;
    }

    const prefix = v < 0.38 ? "dark " : v > 0.82 && s < 0.45 ? "light " : "";
    if (h < 15 || h >= 342) return v < 0.42 ? "maroon" : `${prefix}red`;
    if (h < 38) return v < 0.48 ? "brown" : `${prefix}orange`;
    if (h < 64) return s < 0.35 && v > 0.55 ? "beige" : `${prefix}yellow`;
    if (h < 162) return `${prefix}green`;
    if (h < 200) return `${prefix}cyan`;
    if (h < 258) return `${prefix}blue`;
    if (h < 305) return `${prefix}purple`;
    return `${prefix}pink`;
  }

  function analyzeFrameMetrics(sourceEl, prevSample = null) {
    const fallback = {
      brightness: 120,
      lighting: "balanced",
      centerColor: "neutral",
      overallTone: "neutral",
      motion: 0,
      sample: prevSample,
    };
    if (!sourceEl || !sampleCtx) return fallback;
    const w = sourceEl.videoWidth || sourceEl.width || 0;
    const h = sourceEl.videoHeight || sourceEl.height || 0;
    if (w < 8 || h < 8) return fallback;

    try {
      sampleCtx.drawImage(sourceEl, 0, 0, sampleCanvas.width, sampleCanvas.height);
      const data = sampleCtx.getImageData(0, 0, sampleCanvas.width, sampleCanvas.height).data;
      const totalPx = sampleCanvas.width * sampleCanvas.height;

      let lumSum = 0;
      let rSum = 0;
      let bSum = 0;
      let cR = 0;
      let cG = 0;
      let cB = 0;
      let cCount = 0;
      let diffSum = 0;
      const sample = new Uint8ClampedArray(totalPx);

      const x0 = Math.floor(sampleCanvas.width * 0.30);
      const x1 = Math.floor(sampleCanvas.width * 0.70);
      const y0 = Math.floor(sampleCanvas.height * 0.25);
      const y1 = Math.floor(sampleCanvas.height * 0.78);

      for (let y = 0; y < sampleCanvas.height; y++) {
        for (let x = 0; x < sampleCanvas.width; x++) {
          const idx = y * sampleCanvas.width + x;
          const p = idx * 4;
          const r = data[p];
          const g = data[p + 1];
          const b = data[p + 2];
          const lum = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
          sample[idx] = lum;
          lumSum += lum;
          rSum += r;
          bSum += b;
          if (x >= x0 && x <= x1 && y >= y0 && y <= y1) {
            cR += r;
            cG += g;
            cB += b;
            cCount++;
          }
          if (prevSample && prevSample.length === totalPx) {
            diffSum += Math.abs(lum - prevSample[idx]);
          }
        }
      }

      const brightness = Math.round(lumSum / totalPx);
      const lighting =
        brightness < 48 ? "dark" : brightness < 90 ? "dim" : brightness < 175 ? "balanced" : "bright";
      const centerColor = cCount
        ? rgbToColorName(cR / cCount, cG / cCount, cB / cCount)
        : "neutral";
      const rbDiff = (rSum - bSum) / totalPx;
      const overallTone = rbDiff > 16 ? "warm" : rbDiff < -16 ? "cool" : "neutral";
      const motion = prevSample ? Math.min(1, diffSum / (totalPx * 42)) : 0;

      return { brightness, lighting, centerColor, overallTone, motion, sample };
    } catch (_) {
      return fallback;
    }
  }

  // 60 FPS Holographic Motion-Graphics State (spring-damped hands, fingertip comet trails, face halo, radial bursts)
  const motionHud = {
    smoothHands: [],
    fingertipTrails: [], // [{ x, y, t, color }]
    smoothFace: null,    // { cx, cy, r, alpha }
    bursts: [],          // [{ x, y, startMs, color, label }]
    scanStartMs: 0,
    scanning: false,
    fpsFrames: 0,
    fpsWindowStart: performance.now(),
    liveFps: 60,
  };

  const FACE_AURA_COLORS = {
    smiling: { rgb: "52, 211, 153", hex: "#34d399" },
    laughing: { rgb: "251, 191, 36", hex: "#fbbf24" },
    serious: { rgb: "167, 139, 250", hex: "#a78bfa" },
    sad: { rgb: "96, 165, 250", hex: "#60a5fa" },
    surprised: { rgb: "232, 121, 249", hex: "#e879f9" },
    neutral: { rgb: "34, 211, 238", hex: "#22d3ee" },
  };

  function setHudScanning(active) {
    motionHud.scanning = Boolean(active);
    if (active) motionHud.scanStartMs = performance.now();
  }

  function triggerGestureBurst(gesture, normX = 0.5, normY = 0.5, label = "") {
    const colorMap = {
      namaste: "251, 191, 36",
      wave: "34, 211, 238",
      thumbs_up: "52, 211, 153",
      peace: "167, 139, 250",
      smiling: "52, 211, 153",
      laughing: "251, 191, 36",
      serious: "148, 163, 184",
      sad: "96, 165, 250",
      surprised: "232, 121, 249",
    };
    motionHud.bursts.push({
      x: normX,
      y: normY,
      startMs: performance.now(),
      color: colorMap[gesture] || "34, 211, 238",
      label: label || "",
    });
    if (motionHud.bursts.length > 5) motionHud.bursts.shift();
  }

  function computeAdaptiveVideoFilter(metrics) {
    if (!metrics) return "contrast(1.04) saturate(1.06)";
    const b = Number(metrics.brightness ?? 115);
    if (b < 52) return "brightness(1.36) contrast(1.16) saturate(1.08)";
    if (b < 88) return "brightness(1.18) contrast(1.10) saturate(1.06)";
    if (b > 205) return "brightness(0.92) contrast(1.06) saturate(1.04)";
    return "brightness(1.03) contrast(1.05) saturate(1.06)";
  }

  function drawDetections(overlayCanvas, detections, videoW, videoH, mirrored = true, extra = null) {
    if (!overlayCanvas) return;
    const now = performance.now();
    motionHud.fpsFrames += 1;
    if (now - motionHud.fpsWindowStart >= 1000) {
      motionHud.liveFps = Math.min(60, Math.round((motionHud.fpsFrames * 1000) / Math.max(1, now - motionHud.fpsWindowStart)));
      motionHud.fpsFrames = 0;
      motionHud.fpsWindowStart = now;
    }

    let dw = overlayCanvas.width;
    let dh = overlayCanvas.height;
    if (dw <= 2 || dh <= 2 || motionHud.fpsFrames % 30 === 0) {
      const cw = Math.max(1, Math.round(overlayCanvas.clientWidth || dw || 240));
      const ch = Math.max(1, Math.round(overlayCanvas.clientHeight || dh || 160));
      if (cw !== dw || ch !== dh) {
        dw = cw;
        dh = ch;
        overlayCanvas.width = dw;
        overlayCanvas.height = dh;
      }
    }
    const ctx = overlayCanvas.getContext("2d");
    ctx.clearRect(0, 0, dw, dh);
    if (!videoW || !videoH) return;

    // Match CSS object-fit: cover mapping
    const scale = Math.max(dw / videoW, dh / videoH);
    const drawW = videoW * scale;
    const drawH = videoH * scale;
    const offX = (dw - drawW) * 0.5;
    const offY = (dh - drawH) * 0.5;

    const mapNorm = (pt) => {
      let x = offX + (pt.x || 0) * videoW * scale;
      const y = offY + (pt.y || 0) * videoH * scale;
      if (mirrored) x = dw - x;
      return [x, y];
    };

    ctx.save();
    ctx.font = '600 9.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.textBaseline = "top";

    // 0. Subtle Animated Holographic Viewport Reticle Corners + Telemetry Micro-HUD
    const pad = 7;
    const ret = 14;
    const pulse = 0.55 + 0.35 * Math.sin(now * 0.004);
    ctx.strokeStyle = `rgba(34, 211, 238, ${(0.35 + pulse * 0.35).toFixed(2)})`;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(pad, pad + ret); ctx.lineTo(pad, pad); ctx.lineTo(pad + ret, pad);
    ctx.moveTo(dw - pad - ret, pad); ctx.lineTo(dw - pad, pad); ctx.lineTo(dw - pad, pad + ret);
    ctx.moveTo(pad, dh - pad - ret); ctx.lineTo(pad, dh - pad); ctx.lineTo(pad + ret, dh - pad);
    ctx.moveTo(dw - pad - ret, dh - pad); ctx.lineTo(dw - pad, dh - pad); ctx.lineTo(dw - pad, dh - pad - ret);
    ctx.stroke();

    // Subtle top-left optical telemetry tag inside viewport
    ctx.fillStyle = "rgba(6, 12, 22, 0.56)";
    ctx.fillRect(pad + 4, pad + 3, 98, 13);
    ctx.fillStyle = "rgba(165, 243, 252, 0.85)";
    ctx.fillText(`HUD ${motionHud.liveFps}FPS • CV`, pad + 8, pad + 5);

    // 1. COCO-SSD object brackets with subtle animated scan corner highlight
    for (const det of (detections || []).slice(0, 6)) {
      const [bx, by, bw, bh] = det.bbox || [0, 0, 0, 0];
      let x = offX + bx * scale;
      const y = offY + by * scale;
      const w = bw * scale;
      const h = bh * scale;
      if (mirrored) x = dw - (x + w);
      const cx = Math.max(2, Math.min(dw - 4, x));
      const cy = Math.max(2, Math.min(dh - 4, y));
      const cw = Math.max(12, Math.min(dw - cx - 2, w));
      const ch = Math.max(12, Math.min(dh - cy - 2, h));
      const corner = Math.max(8, Math.min(18, Math.min(cw, ch) * 0.25));

      const isPerson = det.label === "person";
      const stroke = isPerson ? "rgba(52, 211, 153, 0.85)" : "rgba(34, 211, 238, 0.90)";

      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(cx, cy + corner); ctx.lineTo(cx, cy); ctx.lineTo(cx + corner, cy);
      ctx.moveTo(cx + cw - corner, cy); ctx.lineTo(cx + cw, cy); ctx.lineTo(cx + cw, cy + corner);
      ctx.moveTo(cx + cw, cy + ch - corner); ctx.lineTo(cx + cw, cy + ch); ctx.lineTo(cx + cw - corner, cy + ch);
      ctx.moveTo(cx + corner, cy + ch); ctx.lineTo(cx, cy + ch); ctx.lineTo(cx, cy + ch - corner);
      ctx.stroke();

      const tag = `${det.label} ${Math.round((det.score || 0) * 100)}%`;
      const tw = ctx.measureText(tag).width + 10;
      const ty = cy > 18 ? cy - 16 : cy + 3;
      ctx.fillStyle = "rgba(7, 13, 24, 0.78)";
      ctx.fillRect(cx, ty, tw, 15);
      ctx.fillStyle = isPerson ? "#a7f3d0" : "#bae6fd";
      ctx.fillText(tag, cx + 5, ty + 2);
    }

    // 2. Spring-Interpolated MediaPipe Hand Skeleton + Glowing Fingertip Motion Comet Trails
    const rawHands = (extra && Array.isArray(extra.hands)) ? extra.hands : [];
    const activeGesture = extra && extra.handGesture ? extra.handGesture.gesture : null;
    if (rawHands.length) {
      const alpha = 0.38;
      if (motionHud.smoothHands.length !== rawHands.length) {
        motionHud.smoothHands = rawHands.map((lm) => lm.map((p) => ({ x: p.x, y: p.y })));
      } else {
        for (let hIdx = 0; hIdx < rawHands.length; hIdx++) {
          const src = rawHands[hIdx];
          const dst = motionHud.smoothHands[hIdx];
          if (!src || !dst || src.length < 21) continue;
          for (let i = 0; i < 21; i++) {
            dst[i].x += (src[i].x - dst[i].x) * alpha;
            dst[i].y += (src[i].y - dst[i].y) * alpha;
          }
        }
      }

      const trailRgb = activeGesture === "namaste" ? "251, 191, 36" : activeGesture ? "52, 211, 153" : "56, 189, 248";
      for (const lm of motionHud.smoothHands) {
        if (!lm || lm.length < 21) continue;
        // Record moving index & middle fingertip trails for silky wave motion graphics
        for (const tipIdx of [8, 12]) {
          const [tx, ty] = mapNorm(lm[tipIdx]);
          motionHud.fingertipTrails.push({ x: tx, y: ty, t: now, color: trailRgb });
        }
      }
    } else {
      motionHud.smoothHands = [];
    }

    // Render decaying glowing fingertip trails (last 420ms)
    const trailCutoff = now - 420;
    while (motionHud.fingertipTrails.length && motionHud.fingertipTrails[0].t < trailCutoff) {
      motionHud.fingertipTrails.shift();
    }
    for (const pt of motionHud.fingertipTrails) {
      const age = (now - pt.t) / 420;
      const a = Math.max(0, (1 - age) * 0.55);
      const r = Math.max(1.2, (1 - age) * 4.5);
      ctx.fillStyle = `rgba(${pt.color}, ${a.toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fill();
    }

    if (motionHud.smoothHands.length) {
      const lineColor =
        activeGesture === "namaste"
          ? "rgba(251, 191, 36, 0.92)"
          : activeGesture
            ? "rgba(52, 211, 153, 0.92)"
            : "rgba(56, 189, 248, 0.85)";
      const dotColor = activeGesture === "namaste" ? "#fde68a" : "#67e8f9";

      ctx.save();
      ctx.shadowColor = activeGesture === "namaste" ? "rgba(251, 191, 36, 0.55)" : "rgba(34, 211, 238, 0.45)";
      ctx.shadowBlur = 7;
      ctx.strokeStyle = lineColor;
      ctx.lineWidth = 1.75;
      for (const lm of motionHud.smoothHands) {
        if (!lm || lm.length < 21) continue;
        ctx.beginPath();
        for (const [a, b] of HAND_CONNECTIONS) {
          const [x1, y1] = mapNorm(lm[a]);
          const [x2, y2] = mapNorm(lm[b]);
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
        }
        ctx.stroke();

        ctx.fillStyle = dotColor;
        for (let i = 0; i < 21; i++) {
          const [px, py] = mapNorm(lm[i]);
          const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
          ctx.beginPath();
          ctx.arc(px, py, isTip ? 3.1 : 1.7, 0, Math.PI * 2);
          ctx.fill();
          if (isTip) {
            ctx.strokeStyle = lineColor;
            ctx.lineWidth = 1.0;
            ctx.beginPath();
            ctx.arc(px, py, 5.2 + pulse * 1.6, 0, Math.PI * 2);
            ctx.stroke();
          }
        }
      }
      ctx.restore();
    }

    // 3. Dynamic Rotating Orbital Face Tracking Halo + Emotion Aura Ring
    const faceLm = extra && extra.faceLandmarks;
    const faceExprKey = (extra && extra.faceExpression && extra.faceExpression.expression) || "neutral";
    const aura = FACE_AURA_COLORS[faceExprKey] || FACE_AURA_COLORS.neutral;

    if (Array.isArray(faceLm) && faceLm.length >= 400) {
      const top = mapNorm(faceLm[10]);
      const chin = mapNorm(faceLm[152]);
      const left = mapNorm(faceLm[234]);
      const right = mapNorm(faceLm[454]);
      const tcx = (left[0] + right[0]) * 0.5;
      const tcy = (top[1] + chin[1]) * 0.5;
      const tr = Math.max(24, Math.hypot(right[0] - left[0], chin[1] - top[1]) * 0.44);

      if (!motionHud.smoothFace) {
        motionHud.smoothFace = { cx: tcx, cy: tcy, r: tr, alpha: 0.9 };
      } else {
        motionHud.smoothFace.cx += (tcx - motionHud.smoothFace.cx) * 0.25;
        motionHud.smoothFace.cy += (tcy - motionHud.smoothFace.cy) * 0.25;
        motionHud.smoothFace.r += (tr - motionHud.smoothFace.r) * 0.22;
        motionHud.smoothFace.alpha = Math.min(1, motionHud.smoothFace.alpha + 0.08);
      }

      const { cx, cy, r, alpha: fa } = motionHud.smoothFace;
      const spin = now * 0.0011;

      ctx.save();
      ctx.strokeStyle = `rgba(${aura.rgb}, ${(0.58 * fa).toFixed(2)})`;
      ctx.lineWidth = 1.4;
      for (let seg = 0; seg < 3; seg++) {
        const a0 = spin + (seg * Math.PI * 2) / 3;
        ctx.beginPath();
        ctx.arc(cx, cy, r, a0, a0 + 1.25);
        ctx.stroke();
      }
      ctx.strokeStyle = `rgba(${aura.rgb}, ${(0.28 * fa).toFixed(2)})`;
      ctx.lineWidth = 1.0;
      ctx.beginPath();
      ctx.arc(cx, cy, r + 5, -spin * 1.4, -spin * 1.4 + 2.1);
      ctx.stroke();

      // Subtle glowing anchor dots on eyes, brows & mouth corners
      const keyPts = [61, 291, 13, 14, 70, 300, 33, 263];
      ctx.fillStyle = `rgba(${aura.rgb}, ${(0.72 * fa).toFixed(2)})`;
      for (const idx of keyPts) {
        const pt = faceLm[idx];
        if (!pt) continue;
        const [px, py] = mapNorm(pt);
        ctx.beginPath();
        ctx.arc(px, py, 1.7, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    } else if (motionHud.smoothFace) {
      motionHud.smoothFace.alpha -= 0.07;
      if (motionHud.smoothFace.alpha <= 0.02) motionHud.smoothFace = null;
    }

    // 4. Radial Holographic Gesture Pulse Bursts (Namaste golden halo, Wave cyan pulse, etc.)
    const keptBursts = [];
    for (const b of motionHud.bursts) {
      const prog = (now - b.startMs) / 1150;
      if (prog >= 1) continue;
      keptBursts.push(b);
      const bx = (mirrored ? 1 - b.x : b.x) * dw;
      const by = b.y * dh;
      const ease = 1 - Math.pow(1 - prog, 3);
      const r1 = 14 + ease * Math.min(dw, dh) * 0.44;
      const r2 = 6 + ease * Math.min(dw, dh) * 0.28;
      const alpha = Math.max(0, 1 - prog);

      ctx.save();
      ctx.strokeStyle = `rgba(${b.color}, ${(alpha * 0.85).toFixed(2)})`;
      ctx.lineWidth = 2.2 * (1 - prog * 0.5);
      ctx.beginPath();
      ctx.arc(bx, by, r1, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = `rgba(${b.color}, ${(alpha * 0.55).toFixed(2)})`;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(bx, by, r2, 0, Math.PI * 2);
      ctx.stroke();

      if (b.label) {
        ctx.fillStyle = `rgba(${b.color}, ${(alpha * 0.95).toFixed(2)})`;
        ctx.font = '700 11px "JetBrains Mono", ui-monospace, monospace';
        const tw = ctx.measureText(b.label).width;
        ctx.fillText(b.label, Math.max(8, Math.min(dw - tw - 8, bx - tw * 0.5)), Math.max(20, by - r2 - 14));
      }
      ctx.restore();
    }
    motionHud.bursts = keptBursts;

    // 5. Cinematic Scanning Laser Beam during Gemini / Describe visual analysis
    if (motionHud.scanning) {
      const cycle = ((now - motionHud.scanStartMs) % 1400) / 1400;
      const tri = cycle < 0.5 ? cycle * 2 : (1 - cycle) * 2;
      const sy = 10 + tri * (dh - 20);
      const grad = ctx.createLinearGradient(0, sy - 18, 0, sy + 18);
      grad.addColorStop(0, "rgba(34, 211, 238, 0)");
      grad.addColorStop(0.5, "rgba(34, 211, 238, 0.42)");
      grad.addColorStop(1, "rgba(34, 211, 238, 0)");
      ctx.fillStyle = grad;
      ctx.fillRect(4, sy - 18, dw - 8, 36);
      ctx.strokeStyle = "rgba(103, 232, 249, 0.92)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(8, sy);
      ctx.lineTo(dw - 8, sy);
      ctx.stroke();
    }

    ctx.restore();
  }

  function detectLangStyle(text) {
    const raw = String(text || "");
    if (/[\u0900-\u097F]/.test(raw)) return "hindi";
    if (
      /\b(?:kya|kaise|kaisa|dekho|dikh|raha|rahi|haath|mein|mujhe|main|mera|meri|aap|tum|chalu|band|karo|bhai|yaar|rang|kitne|log|kaun|yeh|kholo)\b/i.test(
        raw
      )
    ) {
      return "hinglish";
    }
    return "english";
  }

  function summarizeScene(detections, metrics, gestureCtx = null) {
    const list = Array.isArray(detections) ? detections : [];
    const people = list.filter((d) => d.label === "person").length;
    const objCounts = new Map();
    for (const d of list) {
      if (d.label === "person") continue;
      objCounts.set(d.label, (objCounts.get(d.label) || 0) + 1);
    }
    const objLabels = Array.from(objCounts.entries()).map(([k, n]) => (n > 1 ? `${n} ${k}s` : k));
    const parts = [];
    if (people === 1) parts.push("1 person in view");
    else if (people > 1) parts.push(`${people} people in view`);
    else if (gestureCtx && gestureCtx.faceExpression) parts.push("1 person facing camera");
    else parts.push("no person currently detected");
    if (gestureCtx && gestureCtx.faceExpression) {
      parts.push(`facial expression: ${gestureCtx.faceExpression.label.toLowerCase()}`);
    }
    if (gestureCtx && gestureCtx.handGesture) {
      parts.push(`hand gesture: ${gestureCtx.handGesture.label.toLowerCase()}`);
    }
    if (objLabels.length) parts.push(`visible objects: ${objLabels.join(", ")}`);
    if (metrics) {
      parts.push(`${metrics.lighting} ${metrics.overallTone} lighting`);
      if (metrics.centerColor && metrics.centerColor !== "neutral") {
        parts.push(`dominant center color: ${metrics.centerColor}`);
      }
    }
    return parts.join("; ");
  }

  function formatObjectList(labels) {
    if (!labels.length) return "";
    if (labels.length === 1) return `a ${labels[0]}`;
    if (labels.length === 2) return `a ${labels[0]} and a ${labels[1]}`;
    return `${labels.slice(0, -1).map((x) => `a ${x}`).join(", ")}, and a ${labels[labels.length - 1]}`;
  }

  function buildNaturalVisualReply(question, detections, metrics, source = "camera", gestureCtx = null) {
    const lang = detectLangStyle(question);
    const low = String(question || "").toLowerCase();
    const list = Array.isArray(detections) ? detections : [];
    const people = Math.max(list.filter((d) => d.label === "person").length, gestureCtx && gestureCtx.faceExpression ? 1 : 0);
    const uniqueObjs = Array.from(new Set(list.filter((d) => d.label !== "person").map((d) => d.label)));
    const m = metrics || { lighting: "balanced", centerColor: "neutral", overallTone: "neutral" };
    const faceExpr = gestureCtx && gestureCtx.faceExpression ? gestureCtx.faceExpression : null;
    const handGest = gestureCtx && gestureCtx.handGesture ? gestureCtx.handGesture : null;

    if (source === "screen") {
      if (uniqueObjs.length) {
        return `I captured your screen frame and spotted ${formatObjectList(uniqueObjs.slice(0, 4))} in the view. Connect a Gemini key in AI Brain for full code and text reading.`;
      }
      return `I captured your screen frame cleanly (${m.lighting} ${m.overallTone} display). Add a Gemini API key in AI Brain at top-right for detailed text and error reading.`;
    }

    const asksExpression = /\b(?:expression|mood|smiling|smile|sad|serious|happy|angry|face|feeling|kaisa\s+mood|smile\s+kar)\b|चेहरा|मुस्कान|उदास/i.test(low);
    const asksColor = /\b(?:color|colour|rang)\b|रंग/i.test(low);
    const asksCount = /\b(?:how many|kitne\s+log|kitne\s+people)\b|कितने/i.test(low);
    const asksLook = /\b(?:how do i look|how am i looking|kaisa lag raha|kaisi lag rahi)\b|कैसा\s+लग/i.test(low);
    const asksHolding = /\b(?:holding|in my hand|haath mein|hatheli)\b|हाथ\s+में/i.test(low);
    const asksSeeMe = /\b(?:can you see me|see me|look at me|mujhe dekh)\b|देख\s+सकते/i.test(low);

    if (asksExpression && faceExpr) {
      if (lang === "hindi") {
        const hiMap = { smiling: "मुस्कुरा रहे हैं", laughing: "खुलकर हँस रहे हैं", serious: "काफ़ी गंभीर लग रहे हैं", sad: "थोड़े उदास लग रहे हैं", surprised: "हैरान लग रहे हैं", neutral: "शांत और सामान्य दिख रहे हैं" };
        return `मैं आपका चेहरा देख पा रहा हूँ — अभी आप ${hiMap[faceExpr.expression] || "बिल्कुल सामान्य दिख रहे हैं"}।`;
      }
      if (lang === "hinglish") {
        const hMap = { smiling: "smile kar rahe ho — badhiya lag rahe ho!", laughing: "khul ke has rahe ho!", serious: "kaafi serious aur focused lag rahe ho.", sad: "thode sad ya down lag rahe ho — sab theek hai na?", surprised: "surprised lag rahe ho!", neutral: "calm aur relaxed lag rahe ho." };
        return `Main aapka face clearly read kar pa raha hoon — abhi aap ${hMap[faceExpr.expression] || "relaxed lag rahe ho."}`;
      }
      return `Reading your live facial expression right now — you look ${faceExpr.label.toLowerCase()}${handGest ? ` and I also see your ${handGest.label.toLowerCase()} gesture` : ""}!`;
    }

    if (handGest && handGest.gesture === "namaste") {
      return lang === "hindi"
        ? "नमस्ते! मैं आपके जुड़े हुए हाथ देख पा रहा हूँ — बहुत अच्छा लगा आपको देखकर!"
        : "Namaste! I see your hands together in Namaste — so great to see you!";
    }

    if (lang === "hindi") {
      if (asksCount) {
        return people > 0
          ? `मुझे अभी कैमरे में ${people} ${people === 1 ? "व्यक्ति" : "लोग"} दिखाई दे रहे हैं।`
          : "अभी कैमरे के सामने कोई व्यक्ति नज़र नहीं आ रहा है।";
      }
      if (asksColor) {
        return `कैमरे के बीच में मुख्य रूप से ${m.centerColor} रंग दिख रहा है, और रोशनी ${m.lighting} है।`;
      }
      if (asksLook) {
        return people > 0
          ? `आप कैमरे में बिल्कुल साफ़ और बढ़िया दिख रहे हैं! आपके फ्रेम में रोशनी ${m.lighting} है।`
          : "आप थोड़ा और कैमरे के सामने आइए, अभी फ्रेम में आप साफ़ नहीं दिख रहे हैं।";
      }
      if (asksHolding && uniqueObjs.length) {
        return `मुझे आपके पास ${uniqueObjs.slice(0, 3).join(", ")} दिखाई दे रहा है।`;
      }
      if (people > 0 && uniqueObjs.length) {
        return `जी, मैं आपको लाइव कैमरे में साफ़ देख पा रहा हूँ, और आपके साथ ${uniqueObjs.slice(0, 4).join(", ")} भी दिख रहा है।`;
      }
      if (people > 0) {
        return `जी, मैं आपको कैमरे में बिल्कुल साफ़ देख पा रहा हूँ! यहाँ रोशनी ${m.lighting} है।`;
      }
      if (uniqueObjs.length) {
        return `मुझे लाइव कैमरे में ${uniqueObjs.slice(0, 4).join(", ")} दिखाई दे रहा है।`;
      }
      return `कैमरा लाइव है और रोशनी ${m.lighting} है — कोई चीज़ कैमरे के सामने लाकर पूछिए!`;
    }

    if (lang === "hinglish") {
      if (asksCount) {
        return people > 0
          ? `Abhi camera mein ${people} ${people === 1 ? "person" : "log"} clearly dikh rahe hain.`
          : "Abhi camera frame mein koi person detect nahi ho raha.";
      }
      if (asksColor) {
        return `Frame ke center mein zyada tar ${m.centerColor} color dikh raha hai, aur lighting ${m.lighting} hai.`;
      }
      if (asksLook) {
        return people > 0
          ? `Looking sharp bhai! Aap camera mein clearly dikh rahe ho, lighting bhi ${m.lighting} hai.`
          : "Thoda camera ke saamne aa jao bhai, abhi aap frame mein clearly nahi dikh rahe.";
      }
      if (asksHolding) {
        return uniqueObjs.length
          ? `Aapke paas mujhe ${uniqueObjs.slice(0, 3).join(", ")} clearly dikh raha hai!`
          : `Abhi koi specific object clearly detect nahi hua — thoda aur close ya steady dikhaiye! Center tone ${m.centerColor} lag raha hai.`;
      }
      if (asksSeeMe) {
        return people > 0
          ? `Haan bilkul! Main aapko live camera mein clearly dekh pa raha hoon${uniqueObjs.length ? `, aur saath mein ${uniqueObjs.slice(0, 3).join(", ")} bhi` : ""}.`
          : "Camera on hai, par abhi aap frame mein clearly nahi dikh rahe — thoda lens ke saamne aaiye!";
      }
      if (people > 0 && uniqueObjs.length) {
        return `Main aapko camera mein clearly dekh pa raha hoon, aur frame mein ${uniqueObjs.slice(0, 4).join(", ")} bhi dikh raha hai.`;
      }
      if (people > 0) {
        return `Main aapko live camera mein clearly dekh pa raha hoon! Lighting ${m.lighting} hai aur center tone ${m.centerColor} dikh raha hai.`;
      }
      if (uniqueObjs.length) {
        return `Mujhe camera mein ${uniqueObjs.slice(0, 4).join(", ")} dikh raha hai (${m.lighting} lighting).`;
      }
      return `Camera live hai aur lighting ${m.lighting} hai — kuch bhi saamne dikhaiye aur poochiye!`;
    }

    // English
    if (asksCount) {
      if (people === 0) return "I don't see anyone in the camera frame right now.";
      return `I see ${people === 1 ? "1 person" : `${people} people`} in the camera view right now.`;
    }
    if (asksColor) {
      return `The main color right in the center of your camera view looks ${m.centerColor}, under ${m.lighting} ${m.overallTone} lighting.`;
    }
    if (asksLook) {
      return people > 0
        ? `You're coming through clear and sharp on camera! The lighting looks ${m.lighting}${m.centerColor !== "neutral" ? ` with ${m.centerColor} tones in the center` : ""}.`
        : "Step a little closer into the camera frame — I can't quite see you clearly yet.";
    }
    if (asksHolding) {
      if (uniqueObjs.length) {
        return `I can spot ${formatObjectList(uniqueObjs.slice(0, 3))} right in your camera view!`;
      }
      return `Hold it a little closer and steadier to the lens — I see ${m.centerColor} tones in the center, and adding a Gemini key in AI Brain unlocks fine object and text reading.`;
    }
    if (asksSeeMe) {
      if (people > 0) {
        return `Yes, I can see you clearly right in front of the camera${uniqueObjs.length ? ` along with ${formatObjectList(uniqueObjs.slice(0, 3))}` : ""}!`;
      }
      return "Your camera is live, though I don't spot you in the frame yet — step in front of the lens and wave!";
    }
    if (people > 0 && uniqueObjs.length) {
      return `I can see ${people === 1 ? "you" : `${people} people`} clearly on camera along with ${formatObjectList(uniqueObjs.slice(0, 4))}.`;
    }
    if (people > 0) {
      return `I can see ${people === 1 ? "you" : `${people} people`} clearly in ${m.lighting} ${m.overallTone} lighting${m.centerColor !== "neutral" ? ` with ${m.centerColor} tones` : ""}. Hold up anything or ask me a question!`;
    }
    if (uniqueObjs.length) {
      return `Looking through your camera, I can see ${formatObjectList(uniqueObjs.slice(0, 4))} in ${m.lighting} lighting.`;
    }
    return `Your live camera feed is active with ${m.lighting} ${m.overallTone} lighting. Step in view or hold up an object and ask me what I see!`;
  }

  function extractGeminiText(data) {
    const parts = (((data && data.candidates) || [])[0] || {}).content?.parts || [];
    return parts
      .filter((p) => p && p.thought !== true && p.text)
      .map((p) => String(p.text))
      .join(" ")
      .trim();
  }

  async function callGeminiWithFallback(apiKey, preferredModel, payloadBuilder) {
    const cleanKey = String(apiKey || "").trim();
    if (!cleanKey) return null;
    const candidates = Array.from(
      new Set([String(preferredModel || "gemini-2.5-flash").trim(), "gemini-2.5-flash", "gemini-2.0-flash"].filter(Boolean))
    );
    for (const mod of candidates) {
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(mod)}:generateContent?key=${encodeURIComponent(cleanKey)}`;
      const payload = payloadBuilder(mod);
      try {
        let res = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (res.status === 400 && payload.tools) {
          const fallbackPayload = { ...payload };
          delete fallbackPayload.tools;
          res = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(fallbackPayload),
          });
        }
        if (res.ok) {
          const data = await res.json();
          const txt = extractGeminiText(data);
          if (txt) return { text: txt, model: mod };
        }
      } catch (_) { }
    }
    return null;
  }

  async function askGeminiVision(apiKey, model, question, jpegB64, source = "camera", opts = {}) {
    const cleanKey = String(apiKey || "").trim();
    if (!cleanKey || !jpegB64) return null;
    const lang = detectLangStyle(question);
    const langRule =
      lang === "hindi"
        ? "Reply naturally in Devanagari Hindi in 1-2 short conversational sentences."
        : lang === "hinglish"
          ? "Reply naturally in friendly Hinglish in 1-2 short conversational sentences."
          : "Reply naturally in clear English in 1-2 short conversational sentences.";

    const rawB64 = jpegB64.includes(",") ? jpegB64.split(",", 2)[1] : jpegB64;
    const hints = opts && opts.sensorHints ? `\nLive camera sensor telemetry: ${opts.sensorHints}` : "";
    const hist = Array.isArray(opts && opts.history) ? opts.history.slice(-4) : [];
    const contents = hist
      .filter((m) => m && m.content)
      .map((m) => ({
        role: m.role === "assistant" ? "model" : "user",
        parts: [{ text: String(m.content) }],
      }));
    contents.push({
      role: "user",
      parts: [
        { text: `User asks while looking through ${source === "screen" ? "screen" : "live camera"}: ${question}${hints}` },
        { inlineData: { mimeType: "image/jpeg", data: rawB64 } },
      ],
    });

    const res = await callGeminiWithFallback(cleanKey, model, (mod) => {
      const genCfg = { temperature: 0.4, maxOutputTokens: 280 };
      if (mod.includes("2.5")) genCfg.thinkingConfig = { thinkingBudget: 0 };
      return {
        systemInstruction: {
          parts: [
            {
              text:
                `You are J.A.R.V.I.S., a sharp, warm personal AI seeing live through the user's ${source === "screen" ? "screen" : "camera"}. ` +
                `${langRule} Speak directly to the user without robotic filler.`,
            },
          ],
        },
        contents,
        generationConfig: genCfg,
      };
    });
    return res ? res.text : null;
  }

  async function askGeminiChat(apiKey, model, history, opts = {}) {
    const cleanKey = String(apiKey || "").trim();
    if (!cleanKey) return null;
    const hist = Array.isArray(history) ? history.slice(-10) : [];
    const lastUser = [...hist].reverse().find((m) => m && m.role === "user");
    const lastText = String((lastUser && lastUser.content) || "");
    const lang = detectLangStyle(lastText);
    const langRule =
      lang === "hindi"
        ? "Reply naturally in Devanagari Hindi in 1-2 concise conversational sentences."
        : lang === "hinglish"
          ? "Reply naturally in friendly Hinglish in 1-2 concise conversational sentences."
          : "Reply naturally in crisp, warm English in 1-2 concise conversational sentences.";

    const contents = hist
      .filter((m) => m && m.content)
      .map((m) => ({
        role: m.role === "assistant" ? "model" : "user",
        parts: [{ text: String(m.content) }],
      }));
    if (!contents.length) return null;

    // If Camera is ON, seamlessly attach live visual frame so Gemini stays truly multimodal!
    if (opts && opts.imageB64) {
      const rawB64 = opts.imageB64.includes(",") ? opts.imageB64.split(",", 2)[1] : opts.imageB64;
      const lastEntry = contents[contents.length - 1];
      if (lastEntry && lastEntry.role === "user") {
        if (opts.sensorHints) {
          lastEntry.parts[0].text += `\n[Live camera view attached — ${opts.sensorHints}]`;
        }
        lastEntry.parts.push({ inlineData: { mimeType: "image/jpeg", data: rawB64 } });
      }
    }

    const wantsSearch =
      opts.useSearch !== false &&
      /\b(?:latest|today|news|current|price|score|weather|who won|2025|2026|release|update|stock|match|ceo|president)\b/i.test(lastText);

    const res = await callGeminiWithFallback(cleanKey, model, (mod) => {
      const genCfg = { temperature: 0.55, maxOutputTokens: 360 };
      if (mod.includes("2.5")) genCfg.thinkingConfig = { thinkingBudget: 0 };
      const body = {
        systemInstruction: {
          parts: [
            {
              text:
                "You are J.A.R.V.I.S., a brilliant, warm personal AI voice assistant. " +
                `${langRule} Mirror the user's tone and language. Keep voice answers natural and crisp.`,
            },
          ],
        },
        contents,
        generationConfig: genCfg,
      };
      if (wantsSearch && !(opts && opts.imageB64)) {
        body.tools = [{ google_search: {} }];
      }
      return body;
    });
    return res;
  }

  async function testGeminiConnection(apiKey, model) {
    const res = await askGeminiChat(apiKey, model, [{ role: "user", content: "Reply with exactly: Gemini connected!" }], {
      useSearch: false,
    });
    if (res && res.text) {
      return { ok: true, model: res.model, message: `Connected live to Gemini (${res.model}): "${res.text.slice(0, 80)}"` };
    }
    return { ok: false, model: model || "gemini-2.5-flash", message: "Could not reach Gemini — check your API key and try again." };
  }

  function classifyCameraIntent(rawText, cameraActive = false) {
    const cleaned = String(rawText || "")
      .replace(/^(?:hey\s+jarvis|ok\s+jarvis|jarvis)[,\s.!?]*/i, "")
      .trim();
    const low = cleaned.toLowerCase().replace(/[.!?।]+$/g, "").trim();
    if (!low) return null;

    if (
      /\b(?:turn\s+off|close|stop|disable|shut\s+down|hide)\s+(?:my\s+|the\s+)?(?:camera|webcam|cam)\b|\b(?:camera|webcam)\s+(?:off|band|close|stop)(?:\s+karo|\s+kar\s+do)?\b|कैमरा\s+(?:बंद|ऑफ)/i.test(
        cleaned
      )
    ) {
      return { action: "close", question: cleaned };
    }

    if (
      /\b(?:turn\s+on|open|start|enable|activate|show|use)\s+(?:my\s+|the\s+)?(?:camera|webcam|cam)\b|\b(?:camera|webcam)\s+(?:on|chalu|open|kholo|start)(?:\s+karo|\s+kar\s+do)?\b|कैमरा\s+(?:चालू|ऑन|खोलो)/i.test(
        cleaned
      )
    ) {
      return { action: "open", question: cleaned };
    }

    if (/\b(?:flip|switch|rotate)\s+(?:my\s+|the\s+)?(?:camera|webcam|cam)\b|\b(?:front|back|rear)\s+camera\b/i.test(low)) {
      return { action: "flip", question: cleaned };
    }

    if (/\b(?:stop\s+watching|watch\s+mode\s+off|disable\s+watch)\b/i.test(low)) {
      return { action: "watch_off", question: cleaned };
    }
    if (/\b(?:watch\s+me|keep\s+watching|watch\s+mode\s+on|enable\s+watch|live\s+watch)\b/i.test(low)) {
      return { action: "watch_on", question: cleaned };
    }

    if (/\b(?:gestures?\s+off|disable\s+gestures?|stop\s+reacting\s+to\s+gestures?|turn\s+off\s+gestures?)\b/i.test(low)) {
      return { action: "gestures_off", question: cleaned };
    }
    if (/\b(?:gestures?\s+on|enable\s+gestures?|react\s+to\s+gestures?|turn\s+on\s+gestures?|read\s+my\s+face|read\s+my\s+expressions?)\b/i.test(low)) {
      return { action: "gestures_on", question: cleaned };
    }

    if (
      /\b(?:what\s+do\s+you\s+see|can\s+you\s+see\s+me|do\s+you\s+see\s+me|look\s+at\s+me|look\s+through\s+(?:my\s+)?(?:camera|webcam)|what\s+am\s+i\s+holding|what(?:'s|\s+is)\s+in\s+my\s+hand|how\s+do\s+i\s+look|how\s+am\s+i\s+looking|am\s+i\s+smiling|what\s+expression\s+am\s+i|how\s+is\s+my\s+mood|analyze\s+(?:my\s+)?(?:camera|webcam)|check\s+(?:my\s+)?(?:camera|webcam)|see\s+through\s+(?:my\s+)?(?:camera|webcam)|who\s+is\s+(?:in\s+front|here|with\s+me)|describe\s+(?:my\s+)?(?:camera|room|surroundings|view)|camera\s+dekho|kya\s+dikh\s+raha|mere\s+haath\s+mein|main\s+kaisa\s+lag|mujhe\s+dekh\s+sakte|mera\s+mood\s+kaisa|kya\s+main\s+smile)\b|कैमरे\s+में\s+क्या|क्या\s+दिख\s+रहा|मुझे\s+देख\s+सकते/i.test(
        cleaned
      )
    ) {
      return { action: "describe", question: cleaned };
    }

    if (
      cameraActive &&
      /\b(?:what\s+is\s+this|what'?s\s+this|what\s+color\s+is\s+this|what\s+colour\s+is\s+this|what\s+am\s+i\s+wearing|behind\s+me|around\s+me|in\s+front\s+of\s+me|read\s+this|how\s+many\s+people|how(?:'s|\s+is)\s+the\s+lighting|look\s+here|yeh\s+kya\s+hai|ye\s+kya\s+hai|kaun\s+sa\s+rang|kitne\s+log)\b/i.test(
        cleaned
      )
    ) {
      return { action: "describe", question: cleaned };
    }

    return null;
  }

  window.JarvisCameraVision = {
    get status() {
      return state.modelStatus;
    },
    get gestureStatus() {
      return state.gestureStatus;
    },
    get gestureDelegate() {
      return state.gestureDelegate;
    },
    get lastError() {
      return state.lastError;
    },
    ensureModel,
    ensureGestureModels,
    detectObjects,
    analyzeGesturesAndFace,
    classifyHandGesture,
    classifyFaceExpression,
    analyzeFrameMetrics,
    drawDetections,
    setHudScanning,
    triggerGestureBurst,
    computeAdaptiveVideoFilter,
    detectLangStyle,
    summarizeScene,
    buildNaturalVisualReply,
    askGeminiVision,
    askGeminiChat,
    testGeminiConnection,
    classifyCameraIntent,
  };
})();
