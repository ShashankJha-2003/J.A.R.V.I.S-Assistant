/* J.A.R.V.I.S. Real-Time Browser Camera & Computer Vision Engine
 * - Runs natively in the browser on BOTH Localhost and GitHub Pages (zero API key required).
 * - Lazy-loads TensorFlow.js + COCO-SSD (80 real-world objects) on first camera activation.
 * - Provides live pixel lighting/color/motion metrics, minimalist HUD bounding-box overlay,
 *   optional direct Gemini Vision (via user's saved key), and multilingual visual Q&A.
 */
(() => {
  const TFJS_URL = "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";
  const COCO_URL = "https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js";

  const state = {
    model: null,
    modelPromise: null,
    modelStatus: "idle", // idle | loading | ready | unavailable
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

  function drawDetections(overlayCanvas, detections, videoW, videoH, mirrored = true) {
    if (!overlayCanvas) return;
    const rect = overlayCanvas.getBoundingClientRect();
    const dw = Math.max(1, Math.round(rect.width || overlayCanvas.width || 240));
    const dh = Math.max(1, Math.round(rect.height || overlayCanvas.height || 160));
    if (overlayCanvas.width !== dw || overlayCanvas.height !== dh) {
      overlayCanvas.width = dw;
      overlayCanvas.height = dh;
    }
    const ctx = overlayCanvas.getContext("2d");
    ctx.clearRect(0, 0, dw, dh);
    if (!detections || !detections.length || !videoW || !videoH) return;

    // Match CSS object-fit: cover mapping
    const scale = Math.max(dw / videoW, dh / videoH);
    const drawW = videoW * scale;
    const drawH = videoH * scale;
    const offX = (dw - drawW) * 0.5;
    const offY = (dh - drawH) * 0.5;

    ctx.save();
    ctx.font = '600 10px "JetBrains Mono", ui-monospace, monospace';
    ctx.textBaseline = "top";

    for (const det of detections.slice(0, 6)) {
      const [bx, by, bw, bh] = det.bbox || [0, 0, 0, 0];
      let x = offX + bx * scale;
      const y = offY + by * scale;
      const w = bw * scale;
      const h = bh * scale;
      if (mirrored) {
        x = dw - (x + w);
      }
      const cx = Math.max(2, Math.min(dw - 4, x));
      const cy = Math.max(2, Math.min(dh - 4, y));
      const cw = Math.max(12, Math.min(dw - cx - 2, w));
      const ch = Math.max(12, Math.min(dh - cy - 2, h));
      const corner = Math.max(8, Math.min(18, Math.min(cw, ch) * 0.25));

      const isPerson = det.label === "person";
      const stroke = isPerson ? "rgba(52, 211, 153, 0.88)" : "rgba(34, 211, 238, 0.92)";

      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      // Top-left bracket
      ctx.moveTo(cx, cy + corner);
      ctx.lineTo(cx, cy);
      ctx.lineTo(cx + corner, cy);
      // Top-right bracket
      ctx.moveTo(cx + cw - corner, cy);
      ctx.lineTo(cx + cw, cy);
      ctx.lineTo(cx + cw, cy + corner);
      // Bottom-right bracket
      ctx.moveTo(cx + cw, cy + ch - corner);
      ctx.lineTo(cx + cw, cy + ch);
      ctx.lineTo(cx + cw - corner, cy + ch);
      // Bottom-left bracket
      ctx.moveTo(cx + corner, cy + ch);
      ctx.lineTo(cx, cy + ch);
      ctx.lineTo(cx, cy + ch - corner);
      ctx.stroke();

      const tag = `${det.label} ${Math.round((det.score || 0) * 100)}%`;
      const tw = ctx.measureText(tag).width + 10;
      const ty = cy > 18 ? cy - 16 : cy + 3;
      ctx.fillStyle = "rgba(7, 13, 24, 0.78)";
      ctx.fillRect(cx, ty, tw, 15);
      ctx.fillStyle = isPerson ? "#a7f3d0" : "#bae6fd";
      ctx.fillText(tag, cx + 5, ty + 2);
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

  function summarizeScene(detections, metrics) {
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
    else parts.push("no person currently detected");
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

  function buildNaturalVisualReply(question, detections, metrics, source = "camera") {
    const lang = detectLangStyle(question);
    const low = String(question || "").toLowerCase();
    const list = Array.isArray(detections) ? detections : [];
    const people = list.filter((d) => d.label === "person").length;
    const uniqueObjs = Array.from(new Set(list.filter((d) => d.label !== "person").map((d) => d.label)));
    const m = metrics || { lighting: "balanced", centerColor: "neutral", overallTone: "neutral" };

    if (source === "screen") {
      if (uniqueObjs.length) {
        return `I captured your screen frame and spotted ${formatObjectList(uniqueObjs.slice(0, 4))} in the view. Connect a Gemini key in AI Brain for full code and text reading.`;
      }
      return `I captured your screen frame cleanly (${m.lighting} ${m.overallTone} display). Add a Gemini API key in AI Brain at top-right for detailed text and error reading.`;
    }

    const asksColor = /\b(?:color|colour|rang)\b|रंग/i.test(low);
    const asksCount = /\b(?:how many|kitne\s+log|kitne\s+people)\b|कितने/i.test(low);
    const asksLook = /\b(?:how do i look|how am i looking|kaisa lag raha|kaisi lag rahi)\b|कैसा\s+लग/i.test(low);
    const asksHolding = /\b(?:holding|in my hand|haath mein|hatheli)\b|हाथ\s+में/i.test(low);
    const asksSeeMe = /\b(?:can you see me|see me|look at me|mujhe dekh)\b|देख\s+सकते/i.test(low);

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

  async function askGeminiVision(apiKey, model, question, jpegB64, source = "camera") {
    const cleanKey = String(apiKey || "").trim();
    if (!cleanKey || !jpegB64) return null;
    const mod = String(model || "gemini-2.5-flash").trim();
    const lang = detectLangStyle(question);
    const langRule =
      lang === "hindi"
        ? "Reply naturally in Devanagari Hindi in 1-2 short conversational sentences."
        : lang === "hinglish"
          ? "Reply naturally in friendly Hinglish in 1-2 short conversational sentences."
          : "Reply naturally in clear English in 1-2 short conversational sentences.";

    const rawB64 = jpegB64.includes(",") ? jpegB64.split(",", 2)[1] : jpegB64;
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(mod)}:generateContent?key=${encodeURIComponent(cleanKey)}`;
    const payload = {
      contents: [
        {
          role: "user",
          parts: [
            {
              text:
                `You are J.A.R.V.I.S., looking live through the user's ${source === "screen" ? "screen" : "camera"}. ` +
                `User asks: ${question}\n${langRule} Speak directly and warmly without robotic filler.`,
            },
            {
              inline_data: {
                mime_type: "image/jpeg",
                data: rawB64,
              },
            },
          ],
        },
      ],
      generationConfig: { temperature: 0.45, maxOutputTokens: 240 },
    };

    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) return null;
    const data = await res.json();
    const parts = (((data.candidates || [])[0] || {}).content || {}).parts || [];
    const text = parts
      .map((p) => (p && p.text ? p.text : ""))
      .join(" ")
      .trim();
    return text || null;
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

    if (
      /\b(?:what\s+do\s+you\s+see|can\s+you\s+see\s+me|do\s+you\s+see\s+me|look\s+at\s+me|look\s+through\s+(?:my\s+)?(?:camera|webcam)|what\s+am\s+i\s+holding|what(?:'s|\s+is)\s+in\s+my\s+hand|how\s+do\s+i\s+look|how\s+am\s+i\s+looking|analyze\s+(?:my\s+)?(?:camera|webcam)|check\s+(?:my\s+)?(?:camera|webcam)|see\s+through\s+(?:my\s+)?(?:camera|webcam)|who\s+is\s+(?:in\s+front|here|with\s+me)|describe\s+(?:my\s+)?(?:camera|room|surroundings|view)|camera\s+dekho|kya\s+dikh\s+raha|mere\s+haath\s+mein|main\s+kaisa\s+lag|mujhe\s+dekh\s+sakte)\b|कैमरे\s+में\s+क्या|क्या\s+दिख\s+रहा|मुझे\s+देख\s+सकते/i.test(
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
    get lastError() {
      return state.lastError;
    },
    ensureModel,
    detectObjects,
    analyzeFrameMetrics,
    drawDetections,
    detectLangStyle,
    summarizeScene,
    buildNaturalVisualReply,
    askGeminiVision,
    classifyCameraIntent,
  };
})();
