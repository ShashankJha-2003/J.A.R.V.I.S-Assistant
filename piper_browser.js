/**
 * Native In-Browser Piper ONNX WebAssembly Synthesizer for J.A.R.V.I.S.
 *
 * Runs genuine Piper neural models (default: `hi_IN-pratham-medium` — Pratham)
 * 100% client-side in Chrome/Edge/Firefox/Safari (including GitHub Pages with
 * zero Python backend!) using `onnxruntime-web` single-threaded WASM + `piper-phonemize`
 * WASM + persistent Browser Cache API storage.
 */
(() => {
  const HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main";
  const ORT_JS = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/ort.wasm.min.js";
  const ORT_WASM_DIR = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";
  const PHONEMIZE_ESM = "https://cdn.jsdelivr.net/npm/@mintplex-labs/piper-tts-web@1.0.5/dist/piper-o91UDS6e.js";
  const PIPER_WASM_BASE = "https://cdn.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize";
  const CACHE_NAME = "jarvis-piper-models-v1";

  // All 14 Indian Piper ONNX voices hosted on HuggingFace rhasspy/piper-voices (CORS *)
  const PIPER_PATHS = {
    "hi_IN-pratham-medium": "hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx",
    "hi_IN-rohan-medium": "hi/hi_IN/rohan/medium/hi_IN-rohan-medium.onnx",
    "hi_IN-priyamvada-medium": "hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx",
    "ml_IN-arjun-medium": "ml/ml_IN/arjun/medium/ml_IN-arjun-medium.onnx",
    "ml_IN-meera-medium": "ml/ml_IN/meera/medium/ml_IN-meera-medium.onnx",
    "te_IN-venkatesh-medium": "te/te_IN/venkatesh/medium/te_IN-venkatesh-medium.onnx",
    "te_IN-maya-medium": "te/te_IN/maya/medium/te_IN-maya-medium.onnx",
    "te_IN-padmavathi-medium": "te/te_IN/padmavathi/medium/te_IN-padmavathi-medium.onnx",
    "mr_IN-google-medium": "mr/mr_IN/google/medium/mr_IN-google-medium.onnx",
    "gu_IN-google-medium": "gu/gu_IN/google/medium/gu_IN-google-medium.onnx",
    "kn_IN-google-medium": "kn/kn_IN/google/medium/kn_IN-google-medium.onnx",
    "ta_IN-google-medium": "ta/ta_IN/google/medium/ta_IN-google-medium.onnx",
    "bn_BD-google-medium": "bn/bn_BD/google/medium/bn_BD-google-medium.onnx",
    "ne_NP-chitwan-medium": "ne/ne_NP/chitwan/medium/ne_NP-chitwan-medium.onnx",
  };

  let ortLoadPromise = null;
  let phonemizeLoadPromise = null;
  const sessionPromises = new Map();
  const readySessions = new Set();
  const downloadPct = new Map();

  function loadOrt() {
    if (window.ort && window.ort.InferenceSession) return Promise.resolve(window.ort);
    if (ortLoadPromise) return ortLoadPromise;
    ortLoadPromise = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = ORT_JS;
      s.async = true;
      s.onload = () => {
        const ort = window.ort;
        if (!ort) return reject(new Error("onnxruntime-web failed to expose window.ort"));
        if (ort.env && ort.env.wasm) {
          // Single-threaded WASM works cleanly on GitHub Pages without COOP/COEP SharedArrayBuffer headers
          ort.env.wasm.numThreads = 1;
          ort.env.wasm.wasmPaths = ORT_WASM_DIR;
        }
        resolve(ort);
      };
      s.onerror = () => reject(new Error("Failed to load onnxruntime-web from CDN"));
      document.head.appendChild(s);
    });
    return ortLoadPromise;
  }

  function loadPhonemizer() {
    if (phonemizeLoadPromise) return phonemizeLoadPromise;
    phonemizeLoadPromise = import(PHONEMIZE_ESM).then((m) => {
      if (!m || !m.createPiperPhonemize) {
        throw new Error("piper-phonemize module did not export createPiperPhonemize");
      }
      return m.createPiperPhonemize;
    });
    return phonemizeLoadPromise;
  }

  async function fetchCachedArrayBuffer(url, onProgress) {
    let cache = null;
    if ("caches" in window) {
      try {
        cache = await caches.open(CACHE_NAME);
        const hit = await cache.match(url);
        if (hit && hit.ok) {
          return await hit.arrayBuffer();
        }
      } catch (_) {
        cache = null;
      }
    }

    const res = await fetch(url, { mode: "cors" });
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);

    const total = Number(res.headers.get("Content-Length") || 0);
    let buf;
    if (res.body && res.body.getReader && onProgress) {
      const reader = res.body.getReader();
      const chunks = [];
      let loaded = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.length;
        try {
          onProgress({ loaded, total, pct: total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 0 });
        } catch (_) { }
      }
      const merged = new Uint8Array(loaded);
      let off = 0;
      for (const ch of chunks) {
        merged.set(ch, off);
        off += ch.length;
      }
      buf = merged.buffer;
    } else {
      buf = await res.arrayBuffer();
    }

    if (cache) {
      try {
        await cache.put(url, new Response(buf.slice(0), { headers: { "Content-Type": "application/octet-stream" } }));
      } catch (_) { }
    }
    return buf;
  }

  function encodePcmToWav(floatSamples, sampleRate) {
    const numSamples = floatSamples.length;
    // Studio DC removal, loudness leveling, soft-knee analog limiter & clickless fades
    let mean = 0;
    for (let i = 0; i < numSamples; i++) mean += floatSamples[i];
    mean /= Math.max(1, numSamples);
    let sq = 0;
    const proc = new Float32Array(numSamples);
    for (let i = 0; i < numSamples; i++) {
      const v = floatSamples[i] - mean;
      proc[i] = v;
      sq += v * v;
    }
    const rms = Math.sqrt(sq / Math.max(1, numSamples));
    const gain = rms > 1e-4 ? Math.min(2.2, Math.max(0.6, 0.195 / rms)) : 1.0;
    const tanhNorm = Math.tanh(1.18);
    let peak = 0;
    for (let i = 0; i < numSamples; i++) {
      const v = Math.tanh(proc[i] * gain * 1.18) / tanhNorm;
      proc[i] = v;
      const a = Math.abs(v);
      if (a > peak) peak = a;
    }
    const scale = peak > 0.92 ? 0.92 / peak : 1.0;
    const fi = Math.min(Math.floor(sampleRate * 0.015), Math.floor(numSamples / 4));
    const fo = Math.min(Math.floor(sampleRate * 0.022), Math.floor(numSamples / 4));
    for (let i = 0; i < fi; i++) proc[i] *= 0.5 * (1 - Math.cos((Math.PI * i) / fi));
    for (let i = 0; i < fo; i++) proc[numSamples - 1 - i] *= 0.5 * (1 - Math.cos((Math.PI * i) / fo));

    const headerSize = 44;
    const ab = new ArrayBuffer(headerSize + numSamples * 2);
    const v = new DataView(ab);
    const writeStr = (off, s) => {
      for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    v.setUint32(4, 36 + numSamples * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    v.setUint32(16, 16, true);
    v.setUint16(20, 1, true); // PCM
    v.setUint16(22, 1, true); // mono
    v.setUint32(24, sampleRate, true);
    v.setUint32(28, sampleRate * 2, true);
    v.setUint16(32, 2, true);
    v.setUint16(34, 16, true);
    writeStr(36, "data");
    v.setUint32(40, numSamples * 2, true);
    let p = headerSize;
    for (let i = 0; i < numSamples; i++) {
      const s = Math.max(-1, Math.min(1, proc[i] * scale));
      v.setInt16(p, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
      p += 2;
    }
    return new Blob([ab], { type: "audio/wav" });
  }

  function cleanForPiper(text) {
    return String(text || "")
      .replace(/```[\s\S]*?```/g, " ")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/\[([^\]]+)\]\([^\)]+\)/g, "$1")
      .replace(/https?:\/\/\S+/g, "the link")
      .replace(/[*_#~>|]/g, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  function splitChunks(text, maxLen = 280) {
    const clean = cleanForPiper(text);
    if (!clean) return [];
    if (clean.length <= maxLen) return [clean];
    const parts = clean.match(/[^.!?।\n]+[.!?।]*\s*/g) || [clean];
    const out = [];
    let cur = "";
    for (const part of parts) {
      if ((cur + part).length > maxLen && cur.trim()) {
        out.push(cur.trim());
        cur = "";
      }
      if (part.length > maxLen) {
        let sub = "";
        for (const w of part.split(/\s+/)) {
          if ((sub + " " + w).trim().length > maxLen && sub.trim()) {
            out.push(sub.trim());
            sub = w;
          } else {
            sub = sub ? `${sub} ${w}` : w;
          }
        }
        cur = sub;
      } else {
        cur += part;
      }
    }
    if (cur.trim()) out.push(cur.trim());
    return out;
  }

  async function ensureModel(modelId, onProgress) {
    const relPath = PIPER_PATHS[modelId];
    if (!relPath) throw new Error(`Unsupported Piper model: ${modelId}`);
    if (sessionPromises.has(modelId)) return sessionPromises.get(modelId);

    const promise = (async () => {
      const [ort, createPiperPhonemize] = await Promise.all([loadOrt(), loadPhonemizer()]);
      const cfgBuf = await fetchCachedArrayBuffer(`${HF_BASE}/${relPath}.json`);
      const modelConfig = JSON.parse(new TextDecoder("utf-8").decode(cfgBuf));
      const onnxBuf = await fetchCachedArrayBuffer(`${HF_BASE}/${relPath}`, (prog) => {
        if (prog && typeof prog.pct === "number") downloadPct.set(modelId, prog.pct);
        if (typeof onProgress === "function") onProgress(prog);
      });
      const session = await ort.InferenceSession.create(onnxBuf, {
        executionProviders: ["wasm"],
      });
      downloadPct.set(modelId, 100);
      readySessions.add(modelId);
      return { ort, createPiperPhonemize, modelConfig, session };
    })();

    promise.catch(() => {
      sessionPromises.delete(modelId);
      readySessions.delete(modelId);
    });
    sessionPromises.set(modelId, promise);
    return promise;
  }

  async function isCached(modelId) {
    const id = String(modelId || "").trim();
    if (readySessions.has(id)) return true;
    const relPath = PIPER_PATHS[id];
    if (!relPath || !("caches" in window)) return false;
    try {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(`${HF_BASE}/${relPath}`);
      return Boolean(hit && hit.ok);
    } catch (_) {
      return false;
    }
  }

  async function phonemizeChunk(createPiperPhonemize, espeakVoice, text) {
    const input = JSON.stringify([{ text: text.trim() }]);
    return new Promise((resolve, reject) => {
      let resolved = false;
      const timer = setTimeout(() => {
        if (!resolved) reject(new Error("piper-phonemize timed out"));
      }, 15000);
      createPiperPhonemize({
        print: (line) => {
          if (resolved) return;
          try {
            const parsed = JSON.parse(line);
            if (parsed && Array.isArray(parsed.phoneme_ids)) {
              resolved = true;
              clearTimeout(timer);
              resolve(parsed.phoneme_ids);
            }
          } catch (_) { }
        },
        printErr: (msg) => {
          // Ignore harmless espeak-ng warnings; reject only fatal errors if nothing resolved
          if (String(msg || "").toLowerCase().includes("fatal") && !resolved) {
            resolved = true;
            clearTimeout(timer);
            reject(new Error(String(msg)));
          }
        },
        locateFile: (url) => {
          if (url.endsWith(".wasm")) return `${PIPER_WASM_BASE}.wasm`;
          if (url.endsWith(".data")) return `${PIPER_WASM_BASE}.data`;
          return url;
        },
      })
        .then((mod) => {
          mod.callMain(["-l", espeakVoice || "hi", "--input", input, "--espeak_data", "/espeak-ng-data"]);
        })
        .catch((err) => {
          if (!resolved) {
            resolved = true;
            clearTimeout(timer);
            reject(err);
          }
        });
    });
  }

  async function synthesizeWavBlob(modelId, text, speedMult = 1.0, onProgress = null) {
    const chunks = splitChunks(text);
    if (!chunks.length) return null;
    const { ort, createPiperPhonemize, modelConfig, session } = await ensureModel(modelId, onProgress);
    const espeakVoice = (modelConfig.espeak && modelConfig.espeak.voice) || "hi";
    const sampleRate = (modelConfig.audio && modelConfig.audio.sample_rate) || 22050;
    const inf = modelConfig.inference || {};
    const noiseScale = Math.min(0.60, Number(inf.noise_scale ?? 0.58));
    const baseLenScale = Number(inf.length_scale ?? 1.0);
    const noiseW = Math.min(0.74, Number(inf.noise_w ?? 0.72));
    const safeSpeed = Math.max(0.65, Math.min(1.5, Number(speedMult) || 1.0));
    const lengthScale = baseLenScale / safeSpeed;

    const pcmParts = [];
    let totalSamples = 0;
    for (const chunk of chunks) {
      const ids = await phonemizeChunk(createPiperPhonemize, espeakVoice, chunk);
      if (!ids || !ids.length) continue;
      const idBig = BigInt64Array.from(ids.map((n) => BigInt(n)));
      const feeds = {
        input: new ort.Tensor("int64", idBig, [1, idBig.length]),
        input_lengths: new ort.Tensor("int64", BigInt64Array.from([BigInt(idBig.length)]), [1]),
        scales: new ort.Tensor("float32", Float32Array.from([noiseScale, lengthScale, noiseW]), [3]),
      };
      if (modelConfig.speaker_id_map && Object.keys(modelConfig.speaker_id_map).length > 0) {
        feeds.sid = new ort.Tensor("int64", BigInt64Array.from([0n]), [1]);
      }
      const out = await session.run(feeds);
      const pcm = out.output && out.output.data;
      if (pcm && pcm.length) {
        pcmParts.push(pcm);
        totalSamples += pcm.length;
      }
    }
    if (!totalSamples) return null;
    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (const part of pcmParts) {
      merged.set(part, offset);
      offset += part.length;
    }
    return encodePcmToWav(merged, sampleRate);
  }

  window.JarvisPiperBrowser = {
    isSupportedModel(modelId) {
      return Boolean(PIPER_PATHS[String(modelId || "").trim()]);
    },
    isReady(modelId) {
      return readySessions.has(String(modelId || "").trim());
    },
    isDownloading(modelId) {
      const id = String(modelId || "").trim();
      return sessionPromises.has(id) && !readySessions.has(id);
    },
    getProgress(modelId) {
      return downloadPct.get(String(modelId || "").trim()) || 0;
    },
    isCached,
    async warmup(modelId, onProgress) {
      return ensureModel(modelId, onProgress);
    },
    synthesizeWavBlob,
  };
})();
