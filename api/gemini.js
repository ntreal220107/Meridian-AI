'use strict';

const MODEL_CACHE_TTL_MS = 30 * 60 * 1000;
const MODEL_DISCOVERY_TIMEOUT_MS = 5000;
const FAST_REQUEST_TIMEOUT_MS = 6500;
const STANDARD_REQUEST_TIMEOUT_MS = 14000;
const FAST_DEADLINE_MS = 18000;
const STANDARD_DEADLINE_MS = 42000;
const MAX_BODY_BYTES = 6 * 1024 * 1024;
const MAX_ATTACHMENT_BYTES = 4 * 1024 * 1024;
const MAX_ATTACHMENTS = 4;

const FAST_MODELS = [
  'gemini-2.5-flash-lite',
  'gemini-2.0-flash-lite',
  'gemini-2.0-flash',
  'gemini-2.5-flash'
];

const STANDARD_MODELS = [
  'gemini-2.5-flash',
  'gemini-2.0-flash',
  'gemini-2.5-flash-lite',
  'gemini-2.0-flash-lite'
];

let modelCache = {
  list: [],
  expiresAt: 0
};

function setCorsHeaders(res) {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
}

function loadApiKeyPool() {
  const raw = process.env.GEMINI_API_KEYS || process.env.GEMINI_API_KEY || '';
  return raw
    .split(',')
    .map((k) => k.replace(/\s+/g, ''))
    .filter((k) => k.length > 10);
}

function scoreModelId(id) {
  const lower = String(id || '').toLowerCase();
  const verMatch = lower.match(/^gemini-(\d+(?:\.\d+)?)/);
  const version = verMatch ? parseFloat(verMatch[1]) : 0;
  const isLite = /flash-lite/i.test(lower);
  const isFlash = /flash/i.test(lower) && !isLite;
  const isPreview = /(preview|exp)/i.test(lower);

  if (isFlash) {
    return 5000 + version * 100 + (isPreview ? 0 : 20);
  }
  if (isLite) {
    return 3000 + version * 100 + (isPreview ? 0 : 20);
  }
  return 1000 + version * 100 + (isPreview ? 0 : 20);
}

async function getDiscoveredModels(apiKey) {
  if (modelCache.list.length > 0 && Date.now() < modelCache.expiresAt) {
    return modelCache.list;
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), MODEL_DISCOVERY_TIMEOUT_MS);

  try {
    const resp = await fetch('https://generativelanguage.googleapis.com/v1beta/models?pageSize=100', {
      method: 'GET',
      headers: {
        'x-goog-api-key': apiKey
      },
      signal: controller.signal
    });
    clearTimeout(timer);

    if (!resp.ok) {
      return STANDARD_MODELS;
    }

    const data = await resp.json();
    const rawModels = Array.isArray(data?.models) ? data.models : [];
    const excludedRe = /(tts|image|imagen|veo|embedding|aqa|audio|robotics|computer-use|deprecated|retired)/i;

    const filtered = rawModels
      .filter((m) => Array.isArray(m?.supportedGenerationMethods) && m.supportedGenerationMethods.includes('generateContent'))
      .map((m) => String(m.name || '').replace(/^models\//i, '').trim())
      .filter((id) => id && id.toLowerCase().startsWith('gemini-') && !excludedRe.test(id));

    if (!filtered.length) {
      return STANDARD_MODELS;
    }

    const unique = Array.from(new Set(filtered));
    unique.sort((a, b) => scoreModelId(b) - scoreModelId(a));

    modelCache = {
      list: unique,
      expiresAt: Date.now() + MODEL_CACHE_TTL_MS
    };
    return unique;
  } catch (_) {
    clearTimeout(timer);
    return STANDARD_MODELS;
  }
}

function parseRequestBody(req) {
  if (!req.body) return {};
  if (Buffer.isBuffer(req.body)) {
    const raw = req.body.toString('utf8').trim();
    return raw ? JSON.parse(raw) : {};
  }
  if (typeof req.body === 'string') {
    const raw = req.body.trim();
    return raw ? JSON.parse(raw) : {};
  }
  if (typeof req.body === 'object') {
    return req.body;
  }
  return {};
}

function buildAttachmentParts(attachments) {
  if (!Array.isArray(attachments) || attachments.length === 0) {
    return { parts: [], error: null };
  }

  const parts = [];
  let totalBytes = 0;

  for (const item of attachments.slice(0, MAX_ATTACHMENTS)) {
    if (!item || typeof item !== 'object') continue;
    const rawData = String(item.data || '');
    if (!rawData) continue;

    const cleanBase64 = rawData.replace(/^data:[^;]+;base64,/i, '').replace(/\s+/g, '');
    if (!cleanBase64) continue;

    const approxBytes = Math.floor(cleanBase64.length * 0.75);
    totalBytes += approxBytes;
    if (approxBytes > MAX_ATTACHMENT_BYTES || totalBytes > MAX_ATTACHMENT_BYTES) {
      return { parts: [], error: 'Tệp đính kèm vượt quá giới hạn 4MB.' };
    }

    const cleanMime = String(item.mimeType || 'application/octet-stream').split(';')[0].trim() || 'application/octet-stream';
    parts.push({
      inline_data: {
        mime_type: cleanMime,
        data: cleanBase64
      }
    });
  }

  return { parts, error: null };
}

function buildPayloadForModel(basePayload, modelId, isFast, skipThinkingConfig) {
  const generationConfig = { ...basePayload.generationConfig };
  if (!skipThinkingConfig && /^gemini-2\.5-/i.test(modelId)) {
    generationConfig.thinkingConfig = {
      thinkingBudget: isFast ? 0 : 512
    };
  }
  return {
    ...basePayload,
    generationConfig
  };
}

module.exports = async function handler(req, res) {
  setCorsHeaders(res);

  if (req.method === 'OPTIONS') {
    return res.status(200).end();
  }

  if (req.method !== 'POST') {
    return res.status(405).json({ ok: false, error: 'Method Not Allowed', status: 405 });
  }

  const contentLength = Number(req.headers['content-length'] || 0);
  if (Number.isFinite(contentLength) && contentLength > MAX_BODY_BYTES) {
    return res.status(413).json({ ok: false, error: 'Dữ liệu gửi lên vượt quá giới hạn cho phép.', status: 413 });
  }

  let body;
  try {
    body = parseRequestBody(req);
  } catch (_) {
    return res.status(400).json({ ok: false, error: 'Dữ liệu JSON không hợp lệ.', status: 400 });
  }

  const prompt = typeof body.prompt === 'string' ? body.prompt.trim() : '';
  if (!prompt) {
    return res.status(400).json({ ok: false, error: 'Thiếu nội dung yêu cầu.', status: 400 });
  }

  const { parts: attachmentParts, error: attachError } = buildAttachmentParts(body.attachments);
  if (attachError) {
    return res.status(413).json({ ok: false, error: attachError, status: 413 });
  }

  const expectJson = body.expectJson === true;
  const maxTokensRaw = Number(body.maxTokens);
  const isFast =
    body.fast === true ||
    (Number.isFinite(maxTokensRaw) && maxTokensRaw > 0 && maxTokensRaw <= 1200 && attachmentParts.length === 0);

  const maxOutputTokens = isFast
    ? Math.max(Number.isFinite(maxTokensRaw) && maxTokensRaw > 0 ? maxTokensRaw : 512, 512)
    : expectJson
      ? Math.max(Number.isFinite(maxTokensRaw) && maxTokensRaw > 0 ? maxTokensRaw : 4096, 4096)
      : (Number.isFinite(maxTokensRaw) && maxTokensRaw > 0 ? maxTokensRaw : 4096);

  const keys = loadApiKeyPool();
  if (!keys.length) {
    return res.status(500).json({ ok: false, error: 'Hệ thống đang bận, vui lòng thử lại sau vài giây.', status: 500 });
  }

  let keyIdx = Math.floor(Math.random() * keys.length);
  let models = isFast ? [...FAST_MODELS] : [...STANDARD_MODELS];
  let modelIdx = 0;
  let discoveredFallback = false;
  let skipThinkingConfig = false;

  const generationConfig = {
    maxOutputTokens
  };
  if (typeof body.temperature === 'number' && Number.isFinite(body.temperature)) {
    generationConfig.temperature = body.temperature;
  }
  if (expectJson) {
    generationConfig.responseMimeType = 'application/json';
  }

  const basePayload = {
    contents: [
      {
        role: 'user',
        parts: [{ text: prompt }, ...attachmentParts]
      }
    ],
    generationConfig
  };

  if (typeof body.systemInstruction === 'string' && body.systemInstruction.trim()) {
    basePayload.system_instruction = {
      parts: [{ text: body.systemInstruction.trim() }]
    };
  }

  const maxAttempts = isFast ? 3 : 4;
  const perAttemptTimeoutMs = isFast ? FAST_REQUEST_TIMEOUT_MS : STANDARD_REQUEST_TIMEOUT_MS;
  const deadlineAt = Date.now() + (isFast ? FAST_DEADLINE_MS : STANDARD_DEADLINE_MS);

  let lastStatus = 502;
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const remainingMs = deadlineAt - Date.now();
    if (remainingMs <= 800) {
      break;
    }

    const activeKey = keys[keyIdx % keys.length];
    const activeModel = models[modelIdx % models.length];
    const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(activeModel)}:generateContent`;
    const payload = buildPayloadForModel(basePayload, activeModel, isFast, skipThinkingConfig);

    const attemptTimeout = Math.min(perAttemptTimeoutMs, remainingMs);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), attemptTimeout);

    try {
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-goog-api-key': activeKey
        },
        body: JSON.stringify(payload),
        signal: controller.signal
      });
      clearTimeout(timer);

      if (response.ok) {
        const data = await response.json();
        const parts = data?.candidates?.[0]?.content?.parts;
        const text = Array.isArray(parts)
          ? parts.filter((p) => !p?.thought).map((p) => p?.text || '').join('')
          : '';
        if (text.trim()) {
          return res.status(200).json({ text });
        }
        console.error('[proxy]', activeModel, 200, 'empty candidate text');
        lastStatus = 502;
        modelIdx += 1;
        continue;
      }

      const status = response.status;
      lastStatus = status;
      const errSnippet = (await response.text().catch(() => '')).slice(0, 200);
      console.error('[proxy]', activeModel, status, errSnippet);

      if (status === 400 && /thinking/i.test(errSnippet) && !skipThinkingConfig) {
        skipThinkingConfig = true;
        continue;
      }

      if (status === 404 && !discoveredFallback) {
        discoveredFallback = true;
        models = await getDiscoveredModels(activeKey);
        modelIdx = 0;
        continue;
      }

      if (status === 400 || status === 401 || status === 403 || status === 429) {
        keyIdx += 1;
        if (keys.length === 1) {
          modelIdx += 1;
        }
        continue;
      }

      if (status === 503 || status === 404 || status >= 500) {
        modelIdx += 1;
        continue;
      }

      modelIdx += 1;
    } catch (err) {
      clearTimeout(timer);
      lastStatus = err?.name === 'AbortError' ? 504 : 502;
      console.error('[proxy]', activeModel, lastStatus, err?.message || 'fetch error');
      modelIdx += 1;
    }
  }

  return res.status(502).json({
    ok: false,
    error: 'Hệ thống đang bận, vui lòng thử lại sau vài giây.',
    status: lastStatus
  });
};
