'use strict';

const MODEL_CACHE_TTL_MS = 30 * 60 * 1000;
const MODEL_REQUEST_TIMEOUT_MS = 22000;
const MODEL_DISCOVERY_TIMEOUT_MS = 6000;
const MAX_BODY_BYTES = 6 * 1024 * 1024;
const MAX_ATTACHMENT_BYTES = 4 * 1024 * 1024;
const MAX_ATTACHMENTS = 4;
const FALLBACK_MODELS = [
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
      return FALLBACK_MODELS;
    }

    const data = await resp.json();
    const rawModels = Array.isArray(data?.models) ? data.models : [];
    const excludedRe = /(tts|image|imagen|veo|embedding|aqa|audio|robotics|computer-use|deprecated|retired)/i;

    const filtered = rawModels
      .filter((m) => Array.isArray(m?.supportedGenerationMethods) && m.supportedGenerationMethods.includes('generateContent'))
      .map((m) => String(m.name || '').replace(/^models\//i, '').trim())
      .filter((id) => id && id.toLowerCase().startsWith('gemini-') && !excludedRe.test(id));

    if (!filtered.length) {
      return FALLBACK_MODELS;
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
    return FALLBACK_MODELS;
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

  const expectJson = body.expectJson === true;
  const maxTokensRaw = Number(body.maxTokens);
  const maxOutputTokens = expectJson
    ? Math.max(Number.isFinite(maxTokensRaw) && maxTokensRaw > 0 ? maxTokensRaw : 4096, 4096)
    : (Number.isFinite(maxTokensRaw) && maxTokensRaw > 0 ? maxTokensRaw : 4096);

  const { parts: attachmentParts, error: attachError } = buildAttachmentParts(body.attachments);
  if (attachError) {
    return res.status(413).json({ ok: false, error: attachError, status: 413 });
  }

  const keys = loadApiKeyPool();
  if (!keys.length) {
    return res.status(500).json({ ok: false, error: 'Hệ thống đang bận, vui lòng thử lại sau vài giây.', status: 500 });
  }

  let keyIdx = Math.floor(Math.random() * keys.length);
  const models = await getDiscoveredModels(keys[keyIdx]);
  let modelIdx = 0;

  const generationConfig = {
    maxOutputTokens
  };
  if (typeof body.temperature === 'number' && Number.isFinite(body.temperature)) {
    generationConfig.temperature = body.temperature;
  }
  if (expectJson) {
    generationConfig.responseMimeType = 'application/json';
  }

  const payload = {
    contents: [
      {
        role: 'user',
        parts: [{ text: prompt }, ...attachmentParts]
      }
    ],
    generationConfig
  };

  if (typeof body.systemInstruction === 'string' && body.systemInstruction.trim()) {
    payload.system_instruction = {
      parts: [{ text: body.systemInstruction.trim() }]
    };
  }

  let lastStatus = 502;
  for (let attempt = 0; attempt < 5; attempt++) {
    const activeKey = keys[keyIdx % keys.length];
    const activeModel = models[modelIdx % models.length];
    const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(activeModel)}:generateContent`;

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), MODEL_REQUEST_TIMEOUT_MS);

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
        const text = data?.candidates?.[0]?.content?.parts?.map((p) => p.text || '').join('') || '';
        if (text.trim()) {
          return res.status(200).json({ text });
        }
        lastStatus = 502;
        modelIdx += 1;
        continue;
      }

      const status = response.status;
      lastStatus = status;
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
    } catch (_) {
      clearTimeout(timer);
      lastStatus = 504;
      modelIdx += 1;
    }
  }

  return res.status(502).json({
    ok: false,
    error: 'Hệ thống đang bận, vui lòng thử lại sau vài giây.',
    status: lastStatus
  });
};
