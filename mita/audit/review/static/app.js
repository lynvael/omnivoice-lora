(() => {
  "use strict";

  const DEFECT_CODES = ["A", "B", "F", "H"];
  const DEFECT_LABELS = {
    A: "металлический призвук",
    B: "треск / щелчок / шум",
    F: "смена тембра",
    H: "смена скорости / высоты",
  };
  const VERDICTS = ["keep", "review", "fix_text", "regenerate", "exclude_candidate"];
  const VERDICT_LABELS = {
    keep: "keep — оставить",
    review: "review — на проверку",
    fix_text: "fix_text — исправить текст",
    regenerate: "regenerate — предложить перегенерировать",
    exclude_candidate: "exclude_candidate — предложить исключить",
  };
  const STATUS_LABELS = {
    ok: "ok",
    suspect: "подозрение",
    not_applicable: "не применимо",
    not_run: "не запускалась",
    error: "ошибка",
  };
  const CHECK_LABELS = {
    technical: "Техническая",
    duplicates: "Дубликаты",
    text: "Текст",
  };
  const PRIORITY_LABELS = {
    1: "высокий",
    2: "средний",
    3: "низкий",
    4: "контроль / короткие",
  };
  const QUEUE_FALLBACK_NAMES = {
    1: "technical",
    2: "text_mismatch",
    3: "short_original",
    4: "control",
  };
  const MAX_AUDIO_CACHE = 3;
  const WAVEFORM_BUCKETS = 1024;
  const QUEUE_RENDER_PAGE = 200;
  const SEARCH_DEBOUNCE_MS = 120;

  const dateFormatter = (() => {
    try {
      return new Intl.DateTimeFormat("ru-RU", { dateStyle: "short", timeStyle: "medium" });
    } catch (_) {
      return null;
    }
  })();

  // ------------------------------------------------------------------ //
  //  Small DOM / formatting helpers
  // ------------------------------------------------------------------ //

  const $ = (id) => document.getElementById(id);

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") {
        node.className = String(value);
      } else if (key === "text") {
        node.textContent = String(value);
      } else if (key === "dataset") {
        for (const [dataKey, dataValue] of Object.entries(value)) {
          if (dataValue !== null && dataValue !== undefined) node.dataset[dataKey] = String(dataValue);
        }
      } else if (key === "htmlFor") {
        node.htmlFor = String(value);
      } else if (value === true) {
        node.setAttribute(key, "");
      } else {
        node.setAttribute(key, String(value));
      }
    }
    const list = Array.isArray(children) ? children : [children];
    for (const child of list) {
      if (child === null || child === undefined || child === false) continue;
      if (Array.isArray(child)) {
        for (const nested of child) appendChildNode(node, nested);
      } else {
        appendChildNode(node, child);
      }
    }
    return node;
  }

  function appendChildNode(parent, child) {
    if (child === null || child === undefined || child === false) return;
    if (child instanceof Node) parent.append(child);
    else parent.append(document.createTextNode(String(child)));
  }

  function clearNode(node) {
    if (node) node.replaceChildren();
  }

  function setCssVar(node, name, value) {
    if (node) node.style.setProperty(name, String(value));
  }

  function safeClass(value) {
    return String(value ?? "")
      .toLowerCase()
      .replace(/[^a-z0-9_-]/g, "") || "unknown";
  }

  function toFiniteNumber(value) {
    if (typeof value === "number") return Number.isFinite(value) ? value : null;
    if (typeof value === "string" && value.trim() !== "") {
      const parsed = Number(value);
      return Number.isFinite(parsed) ? parsed : null;
    }
    return null;
  }

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function round(value, digits = 6) {
    const factor = 10 ** digits;
    return Math.round(value * factor) / factor;
  }

  function formatSeconds(value, digits = 2) {
    const number = toFiniteNumber(value);
    if (number === null) return "—";
    return `${number.toFixed(digits)} с`;
  }

  function formatInterval(start, end, digits = 2) {
    const startNumber = toFiniteNumber(start);
    const endNumber = toFiniteNumber(end);
    if (startNumber === null || endNumber === null) return "—";
    return `${startNumber.toFixed(digits)}–${endNumber.toFixed(digits)} с`;
  }

  function formatNumber(value, digits = 3) {
    const number = toFiniteNumber(value);
    if (number === null) return "—";
    if (Number.isInteger(number)) return String(number);
    const rounded = round(number, digits);
    return String(Object.is(rounded, -0) ? 0 : rounded);
  }

  function formatFloat(value, digits = 2) {
    const number = toFiniteNumber(value);
    if (number === null) return "—";
    return String(round(number, digits));
  }

  function formatInputNumber(value) {
    const number = toFiniteNumber(value);
    if (number === null) return "";
    return String(round(number, 6));
  }

  function formatDateTime(value) {
    if (!value) return "—";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    if (dateFormatter) {
      try {
        return dateFormatter.format(date);
      } catch (_) {
        /* fall through */
      }
    }
    return date.toISOString();
  }

  function formatAnyValue(value) {
    if (value === null || value === undefined) return "—";
    if (typeof value === "boolean") return value ? "да" : "нет";
    if (typeof value === "number") return Number.isFinite(value) ? formatNumber(value, 4) : "—";
    if (typeof value === "string") return value;
    try {
      const text = JSON.stringify(value);
      if (typeof text !== "string") return String(value);
      return text.length > 160 ? `${text.slice(0, 157)}…` : text;
    } catch (_) {
      return String(value);
    }
  }

  function fmtNum(value, digits = 4) {
    return formatNumber(value, digits);
  }

  // ------------------------------------------------------------------ //
  //  DOM references & state
  // ------------------------------------------------------------------ //

  const dom = {};

  function collectDom() {
    const ids = [
      "run-summary", "mode-badge", "refresh-button", "help-button",
      "queue-summary", "queue-shown-count", "filters-form", "filter-search",
      "filter-source", "filter-queue", "filter-priority", "filter-verdict",
      "filter-counts", "filters-reset", "queue-note", "queue-list",
      "clip-empty", "clip-empty-title", "clip-empty-text", "clip-loading",
      "clip-error", "clip-error-title", "clip-error-message", "clip-retry-button",
      "clip-content", "clip-heading", "clip-meta", "clip-duration",
      "clip-duration-note", "clip-text", "clip-text-sha", "player-range-readout",
      "play-all-button", "play-context-button", "repeat-button", "pause-button",
      "context-pad-input", "player-position", "audio-status", "audio-error",
      "audio-error-message", "audio-retry-button", "context-target-label",
      "timeline", "timeline-track", "timeline-wave", "timeline-item-band",
      "timeline-context-band", "timeline-play-band", "timeline-flags",
      "timeline-defects", "timeline-playhead", "timeline-ruler", "timeline-readout",
      "checks-list", "clip-errors-section", "clip-errors", "flags-count", "flags-list",
      "metrics-details", "metrics-content", "decision-subtitle", "decision-placeholder",
      "decision-placeholder-text", "decision-content", "readonly-banner",
      "decision-revision-info", "existing-decision", "decision-form",
      "decision-fieldset", "dirty-indicator", "form-review-id", "add-defect-button",
      "defect-from-flag-button", "defect-from-position-button", "defects-list",
      "defects-error", "decision-comment", "comment-count", "decision-reviewer",
      "form-error", "save-button", "save-status", "history-details",
      "history-count", "decision-history", "help-dialog", "help-close-button",
      "toast-region",
    ];
    for (const id of ids) {
      dom[id.replace(/-([a-z])/g, (_, ch) => ch.toUpperCase())] = $(id);
    }
  }

  const state = {
    run: null,
    runError: null,
    runReadOnly: false,
    queue: [],
    queueClipIds: [],
    queueRenderLimit: QUEUE_RENDER_PAGE,
    filteredCount: 0,
    queues: {},
    readOnlyQueue: false,
    readOnlyClip: false,
    filters: { search: "", source: "all", queue: "all", priority: "all", verdict: "all" },
    decisionByClip: new Map(),
    decisionLoadWarning: null,
    activeItem: null,
    activeClipId: null,
    clipData: null,
    clip: null,
    decisions: null,
    selectedFlagId: null,
    form: { verdict: "", defects: [], comment: "", reviewer: "local" },
    baseline: "",
    saving: false,
    pendingSave: null,
    loadSeq: 0,
    queueLoading: true,
    queueError: null,
    clipLoading: false,
    clipError: null,
    timelineDuration: 0,
  };

  const audio = {
    ctx: null,
    cache: new Map(),
    source: null,
    playing: false,
    pausedRange: null,
    range: null,
    lastRange: null,
    position: 0,
    startedAt: 0,
    rafId: 0,
  };

  class ApiError extends Error {
    constructor(status, code, message, details = null) {
      super(message || code || "API error");
      this.name = "ApiError";
      this.status = status;
      this.code = code;
      this.details = details;
    }
  }

  // ------------------------------------------------------------------ //
  //  API layer
  // ------------------------------------------------------------------ //

  async function api(path, options = {}) {
    let response;
    try {
      response = await fetch(path, {
        credentials: "same-origin",
        cache: "no-store",
        ...options,
      });
    } catch (err) {
      if (err && err.name === "AbortError") throw new ApiError(0, "aborted", "Запрос отменён");
      throw new ApiError(0, "network", `Нет связи с локальным сервером${err && err.message ? `: ${err.message}` : ""}`);
    }
    let text = "";
    try {
      text = await response.text();
    } catch (err) {
      throw new ApiError(response.status, "network", "Не удалось прочитать ответ сервера");
    }
    let data = null;
    let parseFailed = false;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch (_) {
        parseFailed = true;
      }
    }
    if (!response.ok) {
      const errObj = data && typeof data === "object" && data.error && typeof data.error === "object"
        ? data.error
        : null;
      const code = errObj && typeof errObj.code === "string" ? errObj.code : `http_${response.status}`;
      const message = errObj && typeof errObj.message === "string"
        ? errObj.message
        : (text ? text.slice(0, 200) : response.statusText || `HTTP ${response.status}`);
      throw new ApiError(response.status, code, message, errObj ? errObj.details ?? null : null);
    }
    if (parseFailed) {
      throw new ApiError(response.status, "invalid_response", "Сервер вернул некорректный JSON");
    }
    return data;
  }

  function describeLoadError(rawErr, clipId = null) {
    const err = rawErr instanceof ApiError
      ? rawErr
      : new ApiError(0, "unknown", rawErr && rawErr.message ? rawErr.message : String(rawErr));
    if (err.code === "network") {
      return { message: "Нет связи с локальным сервером. Проверьте, что сервер запущен, и повторите." };
    }
    if (err.status === 401 || err.code === "unauthorized") {
      return { message: "Доступ запрещён (401). Откройте URL с токеном из вывода сервера заново." };
    }
    if (err.status === 403) {
      return { message: `Запрос отклонён сервером (${err.code}): ${err.message}` };
    }
    if (err.code === "clip_not_found") {
      return { message: clipId ? `Клип ${clipId} не найден в этом запуске.` : "Клип не найден в этом запуске." };
    }
    if (err.code === "journal_corrupt") {
      return { message: `Журнал решений повреждён: ${err.message}` };
    }
    if (err.code === "invalid_response") {
      return { message: `Некорректный ответ API: ${err.message}` };
    }
    return { message: `Ошибка загрузки (${err.code || err.status}): ${err.message}` };
  }

  function describeSaveError(err) {
    switch (err.code) {
      case "read_only":
        return "Сервер запущен в режиме только чтения (без --yes) — сохранение отключено.";
      case "stale_hash": {
        const field = err.details && err.details.field ? ` (${err.details.field})` : "";
        return `Данные клипа устарели: хеш не совпадает с запуском${field}. Нажмите «Обновить» и повторите.`;
      }
      case "event_id_conflict":
        return "Конфликт event_id: идентификатор уже использован с другим содержимым. Повторите сохранение — будет создан новый event_id.";
      case "invalid_decision":
        return `Сервер отклонил решение: ${err.message}`;
      case "clip_not_found":
        return "Клип не найден в запуске (clip_not_found). Обновите очередь.";
      case "journal_corrupt":
        return `Журнал решений повреждён: ${err.message}. Сохранение невозможно до восстановления файла журнала.`;
      case "network":
        return `Сетевая ошибка: ${err.message}. Проверьте, что сервер запущен, и повторите сохранение — повтор идемпотентен.`;
      case "invalid_response":
        return `Некорректный ответ сервера: ${err.message}`;
      case "body_too_large":
        return "Тело запроса слишком большое (лимит сервера 64 КБ). Сократите комментарий.";
      case "unsupported_media_type":
        return "Сервер ожидает Content-Type: application/json.";
      default:
        return `Ошибка сохранения (${err.code || err.status || "?"}): ${err.message || "неизвестная ошибка"}`;
    }
  }

  function announce(text) {
    if (!dom.toastRegion) return;
    dom.toastRegion.textContent = "";
    window.setTimeout(() => {
      dom.toastRegion.textContent = text;
    }, 30);
  }

  // ------------------------------------------------------------------ //
  //  Audio: Web Audio API (fetch + decode, range playback, no WAV edits)
  // ------------------------------------------------------------------ //

  function getAudioContext() {
    if (!audio.ctx) {
      const Ctor = window.AudioContext || window.webkitAudioContext;
      if (!Ctor) throw new Error("Web Audio API недоступен в этом браузере");
      audio.ctx = new Ctor();
    }
    return audio.ctx;
  }

  function primeAudioContext() {
    try {
      const ctx = getAudioContext();
      if (ctx.state === "suspended") {
        const resumed = ctx.resume();
        if (resumed && typeof resumed.catch === "function") resumed.catch(() => {});
      }
      return ctx;
    } catch (_) {
      return null;
    }
  }

  function decodeWithContext(ctx, arrayBuffer) {
    return new Promise((resolve, reject) => {
      let settled = false;
      const ok = (buffer) => {
        if (!settled) {
          settled = true;
          resolve(buffer);
        }
      };
      const fail = (err) => {
        if (!settled) {
          settled = true;
          reject(err instanceof Error ? err : new Error(String(err || "decode error")));
        }
      };
      try {
        const maybe = ctx.decodeAudioData(arrayBuffer, ok, fail);
        if (maybe && typeof maybe.then === "function") maybe.then(ok, fail);
      } catch (err) {
        fail(err);
      }
    });
  }

  function decodeAudioBuffer(arrayBuffer) {
    const OfflineCtor = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    let ctx = null;
    if (OfflineCtor) {
      try {
        ctx = new OfflineCtor(1, 1, 44100);
      } catch (_) {
        ctx = null;
      }
    }
    if (!ctx) ctx = getAudioContext();
    return decodeWithContext(ctx, arrayBuffer);
  }

  function computePeaks(buffer) {
    const buckets = WAVEFORM_BUCKETS;
    const peaks = new Float32Array(buckets);
    if (!buffer || typeof buffer.getChannelData !== "function") return peaks;
    let data;
    try {
      data = buffer.getChannelData(0);
    } catch (_) {
      return peaks;
    }
    if (!data || data.length === 0) return peaks;
    const step = data.length / buckets;
    for (let i = 0; i < buckets; i += 1) {
      const start = Math.floor(i * step);
      const end = Math.max(start + 1, Math.min(data.length, Math.floor((i + 1) * step)));
      const stride = Math.max(1, Math.floor((end - start) / 128));
      let max = 0;
      for (let j = start; j < end; j += stride) {
        const value = Math.abs(data[j]);
        if (value > max) max = value;
      }
      peaks[i] = max;
    }
    return peaks;
  }

  function trimAudioCache(keepId) {
    while (audio.cache.size > MAX_AUDIO_CACHE) {
      let removed = false;
      for (const key of audio.cache.keys()) {
        if (key === keepId || key === state.activeClipId) continue;
        audio.cache.delete(key);
        removed = true;
        break;
      }
      if (!removed) break;
    }
  }

  async function ensureAudioBuffer(clipId, { force = false } = {}) {
    if (force) {
      const old = audio.cache.get(clipId);
      if (old && old.controller) {
        try {
          old.controller.abort();
        } catch (_) {
          /* ignore */
        }
      }
      audio.cache.delete(clipId);
    }
    const existing = audio.cache.get(clipId);
    if (existing) {
      if (existing.status === "ready") {
        audio.cache.delete(clipId);
        audio.cache.set(clipId, existing);
        return existing.buffer;
      }
      if (existing.status === "loading") return existing.promise;
      throw new Error(existing.errorMessage || "Аудио недоступно");
    }

    const controller = new AbortController();
    const entry = {
      status: "loading",
      buffer: null,
      errorMessage: null,
      peaks: null,
      controller,
      promise: null,
    };
    audio.cache.set(clipId, entry);

    entry.promise = (async () => {
      try {
        const response = await fetch(`/api/audio/${encodeURIComponent(clipId)}`, {
          signal: controller.signal,
          credentials: "same-origin",
          cache: "no-store",
        });
        if (!response.ok) {
          let code = "";
          let message = "";
          try {
            const data = await response.json();
            if (data && data.error && typeof data.error === "object") {
              code = String(data.error.code || "");
              message = String(data.error.message || "");
            }
          } catch (_) {
            /* ignore body */
          }
          const friendly = code === "audio_not_found"
            ? "Аудиофайл не найден или недоступен (audio_not_found)"
            : code === "clip_not_found"
              ? "Клип не найден на сервере (clip_not_found)"
              : `Нет доступа к аудио: HTTP ${response.status}${message ? ` — ${message}` : ""}`;
          throw new Error(friendly);
        }
        const arrayBuffer = await response.arrayBuffer();
        let buffer;
        try {
          buffer = await decodeAudioBuffer(arrayBuffer);
        } catch (_) {
          throw new Error("Не удалось декодировать WAV (файл повреждён или формат не поддерживается)");
        }
        if (audio.cache.get(clipId) !== entry) {
          const abortErr = new Error("Загрузка аудио отменена");
          abortErr.name = "AbortError";
          throw abortErr;
        }
        entry.status = "ready";
        entry.buffer = buffer;
        entry.peaks = computePeaks(buffer);
        entry.controller = null;
        trimAudioCache(clipId);
        if (state.activeClipId === clipId) onAudioEntryReady(clipId);
        return buffer;
      } catch (err) {
        if (audio.cache.get(clipId) === entry) {
          if (err && err.name === "AbortError") {
            audio.cache.delete(clipId);
          } else {
            const message = err && err.message ? err.message : "Ошибка загрузки аудио";
            entry.status = "error";
            entry.errorMessage = message;
            entry.controller = null;
            if (state.activeClipId === clipId) onAudioEntryError(clipId, message);
          }
        }
        throw err;
      }
    })();
    entry.promise.catch(() => {});
    return entry.promise;
  }

  function cancelAudioLoading(clipId) {
    if (!clipId) return;
    const entry = audio.cache.get(clipId);
    if (entry && entry.status === "loading") {
      if (entry.controller) {
        try {
          entry.controller.abort();
        } catch (_) {
          /* ignore */
        }
      }
      audio.cache.delete(clipId);
    }
  }

  function resetAudioForClip() {
    stopCurrentSource();
    audio.playing = false;
    audio.pausedRange = null;
    audio.range = null;
    audio.lastRange = null;
    audio.position = 0;
  }

  function clipMissingAudioMessage(clip) {
    if (!clip || typeof clip !== "object") return null;
    const errors = Array.isArray(clip.errors) ? clip.errors : [];
    const match = errors.find((err) => {
      if (!err || typeof err !== "object" || typeof err.code !== "string") return false;
      const haystack = `${err.code} ${err.message || ""}`.toLowerCase();
      return /audio/.test(err.code.toLowerCase()) && /(missing|not_found|unreadable|unavailable|not found)/.test(haystack);
    });
    if (match) {
      return `Аудиофайл не найден или недоступен (${match.code}${match.message ? `: ${match.message}` : ""})`;
    }
    const technical = clip.checks && typeof clip.checks === "object" ? clip.checks.technical : null;
    if (technical && technical.status === "error" && typeof technical.reason === "string"
      && /(missing|not found|unavailable)/i.test(technical.reason)) {
      return `Аудиофайл не найден или недоступен (${technical.reason})`;
    }
    return null;
  }

  function startAudioLoad(clipId) {
    if (!clipId) return;
    const missing = clipMissingAudioMessage(state.clip);
    if (missing) {
      audio.cache.set(clipId, {
        status: "error",
        buffer: null,
        errorMessage: missing,
        peaks: null,
        controller: null,
        promise: null,
      });
      updatePlayerUI();
      drawWaveform();
      return;
    }
    const entry = audio.cache.get(clipId);
    if (entry) {
      if (entry.status === "ready") onAudioEntryReady(clipId);
      else if (entry.status === "error") onAudioEntryError(clipId, entry.errorMessage);
      else updatePlayerUI();
      return;
    }
    ensureAudioBuffer(clipId).catch(() => {});
    updatePlayerUI();
  }

  function onAudioEntryReady(clipId) {
    if (state.activeClipId !== clipId) return;
    updatePlayerUI();
    drawWaveform();
    const nextDuration = computeDuration();
    if (Math.abs(nextDuration - state.timelineDuration) > 0.01) {
      renderTimeline();
    } else {
      updatePlayheadUI();
    }
  }

  function onAudioEntryError(clipId, message) {
    if (state.activeClipId !== clipId) return;
    updatePlayerUI();
    drawWaveform();
    announce(`Аудио недоступно: ${message}`);
  }

  function stopCurrentSource() {
    const source = audio.source;
    audio.source = null;
    if (audio.rafId) {
      window.cancelAnimationFrame(audio.rafId);
      audio.rafId = 0;
    }
    if (source) {
      source.onended = null;
      try {
        source.stop();
      } catch (_) {
        /* already stopped */
      }
      try {
        source.disconnect();
      } catch (_) {
        /* already disconnected */
      }
    }
  }

  function startPlaybackLoop() {
    if (audio.rafId) window.cancelAnimationFrame(audio.rafId);
    const loop = () => {
      audio.rafId = 0;
      if (!audio.playing || !audio.range || !audio.source) return;
      const ctx = audio.ctx;
      if (!ctx) return;
      const elapsed = Math.max(0, ctx.currentTime - audio.startedAt);
      const position = Math.min(audio.range.end, audio.range.start + elapsed);
      audio.position = position;
      updatePlayheadUI();
      if (position >= audio.range.end - 0.0005) {
        finishPlayback(audio.range.end);
        return;
      }
      audio.rafId = window.requestAnimationFrame(loop);
    };
    audio.rafId = window.requestAnimationFrame(loop);
  }

  function finishPlayback(endedAt) {
    stopCurrentSource();
    audio.playing = false;
    audio.pausedRange = null;
    audio.range = null;
    const duration = computeDuration();
    const endValue = toFiniteNumber(endedAt);
    audio.position = duration > 0
      ? clamp(endValue === null ? 0 : endValue, 0, duration)
      : Math.max(0, endValue === null ? 0 : endValue);
    updatePlayerUI();
    updatePlayheadUI();
    updateTimelineBands();
    announce("Воспроизведение завершено");
  }

  async function playRange(start, end, options = {}) {
    const clipId = state.activeClipId;
    if (!clipId || !state.clip) return;
    const { kind = "segment", recordLast = true } = options;
    primeAudioContext();
    let buffer;
    try {
      buffer = await ensureAudioBuffer(clipId);
    } catch (err) {
      if (err && err.name !== "AbortError" && state.activeClipId === clipId) {
        updatePlayerUI();
        announce(`Аудио недоступно: ${err.message}`);
      }
      return;
    }
    if (state.activeClipId !== clipId || !state.clip) return;
    let ctx;
    try {
      ctx = getAudioContext();
      if (ctx.state === "suspended") {
        try {
          await ctx.resume();
        } catch (_) {
          /* ignore resume failure */
        }
      }
    } catch (err) {
      announce(`Ошибка воспроизведения: ${err.message}`);
      return;
    }
    if (state.activeClipId !== clipId) return;
    const duration = buffer.duration;
    if (!Number.isFinite(duration) || duration <= 0) {
      announce("Аудиофайл пуст");
      return;
    }
    let rangeStart = clamp(toFiniteNumber(start) ?? 0, 0, duration);
    let rangeEnd = clamp(toFiniteNumber(end) ?? duration, 0, duration);
    if (!(rangeEnd > rangeStart)) {
      if (rangeStart >= duration) rangeStart = Math.max(0, duration - 0.01);
      rangeEnd = Math.min(duration, rangeStart + Math.max(0.01, Math.min(0.05, duration - rangeStart)));
    }
    if (!(rangeEnd > rangeStart)) return;

    stopCurrentSource();
    let source;
    try {
      source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(ctx.destination);
    } catch (err) {
      announce(`Ошибка воспроизведения: ${err.message}`);
      return;
    }
    audio.source = source;
    audio.playing = true;
    audio.pausedRange = null;
    audio.range = { start: rangeStart, end: rangeEnd, kind };
    audio.position = rangeStart;
    if (recordLast) audio.lastRange = { start: rangeStart, end: rangeEnd, kind };
    audio.startedAt = ctx.currentTime;
    const playbackEnd = rangeEnd;
    source.onended = () => {
      if (audio.source === source) finishPlayback(audio.range ? audio.range.end : playbackEnd);
    };
    try {
      source.start(0, rangeStart, playbackEnd - rangeStart);
    } catch (err) {
      stopCurrentSource();
      audio.playing = false;
      audio.range = null;
      updatePlayerUI();
      announce(`Ошибка воспроизведения: ${err.message}`);
      return;
    }
    startPlaybackLoop();
    updatePlayerUI();
    updatePlayheadUI();
    updateTimelineBands();
    announce(kind === "full"
      ? "Воспроизведение целиком"
      : `Воспроизведение участка ${formatSeconds(rangeStart)}–${formatSeconds(rangeEnd)}`);
  }

  function pausePlayback() {
    if (!audio.playing || !audio.range) return;
    const end = audio.range.end;
    const kind = audio.range.kind;
    let position = audio.position;
    if (audio.ctx) {
      const elapsed = Math.max(0, audio.ctx.currentTime - audio.startedAt);
      position = clamp(audio.range.start + elapsed, audio.range.start, end);
    }
    stopCurrentSource();
    audio.playing = false;
    audio.position = position;
    audio.pausedRange = { end, kind };
    audio.range = null;
    updatePlayerUI();
    updatePlayheadUI();
    updateTimelineBands();
    announce(`Пауза на ${formatSeconds(position)}`);
  }

  function togglePlayback() {
    if (!state.clip) return;
    primeAudioContext();
    if (audio.playing) {
      pausePlayback();
      return;
    }
    if (audio.pausedRange && audio.position < audio.pausedRange.end - 0.001) {
      playRange(audio.position, audio.pausedRange.end, {
        kind: audio.pausedRange.kind,
        recordLast: false,
      });
      return;
    }
    if (audio.lastRange) {
      playRange(audio.lastRange.start, audio.lastRange.end, { kind: audio.lastRange.kind });
      return;
    }
    const target = getContextTarget();
    if (target) {
      playRange(target.start, target.end, { kind: "context" });
      return;
    }
    playWhole();
  }

  function playWhole() {
    if (!state.clip) return;
    const duration = computeDuration();
    if (!(duration > 0)) {
      announce("Длительность клипа неизвестна");
      return;
    }
    playRange(0, duration, { kind: "full" });
  }

  function playContext() {
    if (!state.clip) return;
    const target = getContextTarget();
    if (!target) {
      playWhole();
      return;
    }
    playRange(target.start, target.end, { kind: "context" });
  }

  function repeatLast() {
    if (!state.clip || !audio.lastRange) return;
    const last = audio.lastRange;
    playRange(last.start, last.end, { kind: last.kind });
  }

  function seekTo(position) {
    if (!state.clip) return;
    const duration = computeDuration();
    if (!(duration > 0)) return;
    const targetPos = clamp(toFiniteNumber(position) ?? 0, 0, duration);
    if (audio.playing && audio.range) {
      const end = audio.range.end;
      const kind = audio.range.kind;
      if (targetPos >= end - 0.005) {
        stopCurrentSource();
        audio.playing = false;
        audio.range = null;
        audio.pausedRange = null;
        audio.position = targetPos;
        updatePlayerUI();
        updatePlayheadUI();
        updateTimelineBands();
      } else {
        playRange(targetPos, end, { kind, recordLast: false });
      }
      return;
    }
    audio.position = targetPos;
    if (audio.pausedRange && targetPos >= audio.pausedRange.end - 0.001) {
      audio.pausedRange = null;
    }
    updatePlayerUI();
    updatePlayheadUI();
  }

  function seekBy(delta) {
    if (!state.clip) return;
    seekTo(audio.position + delta);
  }

  function computeDuration() {
    const clip = state.clip;
    if (!clip) return 0;
    const entry = state.activeClipId ? audio.cache.get(state.activeClipId) : null;
    if (entry && entry.status === "ready" && entry.buffer && Number.isFinite(entry.buffer.duration) && entry.buffer.duration > 0) {
      return entry.buffer.duration;
    }
    for (const key of ["duration_actual_s", "duration_manifest_s"]) {
      const value = toFiniteNumber(clip[key]);
      if (value !== null && value > 0) return value;
    }
    let maxEnd = 0;
    if (Array.isArray(clip.flags)) {
      for (const flag of clip.flags) {
        const value = toFiniteNumber(flag && flag.end_s);
        if (value !== null && value > maxEnd) maxEnd = value;
      }
    }
    if (state.activeItem) {
      const value = toFiniteNumber(state.activeItem.end_s);
      if (value !== null && value > maxEnd) maxEnd = value;
    }
    return maxEnd > 0 ? maxEnd : 0;
  }

  function getContextPad() {
    if (!dom.contextPadInput) return 0.5;
    const raw = String(dom.contextPadInput.value ?? "").trim();
    if (raw === "") return 0;
    const pad = Number(raw);
    if (!Number.isFinite(pad)) return 0;
    return clamp(pad, 0, 10);
  }

  function getSelectedFlag() {
    if (!state.selectedFlagId || !state.clip || !Array.isArray(state.clip.flags)) return null;
    return state.clip.flags.find((flag) => flag && flag.flag_id === state.selectedFlagId) || null;
  }

  function computeExpandedInterval(start, end) {
    const duration = computeDuration();
    const pad = getContextPad();
    let baseStart = Math.min(start, end);
    let baseEnd = Math.max(start, end);
    baseStart = Math.max(0, baseStart);
    baseEnd = Math.max(0, baseEnd);
    let outStart = baseStart - pad;
    let outEnd = baseEnd + pad;
    if (duration > 0) {
      outStart = clamp(outStart, 0, duration);
      outEnd = clamp(outEnd, 0, duration);
    } else {
      outStart = Math.max(0, outStart);
      outEnd = Math.max(outStart, outEnd);
    }
    return { start: outStart, end: outEnd };
  }

  function getContextTarget() {
    if (!state.clip) return null;
    let base = null;
    let label = "—";
    const flag = getSelectedFlag();
    if (flag) {
      const start = toFiniteNumber(flag.start_s);
      const end = toFiniteNumber(flag.end_s);
      if (start !== null && end !== null) {
        base = { start: Math.min(start, end), end: Math.max(start, end) };
        label = `флаг ${flag.code || "?"}${flag.candidate_defect ? ` (кандидат ${flag.candidate_defect})` : ""} [${flag.flag_id || "—"}]`;
      }
    }
    if (!base && state.activeItem) {
      const start = toFiniteNumber(state.activeItem.start_s);
      const end = toFiniteNumber(state.activeItem.end_s);
      if (start !== null && end !== null) {
        base = { start: Math.min(start, end), end: Math.max(start, end) };
        label = `элемент очереди ${state.activeItem.review_id || "—"}`;
      }
    }
    if (!base) return null;
    const expanded = computeExpandedInterval(base.start, base.end);
    return {
      start: expanded.start,
      end: expanded.end,
      baseStart: base.start,
      baseEnd: base.end,
      pad: getContextPad(),
      label,
    };
  }

  function updatePlayerUI() {
    const entry = state.activeClipId ? audio.cache.get(state.activeClipId) : null;
    const status = entry ? entry.status : "idle";
    const hasError = status === "error";
    if (dom.audioError) {
      dom.audioError.hidden = !hasError;
      if (hasError) dom.audioErrorMessage.textContent = entry.errorMessage || "Аудио недоступно";
    }
    if (dom.audioStatus) {
      dom.audioStatus.textContent = status === "loading"
        ? "Загрузка аудио…"
        : status === "ready"
          ? "Аудио готово"
          : status === "error"
            ? "Аудио недоступно"
            : "Аудио не загружено";
      dom.audioStatus.classList.toggle("is-error", hasError);
    }
    const hasClip = Boolean(state.clip);
    if (dom.playAllButton) dom.playAllButton.disabled = !hasClip || hasError;
    if (dom.playContextButton) dom.playContextButton.disabled = !hasClip || hasError;
    if (dom.repeatButton) dom.repeatButton.disabled = !hasClip || hasError || !audio.lastRange;
    if (dom.audioRetryButton) dom.audioRetryButton.disabled = status === "loading";
    updatePauseButton();
  }

  function updatePauseButton() {
    if (!dom.pauseButton) return;
    const canPause = Boolean(
      state.clip && (audio.playing || (audio.pausedRange && audio.position < audio.pausedRange.end - 0.001)),
    );
    dom.pauseButton.disabled = !canPause;
    dom.pauseButton.textContent = audio.playing ? "Пауза" : "Продолжить";
    dom.pauseButton.setAttribute("aria-pressed", audio.playing ? "true" : "false");
  }

  function updatePlayheadUI() {
    if (!dom.timelineTrack) return;
    const duration = state.timelineDuration > 0 ? state.timelineDuration : computeDuration();
    const position = duration > 0 ? clamp(audio.position, 0, duration) : 0;
    setCssVar(dom.timelineTrack, "--position", duration > 0 ? position / duration : 0);
    const text = `${formatSeconds(position)} / ${formatSeconds(duration)}`;
    if (dom.playerPosition) dom.playerPosition.textContent = text;
    if (dom.timelineReadout) dom.timelineReadout.textContent = text;
    dom.timelineTrack.setAttribute("aria-valuemin", "0");
    dom.timelineTrack.setAttribute("aria-valuemax", duration.toFixed(2));
    dom.timelineTrack.setAttribute("aria-valuenow", position.toFixed(2));
    dom.timelineTrack.setAttribute("aria-valuetext", `${formatSeconds(position)} из ${formatSeconds(duration)}`);
    updatePauseButton();
  }

  function drawWaveform() {
    const canvas = dom.timelineWave;
    if (!canvas || !dom.timelineTrack) return;
    const rect = dom.timelineTrack.getBoundingClientRect();
    const width = Math.max(0, Math.round(rect.width));
    const height = Math.max(0, Math.round(rect.height));
    if (!width || !height) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const pixelWidth = Math.round(width * dpr);
    const pixelHeight = Math.round(height * dpr);
    if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
    if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const entry = state.activeClipId ? audio.cache.get(state.activeClipId) : null;
    if (!entry || entry.status !== "ready" || !entry.peaks || entry.peaks.length === 0) return;
    const peaks = entry.peaks;
    const mid = height / 2;
    const amp = height * 0.42;
    ctx.fillStyle = "rgba(140, 190, 230, 0.22)";
    const count = peaks.length;
    for (let x = 0; x < width; x += 1) {
      const p0 = Math.floor((x / width) * count);
      const p1 = Math.max(p0 + 1, Math.floor(((x + 1) / width) * count));
      let max = 0;
      for (let i = p0; i < p1 && i < count; i += 1) {
        if (peaks[i] > max) max = peaks[i];
      }
      const half = Math.max(0.5, max * amp);
      ctx.fillRect(x, mid - half, 1, half * 2);
    }
  }

  // ------------------------------------------------------------------ //
  //  Timeline rendering
  // ------------------------------------------------------------------ //

  function flagTitle(flag) {
    const parts = [];
    parts.push(`Флаг ${flag.code || "?"}`);
    if (flag.candidate_defect) parts.push(`кандидат ${flag.candidate_defect}`);
    if (flag.severity) parts.push(`severity ${flag.severity}`);
    if (flag.reason) parts.push(flag.reason);
    parts.push(formatInterval(flag.start_s, flag.end_s));
    return parts.join(" · ");
  }

  function setBand(band, start, end, duration) {
    if (!band) return;
    const startNumber = toFiniteNumber(start);
    const endNumber = toFiniteNumber(end);
    if (startNumber === null || endNumber === null || !(duration > 0)) {
      band.hidden = true;
      return;
    }
    const low = clamp(Math.min(startNumber, endNumber), 0, duration);
    const high = clamp(Math.max(startNumber, endNumber), 0, duration);
    band.hidden = false;
    setCssVar(band, "--left", String(low / duration));
    setCssVar(band, "--width", String(Math.max(0, high - low) / duration));
  }

  function updateTimelineBands() {
    if (!state.clip) return;
    const duration = computeDuration();
    const item = state.activeItem;
    setBand(
      dom.timelineItemBand,
      item ? item.start_s : null,
      item ? item.end_s : null,
      duration,
    );
    const target = getContextTarget();
    setBand(
      dom.timelineContextBand,
      target ? target.start : null,
      target ? target.end : null,
      duration,
    );
    const playRange = audio.range;
    setBand(
      dom.timelinePlayBand,
      playRange ? playRange.start : null,
      playRange ? playRange.end : null,
      duration,
    );
  }

  function updateContextReadout() {
    if (!state.clip) {
      if (dom.contextTargetLabel) dom.contextTargetLabel.textContent = "—";
      if (dom.playerRangeReadout) dom.playerRangeReadout.textContent = "";
      return;
    }
    const target = getContextTarget();
    if (target) {
      if (dom.contextTargetLabel) dom.contextTargetLabel.textContent = target.label;
      if (dom.playerRangeReadout) {
        dom.playerRangeReadout.textContent = `±${formatFloat(target.pad)} с → ${formatInterval(target.start, target.end)}`;
      }
    } else {
      if (dom.contextTargetLabel) dom.contextTargetLabel.textContent = "—";
      if (dom.playerRangeReadout) dom.playerRangeReadout.textContent = "целиком";
    }
    updateTimelineBands();
  }

  function updateSelectedFlagUI() {
    document.querySelectorAll(".timeline-flag").forEach((node) => {
      const selected = Boolean(node.dataset.flagId) && node.dataset.flagId === state.selectedFlagId;
      node.classList.toggle("is-selected", selected);
      node.setAttribute("aria-pressed", selected ? "true" : "false");
    });
    document.querySelectorAll(".flag-card").forEach((card) => {
      const selected = Boolean(card.dataset.flagId) && card.dataset.flagId === state.selectedFlagId;
      card.classList.toggle("is-selected", selected);
      const button = card.querySelector(".js-flag-select");
      if (button) {
        button.setAttribute("aria-pressed", selected ? "true" : "false");
        button.textContent = selected ? "Выбран" : "Выбрать";
      }
    });
    updateFormUI();
    updateContextReadout();
  }

  function selectFlag(flagId) {
    if (!state.clip) return;
    state.selectedFlagId = flagId || null;
    updateSelectedFlagUI();
  }

  function renderDefectOverlay() {
    if (!dom.timelineDefects) return;
    clearNode(dom.timelineDefects);
    const duration = state.timelineDuration > 0 ? state.timelineDuration : computeDuration();
    if (!state.clip || !(duration > 0)) return;
    state.form.defects.forEach((defect) => {
      const start = snapNumeric(defect.start);
      const end = snapNumeric(defect.end);
      if (typeof start !== "number" || typeof end !== "number" || start < 0 || end < 0 || end < start) return;
      const low = clamp(start, 0, duration);
      const high = clamp(end, 0, duration);
      const marker = el("div", {
        class: "timeline-defect",
        title: `Дефект ${defect.code || "?"}: ${formatInterval(low, high)}`,
        "aria-hidden": "true",
      }, [el("span", { class: "timeline-defect-code", text: defect.code || "?" })]);
      setCssVar(marker, "--left", String(low / duration));
      setCssVar(marker, "--width", String(Math.max(0, high - low) / duration));
      dom.timelineDefects.append(marker);
    });
  }

  function renderTimelineRuler(duration) {
    if (!dom.timelineRuler) return;
    clearNode(dom.timelineRuler);
    if (!(duration > 0)) return;
    for (let i = 0; i <= 4; i += 1) {
      const fraction = i / 4;
      const tick = el("span", {
        class: `timeline-tick tick-${i}`,
        text: formatSeconds(fraction * duration, 2),
      });
      setCssVar(tick, "--t", String(fraction));
      dom.timelineRuler.append(tick);
    }
  }

  function renderTimeline() {
    if (!state.clip) return;
    const duration = computeDuration();
    state.timelineDuration = duration;
    if (dom.timelineTrack) {
      dom.timelineTrack.setAttribute("aria-valuemin", "0");
      dom.timelineTrack.setAttribute("aria-valuemax", duration.toFixed(2));
    }
    const flags = Array.isArray(state.clip.flags) ? state.clip.flags.filter((flag) => flag && typeof flag === "object") : [];
    const entries = flags.map((flag, index) => ({ flag, index }));
    const laneEnds = [];
    let laneCount = 0;
    const sorted = entries.slice().sort((a, b) => {
      const aStart = toFiniteNumber(a.flag.start_s) ?? 0;
      const bStart = toFiniteNumber(b.flag.start_s) ?? 0;
      if (aStart !== bStart) return aStart - bStart;
      return a.index - b.index;
    });
    for (const entry of sorted) {
      const { flag } = entry;
      const rawStart = toFiniteNumber(flag.start_s);
      const rawEnd = toFiniteNumber(flag.end_s);
      if (rawStart === null || rawEnd === null || !(duration > 0)) {
        entry.lane = 0;
        entry.start = rawStart;
        entry.end = rawEnd;
        continue;
      }
      const start = clamp(Math.min(rawStart, rawEnd), 0, duration);
      const end = clamp(Math.max(rawStart, rawEnd), 0, duration);
      let lane = laneEnds.findIndex((laneEnd) => laneEnd <= start + 1e-9);
      if (lane === -1) {
        lane = laneEnds.length;
        laneEnds.push(end);
      } else {
        laneEnds[lane] = end;
      }
      laneCount = Math.max(laneCount, lane + 1);
      entry.lane = lane;
      entry.start = start;
      entry.end = end;
    }
    if (dom.timelineTrack) setCssVar(dom.timelineTrack, "--lanes", String(Math.max(1, laneCount)));
    if (dom.timelineFlags) {
      clearNode(dom.timelineFlags);
      for (const entry of sorted) {
        const { flag } = entry;
        const selected = Boolean(flag.flag_id) && flag.flag_id === state.selectedFlagId;
        const start = toFiniteNumber(entry.start);
        const end = toFiniteNumber(entry.end);
        const button = el("button", {
          type: "button",
          class: `timeline-flag flag-${safeClass(flag.check)} sev-${safeClass(flag.severity)}${selected ? " is-selected" : ""}`,
          dataset: { flagId: flag.flag_id || "" },
          title: flagTitle(flag),
          "aria-label": `Флаг ${flag.code || "?"}${flag.candidate_defect ? `, кандидат ${flag.candidate_defect}` : ""}: ${flag.reason || ""}. Интервал ${formatInterval(flag.start_s, flag.end_s)}. ${selected ? "Снять выбор" : "Выбрать флаг"}`,
          "aria-pressed": selected ? "true" : "false",
        }, [flag.candidate_defect || flag.code || "?"]);
        if (duration > 0 && start !== null && end !== null) {
          setCssVar(button, "--left", String(clamp(start, 0, duration) / duration));
          setCssVar(button, "--width", String(Math.max(0, clamp(end, 0, duration) - clamp(start, 0, duration)) / duration));
          setCssVar(button, "--lane", String(entry.lane || 0));
        } else {
          button.hidden = true;
        }
        dom.timelineFlags.append(button);
      }
    }
    renderDefectOverlay();
    renderTimelineRuler(duration);
    updateContextReadout();
    updatePlayheadUI();
    drawWaveform();
    window.requestAnimationFrame(() => {
      if (state.clip) drawWaveform();
    });
  }

  // ------------------------------------------------------------------ //
  //  Decision form helpers
  // ------------------------------------------------------------------ //

  function snapNumeric(value) {
    const raw = String(value ?? "").trim();
    if (raw === "") return null;
    const number = Number(raw);
    return Number.isFinite(number) ? round(number, 6) : `raw:${raw}`;
  }

  function snapshotForm() {
    return JSON.stringify({
      verdict: state.form.verdict || "",
      defects: state.form.defects.map((defect) => ({
        code: defect.code || "",
        start: snapNumeric(defect.start),
        end: snapNumeric(defect.end),
      })),
      comment: state.form.comment || "",
      reviewer: String(state.form.reviewer || "").trim(),
    });
  }

  function snapshotFromEvent(event) {
    if (!event || typeof event !== "object") {
      return JSON.stringify({ verdict: "", defects: [], comment: "", reviewer: "local" });
    }
    return JSON.stringify({
      verdict: typeof event.verdict === "string" ? event.verdict : "",
      defects: Array.isArray(event.defects)
        ? event.defects.map((defect) => ({
          code: defect && typeof defect.code === "string" ? defect.code : "",
          start: snapNumeric(defect ? defect.start_s : null),
          end: snapNumeric(defect ? defect.end_s : null),
        }))
        : [],
      comment: typeof event.comment === "string" ? event.comment : "",
      reviewer: typeof event.reviewer === "string" ? event.reviewer.trim() : "",
    });
  }

  function formFromEvent(event) {
    if (!event || typeof event !== "object") {
      return { verdict: "", defects: [], comment: "", reviewer: "local" };
    }
    const defects = Array.isArray(event.defects)
      ? event.defects
        .filter((defect) => defect && typeof defect === "object")
        .map((defect) => ({
          code: DEFECT_CODES.includes(defect.code) ? defect.code : "A",
          start: formatInputNumber(defect.start_s),
          end: formatInputNumber(defect.end_s),
        }))
        .filter((defect) => defect.start !== "" && defect.end !== "")
      : [];
    return {
      verdict: VERDICTS.includes(event.verdict) ? event.verdict : "",
      defects,
      comment: typeof event.comment === "string" ? event.comment : "",
      reviewer: typeof event.reviewer === "string" && event.reviewer.trim() ? event.reviewer : "local",
    };
  }

  function isDirty() {
    if (!state.clip) return false;
    return snapshotForm() !== state.baseline;
  }

  function isReadOnly() {
    return Boolean(state.readOnlyQueue || state.readOnlyRun || state.readOnlyClip);
  }

  function getExpectedRevision() {
    if (state.decisions && Number.isInteger(state.decisions.revision)) return state.decisions.revision;
    if (state.clipData && Number.isInteger(state.clipData.decision_revision)) return state.clipData.decision_revision;
    return 0;
  }

  function currentReviewId() {
    const clipId = state.clip && state.clip.clip_id ? state.clip.clip_id : "";
    if (state.activeItem && state.activeItem.clip_id === clipId && typeof state.activeItem.review_id === "string" && state.activeItem.review_id.trim()) {
      return state.activeItem.review_id;
    }
    if (state.clipData && Array.isArray(state.clipData.review_items)) {
      const match = state.clipData.review_items.find((item) => item && typeof item.review_id === "string" && item.review_id.trim());
      if (match) return match.review_id;
    }
    return `manual:${clipId}`.slice(0, 256);
  }

  function getDecisionEntry(clipId) {
    return clipId ? state.decisionByClip.get(clipId) || null : null;
  }

  function newEventId() {
    const cryptoObj = window.crypto;
    if (cryptoObj && typeof cryptoObj.randomUUID === "function") {
      try {
        return cryptoObj.randomUUID();
      } catch (_) {
        /* fall through */
      }
    }
    const bytes = new Uint8Array(16);
    if (cryptoObj && typeof cryptoObj.getRandomValues === "function") {
      cryptoObj.getRandomValues(bytes);
    } else {
      for (let i = 0; i < bytes.length; i += 1) bytes[i] = Math.floor(Math.random() * 256);
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0"));
    return `${hex.slice(0, 4).join("")}-${hex.slice(4, 6).join("")}-${hex.slice(6, 8).join("")}-${hex.slice(8, 10).join("")}-${hex.slice(10, 16).join("")}`;
  }

  function updateCommentCount() {
    if (!dom.commentCount) return;
    const length = String(state.form.comment || "").length;
    dom.commentCount.textContent = `${length} символов`;
  }

  function updateFormMeta() {
    if (dom.formReviewId && state.clip) {
      dom.formReviewId.textContent = `review_id: ${currentReviewId()} · база ревизии: ${getExpectedRevision()}`;
    }
    if (dom.decisionRevisionInfo) {
      const revision = state.decisions && Number.isInteger(state.decisions.revision) ? state.decisions.revision : 0;
      dom.decisionRevisionInfo.textContent = `ревизия ${revision}`;
    }
    if (dom.decisionSubtitle) {
      dom.decisionSubtitle.textContent = state.clip ? String(state.clip.clip_id || "") : "Выберите клип";
    }
  }

  function setSaveStatus(text, kind = "") {
    if (!dom.saveStatus) return;
    dom.saveStatus.textContent = text;
    dom.saveStatus.classList.remove("is-error", "is-success", "is-saving", "is-info");
    if (kind) dom.saveStatus.classList.add(`is-${kind}`);
  }

  function updateDefectActionButtons() {
    const readOnly = isReadOnly();
    const hasClip = Boolean(state.clip && state.clipData);
    const busy = readOnly || !hasClip || state.saving;
    if (dom.addDefectButton) dom.addDefectButton.disabled = busy;
    if (dom.defectFromFlagButton) dom.defectFromFlagButton.disabled = busy || !getSelectedFlag();
    if (dom.defectFromPositionButton) dom.defectFromPositionButton.disabled = busy;
    document.querySelectorAll(".js-add-defect-from-flag").forEach((button) => {
      button.disabled = busy;
    });
  }

  function updateFormUI() {
    const readOnly = isReadOnly();
    const hasClip = Boolean(state.clip && state.clipData);
    if (dom.readonlyBanner) dom.readonlyBanner.hidden = !(hasClip && readOnly);
    if (dom.decisionFieldset) dom.decisionFieldset.disabled = readOnly || !hasClip;
    const dirty = hasClip && isDirty();
    if (dom.dirtyIndicator) dom.dirtyIndicator.hidden = !(dirty && !readOnly);
    if (dom.saveButton) {
      dom.saveButton.disabled = !hasClip || readOnly || state.saving || !dirty;
      dom.saveButton.textContent = state.saving
        ? "Сохранение…"
        : state.decisions && state.decisions.latest
          ? "Сохранить новую ревизию"
          : "Сохранить решение";
    }
    updateDefectActionButtons();
    if (dom.decisionComment) dom.decisionComment.disabled = readOnly || !hasClip || state.saving;
    if (dom.decisionReviewer) dom.decisionReviewer.disabled = readOnly || !hasClip || state.saving;
    document.querySelectorAll('.verdict-option input[name="verdict"]').forEach((input) => {
      input.disabled = readOnly || !hasClip || state.saving;
    });
  }

  function renderDefectsList() {
    if (!dom.defectsList) return;
    clearNode(dom.defectsList);
    if (!state.form.defects.length) {
      dom.defectsList.append(el("p", { class: "muted small defects-empty" }, ["Дефекты не отмечены."]));
      if (dom.defectsError) dom.defectsError.hidden = true;
      return;
    }
    dom.defectsList.append(el("div", { class: "defect-row defect-header", "aria-hidden": "true" }, [
      el("span", { text: "Код" }),
      el("span", { text: "Начало, с" }),
      el("span", { text: "Конец, с" }),
      el("span", { text: "" }),
    ]));
    state.form.defects.forEach((defect, index) => {
      const codeSelect = el("select", {
        class: "defect-code",
        name: `defect_code_${index + 1}`,
        "aria-label": `Код дефекта ${index + 1}`,
      }, DEFECT_CODES.map((code) => el("option", { value: code, text: `${code} — ${DEFECT_LABELS[code]}` })));
      codeSelect.value = DEFECT_CODES.includes(defect.code) ? defect.code : "A";
      const startInput = el("input", {
        type: "number",
        class: "defect-start",
        name: `defect_start_${index + 1}`,
        step: "any",
        min: "0",
        inputmode: "decimal",
        "aria-label": `Начало дефекта ${index + 1}, секунды`,
      });
      startInput.value = defect.start ?? "";
      const endInput = el("input", {
        type: "number",
        class: "defect-end",
        name: `defect_end_${index + 1}`,
        step: "any",
        min: "0",
        inputmode: "decimal",
        "aria-label": `Конец дефекта ${index + 1}, секунды`,
      });
      endInput.value = defect.end ?? "";

      codeSelect.addEventListener("change", () => {
        defect.code = codeSelect.value;
        onFormChanged();
      });
      startInput.addEventListener("input", () => {
        defect.start = startInput.value;
        startInput.classList.remove("is-invalid");
        startInput.removeAttribute("aria-invalid");
        onFormChanged();
      });
      endInput.addEventListener("input", () => {
        defect.end = endInput.value;
        endInput.classList.remove("is-invalid");
        endInput.removeAttribute("aria-invalid");
        onFormChanged();
      });
      const removeButton = el("button", {
        type: "button",
        class: "btn btn-small btn-quiet defect-remove",
        "aria-label": `Удалить дефект ${index + 1}`,
        title: "Удалить дефект",
      }, ["Удалить"]);
      removeButton.addEventListener("click", () => {
        state.form.defects.splice(index, 1);
        renderDefectsList();
        onFormChanged();
      });
      dom.defectsList.append(el("div", {
        class: "defect-row",
        dataset: { defectIndex: String(index) },
      }, [codeSelect, startInput, endInput, removeButton]));
    });
  }

  function parseDefects() {
    const errors = [];
    const defects = [];
    let firstInvalid = null;
    if (dom.defectsList) {
      dom.defectsList.querySelectorAll(".defect-row[data-defect-index]").forEach((row) => {
        row.classList.remove("is-invalid");
        row.querySelectorAll("input, select").forEach((input) => {
          input.classList.remove("is-invalid");
          input.removeAttribute("aria-invalid");
        });
      });
    }
    state.form.defects.forEach((defect, index) => {
      const code = DEFECT_CODES.includes(defect.code) ? defect.code : null;
      const startRaw = String(defect.start ?? "").trim();
      const endRaw = String(defect.end ?? "").trim();
      const start = startRaw === "" ? NaN : Number(startRaw);
      const end = endRaw === "" ? NaN : Number(endRaw);
      const rowErrors = [];
      if (!code) rowErrors.push("код должен быть A, B, F или H");
      const startOk = Number.isFinite(start) && start >= 0;
      const endOk = Number.isFinite(end) && end >= 0;
      if (!startOk) rowErrors.push("начало — число ≥ 0");
      if (!endOk) rowErrors.push("конец — число ≥ 0");
      if (startOk && endOk && end < start) rowErrors.push("конец должен быть ≥ начала");
      const row = dom.defectsList
        ? dom.defectsList.querySelector(`.defect-row[data-defect-index="${index}"]`)
        : null;
      if (rowErrors.length) {
        errors.push(`Дефект ${index + 1}: ${rowErrors.join("; ")}.`);
        if (row) {
          row.classList.add("is-invalid");
          if (!code) {
            const select = row.querySelector(".defect-code");
            if (select) {
              select.setAttribute("aria-invalid", "true");
              if (!firstInvalid) firstInvalid = select;
            }
          }
          const startInput = row.querySelector(".defect-start");
          const endInput = row.querySelector(".defect-end");
          if (!startOk || (startOk && endOk && end < start)) {
            if (startInput) {
              startInput.classList.add("is-invalid");
              startInput.setAttribute("aria-invalid", "true");
              if (!firstInvalid) firstInvalid = startInput;
            }
          }
          if (!endOk || (startOk && endOk && end < start)) {
            if (endInput) {
              endInput.classList.add("is-invalid");
              endInput.setAttribute("aria-invalid", "true");
              if (!firstInvalid) firstInvalid = endInput;
            }
          }
        }
      } else {
        defects.push({ code, start_s: round(start, 6), end_s: round(end, 6) });
      }
    });
    return { defects, errors, firstInvalid };
  }

  function validateForSave() {
    if (!state.clip || !state.clipData) return { ok: false, message: "Клип не загружен.", focus: null };
    if (!VERDICTS.includes(state.form.verdict)) {
      return { ok: false, message: "Выберите вердикт (или нажмите 1–5).", focus: $("verdict-keep") };
    }
    const parsed = parseDefects();
    if (parsed.errors.length) {
      if (dom.defectsError) {
        dom.defectsError.textContent = parsed.errors.join(" ");
        dom.defectsError.hidden = false;
      }
      return { ok: false, message: "Проверьте список дефектов.", focus: parsed.firstInvalid || dom.addDefectButton, defectsOnly: true };
    }
    const reviewer = String(state.form.reviewer || "").trim();
    if (!reviewer) return { ok: false, message: "Укажите reviewer (непустая строка).", focus: dom.decisionReviewer };
    if (reviewer.length > 128) return { ok: false, message: "Reviewer не должен превышать 128 символов.", focus: dom.decisionReviewer };
    const clip = state.clip;
    const wavSha = typeof clip.wav_sha256 === "string" && clip.wav_sha256
      ? clip.wav_sha256
      : (typeof clip.manifest_wav_sha256 === "string" ? clip.manifest_wav_sha256 : "");
    if (!/^[0-9a-f]{64}$/.test(wavSha)) {
      return { ok: false, message: "В данных клипа нет корректного wav_sha256 — сохранение невозможно.", focus: null };
    }
    const reviewId = currentReviewId();
    if (!reviewId || reviewId.length > 256) {
      return { ok: false, message: "Не удалось определить review_id (нужна непустая строка ≤ 256 символов).", focus: null };
    }
    const expectedRevision = getExpectedRevision();
    if (!Number.isInteger(expectedRevision) || expectedRevision < 0) {
      return { ok: false, message: "Некорректная база ревизии — обновите клип.", focus: null };
    }
    return {
      ok: true,
      payload: {
        review_id: reviewId,
        clip_id: clip.clip_id,
        wav_sha256: wavSha,
        text_sha256: clip.text_sha256 ?? null,
        expected_revision: expectedRevision,
        verdict: state.form.verdict,
        defects: parsed.defects,
        comment: String(state.form.comment ?? ""),
        reviewer,
      },
    };
  }

  function onFormChanged() {
    if (dom.formError) {
      dom.formError.hidden = true;
      dom.formError.textContent = "";
    }
    if (dom.defectsError) {
      dom.defectsError.hidden = true;
      dom.defectsError.textContent = "";
    }
    renderDefectOverlay();
    updateFormUI();
    updateCommentCount();
    updateFormMeta();
    if (isReadOnly() || state.saving) return;
    if (isDirty()) setSaveStatus("Есть несохранённые изменения", "info");
    else setSaveStatus(state.decisions && state.decisions.latest ? "Изменений нет" : "Решение ещё не сохранено", "");
  }

  // Lightweight path for comment/reviewer input: only touches count, dirty indicator,
  // save button and status; no defect overlay rebuild or form meta/UI re-scan.
  function onTextFormChanged({ updateCount = false } = {}) {
    if (dom.formError && !dom.formError.hidden) {
      dom.formError.hidden = true;
      dom.formError.textContent = "";
    }
    if (dom.defectsError && !dom.defectsError.hidden) {
      dom.defectsError.hidden = true;
      dom.defectsError.textContent = "";
    }
    if (updateCount) updateCommentCount();
    const readOnly = isReadOnly();
    const hasClip = Boolean(state.clip && state.clipData);
    const dirty = hasClip && isDirty();
    if (dom.dirtyIndicator) dom.dirtyIndicator.hidden = !(dirty && !readOnly);
    if (dom.saveButton) dom.saveButton.disabled = !hasClip || readOnly || state.saving || !dirty;
    if (readOnly || state.saving) return;
    if (dirty) setSaveStatus("Есть несохранённые изменения", "info");
    else setSaveStatus(state.decisions && state.decisions.latest ? "Изменений нет" : "Решение ещё не сохранено", "");
  }

  function fillDecisionForm() {
    document.querySelectorAll('.verdict-option input[name="verdict"]').forEach((input) => {
      input.checked = input.value === state.form.verdict;
    });
    if (dom.decisionComment) dom.decisionComment.value = state.form.comment || "";
    if (dom.decisionReviewer) dom.decisionReviewer.value = state.form.reviewer || "";
    renderDefectsList();
    updateCommentCount();
    updateFormMeta();
    updateFormUI();
  }

  function renderFlagCard(flag) {
    const flagId = typeof flag.flag_id === "string" ? flag.flag_id : "";
    const selected = Boolean(flagId) && flagId === state.selectedFlagId;
    const card = el("article", {
      class: `flag-card check-${safeClass(flag.check)} sev-${safeClass(flag.severity)}${selected ? " is-selected" : ""}`,
      dataset: { flagId },
      "aria-label": `Флаг ${flag.code || "?"}`,
    });
    const head = el("div", { class: "flag-card-head" }, [
      el("span", { class: `severity-chip sev-${safeClass(flag.severity)}`, text: `severity: ${flag.severity || "—"}` }),
      el("span", { class: "check-chip", text: flag.check || "—" }),
      el("span", { class: "mono flag-code", text: flag.code || "—" }),
      flag.candidate_defect
        ? el("span", {
          class: "badge candidate-badge",
          text: `кандидат: ${flag.candidate_defect}`,
          title: "Гипотеза до прослушивания, не подтверждённый дефект",
        })
        : null,
    ]);
    card.append(head);
    if (flag.reason) card.append(el("p", { class: "flag-reason", text: String(flag.reason) }));

    const meta = el("dl", { class: "flag-meta" });
    const addMeta = (label, value) => {
      if (value === null || value === undefined || value === "") return;
      meta.append(el("div", { class: "flag-meta-item" }, [
        el("dt", { text: label }),
        el("dd", { class: "mono", text: String(value) }),
      ]));
    };
    addMeta("Интервал", formatInterval(flag.start_s, flag.end_s));
    addMeta("Метрика", flag.metric);
    if (flag.value !== null && flag.value !== undefined) {
      addMeta("Значение", `${fmtNum(flag.value)}${flag.unit ? ` ${flag.unit}` : ""}`);
    }
    if (flag.threshold_id || (flag.threshold_value !== null && flag.threshold_value !== undefined)) {
      const threshold = `${flag.threshold_id || ""}${flag.threshold_value !== null && flag.threshold_value !== undefined ? `${flag.threshold_id ? " = " : ""}${fmtNum(flag.threshold_value)}` : ""}`;
      addMeta("Порог", threshold);
    }
    addMeta("flag_id", flag.flag_id);
    if (meta.childElementCount) card.append(meta);

    if (flag.details && typeof flag.details === "object" && !Array.isArray(flag.details) && Object.keys(flag.details).length) {
      const details = el("details", { class: "flag-details" }, [el("summary", { text: "Детали" })]);
      const detailList = el("dl", { class: "flag-meta" });
      for (const [key, value] of Object.entries(flag.details)) {
        detailList.append(el("div", { class: "flag-meta-item" }, [
          el("dt", { text: key }),
          el("dd", { class: "mono", text: formatAnyValue(value) }),
        ]));
      }
      details.append(detailList);
      card.append(details);
    }

    const actions = el("div", { class: "flag-actions" });
    const selectButton = el("button", {
      type: "button",
      class: "btn btn-small js-flag-select",
      "aria-pressed": selected ? "true" : "false",
    }, [selected ? "Выбран" : "Выбрать"]);
    selectButton.addEventListener("click", () => {
      selectFlag(flagId && state.selectedFlagId === flagId ? null : flagId);
    });
    const listenButton = el("button", {
      type: "button",
      class: "btn btn-small",
    }, ["Слушать с контекстом"]);
    listenButton.addEventListener("click", () => {
      const start = toFiniteNumber(flag.start_s);
      const end = toFiniteNumber(flag.end_s);
      if (start === null || end === null) return;
      if (flagId && state.selectedFlagId !== flagId) {
        state.selectedFlagId = flagId;
        updateSelectedFlagUI();
      }
      const expanded = computeExpandedInterval(start, end);
      playRange(expanded.start, expanded.end, { kind: "context" });
    });
    const defectButton = el("button", {
      type: "button",
      class: "btn btn-small js-add-defect-from-flag",
    }, ["В дефекты"]);
    defectButton.addEventListener("click", () => {
      addDefectFromFlag(flag);
    });
    actions.append(selectButton, listenButton, defectButton);
    card.append(actions);
    return card;
  }

  function renderFlags() {
    const flags = Array.isArray(state.clip && state.clip.flags)
      ? state.clip.flags.filter((flag) => flag && typeof flag === "object")
      : [];
    if (dom.flagsCount) dom.flagsCount.textContent = String(flags.length);
    if (!dom.flagsList) return;
    clearNode(dom.flagsList);
    if (!flags.length) {
      dom.flagsList.append(el("p", { class: "muted flags-empty" }, [
        "Флагов нет — проверьте клип на пропущенные дефекты.",
      ]));
      updateDefectActionButtons();
      return;
    }
    for (const flag of flags) dom.flagsList.append(renderFlagCard(flag));
    updateDefectActionButtons();
  }

  function addDefectFromFlag(flag) {
    if (!flag || isReadOnly() || state.saving) return;
    const start = toFiniteNumber(flag.start_s);
    const end = toFiniteNumber(flag.end_s);
    if (start === null || end === null) return;
    const code = DEFECT_CODES.includes(flag.candidate_defect) ? flag.candidate_defect : "A";
    const startValue = round(Math.min(start, end), 6);
    const endValue = round(Math.max(start, end), 6);
    const duplicate = state.form.defects.some((defect) => defect.code === code
      && snapNumeric(defect.start) === startValue
      && snapNumeric(defect.end) === endValue);
    if (duplicate) {
      announce("Такой дефект уже добавлен");
      return;
    }
    state.form.defects.push({
      code,
      start: formatInputNumber(startValue),
      end: formatInputNumber(endValue),
    });
    renderDefectsList();
    onFormChanged();
    announce(`Дефект ${code} добавлен из флага ${flag.flag_id || flag.code || ""}`.trim());
  }

  function addDefectAtPosition() {
    if (!state.clip || isReadOnly() || state.saving) return;
    const pos = round(clamp(audio.position || 0, 0, computeDuration() || Math.max(0, audio.position || 0)), 2);
    const flag = getSelectedFlag();
    const code = flag && DEFECT_CODES.includes(flag.candidate_defect) ? flag.candidate_defect : "A";
    state.form.defects.push({
      code,
      start: formatInputNumber(pos),
      end: formatInputNumber(pos),
    });
    renderDefectsList();
    onFormChanged();
    announce(`Дефект ${code} отмечен на ${formatSeconds(pos)} (точка; расширьте конец при необходимости)`);
  }

  function renderClipMeta(clip) {
    if (!dom.clipHeading) return;
    dom.clipHeading.textContent = clip.clip_id || "—";
    dom.clipHeading.title = clip.clip_id || "";
    if (dom.clipMeta) {
      clearNode(dom.clipMeta);
      const add = (text, className, title) => {
        if (!text) return;
        dom.clipMeta.append(el("span", { class: `badge ${className || ""}`.trim(), text: String(text), title: title || "" }));
      };
      if (clip.source) add(clip.source, `source-${safeClass(clip.source)}`, "Источник");
      if (clip.split) add(`split: ${clip.split}`, "", "split");
      if (clip.pool) add(`pool: ${clip.pool}`, "", "pool");
      if (clip.phrase_id) add(`phrase: ${clip.phrase_id}`, "mono", "phrase_id");
      if (clip.take !== null && clip.take !== undefined) add(`take: ${clip.take}`, "", "take");
      if (clip.audio) add(String(clip.audio), "mono", "Путь аудио в манифесте");
    }
    const actual = toFiniteNumber(clip.duration_actual_s);
    const manifest = toFiniteNumber(clip.duration_manifest_s);
    const main = actual !== null && actual > 0 ? actual : manifest;
    if (dom.clipDuration) dom.clipDuration.textContent = main !== null ? formatSeconds(main) : "—";
    if (dom.clipDurationNote) {
      let note = "";
      if (actual !== null && manifest !== null) {
        note = Math.abs(actual - manifest) > 0.0005
          ? `манифест: ${formatSeconds(manifest)}`
          : "факт = манифест";
      } else if (actual === null && manifest !== null) {
        note = "фактическая длительность неизвестна (манифест)";
      } else if (actual !== null && manifest === null) {
        note = "фактическая длительность";
      }
      dom.clipDurationNote.textContent = note;
    }
    if (dom.clipText) {
      dom.clipText.textContent = typeof clip.text === "string" ? clip.text : "—";
    }
    if (dom.clipTextSha) {
      if (typeof clip.text_sha256 === "string" && clip.text_sha256) {
        dom.clipTextSha.textContent = `text_sha256: ${clip.text_sha256.slice(0, 12)}…`;
        dom.clipTextSha.title = clip.text_sha256;
      } else {
        dom.clipTextSha.textContent = "text_sha256: —";
        dom.clipTextSha.removeAttribute("title");
      }
    }
  }

  function renderChecks() {
    if (!dom.checksList) return;
    clearNode(dom.checksList);
    const checks = state.clip && state.clip.checks && typeof state.clip.checks === "object" && !Array.isArray(state.clip.checks)
      ? state.clip.checks
      : {};
    const keys = [];
    for (const key of ["technical", "duplicates", "text"]) {
      if (Object.prototype.hasOwnProperty.call(checks, key) || Object.keys(checks).length === 0) keys.push(key);
    }
    for (const key of Object.keys(checks)) {
      if (!keys.includes(key)) keys.push(key);
    }
    for (const key of keys) {
      const check = checks[key] && typeof checks[key] === "object" ? checks[key] : null;
      const status = check && typeof check.status === "string" ? check.status : null;
      const card = el("div", { class: "check-card" }, [
        el("div", { class: "check-head" }, [
          el("span", { class: "check-name", text: CHECK_LABELS[key] || key }),
          el("span", {
            class: `status-chip status-${safeClass(status || "missing")}`,
            text: status ? (STATUS_LABELS[status] || status) : "нет данных",
          }),
        ]),
      ]);
      if (check && check.reason) {
        card.append(el("p", { class: "check-reason small", text: String(check.reason) }));
      }
      if (!check) {
        card.append(el("p", { class: "small muted", text: "Проверка не выполнялась или данные отсутствуют." }));
      }
      dom.checksList.append(card);
    }
  }

  function renderErrors() {
    if (!dom.clipErrorsSection || !dom.clipErrors) return;
    const errors = Array.isArray(state.clip && state.clip.errors)
      ? state.clip.errors.filter((err) => err && typeof err === "object")
      : [];
    dom.clipErrorsSection.hidden = errors.length === 0;
    clearNode(dom.clipErrors);
    for (const err of errors) {
      dom.clipErrors.append(el("li", { class: "error-item" }, [
        el("span", { class: "mono small", text: `${err.stage || "?"} / ${err.code || "?"}` }),
        " ",
        el("span", { text: err.message || "" }),
      ]));
    }
  }

  function renderMetrics() {
    if (!dom.metricsContent) return;
    clearNode(dom.metricsContent);
    const checks = state.clip && state.clip.checks && typeof state.clip.checks === "object" && !Array.isArray(state.clip.checks)
      ? state.clip.checks
      : {};
    const keys = Object.keys(checks);
    if (!keys.length) {
      dom.metricsContent.append(el("p", { class: "muted small", text: "Метрик нет." }));
      return;
    }
    for (const key of keys) {
      const check = checks[key] && typeof checks[key] === "object" ? checks[key] : {};
      const block = el("div", { class: "metric-block" }, [
        el("h4", { text: CHECK_LABELS[key] || key }),
      ]);
      const metrics = check.metrics && typeof check.metrics === "object" && !Array.isArray(check.metrics)
        ? check.metrics
        : {};
      const entries = Object.entries(metrics);
      if (!entries.length) {
        block.append(el("p", { class: "muted small", text: "Нет значений метрик." }));
      } else {
        const grid = el("dl", { class: "metric-grid" });
        for (const [name, value] of entries) {
          if (value !== null && typeof value === "object") continue;
          grid.append(el("div", { class: "metric-item" }, [
            el("dt", { class: "mono", text: name }),
            el("dd", { class: "mono", text: formatAnyValue(value) }),
          ]));
        }
        block.append(grid);
      }
      dom.metricsContent.append(block);
    }
  }

  function renderDecisionEvent(event, { latest = false } = {}) {
    const card = el("article", { class: `decision-event${latest ? " is-latest" : ""}` });
    const head = el("div", { class: "decision-event-head" }, [
      el("span", {
        class: `verdict-badge verdict-${safeClass(event.verdict)}`,
        text: event.verdict || "—",
      }),
      el("span", { class: "mono small muted", text: `ревизия ${event.revision ?? "?"}` }),
      event.reviewer ? el("span", { class: "small muted", text: `reviewer: ${event.reviewer}` }) : null,
    ]);
    card.append(head);
    card.append(el("div", { class: "small muted", text: formatDateTime(event.created_at) }));
    const defects = Array.isArray(event.defects) ? event.defects.filter((defect) => defect && typeof defect === "object") : [];
    if (defects.length) {
      const list = el("ul", { class: "defect-chip-list" });
      for (const defect of defects) {
        list.append(el("li", { class: "defect-chip" }, [
          el("span", { class: "mono", text: defect.code || "?" }),
          ` ${formatInterval(defect.start_s, defect.end_s)}`,
        ]));
      }
      card.append(list);
    } else {
      card.append(el("p", { class: "small muted", text: "Подтверждённых дефектов нет." }));
    }
    if (event.comment) card.append(el("p", { class: "decision-comment", text: event.comment }));
    if (event.event_id) card.append(el("p", { class: "mono small muted event-id", text: `event_id: ${event.event_id}` }));
    return card;
  }

  function renderDecisionInfo() {
    const decisions = state.decisions;
    const revision = decisions && Number.isInteger(decisions.revision) ? decisions.revision : 0;
    if (dom.decisionRevisionInfo) dom.decisionRevisionInfo.textContent = `ревизия ${revision}`;
    if (dom.existingDecision) {
      clearNode(dom.existingDecision);
      const latest = decisions ? decisions.latest : null;
      if (!latest) {
        dom.existingDecision.append(el("p", { class: "muted" }, ["Решений по этому клипу ещё нет."]));
      } else {
        dom.existingDecision.append(renderDecisionEvent(latest, { latest: true }));
      }
    }
    const history = decisions && Array.isArray(decisions.history) ? decisions.history : [];
    if (dom.historyCount) dom.historyCount.textContent = String(history.length);
    if (dom.decisionHistory) {
      clearNode(dom.decisionHistory);
      if (!history.length) {
        dom.decisionHistory.append(el("p", { class: "muted small" }, ["История пуста."]));
      } else {
        for (const event of history.slice().reverse()) {
          if (event && typeof event === "object") {
            dom.decisionHistory.append(renderDecisionEvent(event));
          }
        }
      }
    }
    updateFormMeta();
  }

  // ------------------------------------------------------------------ //
  //  Queue rendering & filters
  // ------------------------------------------------------------------ //

  function applyDecisionBadge(node, entry) {
    if (!node) return;
    clearNode(node);
    node.classList.remove("is-loading", "is-error", "unreviewed", "verdict-keep", "verdict-review", "verdict-fix_text", "verdict-regenerate", "verdict-exclude_candidate");
    if (!entry) {
      node.textContent = "…";
      node.classList.add("is-loading");
      node.title = "Статус решения загружается";
      return;
    }
    if (entry.status === "loading") {
      node.textContent = "…";
      node.classList.add("is-loading");
      node.title = "Статус решения загружается";
      return;
    }
    if (entry.status === "error") {
      node.textContent = "?";
      node.classList.add("is-error");
      node.title = `Решение недоступно: ${entry.errorMessage || (entry.error && entry.error.message) || "ошибка"}`;
      return;
    }
    if (entry.latest && VERDICTS.includes(entry.latest.verdict)) {
      node.textContent = entry.latest.verdict;
      node.classList.add(`verdict-${safeClass(entry.latest.verdict)}`);
      node.title = `Ревизия ${entry.revision}: ${VERDICT_LABELS[entry.latest.verdict] || entry.latest.verdict}`;
      return;
    }
    node.textContent = "без решения";
    node.classList.add("unreviewed");
    node.title = "Решение ещё не записано";
  }

  function renderQueueItem(item) {
    const decision = el("span", { class: "queue-item-decision js-item-decision" });
    applyDecisionBadge(decision, getDecisionEntry(item.clip_id));
    const queueName = state.queues[String(item.queue)] || item.queue_name || QUEUE_FALLBACK_NAMES[item.queue] || "";
    const top = el("span", { class: "queue-item-top" }, [
      el("span", { class: "queue-badge", text: `#${item.queue ?? "?"} ${queueName}`.trim() }),
      el("span", {
        class: `priority-chip priority-${safeClass(item.priority)}`,
        text: `P${item.priority ?? "?"}`,
        title: `Приоритет: ${PRIORITY_LABELS[item.priority] || item.priority || "—"}`,
      }),
      decision,
    ]);
    const metaParts = [];
    if (item.source) metaParts.push(String(item.source));
    if (item.split) metaParts.push(`split ${item.split}`);
    if (item.pool) metaParts.push(`pool ${item.pool}`);
    metaParts.push(formatInterval(item.start_s, item.end_s));
    if (Array.isArray(item.flag_ids) && item.flag_ids.length) metaParts.push(`флагов: ${item.flag_ids.length}`);
    if (item.candidate_defect) metaParts.push(`кандидат: ${item.candidate_defect}`);
    const card = el("button", {
      type: "button",
      class: "queue-item",
      dataset: { uid: String(item._uid), clipId: item.clip_id || "" },
      "aria-current": state.activeItem && state.activeItem._uid === item._uid ? "true" : "false",
    }, [
      top,
      el("span", { class: "queue-item-id mono", text: item.clip_id || "—" }),
      el("span", { class: "queue-item-meta", text: metaParts.join(" · ") }),
      item.text ? el("span", { class: "queue-item-text", text: String(item.text) }) : null,
      el("span", { class: "queue-item-reason", text: item.reason || "—", title: item.reason || "" }),
    ]);
    if (state.activeItem && state.activeItem._uid === item._uid) card.classList.add("is-active");
    return card;
  }

  function renderQueueListPreservingFocus() {
    const focused = document.activeElement && document.activeElement.closest
      ? document.activeElement.closest(".queue-item")
      : null;
    const focusedUid = focused ? focused.dataset.uid : null;
    renderQueueList();
    if (focusedUid) {
      const restored = dom.queueList
        ? dom.queueList.querySelector(`.queue-item[data-uid="${focusedUid}"]`)
        : null;
      if (restored) restored.focus({ preventScroll: true });
    }
  }

  function buildQueueMoreFooter(shown, total) {
    return el("div", { class: "queue-more" }, [
      el("span", { class: "muted small", text: `Показано ${shown} из ${total}` }),
      el("button", { type: "button", class: "btn btn-small js-queue-show-more" }, [
        `Показать ещё (${Math.min(QUEUE_RENDER_PAGE, total - shown)})`,
      ]),
    ]);
  }

  function renderQueueList() {
    if (!dom.queueList) return;
    clearNode(dom.queueList);
    if (state.queueLoading) {
      dom.queueList.append(el("div", { class: "state-inline", role: "status" }, ["Загрузка очереди…"]));
      updateSummaryCounts();
      return;
    }
    if (state.queueError) {
      const info = describeLoadError(state.queueError);
      dom.queueList.append(el("div", { class: "state-inline error-state", role: "alert" }, [
        el("p", { text: info.message }),
        el("button", { type: "button", class: "btn btn-small js-queue-retry" }, ["Повторить"]),
      ]));
      updateSummaryCounts();
      return;
    }
    if (!state.queue.length) {
      dom.queueList.append(el("div", { class: "state-inline", role: "status" }, ["Очередь пуста."]));
      updateSummaryCounts(0);
      return;
    }
    const items = getFilteredItems();
    if (!items.length) {
      dom.queueList.append(el("div", { class: "state-inline", role: "status" }, [
        el("p", { text: "Ничего не найдено по текущим фильтрам." }),
        el("button", { type: "button", class: "btn btn-small js-reset-filters" }, ["Сбросить фильтры"]),
      ]));
      updateSummaryCounts(0);
      return;
    }
    const limit = Math.min(items.length, Math.max(QUEUE_RENDER_PAGE, state.queueRenderLimit || 0));
    state.queueRenderLimit = limit;
    const fragment = document.createDocumentFragment();
    for (let index = 0; index < limit; index += 1) fragment.append(renderQueueItem(items[index]));
    dom.queueList.append(fragment);
    if (limit < items.length) dom.queueList.append(buildQueueMoreFooter(limit, items.length));
    updateSummaryCounts(items.length);
  }

  function showMoreQueueItems() {
    if (!dom.queueList || state.queueLoading || state.queueError) return;
    const items = getFilteredItems();
    const shown = dom.queueList.querySelectorAll(".queue-item").length;
    if (shown >= items.length) return;
    const nextLimit = Math.min(items.length, shown + QUEUE_RENDER_PAGE);
    const footer = dom.queueList.querySelector(".queue-more");
    if (footer) footer.remove();
    const fragment = document.createDocumentFragment();
    for (let index = shown; index < nextLimit; index += 1) fragment.append(renderQueueItem(items[index]));
    dom.queueList.append(fragment);
    state.queueRenderLimit = nextLimit;
    if (nextLimit < items.length) dom.queueList.append(buildQueueMoreFooter(nextLimit, items.length));
    updateSummaryCounts(items.length);
  }

  function fillSelect(select, options, previousValue) {
    if (!select) return;
    clearNode(select);
    for (const option of options) {
      select.append(el("option", { value: option.value, text: option.label }));
    }
    if (options.some((option) => option.value === previousValue)) select.value = previousValue;
    else if (options.length) select.value = options[0].value;
  }

  function buildFilterOptions() {
    const sourceCounts = new Map();
    const queueCounts = new Map();
    const priorityCounts = new Map();
    for (const item of state.queue) {
      if (item.source !== null && item.source !== undefined && item.source !== "") {
        const key = String(item.source);
        sourceCounts.set(key, (sourceCounts.get(key) || 0) + 1);
      }
      if (item.queue !== null && item.queue !== undefined) {
        const key = String(item.queue);
        queueCounts.set(key, (queueCounts.get(key) || 0) + 1);
      }
      if (item.priority !== null && item.priority !== undefined) {
        const key = String(item.priority);
        priorityCounts.set(key, (priorityCounts.get(key) || 0) + 1);
      }
    }
    fillSelect(
      dom.filterSource,
      [
        { value: "all", label: `Все источники (${state.queue.length})` },
        ...[...sourceCounts.keys()].sort().map((source) => ({
          value: source,
          label: `${source} (${sourceCounts.get(source)})`,
        })),
      ],
      state.filters.source,
    );
    fillSelect(
      dom.filterQueue,
      [
        { value: "all", label: `Все очереди (${state.queue.length})` },
        ...[...queueCounts.keys()].sort((a, b) => Number(a) - Number(b)).map((queue) => ({
          value: queue,
          label: `${queue} — ${state.queues[queue] || QUEUE_FALLBACK_NAMES[queue] || "unknown"} (${queueCounts.get(queue)})`,
        })),
      ],
      state.filters.queue,
    );
    fillSelect(
      dom.filterPriority,
      [
        { value: "all", label: "Все приоритеты" },
        ...["1", "2", "3", "4"].filter((priority) => priorityCounts.has(priority)).map((priority) => ({
          value: priority,
          label: `${priority} — ${PRIORITY_LABELS[priority] || priority} (${priorityCounts.get(priority)})`,
        })),
      ],
      state.filters.priority,
    );
    state.filters.source = dom.filterSource ? dom.filterSource.value : "all";
    state.filters.queue = dom.filterQueue ? dom.filterQueue.value : "all";
    state.filters.priority = dom.filterPriority ? dom.filterPriority.value : "all";
  }

  function getFilteredItems() {
    const search = state.filters.search.trim().toLocaleLowerCase("ru");
    const source = state.filters.source;
    const queue = state.filters.queue;
    const priority = state.filters.priority;
    const verdict = state.filters.verdict;
    return state.queue.filter((item) => {
      if (source !== "all" && String(item.source ?? "") !== source) return false;
      if (queue !== "all" && String(item.queue ?? "") !== queue) return false;
      if (priority !== "all" && String(item.priority ?? "") !== priority) return false;
      if (search) {
        const text = String(item.text ?? "").toLocaleLowerCase("ru");
        const clipId = String(item.clip_id ?? "").toLocaleLowerCase("ru");
        if (!text.includes(search) && !clipId.includes(search)) return false;
      }
      if (verdict !== "all") {
        const entry = getDecisionEntry(item.clip_id);
        if (!entry || entry.status !== "ready") return false;
        const latestVerdict = entry.latest && typeof entry.latest.verdict === "string" ? entry.latest.verdict : null;
        if (verdict === "unreviewed") {
          if (latestVerdict !== null) return false;
        } else if (verdict === "reviewed") {
          if (latestVerdict === null) return false;
        } else if (latestVerdict !== verdict) {
          return false;
        }
      }
      return true;
    });
  }

  function updateSummaryCounts(filteredCountOverride) {
    const total = state.queue.length;
    let filteredCount = 0;
    if (!state.queueLoading && !state.queueError) {
      if (typeof filteredCountOverride === "number") {
        filteredCount = filteredCountOverride;
        state.filteredCount = filteredCount;
      } else if (state.filters.verdict === "all") {
        filteredCount = state.filteredCount;
      } else {
        filteredCount = getFilteredItems().length;
        state.filteredCount = filteredCount;
      }
    }
    if (dom.queueShownCount) dom.queueShownCount.textContent = `${filteredCount} / ${total}`;
    const uniqueClips = state.queueClipIds;
    let readyCount = 0;
    let reviewedCount = 0;
    let loadingCount = 0;
    let errorCount = 0;
    for (const clipId of uniqueClips) {
      const entry = getDecisionEntry(clipId);
      if (!entry) continue;
      if (entry.status === "loading") loadingCount += 1;
      else if (entry.status === "error") errorCount += 1;
      else if (entry.status === "ready") {
        readyCount += 1;
        if (entry.latest) reviewedCount += 1;
      }
    }
    const totalClips = uniqueClips.length;
    if (dom.queueSummary) {
      dom.queueSummary.textContent = total
        ? `Элементов: ${total} · клипов: ${totalClips} · решено: ${reviewedCount}`
        : "Нет элементов";
    }
    if (dom.filterCounts) {
      const parts = [`Всего: ${total}`, `показано: ${filteredCount}`];
      if (totalClips) parts.push(`решено клипов: ${reviewedCount} из ${totalClips}`);
      if (loadingCount) parts.push(`решения: ${readyCount + errorCount}/${totalClips}`);
      dom.filterCounts.textContent = parts.join(" · ");
    }
    if (dom.queueNote) {
      if (state.decisionLoadWarning) {
        dom.queueNote.hidden = false;
        dom.queueNote.textContent = state.decisionLoadWarning;
      } else {
        dom.queueNote.hidden = true;
        dom.queueNote.textContent = "";
      }
    }
  }

  function updateDecisionBadgeForClip(clipId) {
    if (!dom.queueList || !clipId) return;
    const entry = getDecisionEntry(clipId);
    dom.queueList.querySelectorAll(".queue-item").forEach((card) => {
      if (card.dataset.clipId !== clipId) return;
      const badge = card.querySelector(".js-item-decision");
      if (badge) applyDecisionBadge(badge, entry);
    });
  }

  function updateQueueSelectionUI() {
    if (!dom.queueList) return;
    const activeUid = state.activeItem ? state.activeItem._uid : null;
    if (activeUid !== null && !state.queueLoading && !state.queueError && state.queue.length) {
      const activeCard = dom.queueList.querySelector(`.queue-item[data-uid="${activeUid}"]`);
      if (!activeCard) {
        const items = getFilteredItems();
        const index = items.findIndex((item) => item._uid === activeUid);
        if (index >= 0) {
          const neededLimit = Math.ceil((index + 1) / QUEUE_RENDER_PAGE) * QUEUE_RENDER_PAGE;
          if (neededLimit > state.queueRenderLimit) {
            state.queueRenderLimit = neededLimit;
            renderQueueList();
          }
        }
      }
    }
    dom.queueList.querySelectorAll(".queue-item").forEach((card) => {
      const isActive = activeUid !== null && Number(card.dataset.uid) === activeUid;
      card.setAttribute("aria-current", isActive ? "true" : "false");
      card.classList.toggle("is-active", isActive);
    });
    if (activeUid !== null) {
      const active = dom.queueList.querySelector(`.queue-item[data-uid="${activeUid}"]`);
      if (active) active.scrollIntoView({ block: "nearest" });
    }
  }

  let searchDebounceTimer = 0;
  let searchRenderPending = false;

  function cancelSearchRender() {
    if (searchDebounceTimer) {
      window.clearTimeout(searchDebounceTimer);
      searchDebounceTimer = 0;
    }
    searchRenderPending = false;
  }

  function applySearchFilter() {
    cancelSearchRender();
    state.filters.search = dom.filterSearch ? dom.filterSearch.value : "";
    state.queueRenderLimit = QUEUE_RENDER_PAGE;
    renderQueueList();
  }

  function scheduleSearchFilter() {
    if (!dom.filterSearch) return;
    state.filters.search = dom.filterSearch.value;
    if (searchDebounceTimer) {
      window.clearTimeout(searchDebounceTimer);
      searchDebounceTimer = 0;
    }
    if (!state.filters.search.trim()) {
      searchRenderPending = false;
      state.queueRenderLimit = QUEUE_RENDER_PAGE;
      renderQueueList();
      return;
    }
    searchRenderPending = true;
    searchDebounceTimer = window.setTimeout(() => {
      searchDebounceTimer = 0;
      searchRenderPending = false;
      state.filters.search = dom.filterSearch ? dom.filterSearch.value : state.filters.search;
      state.queueRenderLimit = QUEUE_RENDER_PAGE;
      renderQueueList();
    }, SEARCH_DEBOUNCE_MS);
  }

  function flushSearchFilter() {
    if (!searchRenderPending) return;
    applySearchFilter();
  }

  function resetFilters() {
    cancelSearchRender();
    state.filters = { search: "", source: "all", queue: "all", priority: "all", verdict: "all" };
    if (dom.filterSearch) dom.filterSearch.value = "";
    if (dom.filterSource) dom.filterSource.value = "all";
    if (dom.filterQueue) dom.filterQueue.value = "all";
    if (dom.filterPriority) dom.filterPriority.value = "all";
    if (dom.filterVerdict) dom.filterVerdict.value = "all";
    state.queueRenderLimit = QUEUE_RENDER_PAGE;
    renderQueueList();
  }

  // ------------------------------------------------------------------ //
  //  Clip loading & rendering
  // ------------------------------------------------------------------ //

  function showClipState(kind) {
    if (dom.clipEmpty) dom.clipEmpty.hidden = kind !== "empty";
    if (dom.clipLoading) dom.clipLoading.hidden = kind !== "loading";
    if (dom.clipError) dom.clipError.hidden = kind !== "error";
    if (dom.clipContent) dom.clipContent.hidden = kind !== "content";
  }

  function setClipEmpty(title, text) {
    if (dom.clipEmptyTitle) dom.clipEmptyTitle.textContent = title;
    if (dom.clipEmptyText) dom.clipEmptyText.textContent = text;
    showClipState("empty");
  }

  function showDecisionPlaceholder(text) {
    if (dom.decisionPlaceholder) dom.decisionPlaceholder.hidden = false;
    if (dom.decisionPlaceholderText) dom.decisionPlaceholderText.textContent = text;
    if (dom.decisionContent) dom.decisionContent.hidden = true;
    if (dom.decisionSubtitle) dom.decisionSubtitle.textContent = "Выберите клип";
  }

  function showDecisionContent() {
    if (dom.decisionPlaceholder) dom.decisionPlaceholder.hidden = true;
    if (dom.decisionContent) dom.decisionContent.hidden = false;
  }

  function renderClip() {
    if (!state.clip) return;
    renderClipMeta(state.clip);
    renderChecks();
    renderErrors();
    renderMetrics();
    renderFlags();
    renderTimeline();
  }

  async function selectQueueItem(item) {
    if (!item) return;
    if (state.saving) {
      announce("Идёт сохранение решения — дождитесь завершения");
      return;
    }
    const switchingClip = state.activeClipId !== item.clip_id;
    if (switchingClip && state.clip && isDirty()) {
      const proceed = window.confirm("Есть несохранённые изменения решения. Переключить клип и потерять их?");
      if (!proceed) return;
    }
    if (!switchingClip && state.clip && state.activeClipId === item.clip_id) {
      state.activeItem = item;
      if (Array.isArray(item.flag_ids) && item.flag_ids.length === 1 && Array.isArray(state.clip.flags)
        && state.clip.flags.some((flag) => flag && flag.flag_id === item.flag_ids[0])) {
        state.selectedFlagId = item.flag_ids[0];
      } else {
        state.selectedFlagId = null;
      }
      updateQueueSelectionUI();
      updateSelectedFlagUI();
      renderDefectOverlay();
      updateFormMeta();
      return;
    }

    const previousClipId = state.activeClipId;
    state.activeItem = item;
    state.activeClipId = item.clip_id;
    state.clipData = null;
    state.clip = null;
    state.decisions = null;
    state.clipError = null;
    state.clipLoading = true;
    state.selectedFlagId = null;
    state.form = { verdict: "", defects: [], comment: "", reviewer: "local" };
    state.baseline = snapshotForm();
    state.pendingSave = null;
    state.saving = false;
    state.timelineDuration = 0;
    state.loadSeq += 1;
    const seq = state.loadSeq;

    cancelAudioLoading(previousClipId);
    resetAudioForClip();
    updateQueueSelectionUI();
    showClipState("loading");
    showDecisionPlaceholder("Загрузка клипа…");

    try {
      const [clipData, decisionsData] = await Promise.all([
        api(`/api/clips/${encodeURIComponent(item.clip_id)}`),
        api(`/api/decisions/${encodeURIComponent(item.clip_id)}`),
      ]);
      if (seq !== state.loadSeq || state.activeClipId !== item.clip_id) return;
      if (!clipData || typeof clipData !== "object" || !clipData.clip || typeof clipData.clip !== "object"
        || typeof clipData.clip.clip_id !== "string") {
        throw new ApiError(200, "invalid_response", "ответ /api/clips не содержит объекта clip");
      }
      const clip = clipData.clip;
      if (clip.clip_id !== item.clip_id) {
        throw new ApiError(200, "invalid_response", "clip_id в ответе не совпадает с выбранным");
      }
      if (!decisionsData || typeof decisionsData !== "object") {
        throw new ApiError(200, "invalid_response", "ответ /api/decisions некорректен");
      }
      const revision = Number.isInteger(decisionsData.revision)
        ? decisionsData.revision
        : (Number.isInteger(clipData.decision_revision) ? clipData.decision_revision : 0);
      const latest = decisionsData.latest && typeof decisionsData.latest === "object"
        ? decisionsData.latest
        : (clipData.latest_decision && typeof clipData.latest_decision === "object" ? clipData.latest_decision : null);
      const history = Array.isArray(decisionsData.history)
        ? decisionsData.history.filter((event) => event && typeof event === "object")
        : (latest ? [latest] : []);
      state.clipData = clipData;
      state.clip = clip;
      state.decisions = { clip_id: item.clip_id, revision, latest, history };
      state.readOnlyClip = Boolean(clipData.read_only);
      state.decisionByClip.set(item.clip_id, {
        status: "ready",
        revision,
        latest,
        history,
        error: null,
        errorMessage: null,
        promise: null,
      });
      if (Array.isArray(item.flag_ids) && item.flag_ids.length === 1 && Array.isArray(clip.flags)
        && clip.flags.some((flag) => flag && flag.flag_id === item.flag_ids[0])) {
        state.selectedFlagId = item.flag_ids[0];
      } else {
        state.selectedFlagId = null;
      }
      state.form = latest
        ? formFromEvent(latest)
        : { verdict: "", defects: [], comment: "", reviewer: "local" };
      state.baseline = latest ? snapshotFromEvent(latest) : snapshotForm();
      state.pendingSave = null;
      state.clipLoading = false;

      showClipState("content");
      showDecisionContent();
      renderClip();
      fillDecisionForm();
      renderDecisionInfo();
      updateSelectedFlagUI();
      updateCommentCount();
      updateFormMeta();
      setSaveStatus(
        isReadOnly()
          ? "Только чтение"
          : latest
            ? "Изменений нет"
            : "Решение ещё не сохранено",
        "",
      );
      updateDecisionBadgeForClip(item.clip_id);
      if (state.filters.verdict !== "all") renderQueueList();
      else updateSummaryCounts();
      updateQueueSelectionUI();
      updateModeBadge();
      updatePlayerUI();
      updatePauseButton();
      updatePlayheadUI();
      startAudioLoad(item.clip_id);
    } catch (rawErr) {
      if (seq !== state.loadSeq || state.activeClipId !== item.clip_id) return;
      const err = rawErr instanceof ApiError
        ? rawErr
        : new ApiError(0, "unknown", rawErr && rawErr.message ? rawErr.message : String(rawErr));
      state.clipLoading = false;
      state.clipError = err;
      state.clipData = null;
      state.clip = null;
      state.decisions = null;
      cancelAudioLoading(item.clip_id);
      resetAudioForClip();
      updatePlayerUI();
      const info = describeLoadError(err, item.clip_id);
      if (dom.clipErrorMessage) dom.clipErrorMessage.textContent = info.message;
      showClipState("error");
      showDecisionPlaceholder("Клип не загружен");
      updateFormUI();
    }
  }

  async function loadDecisionStateForClip(clipId) {
    const existing = state.decisionByClip.get(clipId);
    if (existing && existing.status === "ready") return { ok: true, entry: existing };
    if (existing && existing.status === "loading" && existing.promise) {
      try {
        const entry = await existing.promise;
        return { ok: true, entry };
      } catch (err) {
        return { ok: false, error: state.decisionByClip.get(clipId)?.error || err };
      }
    }
    const entry = {
      status: "loading",
      revision: null,
      latest: null,
      history: [],
      error: null,
      errorMessage: null,
      promise: null,
    };
    state.decisionByClip.set(clipId, entry);
    entry.promise = (async () => {
      try {
        const data = await api(`/api/decisions/${encodeURIComponent(clipId)}`);
        if (!data || typeof data !== "object"
          || (data.revision !== undefined && !Number.isInteger(data.revision))
          || (data.history !== undefined && !Array.isArray(data.history))) {
          throw new ApiError(200, "invalid_response", "ответ /api/decisions некорректен");
        }
        const latest = data.latest && typeof data.latest === "object" ? data.latest : null;
        const history = Array.isArray(data.history)
          ? data.history.filter((event) => event && typeof event === "object")
          : (latest ? [latest] : []);
        const revision = Number.isInteger(data.revision)
          ? data.revision
          : (latest && Number.isInteger(latest.revision) ? latest.revision : 0);
        const ready = { status: "ready", revision, latest, history, error: null, errorMessage: null, promise: null };
        state.decisionByClip.set(clipId, ready);
        onDecisionStateUpdated(clipId);
        return ready;
      } catch (rawErr) {
        const apiErr = rawErr instanceof ApiError
          ? rawErr
          : new ApiError(0, "unknown", rawErr && rawErr.message ? rawErr.message : String(rawErr));
        const failed = {
          status: "error",
          revision: null,
          latest: null,
          history: [],
          error: apiErr,
          errorMessage: describeLoadError(apiErr, clipId).message,
          promise: null,
        };
        if (state.decisionByClip.get(clipId) === entry) state.decisionByClip.set(clipId, failed);
        onDecisionStateUpdated(clipId);
        throw apiErr;
      }
    })();
    entry.promise.catch(() => {});
    try {
      const ready = await entry.promise;
      return { ok: true, entry: ready };
    } catch (err) {
      return { ok: false, error: state.decisionByClip.get(clipId)?.error || err };
    }
  }

  function onDecisionStateUpdated(clipId) {
    updateDecisionBadgeForClip(clipId);
    if (state.filters.verdict !== "all" && !state.queueLoading && !state.queueError) {
      renderQueueListPreservingFocus();
    } else {
      updateSummaryCounts();
    }
  }

  async function preloadDecisions() {
    const ids = [...new Set(state.queue.map((item) => item.clip_id).filter(Boolean))];
    if (!ids.length) return;
    let cursor = 0;
    let failed = 0;
    let firstError = null;
    const worker = async () => {
      while (cursor < ids.length) {
        const clipId = ids[cursor];
        cursor += 1;
        const existing = state.decisionByClip.get(clipId);
        if (existing && (existing.status === "ready" || existing.status === "loading")) continue;
        const result = await loadDecisionStateForClip(clipId);
        if (!result.ok) {
          failed += 1;
          if (!firstError) firstError = result.error;
        }
      }
    };
    await Promise.all(Array.from({ length: Math.min(6, ids.length) }, () => worker()));
    if (failed) {
      const info = describeLoadError(firstError);
      state.decisionLoadWarning = `Не удалось загрузить решения для ${failed} из ${ids.length} клипов: ${info.message}`;
    } else {
      state.decisionLoadWarning = null;
    }
    updateSummaryCounts();
  }

  // ------------------------------------------------------------------ //
  //  Decision saving
  // ------------------------------------------------------------------ //

  function requestSave() {
    if (isReadOnly()) {
      setSaveStatus("Только чтение", "info");
      return;
    }
    if (state.saving || !state.clip) return;
    if (!isDirty()) {
      setSaveStatus("Изменений нет", "");
      return;
    }
    if (dom.formError) {
      dom.formError.hidden = true;
      dom.formError.textContent = "";
    }
    if (dom.defectsError) {
      dom.defectsError.hidden = true;
      dom.defectsError.textContent = "";
    }
    const validation = validateForSave();
    if (!validation.ok) {
      if (validation.defectsOnly) {
        if (dom.formError) dom.formError.hidden = true;
      } else if (dom.formError) {
        dom.formError.textContent = validation.message;
        dom.formError.hidden = false;
        dom.formError.scrollIntoView({ block: "nearest" });
      }
      setSaveStatus("Проверьте форму", "error");
      if (validation.focus && typeof validation.focus.focus === "function") {
        validation.focus.focus();
      }
      return;
    }
    saveDecision(validation.payload);
  }

  function applySavedEventToState(clipId, event) {
    const revision = Number.isInteger(event.revision) ? event.revision : null;
    const prev = state.decisionByClip.get(clipId);
    const history = prev && Array.isArray(prev.history) ? prev.history.slice() : [];
    const existingIndex = history.findIndex((item) => item && item.event_id === event.event_id);
    if (existingIndex >= 0) history[existingIndex] = event;
    else history.push(event);
    const newRevision = revision !== null ? revision : (prev && Number.isInteger(prev.revision) ? prev.revision : 0);
    state.decisionByClip.set(clipId, {
      status: "ready",
      revision: newRevision,
      latest: event,
      history,
      error: null,
      errorMessage: null,
      promise: null,
    });
    return { revision: newRevision, history };
  }

  async function saveDecision(payloadBase) {
    const clipId = payloadBase.clip_id;
    const payloadKey = JSON.stringify(payloadBase);
    if (!state.pendingSave || state.pendingSave.key !== payloadKey) {
      state.pendingSave = { key: payloadKey, eventId: newEventId() };
    }
    const body = { event_id: state.pendingSave.eventId, ...payloadBase };
    const submittedSnapshot = snapshotForm();
    state.saving = true;
    setSaveStatus("Сохранение…", "saving");
    updateFormUI();
    try {
      const result = await api("/api/decisions", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(body),
      });
      const event = result && typeof result === "object" ? result.event : null;
      if (!event || typeof event !== "object" || typeof event.event_id !== "string") {
        throw new ApiError(200, "invalid_response", "сервер вернул некорректное событие решения");
      }
      const created = result.created !== false;
      state.pendingSave = null;
      const { revision } = applySavedEventToState(clipId, event);
      updateDecisionBadgeForClip(clipId);
      if (state.activeClipId === clipId && state.clipData) {
        const history = state.decisionByClip.get(clipId)?.history || [event];
        state.decisions = { clip_id: clipId, revision, latest: event, history };
        state.clipData.decision_revision = revision;
        state.clipData.latest_decision = event;
        if (snapshotForm() === submittedSnapshot) {
          state.baseline = snapshotFromEvent(event);
          state.form = formFromEvent(event);
          fillDecisionForm();
        } else {
          state.baseline = snapshotFromEvent(event);
        }
        renderDecisionInfo();
        updateFormMeta();
        updateFormUI();
      }
      if (state.filters.verdict !== "all") renderQueueList();
      else updateSummaryCounts();
      const text = created
        ? `Сохранено: ревизия ${revision}`
        : `Решение уже было сохранено ранее (ревизия ${revision}, идемпотентный повтор)`;
      setSaveStatus(text, "success");
      announce(text);
    } catch (rawErr) {
      const err = rawErr instanceof ApiError
        ? rawErr
        : new ApiError(0, "unknown", rawErr && rawErr.message ? rawErr.message : String(rawErr));
      if (err.status === 409 && err.code === "revision_conflict") {
        state.pendingSave = null;
        await handleRevisionConflict(clipId, err);
      } else {
        if (err.code !== "network" && err.code !== "aborted") state.pendingSave = null;
        if (err.code === "read_only") {
          state.readOnlyQueue = true;
          updateModeBadge();
        }
        const message = describeSaveError(err);
        if (dom.formError) {
          dom.formError.textContent = message;
          dom.formError.hidden = false;
          dom.formError.scrollIntoView({ block: "nearest" });
        }
        setSaveStatus("Ошибка сохранения", "error");
        announce(`Ошибка сохранения: ${message}`);
      }
    } finally {
      state.saving = false;
      updateFormUI();
    }
  }

  async function handleRevisionConflict(clipId, err) {
    const details = err.details && typeof err.details === "object" ? err.details : {};
    let currentRevision = Number.isInteger(details.current_revision) ? details.current_revision : null;
    const fallbackLatest = details.latest && typeof details.latest === "object" ? details.latest : null;
    const cached = state.decisionByClip.get(clipId);
    if (cached) {
      if (currentRevision !== null) cached.revision = currentRevision;
      if (fallbackLatest) cached.latest = fallbackLatest;
    }
    let fresh = null;
    try {
      const data = await api(`/api/decisions/${encodeURIComponent(clipId)}`);
      if (data && typeof data === "object" && Array.isArray(data.history)) {
        const revision = Number.isInteger(data.revision)
          ? data.revision
          : (currentRevision !== null ? currentRevision : 0);
        const latest = data.latest && typeof data.latest === "object" ? data.latest : null;
        const history = data.history.filter((event) => event && typeof event === "object");
        fresh = { revision, latest, history };
        state.decisionByClip.set(clipId, {
          status: "ready",
          revision,
          latest,
          history,
          error: null,
          errorMessage: null,
          promise: null,
        });
        currentRevision = revision;
      }
    } catch (_) {
      fresh = null;
    }
    if (state.activeClipId === clipId && state.clipData) {
      if (fresh) {
        state.decisions = { clip_id: clipId, revision: fresh.revision, latest: fresh.latest, history: fresh.history };
        state.clipData.decision_revision = fresh.revision;
        state.clipData.latest_decision = fresh.latest;
      } else {
        const history = state.decisions && Array.isArray(state.decisions.history)
          ? state.decisions.history.slice()
          : [];
        if (fallbackLatest && !history.some((item) => item && item.event_id === fallbackLatest.event_id)) {
          history.push(fallbackLatest);
        }
        const latest = fallbackLatest || (state.decisions ? state.decisions.latest : null);
        if (currentRevision === null && state.decisions && Number.isInteger(state.decisions.revision)) {
          currentRevision = state.decisions.revision;
        }
        state.decisions = {
          clip_id: clipId,
          revision: currentRevision !== null ? currentRevision : 0,
          latest,
          history,
        };
        state.clipData.decision_revision = currentRevision !== null ? currentRevision : state.clipData.decision_revision;
        state.clipData.latest_decision = latest;
      }
      renderDecisionInfo();
      updateFormMeta();
      updateFormUI();
    }
    updateDecisionBadgeForClip(clipId);
    updateSummaryCounts();
    const message = `Конфликт ревизий: на сервере уже ревизия ${currentRevision ?? "?"}. Решения перезагружены; ваши правки сохранены в форме — нажмите «Сохранить» ещё раз, чтобы создать новую ревизию.`;
    if (dom.formError) {
      dom.formError.textContent = message;
      dom.formError.hidden = false;
      dom.formError.scrollIntoView({ block: "nearest" });
    }
    setSaveStatus("Конфликт ревизий — повторите сохранение", "error");
    announce(message);
  }

  // ------------------------------------------------------------------ //
  //  Run / queue loading
  // ------------------------------------------------------------------ //

  function renderRunInfo() {
    if (!dom.runSummary) return;
    if (state.run) {
      const run = state.run;
      const counts = run.counts && typeof run.counts === "object" ? run.counts : {};
      const bits = [];
      if (run.run_id) bits.push(`run: ${run.run_id}`);
      if (run.status) bits.push(`статус: ${run.status}`);
      if (run.profile) bits.push(`профиль: ${run.profile}`);
      if (run.created_at) bits.push(formatDateTime(run.created_at));
      if (counts.clips !== undefined) bits.push(`клипов: ${counts.clips}`);
      if (counts.flags !== undefined) bits.push(`флагов: ${counts.flags}`);
      if (counts.review_rows !== undefined) bits.push(`строк очереди: ${counts.review_rows}`);
      dom.runSummary.textContent = bits.join(" · ") || "Данные запуска загружены";
    } else if (state.runError) {
      const info = describeLoadError(state.runError);
      dom.runSummary.textContent = `Данные запуска недоступны: ${info.message}`;
    } else {
      dom.runSummary.textContent = "Загрузка данных запуска…";
    }
  }

  function updateModeBadge() {
    if (!dom.modeBadge) return;
    const hasData = Boolean(state.run || state.queue.length || !state.queueError);
    if (!hasData) {
      dom.modeBadge.hidden = true;
      return;
    }
    const readOnly = isReadOnly();
    dom.modeBadge.hidden = false;
    dom.modeBadge.textContent = readOnly ? "Только чтение" : "Запись решений";
    dom.modeBadge.classList.toggle("mode-readonly", readOnly);
    dom.modeBadge.classList.toggle("mode-writable", !readOnly);
    dom.modeBadge.title = readOnly
      ? "Сервер запущен без --yes: решения не сохраняются"
      : "Сервер разрешает запись решений в decisions.jsonl";
  }

  async function loadQueueAndRun() {
    state.queueLoading = true;
    state.queueError = null;
    renderQueueList();
    setClipEmpty("Загрузка очереди…", "Получаем список элементов очереди.");
    showDecisionPlaceholder("Загрузка…");

    const runPromise = api("/api/run")
      .then((data) => {
        state.run = data && typeof data === "object" && data.run && typeof data.run === "object" ? data.run : null;
        state.runReadOnly = Boolean(data && data.read_only);
        state.runError = null;
      })
      .catch((rawErr) => {
        state.run = null;
        state.runError = rawErr instanceof ApiError
          ? rawErr
          : new ApiError(0, "unknown", rawErr && rawErr.message ? rawErr.message : String(rawErr));
      });

    try {
      const queueData = await api("/api/queue");
      if (!queueData || typeof queueData !== "object" || !Array.isArray(queueData.items)) {
        throw new ApiError(200, "invalid_response", "ответ /api/queue не содержит списка items");
      }
      state.queues = queueData.queues && typeof queueData.queues === "object" ? queueData.queues : {};
      state.readOnlyQueue = Boolean(queueData.read_only);
      const items = [];
      queueData.items.forEach((rawItem, index) => {
        if (!rawItem || typeof rawItem !== "object" || typeof rawItem.clip_id !== "string" || !rawItem.clip_id) return;
        items.push({ ...rawItem, _uid: index });
      });
      state.queue = items;
      state.queueClipIds = [...new Set(items.map((item) => item.clip_id).filter(Boolean))];
      state.queueLoading = false;
      state.queueError = null;
      await Promise.allSettled([runPromise]);
      buildFilterOptions();
      renderQueueList();
      renderRunInfo();
      updateModeBadge();
      if (!state.queue.length) {
        setClipEmpty("Очередь пуста", "В этом запуске нет элементов очереди для прослушивания.");
        showDecisionPlaceholder("Очередь пуста");
      }
    } catch (rawErr) {
      const err = rawErr instanceof ApiError
        ? rawErr
        : new ApiError(0, "unknown", rawErr && rawErr.message ? rawErr.message : String(rawErr));
      state.queueLoading = false;
      state.queueError = err;
      state.queue = [];
      state.queueClipIds = [];
      await Promise.allSettled([runPromise]);
      renderRunInfo();
      updateModeBadge();
      renderQueueList();
      const info = describeLoadError(err);
      setClipEmpty("Очередь недоступна", info.message);
      showDecisionPlaceholder("Очередь недоступна");
    }
  }

  async function startFromQueue() {
    if (state.queue.length) {
      const first = getFilteredItems()[0] || state.queue[0];
      if (first) await selectQueueItem(first);
      preloadDecisions().catch(() => {});
    }
  }

  async function retryInitialLoad() {
    if (state.queueLoading) return;
    await loadQueueAndRun();
    await startFromQueue();
  }

  // ------------------------------------------------------------------ //
  //  Navigation & hotkeys
  // ------------------------------------------------------------------ //

  function navigateQueue(delta) {
    const items = getFilteredItems();
    if (!items.length) return;
    const activeUid = state.activeItem ? state.activeItem._uid : null;
    const index = items.findIndex((item) => item._uid === activeUid);
    let targetIndex;
    if (index === -1) targetIndex = delta > 0 ? 0 : items.length - 1;
    else targetIndex = clamp(index + delta, 0, items.length - 1);
    const next = items[targetIndex];
    if (next && next._uid !== activeUid) selectQueueItem(next);
  }

  function setVerdictFromHotkey(value) {
    if (isReadOnly() || state.saving || !state.clip || !VERDICTS.includes(value)) return;
    state.form.verdict = value;
    const input = document.querySelector(`.verdict-option input[name="verdict"][value="${value}"]`);
    if (input) input.checked = true;
    onFormChanged();
  }

  function isTypingTarget(target) {
    if (!(target instanceof Element)) return false;
    if (target.isContentEditable) return true;
    if (target.closest('input, textarea, select, [contenteditable="true"], [contenteditable=""]')) return true;
    return false;
  }

  function isDialogOpen() {
    return Boolean(document.querySelector("dialog[open]"));
  }

  function handleGlobalKeydown(event) {
    if (event.defaultPrevented || event.isComposing) return;
    if (isDialogOpen()) return;
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      requestSave();
      return;
    }
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    if (isTypingTarget(event.target)) return;
    const target = event.target instanceof Element ? event.target : null;
    const interactiveTarget = target
      ? target.closest("button, a, summary")
      : null;

    if (event.key === "?" || (event.key === "/" && event.shiftKey)) {
      event.preventDefault();
      openHelp();
      return;
    }
    if (event.key === " " || event.key === "Spacebar") {
      if (interactiveTarget) return;
      if (!state.clip) return;
      event.preventDefault();
      togglePlayback();
      return;
    }
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      navigateQueue(event.key === "ArrowDown" ? 1 : -1);
      return;
    }
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      if (!state.clip) return;
      event.preventDefault();
      seekBy(event.key === "ArrowLeft" ? -0.5 : 0.5);
      return;
    }
    if (/^[1-5]$/.test(event.key)) {
      if (!state.clip) return;
      const index = Number(event.key) - 1;
      const verdict = VERDICTS[index];
      if (!verdict) return;
      if (isReadOnly() || state.saving) return;
      event.preventDefault();
      setVerdictFromHotkey(verdict);
    }
  }

  function openHelp() {
    if (!dom.helpDialog) return;
    if (typeof dom.helpDialog.showModal === "function") {
      if (!dom.helpDialog.open) dom.helpDialog.showModal();
    } else {
      dom.helpDialog.setAttribute("open", "");
    }
  }

  function closeHelp() {
    if (!dom.helpDialog) return;
    if (typeof dom.helpDialog.close === "function") {
      if (dom.helpDialog.open) dom.helpDialog.close();
    } else {
      dom.helpDialog.removeAttribute("open");
    }
  }

  // ------------------------------------------------------------------ //
  //  Event wiring
  // ------------------------------------------------------------------ //

  function wireEvents() {
    if (dom.filtersForm) {
      dom.filtersForm.addEventListener("submit", (event) => {
        event.preventDefault();
        flushSearchFilter();
      });
    }
    if (dom.filterSearch) {
      dom.filterSearch.addEventListener("input", () => {
        scheduleSearchFilter();
      });
      dom.filterSearch.addEventListener("keydown", (event) => {
        if (event.key !== "Enter") return;
        event.preventDefault();
        flushSearchFilter();
      });
      dom.filterSearch.addEventListener("blur", () => {
        flushSearchFilter();
      });
    }
    const bindSelect = (select, key) => {
      if (!select) return;
      select.addEventListener("change", () => {
        cancelSearchRender();
        state.filters[key] = select.value;
        state.queueRenderLimit = QUEUE_RENDER_PAGE;
        renderQueueList();
      });
    };
    bindSelect(dom.filterSource, "source");
    bindSelect(dom.filterQueue, "queue");
    bindSelect(dom.filterPriority, "priority");
    bindSelect(dom.filterVerdict, "verdict");
    if (dom.filtersReset) {
      dom.filtersReset.addEventListener("click", resetFilters);
    }

    if (dom.queueList) {
      dom.queueList.addEventListener("click", (event) => {
        const target = event.target instanceof Element ? event.target : null;
        if (!target) return;
        if (target.closest(".js-queue-retry")) {
          retryInitialLoad();
          return;
        }
        if (target.closest(".js-reset-filters")) {
          resetFilters();
          return;
        }
        if (target.closest(".js-queue-show-more")) {
          showMoreQueueItems();
          return;
        }
        const card = target.closest(".queue-item");
        if (!card) return;
        const uid = Number(card.dataset.uid);
        const item = state.queue.find((candidate) => candidate._uid === uid);
        if (item) selectQueueItem(item);
      });
    }

    if (dom.clipRetryButton) {
      dom.clipRetryButton.addEventListener("click", () => {
        if (state.activeItem) selectQueueItem(state.activeItem);
      });
    }

    if (dom.playAllButton) {
      dom.playAllButton.addEventListener("click", () => {
        playWhole();
      });
    }
    if (dom.playContextButton) {
      dom.playContextButton.addEventListener("click", () => {
        playContext();
      });
    }
    if (dom.repeatButton) {
      dom.repeatButton.addEventListener("click", () => {
        repeatLast();
      });
    }
    if (dom.pauseButton) {
      dom.pauseButton.addEventListener("click", () => {
        if (audio.playing) pausePlayback();
        else togglePlayback();
      });
    }
    if (dom.audioRetryButton) {
      dom.audioRetryButton.addEventListener("click", () => {
        const clipId = state.activeClipId;
        if (!clipId || !state.clip) return;
        ensureAudioBuffer(clipId, { force: true }).catch(() => {});
        updatePlayerUI();
      });
    }
    if (dom.contextPadInput) {
      dom.contextPadInput.addEventListener("input", () => {
        updateContextReadout();
      });
      dom.contextPadInput.addEventListener("change", () => {
        let value = Number(dom.contextPadInput.value);
        if (!Number.isFinite(value) || value < 0) value = 0;
        value = clamp(value, 0, 10);
        dom.contextPadInput.value = String(round(value, 2));
        updateContextReadout();
      });
    }
    if (dom.timelineTrack) {
      dom.timelineTrack.addEventListener("click", (event) => {
        if (!state.clip) return;
        const target = event.target instanceof Element ? event.target : null;
        if (target && target.closest(".timeline-flag")) return;
        const duration = computeDuration();
        if (!(duration > 0)) return;
        const rect = dom.timelineTrack.getBoundingClientRect();
        if (rect.width <= 0) return;
        const fraction = clamp((event.clientX - rect.left) / rect.width, 0, 1);
        seekTo(fraction * duration);
      });
    }
    if (dom.timelineFlags) {
      dom.timelineFlags.addEventListener("click", (event) => {
        const target = event.target instanceof Element ? event.target : null;
        const button = target ? target.closest(".timeline-flag") : null;
        if (!button) return;
        event.stopPropagation();
        const flagId = button.dataset.flagId || "";
        if (!flagId) return;
        selectFlag(state.selectedFlagId === flagId ? null : flagId);
      });
    }

    document.querySelectorAll('.verdict-option input[name="verdict"]').forEach((input) => {
      input.addEventListener("change", () => {
        if (input.checked) {
          state.form.verdict = input.value;
          onFormChanged();
        }
      });
    });
    if (dom.decisionComment) {
      dom.decisionComment.addEventListener("input", () => {
        state.form.comment = dom.decisionComment.value;
        onTextFormChanged({ updateCount: true });
      });
    }
    if (dom.decisionReviewer) {
      dom.decisionReviewer.addEventListener("input", () => {
        state.form.reviewer = dom.decisionReviewer.value;
        onTextFormChanged();
      });
    }
    if (dom.decisionForm) {
      dom.decisionForm.addEventListener("submit", (event) => {
        event.preventDefault();
        requestSave();
      });
    }
    if (dom.addDefectButton) {
      dom.addDefectButton.addEventListener("click", () => {
        addDefectAtPosition();
      });
    }
    if (dom.defectFromFlagButton) {
      dom.defectFromFlagButton.addEventListener("click", () => {
        addDefectFromFlag(getSelectedFlag());
      });
    }
    if (dom.defectFromPositionButton) {
      dom.defectFromPositionButton.addEventListener("click", () => {
        addDefectAtPosition();
      });
    }

    if (dom.refreshButton) {
      dom.refreshButton.addEventListener("click", () => {
        if (state.saving) return;
        if (state.clip && isDirty()) {
          const proceed = window.confirm("Обновить данные? Несохранённые изменения формы будут потеряны.");
          if (!proceed) return;
        }
        window.location.reload();
      });
    }
    if (dom.helpButton) {
      dom.helpButton.addEventListener("click", openHelp);
    }
    if (dom.helpCloseButton) {
      dom.helpCloseButton.addEventListener("click", closeHelp);
    }
    if (dom.helpDialog) {
      dom.helpDialog.addEventListener("click", (event) => {
        if (event.target !== dom.helpDialog) return;
        const rect = dom.helpDialog.getBoundingClientRect();
        const outside = event.clientX < rect.left || event.clientX > rect.right
          || event.clientY < rect.top || event.clientY > rect.bottom;
        if (outside) closeHelp();
      });
    }

    document.addEventListener("keydown", handleGlobalKeydown);

    document.addEventListener("click", (event) => {
      if (event.detail === 0) return;
      const target = event.target instanceof Element ? event.target : null;
      if (!target) return;
      const button = target.closest(".queue-item, .player-controls button, .timeline-flag, .flag-card button, .verdict-option input");
      if (button && typeof button.blur === "function") {
        button.blur();
      }
    });

    window.addEventListener("beforeunload", (event) => {
      if (state.saving || (state.clip && isDirty())) {
        event.preventDefault();
        event.returnValue = "";
      }
    });

    if (typeof ResizeObserver === "function" && dom.timelineTrack) {
      const observer = new ResizeObserver(() => {
        if (state.clip) drawWaveform();
      });
      observer.observe(dom.timelineTrack);
    }
    window.addEventListener("resize", () => {
      if (state.clip) drawWaveform();
    });
  }

  function stripTokenFromUrl() {
    try {
      const url = new URL(window.location.href);
      if (url.searchParams.has("token")) {
        url.searchParams.delete("token");
        window.history.replaceState(null, "", `${url.pathname}${url.search}${url.hash}`);
      }
    } catch (_) {
      /* ignore */
    }
  }

  async function init() {
    collectDom();
    stripTokenFromUrl();
    wireEvents();
    updateFormUI();
    await loadQueueAndRun();
    await startFromQueue();
  }

  init();
})();
