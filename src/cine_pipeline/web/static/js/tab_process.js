import { apiFetch, apiJson, showToast, uploadFileInChunks, withTokenQuery } from "./api.js";
import { closeReviewEditor, initReviewEditor, openReviewEditor } from "./review_editor.js";

const STAGE_LABELS = {
  s01_extract: "S01 Извлечение потоков",
  s02_audio_stems: "S02 Очистка звука (3 стемы)",
  s03_asr_diarize: "S03 ASR + диаризация",
  s03b_sub_sync: "S03b Синхронизация субтитров",
  s04_llm_translate: "S04 LLM-перевод (±3 мин)",
  s04b_subtitles: "S04b Экспорт SRT/ASS",
  s04c_voice_match: "S04c Подбор голосов",
  s05_tts_dub: "S05 Озвучка (TTS)",
  s06_mix_video: "S06 Сведение и MKV",
};

const ARTIFACT_LABELS = {
  "output_final.mkv": "Скачать output_final.mkv",
  "ru_subtitles.srt": "Скачать ru_subtitles.srt",
  "ru_subtitles.ass": "Скачать ru_subtitles.ass",
  "health_report.json": "Скачать health_report.json",
};

const QUALITY_PRESETS = {
  fast: {
    enable_audio_cleanup: true,
    audio_cleanup_mode: "fast",
    deep_cast_anchoring: false,
    enable_video_cleanup: false,
    enable_video_stabilize: false,
    enable_auto_crop_screen: false,
    mix_orig_vocals: false,
    max_llm_length_retries: 0,
  },
  balanced: {
    enable_audio_cleanup: true,
    audio_cleanup_mode: "full",
    dub_voice_mode: "voice_bank",
    deep_cast_anchoring: false,
    enable_video_cleanup: false,
    enable_video_stabilize: false,
    enable_auto_crop_screen: false,
    mix_orig_vocals: false,
    max_llm_length_retries: 1,
  },
  cinema: {
    enable_audio_cleanup: true,
    audio_cleanup_mode: "full",
    dub_voice_mode: "voice_bank",
    deep_cast_anchoring: true,
    enable_video_cleanup: true,
    enable_video_stabilize: true,
    enable_auto_crop_screen: false,
    mix_orig_vocals: false,
    max_llm_length_retries: 1,
  },
};

let container = null;
let currentJobId = "";
let eventSource = null;
let refreshInFlight = false;
let refreshQueued = false;
let castMembersCache = [];
let pendingSelectedCastIds = [];
let currentQualityPreset = "balanced";
let currentAudioCleanupMode = "full";
let currentMaxLlmRetries = 1;

function el(id) {
  return document.getElementById(id);
}

function appendEventLine(text) {
  const feed = el("proc-event-feed");
  if (!feed) return;
  const line = document.createElement("div");
  line.className = "event-line";
  line.textContent = text;
  feed.appendChild(line);
  while (feed.children.length > 120) {
    feed.firstChild.remove();
  }
  feed.scrollTop = feed.scrollHeight;
}

function setMode(mode) {
  const btnSub = el("mode-subtitles");
  const btnDub = el("mode-dub");
  if (mode === "subtitles") {
    btnSub.classList.add("is-selected");
    btnDub.classList.remove("is-selected");
    el("chk-tts-dub").checked = false;
  } else {
    btnDub.classList.add("is-selected");
    btnSub.classList.remove("is-selected");
    el("chk-tts-dub").checked = true;
  }
}

function updateBlindBanner() {
  const banner = el("blind-banner");
  const isBlind = el("chk-blind-mode").checked;
  banner.classList.toggle("is-blind", isBlind);
  el("blind-status-pill").textContent = isBlind ? "ВКЛ (Zero-Spoiler)" : "ВЫКЛ";
  el("blind-status-pill").className = isBlind ? "pill pill-info" : "pill pill-warn";
}

function renderStages(progress) {
  const list = el("proc-stage-list");
  list.textContent = "";
  const statuses = (progress && progress.stage_statuses) || {};
  for (const [stageId, label] of Object.entries(STAGE_LABELS)) {
    const st = statuses[stageId] || "pending";
    const row = document.createElement("div");
    row.className = "stage-row";

    const left = document.createElement("span");
    left.textContent = label;

    const right = document.createElement("div");
    right.className = "btn-row";

    const badge = document.createElement("span");
    badge.textContent = st;
    if (st === "done") badge.className = "pill pill-ok";
    else if (st === "failed") badge.className = "pill pill-fail";
    else if (st === "running") badge.className = "pill pill-info";
    else badge.className = "pill pill-muted";

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "btn btn-ghost btn-sm";
    resetBtn.textContent = "Сброс";
    resetBtn.disabled = !currentJobId;
    resetBtn.addEventListener("click", async () => {
      if (!currentJobId) return;
      try {
        const updated = await apiJson(`api/v1/jobs/${encodeURIComponent(currentJobId)}/reset/${encodeURIComponent(stageId)}`, {
          method: "POST",
        });
        renderJobStatus(updated);
        showToast(`Стадия ${stageId} сброшена`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    right.appendChild(badge);
    right.appendChild(resetBtn);
    row.appendChild(left);
    row.appendChild(right);
    list.appendChild(row);
  }
}

function renderArtifacts(jobId, artifacts) {
  const box = el("proc-artifacts");
  box.textContent = "";
  if (!jobId || !artifacts || artifacts.length === 0) {
    const p = document.createElement("p");
    p.className = "muted-text";
    p.textContent = "Готовые артефакты появятся после завершения этапов.";
    box.appendChild(p);
    return;
  }
  for (const name of artifacts) {
    const link = document.createElement("a");
    link.className = "btn btn-sm";
    link.href = withTokenQuery(`api/v1/jobs/${encodeURIComponent(jobId)}/artifacts/${encodeURIComponent(name)}`);
    link.download = name;
    link.textContent = ARTIFACT_LABELS[name] || name;
    box.appendChild(link);
  }
}

function applyJobToForm(job) {
  if (!job) return;
  const cfg = job.config || {};
  const videoPath = cfg.input_video || job.input_video || "";
  el("inp-video-path").value = videoPath;
  if (videoPath) {
    el("upload-status-text").textContent = `Выбрано из задачи ${job.job_id}: ${videoPath}`;
  }
  el("inp-ext-sub").value = cfg.external_subtitle_path || "";
  el("inp-job-id").value = "";

  if (job.subtitle_source) el("sel-subtitle-source").value = job.subtitle_source;
  if (job.dub_voice_mode) el("sel-dub-mode").value = job.dub_voice_mode;
  if (cfg.source_language) el("sel-source-language").value = cfg.source_language;
  if (cfg.target_language) el("sel-target-language").value = cfg.target_language;
  el("inp-min-speakers").value = cfg.diarization_min_speakers ?? "";
  el("inp-max-speakers").value = cfg.diarization_max_speakers ?? "";
  el("chk-deep-cast-anchoring").checked = Boolean(cfg.deep_cast_anchoring);
  pendingSelectedCastIds = Array.isArray(cfg.selected_voice_bank_ids) ? cfg.selected_voice_bank_ids : [];
  renderCastFilter(castMembersCache, pendingSelectedCastIds);

  el("chk-blind-mode").checked = job.blind_mode !== false;
  updateBlindBanner();

  if (typeof cfg.enable_audio_cleanup === "boolean") el("chk-audio-clean").checked = cfg.enable_audio_cleanup;
  if (typeof cfg.enable_sub_sync === "boolean") el("chk-sub-sync").checked = cfg.enable_sub_sync;
  if (typeof cfg.enable_translation === "boolean") el("chk-translate").checked = cfg.enable_translation;
  if (typeof cfg.enable_tts_dub === "boolean") el("chk-tts-dub").checked = cfg.enable_tts_dub;
  el("chk-mix-orig-vocals").checked = Boolean(cfg.mix_orig_vocals);
  if (typeof cfg.enable_video_cleanup === "boolean") el("chk-video-clean").checked = cfg.enable_video_cleanup;
  if (typeof cfg.enable_video_stabilize === "boolean") el("chk-video-stab").checked = cfg.enable_video_stabilize;
  if (typeof cfg.enable_auto_crop_screen === "boolean") el("chk-auto-crop").checked = cfg.enable_auto_crop_screen;

  setMode(cfg.enable_tts_dub === false ? "subtitles" : "dub");
  updateVoiceBankOptionsVisibility();
  currentAudioCleanupMode = cfg.audio_cleanup_mode === "fast" ? "fast" : "full";
  currentMaxLlmRetries = typeof cfg.max_llm_length_retries === "number" ? cfg.max_llm_length_retries : 1;
  if (cfg.quality_preset && ["fast", "balanced", "cinema", "custom"].includes(cfg.quality_preset)) {
    setPresetIndicator(cfg.quality_preset);
  } else {
    syncPresetStateFromForm();
  }
}

function setPresetIndicator(presetName) {
  currentQualityPreset = presetName;
  for (const key of ["fast", "balanced", "cinema"]) {
    const btn = el(`preset-${key}`);
    if (btn) btn.classList.toggle("is-selected", presetName === key);
  }
  const badge = el("preset-custom-badge");
  if (badge) badge.hidden = presetName !== "custom";
}

function applyQualityPreset(presetName) {
  const preset = QUALITY_PRESETS[presetName];
  if (!preset) return;
  el("chk-audio-clean").checked = preset.enable_audio_cleanup;
  currentAudioCleanupMode = preset.audio_cleanup_mode;
  currentMaxLlmRetries = preset.max_llm_length_retries;
  if (preset.dub_voice_mode) {
    el("sel-dub-mode").value = preset.dub_voice_mode;
  }
  el("chk-deep-cast-anchoring").checked = preset.deep_cast_anchoring;
  el("chk-video-clean").checked = preset.enable_video_cleanup;
  el("chk-video-stab").checked = preset.enable_video_stabilize;
  el("chk-auto-crop").checked = preset.enable_auto_crop_screen;
  el("chk-mix-orig-vocals").checked = preset.mix_orig_vocals;
  updateVoiceBankOptionsVisibility();
  setPresetIndicator(presetName);
}

function syncPresetStateFromForm() {
  const current = {
    enable_audio_cleanup: el("chk-audio-clean").checked,
    audio_cleanup_mode: currentAudioCleanupMode,
    dub_voice_mode: el("sel-dub-mode").value,
    deep_cast_anchoring: el("chk-deep-cast-anchoring").checked,
    enable_video_cleanup: el("chk-video-clean").checked,
    enable_video_stabilize: el("chk-video-stab").checked,
    enable_auto_crop_screen: el("chk-auto-crop").checked,
    mix_orig_vocals: el("chk-mix-orig-vocals").checked,
    max_llm_length_retries: currentMaxLlmRetries,
  };
  let matched = "custom";
  for (const [key, preset] of Object.entries(QUALITY_PRESETS)) {
    const isMatch = Object.entries(preset).every(([field, val]) => current[field] === val);
    if (isMatch) {
      matched = key;
      break;
    }
  }
  setPresetIndicator(matched);
}

function getSelectedCastIds() {
  const checked = [];
  document.querySelectorAll(".cast-filter-cb:checked").forEach((node) => {
    if (node.value) checked.push(node.value);
  });
  return checked;
}

function updateCastFilterCount() {
  const countNode = el("cast-filter-count");
  if (!countNode) return;
  const total = document.querySelectorAll(".cast-filter-cb").length;
  const selected = getSelectedCastIds().length;
  if (!total) {
    countNode.textContent = "Персонажи не добавлены";
  } else if (selected === 0) {
    countNode.textContent = `Все (${total})`;
  } else {
    countNode.textContent = `Выбрано ${selected} из ${total}`;
  }
}

function renderCastFilter(castMembers, selectedIds = null) {
  const list = el("cast-filter-list");
  if (!list) return;
  const activeSet = new Set(Array.isArray(selectedIds) ? selectedIds : getSelectedCastIds());
  list.textContent = "";
  if (!castMembers || !castMembers.length) {
    const empty = document.createElement("span");
    empty.className = "muted-text";
    empty.textContent = "Именные персонажи ещё не добавлены в банк голосов.";
    list.appendChild(empty);
    updateCastFilterCount();
    return;
  }
  for (const member of castMembers) {
    const label = document.createElement("label");
    label.className = "cast-filter-item";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.className = "cast-filter-cb";
    cb.value = member.id;
    cb.checked = activeSet.has(member.id);
    cb.addEventListener("change", () => {
      pendingSelectedCastIds = getSelectedCastIds();
      updateCastFilterCount();
    });
    const text = document.createElement("span");
    text.textContent = member.display_name || member.id;
    label.appendChild(cb);
    label.appendChild(text);
    list.appendChild(label);
  }
  updateCastFilterCount();
}

function updateVoiceBankOptionsVisibility() {
  const panel = el("voice-bank-options");
  const dubSelect = el("sel-dub-mode");
  const subBtn = el("mode-subtitles");
  if (!panel || !dubSelect || !subBtn) return;
  const isSubtitlesOnly = subBtn.classList.contains("is-selected");
  panel.hidden = isSubtitlesOnly || dubSelect.value !== "voice_bank";
}

function renderJobStatus(job) {
  if (!job) return;
  currentJobId = job.job_id;
  el("proc-active-job").textContent = job.job_id;
  const pill = el("proc-job-status");
  pill.textContent = job.status;
  if (job.status === "done") pill.className = "pill pill-ok";
  else if (job.status === "failed") pill.className = "pill pill-fail";
  else if (job.status === "running" || job.status === "queued") pill.className = "pill pill-info";
  else pill.className = "pill pill-muted";

  const pct = job.progress && typeof job.progress.percent === "number" ? job.progress.percent : 0;
  el("proc-progress-fill").style.width = `${pct}%`;
  el("proc-progress-pct").textContent = `${pct}%`;

  renderStages(job.progress);
  renderArtifacts(job.job_id, job.artifacts);
  el("btn-resume-job").disabled = !currentJobId;

  const reviewBtn = el("btn-open-review");
  if (reviewBtn) {
    const statuses = (job.progress && job.progress.stage_statuses) || {};
    const s04Done = statuses.s04_llm_translate === "done";
    const s04cReady =
      job.dub_voice_mode !== "voice_bank" || statuses.s04c_voice_match === "done";
    const isRunning = job.status === "running" || job.status === "queued";
    reviewBtn.hidden = !(s04Done && s04cReady);
    reviewBtn.disabled = isRunning;
    reviewBtn.title = isRunning
      ? "Доступно после остановки или завершения задачи"
      : "Открыть редактор реплик и голосов";
  }
}

async function refreshHealthCounters(jobId) {
  if (!jobId) return;
  try {
    const health = await apiJson(`api/v1/jobs/${encodeURIComponent(jobId)}/health`);
    el("m-total-seg").textContent = String(health.total_segments ?? 0);
    el("m-suspect-seg").textContent = String(health.suspect_segments ?? 0);
    el("m-translated").textContent = String(health.translated_lines ?? 0);
    el("m-tts-seg").textContent = String(health.tts_segments_synthesized ?? 0);
    el("m-errors").textContent = String(health.error_count ?? 0);
  } catch {
    // Keep previous numeric counters if health report is not ready yet.
  }
}

async function refreshLiveJobStatus(jobId) {
  if (!jobId || jobId !== currentJobId) return;
  if (refreshInFlight) {
    refreshQueued = true;
    return;
  }
  refreshInFlight = true;
  try {
    const fresh = await apiJson(`api/v1/jobs/${encodeURIComponent(jobId)}`);
    if (jobId === currentJobId) {
      renderJobStatus(fresh);
      await refreshHealthCounters(jobId);
    }
  } catch {
    // Keep previous view if transient poll fails.
  } finally {
    refreshInFlight = false;
    if (refreshQueued) {
      refreshQueued = false;
      refreshLiveJobStatus(jobId);
    }
  }
}

function connectSse(jobId) {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
  el("proc-event-feed").textContent = "";
  const url = withTokenQuery(`api/v1/jobs/${encodeURIComponent(jobId)}/events`);
  const es = new EventSource(url);
  eventSource = es;

  es.addEventListener("snapshot", (ev) => {
    const data = JSON.parse(ev.data);
    renderJobStatus(data);
    refreshHealthCounters(jobId);
  });

  const handleTelemetry = (ev) => {
    const data = JSON.parse(ev.data);
    const stagePart = data.stage ? `[${data.stage}] ` : "";
    const metricsPart = data.metrics ? ` ${JSON.stringify(data.metrics)}` : "";
    appendEventLine(`${stagePart}${data.event || "telemetry"}${metricsPart}`);
    refreshLiveJobStatus(jobId);
  };

  for (const name of ["job_start", "stage_start", "stage_end", "stage_skipped", "chunk_progress", "error", "job_done", "text_suppressed", "telemetry"]) {
    es.addEventListener(name, handleTelemetry);
  }

  es.addEventListener("job_end", async (ev) => {
    const data = JSON.parse(ev.data);
    appendEventLine(`job_end: ${data.status}${data.error_type ? ` (${data.error_type})` : ""}`);
    es.close();
    if (eventSource === es) eventSource = null;
    try {
      const fresh = await apiJson(`api/v1/jobs/${encodeURIComponent(jobId)}`);
      renderJobStatus(fresh);
      await refreshHealthCounters(jobId);
    } catch {
      // Ignore refresh error on closed job.
    }
  });

  es.onerror = () => {
    if (es.readyState === EventSource.CLOSED) {
      if (eventSource === es) eventSource = null;
    }
  };
}

async function handleVideoUpload(file) {
  if (!file) return;
  el("upload-status-text").textContent = `Загрузка ${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} МБ)...`;
  el("upload-progress-fill").style.width = "0%";
  try {
    const res = await uploadFileInChunks(file, ({ index, totalChunks, percent }) => {
      el("upload-progress-fill").style.width = `${percent}%`;
      el("upload-status-text").textContent = `Чанк ${index} / ${totalChunks} (${percent}%)`;
    });
    el("inp-video-path").value = res.relative_path;
    el("upload-status-text").textContent = `Загружено: ${res.relative_path}`;
    showToast("Видео загружено на сервер");
  } catch (err) {
    el("upload-status-text").textContent = `Ошибка загрузки: ${err.message}`;
    showToast(err.message, true);
  }
}

export function initProcessTab(root) {
  container = root;
  container.innerHTML = `
    <div class="panel-grid">
      <div class="col-7">
        <div class="studio-card">
          <div class="card-header">
            <h2 class="card-title">Запуск конвейера</h2>
            <div class="btn-row">
              <select id="proc-existing-jobs" aria-label="Существующие задачи"></select>
            </div>
          </div>

          <div id="video-dropzone" class="dropzone" tabindex="0" role="button" aria-label="Загрузить видеофайл">
            <p style="margin:0 0 6px; font-weight:600;">Перетащите MKV/MP4 сюда или выберите файл</p>
            <p id="upload-status-text" class="muted-text">Чанковая загрузка по 8 МБ для больших видеофайлов</p>
            <input id="video-file-input" type="file" accept="video/*,.mkv,.mp4,.mov,.avi" hidden>
            <div class="progress-track" style="margin-top:10px;">
              <div id="upload-progress-fill" class="progress-fill"></div>
            </div>
          </div>

          <div class="field-grid">
            <div class="field-group">
              <label for="inp-job-id">ID задачи (опционально)</label>
              <input id="inp-job-id" type="text" placeholder="Автоматически (job_...)">
            </div>
            <div class="field-group">
              <label for="inp-video-path">Путь к видеофайлу</label>
              <input id="inp-video-path" type="text" placeholder="uploads/...">
            </div>
          </div>

          <div class="mode-switch">
            <button id="mode-subtitles" class="mode-option" type="button">
              <strong>Только субтитры</strong>
              <span>SRT + ASS + очистка и ремукс MKV без дубляжа</span>
            </button>
            <button id="mode-dub" class="mode-option is-selected" type="button">
              <strong>Полный дубляж</strong>
              <span>Субтитры + озвучка + M&E дакинг + MKV</span>
            </button>
          </div>

          <div class="preset-section">
            <div class="preset-header">
              <span class="preset-title">Пресет скорости и качества</span>
              <span id="preset-custom-badge" class="pill pill-warn" hidden>Свой</span>
            </div>
            <div id="quality-preset-switch" class="preset-switch">
              <button id="preset-fast" class="preset-option" type="button">
                <strong>Быстрый</strong>
                <span>YouTube / чистое видео</span>
              </button>
              <button id="preset-balanced" class="preset-option is-selected" type="button">
                <strong>Сбалансированный</strong>
                <span>Фильмы и сериалы</span>
              </button>
              <button id="preset-cinema" class="preset-option" type="button">
                <strong>Максимум / Экранка</strong>
                <span>Сложные сцены и экранка</span>
              </button>
            </div>
          </div>

          <div class="field-grid">
            <div class="field-group">
              <label for="sel-source-language">Язык оригинала (ASR)</label>
              <select id="sel-source-language">
                <option value="en" selected>Английский (en)</option>
                <option value="auto">Автоопределение (auto)</option>
                <option value="ja">Японский (ja)</option>
                <option value="zh">Китайский (zh)</option>
                <option value="ko">Корейский (ko)</option>
                <option value="fr">Французский (fr)</option>
                <option value="de">Немецкий (de)</option>
                <option value="es">Испанский (es)</option>
                <option value="it">Итальянский (it)</option>
                <option value="pt">Португальский (pt)</option>
                <option value="uk">Украинский (uk)</option>
                <option value="ru">Русский (ru)</option>
              </select>
            </div>
            <div class="field-group">
              <label for="sel-target-language">Язык перевода и озвучки</label>
              <select id="sel-target-language">
                <option value="ru" selected>Русский (ru)</option>
                <option value="en">Английский (en)</option>
                <option value="uk">Украинский (uk)</option>
                <option value="de">Немецкий (de)</option>
                <option value="fr">Французский (fr)</option>
                <option value="es">Испанский (es)</option>
                <option value="it">Итальянский (it)</option>
                <option value="pt">Португальский (pt)</option>
                <option value="zh">Китайский (zh)</option>
                <option value="ja">Японский (ja)</option>
                <option value="ko">Корейский (ko)</option>
              </select>
            </div>
          </div>

          <div class="field-grid">
            <div class="field-group">
              <label for="sel-subtitle-source">Источник субтитров</label>
              <select id="sel-subtitle-source">
                <option value="auto">Авто (встроенные / ASR)</option>
                <option value="internal_embedded">Встроенные в MKV</option>
                <option value="external_file">Внешний файл (.srt/.ass)</option>
                <option value="asr_only">Только ASR (Whisper + Parakeet)</option>
              </select>
            </div>
            <div class="field-group">
              <label for="sel-dub-mode">Режим озвучки</label>
              <select id="sel-dub-mode">
                <option value="source_clone">Клонирование голоса (source_clone)</option>
                <option value="voice_bank">Банк голосов + лицо (voice_bank)</option>
              </select>
            </div>
          </div>

          <div id="voice-bank-options" class="collapsible-section" style="margin-bottom:14px;" hidden>
            <label class="check-row" style="font-weight:600;margin-bottom:8px;">
              <input id="chk-deep-cast-anchoring" type="checkbox">
              Сверхрежим подбора голосов (глубокий анализ лиц и голоса в видео)
            </label>
            <details id="cast-filter-details">
              <summary class="collapsible-summary">
                <span>Фильтр персонажей (Cast Filter)</span>
                <span id="cast-filter-count" class="muted-text">Все персонажи</span>
              </summary>
              <div class="collapsible-body">
                <div class="cast-filter-toolbar">
                  <span class="muted-text">Если ничего не выбрано, доступны все персонажи из банка.</span>
                  <div class="btn-row">
                    <button id="btn-cast-select-all" class="btn btn-sm" type="button">Выбрать всех</button>
                    <button id="btn-cast-clear-all" class="btn btn-sm" type="button">Снять выбор</button>
                  </div>
                </div>
                <div id="cast-filter-list" class="cast-filter-grid"></div>
              </div>
            </details>
          </div>

          <div class="field-group">
            <label for="inp-ext-sub">Внешние субтитры (если выбран внешний файл)</label>
            <input id="inp-ext-sub" type="text" placeholder="uploads/subs_en.srt">
          </div>

          <div id="blind-banner" class="blind-banner is-blind">
            <div>
              <label class="check-row" style="font-weight:600;">
                <input id="chk-blind-mode" type="checkbox" checked>
                Слепой режим (Zero-Spoiler)
              </label>
              <p class="muted-text" style="margin-top:2px;">Скрывает транскрипты, переводы, глоссарий и имена в логах и SSE.</p>
            </div>
            <span id="blind-status-pill" class="pill pill-info">ВКЛ (Zero-Spoiler)</span>
          </div>

          <details id="advanced-options-details" class="collapsible-section" style="margin-bottom:16px;">
            <summary class="collapsible-summary">
              <span>Расширенные параметры этапов и видео</span>
              <span class="muted-text">спикеры, аудио-стемы, 2D-автокроп</span>
            </summary>
            <div class="collapsible-body">
              <div class="field-grid">
                <div class="field-group">
                  <label for="inp-min-speakers">Мин. спикеров (опционально)</label>
                  <input id="inp-min-speakers" type="number" min="1" step="1" placeholder="Авто">
                </div>
                <div class="field-group">
                  <label for="inp-max-speakers">Макс. спикеров (опционально)</label>
                  <input id="inp-max-speakers" type="number" min="1" step="1" placeholder="Авто">
                </div>
              </div>
              <div class="field-grid">
                <label class="check-row"><input id="chk-audio-clean" type="checkbox" checked> Очистка звука (3 стемы)</label>
                <label class="check-row"><input id="chk-sub-sync" type="checkbox" checked> Синхронизация субтитров</label>
                <label class="check-row"><input id="chk-translate" type="checkbox" checked> LLM-перевод</label>
                <label class="check-row"><input id="chk-tts-dub" type="checkbox" checked> Озвучка (TTS)</label>
                <label class="check-row"><input id="chk-mix-orig-vocals" type="checkbox"> Подмешивать оригинальный вокал в паузах</label>
                <label class="check-row"><input id="chk-video-clean" type="checkbox" checked> Видео-очистка (hqdn3d)</label>
                <label class="check-row"><input id="chk-video-stab" type="checkbox"> Стабилизация (vidstab)</label>
                <label class="check-row"><input id="chk-auto-crop" type="checkbox"> Автообрезка экрана (2D) <span class="muted-text">(опционально для экранки)</span></label>
              </div>
            </div>
          </details>

          <div class="btn-row">
            <button id="btn-start-job" class="btn btn-primary" type="button">Запустить</button>
            <button id="btn-resume-job" class="btn" type="button" disabled>Продолжить</button>
          </div>
        </div>
      </div>

      <div class="col-5">
        <div class="studio-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Телеметрия задачи</h2>
              <p class="muted-text">ID: <span id="proc-active-job" class="mono">—</span></p>
            </div>
            <span id="proc-job-status" class="pill pill-muted">Ожидание</span>
          </div>

          <div style="display:flex; justify-content:space-between; font-size:0.82rem; margin-bottom:5px;">
            <span>Общий прогресс</span>
            <span id="proc-progress-pct" class="tabular">0%</span>
          </div>
          <div class="progress-track">
            <div id="proc-progress-fill" class="progress-fill"></div>
          </div>

          <div class="metrics-strip">
            <div class="metric-cell"><div class="metric-label">Сегменты</div><div id="m-total-seg" class="metric-value">0</div></div>
            <div class="metric-cell"><div class="metric-label">Подозрит.</div><div id="m-suspect-seg" class="metric-value">0</div></div>
            <div class="metric-cell"><div class="metric-label">Переведено</div><div id="m-translated" class="metric-value">0</div></div>
            <div class="metric-cell"><div class="metric-label">Озвучено</div><div id="m-tts-seg" class="metric-value">0</div></div>
            <div class="metric-cell"><div class="metric-label">Ошибки</div><div id="m-errors" class="metric-value">0</div></div>
          </div>

          <h3 class="section-heading">Стадии</h3>
          <div id="proc-stage-list" class="stage-list"></div>

          <div class="btn-row" style="margin:10px 0 4px;">
            <button id="btn-open-review" class="btn" type="button" hidden>Редактор реплик</button>
          </div>

          <h3 class="section-heading">Артефакты</h3>
          <div id="proc-artifacts" class="btn-row" style="margin-bottom:14px;"></div>

          <h3 class="section-heading">Журнал событий (SSE)</h3>
          <div id="proc-event-feed" class="event-feed"></div>
        </div>
      </div>

      <div id="review-editor-mount" class="col-12" hidden></div>
    </div>
  `;

  const dropzone = el("video-dropzone");
  const fileInput = el("video-file-input");

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dropzone.classList.add("is-dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
  dropzone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dropzone.classList.remove("is-dragover");
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file) handleVideoUpload(file);
  });
  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) handleVideoUpload(file);
  });

  el("mode-subtitles").addEventListener("click", () => {
    setMode("subtitles");
    updateVoiceBankOptionsVisibility();
  });
  el("mode-dub").addEventListener("click", () => {
    setMode("dub");
    updateVoiceBankOptionsVisibility();
  });
  el("sel-dub-mode").addEventListener("change", () => {
    updateVoiceBankOptionsVisibility();
    syncPresetStateFromForm();
  });
  for (const presetKey of ["fast", "balanced", "cinema"]) {
    el(`preset-${presetKey}`).addEventListener("click", () => applyQualityPreset(presetKey));
  }
  for (const ctrlId of [
    "chk-audio-clean",
    "chk-deep-cast-anchoring",
    "chk-video-clean",
    "chk-video-stab",
    "chk-auto-crop",
    "chk-mix-orig-vocals",
  ]) {
    el(ctrlId).addEventListener("change", () => {
      if (ctrlId === "chk-audio-clean" && !el("chk-audio-clean").checked) {
        currentAudioCleanupMode = "full";
      }
      syncPresetStateFromForm();
    });
  }
  el("btn-cast-select-all").addEventListener("click", () => {
    document.querySelectorAll(".cast-filter-cb").forEach((cb) => { cb.checked = true; });
    pendingSelectedCastIds = getSelectedCastIds();
    updateCastFilterCount();
  });
  el("btn-cast-clear-all").addEventListener("click", () => {
    document.querySelectorAll(".cast-filter-cb").forEach((cb) => { cb.checked = false; });
    pendingSelectedCastIds = [];
    updateCastFilterCount();
  });
  el("chk-blind-mode").addEventListener("change", updateBlindBanner);
  applyQualityPreset("balanced");

  el("proc-existing-jobs").addEventListener("change", async (ev) => {
    const jid = ev.target.value;
    if (!jid) return;
    closeReviewEditor();
    try {
      const job = await apiJson(`api/v1/jobs/${encodeURIComponent(jid)}`);
      applyJobToForm(job);
      renderJobStatus(job);
      connectSse(jid);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  el("btn-start-job").addEventListener("click", async () => {
    const inputVideo = el("inp-video-path").value.trim();
    if (!inputVideo) {
      showToast("Сначала загрузите видео или укажите путь", true);
      return;
    }
    const rawMinSpk = el("inp-min-speakers").value.trim();
    const rawMaxSpk = el("inp-max-speakers").value.trim();
    const minSpeakers = rawMinSpk ? Number.parseInt(rawMinSpk, 10) : null;
    const maxSpeakers = rawMaxSpk ? Number.parseInt(rawMaxSpk, 10) : null;
    if (minSpeakers !== null && maxSpeakers !== null && minSpeakers > maxSpeakers) {
      showToast("Мин. спикеров не может быть больше макс. спикеров", true);
      return;
    }
    const payload = {
      job_id: el("inp-job-id").value.trim() || undefined,
      input_video: inputVideo,
      source_language: el("sel-source-language").value,
      target_language: el("sel-target-language").value,
      subtitle_source: el("sel-subtitle-source").value,
      external_subtitle_path: el("inp-ext-sub").value.trim() || null,
      dub_voice_mode: el("sel-dub-mode").value,
      selected_voice_bank_ids: getSelectedCastIds(),
      deep_cast_anchoring: el("chk-deep-cast-anchoring").checked,
      diarization_min_speakers: minSpeakers,
      diarization_max_speakers: maxSpeakers,
      blind_mode: el("chk-blind-mode").checked,
      quality_preset: currentQualityPreset,
      audio_cleanup_mode: currentAudioCleanupMode,
      max_llm_length_retries: currentMaxLlmRetries,
      enable_audio_cleanup: el("chk-audio-clean").checked,
      enable_sub_sync: el("chk-sub-sync").checked,
      enable_translation: el("chk-translate").checked,
      enable_tts_dub: el("chk-tts-dub").checked,
      mix_orig_vocals: el("chk-mix-orig-vocals").checked,
      enable_video_cleanup: el("chk-video-clean").checked,
      enable_video_stabilize: el("chk-video-stab").checked,
      enable_auto_crop_screen: el("chk-auto-crop").checked,
    };
    try {
      closeReviewEditor();
      const job = await apiJson("api/v1/jobs", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      showToast(`Задача ${job.job_id} запущена`);
      renderJobStatus(job);
      connectSse(job.job_id);
      await refreshProcessTab();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  el("btn-resume-job").addEventListener("click", async () => {
    if (!currentJobId) return;
    closeReviewEditor();
    try {
      const job = await apiJson(`api/v1/jobs/${encodeURIComponent(currentJobId)}/resume`, {
        method: "POST",
      });
      showToast(`Задача ${currentJobId} возобновлена`);
      renderJobStatus(job);
      connectSse(currentJobId);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  initReviewEditor(el("review-editor-mount"), {
    onSavedAndResumed: (job) => {
      renderJobStatus(job);
      connectSse(job.job_id);
    },
  });

  el("btn-open-review").addEventListener("click", () => {
    if (!currentJobId) return;
    openReviewEditor(currentJobId);
  });

  renderStages(null);
  renderArtifacts("", []);
}

export async function refreshProcessTab() {
  try {
    const data = await apiJson("api/v1/jobs");
    const select = el("proc-existing-jobs");
    if (!select) return;
    const prev = currentJobId || select.value;
    select.textContent = "";
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = data.jobs.length ? "Выбрать задачу..." : "Нет задач";
    select.appendChild(placeholder);
    for (const job of data.jobs) {
      const opt = document.createElement("option");
      opt.value = job.job_id;
      opt.textContent = `${job.job_id} (${job.status}, ${job.progress.percent}%)`;
      if (job.job_id === prev) opt.selected = true;
      select.appendChild(opt);
    }
    try {
      const vbData = await apiJson("api/v1/voice-bank");
      castMembersCache = Array.isArray(vbData.cast) ? vbData.cast : [];
      renderCastFilter(castMembersCache, pendingSelectedCastIds);
    } catch {
      // Ignore if voice bank endpoint is unavailable during startup.
    }
  } catch {
    // Handled by unauthorized handler if needed.
  }
}
