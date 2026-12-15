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
  s05_tts_dub: "S05 Русский дубляж (TTS)",
  s06_mix_video: "S06 Сведение и MKV",
};

const ARTIFACT_LABELS = {
  "output_final.mkv": "Скачать output_final.mkv",
  "ru_subtitles.srt": "Скачать ru_subtitles.srt",
  "ru_subtitles.ass": "Скачать ru_subtitles.ass",
  "health_report.json": "Скачать health_report.json",
};

let container = null;
let currentJobId = "";
let eventSource = null;
let refreshInFlight = false;
let refreshQueued = false;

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
  el("inp-min-speakers").value = cfg.diarization_min_speakers ?? "";
  el("inp-max-speakers").value = cfg.diarization_max_speakers ?? "";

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
            <p id="upload-status-text" class="muted-text">Чанковая загрузка по 8 МБ — безопасно для туннеля и больших файлов</p>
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
              <strong>Mode 1: Только субтитры</strong>
              <span>SRT + ASS + очистка и ремукс MKV без дубляжа</span>
            </button>
            <button id="mode-dub" class="mode-option is-selected" type="button">
              <strong>Mode 2: Полный дубляж</strong>
              <span>Субтитры + русский TTS + M&E дакинг + MKV</span>
            </button>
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
                <option value="source_clone">Клонирование голоса (SOURCE_CLONE)</option>
                <option value="voice_bank">Банк голосов + лицо (VOICE_BANK)</option>
              </select>
            </div>
          </div>

          <div class="field-group">
            <label for="inp-ext-sub">Внешние субтитры (если выбран внешний файл)</label>
            <input id="inp-ext-sub" type="text" placeholder="uploads/subs_en.srt">
          </div>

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

          <div class="field-grid" style="margin-bottom:16px;">
            <label class="check-row"><input id="chk-audio-clean" type="checkbox" checked> Очистка звука (3 стемы)</label>
            <label class="check-row"><input id="chk-sub-sync" type="checkbox" checked> Синхронизация субтитров</label>
            <label class="check-row"><input id="chk-translate" type="checkbox" checked> Локальный LLM-перевод</label>
            <label class="check-row"><input id="chk-tts-dub" type="checkbox" checked> Русский дубляж (TTS)</label>
            <label class="check-row"><input id="chk-mix-orig-vocals" type="checkbox"> Подмешивать оригинальный вокал в паузах</label>
            <label class="check-row"><input id="chk-video-clean" type="checkbox" checked> Видео-очистка (hqdn3d)</label>
            <label class="check-row"><input id="chk-video-stab" type="checkbox"> Стабилизация (vidstab)</label>
            <label class="check-row"><input id="chk-auto-crop" type="checkbox"> Автообрезка экрана (mvedges)</label>
          </div>

          <div class="btn-row">
            <button id="btn-start-job" class="btn btn-primary" type="button">Запустить</button>
            <button id="btn-resume-job" class="btn" type="button" disabled>Продолжить (Resume)</button>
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

          <h3 class="section-heading">SSE-поток (без спойлеров)</h3>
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

  el("mode-subtitles").addEventListener("click", () => setMode("subtitles"));
  el("mode-dub").addEventListener("click", () => setMode("dub"));
  el("chk-blind-mode").addEventListener("change", updateBlindBanner);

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
      subtitle_source: el("sel-subtitle-source").value,
      external_subtitle_path: el("inp-ext-sub").value.trim() || null,
      dub_voice_mode: el("sel-dub-mode").value,
      diarization_min_speakers: minSpeakers,
      diarization_max_speakers: maxSpeakers,
      blind_mode: el("chk-blind-mode").checked,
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
  } catch {
    // Handled by unauthorized handler if needed.
  }
}
