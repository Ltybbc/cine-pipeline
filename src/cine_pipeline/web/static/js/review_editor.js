import { apiJson, showToast, withTokenQuery } from "./api.js";

let mountNode = null;
let onSavedCallback = null;
let currentJobId = "";
let reviewData = null;
let drafts = new Map();
let speakerFilter = "all";
let activeAudio = null;
let activePlayButton = null;

function el(id) {
  return document.getElementById(id);
}

function formatTimecode(sec) {
  const safe = Math.max(0, Number(sec) || 0);
  const totalTenths = Math.round(safe * 10);
  const tenths = totalTenths % 10;
  const totalSec = Math.floor(totalTenths / 10);
  const hours = Math.floor(totalSec / 3600);
  const minutes = Math.floor((totalSec % 3600) / 60);
  const seconds = totalSec % 60;
  const mm = String(minutes).padStart(2, "0");
  const ss = String(seconds).padStart(2, "0");
  if (hours > 0) {
    return `${hours}:${mm}:${ss}.${tenths}`;
  }
  return `${mm}:${ss}.${tenths}`;
}

function stopActiveAudio() {
  if (activeAudio) {
    activeAudio.pause();
    activeAudio.src = "";
    activeAudio = null;
  }
  if (activePlayButton) {
    activePlayButton.textContent = "▶";
    activePlayButton.classList.remove("is-playing");
    activePlayButton = null;
  }
}

function toggleClipPlayback(btn, line) {
  if (!currentJobId || !reviewData || !reviewData.has_audio) return;
  if (activePlayButton === btn && activeAudio && !activeAudio.paused) {
    stopActiveAudio();
    return;
  }
  stopActiveAudio();

  const url = withTokenQuery(
    `api/v1/jobs/${encodeURIComponent(currentJobId)}/audio_clip?start=${encodeURIComponent(line.start)}&end=${encodeURIComponent(line.end)}`
  );
  const audio = new Audio(url);
  activeAudio = audio;
  activePlayButton = btn;
  btn.textContent = "⏹";
  btn.classList.add("is-playing");

  audio.addEventListener("ended", () => {
    if (activeAudio === audio) {
      stopActiveAudio();
    }
  });
  audio.addEventListener("error", () => {
    if (activeAudio === audio) {
      stopActiveAudio();
    }
    showToast("Не удалось воспроизвести фрагмент аудио", true);
  });
  audio.play().catch(() => {
    if (activeAudio === audio) {
      stopActiveAudio();
    }
  });
}

function resetDraftsFromData() {
  drafts = new Map();
  if (!reviewData || !Array.isArray(reviewData.lines)) return;
  for (const line of reviewData.lines) {
    drafts.set(line.id, {
      ru_text: line.ru_text || "",
      voice_id: line.voice_id || "",
    });
  }
}

function isLineDirty(line) {
  const draft = drafts.get(line.id);
  if (!draft) return false;
  return draft.ru_text !== (line.ru_text || "") || draft.voice_id !== (line.voice_id || "");
}

function countDirtyLines() {
  if (!reviewData || !Array.isArray(reviewData.lines)) return 0;
  let dirty = 0;
  for (const line of reviewData.lines) {
    if (isLineDirty(line)) dirty += 1;
  }
  return dirty;
}

function updateDirtySummary() {
  const badge = el("review-dirty-count");
  if (!badge) return;
  const count = countDirtyLines();
  badge.textContent = `Изменено: ${count}`;
  badge.className = count > 0 ? "pill pill-warn" : "pill pill-muted";
}

function buildVoiceSelect(selectedVoiceId, availableVoices) {
  const select = document.createElement("select");
  select.className = "review-voice-select";

  const emptyOpt = document.createElement("option");
  emptyOpt.value = "";
  emptyOpt.textContent = "По умолчанию (голос спикера / клон)";
  if (!selectedVoiceId) emptyOpt.selected = true;
  select.appendChild(emptyOpt);

  const castVoices = (availableVoices || []).filter((v) => v.entry_type === "cast");
  const archVoices = (availableVoices || []).filter((v) => v.entry_type === "archetype");

  if (castVoices.length > 0) {
    const grpCast = document.createElement("optgroup");
    grpCast.label = "Персонажи (Cast)";
    for (const v of castVoices) {
      const opt = document.createElement("option");
      opt.value = v.id;
      opt.textContent = `${v.display_name} (${v.gender}${v.is_rumor ? ", слух" : ""})`;
      if (v.id === selectedVoiceId) opt.selected = true;
      grpCast.appendChild(opt);
    }
    select.appendChild(grpCast);
  }

  if (archVoices.length > 0) {
    const grpArch = document.createElement("optgroup");
    grpArch.label = "Архетипы";
    for (const v of archVoices) {
      const opt = document.createElement("option");
      opt.value = v.id;
      opt.textContent = `${v.display_name} (${v.gender})`;
      if (v.id === selectedVoiceId) opt.selected = true;
      grpArch.appendChild(opt);
    }
    select.appendChild(grpArch);
  }

  return select;
}

function renderRows() {
  const tbody = el("review-table-body");
  if (!tbody || !reviewData) return;
  stopActiveAudio();
  tbody.textContent = "";

  const lines = reviewData.lines || [];
  const visible =
    speakerFilter === "all"
      ? lines
      : lines.filter((ln) => ln.speaker_id === speakerFilter);

  if (visible.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 3;
    td.className = "muted-text";
    td.textContent = "Нет реплик для отображения.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    updateDirtySummary();
    return;
  }

  for (const line of visible) {
    const draft = drafts.get(line.id) || {
      ru_text: line.ru_text || "",
      voice_id: line.voice_id || "",
    };

    const tr = document.createElement("tr");
    tr.className = `review-row${isLineDirty(line) ? " is-dirty" : ""}`;
    tr.dataset.lineId = String(line.id);

    // Col 1: Timecode + speaker + play button
    const tdTime = document.createElement("td");
    tdTime.className = "review-time-cell";

    const tcWrap = document.createElement("div");
    tcWrap.className = "review-timecode mono";
    tcWrap.textContent = `${formatTimecode(line.start)} → ${formatTimecode(line.end)}`;

    const metaRow = document.createElement("div");
    metaRow.className = "review-time-actions";

    const spkPill = document.createElement("span");
    spkPill.className = "pill pill-muted mono";
    spkPill.textContent = line.speaker_id;

    const playBtn = document.createElement("button");
    playBtn.type = "button";
    playBtn.className = "btn btn-ghost btn-sm review-play-btn";
    playBtn.textContent = "▶";
    playBtn.title = reviewData.has_audio
      ? "Прослушать оригинальный фрагмент"
      : "Исходное аудио недоступно";
    playBtn.disabled = !reviewData.has_audio;
    playBtn.addEventListener("click", () => toggleClipPlayback(playBtn, line));

    metaRow.appendChild(playBtn);
    metaRow.appendChild(spkPill);
    tdTime.appendChild(tcWrap);
    tdTime.appendChild(metaRow);

    // Col 2: Voice selector + apply-to-speaker button
    const tdVoice = document.createElement("td");
    tdVoice.className = "review-voice-cell";

    const voiceSelect = buildVoiceSelect(draft.voice_id, reviewData.available_voices);
    voiceSelect.addEventListener("change", () => {
      draft.voice_id = voiceSelect.value;
      drafts.set(line.id, draft);
      tr.classList.toggle("is-dirty", isLineDirty(line));
      updateDirtySummary();
    });

    const applyAllBtn = document.createElement("button");
    applyAllBtn.type = "button";
    applyAllBtn.className = "btn btn-ghost btn-sm review-apply-all-btn";
    applyAllBtn.textContent = "Всем для спикера";
    applyAllBtn.title = "Применить ко всем репликам этого спикера";
    applyAllBtn.addEventListener("click", () => {
      const chosen = voiceSelect.value;
      let changedCount = 0;
      for (const item of reviewData.lines) {
        if (item.speaker_id === line.speaker_id) {
          const itemDraft = drafts.get(item.id);
          if (itemDraft) {
            itemDraft.voice_id = chosen;
            drafts.set(item.id, itemDraft);
            changedCount += 1;
          }
        }
      }
      renderRows();
      showToast(`Голос применён к ${changedCount} репликам (${line.speaker_id})`);
    });

    tdVoice.appendChild(voiceSelect);
    tdVoice.appendChild(applyAllBtn);

    // Col 3: EN reference + editable Russian text
    const tdText = document.createElement("td");
    tdText.className = "review-text-cell";

    const enHint = document.createElement("div");
    enHint.className = "review-en-hint";
    enHint.textContent = line.en_text || "—";

    const ruInput = document.createElement("textarea");
    ruInput.className = "review-ru-input";
    ruInput.rows = 2;
    ruInput.value = draft.ru_text;
    ruInput.addEventListener("input", () => {
      draft.ru_text = ruInput.value;
      drafts.set(line.id, draft);
      tr.classList.toggle("is-dirty", isLineDirty(line));
      updateDirtySummary();
    });

    tdText.appendChild(enHint);
    tdText.appendChild(ruInput);

    tr.appendChild(tdTime);
    tr.appendChild(tdVoice);
    tr.appendChild(tdText);
    tbody.appendChild(tr);
  }

  updateDirtySummary();
}

function renderEditorShell() {
  if (!mountNode || !reviewData) return;
  const speakers = Array.from(new Set((reviewData.lines || []).map((ln) => ln.speaker_id))).sort();

  mountNode.innerHTML = `
    <div class="studio-card review-card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Редактор реплик — <span class="mono">${reviewData.job_id}</span></h2>
          <p class="muted-text">Правка диаризации, голосов и русского текста перед сборкой S04b → S05 → S06</p>
        </div>
        <div class="btn-row">
          <span id="review-dirty-count" class="pill pill-muted">Изменено: 0</span>
          <button id="btn-review-reset" class="btn btn-ghost btn-sm" type="button">Сбросить правки</button>
          <button id="btn-review-close" class="btn btn-ghost btn-sm" type="button">Закрыть</button>
        </div>
      </div>

      <div class="review-toolbar">
        <div class="btn-row">
          <label for="review-speaker-filter" style="margin:0;">Спикер:</label>
          <select id="review-speaker-filter" style="width:auto; min-width:160px;">
            <option value="all">Все спикеры (${reviewData.lines.length})</option>
          </select>
        </div>
        <button id="btn-review-save-resume" class="btn btn-primary" type="button">
          Сохранить и переозвучить (S04b → S06)
        </button>
      </div>

      <div class="review-table-wrap">
        <table class="data-table review-table">
          <thead>
            <tr>
              <th style="width:170px;">Таймкод / Аудио</th>
              <th style="width:270px;">Голос / Персонаж</th>
              <th>Русский текст (и EN-оригинал)</th>
            </tr>
          </thead>
          <tbody id="review-table-body"></tbody>
        </table>
      </div>
    </div>
  `;

  const filterSelect = el("review-speaker-filter");
  for (const spk of speakers) {
    const cnt = reviewData.lines.filter((ln) => ln.speaker_id === spk).length;
    const opt = document.createElement("option");
    opt.value = spk;
    opt.textContent = `${spk} (${cnt})`;
    if (spk === speakerFilter) opt.selected = true;
    filterSelect.appendChild(opt);
  }

  filterSelect.addEventListener("change", () => {
    speakerFilter = filterSelect.value || "all";
    renderRows();
  });

  el("btn-review-reset").addEventListener("click", () => {
    resetDraftsFromData();
    renderRows();
    showToast("Несохранённые правки сброшены");
  });

  el("btn-review-close").addEventListener("click", () => {
    closeReviewEditor();
  });

  el("btn-review-save-resume").addEventListener("click", async () => {
    await saveAndResynthesize();
  });

  renderRows();
}

async function saveAndResynthesize() {
  if (!currentJobId || !reviewData) return;
  const btn = el("btn-review-save-resume");
  if (btn) btn.disabled = true;
  stopActiveAudio();

  try {
    const payloadLines = [];
    for (const line of reviewData.lines) {
      const draft = drafts.get(line.id);
      if (!draft) continue;
      const cleanRu = draft.ru_text.trim();
      if (!cleanRu) {
        showToast(`Пустой русский текст в реплике #${line.id}`, true);
        if (btn) btn.disabled = false;
        return;
      }
      payloadLines.push({
        id: line.id,
        ru_text: cleanRu,
        voice_override: draft.voice_id ? draft.voice_id : null,
      });
    }

    await apiJson(`api/v1/jobs/${encodeURIComponent(currentJobId)}/review`, {
      method: "POST",
      body: JSON.stringify({ lines: payloadLines }),
    });

    const resumedJob = await apiJson(`api/v1/jobs/${encodeURIComponent(currentJobId)}/resume`, {
      method: "POST",
    });

    showToast("Правки сохранены, запущена переозвучка S04b → S06");
    closeReviewEditor();
    if (onSavedCallback) {
      onSavedCallback(resumedJob);
    }
  } catch (err) {
    showToast(err.message || "Ошибка сохранения правок", true);
    if (btn) btn.disabled = false;
  }
}

export function initReviewEditor(mountEl, { onSavedAndResumed } = {}) {
  mountNode = mountEl;
  onSavedCallback = onSavedAndResumed || null;
}

export async function openReviewEditor(jobId) {
  if (!mountNode || !jobId) return;
  stopActiveAudio();
  currentJobId = jobId;
  speakerFilter = "all";
  mountNode.hidden = false;
  mountNode.innerHTML = `<div class="studio-card"><p class="muted-text">Загрузка реплик...</p></div>`;

  try {
    reviewData = await apiJson(`api/v1/jobs/${encodeURIComponent(jobId)}/review`);
    resetDraftsFromData();
    renderEditorShell();
    mountNode.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    mountNode.innerHTML = "";
    mountNode.hidden = true;
    showToast(err.message || "Не удалось открыть редактор реплик", true);
  }
}

export function closeReviewEditor() {
  stopActiveAudio();
  currentJobId = "";
  reviewData = null;
  drafts = new Map();
  if (mountNode) {
    mountNode.innerHTML = "";
    mountNode.hidden = true;
  }
}

export function isReviewEditorOpen() {
  return Boolean(mountNode && !mountNode.hidden && currentJobId);
}
