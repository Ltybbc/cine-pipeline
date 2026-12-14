import { apiJson, showToast } from "./api.js";

const STAGE_TITLES = {
  audio_crowd: "Очистка толпы (Pass 1)",
  audio_vocals: "Вокал / M&E (Pass 2)",
  audio_dereverb: "Де-реверб (Pass 3)",
  asr_primary: "ASR Основной",
  asr_arbiter: "ASR Арбитр",
  diarization: "Диаризация спикеров",
  gender_classifier: "Определение пола (ONNX)",
  llm: "LLM Перевод и глоссарий",
  face_recognition: "Распознавание лиц",
  voiceprint: "Голосовые эмбеддинги",
  accentizer: "Расстановка ударений",
  tts: "Синтез речи (TTS)",
  video_upscale: "Очистка видео",
};

let container = null;
let currentProfile = null;
let currentPresets = {};
let localFiles = [];
let hasUnsavedChanges = false;

function el(id) {
  return document.getElementById(id);
}

function setDirty(dirty) {
  hasUnsavedChanges = Boolean(dirty);
  const pill = el("models-dirty-pill");
  if (pill) {
    if (hasUnsavedChanges) {
      pill.className = "pill pill-warn";
      pill.textContent = "Есть несохранённые изменения";
    } else {
      pill.className = "pill pill-ok";
      pill.textContent = "Профиль сохранён";
    }
  }
  const saveBtn = el("btn-save-profile");
  if (saveBtn) {
    saveBtn.textContent = hasUnsavedChanges ? "Сохранить профиль *" : "Сохранить профиль";
  }
}

function renderStagesTable(healthResults = {}) {
  const tbody = el("models-stages-body");
  tbody.textContent = "";
  if (!currentProfile) return;

  const vramSel = el("sel-vram-policy");
  if (vramSel) {
    vramSel.value = currentProfile.vram_policy || "strict_unload";
  }

  for (const [key, title] of Object.entries(STAGE_TITLES)) {
    const cfg = currentProfile[key];
    if (!cfg) continue;

    const tr = document.createElement("tr");

    const tdStage = document.createElement("td");
    const nameEl = document.createElement("div");
    nameEl.style.fontWeight = "600";
    nameEl.textContent = title;
    const keyEl = document.createElement("div");
    keyEl.className = "muted-text mono";
    keyEl.textContent = key;
    tdStage.appendChild(nameEl);
    tdStage.appendChild(keyEl);

    const tdMode = document.createElement("td");
    const selMode = document.createElement("select");
    for (const [val, label] of [
      ["builtin", "Встроенная"],
      ["local_custom", "Локальная / Ollama"],
      ["external_api", "Внешний API"],
    ]) {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = label;
      if (cfg.mode === val) opt.selected = true;
      selMode.appendChild(opt);
    }
    selMode.addEventListener("change", () => {
      cfg.mode = selMode.value;
      setDirty(true);
    });
    tdMode.appendChild(selMode);

    const tdProvider = document.createElement("td");
    const inpProv = document.createElement("input");
    inpProv.type = "text";
    inpProv.value = cfg.provider_id || "";
    inpProv.addEventListener("input", () => {
      cfg.provider_id = inpProv.value.trim();
      setDirty(true);
    });
    tdProvider.appendChild(inpProv);

    const tdModel = document.createElement("td");
    const inpModel = document.createElement("input");
    inpModel.type = "text";
    inpModel.value = cfg.model_name || "";
    inpModel.addEventListener("input", () => {
      cfg.model_name = inpModel.value.trim();
      setDirty(true);
    });
    tdModel.appendChild(inpModel);

    const selWeights = document.createElement("select");
    selWeights.style.marginTop = "4px";
    const emptyOpt = document.createElement("option");
    emptyOpt.value = "";
    emptyOpt.textContent = "Веса из models/ (не выбрано)";
    selWeights.appendChild(emptyOpt);
    for (const f of localFiles) {
      const opt = document.createElement("option");
      opt.value = f.path;
      opt.textContent = f.path;
      if (cfg.local_weights_path === f.path) opt.selected = true;
      selWeights.appendChild(opt);
    }
    selWeights.addEventListener("change", () => {
      cfg.local_weights_path = selWeights.value || null;
      setDirty(true);
    });
    tdModel.appendChild(selWeights);

    const tdEndpoint = document.createElement("td");
    const inpUrl = document.createElement("input");
    inpUrl.type = "text";
    inpUrl.placeholder = "http://127.0.0.1:11434/v1";
    inpUrl.value = cfg.api_base_url || "";
    inpUrl.addEventListener("input", () => {
      cfg.api_base_url = inpUrl.value.trim() || null;
      setDirty(true);
    });
    tdEndpoint.appendChild(inpUrl);

    const inpDev = document.createElement("input");
    inpDev.type = "text";
    inpDev.style.marginTop = "4px";
    inpDev.placeholder = "auto / cuda / cpu";
    inpDev.value = cfg.device || "auto";
    inpDev.addEventListener("input", () => {
      cfg.device = inpDev.value.trim() || "auto";
      setDirty(true);
    });
    tdEndpoint.appendChild(inpDev);

    const tdHealth = document.createElement("td");
    const hr = healthResults[key];
    const pill = document.createElement("span");
    if (!hr) {
      pill.className = "pill pill-muted";
      pill.textContent = "Не проверено";
    } else if (hr.ok) {
      pill.className = "pill pill-ok";
      pill.textContent = "OK";
      pill.title = hr.detail;
    } else {
      pill.className = "pill pill-fail";
      pill.textContent = "Ошибка";
      pill.title = hr.detail;
    }
    tdHealth.appendChild(pill);
    if (hr && hr.detail) {
      const det = document.createElement("div");
      det.className = "muted-text";
      det.style.fontSize = "0.74rem";
      det.textContent = hr.detail;
      tdHealth.appendChild(det);
    }

    tr.appendChild(tdStage);
    tr.appendChild(tdMode);
    tr.appendChild(tdProvider);
    tr.appendChild(tdModel);
    tr.appendChild(tdEndpoint);
    tr.appendChild(tdHealth);
    tbody.appendChild(tr);
  }
}

function renderSecretsTable(secretsMap) {
  const tbody = el("secrets-table-body");
  tbody.textContent = "";
  for (const [key, info] of Object.entries(secretsMap || {})) {
    const tr = document.createElement("tr");

    const tdKey = document.createElement("td");
    tdKey.className = "mono";
    tdKey.textContent = key;

    const tdStatus = document.createElement("td");
    const pill = document.createElement("span");
    if (info.source === "unset") {
      pill.className = "pill pill-muted";
      pill.textContent = "Не задан";
    } else {
      pill.className = "pill pill-ok";
      pill.textContent = `${info.source}: ${info.masked}`;
    }
    tdStatus.appendChild(pill);

    const tdInput = document.createElement("td");
    const inp = document.createElement("input");
    inp.type = "password";
    inp.autocomplete = "new-password";
    inp.placeholder = "Новое значение...";
    tdInput.appendChild(inp);

    const tdActions = document.createElement("td");
    const row = document.createElement("div");
    row.className = "btn-row";

    const saveBtn = document.createElement("button");
    saveBtn.type = "button";
    saveBtn.className = "btn btn-sm btn-primary";
    saveBtn.textContent = "Сохранить";
    saveBtn.addEventListener("click", async () => {
      if (!inp.value.trim()) {
        showToast("Введите значение секрета", true);
        return;
      }
      try {
        await apiJson(`api/v1/secrets/${encodeURIComponent(key)}`, {
          method: "PUT",
          body: JSON.stringify({ value: inp.value.trim() }),
        });
        inp.value = "";
        showToast(`Секрет ${key} сохранён`);
        await refreshSecrets();
      } catch (err) {
        showToast(err.message, true);
      }
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn btn-sm btn-danger";
    delBtn.textContent = "Удалить";
    delBtn.addEventListener("click", async () => {
      try {
        await apiJson(`api/v1/secrets/${encodeURIComponent(key)}`, { method: "DELETE" });
        showToast(`Секрет ${key} удалён из .secrets.json`);
        await refreshSecrets();
      } catch (err) {
        showToast(err.message, true);
      }
    });

    row.appendChild(saveBtn);
    row.appendChild(delBtn);
    tdActions.appendChild(row);

    tr.appendChild(tdKey);
    tr.appendChild(tdStatus);
    tr.appendChild(tdInput);
    tr.appendChild(tdActions);
    tbody.appendChild(tr);
  }
}

async function refreshSecrets() {
  const data = await apiJson("api/v1/secrets");
  renderSecretsTable(data.secrets);
}

export function initModelsTab(root) {
  container = root;
  container.innerHTML = `
    <div class="studio-card" style="margin-bottom:18px;">
      <div class="card-header">
        <div>
          <h2 class="card-title">Профиль моделей и провайдеров</h2>
          <p class="muted-text">По умолчанию 100% локальный стек без облачных ключей.</p>
          <div style="margin-top:6px;">
            <span id="models-dirty-pill" class="pill pill-ok">Профиль сохранён</span>
          </div>
        </div>
        <div class="btn-row">
          <button id="btn-preset-local-8gb" class="btn btn-sm" type="button">Локальный ПК (8 ГБ)</button>
          <button id="btn-preset-server-40gb" class="btn btn-sm" type="button">Сервер 40 ГБ</button>
          <button id="btn-preset-server-80gb" class="btn btn-sm" type="button">Сервер 80 ГБ</button>
          <button id="btn-preset-hybrid-gemini4" class="btn btn-sm" type="button">Гибрид (Cloud Gemini 4)</button>
          <button id="btn-healthcheck-all" class="btn btn-sm" type="button">Проверить все модели</button>
          <button id="btn-save-profile" class="btn btn-sm btn-primary" type="button">Сохранить профиль</button>
        </div>
      </div>
      <div class="field-grid" style="margin-bottom:12px;">
        <div class="field-group">
          <label for="sel-vram-policy">Стратегия VRAM</label>
          <select id="sel-vram-policy">
            <option value="strict_unload">strict_unload (выгрузка после каждой стадии, 8 ГБ)</option>
            <option value="balanced_40gb">balanced_40gb (выгрузка тяжёлых S02/S04/S05, 40 ГБ)</option>
            <option value="resident_80gb">resident_80gb (держать модели в памяти до конца задачи, 80 ГБ)</option>
          </select>
        </div>
        <div class="field-group">
          <label>Подсказка по профилю</label>
          <p id="models-preset-hint" class="muted-text" style="margin:6px 0 0;">Выберите аппаратный профиль для автонастройки батчинга, VRAM и LLM.</p>
        </div>
      </div>
      <div style="overflow-x:auto;">
        <table class="data-table">
          <thead>
            <tr>
              <th>Этап</th>
              <th>Режим</th>
              <th>Провайдер</th>
              <th>Модель / Веса в models/</th>
              <th>URL / Устройство</th>
              <th>Статус</th>
            </tr>
          </thead>
          <tbody id="models-stages-body"></tbody>
        </table>
      </div>
    </div>

    <div class="studio-card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Опциональные секреты (.secrets.json)</h2>
          <p class="muted-text">Сырые ключи никогда не возвращаются из API — отображаются только маски.</p>
        </div>
      </div>
      <table class="data-table">
        <thead>
          <tr>
            <th>Ключ</th>
            <th>Статус</th>
            <th>Установить значение</th>
            <th></th>
          </tr>
        </thead>
        <tbody id="secrets-table-body"></tbody>
      </table>
    </div>
  `;

  const applyPreset = async (presetKey) => {
    const preset = currentPresets[presetKey];
    if (!preset) return;
    currentProfile = structuredClone(preset.profile);
    const hintEl = el("models-preset-hint");
    if (hintEl && preset.hint) {
      hintEl.textContent = preset.hint;
    }
    renderStagesTable();
    setDirty(true);
    try {
      const saved = await apiJson("api/v1/models/profile", {
        method: "PUT",
        body: JSON.stringify(currentProfile),
      });
      currentProfile = saved.profile;
      renderStagesTable();
      setDirty(false);
      showToast(`Пресет «${preset.label}» применён и сохранён`);
    } catch (err) {
      setDirty(true);
      showToast(`Пресет «${preset.label}» применён, но не сохранён: ${err.message}`, true);
    }
  };

  el("btn-preset-local-8gb").addEventListener("click", () => applyPreset("local_8gb"));
  el("btn-preset-server-40gb").addEventListener("click", () => applyPreset("server_40gb"));
  el("btn-preset-server-80gb").addEventListener("click", () => applyPreset("server_80gb"));
  el("btn-preset-hybrid-gemini4").addEventListener("click", () => applyPreset("hybrid_gemini4"));

  el("sel-vram-policy").addEventListener("change", (ev) => {
    if (currentProfile) {
      currentProfile.vram_policy = ev.target.value;
      setDirty(true);
    }
  });

  el("btn-save-profile").addEventListener("click", async () => {
    if (!currentProfile) return;
    try {
      const saved = await apiJson("api/v1/models/profile", {
        method: "PUT",
        body: JSON.stringify(currentProfile),
      });
      currentProfile = saved.profile;
      renderStagesTable();
      setDirty(false);
      showToast("Профиль моделей сохранён");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  el("btn-healthcheck-all").addEventListener("click", async () => {
    try {
      const res = await apiJson("api/v1/models/healthcheck", {
        method: "POST",
        body: JSON.stringify({}),
      });
      renderStagesTable(res.results);
      showToast(res.all_ok ? "Все модели готовы" : "Есть предупреждения по моделям", !res.all_ok);
    } catch (err) {
      showToast(err.message, true);
    }
  });
}

export async function refreshModelsTab() {
  try {
    const [profileRes, filesRes] = await Promise.all([
      apiJson("api/v1/models/profile"),
      apiJson("api/v1/models/local-files"),
    ]);
    currentProfile = profileRes.profile;
    currentPresets = profileRes.presets || {};
    localFiles = filesRes.files || [];
    renderStagesTable();
    setDirty(false);
    await refreshSecrets();
  } catch {
    // Handled globally on 401.
  }
}
