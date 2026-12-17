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

const CUSTOM_OPTION_VALUE = "__custom__";

const ENDPOINT_GROUP_LABELS = {
  local: "Локальные",
  docker: "Docker",
  cloud: "Облачные API",
};

let container = null;
let currentProfile = null;
let currentPresets = {};
let presetCatalog = null;
let ollamaModels = [];
let ollamaTagsState = { ok: false, error: "" };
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

function updateOllamaStatusPill() {
  const pill = el("ollama-tags-status");
  if (!pill) return;
  if (ollamaTagsState.ok) {
    pill.className = "pill pill-ok";
    pill.textContent = `Ollama: ${ollamaModels.length} мод.`;
  } else if (ollamaTagsState.error) {
    pill.className = "pill pill-muted";
    pill.textContent = "Ollama: оффлайн";
    pill.title = ollamaTagsState.error;
  } else {
    pill.className = "pill pill-muted";
    pill.textContent = "Ollama: —";
  }
}

function isHttpsUrl(rawUrl) {
  if (!rawUrl) return false;
  try {
    return new URL(rawUrl).protocol === "https:";
  } catch {
    return false;
  }
}

function findEndpointPreset(urlValue) {
  const endpoints = (presetCatalog && Array.isArray(presetCatalog.endpoints)) ? presetCatalog.endpoints : [];
  const clean = (urlValue || "").trim();
  if (!clean) return null;
  return endpoints.find((ep) => (ep.url || "").trim() === clean) || null;
}

function highlightDetectedEnvButton() {
  const detected = presetCatalog && presetCatalog.detected_environment;
  const mapping = {
    windows_native: "btn-env-windows-native",
    docker_host_ollama: "btn-env-docker-host-ollama",
    docker_embedded_ollama: "btn-env-docker-embedded-ollama",
    cloud_api: "btn-env-cloud-api",
  };
  for (const [envKey, btnId] of Object.entries(mapping)) {
    const btn = el(btnId);
    if (!btn) continue;
    const isDetected = Boolean(detected && detected === envKey);
    btn.classList.toggle("btn-primary", isDetected);
    if (isDetected) {
      btn.title = "Обнаружено текущее окружение";
    } else {
      btn.removeAttribute("title");
    }
  }
}

function createPresetCombo({
  groups = [],
  options = [],
  value = "",
  placeholder = "",
  allowEmpty = false,
  emptyLabel = "Не задано",
  onChange,
  onCommit = null,
}) {
  const wrap = document.createElement("div");
  wrap.className = "combo-stack";

  const sel = document.createElement("select");
  sel.className = "combo-select";

  const inp = document.createElement("input");
  inp.type = "text";
  inp.className = "combo-input";
  inp.placeholder = placeholder;
  inp.value = value || "";

  const knownValues = new Set();

  if (allowEmpty) {
    const optEmpty = document.createElement("option");
    optEmpty.value = "";
    optEmpty.textContent = emptyLabel;
    sel.appendChild(optEmpty);
    knownValues.add("");
  }

  for (const grp of groups) {
    if (!grp.options || grp.options.length === 0) continue;
    const optgroup = document.createElement("optgroup");
    optgroup.label = grp.label;
    for (const item of grp.options) {
      const opt = document.createElement("option");
      opt.value = item.value;
      opt.textContent = item.label || item.value;
      optgroup.appendChild(opt);
      knownValues.add(item.value);
    }
    sel.appendChild(optgroup);
  }

  for (const item of options) {
    const val = typeof item === "string" ? item : item.value;
    const lbl = typeof item === "string" ? item : (item.label || item.value);
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = lbl;
    sel.appendChild(opt);
    knownValues.add(val);
  }

  const optCustom = document.createElement("option");
  optCustom.value = CUSTOM_OPTION_VALUE;
  optCustom.textContent = "Ввести вручную...";
  sel.appendChild(optCustom);

  const curVal = value || "";
  if (knownValues.has(curVal)) {
    sel.value = curVal;
    inp.hidden = true;
  } else {
    sel.value = CUSTOM_OPTION_VALUE;
    inp.hidden = false;
  }

  sel.addEventListener("change", () => {
    if (sel.value === CUSTOM_OPTION_VALUE) {
      inp.hidden = false;
      inp.focus();
      onChange(inp.value.trim());
    } else {
      inp.hidden = true;
      inp.value = sel.value;
      onChange(sel.value);
      if (typeof onCommit === "function") {
        onCommit(sel.value);
      }
    }
  });

  inp.addEventListener("input", () => {
    onChange(inp.value.trim());
  });

  if (typeof onCommit === "function") {
    inp.addEventListener("change", () => {
      onCommit(inp.value.trim());
    });
    inp.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        onCommit(inp.value.trim());
      }
    });
  }

  wrap.appendChild(sel);
  wrap.appendChild(inp);
  return wrap;
}

function buildModelComboConfig(stageKey, cfg) {
  const stageMeta = (presetCatalog && presetCatalog.stages && presetCatalog.stages[stageKey]) || null;
  const stageModels = stageMeta && Array.isArray(stageMeta.models) ? stageMeta.models : [];
  const prov = (cfg.provider_id || "").trim();

  const filtered = prov
    ? stageModels.filter((m) => !m.provider_id || m.provider_id === prov)
    : stageModels;
  const standardOpts = (filtered.length > 0 ? filtered : stageModels).map((m) => ({
    value: m.name,
    label: m.label || m.name,
  }));

  const groups = [];
  if (stageKey === "llm" && prov === "openai_compat" && ollamaModels.length > 0) {
    groups.push({
      label: "Доступно в Ollama",
      options: ollamaModels.map((m) => ({
        value: m.name,
        label: m.name,
      })),
    });
  }
  if (standardOpts.length > 0) {
    groups.push({
      label: "Стандартные модели",
      options: standardOpts,
    });
  }
  return { groups, options: [] };
}

function buildEndpointGroups() {
  const endpoints = (presetCatalog && Array.isArray(presetCatalog.endpoints)) ? presetCatalog.endpoints : [];
  const byGroup = new Map();
  for (const ep of endpoints) {
    if (!ep.url) continue;
    const grpKey = ep.group || "local";
    if (!byGroup.has(grpKey)) byGroup.set(grpKey, []);
    byGroup.get(grpKey).push({
      value: ep.url,
      label: ep.label || ep.url,
    });
  }
  const groups = [];
  for (const [grpKey, opts] of byGroup.entries()) {
    groups.push({
      label: ENDPOINT_GROUP_LABELS[grpKey] || grpKey,
      options: opts,
    });
  }
  return groups;
}

async function fetchOllamaTags(baseUrlOverride = "") {
  const llmCfg = currentProfile && currentProfile.llm;
  const targetUrl = baseUrlOverride || (llmCfg && llmCfg.provider_id === "openai_compat" && llmCfg.mode !== "external_api" ? llmCfg.api_base_url : "") || "";
  const matchedPreset = findEndpointPreset(targetUrl);
  if (!targetUrl || (matchedPreset && matchedPreset.group === "cloud") || isHttpsUrl(targetUrl)) {
    ollamaModels = [];
    ollamaTagsState = { ok: false, error: "" };
    updateOllamaStatusPill();
    return;
  }
  const query = `?base_url=${encodeURIComponent(targetUrl)}`;
  try {
    const res = await apiJson(`api/v1/models/ollama-tags${query}`);
    ollamaModels = Array.isArray(res.models) ? res.models : [];
    ollamaTagsState = { ok: Boolean(res.ok), error: res.error || "" };
  } catch (err) {
    ollamaModels = [];
    ollamaTagsState = { ok: false, error: err.message || "offline" };
  }
  updateOllamaStatusPill();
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

    const stageMeta = (presetCatalog && presetCatalog.stages && presetCatalog.stages[key]) || null;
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
    const provList = stageMeta && Array.isArray(stageMeta.providers) ? stageMeta.providers : [];
    let lastCommittedProvider = cfg.provider_id || "";
    const provCombo = createPresetCombo({
      options: provList,
      value: cfg.provider_id || "",
      placeholder: "provider_id",
      onChange: (val) => {
        cfg.provider_id = val;
        setDirty(true);
      },
      onCommit: (val) => {
        if (lastCommittedProvider !== val) {
          lastCommittedProvider = val;
          renderStagesTable(healthResults);
        }
      },
    });
    tdProvider.appendChild(provCombo);

    const tdModel = document.createElement("td");
    const { groups: modelGroups, options: modelOpts } = buildModelComboConfig(key, cfg);
    const modelCombo = createPresetCombo({
      groups: modelGroups,
      options: modelOpts,
      value: cfg.model_name || "",
      placeholder: "Имя модели",
      onChange: (val) => {
        cfg.model_name = val;
        setDirty(true);
      },
    });
    tdModel.appendChild(modelCombo);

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
    const urlCombo = createPresetCombo({
      groups: buildEndpointGroups(),
      value: cfg.api_base_url || "",
      placeholder: "http://127.0.0.1:11434/v1",
      allowEmpty: true,
      emptyLabel: "URL не задан (встроенный)",
      onChange: (val) => {
        cfg.api_base_url = val || null;
        setDirty(true);
      },
      onCommit: (val) => {
        const matched = key === "llm" ? findEndpointPreset(val) : null;
        if (matched) {
          if (matched.mode) cfg.mode = matched.mode;
          if (matched.provider_id) cfg.provider_id = matched.provider_id;
          cfg.secret_name = matched.secret_name || null;
        }
        const isLocalTarget = (
          key === "llm"
          && cfg.provider_id === "openai_compat"
          && cfg.mode !== "external_api"
          && (!matched || matched.group !== "cloud")
          && Boolean(val)
          && !isHttpsUrl(val)
        );
        if (isLocalTarget) {
          fetchOllamaTags(val).then(() => renderStagesTable(healthResults));
        } else if (matched) {
          if (key === "llm") {
            ollamaModels = [];
            ollamaTagsState = { ok: false, error: "" };
            updateOllamaStatusPill();
          }
          renderStagesTable(healthResults);
        }
      },
    });
    tdEndpoint.appendChild(urlCombo);

    const selDev = document.createElement("select");
    selDev.style.marginTop = "4px";
    const devOpts = ["auto", "cuda", "cpu"];
    const curDev = cfg.device || "auto";
    if (!devOpts.includes(curDev)) devOpts.push(curDev);
    for (const d of devOpts) {
      const opt = document.createElement("option");
      opt.value = d;
      opt.textContent = `Устройство: ${d}`;
      if (curDev === d) opt.selected = true;
      selDev.appendChild(opt);
    }
    selDev.addEventListener("change", () => {
      cfg.device = selDev.value || "auto";
      setDirty(true);
    });
    tdEndpoint.appendChild(selDev);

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
          <p class="muted-text">По умолчанию используется локальный стек моделей без облачных ключей.</p>
          <div style="margin-top:6px;">
            <span id="models-dirty-pill" class="pill pill-ok">Профиль сохранён</span>
          </div>
        </div>
        <div class="btn-row">
          <button id="btn-preset-local-8gb" class="btn btn-sm" type="button">Базовый профиль (8 ГБ VRAM)</button>
          <button id="btn-preset-server-40gb" class="btn btn-sm" type="button">Сервер 40 ГБ</button>
          <button id="btn-preset-server-80gb" class="btn btn-sm" type="button">Сервер 80 ГБ</button>
          <button id="btn-preset-hybrid-gemini4" class="btn btn-sm" type="button">Гибрид (Cloud Gemini 4)</button>
          <button id="btn-healthcheck-all" class="btn btn-sm" type="button">Проверить все модели</button>
          <button id="btn-save-profile" class="btn btn-sm btn-primary" type="button">Сохранить профиль</button>
        </div>
      </div>

      <div class="env-switcher" style="margin-bottom:12px;">
        <div class="btn-row">
          <span class="muted-text" style="font-weight:600;">Окружение LLM:</span>
          <button id="btn-env-windows-native" class="btn btn-sm" type="button">Windows Native</button>
          <button id="btn-env-docker-host-ollama" class="btn btn-sm" type="button">Docker → Host Ollama</button>
          <button id="btn-env-docker-embedded-ollama" class="btn btn-sm" type="button">Docker Embedded Ollama</button>
          <button id="btn-env-cloud-api" class="btn btn-sm" type="button">Cloud API</button>
          <button id="btn-refresh-ollama-tags" class="btn btn-sm btn-ghost" type="button">Обновить модели Ollama</button>
          <span id="ollama-tags-status" class="pill pill-muted">Ollama: —</span>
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
          <h2 class="card-title">Ключи внешних сервисов (опционально)</h2>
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
      await fetchOllamaTags();
      renderStagesTable();
      setDirty(false);
      showToast(`Пресет «${preset.label}» применён и сохранён`);
    } catch (err) {
      setDirty(true);
      showToast(`Пресет «${preset.label}» применён, но не сохранён: ${err.message}`, true);
    }
  };

  const applyEnvProfile = async (envKey) => {
    const envProfiles = presetCatalog && presetCatalog.environment_profiles;
    const envSpec = envProfiles && envProfiles[envKey];
    if (!envSpec || !currentProfile) return;

    const patch = envSpec.llm_patch || {};
    const prevLlm = currentProfile.llm || {};
    const prevModel = prevLlm.model_name || "";
    const keepLocalModel =
      patch.provider_id === "openai_compat" &&
      prevLlm.provider_id === "openai_compat" &&
      prevModel;
    const mergedExtra = (
      patch.provider_id === "openai_compat" && prevLlm.provider_id === "openai_compat"
    )
      ? { ...(prevLlm.extra_params || {}), ...(patch.extra_params || {}) }
      : structuredClone(patch.extra_params || {});

    currentProfile.llm = {
      ...prevLlm,
      ...structuredClone(patch),
      model_name: keepLocalModel ? prevModel : (patch.model_name || prevModel),
      extra_params: mergedExtra,
    };

    const hintEl = el("models-preset-hint");
    if (hintEl && envSpec.hint) {
      hintEl.textContent = envSpec.hint;
    }

    renderStagesTable();
    setDirty(true);
    try {
      const saved = await apiJson("api/v1/models/profile", {
        method: "PUT",
        body: JSON.stringify(currentProfile),
      });
      currentProfile = saved.profile;
      if (patch.provider_id === "openai_compat") {
        await fetchOllamaTags();
      }
      renderStagesTable();
      setDirty(false);
      showToast(`Профиль окружения «${envSpec.label}» применён`);
    } catch (err) {
      setDirty(true);
      showToast(`Профиль окружения применён, но не сохранён: ${err.message}`, true);
    }
  };

  el("btn-preset-local-8gb").addEventListener("click", () => applyPreset("local_8gb"));
  el("btn-preset-server-40gb").addEventListener("click", () => applyPreset("server_40gb"));
  el("btn-preset-server-80gb").addEventListener("click", () => applyPreset("server_80gb"));
  el("btn-preset-hybrid-gemini4").addEventListener("click", () => applyPreset("hybrid_gemini4"));

  el("btn-env-windows-native").addEventListener("click", () => applyEnvProfile("windows_native"));
  el("btn-env-docker-host-ollama").addEventListener("click", () => applyEnvProfile("docker_host_ollama"));
  el("btn-env-docker-embedded-ollama").addEventListener("click", () => applyEnvProfile("docker_embedded_ollama"));
  el("btn-env-cloud-api").addEventListener("click", () => applyEnvProfile("cloud_api"));

  el("btn-refresh-ollama-tags").addEventListener("click", async () => {
    await fetchOllamaTags();
    renderStagesTable();
    if (ollamaTagsState.ok) {
      showToast(`Найдено моделей в Ollama: ${ollamaModels.length}`);
    } else {
      showToast(`Не удалось опросить Ollama: ${ollamaTagsState.error || "оффлайн"}`, true);
    }
  });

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
    const [profileRes, filesRes, presetsRes] = await Promise.all([
      apiJson("api/v1/models/profile"),
      apiJson("api/v1/models/local-files"),
      apiJson("api/v1/models/presets"),
    ]);
    currentProfile = profileRes.profile;
    currentPresets = profileRes.presets || {};
    localFiles = filesRes.files || [];
    presetCatalog = presetsRes || null;
    highlightDetectedEnvButton();
    await fetchOllamaTags();
    renderStagesTable();
    setDirty(false);
    await refreshSecrets();
  } catch {
    // Handled globally on 401.
  }
}
