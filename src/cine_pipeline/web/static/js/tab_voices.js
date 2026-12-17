import { apiFetch, apiJson, showToast, withTokenQuery } from "./api.js";

let container = null;
let activeEnrichEntryId = "";

function el(id) {
  return document.getElementById(id);
}

function formatSignalsBadge(entry) {
  const hasFace = Boolean(entry.face_embedding_npy);
  const hasEn = Boolean(entry.en_voiceprint_npy);
  if (hasFace && hasEn) {
    return { text: "Лицо + EN-голос + RU-референс", cls: "pill pill-ok" };
  }
  if (hasFace) {
    return { text: "Лицо + RU-референс", cls: "pill pill-info" };
  }
  if (hasEn) {
    return { text: "EN-голос + RU-референс", cls: "pill pill-info" };
  }
  return { text: "Только RU-референс", cls: "pill pill-muted" };
}

function openEnrichDialog(entry, focusMode) {
  activeEnrichEntryId = entry.id;
  el("vb-enrich-target-name").textContent = `${entry.display_name} (${entry.id})`;
  const sig = formatSignalsBadge(entry);
  const badge = el("vb-enrich-current-badge");
  badge.className = sig.cls;
  badge.textContent = sig.text;

  el("vb-enrich-face-files").value = "";
  el("vb-enrich-en-file").value = "";
  el("vb-enrich-en-path").value = "";
  el("vb-enrich-en-start").value = "";
  el("vb-enrich-en-end").value = "";

  const dlg = el("vb-enrich-dialog");
  if (typeof dlg.showModal === "function") {
    dlg.showModal();
  } else {
    dlg.setAttribute("open", "");
  }

  const targetInput = focusMode === "en" ? el("vb-enrich-en-file") : el("vb-enrich-face-files");
  if (targetInput) {
    targetInput.focus();
  }
}

function closeEnrichDialog() {
  const dlg = el("vb-enrich-dialog");
  if (!dlg) return;
  if (typeof dlg.close === "function" && dlg.open) {
    dlg.close();
  } else {
    dlg.removeAttribute("open");
  }
  activeEnrichEntryId = "";
}

function renderVoiceTable(tbodyId, entries, { isCast = false } = {}) {
  const tbody = el(tbodyId);
  tbody.textContent = "";
  if (!entries || entries.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "muted-text";
    td.textContent = "Записей пока нет. Используйте «Экстрактор голоса» или импорт ZIP.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const entry of entries) {
    const tr = document.createElement("tr");

    const tdName = document.createElement("td");
    const strong = document.createElement("strong");
    strong.textContent = entry.display_name;
    tdName.appendChild(strong);
    if (entry.is_rumor) {
      const badge = document.createElement("span");
      badge.className = "pill pill-rumor";
      badge.style.marginLeft = "8px";
      badge.textContent = "Слух";
      tdName.appendChild(badge);
    }
    const idSub = document.createElement("div");
    idSub.className = "muted-text mono";
    idSub.textContent = entry.id;
    tdName.appendChild(idSub);

    const tdMeta = document.createElement("td");
    tdMeta.textContent = `${entry.gender} / ${entry.age_group}`;

    const tdSignals = document.createElement("td");
    const sig = formatSignalsBadge(entry);
    const sigPill = document.createElement("span");
    sigPill.className = sig.cls;
    sigPill.textContent = sig.text;
    tdSignals.appendChild(sigPill);
    if (entry.face_ref_images && entry.face_ref_images.length > 0) {
      const photoMeta = document.createElement("div");
      photoMeta.className = "muted-text";
      photoMeta.style.marginTop = "4px";
      photoMeta.textContent = `Фото: ${entry.face_ref_images.length}`;
      tdSignals.appendChild(photoMeta);
    }

    const tdAudio = document.createElement("td");
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.preload = "none";
    audio.className = "audio-player";
    audio.src = withTokenQuery(`api/v1/voice-bank/audio/${encodeURIComponent(entry.id)}`);
    tdAudio.appendChild(audio);

    const tdActions = document.createElement("td");
    tdActions.className = "actions-cell";
    const btnRow = document.createElement("div");
    btnRow.className = "btn-row";

    if (isCast) {
      const photoBtn = document.createElement("button");
      photoBtn.type = "button";
      photoBtn.className = "btn btn-sm";
      photoBtn.dataset.action = "enrich-face";
      photoBtn.textContent = "+ Фото";
      photoBtn.addEventListener("click", () => openEnrichDialog(entry, "face"));
      btnRow.appendChild(photoBtn);

      const enBtn = document.createElement("button");
      enBtn.type = "button";
      enBtn.className = "btn btn-sm";
      enBtn.dataset.action = "enrich-en";
      enBtn.textContent = "+ EN-голос";
      enBtn.addEventListener("click", () => openEnrichDialog(entry, "en"));
      btnRow.appendChild(enBtn);
    }

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn btn-danger btn-sm";
    delBtn.textContent = "Удалить";
    delBtn.addEventListener("click", async () => {
      try {
        await apiJson(`api/v1/voice-bank/entries/${encodeURIComponent(entry.id)}`, {
          method: "DELETE",
        });
        showToast(`Удалён голос ${entry.id}`);
        await refreshVoicesTab();
      } catch (err) {
        showToast(err.message, true);
      }
    });
    btnRow.appendChild(delBtn);
    tdActions.appendChild(btnRow);

    tr.appendChild(tdName);
    tr.appendChild(tdMeta);
    tr.appendChild(tdSignals);
    tr.appendChild(tdAudio);
    tr.appendChild(tdActions);
    tbody.appendChild(tr);
  }
}

export function initVoicesTab(root) {
  container = root;
  container.innerHTML = `
    <div class="panel-grid">
      <div class="col-7">
        <div class="studio-card" style="margin-bottom:18px;">
          <div class="card-header">
            <h2 class="card-title">Персонажи (актёры дубляжа)</h2>
            <div class="btn-row">
              <a id="btn-export-vb" class="btn btn-sm" href="api/v1/voice-bank/export" download="voice_pack.zip">Экспорт voice_pack.zip</a>
              <label class="btn btn-sm" style="cursor:pointer;">
                Импорт ZIP
                <input id="inp-import-zip" type="file" accept=".zip" hidden>
              </label>
              <label class="check-row" style="font-size:0.8rem;">
                <input id="chk-import-merge" type="checkbox" checked> Объединить (merge)
              </label>
            </div>
          </div>
          <table class="data-table">
            <thead>
              <tr>
                <th>Актёр / ID</th>
                <th>Профиль</th>
                <th>Эмбеддинги</th>
                <th>Прослушка референса озвучки</th>
                <th>Действия</th>
              </tr>
            </thead>
            <tbody id="vb-cast-body"></tbody>
          </table>
        </div>

        <div class="studio-card">
          <div class="card-header">
            <h2 class="card-title">Архетипы (резервные голоса)</h2>
          </div>
          <table class="data-table">
            <thead>
              <tr>
                <th>Архетип / ID</th>
                <th>Профиль</th>
                <th>Сигналы</th>
                <th>Прослушка референса озвучки</th>
                <th></th>
              </tr>
            </thead>
            <tbody id="vb-arch-body"></tbody>
          </table>
        </div>
      </div>

      <div class="col-5">
        <div class="studio-card">
          <div class="card-header">
            <h2 class="card-title">Экстрактор голоса (6–12 сек)</h2>
          </div>
          <form id="vb-extract-form">
            <div class="field-grid">
              <div class="field-group">
                <label for="vb-entry-id">ID записи</label>
                <input id="vb-entry-id" type="text" required placeholder="actor_petrov">
              </div>
              <div class="field-group">
                <label for="vb-display-name">Отображаемое имя</label>
                <input id="vb-display-name" type="text" required placeholder="Актёр Петров">
              </div>
            </div>

            <div class="field-grid">
              <div class="field-group">
                <label for="vb-entry-type">Категория</label>
                <select id="vb-entry-type">
                  <option value="cast">Каст</option>
                  <option value="archetype">Архетип</option>
                </select>
              </div>
              <div class="field-group">
                <label for="vb-gender">Пол</label>
                <select id="vb-gender">
                  <option value="unknown">Не указан</option>
                  <option value="male">Мужской</option>
                  <option value="female">Женский</option>
                </select>
              </div>
              <div class="field-group">
                <label for="vb-age">Возраст</label>
                <select id="vb-age">
                  <option value="adult">Взрослый</option>
                  <option value="young">Молодой</option>
                  <option value="senior">Старший</option>
                  <option value="child">Детский</option>
                </select>
              </div>
            </div>

            <div class="field-group">
              <label for="vb-ru-file">Русский референс (аудио/видео файл)</label>
              <input id="vb-ru-file" type="file" accept="audio/*,video/*">
            </div>
            <div class="field-group">
              <label for="vb-ru-path">или путь на сервере (внутри work/ или voice_bank/)</label>
              <input id="vb-ru-path" type="text" placeholder="uploads/actor_ru.wav">
            </div>

            <div class="field-grid">
              <div class="field-group">
                <label for="vb-start-sec">Начало, сек (опц.)</label>
                <input id="vb-start-sec" type="number" step="0.1" min="0" placeholder="Авто">
              </div>
              <div class="field-group">
                <label for="vb-end-sec">Конец, сек (опц.)</label>
                <input id="vb-end-sec" type="number" step="0.1" min="0" placeholder="Авто">
              </div>
            </div>

            <div class="field-group">
              <label for="vb-ru-text">Точный русский текст референса</label>
              <textarea id="vb-ru-text" rows="2" required placeholder="Точная фраза, произнесённая в фрагменте..."></textarea>
            </div>

            <div class="sub-section">
              <p class="sub-section-title">Сигналы для авто-матчинга (опционально)</p>
              <div class="field-group">
                <label for="vb-face-files">Фото лица (1–3 шт.: .jpg, .png, .webp)</label>
                <input id="vb-face-files" type="file" accept=".jpg,.jpeg,.png,.webp,image/*" multiple>
              </div>
              <div class="field-group">
                <label for="vb-en-file">Английский референс EN-голоса (аудио/видео)</label>
                <input id="vb-en-file" type="file" accept="audio/*,video/*">
              </div>
              <div class="field-group">
                <label for="vb-en-path">или путь EN-файла на сервере (опц.)</label>
                <input id="vb-en-path" type="text" placeholder="uploads/actor_en.wav">
              </div>
              <div class="field-grid">
                <div class="field-group" style="margin-bottom:0;">
                  <label for="vb-en-start-sec">EN Начало, сек (опц.)</label>
                  <input id="vb-en-start-sec" type="number" step="0.1" min="0" placeholder="Весь файл">
                </div>
                <div class="field-group" style="margin-bottom:0;">
                  <label for="vb-en-end-sec">EN Конец, сек (опц.)</label>
                  <input id="vb-en-end-sec" type="number" step="0.1" min="0" placeholder="До конца">
                </div>
              </div>
            </div>

            <label class="check-row" style="margin-bottom:14px;">
              <input id="vb-is-rumor" type="checkbox">
              Пометить как «Слух» (is_rumor)
            </label>

            <button id="vb-extract-submit" class="btn btn-primary" type="submit">Извлечь и сохранить</button>
          </form>
        </div>
      </div>
    </div>

    <dialog id="vb-enrich-dialog" class="studio-dialog studio-dialog-wide" aria-labelledby="vb-enrich-title">
      <form id="vb-enrich-form" class="dialog-form">
        <h2 id="vb-enrich-title">Дополнить сигналы актёра</h2>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:12px;">
          <span id="vb-enrich-target-name" class="muted-text mono"></span>
          <span id="vb-enrich-current-badge" class="pill pill-muted"></span>
        </div>

        <div class="sub-section">
          <div class="field-group">
            <label for="vb-enrich-face-files">Фото лица (1–3 шт.: .jpg, .png, .webp)</label>
            <input id="vb-enrich-face-files" type="file" accept=".jpg,.jpeg,.png,.webp,image/*" multiple>
          </div>
          <div class="field-group">
            <label for="vb-enrich-en-file">Английский референс EN-голоса (аудио/видео)</label>
            <input id="vb-enrich-en-file" type="file" accept="audio/*,video/*">
          </div>
          <div class="field-group">
            <label for="vb-enrich-en-path">или путь EN-файла на сервере (опц.)</label>
            <input id="vb-enrich-en-path" type="text" placeholder="uploads/actor_en.wav">
          </div>
          <div class="field-grid">
            <div class="field-group" style="margin-bottom:0;">
              <label for="vb-enrich-en-start">Начало, сек (опц.)</label>
              <input id="vb-enrich-en-start" type="number" step="0.1" min="0" placeholder="Весь файл">
            </div>
            <div class="field-group" style="margin-bottom:0;">
              <label for="vb-enrich-en-end">Конец, сек (опц.)</label>
              <input id="vb-enrich-en-end" type="number" step="0.1" min="0" placeholder="До конца">
            </div>
          </div>
        </div>

        <div class="dialog-actions">
          <button id="vb-enrich-cancel" class="btn btn-ghost" type="button">Отмена</button>
          <button id="vb-enrich-submit" class="btn btn-primary" type="submit">Извлечь и сохранить</button>
        </div>
      </form>
    </dialog>
  `;

  el("btn-export-vb").href = withTokenQuery("api/v1/voice-bank/export");
  el("vb-enrich-cancel").addEventListener("click", closeEnrichDialog);

  el("inp-import-zip").addEventListener("change", async (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    const merge = el("chk-import-merge").checked;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const resp = await apiFetch(`api/v1/voice-bank/import?merge=${merge}`, {
        method: "POST",
        body: fd,
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Ошибка импорта ZIP");
      showToast(`Импортировано записей: ${data.imported_entries}`);
      await refreshVoicesTab();
    } catch (err) {
      showToast(err.message, true);
    } finally {
      ev.target.value = "";
    }
  });

  el("vb-extract-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const faceFiles = Array.from(el("vb-face-files").files || []);
    if (faceFiles.length > 3) {
      showToast("Можно выбрать не более 3 фото лица", true);
      return;
    }

    const fd = new FormData();
    fd.append("entry_id", el("vb-entry-id").value.trim());
    fd.append("display_name", el("vb-display-name").value.trim());
    fd.append("entry_type", el("vb-entry-type").value);
    fd.append("gender", el("vb-gender").value);
    fd.append("age_group", el("vb-age").value);
    fd.append("ru_ref_text", el("vb-ru-text").value.trim());
    fd.append("is_rumor", String(el("vb-is-rumor").checked));
    if (el("vb-start-sec").value) fd.append("start_sec", el("vb-start-sec").value);
    if (el("vb-end-sec").value) fd.append("end_sec", el("vb-end-sec").value);

    const fileObj = el("vb-ru-file").files && el("vb-ru-file").files[0];
    if (fileObj) {
      fd.append("ru_source_file", fileObj);
    } else if (el("vb-ru-path").value.trim()) {
      fd.append("ru_source_path", el("vb-ru-path").value.trim());
    } else {
      showToast("Укажите файл или серверный путь русского референса", true);
      return;
    }

    for (const fImg of faceFiles) {
      fd.append("face_files", fImg);
    }
    const enFileObj = el("vb-en-file").files && el("vb-en-file").files[0];
    if (enFileObj) {
      fd.append("en_source_file", enFileObj);
    } else if (el("vb-en-path").value.trim()) {
      fd.append("en_source_path", el("vb-en-path").value.trim());
    }
    if (el("vb-en-start-sec").value) fd.append("en_start_sec", el("vb-en-start-sec").value);
    if (el("vb-en-end-sec").value) fd.append("en_end_sec", el("vb-en-end-sec").value);

    const submitBtn = el("vb-extract-submit");
    submitBtn.disabled = true;
    submitBtn.textContent = "Извлечение…";
    try {
      const resp = await apiFetch("api/v1/voice-bank/extract", {
        method: "POST",
        body: fd,
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Ошибка извлечения");
      el("vb-face-files").value = "";
      el("vb-en-file").value = "";
      el("vb-en-path").value = "";
      el("vb-en-start-sec").value = "";
      el("vb-en-end-sec").value = "";
      showToast(`Голос ${data.id} извлечён (${formatSignalsBadge(data).text})`);
      await refreshVoicesTab();
    } catch (err) {
      showToast(err.message, true);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Извлечь и сохранить";
    }
  });

  el("vb-enrich-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    if (!activeEnrichEntryId) return;

    const faceFiles = Array.from(el("vb-enrich-face-files").files || []);
    if (faceFiles.length > 3) {
      showToast("Можно выбрать не более 3 фото лица", true);
      return;
    }
    const enFileObj = el("vb-enrich-en-file").files && el("vb-enrich-en-file").files[0];
    const enPath = el("vb-enrich-en-path").value.trim();

    if (faceFiles.length === 0 && !enFileObj && !enPath) {
      showToast("Выберите фото лица и/или английский референс", true);
      return;
    }

    const fd = new FormData();
    for (const fImg of faceFiles) {
      fd.append("face_files", fImg);
    }
    if (enFileObj) {
      fd.append("en_source_file", enFileObj);
    } else if (enPath) {
      fd.append("en_source_path", enPath);
    }
    if (el("vb-enrich-en-start").value) fd.append("en_start_sec", el("vb-enrich-en-start").value);
    if (el("vb-enrich-en-end").value) fd.append("en_end_sec", el("vb-enrich-en-end").value);

    const submitBtn = el("vb-enrich-submit");
    submitBtn.disabled = true;
    submitBtn.textContent = "Извлечение…";
    try {
      const resp = await apiFetch(
        `api/v1/voice-bank/entries/${encodeURIComponent(activeEnrichEntryId)}/embeddings`,
        {
          method: "POST",
          body: fd,
        },
      );
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Ошибка обновления эмбеддингов");
      closeEnrichDialog();
      showToast(`Обновлено для ${data.id}: ${formatSignalsBadge(data).text}`);
      await refreshVoicesTab();
    } catch (err) {
      showToast(err.message, true);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Извлечь и сохранить";
    }
  });
}

export async function refreshVoicesTab() {
  try {
    el("btn-export-vb").href = withTokenQuery("api/v1/voice-bank/export");
    const data = await apiJson("api/v1/voice-bank");
    renderVoiceTable("vb-cast-body", data.cast, { isCast: true });
    renderVoiceTable("vb-arch-body", data.archetypes, { isCast: false });
  } catch {
    // Handled globally on 401.
  }
}
