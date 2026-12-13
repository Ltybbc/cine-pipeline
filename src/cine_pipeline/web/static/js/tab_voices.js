import { apiFetch, apiJson, showToast, withTokenQuery } from "./api.js";

let container = null;

function el(id) {
  return document.getElementById(id);
}

function renderVoiceTable(tbodyId, entries) {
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
    tdSignals.textContent = [
      entry.en_voiceprint_npy ? "EN-голос" : null,
      entry.face_embedding_npy ? "Лицо" : null,
    ].filter(Boolean).join(", ") || "Только RU-референс";

    const tdAudio = document.createElement("td");
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.preload = "none";
    audio.className = "audio-player";
    audio.src = withTokenQuery(`api/v1/voice-bank/audio/${encodeURIComponent(entry.id)}`);
    tdAudio.appendChild(audio);

    const tdActions = document.createElement("td");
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
    tdActions.appendChild(delBtn);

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
            <h2 class="card-title">Каст (актёры дубляжа)</h2>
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
                <th>Прослушка RU-референса</th>
                <th></th>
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
                <th>Прослушка RU-референса</th>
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

            <label class="check-row" style="margin-bottom:14px;">
              <input id="vb-is-rumor" type="checkbox">
              Пометить как «Слух» (is_rumor)
            </label>

            <button class="btn btn-primary" type="submit">Извлечь и сохранить</button>
          </form>
        </div>
      </div>
    </div>
  `;

  el("btn-export-vb").href = withTokenQuery("api/v1/voice-bank/export");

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
      showToast("Укажите файл или серверный путь источника", true);
      return;
    }

    try {
      const resp = await apiFetch("api/v1/voice-bank/extract", {
        method: "POST",
        body: fd,
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Ошибка извлечения");
      showToast(`Голос ${data.id} извлечён`);
      await refreshVoicesTab();
    } catch (err) {
      showToast(err.message, true);
    }
  });
}

export async function refreshVoicesTab() {
  try {
    el("btn-export-vb").href = withTokenQuery("api/v1/voice-bank/export");
    const data = await apiJson("api/v1/voice-bank");
    renderVoiceTable("vb-cast-body", data.cast);
    renderVoiceTable("vb-arch-body", data.archetypes);
  } catch {
    // Handled globally on 401.
  }
}
