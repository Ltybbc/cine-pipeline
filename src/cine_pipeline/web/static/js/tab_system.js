import { apiJson, showToast } from "./api.js";

let container = null;

function el(id) {
  return document.getElementById(id);
}

function statusPillClass(status) {
  if (status === "OK") return "pill pill-ok";
  if (status === "FAIL") return "pill pill-fail";
  return "pill pill-warn";
}

function renderDoctor(data) {
  const grid = el("sys-doctor-grid");
  grid.textContent = "";
  const labels = {
    ffmpeg: "FFmpeg / vidstab / NVENC",
    cuda: "CUDA GPU",
    ollama: "Локальная Ollama",
    hf_token: "HF_TOKEN (опционально)",
    sqlite_wal: "SQLite WAL",
  };
  for (const [key, label] of Object.entries(labels)) {
    const item = data.checks[key];
    if (!item) continue;
    const card = document.createElement("div");
    card.className = "metric-cell";
    card.style.padding = "12px";

    const head = document.createElement("div");
    head.style.display = "flex";
    head.style.justifyContent = "space-between";
    head.style.alignItems = "center";
    head.style.marginBottom = "6px";

    const title = document.createElement("strong");
    title.textContent = label;

    const pill = document.createElement("span");
    pill.className = statusPillClass(item.status);
    pill.textContent = item.status;

    const detail = document.createElement("div");
    detail.className = "muted-text";
    detail.textContent = item.detail || `journal_mode=${item.journal_mode}, jobs=${item.jobs_with_state}`;

    head.appendChild(title);
    head.appendChild(pill);
    card.appendChild(head);
    card.appendChild(detail);
    grid.appendChild(card);
  }
}

function renderJobsTable(jobs) {
  const tbody = el("sys-jobs-body");
  tbody.textContent = "";
  if (!jobs || jobs.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 4;
    td.className = "muted-text";
    td.textContent = "Задач в work/ пока нет.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const job of jobs) {
    const tr = document.createElement("tr");

    const tdId = document.createElement("td");
    tdId.className = "mono";
    tdId.textContent = job.job_id;

    const tdStatus = document.createElement("td");
    tdStatus.textContent = `${job.status} (${job.progress.percent}%)`;

    const tdBlind = document.createElement("td");
    tdBlind.textContent = job.blind_mode ? "Zero-Spoiler" : "Обычный";

    const tdAction = document.createElement("td");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-sm";
    btn.textContent = "health_report.json";
    btn.addEventListener("click", async () => {
      try {
        const health = await apiJson(`api/v1/jobs/${encodeURIComponent(job.job_id)}/health`);
        el("sys-health-json").textContent = JSON.stringify(health, null, 2);
      } catch (err) {
        showToast(err.message, true);
      }
    });
    tdAction.appendChild(btn);

    tr.appendChild(tdId);
    tr.appendChild(tdStatus);
    tr.appendChild(tdBlind);
    tr.appendChild(tdAction);
    tbody.appendChild(tr);
  }
}

export function initSystemTab(root) {
  container = root;
  container.innerHTML = `
    <div class="panel-grid">
      <div class="col-12">
        <div class="studio-card">
          <div class="card-header">
            <h2 class="card-title">Диагностика окружения (doctor)</h2>
            <button id="btn-refresh-system" class="btn btn-sm" type="button">Обновить статус</button>
          </div>
          <div id="sys-doctor-grid" class="metrics-strip" style="grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));"></div>
        </div>
      </div>

      <div class="col-6">
        <div class="studio-card">
          <div class="card-header">
            <h2 class="card-title">Задачи и SQLite WAL</h2>
          </div>
          <table class="data-table">
            <thead>
              <tr>
                <th>ID задачи</th>
                <th>Статус</th>
                <th>Режим</th>
                <th></th>
              </tr>
            </thead>
            <tbody id="sys-jobs-body"></tbody>
          </table>
        </div>
      </div>

      <div class="col-6">
        <div class="studio-card">
          <div class="card-header">
            <h2 class="card-title">Числовой отчёт (health_report.json)</h2>
          </div>
          <pre id="sys-health-json" class="code-block">Выберите задачу слева для просмотра числовой телеметрии.</pre>
        </div>
      </div>
    </div>
  `;

  el("btn-refresh-system").addEventListener("click", refreshSystemTab);
}

export async function refreshSystemTab() {
  try {
    const [doctor, jobsRes] = await Promise.all([
      apiJson("api/v1/system/doctor"),
      apiJson("api/v1/jobs"),
    ]);
    renderDoctor(doctor);
    renderJobsTable(jobsRes.jobs);
  } catch {
    // Handled globally on 401.
  }
}
