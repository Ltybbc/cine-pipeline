import { apiJson, getStoredToken, setCookieAuthenticated, setStoredToken, setUnauthorizedHandler, showToast } from "./js/api.js";
import { initProcessTab, refreshProcessTab } from "./js/tab_process.js";
import { initVoicesTab, refreshVoicesTab } from "./js/tab_voices.js";
import { initModelsTab, refreshModelsTab } from "./js/tab_models.js";
import { initSystemTab, refreshSystemTab } from "./js/tab_system.js";

const tabButtons = Array.from(document.querySelectorAll(".tab-btn"));
const tabPanels = {
  process: document.getElementById("tab-process"),
  voices: document.getElementById("tab-voices"),
  models: document.getElementById("tab-models"),
  system: document.getElementById("tab-system"),
};

const authDialog = document.getElementById("auth-dialog");
const authForm = document.getElementById("auth-form");
const authPasswordInput = document.getElementById("auth-password");
const authTokenInput = document.getElementById("auth-token");
const authError = document.getElementById("auth-error");
const authPill = document.getElementById("auth-pill");
const loginBtn = document.getElementById("btn-login");
const logoutBtn = document.getElementById("btn-logout");

let activeTab = "process";

function switchTab(tabName) {
  activeTab = tabName;
  for (const btn of tabButtons) {
    const isActive = btn.dataset.tab === tabName;
    btn.classList.toggle("is-active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
  }
  for (const [name, panel] of Object.entries(tabPanels)) {
    const isActive = name === tabName;
    panel.hidden = !isActive;
    panel.classList.toggle("is-active", isActive);
  }
  if (tabName === "process") refreshProcessTab();
  if (tabName === "voices") refreshVoicesTab();
  if (tabName === "models") refreshModelsTab();
  if (tabName === "system") refreshSystemTab();
}

for (const btn of tabButtons) {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
}

function openAuthDialog() {
  if (authDialog && !authDialog.open) {
    authError.hidden = true;
    authDialog.showModal();
  }
}

async function refreshAllTabs() {
  await Promise.all([
    refreshProcessTab(),
    refreshVoicesTab(),
    refreshModelsTab(),
    refreshSystemTab(),
  ]);
}

if (loginBtn) {
  loginBtn.addEventListener("click", () => openAuthDialog());
}

setUnauthorizedHandler(() => {
  openAuthDialog();
});

async function checkAuthStatus() {
  try {
    const status = await apiJson("api/v1/auth/status");
    if (!status.auth_enabled) {
      authPill.textContent = "Локальный режим";
      authPill.className = "pill pill-ok";
      if (loginBtn) loginBtn.hidden = true;
      logoutBtn.hidden = true;
      return true;
    }
    if (status.authenticated) {
      if (!getStoredToken()) {
        setCookieAuthenticated(true);
      }
      authPill.textContent = "Авторизован";
      authPill.className = "pill pill-info";
      if (loginBtn) loginBtn.hidden = true;
      logoutBtn.hidden = false;
      return true;
    }
    setCookieAuthenticated(false);
    authPill.textContent = "Требуется вход";
    authPill.className = "pill pill-warn";
    if (loginBtn) loginBtn.hidden = false;
    logoutBtn.hidden = true;
    openAuthDialog();
    return false;
  } catch {
    return false;
  }
}

authForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  authError.hidden = true;
  const password = authPasswordInput.value;
  const token = authTokenInput.value.trim();

  try {
    if (token) {
      setStoredToken(token);
    }
    await apiJson("api/v1/auth/login", {
      method: "POST",
      body: JSON.stringify({
        password: password || null,
        token: token || null,
      }),
    });
    setCookieAuthenticated(true);
    setStoredToken("");
    authPasswordInput.value = "";
    authTokenInput.value = "";
    authDialog.close();
    await checkAuthStatus();
    await refreshAllTabs();
    switchTab(activeTab);
    showToast("Вход выполнен");
  } catch (err) {
    setStoredToken("");
    authError.textContent = err.message || "Неверные учётные данные";
    authError.hidden = false;
  }
});

logoutBtn.addEventListener("click", async () => {
  setCookieAuthenticated(false);
  setStoredToken("");
  await apiJson("api/v1/auth/logout", { method: "POST" }).catch(() => {});
  await checkAuthStatus();
});

async function bootstrap() {
  initProcessTab(tabPanels.process);
  initVoicesTab(tabPanels.voices);
  initModelsTab(tabPanels.models);
  initSystemTab(tabPanels.system);
  const ok = await checkAuthStatus();
  if (ok) {
    switchTab("process");
  }
}

bootstrap();
