const TOKEN_STORAGE_KEY = "cine_api_token";
let onUnauthorizedHandler = null;
let cookieAuthenticated = false;

export function setCookieAuthenticated(flag) {
  cookieAuthenticated = Boolean(flag);
}

export function setUnauthorizedHandler(fn) {
  onUnauthorizedHandler = fn;
}

export function getStoredToken() {
  return sessionStorage.getItem(TOKEN_STORAGE_KEY) || "";
}

export function setStoredToken(token) {
  if (token) {
    sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
  } else {
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  }
}

export function authHeaders(extra = {}) {
  const headers = { ...extra };
  const token = getStoredToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

export function withTokenQuery(url) {
  if (cookieAuthenticated) return url;
  const token = getStoredToken();
  if (!token) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(token)}`;
}

export async function apiFetch(path, options = {}) {
  const headers = authHeaders(options.headers || {});
  const resp = await fetch(path, {
    credentials: "same-origin",
    ...options,
    headers,
  });
  if (resp.status === 401 && onUnauthorizedHandler) {
    onUnauthorizedHandler();
  }
  return resp;
}

export async function apiJson(path, options = {}) {
  const headers = { ...options.headers };
  if (options.body && typeof options.body === "string" && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const resp = await apiFetch(path, { ...options, headers });
  const text = await resp.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!resp.ok) {
    const detail = data && data.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : `HTTP ${resp.status}`;
    throw new Error(detail);
  }
  return data;
}

export async function uploadFileInChunks(file, onProgress) {
  const chunkSize = 8 * 1024 * 1024;
  const initData = await apiJson("api/v1/uploads/init", {
    method: "POST",
    body: JSON.stringify({
      filename: file.name,
      total_size: file.size,
      chunk_size: chunkSize,
    }),
  });

  const { upload_id: uploadId, total_chunks: totalChunks } = initData;
  for (let idx = 0; idx < totalChunks; idx += 1) {
    const start = idx * chunkSize;
    const end = Math.min(file.size, start + chunkSize);
    const slice = file.slice(start, end);
    const resp = await apiFetch(`api/v1/uploads/${encodeURIComponent(uploadId)}/chunk/${idx}`, {
      method: "PUT",
      headers: { "Content-Type": "application/octet-stream" },
      body: slice,
    });
    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(errText || `Ошибка загрузки чанка ${idx}`);
    }
    if (onProgress) {
      onProgress({ index: idx + 1, totalChunks, percent: Math.round(((idx + 1) / totalChunks) * 100) });
    }
  }

  return apiJson(`api/v1/uploads/${encodeURIComponent(uploadId)}/complete`, {
    method: "POST",
  });
}

export function showToast(message, isError = false) {
  const region = document.getElementById("toast-region");
  if (!region) return;
  const node = document.createElement("div");
  node.className = `toast${isError ? " is-error" : ""}`;
  node.textContent = message;
  region.appendChild(node);
  window.setTimeout(() => {
    node.remove();
  }, 4200);
}
