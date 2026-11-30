const DEFAULT_API = "http://127.0.0.1:8765";

async function getSettings() {
  return await chrome.storage.local.get({
    apiBase: DEFAULT_API,
    syncCookie: true,
    scope: "recent",
    maxLimit: 15,
    onlyImages: true
  });
}

async function readWeiboCookieString() {
  try {
    const cookies = await chrome.cookies.getAll({ domain: "weibo.com" });
    const keep = cookies.filter(c => ["SUB", "SUBP", "XSRF-TOKEN"].includes(c.name));
    return keep.map(c => `${c.name}=${c.value}`).join("; ");
  } catch (_) {
    return "";
  }
}

async function pushToLocalServer(items, autoStart = false) {
  const { apiBase, syncCookie } = await getSettings();
  const base = (apiBase || DEFAULT_API).replace(/\/+$/, "");
  const cookie = syncCookie ? await readWeiboCookieString() : "";

  const resp = await fetch(`${base}/api/queue`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ items, auto_start: autoStart, cookie })
  });
  const data = await resp.json();
  if (data.ok && typeof data.queue_count === "number") {
    chrome.action.setBadgeBackgroundColor({ color: "#2563eb" });
    chrome.action.setBadgeText({ text: data.queue_count > 0 ? String(data.queue_count) : "" });
  }
  return data;
}

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "wb-archiver-queue",
    title: "Add to Weibo Archiver Queue",
    contexts: ["page", "link", "image"],
    documentUrlPatterns: ["*://*.weibo.com/*", "*://*.weibo.cn/*"]
  });
  chrome.contextMenus.create({
    id: "wb-archiver-start",
    title: "Weibo Archiver: Process Immediately",
    contexts: ["page", "link", "image"],
    documentUrlPatterns: ["*://*.weibo.com/*", "*://*.weibo.cn/*"]
  });
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  const targetUrl = info.linkUrl || info.srcUrl || (tab && tab.url) || "";
  if (!targetUrl) return;
  const autoStart = info.menuItemId === "wb-archiver-start";
  try {
    await pushToLocalServer([{ url: targetUrl, title: (tab && tab.title) || "" }], autoStart);
  } catch (err) {
    console.warn("Weibo_Archiver service unreachable:", err);
  }
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg && msg.type === "WB_ARCHIVER_PUSH") {
    pushToLocalServer(msg.items || [], !!msg.autoStart)
      .then(data => sendResponse(data))
      .catch(err => sendResponse({ ok: false, error: "本地服务未连接 (" + err.message + ")" }));
    return true;
  }
  if (msg && msg.type === "WB_ARCHIVER_PING") {
    getSettings().then(async ({ apiBase }) => {
      try {
        const r = await fetch(`${(apiBase || DEFAULT_API).replace(/\/+$/, "")}/api/ping`);
        const d = await r.json();
        sendResponse({ ...d, apiBase: apiBase || DEFAULT_API });
      } catch (_) {
        sendResponse({ ok: false, apiBase: apiBase || DEFAULT_API });
      }
    });
    return true;
  }
});
