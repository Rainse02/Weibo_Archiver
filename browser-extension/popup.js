const STRICT_OR_LAYER_RE = /^https?:\/\/(?:www\.|m\.|s\.)?weibo\.c(?:om|n)\/(?:(?:detail|status)\/([A-Za-z0-9]{8,19})|(?:u\/)?(\d{5,15})\/([A-Za-z0-9]{8,19})|.*[?&]layerid=[A-Za-z0-9]{8,22})/i;

let scannedPosts = [];
let activeLightbox = null;
// 记录每条帖子可选的子集图片序号：key = postIndex, value = Set<number>；未设置或满选代表 null（默认全部）
const postSelectionMap = new Map();
let apiBaseUrl = "http://127.0.0.1:8765";
let activeTabId = null;

function esc(s) {
  return String(s || "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function showMsg(txt, isErr = false) {
  const el = document.getElementById("toastMsg");
  el.style.color = isErr ? "#dc2626" : "#059669";
  el.textContent = txt;
}

function renderLightboxBanner(lb) {
  activeLightbox = lb && lb.active ? lb : null;
  const banner = document.getElementById("lightboxBanner");
  if (!activeLightbox) {
    banner.style.display = "none";
    return;
  }
  banner.style.display = "block";
  const authorPrefix = activeLightbox.author ? `@${activeLightbox.author} · ` : "";
  document.getElementById("lbTitle").textContent = `${authorPrefix}当前看大图浮层`;
  document.getElementById("lbCounter").textContent = `第 ${activeLightbox.activeIndex} / ${activeLightbox.totalImages} 张`;
  document.getElementById("btnLbSingle").textContent = `仅处理当前图 (#${activeLightbox.activeIndex})`;
  document.getElementById("btnLbAll").textContent = `整帖全部 (${activeLightbox.totalImages}图)`;
}

function getEffectiveSelectionForPost(idx) {
  const p = scannedPosts[idx];
  if (!p) return null;
  const set = postSelectionMap.get(idx);
  const total = Math.max(1, p.img_count || 1);
  if (!set || set.size === 0 || set.size >= total) return null; // 默认处理全部
  return Array.from(set).sort((a, b) => a - b);
}

function updatePillAndChips(idx) {
  const p = scannedPosts[idx];
  if (!p) return;
  const total = Math.max(1, p.img_count || 1);
  const sel = getEffectiveSelectionForPost(idx);
  const pill = document.querySelector(`.pic-pill[data-pill-idx="${idx}"]`);
  if (pill) {
    if (!sel) {
      pill.textContent = p.img_count > 1 ? `全部 ${p.img_count} 图 ▾` : (p.img_count === 1 ? "1 图" : "全部 ▾");
      pill.classList.remove("partial");
    } else {
      pill.textContent = `已选 ${sel.length}/${total} 张 ▾`;
      pill.classList.add("partial");
    }
  }
  const drawer = document.querySelector(`.idx-drawer[data-drawer-idx="${idx}"]`);
  if (drawer) {
    const activeSet = sel ? new Set(sel) : null;
    drawer.querySelectorAll(".idx-chip[data-pic-no]").forEach(btn => {
      const no = parseInt(btn.dataset.picNo, 10);
      btn.classList.toggle("on", !activeSet || activeSet.has(no));
    });
  }
}

function renderPosts(posts) {
  scannedPosts = posts || [];
  postSelectionMap.clear();
  const box = document.getElementById("postList");
  if (!scannedPosts.length) {
    box.innerHTML = `<div class="empty">当前范围暂无匹配的有图微博<br/><span style="font-size:11px;">可轻微滑动页面、点击查看大图，或取消“仅看有图”过滤</span></div>`;
    document.getElementById("chkAll").checked = false;
    return;
  }

  box.innerHTML = scannedPosts.map((p, i) => {
    const autoCheck = scannedPosts.length === 1 || (p.inViewport && p.img_count > 0);
    const total = Math.max(1, Math.min(36, p.img_count || 9));
    const canPickSub = (p.img_count || 0) !== 1;
    const chipsHtml = Array.from({ length: total }, (_, k) => {
      const no = k + 1;
      return `<button type="button" class="idx-chip on" data-post-idx="${i}" data-pic-no="${no}">${no}</button>`;
    }).join("");

    return `
      <div class="item-wrap">
        <div class="item">
          <input type="checkbox" class="post-chk" data-idx="${i}" ${autoCheck ? "checked" : ""} />
          <div class="meta">
            <div class="meta-hd">
              <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(p.author ? "@" + p.author : "微博帖子")}</span>
              <div class="pills">
                ${p.inViewport ? `<span class="view-pill">当前屏幕</span>` : ""}
                <span class="pic-pill" data-pill-idx="${i}" title="${canPickSub ? "点击按序号选择部分图片（默认全部）" : "单图微博"}">${
                  p.img_count > 1 ? `全部 ${p.img_count} 图 ▾` : (p.img_count === 1 ? "1 图" : "全部 ▾")
                }</span>
              </div>
            </div>
            <div class="meta-txt" data-toggle-chk="${i}" title="${esc(p.url)}">${esc(p.title || p.url)}</div>
          </div>
        </div>
        ${canPickSub ? `
        <div class="idx-drawer" data-drawer-idx="${i}">
          <div class="idx-hint">
            <span>点选需要处理的图片序号（默认全选）：</span>
            <div style="display:flex;gap:8px;">
              <button type="button" class="link-btn" data-sel-act="all" data-post-idx="${i}">全选</button>
              <button type="button" class="link-btn" data-sel-act="only1" data-post-idx="${i}" style="color:#64748b;">仅首图</button>
            </div>
          </div>
          <div class="idx-grid">${chipsHtml}</div>
        </div>` : ""}
      </div>
    `;
  }).join("");

  syncAllCheckboxState();
}

function syncAllCheckboxState() {
  const allChks = document.querySelectorAll(".post-chk");
  const checkedChks = document.querySelectorAll(".post-chk:checked");
  document.getElementById("chkAll").checked = allChks.length > 0 && allChks.length === checkedChks.length;
}

document.getElementById("postList").addEventListener("click", (ev) => {
  const pill = ev.target.closest(".pic-pill[data-pill-idx]");
  if (pill) {
    const idx = parseInt(pill.dataset.pillIdx, 10);
    const drawer = document.querySelector(`.idx-drawer[data-drawer-idx="${idx}"]`);
    if (drawer) drawer.classList.toggle("open");
    return;
  }

  const actBtn = ev.target.closest("button[data-sel-act]");
  if (actBtn) {
    const idx = parseInt(actBtn.dataset.postIdx, 10);
    if (actBtn.dataset.selAct === "all") {
      postSelectionMap.delete(idx);
    } else if (actBtn.dataset.selAct === "only1") {
      postSelectionMap.set(idx, new Set([1]));
    }
    const chk = document.querySelector(`.post-chk[data-idx="${idx}"]`);
    if (chk) chk.checked = true;
    updatePillAndChips(idx);
    syncAllCheckboxState();
    return;
  }

  const chip = ev.target.closest(".idx-chip[data-pic-no]");
  if (chip) {
    const idx = parseInt(chip.dataset.postIdx, 10);
    const no = parseInt(chip.dataset.picNo, 10);
    const p = scannedPosts[idx];
    const total = Math.max(1, Math.min(36, (p && p.img_count) || 9));
    let cur = postSelectionMap.get(idx);
    if (!cur) {
      // 从默认全选状态首次点击某张时，提供直觉交互：若点击某个序号，切换掉该序号；若只剩 0 张则仅选该张
      cur = new Set(Array.from({ length: total }, (_, k) => k + 1));
    }
    if (cur.has(no)) {
      if (cur.size > 1) cur.delete(no);
    } else {
      cur.add(no);
    }
    if (cur.size >= total) {
      postSelectionMap.delete(idx);
    } else {
      postSelectionMap.set(idx, cur);
    }
    const chk = document.querySelector(`.post-chk[data-idx="${idx}"]`);
    if (chk) chk.checked = true;
    updatePillAndChips(idx);
    syncAllCheckboxState();
    return;
  }

  const txtToggle = ev.target.closest("[data-toggle-chk]");
  if (txtToggle) {
    const idx = parseInt(txtToggle.dataset.toggleChk, 10);
    const chk = document.querySelector(`.post-chk[data-idx="${idx}"]`);
    if (chk) {
      chk.checked = !chk.checked;
      syncAllCheckboxState();
    }
  }
});

document.getElementById("postList").addEventListener("change", (ev) => {
  if (ev.target.classList.contains("post-chk")) syncAllCheckboxState();
});

function getSelectedItems() {
  const chks = document.querySelectorAll(".post-chk:checked");
  return Array.from(chks).map(c => {
    const idx = parseInt(c.dataset.idx, 10);
    const p = scannedPosts[idx];
    if (!p) return null;
    return {
      ...p,
      selected_indices: getEffectiveSelectionForPost(idx)
    };
  }).filter(Boolean);
}

async function queryTabPosts(ensureInjected = true) {
  if (!activeTabId) return;
  const scope = document.getElementById("selScope").value;
  const limit = parseInt(document.getElementById("selLimit").value || "15", 10);
  const onlyImages = document.getElementById("chkOnlyImg").checked;

  chrome.storage.local.set({ scope, maxLimit: limit, onlyImages });

  chrome.tabs.sendMessage(
    activeTabId,
    { type: "WB_ARCHIVER_SCAN_PAGE", scope, limit, onlyImages },
    async (res) => {
      if (chrome.runtime.lastError || !res || !res.ok) {
        if (ensureInjected && chrome.scripting) {
          try {
            await chrome.scripting.executeScript({
              target: { tabId: activeTabId },
              files: ["page_hook.js"],
              world: "MAIN"
            });
            await chrome.scripting.executeScript({
              target: { tabId: activeTabId },
              files: ["content.js"]
            });
            setTimeout(() => queryTabPosts(false), 120);
            return;
          } catch (_) {}
        }
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (tab && tab.url && STRICT_OR_LAYER_RE.test(tab.url)) {
          renderLightboxBanner(null);
          renderPosts([{ url: tab.url, author: "", title: tab.title || tab.url, img_count: 0, inViewport: true }]);
        } else {
          renderLightboxBanner(null);
          renderPosts([]);
        }
        return;
      }
      renderLightboxBanner(res.lightbox);
      renderPosts(res.posts);
    }
  );
}

function pushItems(items, autoStart) {
  chrome.runtime.sendMessage({ type: "WB_ARCHIVER_PUSH", items, autoStart }, (res) => {
    if (res && res.ok) {
      if (autoStart) {
        showMsg(`已开始处理 (${res.count} 项)`);
      } else {
        showMsg(`已同步至队列 (当前共 ${res.queue_count} 项)`);
        document.getElementById("queueStat").textContent = `队列: ${res.queue_count}`;
      }
    } else {
      showMsg((res && res.error) || "请先启动 python run.py", true);
    }
  });
}

document.getElementById("btnLbSingle").addEventListener("click", () => {
  if (!activeLightbox) return;
  pushItems([{
    url: activeLightbox.url,
    author: activeLightbox.author,
    title: activeLightbox.title,
    img_count: activeLightbox.totalImages,
    selected_indices: [activeLightbox.activeIndex]
  }], true);
});

document.getElementById("btnLbAll").addEventListener("click", () => {
  if (!activeLightbox) return;
  pushItems([{
    url: activeLightbox.url,
    author: activeLightbox.author,
    title: activeLightbox.title,
    img_count: activeLightbox.totalImages,
    selected_indices: null
  }], true);
});

document.getElementById("selScope").addEventListener("change", () => queryTabPosts(false));
document.getElementById("selLimit").addEventListener("change", () => queryTabPosts(false));
document.getElementById("chkOnlyImg").addEventListener("change", () => queryTabPosts(false));

document.getElementById("btnResetPageBuf").addEventListener("click", () => {
  if (!activeTabId) return;
  const limit = parseInt(document.getElementById("selLimit").value || "15", 10);
  const onlyImages = document.getElementById("chkOnlyImg").checked;
  chrome.tabs.sendMessage(activeTabId, { type: "WB_ARCHIVER_CLEAR_BUFFER", limit, onlyImages }, (res) => {
    if (res && res.ok) {
      renderLightboxBanner(res.lightbox);
      renderPosts(res.posts);
      showMsg("已重置为当前屏幕可见帖");
    }
  });
});

document.getElementById("chkAll").addEventListener("change", (e) => {
  const on = e.target.checked;
  document.querySelectorAll(".post-chk").forEach(c => { c.checked = on; });
});

document.getElementById("chkCookie").addEventListener("change", (e) => {
  chrome.storage.local.set({ syncCookie: e.target.checked });
});

document.getElementById("btnOpenDashboard").addEventListener("click", () => {
  chrome.tabs.create({ url: apiBaseUrl });
});

function submitSelected(autoStart) {
  const items = getSelectedItems();
  if (!items.length) {
    showMsg("请至少勾选一条微博", true);
    return;
  }
  pushItems(items, autoStart);
}

document.getElementById("btnQueue").addEventListener("click", () => submitSelected(false));
document.getElementById("btnStartNow").addEventListener("click", () => submitSelected(true));

(async function init() {
  const st = await chrome.storage.local.get({
    syncCookie: true,
    scope: "recent",
    maxLimit: 15,
    onlyImages: true
  });
  document.getElementById("chkCookie").checked = !!st.syncCookie;
  document.getElementById("selScope").value = st.scope || "recent";
  document.getElementById("selLimit").value = String(st.maxLimit || 15);
  document.getElementById("chkOnlyImg").checked = st.onlyImages !== false;

  chrome.runtime.sendMessage({ type: "WB_ARCHIVER_PING" }, (res) => {
    const dot = document.getElementById("srvDot");
    if (res && res.apiBase) apiBaseUrl = res.apiBase;
    if (res && res.ok) {
      dot.textContent = "● 在线";
      dot.className = "dot on";
      document.getElementById("queueStat").textContent = `队列: ${res.queue_count || 0}`;
    } else {
      dot.textContent = "未启动 run.py";
      dot.className = "dot off";
    }
  });

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.id) return;
  activeTabId = tab.id;
  queryTabPosts(true);
})();
