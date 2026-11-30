(() => {
  if (window.__WB_ARCHIVER_CONTENT_READY__) return;
  window.__WB_ARCHIVER_CONTENT_READY__ = true;

  // 严格匹配单条微博详情链接（排除不含 layerid 的 /n/昵称、/u/123、/p/ 等非单帖路径）
  const STRICT_POST_RE = /^https?:\/\/(?:www\.|m\.)?weibo\.c(?:om|n)\/(?:(?:detail|status)\/([A-Za-z0-9]{8,19})|(?:u\/)?(\d{5,15})\/([A-Za-z0-9]{8,19}))(?:[/?#].*)?$/i;
  const WEIBO_HOST_RE = /^(?:www\.|m\.|s\.)?weibo\.c(?:om|n)$/i;

  const HARD_RING_CAP = 30;
  const rollingMap = new Map();
  const midToUrlMap = new Map();
  const enqueuedKeys = new Set();
  let lastRouteKey = `${location.origin}${location.pathname}`;

  function getEffectiveHref() {
    return window.__WB_TEST_LOCATION_HREF__ || location.href;
  }

  function safeNewUrl(href) {
    const cur = getEffectiveHref();
    const base = cur.startsWith("http") ? cur : "https://weibo.com/";
    return new URL(href, base);
  }

  function extractLayerIdFromHref(href) {
    if (!href || !/layerid=/i.test(href)) return null;
    try {
      const u = safeNewUrl(href);
      if (!WEIBO_HOST_RE.test(u.hostname)) return null;
      let lid = u.searchParams.get("layerid") || u.searchParams.get("layerId") || "";
      if (!lid && u.hash && /layerid=/i.test(u.hash)) {
        const qPart = u.hash.includes("?") ? u.hash.split("?")[1] : u.hash.slice(1);
        const hp = new URLSearchParams(qPart);
        lid = hp.get("layerid") || hp.get("layerId") || "";
      }
      lid = lid.trim();
      const mDigits = lid.match(/(\d{12,20})$/);
      if (mDigits) lid = mDigits[1];
      return /^[A-Za-z0-9]{8,22}$/.test(lid) ? lid : null;
    } catch (_) {
      return null;
    }
  }

  function normalizeStrictPostUrl(href) {
    if (!href) return null;
    try {
      const lid = extractLayerIdFromHref(href);
      if (lid) {
        return midToUrlMap.get(lid) || `https://weibo.com/detail/${lid}`;
      }
      const u = safeNewUrl(href);
      const m = u.href.match(STRICT_POST_RE);
      if (!m) return null;
      return `${u.origin}${u.pathname}`;
    } catch (_) {
      return null;
    }
  }

  function checkRouteReset() {
    const curRoute = `${location.origin}${location.pathname}`;
    if (curRoute !== lastRouteKey) {
      lastRouteKey = curRoute;
      rollingMap.clear();
      midToUrlMap.clear();
    }
  }

  function upsertBufferItem(item) {
    if (!item || !item.url) return;
    const prev = rollingMap.get(item.url) || {};
    const mid = item.mid || prev.mid || "";
    const merged = {
      url: item.url,
      mid,
      author: item.author || prev.author || "",
      title: item.title || prev.title || "",
      img_count: Math.max(item.img_count || 0, prev.img_count || 0),
      inViewport: Boolean(item.inViewport),
      topY: typeof item.topY === "number" ? item.topY : 9999,
      updatedAt: Date.now()
    };
    if (mid) midToUrlMap.set(String(mid), item.url);
    if (rollingMap.has(item.url)) rollingMap.delete(item.url);
    rollingMap.set(item.url, merged);

    while (rollingMap.size > HARD_RING_CAP) {
      const oldestKey = rollingMap.keys().next().value;
      rollingMap.delete(oldestKey);
    }
  }

  window.addEventListener("wb-archiver-api-posts", (ev) => {
    checkRouteReset();
    const arr = (ev && ev.detail) || [];
    arr.forEach((it) => {
      const norm = normalizeStrictPostUrl(it.url);
      if (norm) upsertBufferItem({ ...it, url: norm });
    });
  });

  function countDomCardImages(card) {
    const resolvedPics = parseInt(card.getAttribute("data-wb-resolved-pics") || "0", 10);
    const imgs = card.querySelectorAll(
      'img.woo-picture-img, img[class*="_pic_"], img[class*="_focusImg_"], div[node-type="feed_list_media_prev"] img, .weibo-media img'
    );
    let domCount = imgs.length;
    const badge = card.querySelector('[class*="picture_mask"], [class*="_mask_"], .m-num');
    if (badge) {
      const m = badge.textContent.match(/\+\s*(\d+)/);
      if (m) domCount += parseInt(m[1], 10);
    }
    return Math.max(resolvedPics, domCount);
  }

  function extractPostFromCard(card) {
    let postUrl = normalizeStrictPostUrl(card.getAttribute("data-wb-resolved-url") || "");

    if (!postUrl) {
      const timeAnchors = card.querySelectorAll(
        'header a.head-info_time_6sFQg, header a[class*="_time_"], div.from > a, header a[href], .m-box-col a[href]'
      );
      for (const a of timeAnchors) {
        if (a.closest('div.retweet, [class*="Feed_retweet"], .card-comment')) continue;
        const norm = normalizeStrictPostUrl(a.href);
        if (norm) {
          postUrl = norm;
          break;
        }
      }
    }

    if (!postUrl) {
      for (const a of card.querySelectorAll("a[href]")) {
        if (a.closest('div.retweet, [class*="Feed_retweet"], .card-comment')) continue;
        const norm = normalizeStrictPostUrl(a.href);
        if (norm) {
          postUrl = norm;
          break;
        }
      }
    }

    const curHref = getEffectiveHref();
    if (!postUrl && !extractLayerIdFromHref(curHref)) {
      postUrl = normalizeStrictPostUrl(curHref);
    }
    if (!postUrl) return null;

    const authorEl = card.querySelector(
      'header a[usercard], a.head_name_24eEB, [class*="head_name"], a[nick-name], .m-text-cut'
    );
    const author = (
      card.getAttribute("data-wb-resolved-author")
      || (authorEl ? authorEl.textContent.trim().replace(/^@/, "") : "")
    );

    const textEl = card.querySelector(
      '[class*="detail_wbtext"], [class*="_wbtext_"], .wbpro-feed-content, .txt[node-type="feed_list_content"], .weibo-text'
    );
    const title = textEl
      ? textEl.textContent.replace(/\s+/g, " ").trim().slice(0, 60)
      : "";

    const rect = card.getBoundingClientRect();
    const inViewport = rect.height > 0 && rect.bottom > 30 && rect.top < window.innerHeight - 30;

    return {
      url: postUrl,
      author,
      title,
      img_count: countDomCardImages(card),
      inViewport,
      topY: Math.round(rect.top)
    };
  }

  function detectActiveLightbox() {
    const curHref = getEffectiveHref();
    const lid = extractLayerIdFromHref(curHref);
    const viewer = document.querySelector(
      'div[class*="picture-viewer_root"], div[class*="picture-viewer"], .woo-modal-wrap [class*="picture"]'
    );
    const isViewerVisible = viewer && viewer.getBoundingClientRect().width > 120 && viewer.getBoundingClientRect().height > 120;

    if (!lid && !isViewerVisible) return null;

    let postUrl = lid ? (midToUrlMap.get(lid) || `https://weibo.com/?layerid=${lid}`) : normalizeStrictPostUrl(curHref);
    // 若浮层打开但路由尚未写入 layerid，兜底读取查看器内当前展示图片的图床直链
    if (!postUrl && viewer) {
      const picEl = viewer.querySelector('img[class*="picture-viewer_pic"], img[class*="_pic_"], img[src*="sinaimg.cn"]');
      if (picEl && picEl.src && /sinaimg\.cn/i.test(picEl.src)) {
        postUrl = picEl.src;
      }
    }
    if (!postUrl) return null;

    const cached = (lid && midToUrlMap.get(lid) && rollingMap.get(midToUrlMap.get(lid))) || rollingMap.get(postUrl) || {};
    let activeIndex = 1;
    let totalImages = cached.img_count || 1;

    if (viewer) {
      const strip = viewer.querySelector('div[class*="picture-viewer_preview"], div[class*="_preview_"], ul[class*="preview"]');
      if (strip) {
        const thumbItems = Array.from(strip.children).filter(el => el.tagName !== "STYLE" && el.tagName !== "SCRIPT");
        if (thumbItems.length > 0) {
          totalImages = Math.max(totalImages, thumbItems.length);
          const curIdx = thumbItems.findIndex(el => /_cur_|active|current|selected/i.test(el.className || ""));
          if (curIdx >= 0) activeIndex = curIdx + 1;
        }
      }
      const numMatch = (viewer.textContent || "").match(/\b(\d{1,2})\s*\/\s*(\d{1,2})\b/);
      if (numMatch) {
        const idxCand = parseInt(numMatch[1], 10);
        const totCand = parseInt(numMatch[2], 10);
        if (idxCand >= 1 && totCand >= idxCand) {
          activeIndex = idxCand;
          totalImages = Math.max(totalImages, totCand);
        }
      }
    }

    return {
      active: true,
      layerid: lid || "",
      url: lid ? `https://weibo.com/?layerid=${lid}` : postUrl,
      canonicalUrl: cached.url || postUrl,
      author: cached.author || "",
      title: cached.title || (lid ? `大图预览 #${lid}` : ""),
      activeIndex,
      totalImages: Math.max(activeIndex, totalImages)
    };
  }

  function updateLightboxFloatingBar() {
    const lb = detectActiveLightbox();
    let bar = document.getElementById("wb-archiver-lightbox-bar");
    if (!lb) {
      if (bar) bar.style.display = "none";
      return;
    }

    if (!bar) {
      bar = document.createElement("div");
      bar.id = "wb-archiver-lightbox-bar";
      bar.style.cssText = [
        "position:fixed",
        "top:16px",
        "left:50%",
        "transform:translateX(-50%)",
        "z-index:2147483646",
        "display:flex",
        "align-items:center",
        "gap:8px",
        "padding:6px 12px",
        "border-radius:999px",
        "background:rgba(15,23,42,0.88)",
        "backdrop-filter:blur(8px)",
        "border:1px solid rgba(148,163,184,0.28)",
        "box-shadow:0 8px 24px rgba(0,0,0,0.35)",
        "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC',sans-serif",
        "font-size:12px",
        "color:#f8fafc"
      ].join(";");

      bar.innerHTML = `
        <span style="color:#94a3b8;font-weight:600;padding-right:2px;">Weibo Archiver</span>
        <button type="button" data-act="single" style="border:1px solid #38bdf8;background:#0284c7;color:#fff;border-radius:999px;padding:3px 10px;font-size:11.8px;font-weight:600;cursor:pointer;"></button>
        <button type="button" data-act="all" style="border:1px solid rgba(255,255,255,0.24);background:rgba(255,255,255,0.1);color:#f1f5f9;border-radius:999px;padding:3px 10px;font-size:11.8px;font-weight:600;cursor:pointer;"></button>
      `;

      bar.addEventListener("click", (ev) => {
        const btn = ev.target.closest("button[data-act]");
        if (!btn) return;
        ev.preventDefault();
        ev.stopPropagation();
        const curLb = detectActiveLightbox();
        if (!curLb) return;

        const isSingle = btn.dataset.act === "single";
        const runNow = ev.shiftKey;
        const payloadItem = {
          url: curLb.url,
          author: curLb.author,
          title: curLb.title,
          img_count: curLb.totalImages,
          selected_indices: isSingle ? [curLb.activeIndex] : null
        };
        const origLabel = btn.textContent;
        btn.textContent = "发送中...";
        chrome.runtime.sendMessage(
          { type: "WB_ARCHIVER_PUSH", items: [payloadItem], autoStart: runNow },
          (res) => {
            if (res && res.ok) {
              const markKey = isSingle ? `${curLb.canonicalUrl}#${curLb.activeIndex}` : `${curLb.canonicalUrl}#all`;
              enqueuedKeys.add(markKey);
              btn.textContent = runNow ? "✓ 已开始处理" : "✓ 已加入队列";
              btn.style.background = "#059669";
              btn.style.borderColor = "#34d399";
            } else {
              btn.textContent = "请启动 run.py";
              btn.style.background = "#dc2626";
              setTimeout(() => { btn.textContent = origLabel; }, 1800);
            }
          }
        );
      });

      document.body.appendChild(bar);
    }

    bar.style.display = "flex";
    const btnSingle = bar.querySelector('button[data-act="single"]');
    const btnAll = bar.querySelector('button[data-act="all"]');
    const singleKey = `${lb.canonicalUrl}#${lb.activeIndex}`;
    const allKey = `${lb.canonicalUrl}#all`;

    btnSingle.title = "仅将该张大图加入队列（按住 Shift 点击立即开始无水印处理）";
    btnAll.title = "将该帖全部图片加入队列（按住 Shift 点击立即开始无水印处理）";

    if (enqueuedKeys.has(singleKey)) {
      btnSingle.textContent = `✓ 第 ${lb.activeIndex} 张已入队`;
      btnSingle.style.background = "#059669";
      btnSingle.style.borderColor = "#34d399";
    } else {
      btnSingle.textContent = `+ 当前单图 (#${lb.activeIndex}/${lb.totalImages})`;
      btnSingle.style.background = "#0284c7";
      btnSingle.style.borderColor = "#38bdf8";
    }

    if (enqueuedKeys.has(allKey)) {
      btnAll.textContent = `✓ 整帖已入队`;
      btnAll.style.background = "#059669";
      btnAll.style.borderColor = "#34d399";
    } else {
      btnAll.textContent = `+ 整帖全部 (${lb.totalImages}图)`;
      btnAll.style.background = "rgba(255,255,255,0.12)";
      btnAll.style.borderColor = "rgba(255,255,255,0.25)";
    }
  }

  function updateCardActionButton(card, info) {
    const anchorBar = card.querySelector('header, .head-info_info_2AspQ, div.from, .m-box-col');
    if (!anchorBar) return;

    let btn = card.querySelector("button.wb-archiver-inline-btn");
    if (!info || info.img_count === 0) {
      if (btn) btn.style.display = "none";
      return;
    }

    if (!btn) {
      btn = document.createElement("button");
      btn.type = "button";
      btn.className = "wb-archiver-inline-btn";
      btn.title = "点击整帖加入 Weibo_Archiver 队列（Shift+点击立即处理；如需选部分图片可点击图片看大图或点右上角扩展图标）";
      btn.style.cssText = [
        "margin-left:8px",
        "border:1px solid #bfdbfe",
        "background:#eff6ff",
        "color:#1d4ed8",
        "font-size:11.5px",
        "line-height:1.4",
        "padding:1px 8px",
        "border-radius:999px",
        "cursor:pointer",
        "font-weight:600",
        "vertical-align:middle"
      ].join(";");

      btn.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        window.dispatchEvent(new CustomEvent("wb-archiver-scan-vue"));
        const liveInfo = extractPostFromCard(card);
        if (!liveInfo) return;
        const runNow = ev.shiftKey;
        btn.textContent = "...";
        chrome.runtime.sendMessage(
          { type: "WB_ARCHIVER_PUSH", items: [{ ...liveInfo, selected_indices: null }], autoStart: runNow },
          (res) => {
            if (res && res.ok) {
              enqueuedKeys.add(`${liveInfo.url}#all`);
              applyBtnStyle(btn, true, runNow);
            } else {
              btn.textContent = "未连服务";
              btn.style.background = "#fee2e2";
              btn.style.borderColor = "#fecaca";
              btn.style.color = "#b91c1c";
            }
          }
        );
      });
      anchorBar.appendChild(btn);
    }

    btn.style.display = "inline-block";
    if (btn.dataset.boundUrl !== info.url) {
      btn.dataset.boundUrl = info.url;
      applyBtnStyle(btn, enqueuedKeys.has(`${info.url}#all`), false);
    }
  }

  function applyBtnStyle(btn, isDone, started) {
    if (isDone) {
      btn.textContent = started ? "✓ 处理中" : "✓ 已入队";
      btn.style.background = "#d1fae5";
      btn.style.borderColor = "#6ee7b7";
      btn.style.color = "#047857";
    } else {
      btn.textContent = "+ 队列";
      btn.style.background = "#eff6ff";
      btn.style.borderColor = "#bfdbfe";
      btn.style.color = "#1d4ed8";
    }
  }

  function scanVisibleAndUpdateBuffer() {
    checkRouteReset();
    window.dispatchEvent(new CustomEvent("wb-archiver-scan-vue"));

    for (const v of rollingMap.values()) {
      v.inViewport = false;
      v.topY = 9999;
    }

    const cards = document.querySelectorAll(
      'article.woo-panel-main, article, #pl_feedlist_index div.card-wrap, .wb-item-wrap'
    );
    cards.forEach((card) => {
      const info = extractPostFromCard(card);
      updateCardActionButton(card, info);
      if (info) {
        upsertBufferItem(info);
      }
    });

    const lb = detectActiveLightbox();
    if (lb) {
      upsertBufferItem({
        url: lb.url,
        mid: lb.layerid,
        author: lb.author,
        title: lb.title,
        img_count: lb.totalImages,
        inViewport: true,
        topY: -10
      });
    } else {
      const selfStrict = normalizeStrictPostUrl(getEffectiveHref());
      if (selfStrict && !rollingMap.has(selfStrict)) {
        upsertBufferItem({
          url: selfStrict,
          author: "",
          title: document.title.replace(/\s*-\s*微博.*$/, "").slice(0, 60),
          img_count: Math.max(
            1,
            document.querySelectorAll('img.woo-picture-img, img[src*="sinaimg.cn"]:not([src*="face"])').length
          ),
          inViewport: true,
          topY: 0
        });
      }
    }

    updateLightboxFloatingBar();
  }

  function getCapturedSnapshot(scopeMode, limitCount, onlyWithImages) {
    scanVisibleAndUpdateBuffer();
    const limit = Math.max(1, Math.min(HARD_RING_CAP, parseInt(limitCount || 15, 10)));
    let all = Array.from(rollingMap.values());

    if (onlyWithImages) {
      const filtered = all.filter((x) => x.img_count > 0);
      if (filtered.length > 0 || all.length > 1) all = filtered;
    }

    if (scopeMode === "viewport") {
      return all
        .filter((x) => x.inViewport)
        .sort((a, b) => a.topY - b.topY)
        .slice(0, limit);
    }

    const inView = all.filter((x) => x.inViewport).sort((a, b) => a.topY - b.topY);
    const offView = all.filter((x) => !x.inViewport).sort((a, b) => b.updatedAt - a.updatedAt);
    return [...inView, ...offView].slice(0, limit);
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg) return;
    if (msg.type === "WB_ARCHIVER_SCAN_PAGE") {
      const posts = getCapturedSnapshot(msg.scope || "recent", msg.limit || 15, msg.onlyImages !== false);
      const lightbox = detectActiveLightbox();
      sendResponse({
        ok: true,
        pageUrl: getEffectiveHref(),
        totalBuffered: rollingMap.size,
        lightbox,
        posts
      });
      return;
    }
    if (msg.type === "WB_ARCHIVER_CLEAR_BUFFER") {
      rollingMap.clear();
      midToUrlMap.clear();
      scanVisibleAndUpdateBuffer();
      const posts = getCapturedSnapshot("viewport", msg.limit || 15, msg.onlyImages !== false);
      sendResponse({ ok: true, totalBuffered: rollingMap.size, lightbox: detectActiveLightbox(), posts });
    }
  });

  let tickTimer = null;
  function scheduleScan() {
    if (tickTimer) return;
    tickTimer = setTimeout(() => {
      tickTimer = null;
      scanVisibleAndUpdateBuffer();
    }, 220);
  }

  scanVisibleAndUpdateBuffer();
  window.addEventListener("scroll", scheduleScan, { passive: true });
  window.addEventListener("popstate", scheduleScan);
  new MutationObserver(scheduleScan).observe(document.documentElement, { childList: true, subtree: true });
})();
