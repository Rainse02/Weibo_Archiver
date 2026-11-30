(() => {
  if (window.__WB_ARCHIVER_MAIN_HOOKED__) return;
  window.__WB_ARCHIVER_MAIN_HOOKED__ = true;

  const FEED_API_RE = /\/ajax\/(?:statuses\/(?:mymblog|show|RepostTimeline)|feed\/|favorites\/|profile\/)|\/statuses\/extend/i;

  function countStatusImages(st) {
    if (!st || typeof st !== "object") return 0;
    if (typeof st.pic_num === "number" && st.pic_num > 0) return st.pic_num;
    if (Array.isArray(st.pic_ids) && st.pic_ids.length > 0) return st.pic_ids.length;
    if (Array.isArray(st.pics) && st.pics.length > 0) return st.pics.length;
    if (st.mix_media_info && Array.isArray(st.mix_media_info.items)) {
      return st.mix_media_info.items.filter(x => x && x.type === "pic").length;
    }
    if (st.retweeted_status) return countStatusImages(st.retweeted_status);
    return 0;
  }

  function statusToSummary(st) {
    if (!st || typeof st !== "object") return null;
    const bid = st.mblogid || st.bid || "";
    const mid = st.idstr || st.mid || (st.id ? String(st.id) : "");
    const user = st.user || {};
    const uid = user.idstr || (user.id ? String(user.id) : "");
    if (!bid && !mid) return null;

    const url = (uid && bid)
      ? `https://weibo.com/${uid}/${bid}`
      : `https://weibo.com/detail/${mid || bid}`;
    const rawText = (st.text_raw || st.text || "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
    return {
      url,
      postId: bid || mid,
      mid,
      author: user.screen_name || "",
      title: rawText.slice(0, 60),
      img_count: countStatusImages(st)
    };
  }

  function emitStatuses(rawJson) {
    if (!rawJson || typeof rawJson !== "object") return;
    const candidates = [];
    if (rawJson.data) {
      if (Array.isArray(rawJson.data.list)) candidates.push(...rawJson.data.list);
      if (Array.isArray(rawJson.data.statuses)) candidates.push(...rawJson.data.statuses);
      if (rawJson.data.mblogid || rawJson.data.mid) candidates.push(rawJson.data);
    }
    if (Array.isArray(rawJson.statuses)) candidates.push(...rawJson.statuses);
    if (rawJson.mblogid || rawJson.mid) candidates.push(rawJson);

    const parsed = candidates.map(statusToSummary).filter(Boolean);
    if (parsed.length > 0) {
      window.dispatchEvent(new CustomEvent("wb-archiver-api-posts", { detail: parsed }));
    }
  }

  // 1. 嗅探微博自身瀑布流 XHR JSON 响应（只读不改写）
  const origOpen = XMLHttpRequest.prototype.open;
  const origSend = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.open = function (method, url, ...rest) {
    this.__wbUrl = typeof url === "string" ? url : String(url || "");
    return origOpen.call(this, method, url, ...rest);
  };
  XMLHttpRequest.prototype.send = function (...args) {
    if (this.__wbUrl && FEED_API_RE.test(this.__wbUrl)) {
      this.addEventListener("load", function () {
        try {
          if (this.responseType === "json" && this.response) {
            emitStatuses(this.response);
          } else if (!this.responseType || this.responseType === "text") {
            const txt = this.responseText;
            if (txt && txt.trim().startsWith("{")) emitStatuses(JSON.parse(txt));
          }
        } catch (_) {}
      });
    }
    return origSend.apply(this, args);
  };

  // 2. 嗅探 fetch 流（只读克隆）
  if (typeof window.fetch === "function") {
    const origFetch = window.fetch;
    window.fetch = async function (...args) {
      const resp = await origFetch.apply(this, args);
      try {
        const reqUrl = typeof args[0] === "string" ? args[0] : (args[0] && args[0].url) || "";
        if (FEED_API_RE.test(reqUrl)) {
          resp.clone().json().then(emitStatuses).catch(() => {});
        }
      } catch (_) {}
      return resp;
    };
  }

  // 3. 响应隔离世界请求：从当前已挂载的 Vue 虚拟列表节点直接提取绑定数据（支持免刷新即刻识别已打开标签页）
  function extractVueBoundStatus(el) {
    let cur = el;
    for (let depth = 0; cur && depth < 6; depth++) {
      const v2 = cur.__vue__;
      if (v2) {
        const cand = v2.data || v2.item || v2.source || (v2.$props && (v2.$props.data || v2.$props.item));
        const s = statusToSummary(cand);
        if (s) return s;
      }
      const v3 = cur.__vueParentComponent;
      if (v3) {
        const p = v3.props || {};
        const ctx = v3.ctx || {};
        const cand = p.data || p.item || p.source || ctx.data || ctx.item;
        const s = statusToSummary(cand);
        if (s) return s;
      }
      cur = cur.parentElement;
    }
    return null;
  }

  window.addEventListener("wb-archiver-scan-vue", () => {
    const nodes = document.querySelectorAll(
      "article.woo-panel-main, .vue-recycle-scroller__item-view, article"
    );
    const out = [];
    nodes.forEach((node) => {
      const s = extractVueBoundStatus(node);
      if (s) {
        const rect = node.getBoundingClientRect();
        const inViewport = rect.height > 0 && rect.bottom > 40 && rect.top < window.innerHeight - 40;
        node.setAttribute("data-wb-resolved-url", s.url);
        node.setAttribute("data-wb-resolved-pics", String(s.img_count || 0));
        if (s.author) node.setAttribute("data-wb-resolved-author", s.author);
        out.push({ ...s, inViewport, topY: Math.round(rect.top) });
      }
    });
    if (out.length > 0) {
      window.dispatchEvent(new CustomEvent("wb-archiver-api-posts", { detail: out }));
    }
  });
})();
