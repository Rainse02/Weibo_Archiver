# -*- coding: utf-8 -*-
"""
weibo_archiver/providers/weibo.py
微博平台数据源实现（支持单帖详情链接、浏览流看大图 ?layerid= 链接、图片直链、可选分图序号解析、访客凭证与防盗链下载）。
"""

from __future__ import annotations

import html
import http.cookiejar
import json
import os
import random
import re
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import requests

from ..config import AppSettings
from ..models import (
    InputTarget,
    MediaAsset,
    MediaKind,
    PostEntity,
    format_index_selection,
    parse_index_selection,
)
from .base import BasePlatformProvider, ProviderError

CN_TZ = timezone(timedelta(hours=8))
ALPHABET_62 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
HASHTAG_RE = re.compile(r"#([^#\r\n]{1,40})#")

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

# 严格匹配微博单帖详情链接（排除不含 layerid 的 /u/123、/n/昵称、/p/ 等主页路径）
POST_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.|m\.)?weibo\.c(?:om|n)/"
    r"(?:(?:detail|status)/([A-Za-z0-9]{8,19})|(?:u/)?(\d{5,15})/([A-Za-z0-9]{8,19}))(?:[/?#].*)?$",
    re.IGNORECASE,
)

# 匹配微博任意浏览页面点击查看大图时的浮层链接（如 https://weibo.com/?layerid=5000000000000001）
WEIBO_HOST_RE = re.compile(r"^(?:www\.|m\.|s\.)?weibo\.c(?:om|n)$", re.IGNORECASE)
LAYERID_VALUE_RE = re.compile(r"^[A-Za-z0-9]{8,22}$")

IMAGE_URL_RE = re.compile(
    r"^(?:https?://)?([a-z0-9]+)\.sinaimg\.cn/([a-z0-9_]+)/([A-Za-z0-9]{16,40})\.([a-zA-Z0-9]{3,4})(?:[?#].*)?$",
    re.IGNORECASE,
)

EMBEDDED_WEIBO_URL_RE = re.compile(
    r"https?://(?:(?:www\.|m\.|s\.)?weibo\.c(?:om|n)/[^\s<>\"'，。；！？（）【】\[\]]*(?:\[[0-9,\-\s，、]+\])?|[a-z0-9]+\.sinaimg\.cn/[^\s<>\"'，。；！？（）【】\[\]]+)",
    re.IGNORECASE,
)

BARE_PID_RE = re.compile(r"^([A-Za-z0-9]{22,36})(?:\.(jpg|jpeg|png|webp|gif))?$", re.IGNORECASE)
TRAILING_BRACKET_SEL_RE = re.compile(r"^(.*?)\[([0-9,\-\s，、]+)\]$")
FRAGMENT_SEL_RE = re.compile(r"(?:^|[&#])(?:p|pic|pics|img|index|select)=([0-9,\-]+)", re.IGNORECASE)


def base62_encode(num: int) -> str:
    if num == 0:
        return ALPHABET_62[0]
    out: List[str] = []
    while num > 0:
        num, rem = divmod(num, 62)
        out.append(ALPHABET_62[rem])
    return "".join(reversed(out))


def base62_decode(text: str) -> int:
    val = 0
    for ch in text:
        idx = ALPHABET_62.find(ch)
        if idx < 0:
            raise ValueError(f"非法 Base62 字符: {ch!r}")
        val = val * 62 + idx
    return val


def mid_to_bid(mid: str | int) -> str:
    s = str(mid).strip()
    if not s.isdigit():
        return s
    parts: List[str] = []
    for end in range(len(s), 0, -7):
        start = max(0, end - 7)
        b62 = base62_encode(int(s[start:end]))
        parts.append(b62.rjust(4, "0") if start > 0 else b62)
    return "".join(reversed(parts)).lstrip("0") or "0"


def bid_to_mid(bid: str) -> str:
    s = bid.strip()
    if s.isdigit() and len(s) >= 12:
        return s
    parts: List[str] = []
    for end in range(len(s), 0, -4):
        start = max(0, end - 4)
        dec = str(base62_decode(s[start:end]))
        parts.append(dec.rjust(7, "0") if start > 0 else dec)
    return "".join(reversed(parts)).lstrip("0") or "0"


def decode_sina_pid(pid: str) -> Dict[str, Optional[int | str]]:
    info: Dict[str, Optional[int | str]] = {"uid": None, "width": None, "height": None}
    if not pid or len(pid) < 16:
        return info
    prefix = pid[:8]
    try:
        info["uid"] = str(base62_decode(prefix)) if prefix.startswith("00") else str(int(prefix, 16))
    except Exception:
        pass
    m_dim = re.search(r"j3([0-9a-z]{3})([0-9a-z]{3})[0-9a-z]{2,4}$", pid.lower())
    if m_dim:
        try:
            w, h = int(m_dim.group(1), 36), int(m_dim.group(2), 36)
            if 32 <= w <= 65535 and 32 <= h <= 65535:
                info["width"], info["height"] = w, h
        except Exception:
            pass
    return info


def build_weibo_image_asset(url_or_pid: str) -> MediaAsset:
    s = url_or_pid.strip()
    m_img = IMAGE_URL_RE.match(s)
    if m_img:
        sub, _bucket, pid, ext = m_img.groups()
        sub_l = sub.lower()
        host = (
            f"{sub_l}.sinaimg.cn"
            if sub_l.startswith(("wx1", "wx2", "wx3", "wx4"))
            else f"wx{sub_l[-1] if sub_l[-1] in '1234' else '2'}.sinaimg.cn"
        )
        ext_l = ext.lower()
    else:
        m_pid = BARE_PID_RE.match(s)
        if not m_pid:
            raise ValueError(f"无法识别为微博图片直链或 PID: {url_or_pid!r}")
        pid, ext_l, host = m_pid.group(1), (m_pid.group(2) or "jpg").lower(), "wx1.sinaimg.cn"

    dec = decode_sina_pid(pid)
    kind = MediaKind.ANIMATED_IMAGE if ext_l == "gif" else MediaKind.STATIC_IMAGE
    return MediaAsset(
        asset_id=pid,
        ext=ext_l,
        kind=kind,
        primary_url=f"https://{host}/large/{pid}.{ext_l}",
        reference_url="" if kind == MediaKind.ANIMATED_IMAGE else f"https://{host}/oslarge/{pid}.{ext_l}",
        thumb_url=f"https://{host}/orj360/{pid}.{ext_l}",
        author_id_hint=dec["uid"] if isinstance(dec["uid"], str) else None,
        width_hint=dec["width"] if isinstance(dec["width"], int) else None,
        height_hint=dec["height"] if isinstance(dec["height"], int) else None,
    )


def extract_layerid_from_url(url_str: str) -> Optional[Tuple[str, Optional[str]]]:
    """
    从微博看大图弹窗链接中提取 layerid（即 16 位微博 mid）与可选作者 UID 提示。
    示例格式：
      - https://weibo.com/?layerid=5000000000000001
      - https://weibo.com/u/1000000001?layerid=5000000000000001
    """
    s = url_str.strip()
    if "layerid=" not in s.lower():
        return None
    full = s if re.match(r"^https?://", s, re.IGNORECASE) else f"https://{s}"
    try:
        parsed = urlparse(full)
    except Exception:
        return None
    host = (parsed.hostname or "").lower()
    if not WEIBO_HOST_RE.match(host):
        return None

    qs = parse_qs(parsed.query)
    layer_vals = qs.get("layerid") or qs.get("layerId") or []
    if not layer_vals and parsed.fragment and "layerid=" in parsed.fragment.lower():
        frag_q = parsed.fragment.split("?", 1)[-1] if "?" in parsed.fragment else parsed.fragment
        frag_qs = parse_qs(frag_q)
        layer_vals = frag_qs.get("layerid") or frag_qs.get("layerId") or []

    if not layer_vals:
        return None

    raw_lid = str(layer_vals[0]).strip()
    m_digits = re.search(r"(\d{12,20})$", raw_lid)
    lid = m_digits.group(1) if m_digits else raw_lid
    if not LAYERID_VALUE_RE.match(lid):
        return None

    m_uid = re.match(r"^/u/(\d{5,15})(?:/|$)", parsed.path or "")
    uid_hint = m_uid.group(1) if m_uid else None
    return lid, uid_hint


def _split_selection_modifier(raw_token: str) -> Tuple[str, Optional[Tuple[int, ...]]]:
    s = raw_token.strip().strip("\"'")
    picked: Optional[Tuple[int, ...]] = None

    m_brk = TRAILING_BRACKET_SEL_RE.match(s)
    if m_brk:
        s = m_brk.group(1).strip()
        picked = parse_index_selection(m_brk.group(2))

    if "#" in s:
        base_part, frag = s.split("#", 1)
        m_frag = FRAGMENT_SEL_RE.search(frag)
        if m_frag:
            frag_sel = parse_index_selection(m_frag.group(1))
            if frag_sel:
                picked = tuple(sorted(set(picked or ()) | set(frag_sel)))
            s = base_part

    if re.match(r"^(?:https?://)?(?:www\.|m\.|s\.)?weibo\.c(?:om|n)/", s, re.IGNORECASE) and "?" in s:
        has_scheme = bool(re.match(r"^https?://", s, re.IGNORECASE))
        u = urlparse(s if has_scheme else f"https://{s}")
        qs = parse_qs(u.query, keep_blank_values=True)
        sel_raw = None
        for k in ("pick", "select", "pic_idx"):
            if k in qs and qs[k]:
                sel_raw = qs.pop(k)[0]
        if sel_raw:
            q_sel = parse_index_selection(sel_raw)
            if q_sel:
                picked = tuple(sorted(set(picked or ()) | set(q_sel)))
            clean_query = urlencode(qs, doseq=True)
            rebuilt = urlunparse((u.scheme, u.netloc, u.path, u.params, clean_query, ""))
            s = rebuilt if has_scheme else rebuilt.replace("https://", "", 1)

    return s, picked


def attach_selection_to_url(url: str, selected_indices: Optional[Tuple[int, ...] | List[int]]) -> str:
    clean_url, _ = _split_selection_modifier(url)
    sel_str = format_index_selection(selected_indices)
    return f"{clean_url}#p={sel_str}" if sel_str else clean_url


def _clean_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    s = re.sub(r"<br\s*/?>", "\n", raw_html, flags=re.IGNORECASE)
    s = re.sub(r"</p\s*>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r'<img[^>]*alt=["\']([^"\']+)["\'][^>]*>', r"\1", s, flags=re.IGNORECASE)
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    lines = [ln.rstrip() for ln in s.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines).strip())


def _parse_created_at(raw_dt: str) -> datetime:
    if not raw_dt:
        return datetime.now(CN_TZ)
    for fmt in ("%a %b %d %H:%M:%S %z %Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(raw_dt.strip(), fmt)
            return dt if dt.tzinfo else dt.replace(tzinfo=CN_TZ)
        except ValueError:
            continue
    try:
        dt = parsedate_to_datetime(raw_dt.strip())
        return dt if dt.tzinfo else dt.replace(tzinfo=CN_TZ)
    except Exception:
        return datetime.now(CN_TZ)


def status_json_to_entity(status: Dict[str, Any], include_retweet: bool = False) -> PostEntity:
    mid_raw = str(status.get("mid") or status.get("idstr") or status.get("id") or "")
    bid_raw = str(status.get("mblogid") or status.get("bid") or "")
    mid = bid_to_mid(bid_raw) if (not mid_raw.isdigit() and bid_raw) else mid_raw
    bid = bid_raw if (bid_raw and not bid_raw.isdigit()) else (mid_to_bid(mid) if mid else "post")

    user = status.get("user") or {}
    author = str(user.get("screen_name") or "unknown").strip()
    author_id = str(user.get("idstr") or user.get("id") or "unknown").strip()

    dt = _parse_created_at(str(status.get("created_at") or "")).astimezone(CN_TZ)
    text_full = (
        html.unescape(str(status["text_raw"])).replace("\r\n", "\n").strip()
        if status.get("text_raw")
        else _clean_html(str(status.get("text") or ""))
    )

    tags: List[str] = []
    seen_t = set()
    for t_obj in status.get("topic_struct") or []:
        if isinstance(t_obj, dict) and t_obj.get("topic_title"):
            tc = str(t_obj["topic_title"]).strip("# \t\r\n")
            if tc and tc not in seen_t:
                seen_t.add(tc)
                tags.append(tc)
    for m in HASHTAG_RE.finditer(text_full):
        tc = m.group(1).strip()
        if tc and tc not in seen_t:
            seen_t.add(tc)
            tags.append(tc)

    media_items: List[MediaAsset] = []
    seen_ids = set()

    def _add_pic(val: str, thumb_override: str = "") -> None:
        if not val:
            return
        try:
            asset = build_weibo_image_asset(val)
            if thumb_override:
                asset = replace(asset, thumb_url=thumb_override)
            if asset.asset_id not in seen_ids:
                seen_ids.add(asset.asset_id)
                media_items.append(asset)
        except ValueError:
            pass

    mix = status.get("mix_media_info")
    if isinstance(mix, dict):
        for it in mix.get("items") or []:
            if it.get("type") == "pic":
                d = it.get("data") or {}
                thumb = (d.get("bmiddle") or d.get("thumbnail") or {}).get("url") or ""
                _add_pic((d.get("largest") or {}).get("url") or d.get("pic_id") or "", thumb)

    pic_infos = status.get("pic_infos") or {}
    for pid in status.get("pic_ids") or []:
        info = pic_infos.get(pid) if isinstance(pic_infos, dict) else None
        if isinstance(info, dict):
            thumb = (info.get("bmiddle") or info.get("orj360") or info.get("thumbnail") or {}).get("url") or ""
            _add_pic(
                (info.get("largest") or {}).get("url")
                or (info.get("mw2000") or {}).get("url")
                or (info.get("original") or {}).get("url")
                or str(pid),
                thumb,
            )
        else:
            _add_pic(str(pid))

    for p in status.get("pics") or []:
        if isinstance(p, dict):
            _add_pic(
                (p.get("large") or {}).get("url") or p.get("url") or p.get("pid") or "",
                str(p.get("url") or ""),
            )

    reposted = (
        status_json_to_entity(status["retweeted_status"], include_retweet=False)
        if isinstance(status.get("retweeted_status"), dict)
        else None
    )
    if reposted is not None and (include_retweet or not media_items):
        for r_m in reposted.media_items:
            if r_m.asset_id not in seen_ids:
                seen_ids.add(r_m.asset_id)
                media_items.append(r_m)

    web_url = (
        f"https://weibo.com/{author_id}/{bid}"
        if author_id not in ("unknown", "local")
        else f"https://weibo.com/detail/{mid}"
    )
    return PostEntity(
        platform="weibo",
        post_id=mid or "unknown",
        short_id=bid or "unknown",
        author=author,
        author_id=author_id,
        date=dt.strftime("%Y-%m-%d"),
        datetime_compact=dt.strftime("%Y%m%d_%H%M%S"),
        created_at_str=dt.strftime("%Y-%m-%d %H:%M:%S %z"),
        text_full=text_full,
        web_url=web_url,
        mobile_url=f"https://m.weibo.cn/detail/{mid}",
        tags=tags,
        source=_clean_html(str(status.get("source") or "")),
        region_name=str(status.get("region_name") or "").strip(),
        reposts_count=int(status.get("reposts_count") or 0),
        comments_count=int(status.get("comments_count") or 0),
        likes_count=int(status.get("attitudes_count") or 0),
        media_items=media_items,
        reposted=reposted,
    )


class WeiboProvider(BasePlatformProvider):
    platform_name = "weibo"

    def __init__(self, settings: AppSettings, cache_visitor: bool = True) -> None:
        super().__init__(settings)
        self.timeout = float(settings.network.timeout)
        self.max_retries = 3
        self.cache_visitor = cache_visitor
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": DEFAULT_UA,
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                "Referer": "https://weibo.com/",
            }
        )
        self._visitor_tried = False
        self._load_cookies(settings.network.cookie, settings.network.cookie_file)

    @classmethod
    def can_handle(cls, text: str) -> bool:
        s, _ = _split_selection_modifier(text)
        return bool(
            extract_layerid_from_url(s)
            or POST_URL_RE.match(s)
            or IMAGE_URL_RE.match(s)
            or EMBEDDED_WEIBO_URL_RE.search(text)
            or BARE_PID_RE.match(s)
            or re.fullmatch(r"\d{15,19}", s)
            or re.fullmatch(r"[A-Za-z0-9]{8,12}", s)
        )

    @classmethod
    def parse_single_token(cls, token: str) -> InputTarget:
        clean_s, selected = _split_selection_modifier(token)
        if IMAGE_URL_RE.match(clean_s):
            asset = build_weibo_image_asset(clean_s)
            return InputTarget("weibo", "media", clean_s, author_id_hint=asset.author_id_hint, media=asset)

        layer_hit = extract_layerid_from_url(clean_s)
        if layer_hit is not None:
            lid, uid_hint = layer_hit
            return InputTarget(
                platform="weibo",
                kind="post",
                raw_input=clean_s,
                post_id=lid,
                author_id_hint=uid_hint,
                selected_indices=selected,
            )

        m_post = POST_URL_RE.match(clean_s)
        if m_post:
            sid = m_post.group(1) or m_post.group(3)
            uid_hint = m_post.group(2)
            return InputTarget(
                platform="weibo",
                kind="post",
                raw_input=clean_s,
                post_id=sid,
                author_id_hint=uid_hint,
                selected_indices=selected,
            )

        if BARE_PID_RE.match(clean_s):
            asset = build_weibo_image_asset(clean_s)
            return InputTarget("weibo", "media", clean_s, author_id_hint=asset.author_id_hint, media=asset)

        if re.fullmatch(r"\d{15,19}", clean_s) or re.fullmatch(r"[A-Za-z0-9]{8,12}", clean_s):
            return InputTarget("weibo", "post", clean_s, post_id=clean_s, selected_indices=selected)

        raise ValueError(f"无法识别为有效的微博单帖链接、?layerid= 大图链接或图片直链: {token!r}")

    @classmethod
    def parse_targets(cls, line: str) -> List[InputTarget]:
        line_stripped = line.strip()
        m_line_sel = re.match(r"^(\S+)\s+\[([0-9,\-\s，、]+)\]$", line_stripped)
        if m_line_sel:
            base_tok, rng_tok = m_line_sel.groups()
            t = cls.parse_single_token(f"{base_tok}[{rng_tok}]")
            return [t]

        embedded = EMBEDDED_WEIBO_URL_RE.findall(line)
        if embedded:
            out: List[InputTarget] = []
            for u in embedded:
                u_clean = u.rstrip(".,;:)")
                base_u, _ = _split_selection_modifier(u_clean)
                if extract_layerid_from_url(base_u) or POST_URL_RE.match(base_u) or IMAGE_URL_RE.match(base_u):
                    out.append(cls.parse_single_token(u_clean))
            if out:
                return out
            raise ValueError(
                f"链接不是单条微博详情或 ?layerid= 看大图链接（若为个人主页请在浏览器插件面板勾选具体帖子）: {line!r}"
            )

        return [cls.parse_single_token(p) for p in re.split(r"[;\s]+", line) if p.strip()]

    @property
    def _cache_file(self) -> Path:
        root = Path(os.environ.get("WEIBO_ARCHIVER_CACHE") or (Path.home() / ".cache" / "Weibo_Archiver"))
        return root / "visitor_cookies.json"

    def _load_cookies(self, cookie: str, cookie_file: str) -> None:
        raw = (cookie or os.environ.get("WEIBO_COOKIE") or "").strip()
        if not raw and cookie_file and os.path.isfile(cookie_file):
            txt = Path(cookie_file).read_text(encoding="utf-8", errors="ignore").strip()
            if txt.startswith("# Netscape") or "\t" in txt:
                jar = http.cookiejar.MozillaCookieJar(cookie_file)
                jar.load(ignore_discard=True, ignore_expires=True)
                for c in jar:
                    self.session.cookies.set_cookie(c)
                return
            raw = txt
        if raw:
            for item in raw.split(";"):
                if "=" in item:
                    k, v = item.split("=", 1)
                    if k.strip():
                        self.session.cookies.set(k.strip(), v.strip(), domain=".weibo.com")
                        self.session.cookies.set(k.strip(), v.strip(), domain=".weibo.cn")
            return

        if self.cache_visitor and self._cache_file.is_file():
            try:
                data = json.loads(self._cache_file.read_text(encoding="utf-8"))
                if time.time() - float(data.get("ts", 0)) < 12 * 3600:
                    for k, v in data.get("cookies", {}).items():
                        self.session.cookies.set(k, v, domain=".weibo.com")
            except Exception:
                pass

    def acquire_visitor_cookie(self) -> bool:
        self._visitor_tried = True
        try:
            resp = self.session.post(
                "https://passport.weibo.com/visitor/genvisitor2",
                data={
                    "cb": "visitor_gray_callback",
                    "ver": "20250916",
                    "tid": "",
                    "from": "weibo",
                    "webdriver": "false",
                    "return_url": "https://weibo.com/",
                },
                headers={"Referer": "https://passport.weibo.com/visitor/visitor"},
                timeout=self.timeout,
            )
            m = re.search(r"\((\{.*\})\)", resp.text, re.DOTALL)
            if not m:
                return False
            payload = json.loads(m.group(1)).get("data", {})
            sub, subp, tid = payload.get("sub"), payload.get("subp", ""), payload.get("tid", "")
            if not sub:
                return False
            self.session.cookies.set("SUB", sub, domain=".weibo.com")
            if subp:
                self.session.cookies.set("SUBP", subp, domain=".weibo.com")
            try:
                self.session.get(
                    "https://passport.weibo.com/visitor/visitor",
                    params={
                        "a": "crossdomain",
                        "t": tid,
                        "sp": subp,
                        "s": sub,
                        "from": "weibo",
                        "_rand": random.random(),
                        "url": "https://weibo.com/",
                    },
                    allow_redirects=False,
                    timeout=self.timeout,
                )
            except Exception:
                pass
            if self.cache_visitor:
                try:
                    self._cache_file.parent.mkdir(parents=True, exist_ok=True)
                    self._cache_file.write_text(
                        json.dumps({"ts": time.time(), "cookies": {"SUB": sub, "SUBP": subp}}),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
            return True
        except Exception:
            return False

    def fetch_post_json(self, status_id: str) -> Dict[str, Any]:
        if "SUB" not in self.session.cookies and not self._visitor_tried:
            self.acquire_visitor_cookie()

        headers = {"Referer": f"https://weibo.com/detail/{status_id}", "X-Requested-With": "XMLHttpRequest"}
        last_err = ""
        for attempt in range(2):
            try:
                r = self.session.get(
                    "https://weibo.com/ajax/statuses/show",
                    params={"id": status_id, "isGetLongText": "true", "locale": "zh-CN"},
                    headers=headers,
                    timeout=self.timeout,
                )
                if "passport.weibo.com" in r.url or r.status_code in (400, 403):
                    if attempt == 0 and self.acquire_visitor_cookie():
                        continue
                if r.status_code == 200 and r.text.lstrip().startswith("{"):
                    js = r.json()
                    if js.get("ok") == 1 and (js.get("id") or js.get("mid") or js.get("user")):
                        return self._expand_longtext(js, status_id)
                    last_err = str(js.get("msg") or js)
            except Exception as exc:
                last_err = str(exc)
                if attempt == 0:
                    self.acquire_visitor_cookie()

        mob = self._fetch_mobile(status_id)
        if mob is not None:
            return mob
        raise ProviderError(f"无法读取微博 {status_id!r}（{last_err or '可能需配置登录 Cookie'}）")

    def fetch_post_entity(self, post_id: str) -> PostEntity:
        raw_status = self.fetch_post_json(post_id)
        return status_json_to_entity(raw_status, include_retweet=self.settings.execution.include_retweet)

    def _expand_longtext(self, status: Dict[str, Any], status_id: str) -> Dict[str, Any]:
        if not status.get("isLongText"):
            return status
        if isinstance(status.get("longText"), dict) and status["longText"].get("content"):
            status["text_raw"] = status["longText"]["content"]
            return status
        if "展开" not in str(status.get("text") or "") and len(str(status.get("text_raw") or "")) > 140:
            return status
        bid = status.get("mblogid") or status.get("idstr") or status_id
        try:
            r = self.session.get(
                "https://weibo.com/ajax/statuses/longtext",
                params={"id": bid},
                headers={"Referer": f"https://weibo.com/detail/{bid}", "X-Requested-With": "XMLHttpRequest"},
                timeout=self.timeout,
            )
            if r.status_code == 200:
                lt = (r.json().get("data") or {}).get("longTextContent")
                if lt:
                    status["text_raw"] = lt
        except Exception:
            pass
        return status

    def _fetch_mobile(self, status_id: str) -> Optional[Dict[str, Any]]:
        mh = {
            "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148",
            "Referer": f"https://m.weibo.cn/detail/{status_id}",
            "X-Requested-With": "XMLHttpRequest",
        }
        try:
            r = self.session.get(
                "https://m.weibo.cn/statuses/show", params={"id": status_id}, headers=mh, timeout=self.timeout
            )
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                js = r.json()
                if js.get("ok") == 1 and isinstance(js.get("data"), dict):
                    return js["data"]
        except Exception:
            pass
        try:
            rh = self.session.get(f"https://m.weibo.cn/detail/{status_id}", headers=mh, timeout=self.timeout)
            m = re.search(r"\$render_data\s*=\s*\[(\{.*?\})\]\[0\]", rh.text, re.DOTALL)
            if m:
                st = json.loads(m.group(1)).get("status")
                if isinstance(st, dict):
                    return st
        except Exception:
            pass
        return None

    @staticmethod
    def _valid_magic(head: bytes) -> bool:
        return len(head) >= 12 and (
            head.startswith(b"\xff\xd8\xff")
            or head.startswith(b"\x89PNG\r\n\x1a\n")
            or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")
            or head.startswith((b"GIF87a", b"GIF89a"))
        )

    @staticmethod
    def _candidate_cdn_urls(url: str) -> List[str]:
        urls = [url]
        m = re.match(r"^https?://(wx[1-4])\.sinaimg\.cn/(.*)$", url, re.IGNORECASE)
        if m:
            cur, tail = m.group(1).lower(), m.group(2)
            urls.extend(f"https://{h}.sinaimg.cn/{tail}" for h in ("wx1", "wx2", "wx3", "wx4") if h != cur)
        return urls

    def fetch_image_bytes(self, url: str) -> Tuple[bytes, str]:
        urls = self._candidate_cdn_urls(url)
        last_err: Optional[Exception] = None
        for idx in range(min(self.max_retries, len(urls))):
            u = urls[idx]
            try:
                r = self.session.get(u, headers={"Referer": "https://weibo.com/"}, timeout=self.timeout)
                if r.status_code != 200:
                    raise ProviderError(f"HTTP {r.status_code}")
                data = r.content
                if not self._valid_magic(data[:16]):
                    raise ProviderError("非有效图像响应")
                ct = r.headers.get("Content-Type") or "image/jpeg"
                return data, ct
            except Exception as exc:
                last_err = exc
        raise ProviderError(f"缩略图加载失败 {url}: {last_err}")

    def download_file(self, url: str, dest_path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
        if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 256:
            with open(dest_path, "rb") as fh:
                if self._valid_magic(fh.read(16)):
                    return dest_path

        urls = self._candidate_cdn_urls(url)
        tmp = f"{dest_path}.part"
        last_err: Optional[Exception] = None
        for idx in range(self.max_retries):
            u = urls[min(idx, len(urls) - 1)]
            try:
                with self.session.get(
                    u, headers={"Referer": "https://weibo.com/"}, stream=True, timeout=self.timeout
                ) as r:
                    if r.status_code != 200:
                        raise ProviderError(f"HTTP {r.status_code} ({u})")
                    ct = r.headers.get("Content-Type", "").lower()
                    if "text/html" in ct or "xml" in ct:
                        raise ProviderError(f"返回错误页 ({ct})")
                    checked = False
                    with open(tmp, "wb") as fh:
                        for chunk in r.iter_content(65536):
                            if not chunk:
                                continue
                            if not checked:
                                if not self._valid_magic(chunk[:16]):
                                    raise ProviderError("非有效图像二进制流")
                                checked = True
                            fh.write(chunk)
                if not os.path.isfile(tmp) or os.path.getsize(tmp) < 128:
                    raise ProviderError("下载字节数为空")
                os.replace(tmp, dest_path)
                return dest_path
            except Exception as exc:
                last_err = exc
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                if idx + 1 < self.max_retries:
                    time.sleep(0.35 * (idx + 1))
        raise ProviderError(f"媒体下载失败 {url}: {last_err}")
