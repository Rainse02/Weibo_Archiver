# -*- coding: utf-8 -*-
"""
weibo_archiver/web/server.py
本地多线程 Web 服务端（支持浏览器扩展推送、?layerid= 大图链接、可视化选图预览 /api/inspect、防盗链缩略图代理 /api/thumb 与后台任务执行）。
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, quote, urlparse

from .. import __version__
from ..config import AppSettings, ConfigManager
from ..models import InputTarget, format_index_selection, parse_index_selection
from ..naming import simulate_rule_preview
from ..providers import BasePlatformProvider, WeiboProvider, attach_selection_to_url, default_provider_registry, extract_targets_from_text
from ..workflow import BatchJobResult, TaskRunner

HTML_FILE = Path(__file__).resolve().parent / "index.html"
MAX_STAGING_QUEUE = 200
SAFE_SINAIMG_RE = re.compile(r"^https?://[a-z0-9]+\.sinaimg\.cn/[a-z0-9_]+/[A-Za-z0-9_]+\.[a-zA-Z0-9]{3,4}$", re.IGNORECASE)


def _open_native_folder_dialog(initial_dir: str = "") -> Optional[str]:
    code = (
        "import sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "try:\n"
        "    root.attributes('-topmost', True)\n"
        "except Exception:\n"
        "    pass\n"
        "chosen = filedialog.askdirectory(initialdir=sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None, title='选择目录')\n"
        "print(chosen or '', end='')\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", code, initial_dir], capture_output=True, text=True, timeout=120)
        if proc.returncode == 0 and proc.stdout.strip():
            return os.path.abspath(proc.stdout.strip())
    except Exception:
        pass
    return None


def _reveal_folder_in_os(folder_path: str) -> bool:
    target = os.path.abspath(folder_path)
    os.makedirs(target, exist_ok=True)
    sys_name = platform.system().lower()
    try:
        if "windows" in sys_name:
            os.startfile(target)  # type: ignore[attr-defined]
        elif "darwin" in sys_name:
            subprocess.Popen(["open", target])
        else:
            subprocess.Popen(["xdg-open", target])
        return True
    except Exception:
        return False


def _target_unique_key(t: InputTarget) -> str:
    if t.kind == "post":
        return f"{t.platform}:post:{t.post_id}"
    if t.kind == "media" and t.media:
        return f"{t.platform}:media:{t.media.asset_id}"
    return f"local:{os.path.abspath(t.raw_input)}"


class _AppState:
    def __init__(
        self,
        cfg_manager: ConfigManager,
        provider_factory: Optional[Callable[[str, AppSettings], BasePlatformProvider]] = None,
    ) -> None:
        self.cfg_manager = cfg_manager
        self.provider_factory = provider_factory
        self.jobs: Dict[str, BatchJobResult] = {}
        self.staging_queue: List[Dict[str, Any]] = []
        self.runtime_cookie: str = ""
        self.lock = threading.Lock()

    def make_provider(self, platform_name: str, settings: Optional[AppSettings] = None) -> BasePlatformProvider:
        eff = settings or self.cfg_manager.load()
        if self.runtime_cookie and not eff.network.cookie:
            eff.network.cookie = self.runtime_cookie
        if self.provider_factory is not None:
            return self.provider_factory(platform_name, eff)
        return default_provider_registry.create(platform_name, eff)

    def enqueue_items(self, raw_items: List[Dict[str, Any]]) -> List[InputTarget]:
        added_targets: List[InputTarget] = []
        with self.lock:
            key_to_entry = {it["key"]: it for it in self.staging_queue}
            for item in raw_items:
                url = str(item.get("url") or "").strip()
                if not url:
                    continue
                item_sel = parse_index_selection(item.get("selected_indices"))
                for parsed in extract_targets_from_text(url):
                    eff_sel = item_sel if item_sel is not None else parsed.selected_indices
                    if eff_sel is not None and parsed.selected_indices != eff_sel:
                        parsed = replace(parsed, selected_indices=eff_sel)

                    k = _target_unique_key(parsed)
                    if k not in key_to_entry:
                        entry = {
                            "key": k,
                            "url": parsed.raw_input,
                            "title": str(item.get("title") or "").strip()[:80],
                            "author": str(item.get("author") or "").strip()[:32],
                            "img_count": int(item.get("img_count") or 0),
                            "selected_indices": list(eff_sel) if eff_sel else None,
                            "added_at": round(time.time(), 1),
                        }
                        key_to_entry[k] = entry
                        self.staging_queue.append(entry)
                        added_targets.append(parsed)
                    else:
                        # 已在队列中时：允许更新或合并所选图片序号（传 None 代表升级为整帖全部）
                        existing = key_to_entry[k]
                        prev_sel = existing.get("selected_indices")
                        if eff_sel is None or prev_sel is None:
                            existing["selected_indices"] = None if eff_sel is None else list(eff_sel)
                        else:
                            existing["selected_indices"] = sorted(set(prev_sel) | set(eff_sel))
                        if item.get("img_count"):
                            existing["img_count"] = max(int(existing.get("img_count") or 0), int(item["img_count"]))

            if len(self.staging_queue) > MAX_STAGING_QUEUE:
                self.staging_queue = self.staging_queue[-MAX_STAGING_QUEUE:]
        return added_targets

    def start_background_job(
        self,
        parsed_targets: List[InputTarget],
        settings: AppSettings,
        custom_dir: Optional[str] = None,
    ) -> BatchJobResult:
        if self.runtime_cookie and not settings.network.cookie:
            settings.network.cookie = self.runtime_cookie
        with self.lock:
            job_id = f"job_{int(time.time() * 1000) & 0xFFFFFF:06x}_{len(self.jobs) + 1}"
            job = BatchJobResult(job_id=job_id)
            self.jobs[job_id] = job

        def _worker() -> None:
            explicit_prov = self.provider_factory("weibo", settings) if self.provider_factory else None
            runner = TaskRunner(settings=settings, provider=explicit_prov, custom_album_dir=custom_dir)
            runner.run_targets(parsed_targets, job=job)

        threading.Thread(target=_worker, daemon=True).start()
        return job


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    config_path: Optional[str] = None,
    provider_factory: Optional[Callable[[str, AppSettings], BasePlatformProvider]] = None,
) -> ThreadingHTTPServer:
    state = _AppState(ConfigManager(config_path), provider_factory=provider_factory)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _write_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Private-Network", "true")

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._write_cors_headers()
            self.end_headers()

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._write_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def do_GET(self) -> None:
            parsed_u = urlparse(self.path)
            path = parsed_u.path

            if path in ("/", "/index.html"):
                html_bytes = HTML_FILE.read_bytes()
                self.send_response(HTTPStatus.OK)
                self._write_cors_headers()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/thumb":
                qs = parse_qs(parsed_u.query)
                img_url = str((qs.get("url") or [""])[0]).strip()
                if not SAFE_SINAIMG_RE.match(img_url):
                    self._send_json({"ok": False, "error": "仅允许代理 sinaimg.cn 缩略图"}, status=400)
                    return
                try:
                    prov = state.make_provider("weibo")
                    if isinstance(prov, WeiboProvider):
                        data, ct = prov.fetch_image_bytes(img_url)
                    else:
                        self._send_json({"ok": False, "error": "当前适配器不支持缩略图流"}, status=400)
                        return
                    self.send_response(HTTPStatus.OK)
                    self._write_cors_headers()
                    self.send_header("Content-Type", ct)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.end_headers()
                    self.wfile.write(data)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=502)
                return

            if path == "/api/ping":
                with state.lock:
                    q_len = len(state.staging_queue)
                    running = sum(1 for j in state.jobs.values() if j.status == "running")
                self._send_json({"ok": True, "version": __version__, "queue_count": q_len, "running_jobs": running})
                return

            if path == "/api/queue":
                with state.lock:
                    q_copy = list(state.staging_queue)
                    latest_job = list(state.jobs.values())[-1].to_dict() if state.jobs else None
                self._send_json({"ok": True, "queue": q_copy, "latest_job": latest_job})
                return

            if path == "/api/config":
                settings = state.cfg_manager.load()
                with state.lock:
                    q_copy = list(state.staging_queue)
                self._send_json(
                    {
                        "ok": True,
                        "config_file": str(state.cfg_manager.config_path),
                        "settings": settings.to_dict(),
                        "preview": simulate_rule_preview(settings),
                        "queue": q_copy,
                    }
                )
                return

            if path.startswith("/api/jobs/"):
                job_id = path.rsplit("/", 1)[-1]
                with state.lock:
                    job = state.jobs.get(job_id)
                if job is None:
                    self._send_json({"ok": False, "error": "任务不存在"}, status=404)
                else:
                    self._send_json({"ok": True, "job": job.to_dict()})
                return

            self._send_json({"ok": False, "error": "Not Found"}, status=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json({"ok": False, "error": f"JSON 解析失败: {exc}"}, status=400)
                return

            if path == "/api/inspect":
                raw_url = str(body.get("url") or "").strip()
                if not raw_url:
                    self._send_json({"ok": False, "error": "请先输入或选择一条微博链接"}, status=400)
                    return
                try:
                    targets = extract_targets_from_text(raw_url)
                    if not targets:
                        raise ValueError("未识别到有效链接")
                    tgt = targets[0]
                    if tgt.kind == "post" and tgt.post_id:
                        prov = state.make_provider(tgt.platform)
                        entity = prov.fetch_post_entity(tgt.post_id)
                        images = [
                            {
                                "index": idx,
                                "asset_id": m.asset_id,
                                "ext": m.ext,
                                "width": m.width_hint,
                                "height": m.height_hint,
                                "thumb_url": f"/api/thumb?url={quote(m.thumb_url or m.reference_url or m.primary_url, safe='')}",
                            }
                            for idx, m in enumerate(entity.media_items, start=1)
                        ]
                        self._send_json(
                            {
                                "ok": True,
                                "kind": "post",
                                "url": tgt.raw_input,
                                "web_url": entity.web_url,
                                "post_id": entity.post_id,
                                "author": entity.author,
                                "author_id": entity.author_id,
                                "date": entity.date,
                                "title": entity.text_full[:100].replace("\n", " "),
                                "total_images": len(images),
                                "selected_indices": list(tgt.selected_indices) if tgt.selected_indices else None,
                                "images": images,
                            }
                        )
                        return
                    elif tgt.kind == "media" and tgt.media:
                        m = tgt.media
                        self._send_json(
                            {
                                "ok": True,
                                "kind": "media",
                                "url": tgt.raw_input,
                                "author": "",
                                "author_id": m.author_id_hint or "",
                                "date": "",
                                "title": f"单张图片直链 ({m.asset_id})",
                                "total_images": 1,
                                "selected_indices": [1],
                                "images": [
                                    {
                                        "index": 1,
                                        "asset_id": m.asset_id,
                                        "ext": m.ext,
                                        "width": m.width_hint,
                                        "height": m.height_hint,
                                        "thumb_url": f"/api/thumb?url={quote(m.thumb_url or m.primary_url, safe='')}",
                                    }
                                ],
                            }
                        )
                        return
                    else:
                        self._send_json({"ok": False, "error": "本地目录无需远程预览"}, status=400)
                        return
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return

            if path == "/api/queue":
                ext_cookie = str(body.get("cookie") or "").strip()
                if ext_cookie:
                    state.runtime_cookie = ext_cookie
                raw_items = body.get("items") or []
                if isinstance(raw_items, list) and raw_items:
                    norm_items = [it if isinstance(it, dict) else {"url": str(it)} for it in raw_items]
                elif body.get("url"):
                    norm_items = [
                        {
                            "url": str(body["url"]),
                            "title": str(body.get("title") or ""),
                            "selected_indices": body.get("selected_indices"),
                        }
                    ]
                else:
                    self._send_json({"ok": False, "error": "未提供有效链接"}, status=400)
                    return

                try:
                    auto_start = bool(body.get("auto_start", False))
                    if auto_start:
                        targets = []
                        seen_k: Dict[str, int] = {}
                        for it in norm_items:
                            it_sel = parse_index_selection(it.get("selected_indices"))
                            for p in extract_targets_from_text(str(it.get("url") or "")):
                                eff_sel = it_sel if it_sel is not None else p.selected_indices
                                if eff_sel is not None:
                                    p = replace(p, selected_indices=eff_sel)
                                uk = _target_unique_key(p)
                                if uk not in seen_k:
                                    seen_k[uk] = len(targets)
                                    targets.append(p)
                                else:
                                    prev = targets[seen_k[uk]]
                                    merged = (
                                        None
                                        if (prev.selected_indices is None or p.selected_indices is None)
                                        else tuple(sorted(set(prev.selected_indices) | set(p.selected_indices)))
                                    )
                                    targets[seen_k[uk]] = replace(prev, selected_indices=merged)
                        if not targets:
                            self._send_json({"ok": False, "error": "无有效单帖或图片链接"}, status=400)
                            return
                        settings = state.cfg_manager.load()
                        job = state.start_background_job(targets, settings)
                        self._send_json({"ok": True, "mode": "started", "job_id": job.job_id, "count": len(targets)})
                        return
                    else:
                        added = state.enqueue_items(norm_items)
                        with state.lock:
                            q_len = len(state.staging_queue)
                        self._send_json({"ok": True, "mode": "queued", "added": len(added), "queue_count": q_len})
                        return
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return

            if path == "/api/queue/update":
                key = str(body.get("key") or "").strip()
                sel = parse_index_selection(body.get("selected_indices"))
                with state.lock:
                    for it in state.staging_queue:
                        if it["key"] == key:
                            it["selected_indices"] = list(sel) if sel else None
                            if body.get("img_count"):
                                it["img_count"] = int(body["img_count"])
                            break
                    q_copy = list(state.staging_queue)
                self._send_json({"ok": True, "queue": q_copy})
                return

            if path == "/api/queue/remove":
                with state.lock:
                    if body.get("clear"):
                        state.staging_queue.clear()
                    elif body.get("key"):
                        state.staging_queue = [it for it in state.staging_queue if it["key"] != body["key"]]
                    q_copy = list(state.staging_queue)
                self._send_json({"ok": True, "queue": q_copy})
                return

            if path == "/api/preview":
                settings = AppSettings.from_dict(body.get("settings") or {})
                custom_dir = body.get("custom_album_dir") or None
                raw_links = str(body.get("links_text") or "")
                select_spec = str(body.get("select_images") or "").strip()
                parsed_count = 0
                parse_err = ""
                if raw_links.strip():
                    try:
                        parsed_count = len(extract_targets_from_text(raw_links, select_spec=select_spec or None))
                    except Exception as exc:
                        parse_err = str(exc)
                elif select_spec:
                    try:
                        parse_index_selection(select_spec)
                    except Exception as exc:
                        parse_err = str(exc)
                self._send_json(
                    {
                        "ok": True,
                        "preview": simulate_rule_preview(settings, custom_album_dir=custom_dir),
                        "parsed_count": parsed_count,
                        "parse_error": parse_err,
                    }
                )
                return

            if path == "/api/config/save":
                settings = AppSettings.from_dict(body.get("settings") or {})
                saved_path = state.cfg_manager.save(settings)
                self._send_json(
                    {
                        "ok": True,
                        "config_file": str(saved_path),
                        "settings": settings.to_dict(),
                        "preview": simulate_rule_preview(settings),
                    }
                )
                return

            if path == "/api/config/reset":
                fresh = state.cfg_manager.reset_to_factory()
                self._send_json(
                    {
                        "ok": True,
                        "config_file": str(state.cfg_manager.config_path),
                        "settings": fresh.to_dict(),
                        "preview": simulate_rule_preview(fresh),
                    }
                )
                return

            if path == "/api/pick-folder":
                chosen = _open_native_folder_dialog(str(body.get("initial_dir") or ""))
                if chosen:
                    self._send_json({"ok": True, "path": chosen})
                else:
                    self._send_json({"ok": False, "cancelled": True})
                return

            if path == "/api/open-folder":
                folder = str(body.get("path") or "")
                if not folder:
                    self._send_json({"ok": False, "error": "路径为空"}, status=400)
                    return
                self._send_json({"ok": _reveal_folder_in_os(folder), "path": os.path.abspath(folder)})
                return

            if path == "/api/jobs":
                links_text = str(body.get("links_text") or "").strip()
                select_spec = str(body.get("select_images") or "").strip()
                consume_queue = bool(body.get("consume_queue", True))

                combined_chunks: List[str] = []
                if consume_queue:
                    with state.lock:
                        for it in state.staging_queue:
                            combined_chunks.append(attach_selection_to_url(it["url"], it.get("selected_indices")))

                try:
                    manual_sel = parse_index_selection(select_spec) if select_spec else None
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return

                try:
                    queued_targets = (
                        extract_targets_from_text("\n".join(combined_chunks)) if combined_chunks else []
                    )
                    manual_targets = (
                        extract_targets_from_text(links_text, select_spec=manual_sel) if links_text else []
                    )
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return

                # 合并队列目标与手动粘贴目标
                merged_targets: List[InputTarget] = []
                seen_map: Dict[str, int] = {}
                for t in [*queued_targets, *manual_targets]:
                    uk = _target_unique_key(t)
                    if uk not in seen_map:
                        seen_map[uk] = len(merged_targets)
                        merged_targets.append(t)
                    else:
                        prev = merged_targets[seen_map[uk]]
                        merged_sel = (
                            None
                            if (prev.selected_indices is None or t.selected_indices is None)
                            else tuple(sorted(set(prev.selected_indices) | set(t.selected_indices)))
                        )
                        merged_targets[seen_map[uk]] = replace(prev, selected_indices=merged_sel)

                if not merged_targets:
                    self._send_json({"ok": False, "error": "队列与输入框均为空"}, status=400)
                    return

                if consume_queue:
                    with state.lock:
                        state.staging_queue.clear()

                run_settings = AppSettings.from_dict(body.get("settings") or state.cfg_manager.load().to_dict())
                custom_dir = str(body.get("custom_album_dir") or "").strip() or None
                job = state.start_background_job(merged_targets, run_settings, custom_dir=custom_dir)
                self._send_json({"ok": True, "job_id": job.job_id, "target_count": len(merged_targets)})
                return

            self._send_json({"ok": False, "error": "Unknown API endpoint"}, status=404)

    return ThreadingHTTPServer((host, port), Handler)


def launch_web_ui(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    config_path: Optional[str] = None,
) -> None:
    server = create_http_server(host=host, port=port, config_path=config_path)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print("============================================================")
    print(f" Weibo_Archiver 控制台已启动: {url}")
    print(f" 浏览器扩展接口监听地址    : http://127.0.0.1:{actual_port}")
    print(" 按 Ctrl+C 退出服务")
    print("============================================================")
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务...")
    finally:
        server.server_close()
