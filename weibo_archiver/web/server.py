# -*- coding: utf-8 -*-
"""
weibo_archiver/web/server.py
本地多线程 Web 服务端（支持浏览器扩展推送、?layerid= 大图链接、可视化选图预览 /api/inspect、
防盗链缩略图代理 /api/thumb、可选 AI 模型环境检测/自动拉取/本地文件选择与后台任务执行）。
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
from ..ai_backends import (
    DownloadProgress,
    default_engine_manager,
    default_model_registry,
    download_model_weights,
    install_onnx_runtime,
    probe_runtime_environment,
    resolve_model_status,
    resolve_models_dir,
)
from ..config import AppSettings, ConfigManager, ModelInpaintRules
from ..models import InputTarget, parse_index_selection
from ..naming import simulate_rule_preview
from ..providers import (
    BasePlatformProvider,
    WeiboProvider,
    attach_selection_to_url,
    default_provider_registry,
    extract_targets_from_text,
)
from ..workflow import BatchJobResult, TaskRunner

HTML_FILE = Path(__file__).resolve().parent / "index.html"
MAX_STAGING_QUEUE = 200
SAFE_SINAIMG_RE = re.compile(
    r"^https?://[a-z0-9]+\.sinaimg\.cn/[a-z0-9_]+/[A-Za-z0-9_]+\.[a-zA-Z0-9]{3,4}$",
    re.IGNORECASE,
)


def _resolve_existing_initial_dir(initial_dir: str) -> str:
    """将相对或尚未创建的初始目录解析为最近一层真实存在的绝对目录，供原生对话框定位。"""
    cand = os.path.abspath(initial_dir.strip()) if initial_dir and initial_dir.strip() else os.getcwd()
    while cand and not os.path.isdir(cand):
        parent = os.path.dirname(cand)
        if parent == cand:
            break
        cand = parent
    return os.path.normpath(cand) if cand and os.path.isdir(cand) else os.path.normpath(os.getcwd())


# 独立子进程执行的原生系统对话框脚本：
# 1) Windows 下优先开启 Per-Monitor V2 高 DPI 感知 + ComCtl32 v6 现代视觉样式上下文，彻底消除 96-DPI 位图拉伸模糊与旧版图标；
# 2) 直接通过 ctypes 调用 Windows Vista/10/11 原生 COM IFileOpenDialog（目录模式使用 FOS_PICKFOLDERS），呈现带地址栏、快速访问与新版图标的现代资源管理器；
# 3) 用户点击取消时正常退出（绝不二次弹出旧版回退框），仅当极端精简系统缺少 COM 组件时才回退高 DPI 感知的 tkinter/系统对话框。
_NATIVE_DIALOG_SUBPROCESS_SCRIPT = r"""
import os
import sys

mode = sys.argv[1] if len(sys.argv) > 1 else "folder"
init_dir = sys.argv[2] if len(sys.argv) > 2 else ""

def _enable_win32_hidpi_and_visual_styles():
    import ctypes
    from ctypes import wintypes
    # 1. 开启 Per-Monitor V2 高分屏物理像素渲染（消除 125%/150%/200% 缩放下的模糊发虚）
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_ssize_t(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

    # 2. 激活 shell32.dll 内置的 Common-Controls v6 清单上下文（修复未嵌 manifest 的 python.exe 出现复古图标与旧按钮）
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        class ACTCTXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.ULONG),
                ("dwFlags", wintypes.DWORD),
                ("lpSource", wintypes.LPCWSTR),
                ("wProcessorArchitecture", wintypes.USHORT),
                ("wLangId", wintypes.WORD),
                ("lpAssemblyDirectory", wintypes.LPCWSTR),
                ("lpResourceName", ctypes.c_void_p),
                ("lpApplicationName", wintypes.LPCWSTR),
                ("hModule", wintypes.HMODULE),
            ]
        sys_dir = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
        ctx = ACTCTXW()
        ctx.cbSize = ctypes.sizeof(ACTCTXW)
        ctx.dwFlags = 0x008 | 0x004  # ACTCTX_FLAG_RESOURCE_NAME_VALID | ACTCTX_FLAG_ASSEMBLY_DIRECTORY_VALID
        ctx.lpSource = os.path.join(sys_dir, "shell32.dll")
        ctx.lpAssemblyDirectory = sys_dir
        ctx.lpResourceName = ctypes.c_void_p(124)
        kernel32.CreateActCtxW.argtypes = [ctypes.POINTER(ACTCTXW)]
        kernel32.CreateActCtxW.restype = ctypes.c_void_p
        kernel32.ActivateActCtx.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        kernel32.ActivateActCtx.restype = wintypes.BOOL
        h_ctx = kernel32.CreateActCtxW(ctypes.byref(ctx))
        invalid_handle = ctypes.c_void_p(-1).value
        if h_ctx and h_ctx != invalid_handle:
            cookie = ctypes.c_size_t(0)
            kernel32.ActivateActCtx(h_ctx, ctypes.byref(cookie))
            return kernel32, h_ctx, cookie
    except Exception:
        pass
    return None, None, None

def _win32_modern_file_open_dialog(pick_folder: bool, initial_dir: str):
    import ctypes
    import uuid
    from ctypes import wintypes

    _, _, _ = _enable_win32_hidpi_and_visual_styles()

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class COMDLG_FILTERSPEC(ctypes.Structure):
        _fields_ = [
            ("pszName", wintypes.LPCWSTR),
            ("pszSpec", wintypes.LPCWSTR),
        ]

    def make_guid(s: str) -> GUID:
        return GUID.from_buffer_copy(uuid.UUID(s).bytes_le)

    CLSID_FileOpenDialog = make_guid("{DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7}")
    IID_IFileOpenDialog  = make_guid("{d57c7288-d4ad-4768-be02-9d969532d960}")
    IID_IShellItem       = make_guid("{43826d1e-e718-42ee-bc55-a1e261c37bfe}")

    ole32 = ctypes.WinDLL("ole32")
    shell32 = ctypes.WinDLL("shell32")
    user32 = ctypes.WinDLL("user32")

    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoUninitialize.argtypes = []
    ole32.CoUninitialize.restype = None
    ole32.CoCreateInstance.argtypes = [
        ctypes.POINTER(GUID), ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p),
    ]
    ole32.CoCreateInstance.restype = ctypes.c_long
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole32.CoTaskMemFree.restype = None

    shell32.SHCreateItemFromParsingName.argtypes = [
        wintypes.LPCWSTR, ctypes.c_void_p, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p),
    ]
    shell32.SHCreateItemFromParsingName.restype = ctypes.c_long

    hr_init = ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED
    com_initialized = hr_init in (0, 1)        # S_OK or S_FALSE

    p_dlg = ctypes.c_void_p()
    hwnd_owner = 0
    try:
        # CLSCTX_INPROC_SERVER = 0x1
        hr = ole32.CoCreateInstance(
            ctypes.byref(CLSID_FileOpenDialog), None, 0x1,
            ctypes.byref(IID_IFileOpenDialog), ctypes.byref(p_dlg),
        )
        if hr < 0 or not p_dlg.value:
            return False, ""

        vtbl = ctypes.cast(p_dlg, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]

        fn_release        = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])
        fn_show           = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.HWND)(vtbl[3])
        fn_set_file_types = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(COMDLG_FILTERSPEC))(vtbl[4])
        fn_set_type_idx   = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT)(vtbl[5])
        fn_set_options    = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.DWORD)(vtbl[9])
        fn_get_options    = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD))(vtbl[10])
        fn_set_folder     = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(vtbl[12])
        fn_set_title      = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.LPCWSTR)(vtbl[17])
        fn_get_result     = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(vtbl[20])

        opts = wintypes.DWORD(0)
        fn_get_options(p_dlg, ctypes.byref(opts))
        # FOS_NOCHANGEDIR(0x8) | FOS_FORCEFILESYSTEM(0x40) | FOS_PATHMUSTEXIST(0x800)
        base_flags = opts.value | 0x8 | 0x40 | 0x800
        if pick_folder:
            fn_set_options(p_dlg, base_flags | 0x20)  # FOS_PICKFOLDERS
            fn_set_title(p_dlg, "选择目录")
        else:
            fn_set_options(p_dlg, base_flags | 0x1000)  # FOS_FILEMUSTEXIST
            fn_set_title(p_dlg, "选择本地修复模型权重文件 (.pt / .onnx)")
            specs = (COMDLG_FILTERSPEC * 2)(
                COMDLG_FILTERSPEC("AI 模型权重 (*.pt;*.pth;*.jit;*.onnx)", "*.pt;*.pth;*.jit;*.onnx"),
                COMDLG_FILTERSPEC("所有文件 (*.*)", "*.*"),
            )
            fn_set_file_types(p_dlg, 2, specs)
            fn_set_type_idx(p_dlg, 1)

        if initial_dir and os.path.isdir(initial_dir):
            p_folder = ctypes.c_void_p()
            hr_dir = shell32.SHCreateItemFromParsingName(
                os.path.normpath(initial_dir), None, ctypes.byref(IID_IShellItem), ctypes.byref(p_folder)
            )
            if hr_dir >= 0 and p_folder.value:
                fn_set_folder(p_dlg, p_folder)
                f_vtbl = ctypes.cast(p_folder, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
                ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(f_vtbl[2])(p_folder)

        # 在当前浏览器活动窗口中心创建轻量置顶宿主句柄，确保现代资源管理器在多屏下居中弹出并置于最前
        try:
            user32.GetForegroundWindow.argtypes = []
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
            user32.GetWindowRect.restype = wintypes.BOOL
            user32.CreateWindowExW.argtypes = [
                wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, ctypes.c_void_p,
            ]
            user32.CreateWindowExW.restype = wintypes.HWND
            user32.DestroyWindow.argtypes = [wintypes.HWND]
            user32.DestroyWindow.restype = wintypes.BOOL
            user32.SetForegroundWindow.argtypes = [wintypes.HWND]
            user32.SetForegroundWindow.restype = wintypes.BOOL
            cx, cy = 480, 320
            fg_hwnd = user32.GetForegroundWindow()
            rc = wintypes.RECT()
            if fg_hwnd and user32.GetWindowRect(fg_hwnd, ctypes.byref(rc)):
                cx = int((rc.left + rc.right) // 2)
                cy = int((rc.top + rc.bottom) // 2)
            # WS_EX_TOPMOST(0x8) | WS_EX_TOOLWINDOW(0x80), WS_POPUP(0x80000000)
            hwnd_owner = user32.CreateWindowExW(0x88, "Static", "", 0x80000000, cx, cy, 0, 0, None, None, None, None) or 0
            if hwnd_owner:
                user32.SetForegroundWindow(hwnd_owner)
        except Exception:
            hwnd_owner = 0

        hr_show = fn_show(p_dlg, hwnd_owner)
        if hr_show < 0:
            # 用户取消选择 (ERROR_CANCELLED) 或关闭窗口：已由现代对话框处理完毕，直接返回空字符串
            return True, ""

        p_item = ctypes.c_void_p()
        hr_res = fn_get_result(p_dlg, ctypes.byref(p_item))
        if hr_res >= 0 and p_item.value:
            i_vtbl = ctypes.cast(p_item, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
            fn_item_release = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(i_vtbl[2])
            fn_get_disp     = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)
            )(i_vtbl[5])
            psz_path = ctypes.c_void_p()
            try:
                # SIGDN_FILESYSPATH = 0x80058000
                if fn_get_disp(p_item, 0x80058000, ctypes.byref(psz_path)) >= 0 and psz_path.value:
                    chosen_str = ctypes.wstring_at(psz_path.value)
                    ole32.CoTaskMemFree(psz_path)
                    return True, chosen_str
            finally:
                fn_item_release(p_item)
        return True, ""
    finally:
        if hwnd_owner:
            try:
                user32.DestroyWindow(hwnd_owner)
            except Exception:
                pass
        if p_dlg.value:
            vtbl_f = ctypes.cast(p_dlg, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
            ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl_f[2])(p_dlg)
        if com_initialized:
            ole32.CoUninitialize()

chosen = ""
handled = False
if sys.platform == "win32":
    try:
        handled, chosen = _win32_modern_file_open_dialog(mode == "folder", init_dir)
    except Exception:
        handled = False

if not handled:
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    if mode == "folder":
        chosen = filedialog.askdirectory(initialdir=init_dir or None, title="选择目录") or ""
    else:
        chosen = filedialog.askopenfilename(
            initialdir=init_dir or None,
            title="选择本地修复模型权重文件 (.pt / .onnx)",
            filetypes=[("AI 模型权重", "*.pt *.pth *.jit *.onnx"), ("所有文件", "*.*")],
        ) or ""

sys.stdout.buffer.write((chosen or "").encode("utf-8"))
"""


def _run_native_dialog_subprocess(mode: str, initial_dir: str = "") -> Optional[str]:
    resolved_init = _resolve_existing_initial_dir(initial_dir)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _NATIVE_DIALOG_SUBPROCESS_SCRIPT, mode, resolved_init],
            capture_output=True,
            env=env,
            creationflags=creationflags,
            timeout=180,
        )
        out = proc.stdout.decode("utf-8", errors="replace").strip()
        if proc.returncode == 0 and out:
            return os.path.abspath(out)
    except Exception:
        pass
    return None


def _open_native_folder_dialog(initial_dir: str = "") -> Optional[str]:
    return _run_native_dialog_subprocess("folder", initial_dir)


def _open_native_file_dialog(initial_dir: str = "") -> Optional[str]:
    return _run_native_dialog_subprocess("file", initial_dir)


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
        self.download_progress = DownloadProgress()
        self.runtime_probe_cache = probe_runtime_environment()
        self.lock = threading.Lock()

    def refresh_runtime_probe(self) -> Any:
        probe = probe_runtime_environment(use_subprocess_for_ort=True)
        with self.lock:
            self.runtime_probe_cache = probe
        return probe

    def build_model_status_payload(
        self,
        override_rules: Optional[Dict[str, Any]] = None,
        refresh_probe: bool = False,
    ) -> Dict[str, Any]:
        probe = self.refresh_runtime_probe() if refresh_probe else self.runtime_probe_cache
        base_rules = self.cfg_manager.load().model_inpaint
        if isinstance(override_rules, dict):
            merged_d = {**base_rules.__dict__}
            for k, v in override_rules.items():
                if k in ModelInpaintRules.__dataclass_fields__ and v is not None:
                    merged_d[k] = v
            rules = ModelInpaintRules(**merged_d)
        else:
            rules = base_rules

        st = resolve_model_status(rules, probe=probe)
        with self.lock:
            dl_dict = self.download_progress.to_dict()
        return {
            "ok": True,
            "status": st,
            "specs": [sp.to_dict() for sp in default_model_registry.list_specs()],
            "download": dl_dict,
        }

    def start_model_download(self, model_id: str, model_dir: str, proxy: str = "") -> Dict[str, Any]:
        with self.lock:
            if self.download_progress.active:
                return {"ok": True, "started": False, "download": self.download_progress.to_dict()}
            spec = default_model_registry.get_spec(model_id)
            if spec.requires_auth or not spec.download_urls:
                res = download_model_weights(model_id, model_dir_str=model_dir, proxy=proxy, progress=self.download_progress)
                return {"ok": True, "started": False, "download": res.to_dict()}

            self.download_progress = DownloadProgress(
                active=True,
                status="downloading",
                model_id=spec.model_id,
                filename=spec.filename,
                target_path=str((resolve_models_dir(model_dir) / spec.filename).resolve()),
                manual_urls=list(spec.download_urls),
                project_url=spec.project_url,
                message=f"正在准备下载 {spec.filename} ...",
            )
            prog_ref = self.download_progress

        def _dl_worker() -> None:
            download_model_weights(model_id, model_dir_str=model_dir, proxy=proxy, progress=prog_ref)

        threading.Thread(target=_dl_worker, daemon=True).start()
        return {"ok": True, "started": True, "download": prog_ref.to_dict()}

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
                    dl_dict = state.download_progress.to_dict()
                self._send_json({"ok": True, "queue": q_copy, "latest_job": latest_job, "model_download": dl_dict})
                return

            if path == "/api/model/status":
                qs = parse_qs(parsed_u.query)
                refresh = str((qs.get("refresh") or ["0"])[0]) == "1"
                self._send_json(state.build_model_status_payload(refresh_probe=refresh))
                return

            if path == "/api/config":
                settings = state.cfg_manager.load()
                with state.lock:
                    q_copy = list(state.staging_queue)
                model_payload = state.build_model_status_payload(settings.model_inpaint.__dict__)
                self._send_json(
                    {
                        "ok": True,
                        "config_file": str(state.cfg_manager.config_path),
                        "settings": settings.to_dict(),
                        "preview": simulate_rule_preview(settings),
                        "queue": q_copy,
                        "model_info": model_payload,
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

            if path == "/api/model/status":
                rules_in = body.get("model_inpaint") if isinstance(body.get("model_inpaint"), dict) else None
                refresh = bool(body.get("refresh", False))
                self._send_json(state.build_model_status_payload(override_rules=rules_in, refresh_probe=refresh))
                return

            if path == "/api/model/download":
                cfg = state.cfg_manager.load()
                model_id = str(body.get("model_id") or cfg.model_inpaint.model_id).strip()
                model_dir = str(body.get("model_dir") or cfg.model_inpaint.model_dir or "./models").strip()
                proxy = str(body.get("proxy") if body.get("proxy") is not None else cfg.network.proxy).strip()
                res = state.start_model_download(model_id=model_id, model_dir=model_dir, proxy=proxy)
                self._send_json(res)
                return

            if path == "/api/model/install-runtime":
                variant = str(body.get("variant") or "auto").strip()
                proxy = str(body.get("proxy") or state.cfg_manager.load().network.proxy or "").strip()
                ans = install_onnx_runtime(variant=variant, proxy=proxy)
                state.refresh_runtime_probe()
                default_engine_manager.clear_cache()
                self._send_json(ans)
                return

            if path == "/api/pick-file":
                init_dir = str(body.get("initial_dir") or resolve_models_dir("./models"))
                chosen = _open_native_file_dialog(init_dir)
                if chosen:
                    self._send_json({"ok": True, "path": chosen})
                else:
                    self._send_json({"ok": False, "cancelled": True})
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
                        "model_status": resolve_model_status(
                            settings.model_inpaint, probe=state.runtime_probe_cache
                        ),
                    }
                )
                return

            if path == "/api/config/save":
                settings = AppSettings.from_dict(body.get("settings") or {})
                saved_path = state.cfg_manager.save(settings)
                default_engine_manager.clear_cache()
                self._send_json(
                    {
                        "ok": True,
                        "config_file": str(saved_path),
                        "settings": settings.to_dict(),
                        "preview": simulate_rule_preview(settings),
                        "model_info": state.build_model_status_payload(settings.model_inpaint.__dict__),
                    }
                )
                return

            if path == "/api/config/reset":
                fresh = state.cfg_manager.reset_to_factory()
                default_engine_manager.clear_cache()
                self._send_json(
                    {
                        "ok": True,
                        "config_file": str(state.cfg_manager.config_path),
                        "settings": fresh.to_dict(),
                        "preview": simulate_rule_preview(fresh),
                        "model_info": state.build_model_status_payload(fresh.model_inpaint.__dict__),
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
                resolved = str(resolve_models_dir(folder)) if folder == "./models" else folder
                self._send_json({"ok": _reveal_folder_in_os(resolved), "path": os.path.abspath(resolved)})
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