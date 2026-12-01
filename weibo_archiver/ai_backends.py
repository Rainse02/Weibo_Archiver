# -*- coding: utf-8 -*-
"""
weibo_archiver/ai_backends.py
可选 AI 局部修复模型管理中心：
1. 零强依赖环境探测：优先复用本地已有 PyTorch (torch) 环境，无需强制安装 onnxruntime；
   若无 PyTorch，再检测 onnxruntime；若均缺失，提供环境配置提示或可选一键补齐轻量 runtime。
2. 本地模型自动检索：按 [用户指定路径 -> 项目 models/ 目录 -> 本地框架缓存] 自动发现权重。
3. 模型自动拉取与受限直链回退：支持免授权公开模型流式下载与校验；若需代理/授权或网络受限，自动回退并给出直链与放置路径。
4. 插件化模型兼容接口：内置 LaMa (PyTorch JIT / ONNX / INT8) 与 MI-GAN 规格，提供 BaseInpaintModelAdapter
   抽象基类、ModelRegistry 注册表及通用自定义 .pt / .onnx / 外部 Python 适配器扩展能力。
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import platform
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from .config import ModelInpaintRules, PROJECT_ROOT


# ============================================================================
# 1. 模型规格定义与可扩展模型适配器接口
# ============================================================================


@dataclass
class ModelSpec:
    model_id: str
    display_name: str
    runtime: str                            # "pytorch" | "onnx" | "any"
    filename: str
    alt_filenames: Tuple[str, ...] = ()
    size_mb: float = 0.0
    download_urls: Tuple[str, ...] = ()
    project_url: str = ""
    requires_auth: bool = False
    network_note: str = ""
    md5: str = ""
    sha256: str = ""
    input_size: int = 0                     # 0 = 动态尺寸 (按 pad_mod 对齐); >0 = 固定方形输入 (如 512)
    pad_mod: int = 8
    input_range: str = "0_1"                # "0_1" | "minus1_1" | "0_255"
    mask_invert: bool = False               # False: 1=待修复孔洞; True: 0=待修复孔洞
    color_order: str = "RGB"                # "RGB" | "BGR"
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseInpaintModelAdapter(ABC):
    """
    通用局部图像修复模型兼容接口。
    若需替换其他自定义架构（如自定义 PyTorch nn.Module 权重、MAT、CoordFill、扩散小模型等），
    只需继承此类实现 load() 与 forward_tile()，并通过 default_model_registry.register_adapter()
    或在配置中设置 custom_adapter="my_module:MyAdapterClass" 即可无缝接入双图频带融合流水线。
    """

    def __init__(self, spec: ModelSpec, model_path: Path, device: str = "auto") -> None:
        self.spec = spec
        self.model_path = Path(model_path)
        self.requested_device = device
        self.active_device: str = "cpu"

    @property
    def engine_tag(self) -> str:
        return f"{self.spec.runtime}:{self.active_device}"

    @abstractmethod
    def load(self) -> None:
        """加载模型权重到目标计算设备。"""

    @abstractmethod
    def forward_tile(self, bgr_tile_u8: np.ndarray, mask_tile_u8: np.ndarray) -> np.ndarray:
        """
        对单个已对齐尺寸的局部图像块执行修复推理。
        参数:
            bgr_tile_u8: uint8 [H, W, 3] BGR 局部图像（待修复区域已由双图低频预填充）
            mask_tile_u8: uint8 [H, W] 二值掩膜，>0 表示需要模型生成高频细节的笔画区域
        返回:
            float32 [H, W, 3] BGR 修复结果，数值范围 [0.0, 255.0]
        """


def _prepare_input_tensors(
    bgr_u8: np.ndarray,
    mask_u8: np.ndarray,
    color_order: str,
    input_range: str,
    mask_invert: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    img = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB) if color_order.upper() == "RGB" else bgr_u8.copy()
    img_f = img.astype(np.float32)
    if input_range == "0_1":
        img_f = img_f / 255.0
    elif input_range == "minus1_1":
        img_f = (img_f / 127.5) - 1.0
    img_chw = np.transpose(img_f, (2, 0, 1))[None, ...]  # [1, 3, H, W]

    hole = (mask_u8 > 16).astype(np.float32)
    if mask_invert:
        m_val = 1.0 - hole
        if input_range == "0_255":
            m_val = m_val * 255.0
    else:
        m_val = hole
        if input_range == "0_255":
            m_val = m_val * 255.0
    mask_chw = m_val[None, None, :, :]  # [1, 1, H, W]
    return np.ascontiguousarray(img_chw), np.ascontiguousarray(mask_chw)


def _postprocess_output_tensor(
    out_arr: np.ndarray,
    color_order: str,
    input_range: str,
) -> np.ndarray:
    arr = np.asarray(out_arr, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))

    # 自动识别模型输出是 [0, 1]、[-1, 1] 还是 [0, 255]（例如 Carve/LaMa-ONNX 输出已乘 255，而 TorchScript big-lama.pt 输出 0~1）
    mn, mx = float(np.min(arr)), float(np.max(arr))
    if input_range == "minus1_1" and mn < -0.05 and mx <= 1.5:
        arr = (arr + 1.0) * 127.5
    elif mx <= 2.0 and mn >= -0.25:
        arr = arr * 255.0

    arr = np.clip(arr, 0.0, 255.0)
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    if color_order.upper() == "RGB":
        arr = arr[:, :, ::-1].copy()
    return arr


class TorchScriptInpaintAdapter(BaseInpaintModelAdapter):
    """基于本地已有 PyTorch 环境的 TorchScript (.pt / .jit) 推理适配器（零 onnxruntime 依赖）。"""

    def __init__(self, spec: ModelSpec, model_path: Path, device: str = "auto") -> None:
        super().__init__(spec, model_path, device)
        self._model: Any = None
        self._torch: Any = None

    def _resolve_torch_device(self, torch_mod: Any) -> str:
        req = (self.requested_device or "auto").lower()
        if req in ("cuda", "auto"):
            if torch_mod.cuda.is_available():
                return "cuda"
            if req == "cuda":
                return "cpu"
        if req in ("mps", "auto"):
            mps_backend = getattr(torch_mod.backends, "mps", None)
            if mps_backend is not None and mps_backend.is_available():
                return "mps"
        return "cpu"

    def load(self) -> None:
        import torch  # type: ignore

        self._torch = torch
        self.active_device = self._resolve_torch_device(torch)
        model = torch.jit.load(str(self.model_path), map_location="cpu")
        model.eval()
        self._model = model.to(self.active_device)

    def forward_tile(self, bgr_tile_u8: np.ndarray, mask_tile_u8: np.ndarray) -> np.ndarray:
        assert self._model is not None and self._torch is not None
        torch = self._torch
        img_chw, mask_chw = _prepare_input_tensors(
            bgr_tile_u8,
            mask_tile_u8,
            color_order=self.spec.color_order,
            input_range=self.spec.input_range,
            mask_invert=self.spec.mask_invert,
        )
        infer_ctx = getattr(torch, "inference_mode", torch.no_grad)
        with infer_ctx():
            t_img = torch.from_numpy(img_chw).to(self.active_device)
            t_msk = torch.from_numpy(mask_chw).to(self.active_device)
            try:
                pred = self._model(t_img, t_msk)
            except TypeError:
                # 兼容部分将 [image, mask] 拼接为 4 通道单张量输入的自定义 TorchScript 模型
                pred = self._model(torch.cat([t_img, t_msk], dim=1))
            if isinstance(pred, (tuple, list)):
                pred = pred[0]
            elif isinstance(pred, dict):
                pred = next(iter(pred.values()))
            out_np = pred.detach().cpu().numpy()
        return _postprocess_output_tensor(out_np, self.spec.color_order, self.spec.input_range)


class OnnxInpaintAdapter(BaseInpaintModelAdapter):
    """基于轻量级 ONNX Runtime 的通用推理适配器（支持 CUDA / DirectML / CoreML / CPU）。"""

    def __init__(self, spec: ModelSpec, model_path: Path, device: str = "auto") -> None:
        super().__init__(spec, model_path, device)
        self._session: Any = None
        self._in_meta: List[Any] = []

    def _select_providers(self, ort_mod: Any) -> Tuple[List[str], str]:
        avail = list(ort_mod.get_available_providers())
        req = (self.requested_device or "auto").lower()
        chosen: List[str] = []
        label = "cpu"

        if req in ("cuda", "auto") and "CUDAExecutionProvider" in avail:
            chosen.append("CUDAExecutionProvider")
            label = "cuda"
        elif req in ("dml", "auto") and "DmlExecutionProvider" in avail:
            chosen.append("DmlExecutionProvider")
            label = "dml"
        elif req in ("mps", "auto") and "CoreMLExecutionProvider" in avail:
            chosen.append("CoreMLExecutionProvider")
            label = "coreml"

        if "CPUExecutionProvider" in avail:
            chosen.append("CPUExecutionProvider")
        elif not chosen and avail:
            chosen.append(avail[0])
        return chosen, label

    def load(self) -> None:
        import onnxruntime as ort  # type: ignore

        # ONNX Runtime 1.21+ 支持 preload_dlls()：自动从本机 PyTorch lib 或 nvidia-* pip 包预加载 CUDA/cuDNN DLL，免配系统 PATH
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            # 兼容 INT4/INT8 权重量化版 LaMa-ONNX 常量折叠
            sess_opts.add_session_config_entry("session.disable_quant_qdq", "1")
        except Exception:
            pass

        providers, dev_label = self._select_providers(ort)
        try:
            self._session = ort.InferenceSession(str(self.model_path), sess_options=sess_opts, providers=providers)
            active_provs = self._session.get_providers()
            if active_provs and active_provs[0] == "CPUExecutionProvider":
                dev_label = "cpu"
            self.active_device = dev_label
        except Exception:
            # 若 GPU/NPU Provider 加载个别算子失败，安全降级至 CPU Provider
            self._session = ort.InferenceSession(
                str(self.model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
            self.active_device = "cpu"

        self._in_meta = list(self._session.get_inputs())
        # 自动探测固定分辨率约束（如 [1, 3, 512, 512]）
        if self.spec.input_size <= 0 and self._in_meta:
            shp = self._in_meta[0].shape
            if isinstance(shp, (list, tuple)) and len(shp) == 4:
                h_dim, w_dim = shp[2], shp[3]
                if isinstance(h_dim, int) and isinstance(w_dim, int) and h_dim == w_dim and h_dim > 0:
                    self.spec = ModelSpec(**{**self.spec.to_dict(), "input_size": int(h_dim)})

    def forward_tile(self, bgr_tile_u8: np.ndarray, mask_tile_u8: np.ndarray) -> np.ndarray:
        assert self._session is not None
        # 兼容 MI-GAN ONNX Pipeline 直接接收 uint8 [H,W,3] 或 [1,3,H,W] 的情形
        if len(self._in_meta) >= 2 and "uint8" in str(self._in_meta[0].type):
            rgb = cv2.cvtColor(bgr_tile_u8, cv2.COLOR_BGR2RGB) if self.spec.color_order == "RGB" else bgr_tile_u8
            hole = mask_tile_u8 > 16
            m_u8 = np.where(hole, 0, 255).astype(np.uint8) if self.spec.mask_invert else np.where(hole, 255, 0).astype(np.uint8)
            s0 = self._in_meta[0].shape
            s1 = self._in_meta[1].shape
            in0 = np.transpose(rgb, (2, 0, 1))[None, ...] if len(s0) == 4 else rgb
            in1 = m_u8[None, None, ...] if len(s1) == 4 else (m_u8[:, :, None] if len(s1) == 3 else m_u8)
            feeds = {self._in_meta[0].name: in0, self._in_meta[1].name: in1}
            outs = self._session.run(None, feeds)
            return _postprocess_output_tensor(outs[0], self.spec.color_order, "0_255")

        img_chw, mask_chw = _prepare_input_tensors(
            bgr_tile_u8,
            mask_tile_u8,
            color_order=self.spec.color_order,
            input_range=self.spec.input_range,
            mask_invert=self.spec.mask_invert,
        )
        if len(self._in_meta) == 1:
            feeds = {self._in_meta[0].name: np.concatenate([img_chw, mask_chw], axis=1)}
        else:
            # 根据输入名智能匹配 image 与 mask 槽位
            n0 = self._in_meta[0].name.lower()
            if "mask" in n0:
                feeds = {self._in_meta[0].name: mask_chw, self._in_meta[1].name: img_chw}
            else:
                feeds = {self._in_meta[0].name: img_chw, self._in_meta[1].name: mask_chw}

        outs = self._session.run(None, feeds)
        return _postprocess_output_tensor(outs[0], self.spec.color_order, self.spec.input_range)


def _load_external_adapter_class(adapter_spec: str) -> type[BaseInpaintModelAdapter]:
    """动态加载外部自定义适配器，支持 'pkg.mod:ClassName' 或 './models/adapters/my_model.py:ClassName'。"""
    if ":" not in adapter_spec:
        raise ValueError(f"自定义适配器格式应为 '模块或文件路径:类名'，当前为: {adapter_spec}")
    mod_part, cls_name = [x.strip() for x in adapter_spec.rsplit(":", 1)]
    py_file = Path(mod_part)
    if not py_file.is_absolute():
        cand = PROJECT_ROOT / py_file
        if cand.is_file():
            py_file = cand
    if py_file.is_file():
        spec_obj = importlib.util.spec_from_file_location(f"wb_custom_adapter_{py_file.stem}", str(py_file))
        if spec_obj is None or spec_obj.loader is None:
            raise RuntimeError(f"无法加载自定义适配器脚本: {py_file}")
        module = importlib.util.module_from_spec(spec_obj)
        spec_obj.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_part)
    cls_obj = getattr(module, cls_name, None)
    if cls_obj is None or not issubclass(cls_obj, BaseInpaintModelAdapter):
        raise TypeError(f"{cls_name} 必须继承自 BaseInpaintModelAdapter")
    return cls_obj


class ModelRegistry:
    """内置与自定义修复模型注册中心。"""

    def __init__(self) -> None:
        self._specs: Dict[str, ModelSpec] = {}
        self._custom_factories: Dict[str, type[BaseInpaintModelAdapter]] = {}

    def register_spec(
        self,
        spec: ModelSpec,
        adapter_cls: Optional[type[BaseInpaintModelAdapter]] = None,
    ) -> None:
        self._specs[spec.model_id] = spec
        if adapter_cls is not None:
            self._custom_factories[spec.model_id] = adapter_cls

    def get_spec(self, model_id: str) -> ModelSpec:
        return self._specs.get(model_id) or self._specs["lama_pytorch"]

    def list_specs(self) -> List[ModelSpec]:
        return list(self._specs.values())

    def create_adapter(
        self,
        spec: ModelSpec,
        model_path: Path,
        rules: ModelInpaintRules,
        effective_runtime: str,
    ) -> BaseInpaintModelAdapter:
        if rules.custom_adapter.strip():
            cls_ext = _load_external_adapter_class(rules.custom_adapter.strip())
            return cls_ext(spec, model_path, device=rules.device)
        if spec.model_id in self._custom_factories:
            return self._custom_factories[spec.model_id](spec, model_path, device=rules.device)
        if effective_runtime == "pytorch":
            return TorchScriptInpaintAdapter(spec, model_path, device=rules.device)
        if effective_runtime == "onnx":
            return OnnxInpaintAdapter(spec, model_path, device=rules.device)
        raise RuntimeError(f"不支持的模型运行时类型: {effective_runtime}")


default_model_registry = ModelRegistry()

default_model_registry.register_spec(
    ModelSpec(
        model_id="lama_pytorch",
        display_name="Big-LaMa (PyTorch .pt · 推荐已有 PyTorch 环境)",
        runtime="pytorch",
        filename="big-lama.pt",
        alt_filenames=("lama.pt", "big_lama.pt"),
        size_mb=196.0,
        download_urls=(
            "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
        ),
        project_url="https://github.com/advimman/lama",
        requires_auth=False,
        network_note="托管于 GitHub Releases，免登录授权；若国内直连较慢可填写本地代理或直接浏览器下载后放入 models/ 目录。",
        md5="e3aa4aaa15225a33ec84f9f4bc47e500",
        input_size=0,
        pad_mod=8,
        input_range="0_1",
        mask_invert=False,
        color_order="RGB",
        description="基于快速傅里叶卷积 (FFC) 的 TorchScript 原生动态尺寸模型，直接复用本地 PyTorch/CUDA 环境，无需安装 onnxruntime，对针织竖肋纹、网格与复杂建筑条纹续接效果最佳。",
    )
)

default_model_registry.register_spec(
    ModelSpec(
        model_id="lama_onnx",
        display_name="LaMa-ONNX (OpenCV Zoo 93MB · 免 PyTorch 轻量版)",
        runtime="onnx",
        filename="inpainting_lama_2025jan.onnx",
        alt_filenames=("lama_fp32.onnx", "lama.onnx"),
        size_mb=92.6,
        download_urls=(
            "https://huggingface.co/opencv/inpainting_lama/resolve/main/inpainting_lama_2025jan.onnx",
            "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        ),
        project_url="https://huggingface.co/opencv/inpainting_lama",
        requires_auth=False,
        network_note="托管于 HuggingFace 公开仓库（Apache-2.0 免授权）；若网络无法直连 HuggingFace，请配置代理或手动通过链接下载至 models/ 目录。",
        sha256="7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2",
        input_size=512,
        pad_mod=8,
        input_range="0_1",
        mask_invert=False,
        color_order="RGB",
        description="OpenCV Zoo 官方导出的轻量级 ONNX 版 LaMa，在 1:1 原生分辨率 512×512 局部窗口上运行，适合未安装 PyTorch 的环境。",
    )
)

default_model_registry.register_spec(
    ModelSpec(
        model_id="lama_onnx_int8",
        display_name="LaMa-ONNX INT8 (61.5MB · CPU 超轻量量化版)",
        runtime="onnx",
        filename="lama_int8.onnx",
        alt_filenames=("lama_fp16.onnx",),
        size_mb=61.5,
        download_urls=(
            "https://huggingface.co/g-ronimo/lama/resolve/main/lama_int8.onnx",
        ),
        project_url="https://huggingface.co/g-ronimo/lama",
        requires_auth=False,
        network_note="托管于 HuggingFace 公开仓库；如遇网络受限可直接复制链接下载至 models/lama_int8.onnx。",
        input_size=512,
        pad_mod=8,
        input_range="0_1",
        mask_invert=False,
        color_order="RGB",
        description="权重量化压缩版 LaMa-ONNX，体积仅约 61.5MB，适合无独显纯 CPU 笔记本环境。",
    )
)

default_model_registry.register_spec(
    ModelSpec(
        model_id="migan_onnx",
        display_name="MI-GAN 512 (移动端超高速架构 · 需手动下载)",
        runtime="onnx",
        filename="migan_512_places2.onnx",
        alt_filenames=("migan_pipeline_v2.onnx", "migan.onnx"),
        size_mb=35.0,
        download_urls=(),
        project_url="https://github.com/picsart-ai-research/mi-gan",
        requires_auth=True,
        network_note="官方预训练权重托管于 Google Drive 并受仓库权重许可约束，不支持静默直链抓取，请访问官方仓库下载或导出后放入 models/ 目录。",
        input_size=512,
        pad_mod=8,
        input_range="0_1",
        mask_invert=True,
        color_order="RGB",
        description="ICCV 2023 移动端轻量级修复模型（注意掩膜极性为 1=保留已知区、0=待修复区，已内置自动适配）。",
    )
)

default_model_registry.register_spec(
    ModelSpec(
        model_id="custom",
        display_name="自定义替换模型接口 (Custom .pt / .onnx / Python Adapter)",
        runtime="any",
        filename="custom_inpaint.pt",
        alt_filenames=("custom_inpaint.onnx",),
        size_mb=0.0,
        download_urls=(),
        project_url="",
        requires_auth=True,
        network_note="自定义模型模式：请在下方选择本地已有的 .pt (TorchScript) 或 .onnx 模型路径，并按模型规范设置输入参数。",
        input_size=0,
        pad_mod=8,
        input_range="0_1",
        mask_invert=False,
        color_order="RGB",
        description="面向任意第三方去水印或图像修复模型的通用兼容槽位，支持自定义分辨率、数值归一化区间、掩膜极性及外部 Python 适配器类。",
    )
)


# ============================================================================
# 2. 环境与 Runtime 检测 + 明确区分 GPU / CPU 的可选 Runtime 补齐工具
# ============================================================================

ONNX_RUNTIME_VARIANTS: Dict[str, Dict[str, str]] = {
    "cuda_bundled": {
        "package": "onnxruntime-gpu[cuda,cudnn]",
        "title": "NVIDIA CUDA 独立加速版 (自带 CUDA12 + cuDNN9 库)",
        "fit": "推荐：有 NVIDIA 显卡，但当前环境未装 PyTorch 也未配系统 CUDA 环境变量",
        "provider": "CUDAExecutionProvider",
    },
    "cuda": {
        "package": "onnxruntime-gpu",
        "title": "NVIDIA CUDA 标准版 (复用系统 CUDA 12 或 PyTorch 库)",
        "fit": "适合本机已安装 CUDA 12.x + cuDNN 9 或同环境已有 PyTorch 的 NVIDIA 显卡用户",
        "provider": "CUDAExecutionProvider",
    },
    "directml": {
        "package": "onnxruntime-directml",
        "title": "Windows DirectML 通用显卡版 (AMD / Intel / 核显)",
        "fit": "适合 Windows 下 AMD Radeon、Intel Arc 独显或核显（注意：与其它 onnxruntime 包互斥）",
        "provider": "DmlExecutionProvider",
    },
    "cpu": {
        "package": "onnxruntime",
        "title": "纯 CPU 基础版 (无 GPU 加速)",
        "fit": "体积最小、兼容性最高，但无显卡硬件加速，仅建议无独显设备使用",
        "provider": "CPUExecutionProvider",
    },
}


@dataclass
class RuntimeProbeResult:
    python_executable: str
    torch_available: bool = False
    torch_version: str = ""
    torch_cuda: bool = False
    torch_mps: bool = False
    torch_device_name: str = ""
    ort_available: bool = False
    ort_version: str = ""
    ort_packages_installed: List[str] = field(default_factory=list)
    ort_providers: List[str] = field(default_factory=list)
    ort_gpu_active: bool = False
    ort_conflict_detected: bool = False
    has_nvidia_gpu_hint: bool = False
    recommended_backend: str = "none"       # "pytorch" | "onnx" | "none"
    recommended_device: str = "cpu"
    recommended_ort_variant: str = "cuda_bundled"
    status_level: str = "missing_runtime"   # "ready" | "ort_cpu_only" | "missing_runtime"
    summary: str = ""
    guidance_message: str = ""
    install_commands: Dict[str, str] = field(default_factory=dict)
    ort_variants: Dict[str, Dict[str, str]] = field(default_factory=lambda: dict(ONNX_RUNTIME_VARIANTS))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _detect_nvidia_smi() -> bool:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        return proc.returncode == 0 and "GPU" in proc.stdout
    except Exception:
        return False


def _probe_ort_in_subprocess() -> Dict[str, Any]:
    """
    在独立子进程中探测 onnxruntime 的已安装发行包名与实际可用 ExecutionProviders。
    解决在运行中的 Web 进程内通过 pip 重装 onnxruntime-gpu / directml 后，
    主进程旧 C++ 扩展缓存导致仍只看到 CPUExecutionProvider 的问题。
    """
    probe_script = (
        "import json, importlib.metadata as md\n"
        "pkgs = []\n"
        "for name in ('onnxruntime', 'onnxruntime-gpu', 'onnxruntime-directml', 'onnxruntime-silicon'):\n"
        "    try:\n"
        "        pkgs.append(f'{name}=={md.version(name)}')\n"
        "    except Exception:\n"
        "        pass\n"
        "out = {'avail': False, 'ver': '', 'providers': [], 'pkgs': pkgs}\n"
        "try:\n"
        "    import onnxruntime as ort\n"
        "    if hasattr(ort, 'preload_dlls'):\n"
        "        try: ort.preload_dlls()\n"
        "        except Exception: pass\n"
        "    out['avail'] = True\n"
        "    out['ver'] = str(getattr(ort, '__version__', ''))\n"
        "    out['providers'] = list(ort.get_available_providers())\n"
        "except Exception:\n"
        "    pass\n"
        "print(json.dumps(out))\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", probe_script], capture_output=True, text=True, timeout=10)
        if proc.returncode == 0 and proc.stdout.strip():
            import json
            return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return {"avail": False, "ver": "", "providers": [], "pkgs": []}


def probe_runtime_environment(use_subprocess_for_ort: bool = False) -> RuntimeProbeResult:
    """检测当前 Python 环境中的 PyTorch (优先) 与 ONNX Runtime (区分真实 GPU Provider 与纯 CPU 包)。"""
    res = RuntimeProbeResult(python_executable=sys.executable)
    is_win = "windows" in platform.system().lower()
    res.has_nvidia_gpu_hint = _detect_nvidia_smi()

    # 1. 优先检测本地已有 PyTorch 环境
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore

            res.torch_available = True
            res.torch_version = str(getattr(torch, "__version__", "installed"))
            res.torch_cuda = bool(torch.cuda.is_available())
            if res.torch_cuda:
                res.has_nvidia_gpu_hint = True
            mps_b = getattr(torch.backends, "mps", None)
            res.torch_mps = bool(mps_b is not None and mps_b.is_available())
            if res.torch_cuda:
                try:
                    res.torch_device_name = str(torch.cuda.get_device_name(0))
                except Exception:
                    res.torch_device_name = "CUDA GPU"
            elif res.torch_mps:
                res.torch_device_name = "Apple Metal (MPS)"
            else:
                res.torch_device_name = "CPU"
        except Exception:
            res.torch_available = False

    # 2. 检测 ONNX Runtime 及其真实硬件加速 Provider 与包冲突情况
    if use_subprocess_for_ort:
        ort_info = _probe_ort_in_subprocess()
        res.ort_available = bool(ort_info.get("avail"))
        res.ort_version = str(ort_info.get("ver") or "")
        res.ort_providers = list(ort_info.get("providers") or [])
        res.ort_packages_installed = list(ort_info.get("pkgs") or [])
    else:
        import importlib.metadata as md
        for dist_name in ("onnxruntime", "onnxruntime-gpu", "onnxruntime-directml", "onnxruntime-silicon"):
            try:
                res.ort_packages_installed.append(f"{dist_name}=={md.version(dist_name)}")
            except Exception:
                pass
        if importlib.util.find_spec("onnxruntime") is not None:
            try:
                import onnxruntime as ort  # type: ignore

                if hasattr(ort, "preload_dlls"):
                    try:
                        ort.preload_dlls()
                    except Exception:
                        pass
                res.ort_available = True
                res.ort_version = str(getattr(ort, "__version__", "installed"))
                res.ort_providers = list(ort.get_available_providers())
            except Exception:
                res.ort_available = False

    res.ort_conflict_detected = len(res.ort_packages_installed) > 1
    gpu_provs = {"CUDAExecutionProvider", "TensorrtExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"}
    res.ort_gpu_active = any(p in gpu_provs for p in res.ort_providers)

    if res.has_nvidia_gpu_hint:
        res.recommended_ort_variant = "cuda" if res.torch_cuda else "cuda_bundled"
    elif is_win:
        res.recommended_ort_variant = "directml"
    else:
        res.recommended_ort_variant = "cpu"

    uninstall_prefix = f'"{sys.executable}" -m pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml'
    res.install_commands = {
        "cuda_bundled": f'{uninstall_prefix} && "{sys.executable}" -m pip install "onnxruntime-gpu[cuda,cudnn]"',
        "cuda": f'{uninstall_prefix} && "{sys.executable}" -m pip install onnxruntime-gpu',
        "directml": f'{uninstall_prefix} && "{sys.executable}" -m pip install onnxruntime-directml',
        "cpu": f'{uninstall_prefix} && "{sys.executable}" -m pip install onnxruntime',
    }

    if res.torch_available:
        res.status_level = "ready"
        res.recommended_backend = "pytorch"
        res.recommended_device = "cuda" if res.torch_cuda else ("mps" if res.torch_mps else "cpu")
        accel = f"CUDA ({res.torch_device_name})" if res.torch_cuda else (res.torch_device_name or "CPU")
        res.summary = f"PyTorch {res.torch_version} · {accel}"
        res.guidance_message = (
            f"已检测到本地 PyTorch ({res.torch_version}, {accel})，可直接加载 .pt 模型进行 GPU 推理，无需安装 ONNX Runtime。"
        )
    elif res.ort_available:
        if "CUDAExecutionProvider" in res.ort_providers:
            res.recommended_device = "cuda"
        elif "DmlExecutionProvider" in res.ort_providers:
            res.recommended_device = "dml"
        elif "CoreMLExecutionProvider" in res.ort_providers:
            res.recommended_device = "mps"
        else:
            res.recommended_device = "cpu"

        res.recommended_backend = "onnx"
        pkgs_str = ", ".join(res.ort_packages_installed) or f"onnxruntime=={res.ort_version}"
        if res.ort_gpu_active:
            res.status_level = "ready"
            res.summary = f"ONNX Runtime {res.ort_version} · GPU 加速已就绪 ({res.recommended_device.upper()})"
            res.guidance_message = f"当前已安装 [{pkgs_str}]，硬件加速 Provider 已激活：{', '.join(res.ort_providers)}。"
        else:
            res.status_level = "ort_cpu_only"
            res.summary = f"ONNX Runtime {res.ort_version} · 仅 CPU (未激活 GPU 加速)"
            conflict_tip = (
                f"检测到多个互斥包共存 ({pkgs_str}) 导致 GPU Provider 被覆盖！"
                if res.ort_conflict_detected
                else f"当前包 [{pkgs_str}] 仅激活了 CPUExecutionProvider（若为 NVIDIA 显卡建议改选 CUDA 加速版；若安装了 DirectML 仍仅显示 CPU，通常是存在旧版 onnxruntime 残留或 Python 版本暂无对应 DML 轮子）。"
            )
            res.guidance_message = conflict_tip
    else:
        res.status_level = "missing_runtime"
        res.recommended_backend = "none"
        res.summary = "未检测到 PyTorch 或 ONNX Runtime"
        res.guidance_message = (
            f"当前解释器 ({sys.executable}) 未检测到 PyTorch，也未安装 ONNX Runtime。"
            f"若本机已有 PyTorch 环境，直接用该环境启动即可；或从右侧选择对应显卡规格安装 ONNX Runtime。"
        )

    return res


def install_onnx_runtime(variant: str = "cuda_bundled", proxy: str = "") -> Dict[str, Any]:
    """
    按用户明确选择的硬件规格安装 ONNX Runtime：
    关键机制：onnxruntime / onnxruntime-gpu / onnxruntime-directml 三个包共用同一目录且互相覆盖冲突，
    因此在安装目标版本前，必须先执行 pip uninstall 彻底清理旧包残留！
    variant 取值:
      - "cuda_bundled" : onnxruntime-gpu[cuda,cudnn] (NVIDIA 显卡，自带 CUDA12 + cuDNN9 动态库，免配系统 CUDA)
      - "cuda"         : onnxruntime-gpu             (NVIDIA 显卡，复用已有系统 CUDA 12 或 PyTorch CUDA 库)
      - "directml"     : onnxruntime-directml        (Windows AMD / Intel 显卡 DirectX 12 加速)
      - "cpu"          : onnxruntime                 (纯 CPU 基础版)
      - "auto"         : 自动检测有 NVIDIA GPU 则用 cuda_bundled，否则 Windows 用 directml，其余用 cpu
    """
    v = (variant or "auto").strip().lower()
    if v == "auto":
        if _detect_nvidia_smi():
            v = "cuda_bundled"
        elif "windows" in platform.system().lower():
            v = "directml"
        else:
            v = "cpu"
    if v not in ONNX_RUNTIME_VARIANTS:
        v = "cuda_bundled"

    pkg_spec = ONNX_RUNTIME_VARIANTS[v]["package"]
    expected_prov = ONNX_RUNTIME_VARIANTS[v]["provider"]

    # 第一步：强制清理全部同命名空间互斥旧包，防止 CPU 版残留覆盖 GPU Provider
    uninst_cmd = [
        sys.executable,
        "-m",
        "pip",
        "uninstall",
        "-y",
        "onnxruntime",
        "onnxruntime-gpu",
        "onnxruntime-directml",
    ]
    inst_cmd = [sys.executable, "-m", "pip", "install", "--upgrade", pkg_spec]
    if proxy.strip():
        inst_cmd.extend(["--proxy", proxy.strip()])

    full_cmd_display = f"{' '.join(uninst_cmd)} && {' '.join(inst_cmd)}"

    try:
        subprocess.run(uninst_cmd, capture_output=True, text=True, timeout=120)
        proc = subprocess.run(inst_cmd, capture_output=True, text=True, timeout=600)
        ok = proc.returncode == 0
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-14:])
        probe = probe_runtime_environment(use_subprocess_for_ort=True)

        if ok:
            if expected_prov != "CPUExecutionProvider" and expected_prov not in probe.ort_providers:
                msg = (
                    f"已安装 {pkg_spec}，但当前仅检测到 {probe.ort_providers}（未激活 {expected_prov}）。"
                    f"若为 NVIDIA 显卡建议选用「NVIDIA CUDA 独立加速版 (onnxruntime-gpu[cuda,cudnn])」并重启本服务以重新加载动态库。"
                )
            else:
                msg = f"已清理旧包并安装 {pkg_spec}（当前激活 Provider: {', '.join(probe.ort_providers)}；若此前已加载过旧版库，重启服务后即全面生效）"
        else:
            msg = f"安装 {pkg_spec} 失败，请复制命令在终端查看详情：{full_cmd_display}"

        return {
            "ok": ok,
            "variant": v,
            "package": pkg_spec,
            "command": full_cmd_display,
            "output_tail": tail,
            "runtime_probe": probe.to_dict(),
            "message": msg,
        }
    except Exception as exc:
        return {
            "ok": False,
            "variant": v,
            "package": pkg_spec,
            "command": full_cmd_display,
            "output_tail": str(exc),
            "runtime_probe": probe_runtime_environment(use_subprocess_for_ort=True).to_dict(),
            "message": f"执行 pip 安装异常: {exc}",
        }


# ============================================================================
# 3. 本地模型路径自动检测与模型拉取器（含代理/授权链接优雅回退）
# ============================================================================


def resolve_models_dir(model_dir_str: str) -> Path:
    raw = (model_dir_str or "./models").strip()
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    # 优先对齐项目根目录下的 models/，确保从任意工作目录启动都能一致识别
    cand_proj = (PROJECT_ROOT / p).resolve()
    cand_cwd = (Path.cwd() / p).resolve()
    if cand_cwd.is_dir() and not cand_proj.is_dir():
        return cand_cwd
    return cand_proj


def _infer_runtime_from_path(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".onnx":
        return "onnx"
    if ext in (".pt", ".pth", ".jit", ".ckpt"):
        return "pytorch"
    return "any"


def build_effective_spec(rules: ModelInpaintRules) -> ModelSpec:
    base = default_model_registry.get_spec(rules.model_id)
    if rules.model_id != "custom":
        return base
    rt = rules.runtime if rules.runtime in ("pytorch", "onnx") else "any"
    if rules.custom_model_path.strip():
        inferred = _infer_runtime_from_path(Path(rules.custom_model_path.strip()))
        if rt == "any" and inferred != "any":
            rt = inferred
    return ModelSpec(
        model_id="custom",
        display_name=base.display_name,
        runtime=rt,
        filename=Path(rules.custom_model_path.strip()).name if rules.custom_model_path.strip() else base.filename,
        input_size=rules.custom_input_size,
        pad_mod=rules.custom_pad_mod,
        input_range=rules.custom_input_range,
        mask_invert=rules.custom_mask_invert,
        color_order=rules.custom_color_order,
        requires_auth=True,
        network_note=base.network_note,
        description=base.description,
    )


def resolve_model_status(
    rules: ModelInpaintRules,
    probe: Optional[RuntimeProbeResult] = None,
) -> Dict[str, Any]:
    """
    综合检测：
    1) 当前所选模型在 custom_model_path / 项目 models/ 目录 / PyTorch Hub 缓存中是否已存在；
    2) 所选模型与当前已安装的 Runtime (PyTorch / ONNX Runtime) 是否匹配；
    3) 同时扫描项目 models/ 目录内已有的全部可用权重文件列表供快捷切换。
    """
    rt_probe = probe or probe_runtime_environment()
    spec = build_effective_spec(rules)
    models_dir = resolve_models_dir(rules.model_dir)

    discovered_files: List[Dict[str, Any]] = []
    for scan_dir in (models_dir, models_dir / "inpaint"):
        if scan_dir.is_dir():
            for f in sorted(scan_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in (".pt", ".pth", ".jit", ".onnx"):
                    discovered_files.append(
                        {
                            "name": f.name,
                            "path": str(f.resolve()),
                            "size_mb": round(f.stat().st_size / (1024 * 1024), 2),
                            "runtime": _infer_runtime_from_path(f),
                        }
                    )

    resolved_path: Optional[Path] = None
    source_kind = "missing"

    # 优先级 1：用户手动指定的已有模型路径（文件或包含匹配权重的目录）
    custom_p_str = (rules.custom_model_path or "").strip()
    if custom_p_str:
        cp = Path(custom_p_str).expanduser()
        if not cp.is_absolute() and not cp.exists():
            cp_proj = PROJECT_ROOT / cp
            if cp_proj.exists():
                cp = cp_proj
        if cp.is_file():
            resolved_path = cp.resolve()
            source_kind = "custom_path"
        elif cp.is_dir():
            for cand_name in (spec.filename, *spec.alt_filenames):
                if (cp / cand_name).is_file():
                    resolved_path = (cp / cand_name).resolve()
                    source_kind = "custom_dir"
                    break

    # 优先级 2：项目本地 models/ 目录（及 models/inpaint/ 子目录）
    if resolved_path is None and rules.model_id != "custom":
        for cand_name in (spec.filename, *spec.alt_filenames):
            for folder in (models_dir, models_dir / "inpaint"):
                cand = folder / cand_name
                if cand.is_file() and cand.stat().st_size > 1024:
                    resolved_path = cand.resolve()
                    source_kind = "project_models_dir"
                    break
            if resolved_path is not None:
                break

    # 优先级 3：本地已有 PyTorch Hub 缓存（若用户此前用过 IOPaint / Lama-Cleaner 则直接命中，免重复下载）
    if resolved_path is None and spec.model_id == "lama_pytorch":
        torch_home = Path(os.environ.get("TORCH_HOME") or (Path.home() / ".cache" / "torch"))
        for hub_cand in (
            torch_home / "hub" / "checkpoints" / "big-lama.pt",
            Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "big-lama.pt",
        ):
            if hub_cand.is_file() and hub_cand.stat().st_size > 1024 * 1024:
                resolved_path = hub_cand.resolve()
                source_kind = "torch_hub_cache"
                break

    # 决定实际生效的推理后端 (effective_runtime)
    file_rt = _infer_runtime_from_path(resolved_path) if resolved_path is not None else spec.runtime
    if rules.runtime in ("pytorch", "onnx"):
        effective_rt = rules.runtime
    elif file_rt in ("pytorch", "onnx"):
        effective_rt = file_rt
    else:
        effective_rt = rt_probe.recommended_backend if rt_probe.recommended_backend != "none" else "pytorch"

    runtime_matched = (
        bool(rules.custom_adapter.strip())
        or (effective_rt == "pytorch" and rt_probe.torch_available)
        or (effective_rt == "onnx" and rt_probe.ort_available)
    )

    model_found = resolved_path is not None
    ready_to_infer = model_found and runtime_matched

    target_save_path = str((models_dir / spec.filename).resolve())
    if not runtime_matched:
        if effective_rt == "pytorch" and not rt_probe.torch_available and rt_probe.ort_available:
            hint = (
                "当前环境仅安装了 ONNX Runtime（未检测到 PyTorch），无法直接加载 .pt 权重；"
                "请切换至你的 PyTorch 环境，或将模型切换为 LaMa-ONNX (.onnx)。"
            )
        elif effective_rt == "onnx" and not rt_probe.ort_available and rt_probe.torch_available:
            hint = (
                "已检测到本地 PyTorch 环境（未装 onnxruntime）！建议直接选择「Big-LaMa (PyTorch .pt)」复用你的 PyTorch 环境，"
                "或按需安装 onnxruntime。"
            )
        else:
            hint = rt_probe.guidance_message
    elif not model_found:
        if custom_p_str:
            hint = f"指定的模型路径不存在: {custom_p_str}。请重新指定有效路径，或放入 {models_dir}。"
        elif spec.requires_auth or not spec.download_urls:
            hint = f"本地尚未检测到 {spec.filename}。{spec.network_note}"
        else:
            hint = f"本地尚未检测到 {spec.filename}，可点击「自动拉取模型」下载至 {target_save_path}，或直接指定已有模型路径。"
    else:
        size_m = round(resolved_path.stat().st_size / (1024 * 1024), 1)  # type: ignore[union-attr]
        hint = f"模型与运行环境均已就绪：{resolved_path.name} ({size_m} MB · {effective_rt.upper()})"  # type: ignore[union-attr]

    return {
        "enabled": rules.enabled,
        "ready": ready_to_infer,
        "model_found": model_found,
        "runtime_matched": runtime_matched,
        "effective_runtime": effective_rt,
        "source_kind": source_kind,
        "resolved_model_path": str(resolved_path) if resolved_path else "",
        "resolved_size_mb": round(resolved_path.stat().st_size / (1024 * 1024), 2) if resolved_path else 0.0,
        "models_dir": str(models_dir),
        "target_save_path": target_save_path,
        "selected_spec": spec.to_dict(),
        "discovered_models": discovered_files,
        "runtime_probe": rt_probe.to_dict(),
        "status_hint": hint,
    }


def _compute_file_digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


@dataclass
class DownloadProgress:
    active: bool = False
    status: str = "idle"                    # idle | downloading | completed | manual_required | failed
    model_id: str = ""
    filename: str = ""
    target_path: str = ""
    url_tried: str = ""
    downloaded_bytes: int = 0
    total_bytes: int = 0
    percent: float = 0.0
    speed_mbps: float = 0.0
    message: str = ""
    manual_urls: List[str] = field(default_factory=list)
    project_url: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def download_model_weights(
    model_id: str,
    model_dir_str: str = "./models",
    proxy: str = "",
    progress: Optional[DownloadProgress] = None,
) -> DownloadProgress:
    """
    自动拉取公开模型权重到项目 models/ 目录：
    - 若模型需要登录授权/网盘提取 (requires_auth=True)，不强行爬取，直接返回手动获取链接与放置路径；
    - 若拉取中途遇到代理阻断、超时或 401/403，自动清理临时分片并返回可复制直链供手动下载。
    """
    spec = default_model_registry.get_spec(model_id)
    models_dir = resolve_models_dir(model_dir_str)
    models_dir.mkdir(parents=True, exist_ok=True)
    dest_path = (models_dir / spec.filename).resolve()

    prog = progress or DownloadProgress()
    prog.model_id = spec.model_id
    prog.filename = spec.filename
    prog.target_path = str(dest_path)
    prog.manual_urls = list(spec.download_urls)
    prog.project_url = spec.project_url

    if spec.requires_auth or not spec.download_urls:
        prog.active = False
        prog.status = "manual_required"
        links_note = spec.project_url or "请参考项目文档"
        prog.message = (
            f"「{spec.display_name}」需要手动获取或受上游站点授权限制，不执行静默抓取。"
            f"请访问链接下载后保存为：{dest_path}（链接：{links_note}）"
        )
        return prog

    if dest_path.is_file() and dest_path.stat().st_size > 1024 * 1024:
        prog.active = False
        prog.status = "completed"
        prog.downloaded_bytes = prog.total_bytes = dest_path.stat().st_size
        prog.percent = 100.0
        prog.message = f"模型文件已存在，无需重复下载：{dest_path}"
        return prog

    proxies = {"http": proxy.strip(), "https": proxy.strip()} if proxy.strip() else None
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    last_err = ""

    for url in spec.download_urls:
        prog.active = True
        prog.status = "downloading"
        prog.url_tried = url
        prog.downloaded_bytes = 0
        prog.total_bytes = 0
        prog.percent = 0.0
        prog.message = f"正在连接下载源: {url}"
        t_start = time.perf_counter()

        try:
            with requests.get(
                url,
                stream=True,
                proxies=proxies,
                timeout=(12, 45),
                headers={"User-Agent": "Weibo_Archiver/1.0"},
            ) as resp:
                if resp.status_code in (401, 403):
                    last_err = f"HTTP {resp.status_code}（该源需要登录授权或区域受限）"
                    continue
                resp.raise_for_status()
                total = int(resp.headers.get("Content-Length") or 0)
                prog.total_bytes = total

                with part_path.open("wb") as fout:
                    for chunk in resp.iter_content(chunk_size=512 * 1024):
                        if not chunk:
                            continue
                        fout.write(chunk)
                        prog.downloaded_bytes += len(chunk)
                        dt = max(time.perf_counter() - t_start, 1e-3)
                        prog.speed_mbps = round((prog.downloaded_bytes / (1024 * 1024)) / dt, 2)
                        if total > 0:
                            prog.percent = round(min(99.9, prog.downloaded_bytes * 100.0 / total), 1)
                        dl_mb = prog.downloaded_bytes / (1024 * 1024)
                        tot_mb = (total / (1024 * 1024)) if total > 0 else spec.size_mb
                        prog.message = f"正在下载 {spec.filename}: {dl_mb:.1f} / {tot_mb:.1f} MB ({prog.speed_mbps:.1f} MB/s)"

            # 校验文件哈希（仅当下载的 URL 对应主链接且配置了校验值时）
            if url == spec.download_urls[0]:
                if spec.md5:
                    got_md5 = _compute_file_digest(part_path, "md5")
                    if got_md5 != spec.md5.lower():
                        part_path.unlink(missing_ok=True)
                        raise RuntimeError(f"MD5 校验不一致 (实际 {got_md5} != 预期 {spec.md5})")
                if spec.sha256:
                    got_sha = _compute_file_digest(part_path, "sha256")
                    if got_sha != spec.sha256.lower():
                        part_path.unlink(missing_ok=True)
                        raise RuntimeError(f"SHA256 校验不一致 (实际 {got_sha[:12]}... != 预期 {spec.sha256[:12]}...)")

            os.replace(part_path, dest_path)
            prog.active = False
            prog.status = "completed"
            prog.percent = 100.0
            prog.message = f"下载并校验完成：{dest_path}"
            return prog
        except Exception as exc:
            last_err = str(exc)
            part_path.unlink(missing_ok=True)

    prog.active = False
    prog.status = "manual_required"
    prog.message = (
        f"自动拉取未能完成（原因：{last_err}）。若当前网络需要代理，请在设置中填写代理地址重试，"
        f"或直接通过下方直链手动下载后保存至：{dest_path}"
    )
    return prog


# ============================================================================
# 4. 1:1 原生分辨率局部裁剪/滑窗推理与会话缓存管理器
# ============================================================================


def _ceil_mod(x: int, mod: int) -> int:
    if mod <= 1 or x % mod == 0:
        return x
    return ((x // mod) + 1) * mod


def _build_1d_tile_starts(length: int, tile: int, overlap: int) -> List[int]:
    if length <= tile:
        return [0]
    stride = max(16, tile - overlap)
    starts = list(range(0, max(1, length - tile), stride))
    if not starts or starts[-1] + tile < length:
        starts.append(length - tile)
    return sorted(set(starts))


def _cosine_2d_window(h: int, w: int, margin: int = 48) -> np.ndarray:
    m_y = min(margin, max(1, h // 4))
    m_x = min(margin, max(1, w // 4))
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    if h > 2 * m_y:
        ramp_y = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, m_y, dtype=np.float32)))
        wy[:m_y] = ramp_y
        wy[-m_y:] = ramp_y[::-1]
    if w > 2 * m_x:
        ramp_x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, m_x, dtype=np.float32)))
        wx[:m_x] = ramp_x
        wx[-m_x:] = ramp_x[::-1]
    return (wy[:, None] * wx[None, :])[:, :, None]


class InpaintSessionWrapper:
    """封装单个已加载的 BaseInpaintModelAdapter，负责在 4K 原图局部窗口上执行 1:1 无缩放分块推理。"""

    def __init__(self, adapter: BaseInpaintModelAdapter) -> None:
        self.adapter = adapter

    @property
    def engine_tag(self) -> str:
        return self.adapter.engine_tag

    def inpaint_patch(
        self,
        bgr_context_f32: np.ndarray,
        hf_mask_u8: np.ndarray,
        scale: float = 1.0,
    ) -> np.ndarray:
        ph, pw = hf_mask_u8.shape[:2]
        if not np.any(hf_mask_u8 > 0):
            return bgr_context_f32.copy()

        # 轻微外扩 2px 包覆笔画半透明边缘，保证模型上下文窗口内完全是干净背景与无阴影纹理
        mask_feed = cv2.dilate(
            (hf_mask_u8 > 0).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        ys, xs = np.where(mask_feed > 0)
        my0, my1 = int(ys.min()), int(ys.max()) + 1
        mx0, mx1 = int(xs.min()), int(xs.max()) + 1

        ctx_u8 = np.clip(np.round(bgr_context_f32), 0.0, 255.0).astype(np.uint8)
        fixed_sz = int(self.adapter.spec.input_size or 0)
        pad_mod = max(1, int(self.adapter.spec.pad_mod or 8))

        if fixed_sz > 0:
            return self._run_fixed_tiles(ctx_u8, bgr_context_f32, mask_feed, (my0, my1, mx0, mx1), fixed_sz)
        return self._run_dynamic_crop(ctx_u8, bgr_context_f32, mask_feed, (my0, my1, mx0, mx1), pad_mod, scale)

    def _run_dynamic_crop(
        self,
        ctx_u8: np.ndarray,
        base_f32: np.ndarray,
        mask_feed: np.ndarray,
        bbox: Tuple[int, int, int, int],
        pad_mod: int,
        scale: float,
    ) -> np.ndarray:
        ph, pw = mask_feed.shape[:2]
        my0, my1, mx0, mx1 = bbox
        ctx_pad = max(96, int(round(28.0 * max(1.0, scale))))
        cy0, cy1 = max(0, my0 - ctx_pad), min(ph, my1 + ctx_pad)
        cx0, cx1 = max(0, mx0 - ctx_pad), min(pw, mx1 + ctx_pad)

        # 确保最小感受野 >= 256px（若局部框自身更小则用镜像填充补齐）
        sub_bgr = ctx_u8[cy0:cy1, cx0:cx1]
        sub_msk = mask_feed[cy0:cy1, cx0:cx1]
        sh, sw = sub_bgr.shape[:2]

        max_single = 1024
        if sh <= max_single and sw <= max_single:
            tgt_h = _ceil_mod(max(sh, min(256, ph)), pad_mod)
            tgt_w = _ceil_mod(max(sw, min(256, pw)), pad_mod)
            pad_b, pad_r = tgt_h - sh, tgt_w - sw
            in_bgr = cv2.copyMakeBorder(sub_bgr, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
            in_msk = cv2.copyMakeBorder(sub_msk, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0)
            pred = self.adapter.forward_tile(in_bgr, in_msk)[:sh, :sw]
            out = base_f32.copy()
            out[cy0:cy1, cx0:cx1] = pred
            return out

        # 超宽横幅水印：按 768×768 1:1 滑窗重叠推理后余弦羽化拼接
        tile_sz = _ceil_mod(768, pad_mod)
        return self._run_fixed_tiles(ctx_u8, base_f32, mask_feed, bbox, tile_sz)

    def _run_fixed_tiles(
        self,
        ctx_u8: np.ndarray,
        base_f32: np.ndarray,
        mask_feed: np.ndarray,
        bbox: Tuple[int, int, int, int],
        tile_sz: int,
    ) -> np.ndarray:
        ph, pw = mask_feed.shape[:2]
        my0, my1, mx0, mx1 = bbox
        mh, mw = my1 - my0, mx1 - mx0

        # 仅当单块连续巨型水印在两个方向都超过 tile_sz*0.8 时才做等比缩放，常规 4K 水印一律保持 1:1 原生分辨率滑窗！
        if mh > int(tile_sz * 0.82) and mw > int(tile_sz * 0.82):
            pad_c = max(32, int(round(0.18 * max(mh, mw))))
            cy0, cy1 = max(0, my0 - pad_c), min(ph, my1 + pad_c)
            cx0, cx1 = max(0, mx0 - pad_c), min(pw, mx1 + pad_c)
            sub_b = cv2.resize(ctx_u8[cy0:cy1, cx0:cx1], (tile_sz, tile_sz), interpolation=cv2.INTER_AREA)
            sub_m = cv2.resize(mask_feed[cy0:cy1, cx0:cx1], (tile_sz, tile_sz), interpolation=cv2.INTER_NEAREST)
            pred_t = self.adapter.forward_tile(sub_b, sub_m)
            pred_up = cv2.resize(pred_t, (cx1 - cx0, cy1 - cy0), interpolation=cv2.INTER_LANCZOS4)
            out = base_f32.copy()
            out[cy0:cy1, cx0:cx1] = pred_up
            return out

        # 确保待裁剪画布至少有 tile_sz 大小（不足处先做镜像外扩，跑完再裁回原尺寸）
        pad_h = max(0, tile_sz - ph)
        pad_w = max(0, tile_sz - pw)
        top_p, bot_p = pad_h // 2, pad_h - (pad_h // 2)
        left_p, right_p = pad_w // 2, pad_w - (pad_w // 2)

        work_u8 = cv2.copyMakeBorder(ctx_u8, top_p, bot_p, left_p, right_p, cv2.BORDER_REFLECT_101)
        work_msk = cv2.copyMakeBorder(mask_feed, top_p, bot_p, left_p, right_p, cv2.BORDER_CONSTANT, value=0)
        wh, ww = work_u8.shape[:2]

        # 围绕掩膜外包框居中规划 1:1 滑窗范围
        w_my0, w_my1 = my0 + top_p, my1 + top_p
        w_mx0, w_mx1 = mx0 + left_p, mx1 + left_p
        margin_y = max(48, (tile_sz - (w_my1 - w_my0)) // 2)
        margin_x = max(48, (tile_sz - (w_mx1 - w_mx0)) // 2)
        ry0 = max(0, w_my0 - margin_y)
        ry1 = min(wh, max(ry0 + tile_sz, w_my1 + margin_y))
        rx0 = max(0, w_mx0 - margin_x)
        rx1 = min(ww, max(rx0 + tile_sz, w_mx1 + margin_x))
        if ry1 - ry0 < tile_sz:
            ry0 = max(0, ry1 - tile_sz)
        if rx1 - rx0 < tile_sz:
            rx0 = max(0, rx1 - tile_sz)

        y_starts = [ry0 + s for s in _build_1d_tile_starts(ry1 - ry0, tile_sz, overlap=max(64, tile_sz // 4))]
        x_starts = [rx0 + s for s in _build_1d_tile_starts(rx1 - rx0, tile_sz, overlap=max(64, tile_sz // 4))]

        acc_img = np.zeros((wh, ww, 3), dtype=np.float32)
        acc_w = np.zeros((wh, ww, 1), dtype=np.float32)
        win_w = _cosine_2d_window(tile_sz, tile_sz, margin=max(32, tile_sz // 8))

        for ty in y_starts:
            for tx in x_starts:
                t_msk = work_msk[ty:ty + tile_sz, tx:tx + tile_sz]
                if not np.any(t_msk > 0):
                    continue
                t_bgr = work_u8[ty:ty + tile_sz, tx:tx + tile_sz]
                pred_tile = self.adapter.forward_tile(t_bgr, t_msk)
                acc_img[ty:ty + tile_sz, tx:tx + tile_sz] += pred_tile * win_w
                acc_w[ty:ty + tile_sz, tx:tx + tile_sz] += win_w

        cropped_img = acc_img[top_p:top_p + ph, left_p:left_p + pw]
        cropped_w = acc_w[top_p:top_p + ph, left_p:left_p + pw]
        out = np.where(cropped_w > 1e-4, cropped_img / np.maximum(cropped_w, 1e-4), base_f32)
        return out.astype(np.float32)


class InpaintEngineManager:
    """线程安全的模型会话单例缓存池：批处理多张原图时只加载一次模型权重。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache_key: Optional[Tuple[Any, ...]] = None
        self._cached_wrapper: Optional[InpaintSessionWrapper] = None

    def clear_cache(self) -> None:
        with self._lock:
            self._cache_key = None
            self._cached_wrapper = None

    def acquire_session(self, rules: ModelInpaintRules) -> Tuple[Optional[InpaintSessionWrapper], str]:
        """
        根据 ModelInpaintRules 获取可用模型推理会话：
        - 若未开启，返回 (None, "")；
        - 若开启但缺少 PyTorch/ONNX Runtime 或缺少模型文件：
            * fallback_to_traditional=True -> 返回 (None, 提示原因)，自动平滑降级为纯 OpenCV 算法；
            * fallback_to_traditional=False -> 抛出 RuntimeError 提示用户配置。
        """
        if not rules.enabled:
            return None, ""

        status = resolve_model_status(rules)
        if not status["ready"]:
            msg = status["status_hint"]
            if rules.fallback_to_traditional:
                return None, f"模型未就绪（已自动回退纯算法）：{msg}"
            raise RuntimeError(msg)

        model_path = Path(status["resolved_model_path"])
        eff_rt = str(status["effective_runtime"])
        spec = build_effective_spec(rules)
        mtime = model_path.stat().st_mtime if model_path.is_file() else 0.0
        key = (
            spec.model_id,
            str(model_path),
            mtime,
            eff_rt,
            rules.device,
            rules.custom_input_size,
            rules.custom_pad_mod,
            rules.custom_input_range,
            rules.custom_mask_invert,
            rules.custom_color_order,
            rules.custom_adapter,
        )

        with self._lock:
            if self._cached_wrapper is not None and self._cache_key == key:
                return self._cached_wrapper, ""

            try:
                adapter = default_model_registry.create_adapter(spec, model_path, rules, eff_rt)
                adapter.load()
                wrapper = InpaintSessionWrapper(adapter)
                self._cache_key = key
                self._cached_wrapper = wrapper
                return wrapper, ""
            except Exception as exc:
                if rules.fallback_to_traditional:
                    return None, f"模型加载失败（已自动回退纯算法）：{exc}"
                raise RuntimeError(f"模型加载失败 ({model_path}): {exc}") from exc


default_engine_manager = InpaintEngineManager()
