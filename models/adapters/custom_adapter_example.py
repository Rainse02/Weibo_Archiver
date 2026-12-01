# -*- coding: utf-8 -*-
"""
models/adapters/custom_adapter_example.py
自定义替换模型接入示例模板（兼容任意自定义 PyTorch nn.Module / Safetensors / 第三方去水印网络）。

使用方法：
1. 复制本文件并填入你自己的模型加载与前向推理代码；
2. 在 config/settings.json 或 Web 控制台「AI 模型修复 -> 自定义兼容模型」中设置：
   - custom_model_path: 你的权重文件路径（如 "./models/my_net.pth"）
   - custom_adapter: "./models/adapters/custom_adapter_example.py:ExampleCustomPyTorchAdapter"
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from weibo_archiver.ai_backends import BaseInpaintModelAdapter, ModelSpec


class ExampleCustomPyTorchAdapter(BaseInpaintModelAdapter):
    def __init__(self, spec: ModelSpec, model_path: Path, device: str = "auto") -> None:
        super().__init__(spec, model_path, device)
        self.net = None

    def load(self) -> None:
        import torch  # type: ignore

        self.active_device = "cuda" if (self.requested_device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
        # 示例：在此处实例化你的自定义 nn.Module 并 load_state_dict(torch.load(self.model_path))
        self.net = torch.jit.load(str(self.model_path), map_location=self.active_device).eval()

    def forward_tile(self, bgr_tile_u8: np.ndarray, mask_tile_u8: np.ndarray) -> np.ndarray:
        import cv2
        import torch  # type: ignore

        rgb = cv2.cvtColor(bgr_tile_u8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        msk = (mask_tile_u8 > 16).astype(np.float32)
        with torch.no_grad():
            inp = torch.from_numpy(np.transpose(rgb, (2, 0, 1))[None]).to(self.active_device)
            m_t = torch.from_numpy(msk[None, None]).to(self.active_device)
            out = self.net(inp, m_t)[0].permute(1, 2, 0).detach().cpu().numpy()
        out_u8_range = np.clip(out * 255.0 if out.max() <= 2.0 else out, 0.0, 255.0)
        return out_u8_range[:, :, ::-1].copy()
