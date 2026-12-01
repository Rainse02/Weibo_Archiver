# -*- coding: utf-8 -*-
"""
Weibo_Archiver 自动化测试套件（全部采用合成测试图像与虚拟占位链接，零真实账号数据）。
覆盖：
  1. 个人主页链接过滤 vs 单帖链接 / ?layerid= 看大图链接 / 图床直链识别；
  2. 默认整帖全部图片处理 vs 按序号选择单张/部分图片（严格保留原帖真实序号 Image_02_... / Image_03_...）；
  3. 双图无水印恢复与 ICC 色彩配置保留；
  4. Web API：扩展队列选图合并、/api/queue/update、/api/inspect 与 /api/thumb 防盗链缩略图代理。
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image

from weibo_archiver.config import AppSettings, ConfigManager
from weibo_archiver.models import parse_index_selection
from weibo_archiver.naming import format_ordered_filename, resolve_album_directory
from weibo_archiver.providers import (
    WeiboProvider,
    bid_to_mid,
    extract_targets_from_text,
    mid_to_bid,
    status_json_to_entity,
)
from weibo_archiver.web.server import create_http_server
from weibo_archiver.workflow import TaskRunner

SYNTH_ICC_BYTES = b"SYNTHETIC_ICC_PROFILE_HEADER_FOR_ROUNDTRIP_TEST"


def _create_synthetic_pair(hr_path: Path, lr_path: Path) -> None:
    """生成带合成水印与暗投影的高分测试图 + 690w 无水印对照图。"""
    H, W = 640, 960
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.zeros((H, W, 3), dtype=np.float32)
    base[:, :, 0] = 65 + 90 * (xx / W)
    base[:, :, 1] = 55 + 80 * (yy / H)
    base[:, :, 2] = 50 + 70 * (0.5 * xx / W + 0.5 * yy / H)
    cv2.circle(base, (220, 220), 70, (220, 210, 200), 2, lineType=cv2.LINE_AA)
    base_u8 = np.clip(base, 0, 255).astype(np.uint8)

    lr_h = int(round(H * 690.0 / W))
    lr_clean = cv2.resize(base_u8, (690, lr_h), interpolation=cv2.INTER_AREA)
    lr_blur = cv2.GaussianBlur(lr_clean, (0, 0), 1.0)
    lr_usm = np.clip(
        lr_clean.astype(np.float32) + 0.35 * (lr_clean.astype(np.float32) - lr_blur.astype(np.float32)), 0, 255
    ).astype(np.uint8)
    Image.fromarray(cv2.cvtColor(lr_usm, cv2.COLOR_BGR2RGB)).save(lr_path, format="JPEG", quality=92)

    wm_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.putText(wm_mask, "@SampleUser", (380, 610), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 255, 2, lineType=cv2.LINE_AA)
    fg = (wm_mask.astype(np.float32) / 255.0) * 0.92
    sh = cv2.GaussianBlur(np.roll(np.roll(fg, 2, axis=0), 2, axis=1), (0, 0), 1.6) * 0.35
    hr_wm = base * (1.0 - sh[:, :, None])
    hr_wm = hr_wm * (1.0 - fg[:, :, None]) + 250.0 * fg[:, :, None]
    hr_u8 = np.clip(np.round(hr_wm), 0, 255).astype(np.uint8)
    Image.fromarray(cv2.cvtColor(hr_u8, cv2.COLOR_BGR2RGB)).save(
        hr_path, format="JPEG", quality=98, subsampling=0, icc_profile=SYNTH_ICC_BYTES
    )


class MockWeiboProvider(WeiboProvider):
    def __init__(self, settings: AppSettings, posts: Dict[str, Dict[str, Any]], files: Dict[str, Path]) -> None:
        super().__init__(settings, cache_visitor=False)
        self.posts = posts
        self.files = files

    def acquire_visitor_cookie(self) -> bool:
        return True

    def fetch_post_json(self, status_id: str) -> Dict[str, Any]:
        if status_id not in self.posts:
            raise RuntimeError(f"Mock status missing: {status_id}")
        return self.posts[status_id]

    def fetch_image_bytes(self, url: str) -> Tuple[bytes, str]:
        return self.files["thumb"].read_bytes(), "image/jpeg"

    def download_file(self, url: str, dest_path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
        for key, src in self.files.items():
            if key in url:
                shutil.copy2(src, dest_path)
                return dest_path
        raise RuntimeError(f"Unmapped URL: {url}")


class TestWeiboArchiver100(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wb_archiver_100_"))
        self.cfg_path = self.tmp / "settings.json"
        self.hr_sample = self.tmp / "src_hr.jpg"
        self.lr_sample = self.tmp / "src_lr.jpg"
        _create_synthetic_pair(self.hr_sample, self.lr_sample)

        self.pid1 = "001AbCdEgy1example00001j30qo0hs001"
        self.pid2 = "001AbCdEgy1example00002j30qo0hs002"
        self.pid3 = "001AbCdEgy1example00003j30qo0hs003"
        self.post_a = {
            "ok": 1,
            "mid": "5000000000000001",
            "mblogid": "AbCdEfGhI",
            "created_at": "Thu Jan 15 20:00:00 +0800 2026",
            "user": {"idstr": "1000000001", "screen_name": "示例作者"},
            "text_raw": "#摄影# #日常# 测试配图内容",
            "pic_ids": [self.pid1, self.pid2, self.pid3],
            "pic_infos": {
                self.pid1: {"type": "pic", "largest": {"url": f"https://wx1.sinaimg.cn/large/{self.pid1}.jpg"}},
                self.pid2: {"type": "pic", "largest": {"url": f"https://wx1.sinaimg.cn/large/{self.pid2}.jpg"}},
                self.pid3: {"type": "pic", "largest": {"url": f"https://wx1.sinaimg.cn/large/{self.pid3}.jpg"}},
            },
        }
        self.posts_map = {
            "AbCdEfGhI": self.post_a,
            "5000000000000001": self.post_a,
        }
        self.file_map = {
            "thumb": self.lr_sample,
            f"/large/{self.pid1}.jpg": self.hr_sample,
            f"/oslarge/{self.pid1}.jpg": self.lr_sample,
            f"/large/{self.pid2}.jpg": self.hr_sample,
            f"/oslarge/{self.pid2}.jpg": self.lr_sample,
            f"/large/{self.pid3}.jpg": self.hr_sample,
            f"/oslarge/{self.pid3}.jpg": self.lr_sample,
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_layerid_and_selection_parsing(self) -> None:
        # 1. 不带 layerid 的纯个人主页仍严格拦截
        with self.assertRaises(ValueError):
            extract_targets_from_text("https://weibo.com/n/SampleAuthor")
        with self.assertRaises(ValueError):
            extract_targets_from_text("https://weibo.com/u/1000000001")

        # 2. 首页或个人主页下点击看大图的 ?layerid=<mid> 链接可精准识别，且默认 selected_indices 为 None（全部图片）
        t_home_layer = extract_targets_from_text("https://weibo.com/?layerid=5000000000000001")
        self.assertEqual(len(t_home_layer), 1)
        self.assertEqual(t_home_layer[0].kind, "post")
        self.assertEqual(t_home_layer[0].post_id, "5000000000000001")
        self.assertIsNone(t_home_layer[0].selected_indices)

        t_prof_layer = extract_targets_from_text("https://weibo.com/u/1000000001?layerid=5000000000000001#p=2")
        self.assertEqual(t_prof_layer[0].post_id, "5000000000000001")
        self.assertEqual(t_prof_layer[0].author_id_hint, "1000000001")
        self.assertEqual(t_prof_layer[0].selected_indices, (2,))

        # 3. 同一条帖子分两行选不同图片时自动合并序号
        merged = extract_targets_from_text(
            "https://weibo.com/?layerid=5000000000000001#p=1\n"
            "https://weibo.com/?layerid=5000000000000001[3]"
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].selected_indices, (1, 3))

        self.assertEqual(parse_index_selection("1, 3-4"), (1, 3, 4))
        self.assertIsNone(parse_index_selection(""))
        self.assertIsNone(parse_index_selection("all"))

    def test_partial_selection_preserves_original_index_and_default_processes_all(self) -> None:
        # 场景 A：通过 ?layerid= 链接仅选择第 2 张图片，验证落盘文件名为 Image_02_...（而非 Image_01_...）
        out_sub = self.tmp / "archive_subset"
        settings_sub = AppSettings(output_root=str(out_sub))
        prov_sub = MockWeiboProvider(settings_sub, self.posts_map, self.file_map)
        runner_sub = TaskRunner(settings=settings_sub, provider=prov_sub)

        res_sub = runner_sub.run_from_text(
            "https://weibo.com/?layerid=5000000000000001",
            select_indices=(2,),
        )
        self.assertEqual(res_sub.status, "completed")
        album_sub = (out_sub / "1000000001" / "摄影-日常_2026-01-15").resolve()
        self.assertFalse((album_sub / "Image_01_1000000001_摄影.jpg").exists())
        self.assertTrue((album_sub / "Image_02_1000000001_摄影.jpg").is_file())
        self.assertFalse((album_sub / "Image_03_1000000001_摄影.jpg").exists())

        # 再提取同一帖子的第 3 张图片，验证落盘为 Image_03_...，与第 2 张零冲突并存
        res_sub3 = runner_sub.run_from_text("https://weibo.com/?layerid=5000000000000001#p=3")
        self.assertEqual(res_sub3.status, "completed")
        self.assertTrue((album_sub / "Image_02_1000000001_摄影.jpg").is_file())
        self.assertTrue((album_sub / "Image_03_1000000001_摄影.jpg").is_file())

        # 场景 B：默认不传选图参数时，完整处理整帖全部 3 张图片并保留 ICC 色彩文件
        out_all = self.tmp / "archive_all"
        settings_all = AppSettings(output_root=str(out_all))
        entity = status_json_to_entity(self.post_a)
        album_all = resolve_album_directory(entity, settings_all)
        prov_all = MockWeiboProvider(settings_all, self.posts_map, self.file_map)
        res_all = TaskRunner(settings=settings_all, provider=prov_all).run_from_text(
            "https://weibo.com/1000000001/AbCdEfGhI"
        )
        self.assertEqual(res_all.status, "completed")
        for i in (1, 2, 3):
            self.assertTrue((album_all / f"Image_0{i}_1000000001_摄影.jpg").is_file())
        self.assertFalse((album_all / "raw").exists())
        with Image.open(album_all / "Image_01_1000000001_摄影.jpg") as out_im:
            self.assertEqual(out_im.info.get("icc_profile"), SYNTH_ICC_BYTES)

        dup_name = format_ordered_filename(entity, 1, entity.media_items[0], settings_all, set(), album_all)
        self.assertEqual(dup_name, "Image_01_1000000001_摄影_2.jpg")

    def test_mid_bid_roundtrip(self) -> None:
        mid = "5000000000000001"
        bid = mid_to_bid(mid)
        self.assertEqual(bid_to_mid(bid), mid)

    def test_web_inspect_thumb_and_queue_selection_apis(self) -> None:
        mgr = ConfigManager(self.cfg_path)
        s = mgr.load()
        s.output_root = str(self.tmp / "web_out")
        mgr.save(s)

        srv = create_http_server(
            host="127.0.0.1",
            port=0,
            config_path=str(self.cfg_path),
            provider_factory=lambda _plat, cfg: MockWeiboProvider(cfg, self.posts_map, self.file_map),
        )
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        try:
            # 1. 测试 /api/inspect 支持 ?layerid= 链接并返回全部 3 张缩略图元数据
            req_ins = urllib.request.Request(
                base + "/api/inspect",
                data=json.dumps({"url": "https://weibo.com/?layerid=5000000000000001"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_ins) as r:
                ins = json.loads(r.read().decode("utf-8"))
                self.assertTrue(ins["ok"])
                self.assertEqual(ins["total_images"], 3)
                self.assertEqual(len(ins["images"]), 3)
                thumb_rel = ins["images"][0]["thumb_url"]

            # 2. 测试 /api/thumb 防盗链缩略图代理响应有效 JPEG
            with urllib.request.urlopen(base + thumb_rel) as r_th:
                raw_img = r_th.read()
                self.assertTrue(raw_img.startswith(b"\xff\xd8\xff"))

            # 3. 测试 /api/queue 入队单图 + /api/queue/update 修改选图序号
            req_q = urllib.request.Request(
                base + "/api/queue",
                data=json.dumps(
                    {
                        "items": [
                            {
                                "url": "https://weibo.com/?layerid=5000000000000001",
                                "author": "示例作者",
                                "title": "看大图选第2张",
                                "img_count": 3,
                                "selected_indices": [2],
                            }
                        ],
                        "auto_start": False,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_q) as r_q:
                qd = json.loads(r_q.read().decode("utf-8"))
                self.assertTrue(qd["ok"])
                self.assertEqual(qd["queue_count"], 1)

            with urllib.request.urlopen(base + "/api/queue") as r_get:
                q_state = json.loads(r_get.read().decode("utf-8"))["queue"]
                self.assertEqual(q_state[0]["selected_indices"], [2])
                q_key = q_state[0]["key"]

            req_upd = urllib.request.Request(
                base + "/api/queue/update",
                data=json.dumps({"key": q_key, "selected_indices": [1, 3]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_upd) as r_u:
                upd = json.loads(r_u.read().decode("utf-8"))
                self.assertEqual(upd["queue"][0]["selected_indices"], [1, 3])
        finally:
            srv.shutdown()
            srv.server_close()


    def test_optional_ai_model_adapter_and_web_endpoints(self) -> None:
        from weibo_archiver.ai_backends import (
            BaseInpaintModelAdapter,
            ModelSpec,
            default_engine_manager,
            download_model_weights,
            probe_runtime_environment,
            resolve_model_status,
        )
        from weibo_archiver.config import ModelInpaintRules
        from weibo_archiver.restorer import restore_array

        # 1. 环境探测结构完整性
        probe = probe_runtime_environment()
        self.assertIn(probe.status_level, ("ready", "ort_cpu_only", "missing_runtime"))

        # 2. 开启模型但文件缺失时：fallback_to_traditional=True 平滑回退纯算法，不中断任务
        missing_rules = ModelInpaintRules(
            enabled=True,
            model_id="lama_pytorch",
            model_dir=str(self.tmp / "empty_models"),
            custom_model_path=str(self.tmp / "nonexistent.pt"),
            fallback_to_traditional=True,
        )
        hr_bgr = cv2.imread(str(self.hr_sample))
        lr_bgr = cv2.imread(str(self.lr_sample))
        _, st_fb = restore_array(hr_bgr, lr_bgr, model_inpaint=missing_rules)
        self.assertEqual(st_fb.engine_used, "opencv(fallback)")
        self.assertTrue(len(st_fb.notice) > 0)

        # 3. 外部自定义适配器脚本接入 + 双图低频锁死 hybrid_hf 频带融合端到端验证
        dummy_weight = self.tmp / "mock_custom.pt"
        dummy_weight.write_bytes(b"MOCK_WEIGHT_PAYLOAD_" * 128)
        adapter_py = self.tmp / "mock_adapter.py"
        adapter_py.write_text(
            "import cv2, numpy as np\n"
            "from weibo_archiver.ai_backends import BaseInpaintModelAdapter\n"
            "class MockSmoothingAdapter(BaseInpaintModelAdapter):\n"
            "    def load(self):\n"
            "        self.active_device = 'mock_gpu'\n"
            "    def forward_tile(self, bgr_tile_u8, mask_tile_u8):\n"
            "        return cv2.inpaint(bgr_tile_u8, (mask_tile_u8 > 16).astype(np.uint8), 3, cv2.INPAINT_TELEA).astype(np.float32)\n",
            encoding="utf-8",
        )
        custom_rules = ModelInpaintRules(
            enabled=True,
            model_id="custom",
            runtime="pytorch",
            custom_model_path=str(dummy_weight),
            custom_input_size=256,
            custom_adapter=f"{adapter_py}:MockSmoothingAdapter",
            fusion_mode="hybrid_hf",
        )
        st_check = resolve_model_status(custom_rules)
        self.assertTrue(st_check["ready"])
        default_engine_manager.clear_cache()
        _, st_ai = restore_array(hr_bgr, lr_bgr, model_inpaint=custom_rules)
        self.assertIn("mock_gpu", st_ai.engine_used)
        self.assertGreater(st_ai.modified_pixels, 50)

        # 4. 需授权/手动获取模型 (migan_onnx) 自动回退给出直链指引而非报错崩溃
        dl_res = download_model_weights("migan_onnx", model_dir_str=str(self.tmp / "models_dl"))
        self.assertEqual(dl_res.status, "manual_required")
        self.assertIn("github.com/picsart-ai-research/mi-gan", dl_res.project_url)

        # 5. 验证 Web 端 /api/model/status 与 /api/model/download 路由正常响应
        srv = create_http_server(
            host="127.0.0.1",
            port=0,
            config_path=str(self.cfg_path),
            provider_factory=lambda _plat, cfg: MockWeiboProvider(cfg, self.posts_map, self.file_map),
        )
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with urllib.request.urlopen(base + "/api/model/status") as r_ms:
                ms_json = json.loads(r_ms.read().decode("utf-8"))
                self.assertTrue(ms_json["ok"])
                self.assertGreaterEqual(len(ms_json["specs"]), 5)
            req_dl = urllib.request.Request(
                base + "/api/model/download",
                data=json.dumps({"model_id": "migan_onnx", "model_dir": str(self.tmp / "m_web")}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_dl) as r_dl:
                dl_json = json.loads(r_dl.read().decode("utf-8"))
                self.assertTrue(dl_json["ok"])
                self.assertEqual(dl_json["download"]["status"], "manual_required")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
