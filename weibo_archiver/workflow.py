# -*- coding: utf-8 -*-
"""
weibo_archiver/workflow.py
基于平台注册表 (ProviderRegistry) 与媒体处理器注册表 (ProcessorRegistry) 的批量任务编排引擎。
支持按原帖序号按需选择单张/部分图片（默认全部），并严格保留原帖真实序号命名以避免分批提取冲突。
"""

from __future__ import annotations

import concurrent.futures
import glob
import os
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .config import AppSettings
from .models import InputTarget, MediaAsset, MediaKind, PostEntity, format_index_selection
from .naming import (
    format_ordered_filename,
    render_post_text_content,
    resolve_album_directory,
    resolve_post_text_path,
    sanitize_segment,
)
from .processors import ProcessorRegistry, default_processor_registry
from .providers import (
    BasePlatformProvider,
    ProviderError,
    ProviderRegistry,
    default_provider_registry,
)

CN_TZ = timezone(timedelta(hours=8))


@dataclass
class MediaOutcome:
    index: int
    asset_id: str
    output_file: str
    status: str
    stroke_radii: List[float] = field(default_factory=list)
    modified_pixels: int = 0
    elapsed_ms: float = 0.0
    message: str = ""


@dataclass
class TargetOutcome:
    target_input: str
    kind: str
    status: str = "pending"
    author: str = ""
    author_id: str = ""
    album_dir: str = ""
    text_file: Optional[str] = None
    temp_cleaned: bool = False
    source_total_images: int = 0
    selected_spec: str = "all"
    total_images: int = 0
    done_images: int = 0
    images: List[MediaOutcome] = field(default_factory=list)
    error: str = ""


@dataclass
class BatchJobResult:
    job_id: str
    status: str = "running"
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    total_targets: int = 0
    done_targets: int = 0
    targets: List[TargetOutcome] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TaskRunner:
    def __init__(
        self,
        settings: AppSettings,
        provider: Optional[BasePlatformProvider] = None,
        provider_registry: Optional[ProviderRegistry] = None,
        processor_registry: Optional[ProcessorRegistry] = None,
        custom_album_dir: Optional[str] = None,
        on_event: Optional[Callable[[BatchJobResult], None]] = None,
    ) -> None:
        self.settings = settings
        self.provider_registry = provider_registry or default_provider_registry
        self.processor_registry = processor_registry or default_processor_registry
        self._explicit_provider = provider
        self._providers_cache: Dict[str, BasePlatformProvider] = {}
        self.custom_album_dir = custom_album_dir
        self.on_event = on_event
        self._lock = threading.Lock()

    def _get_provider(self, platform_name: str) -> BasePlatformProvider:
        if self._explicit_provider is not None:
            return self._explicit_provider
        with self._lock:
            if platform_name not in self._providers_cache:
                self._providers_cache[platform_name] = self.provider_registry.create(platform_name, self.settings)
            return self._providers_cache[platform_name]

    def _log(self, job: BatchJobResult, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            job.logs.append(f"[{ts}] {msg}")
        if self.on_event:
            self.on_event(job)

    def run_from_text(
        self,
        raw_targets_text: str,
        select_indices: Optional[Tuple[int, ...]] = None,
        job: Optional[BatchJobResult] = None,
    ) -> BatchJobResult:
        parsed = self.provider_registry.extract_targets(raw_targets_text, default_selection=select_indices)
        return self.run_targets(parsed, job=job)

    def run_targets(self, parsed_targets: List[InputTarget], job: Optional[BatchJobResult] = None) -> BatchJobResult:
        if job is None:
            job = BatchJobResult(job_id=uuid.uuid4().hex[:10])

        work_units: List[Dict[str, Any]] = []
        grouped_media: Dict[Tuple[str, str], List[MediaAsset]] = {}

        for t in parsed_targets:
            if t.kind in ("post", "local_dir"):
                work_units.append({"kind": t.kind, "target": t})
            elif t.kind == "media" and t.media is not None:
                g_key = (t.platform, t.media.author_id_hint or "direct")
                grouped_media.setdefault(g_key, []).append(t.media)

        for (plat, uid_key), assets in grouped_media.items():
            label = f"直链媒体组 ({len(assets)} 项, ID={uid_key})"
            work_units.append(
                {"kind": "media_group", "platform": plat, "uid_key": uid_key, "assets": assets, "label": label}
            )

        with self._lock:
            job.total_targets = len(work_units)
            job.targets = [
                TargetOutcome(
                    target_input=(
                        u["label"]
                        if u["kind"] == "media_group"
                        else (
                            f"{u['target'].raw_input} [选图 #{format_index_selection(u['target'].selected_indices)}]"
                            if u["target"].selected_indices
                            else u["target"].raw_input
                        )
                    ),
                    kind=u["kind"],
                    selected_spec=(
                        format_index_selection(u["target"].selected_indices)
                        if (u["kind"] != "media_group" and u["target"].selected_indices)
                        else "all"
                    ),
                )
                for u in work_units
            ]

        if not work_units:
            job.status = "failed"
            job.finished_at = time.time()
            self._log(job, "未检测到有效目标链接或本地目录。")
            return job

        self._log(job, f"开始处理队列：共 {len(work_units)} 个单元（并发数={self.settings.execution.max_workers}）")
        if self.settings.model_inpaint.enabled:
            from .ai_backends import resolve_model_status
            ms = resolve_model_status(self.settings.model_inpaint)
            tag_pf = "AI 模型已就绪" if ms["ready"] else "AI 模型提示"
            self._log(job, f"[{tag_pf}] {ms['status_hint']}")

        def _exec_unit(idx: int, unit: Dict[str, Any]) -> None:
            outcome = job.targets[idx]
            with self._lock:
                outcome.status = "running"
            if self.on_event:
                self.on_event(job)

            try:
                if unit["kind"] == "post":
                    tgt: InputTarget = unit["target"]
                    prov = self._get_provider(tgt.platform)
                    assert tgt.post_id is not None
                    sel_desc = f"（仅选第 {format_index_selection(tgt.selected_indices)} 张）" if tgt.selected_indices else "（全部图片）"
                    self._log(job, f"正在获取帖子详情: {tgt.raw_input} {sel_desc}")
                    entity = prov.fetch_post_entity(tgt.post_id)
                    self._archive_entity(
                        entity,
                        prov,
                        outcome,
                        job,
                        save_post_txt=True,
                        selected_indices=tgt.selected_indices,
                    )
                elif unit["kind"] == "media_group":
                    prov = self._get_provider(unit["platform"])
                    now_cn = datetime.now(CN_TZ)
                    assets: List[MediaAsset] = unit["assets"]
                    short = assets[0].asset_id[:10] if assets else "direct"
                    entity = PostEntity(
                        platform=unit["platform"],
                        post_id=short,
                        short_id=short,
                        author=f"uid_{unit['uid_key']}" if unit["uid_key"] != "direct" else "direct",
                        author_id=unit["uid_key"],
                        date=now_cn.strftime("%Y-%m-%d"),
                        datetime_compact=now_cn.strftime("%Y%m%d_%H%M%S"),
                        created_at_str=now_cn.strftime("%Y-%m-%d %H:%M:%S %z"),
                        text_full="",
                        tags=["直链图集"],
                        media_items=assets,
                    )
                    self._archive_entity(entity, prov, outcome, job, save_post_txt=False, selected_indices=None)
                elif unit["kind"] == "local_dir":
                    tgt_local: InputTarget = unit["target"]
                    self._process_local_dir(
                        tgt_local.raw_input, outcome, job, selected_indices=tgt_local.selected_indices
                    )

                with self._lock:
                    outcome.status = "completed" if not outcome.error else "failed"
                    job.done_targets += 1
            except Exception as exc:
                with self._lock:
                    outcome.status = "failed"
                    outcome.error = str(exc)
                    job.done_targets += 1
                self._log(job, f"[失败] {outcome.target_input}: {exc}")

            if self.on_event:
                self.on_event(job)

        workers = min(self.settings.execution.max_workers, len(work_units))
        if workers <= 1:
            for idx, u in enumerate(work_units):
                _exec_unit(idx, u)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_exec_unit, idx, u) for idx, u in enumerate(work_units)]
                concurrent.futures.wait(futs)

        any_failed = any(t.status == "failed" for t in job.targets)
        all_failed = all(t.status == "failed" for t in job.targets)
        job.status = "failed" if all_failed else ("completed_with_errors" if any_failed else "completed")
        job.finished_at = time.time()
        self._log(job, f"任务队列结束：状态={job.status}，总耗时 {job.finished_at - job.created_at:.1f}s")
        return job

    def _archive_entity(
        self,
        entity: PostEntity,
        provider: BasePlatformProvider,
        outcome: TargetOutcome,
        job: BatchJobResult,
        save_post_txt: bool,
        selected_indices: Optional[Tuple[int, ...]] = None,
    ) -> None:
        source_total = len(entity.media_items)
        all_indexed: List[Tuple[int, MediaAsset]] = list(enumerate(entity.media_items, start=1))

        if selected_indices:
            sel_set = set(selected_indices)
            chosen_pairs = [(orig_idx, asset) for orig_idx, asset in all_indexed if orig_idx in sel_set]
            out_of_range = sorted(i for i in sel_set if i > source_total)
            if out_of_range and source_total > 0:
                self._log(job, f"  [提示] 序号 {out_of_range} 超出原帖总图数 ({source_total} 张)，已自动忽略")
            if source_total > 0 and not chosen_pairs:
                raise ValueError(f"所选图片序号 {list(selected_indices)} 超出原帖总图数（共 {source_total} 张）")
        else:
            chosen_pairs = all_indexed

        album_dir = resolve_album_directory(entity, self.settings, custom_album_dir=self.custom_album_dir)
        album_dir.mkdir(parents=True, exist_ok=True)

        raw_dir = album_dir / self.settings.cleanup.raw_dir_name
        low_dir = album_dir / self.settings.cleanup.low_dir_name

        with self._lock:
            outcome.author = entity.author
            outcome.author_id = entity.author_id
            outcome.album_dir = str(album_dir)
            outcome.source_total_images = source_total
            outcome.total_images = len(chosen_pairs)

        if chosen_pairs:
            raw_dir.mkdir(parents=True, exist_ok=True)
            low_dir.mkdir(parents=True, exist_ok=True)

        allocated: Set[str] = set()
        final_filenames: List[str] = []
        all_ok = True

        # 关键设计：orig_idx 始终使用该图在原帖中的 1-based 真实序号（例如只选第 3 张，则命名为 Image_03_...）
        for step_pos, (orig_idx, asset) in enumerate(chosen_pairs, start=1):
            out_name = format_ordered_filename(entity, orig_idx, asset, self.settings, allocated, album_dir)
            final_filenames.append(out_name)

            temp_name = f"{orig_idx:02d}_{asset.asset_id}.{asset.ext}"
            raw_path = raw_dir / temp_name
            ref_path = low_dir / temp_name
            out_path = album_dir / out_name

            try:
                provider.download_file(asset.primary_url, str(raw_path))
            except Exception as exc:
                all_ok = False
                with self._lock:
                    outcome.images.append(MediaOutcome(orig_idx, asset.asset_id, out_name, "failed", message=str(exc)))
                    outcome.done_images += 1
                self._log(job, f"  [原图下载失败] #{orig_idx} {asset.asset_id}: {exc}")
                continue

            actual_ref: Optional[Path] = None
            if asset.reference_url:
                try:
                    provider.download_file(asset.reference_url, str(ref_path))
                    actual_ref = ref_path
                except ProviderError:
                    actual_ref = None

            try:
                processor = self.processor_registry.get(asset.kind)
                res = processor.process(asset, raw_path, actual_ref, out_path, self.settings)
                with self._lock:
                    outcome.images.append(
                        MediaOutcome(
                            index=orig_idx,
                            asset_id=asset.asset_id,
                            output_file=out_name,
                            status=res.status,
                            stroke_radii=res.stroke_radii,
                            modified_pixels=res.modified_pixels,
                            elapsed_ms=res.elapsed_ms,
                            message=res.message,
                        )
                    )
                    outcome.done_images += 1
                if res.status == "restored":
                    extra = f" · {res.message}" if res.message else ""
                    self._log(
                        job,
                        f"  [{step_pos}/{len(chosen_pairs)} · 原帖#{orig_idx}] {out_name} 完成 ({res.elapsed_ms:.0f}ms{extra})",
                    )
            except Exception as exc:
                all_ok = False
                with self._lock:
                    outcome.images.append(MediaOutcome(orig_idx, asset.asset_id, out_name, "failed", message=str(exc)))
                    outcome.done_images += 1
                self._log(job, f"  [处理失败] {out_name}: {exc}")

            if self.on_event:
                self.on_event(job)

        if self.settings.post_text.enabled and save_post_txt:
            txt_path = resolve_post_text_path(album_dir, entity, self.settings)
            if txt_path is not None:
                txt_path.parent.mkdir(parents=True, exist_ok=True)
                txt_path.write_text(render_post_text_content(entity, final_filenames), encoding="utf-8")
                with self._lock:
                    outcome.text_file = str(txt_path)

        if self.settings.cleanup.delete_temp_dirs and all_ok:
            shutil.rmtree(raw_dir, ignore_errors=True)
            shutil.rmtree(low_dir, ignore_errors=True)
            with self._lock:
                outcome.temp_cleaned = True

        if not all_ok:
            outcome.error = "部分文件下载或处理失败，已保留临时目录以便排查"

    def _process_local_dir(
        self,
        local_dir_str: str,
        outcome: TargetOutcome,
        job: BatchJobResult,
        selected_indices: Optional[Tuple[int, ...]] = None,
    ) -> None:
        album_dir = Path(local_dir_str).expanduser().resolve()
        raw_dir = album_dir / self.settings.cleanup.raw_dir_name
        low_dir = album_dir / self.settings.cleanup.low_dir_name
        if not raw_dir.is_dir() or not low_dir.is_dir():
            raise FileNotFoundError(
                f"本地目录 {album_dir} 下需包含 '{self.settings.cleanup.raw_dir_name}/' 与 '{self.settings.cleanup.low_dir_name}/'"
            )

        raw_files = sorted(Path(p) for p in glob.glob(str(raw_dir / "*.*")) if os.path.isfile(p))
        all_indexed = list(enumerate(raw_files, start=1))
        if selected_indices:
            sel_set = set(selected_indices)
            chosen_pairs = [(idx, rf) for idx, rf in all_indexed if idx in sel_set]
        else:
            chosen_pairs = all_indexed

        now_cn = datetime.now(CN_TZ)
        entity = PostEntity(
            platform="local",
            post_id=sanitize_segment(album_dir.name, 16),
            short_id=sanitize_segment(album_dir.name, 16),
            author="local",
            author_id="local",
            date=now_cn.strftime("%Y-%m-%d"),
            datetime_compact=now_cn.strftime("%Y%m%d_%H%M%S"),
            created_at_str=now_cn.strftime("%Y-%m-%d %H:%M:%S %z"),
            text_full="",
            tags=[sanitize_segment(album_dir.name, 20)],
        )

        with self._lock:
            outcome.album_dir = str(album_dir)
            outcome.source_total_images = len(raw_files)
            outcome.total_images = len(chosen_pairs)

        allocated: Set[str] = set()
        all_ok = True
        for orig_idx, rf in chosen_pairs:
            lf = low_dir / rf.name
            ext = rf.suffix.lstrip(".").lower() or "jpg"
            kind = MediaKind.ANIMATED_IMAGE if ext == "gif" else MediaKind.STATIC_IMAGE
            asset = MediaAsset(asset_id=rf.stem, ext=ext, kind=kind)
            out_name = format_ordered_filename(entity, orig_idx, asset, self.settings, allocated, album_dir)
            out_path = album_dir / out_name

            try:
                processor = self.processor_registry.get(asset.kind)
                res = processor.process(asset, rf, lf if lf.is_file() else None, out_path, self.settings)
                with self._lock:
                    outcome.images.append(
                        MediaOutcome(
                            orig_idx,
                            rf.stem,
                            out_name,
                            res.status,
                            res.stroke_radii,
                            res.modified_pixels,
                            res.elapsed_ms,
                            res.message,
                        )
                    )
                    outcome.done_images += 1
            except Exception as exc:
                all_ok = False
                with self._lock:
                    outcome.images.append(MediaOutcome(orig_idx, rf.stem, out_name, "failed", message=str(exc)))
                    outcome.done_images += 1

        if self.settings.cleanup.delete_temp_dirs and all_ok:
            shutil.rmtree(raw_dir, ignore_errors=True)
            shutil.rmtree(low_dir, ignore_errors=True)
            with self._lock:
                outcome.temp_cleaned = True
