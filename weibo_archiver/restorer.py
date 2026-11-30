# -*- coding: utf-8 -*-
"""
weibo_archiver/restorer.py
双图去水印核心算法模块（零业务与路径规则耦合）。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class RegionInfo:
    box: Tuple[int, int, int, int]
    stroke_radius: float
    modified_pixels: int


@dataclass
class RestoreStats:
    scale: float
    modified_pixels: int
    elapsed_ms: float
    regions: List[RegionInfo] = field(default_factory=list)


def _read_image(path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    with Image.open(path) as pil_im:
        meta = {"icc_profile": pil_im.info.get("icc_profile"), "exif": pil_im.info.get("exif")}
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法解码图像文件: {path}")
    return img, meta


def _write_image(path: str, bgr: np.ndarray, meta: Dict[str, Any], jpeg_quality: int = 98) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1].lower() or ".jpg"
    pil_out = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    kwargs: Dict[str, Any] = {k: v for k, v in meta.items() if v}
    if ext in (".jpg", ".jpeg"):
        pil_out.save(path, format="JPEG", quality=jpeg_quality, subsampling=0, optimize=True, **kwargs)
    elif ext == ".png":
        pil_out.save(path, format="PNG", **kwargs)
    elif ext == ".webp":
        pil_out.save(path, format="WEBP", quality=jpeg_quality, **kwargs)
    else:
        pil_out.save(path, **kwargs)


def _merge_boxes(boxes: List[Tuple[int, int, int, int]], margin: int) -> List[Tuple[int, int, int, int]]:
    work = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        nxt: List[Tuple[int, int, int, int]] = []
        used = [False] * len(work)
        for i, (y0, y1, x0, x1) in enumerate(work):
            if used[i]:
                continue
            for j in range(i + 1, len(work)):
                if used[j]:
                    continue
                by0, by1, bx0, bx1 = work[j]
                if not (y1 + margin < by0 or by1 + margin < y0 or x1 + margin < bx0 or bx1 + margin < x0):
                    y0, y1, x0, x1 = min(y0, by0), max(y1, by1), min(x0, bx0), max(x1, bx1)
                    used[j] = changed = True
            nxt.append((y0, y1, x0, x1))
        work = [list(b) for b in nxt]
    return [tuple(b) for b in work]


def _locate_regions(hr: np.ndarray, lr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    H, W = hr.shape[:2]
    hl, wl = lr.shape[:2]
    sx, sy = W / float(wl), H / float(hl)

    hr_s = cv2.resize(hr, (wl, hl), interpolation=cv2.INTER_AREA).astype(np.float32)
    lr_f = lr.astype(np.float32)
    gh, gl = cv2.cvtColor(hr_s, cv2.COLOR_BGR2GRAY), cv2.cvtColor(lr_f, cv2.COLOR_BGR2GRAY)

    if wl >= 16 and hl >= 16:
        (dx, dy), _ = cv2.phaseCorrelate(gl, gh, window=cv2.createHanningWindow((wl, hl), cv2.CV_32F))
        if 0.02 < np.hypot(dx, dy) < 3.0:
            cand = cv2.warpAffine(lr_f, np.float32([[1, 0, dx], [0, 1, dy]]), (wl, hl),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if np.percentile(np.abs(hr_s - cand), 85) < np.percentile(np.abs(hr_s - lr_f), 85) - 0.05:
                lr_f = cand
                gl = cv2.cvtColor(lr_f, cv2.COLOR_BGR2GRAY)

    raw_d = np.max(np.abs(hr_s - lr_f), axis=2)
    bg = raw_d < np.percentile(raw_d, 70)
    if np.sum(bg) > 500:
        for c in range(3):
            lr_f[:, :, c] += float(np.median(hr_s[:, :, c][bg] - lr_f[:, :, c][bg]))
        lr_f = np.clip(lr_f, 0.0, 255.0)

    dc_flux = np.max(np.abs(cv2.GaussianBlur(hr_s, (0, 0), 2.0) - cv2.GaussianBlur(lr_f, (0, 0), 2.0)), axis=2)

    gh_s, gl_s = cv2.GaussianBlur(gh, (0, 0), 0.8), cv2.GaussianBlur(gl, (0, 0), 0.8)
    gxh, gyh = cv2.Sobel(gh_s, cv2.CV_32F, 1, 0, ksize=3) * 0.25, cv2.Sobel(gh_s, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gxl, gyl = cv2.Sobel(gl_s, cv2.CV_32F, 1, 0, ksize=3) * 0.25, cv2.Sobel(gl_s, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    norm_l2 = gxl * gxl + gyl * gyl + 1e-4
    c_opt = np.clip((gxh * gxl + gyh * gyl) / norm_l2, 0.60, 1.60)
    orth = np.hypot(gxh - c_opt * gxl, gyh - c_opt * gyl)
    excl = cv2.GaussianBlur(np.maximum(0.0, orth - 0.30 * cv2.dilate(np.sqrt(norm_l2), np.ones((3, 3), np.uint8)) - 3.0), (0, 0), 1.4)

    sal = np.maximum(dc_flux, excl * 1.25)
    med = float(np.median(sal))
    mad = float(np.median(np.abs(sal - med))) * 1.4826 + 1e-5
    t_core, t_grow = max(15.5, med + 8.2 * mad), max(8.0, med + 4.5 * mad)

    nc, lc, sc, _ = cv2.connectedComponentsWithStats((sal >= t_core).astype(np.uint8))
    valid = np.zeros((hl, wl), dtype=np.uint8)
    heights: List[int] = []
    for i in range(1, nc):
        if sc[i, cv2.CC_STAT_AREA] >= 4 and sal[lc == i].max() >= max(19.5, med + 9.8 * mad):
            valid[lc == i] = 255
            heights.append(int(sc[i, cv2.CC_STAT_HEIGHT]))
    if not heights:
        return []

    grow = (sal >= t_grow).astype(np.uint8)
    mr = int(np.clip(round(0.55 * float(np.median(heights)) + 4.0), 6, max(12, min(wl, hl) // 8)))
    _, lm, _, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(grow, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mr + 1, 2 * mr + 1)))
    )

    boxes: List[Tuple[int, int, int, int]] = []
    for lbl in sorted(set(np.unique(lm[valid > 0])) - {0}):
        ys, xs = np.where((lm == lbl) & (grow > 0))
        if len(ys):
            ly0, ly1, lx0, lx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            pad = max(10, int(round(0.35 * min(ly1 - ly0, lx1 - lx0) + 8)))
            boxes.append((
                max(0, int(np.floor((ly0 - pad) * sy))), min(H, int(np.ceil((ly1 + pad) * sy))),
                max(0, int(np.floor((lx0 - pad) * sx))), min(W, int(np.ceil((lx1 + pad) * sx))),
            ))
    return _merge_boxes(boxes, margin=int(round(12 * max(sx, sy))))


def _deconvolve_patch(lr_sub: np.ndarray, M_up: np.ndarray, pw: int, ph: int, scale: float) -> np.ndarray:
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    cur = cv2.warpAffine(lr_sub, M_up, (pw, ph), flags=interp, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    if scale <= 1.15:
        return cur
    M_inv = cv2.invertAffineTransform(M_up)
    sh, sw = lr_sub.shape[:2]
    lr_f = lr_sub.astype(np.float32)
    for _ in range(2):
        sim = cv2.warpAffine(cv2.GaussianBlur(cur, (0, 0), 0.42 * scale), M_inv, (sw, sh),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        err = lr_f - sim
        err[0, :] = err[-1, :] = err[:, 0] = err[:, -1] = 0.0
        cur = np.clip(cur + 0.30 * cv2.warpAffine(err, M_up, (pw, ph), flags=cv2.INTER_CUBIC), 0.0, 255.0)
    return cur


def _restore_region(
    hr_patch: np.ndarray, lr_img: np.ndarray, box: Tuple[int, int, int, int], full_hw: Tuple[int, int]
) -> Tuple[np.ndarray, int, float]:
    H, W = full_hw
    hl, wl = lr_img.shape[:2]
    sx, sy = W / float(wl), H / float(hl)
    scale = max(sx, sy)
    py0, py1, px0, px1 = box
    ph, pw = py1 - py0, px1 - px0
    hr_f = hr_patch.astype(np.float32)

    ly0, ly1 = max(0, int(np.floor(py0 / sy)) - 4), min(hl, int(np.ceil(py1 / sy)) + 4)
    lx0, lx1 = max(0, int(np.floor(px0 / sx)) - 4), min(wl, int(np.ceil(px1 / sx)) + 4)
    lr_sub = lr_img[ly0:ly1, lx0:lx1]
    M_up = np.float32([[sx, 0.0, lx0 * sx - px0], [0.0, sy, ly0 * sy - py0]])

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    lr_init = cv2.warpAffine(lr_sub, M_up, (pw, ph), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    if pw >= 16 and ph >= 16:
        gh = cv2.cvtColor(hr_patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gl = cv2.cvtColor(lr_init, cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(gl, gh, window=cv2.createHanningWindow((pw, ph), cv2.CV_32F))
        if 0.015 < np.hypot(dx, dy) < 6.0:
            M_cand = M_up.copy()
            M_cand[0, 2] += dx
            M_cand[1, 2] += dy
            cand = cv2.warpAffine(lr_sub, M_cand, (pw, ph), flags=interp, borderMode=cv2.BORDER_REPLICATE)
            if np.percentile(np.abs(hr_f - cand.astype(np.float32)), 65) < np.percentile(np.abs(hr_f - lr_init.astype(np.float32)), 65) - 0.03:
                M_up = M_cand

    lr_up = _deconvolve_patch(lr_sub, M_up, pw, ph, scale)
    hr_lp = (
        cv2.resize(cv2.resize(hr_patch, (max(4, int(round(pw / sx))), max(4, int(round(ph / sy)))),
                              interpolation=cv2.INTER_AREA), (pw, ph), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
        if scale > 1.08 else hr_f
    )

    sm_d = np.max(np.abs(cv2.GaussianBlur(hr_lp, (0, 0), max(1.4, scale)) - cv2.GaussianBlur(lr_up, (0, 0), max(1.4, scale))), axis=2)
    clean_bg = sm_d < max(5.5, np.percentile(sm_d, 40))
    if np.sum(clean_bg) > 120:
        for c in range(3):
            mh, sh = float(hr_lp[:, :, c][clean_bg].mean()), float(hr_lp[:, :, c][clean_bg].std()) + 1e-5
            ml, sl = float(lr_up[:, :, c][clean_bg].mean()), float(lr_up[:, :, c][clean_bg].std()) + 1e-5
            lr_up[:, :, c] = (lr_up[:, :, c] - ml) * np.clip(sh / sl, 0.90, 1.10) + mh
        lr_up = np.clip(lr_up, 0.0, 255.0)

    gl_up = (0.114 * lr_up[:, :, 0] + 0.587 * lr_up[:, :, 1] + 0.299 * lr_up[:, :, 2]).astype(np.float32)
    grad_l = np.hypot(cv2.Sobel(gl_up, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gl_up, cv2.CV_32F, 0, 1, ksize=3)) * 0.25

    abs_d = np.max(np.abs(hr_lp - lr_up), axis=2)
    dc_sh = np.max(cv2.GaussianBlur(lr_up - hr_lp, (0, 0), max(1.5, 0.9 * scale)), axis=2)
    hi_sh = np.where(gl_up > 205.0, np.maximum(np.max(lr_up - hr_f, axis=2) * 0.85, dc_sh * 1.35), 0.0)

    gh_p = cv2.cvtColor(np.clip(hr_lp, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gxh, gyh = cv2.Sobel(gh_p, cv2.CV_32F, 1, 0, ksize=3) * 0.25, cv2.Sobel(gh_p, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gxl, gyl = cv2.Sobel(gl_up, cv2.CV_32F, 1, 0, ksize=3) * 0.25, cv2.Sobel(gl_up, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    cp = np.clip((gxh * gxl + gyh * gyl) / (gxl * gxl + gyl * gyl + 1e-4), 0.60, 1.60)
    orth_p = np.maximum(0.0, np.hypot(gxh - cp * gxl, gyh - cp * gyl) - 0.30 * grad_l - 2.5)

    raw_det = np.maximum(np.maximum(abs_d, hi_sh), orth_p * 0.90)
    seed_det = np.maximum(np.maximum(0.0, abs_d - 0.35 * grad_l), np.maximum(dc_sh * 1.25, orth_p * 0.85))

    bg_v = seed_det[clean_bg] if np.sum(clean_bg) > 80 else seed_det.ravel()
    med = float(np.median(bg_v))
    gate = med + 4.5 * (float(np.median(np.abs(bg_v - med))) * 1.4826 + 1e-5)
    eff_min = float(np.clip(max(7.0, gate), 7.0, 15.5))
    t_high = np.maximum(gate, eff_min + (max(21.0, eff_min + 10.0) - eff_min) * ((255.0 - gl_up) / 255.0))

    ns, ls, ss, _ = cv2.connectedComponentsWithStats((seed_det >= t_high).astype(np.uint8))
    seeds = np.zeros((ph, pw), dtype=np.uint8)
    min_a = max(4, int(round(scale * 1.2)))
    for i in range(1, ns):
        if ss[i, cv2.CC_STAT_AREA] >= min_a:
            seeds[ls == i] = 255
    if not np.any(seeds):
        return hr_patch.copy(), 0, 0.0

    sharp_s = (((np.max(np.abs(hr_f - lr_up), axis=2) - 0.45 * grad_l) >= t_high) & (seeds > 0)).astype(np.uint8) * 255
    ref_s = sharp_s if np.sum(sharp_s > 0) >= 12 else seeds
    d_in = cv2.distanceTransform(ref_s, cv2.DIST_L2, 5)
    ridges = d_in[(d_in >= cv2.dilate(d_in, np.ones((3, 3), np.uint8)) - 1e-4) & (ref_s > 0)]
    r_stroke = float(np.percentile(ridges if ridges.size else d_in[ref_s > 0], 80))

    sh_r = int(np.clip(round(2.0 * r_stroke + 2.5), 4, max(8, min(ph, pw) // 3)))
    vic = cv2.dilate(seeds, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sh_r + 1, 2 * sh_r + 1)))
    bg_out = raw_det[vic == 0]
    t_low = float(max(3.2, (np.percentile(bg_out, 90) if bg_out.size > 50 else 4.0) * 1.12))

    _, lc, _, _ = cv2.connectedComponentsWithStats(((raw_det >= t_low) & (vic > 0)).astype(np.uint8))
    hyst = seeds.copy()
    for lb in set(np.unique(lc[seeds > 0])) - {0}:
        hyst[lc == lb] = 255

    cl_r = int(np.clip(round(0.85 * r_stroke), 1, 14))
    hyst = cv2.morphologyEx(hyst, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cl_r + 1, 2 * cl_r + 1)))
    pad_r = int(np.clip(round(0.50 * r_stroke + 0.35 * scale + 1.0), 2, 20))
    core = cv2.dilate(hyst, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_r + 1, 2 * pad_r + 1)))

    feather = float(np.clip(0.70 * r_stroke + 1.1 * pad_r, 3.0, 26.0))
    d_out = cv2.distanceTransform(255 - core, cv2.DIST_L2, 5)
    alpha = np.clip(1.0 - d_out / feather, 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    if py0 > 0: alpha[:2, :] *= np.linspace(0.0, 1.0, 2)[:, None]
    if py1 < H: alpha[-2:, :] *= np.linspace(1.0, 0.0, 2)[:, None]
    if px0 > 0: alpha[:, :2] *= np.linspace(0.0, 1.0, 2)[None, :]
    if px1 < W: alpha[:, -2:] *= np.linspace(1.0, 0.0, 2)[None, :]

    if scale <= 1.12:
        recon = lr_up
    else:
        k3 = np.ones((3, 3), np.uint8)
        recon = np.clip(lr_up + 0.75 * (lr_up - cv2.GaussianBlur(lr_up, (0, 0), max(1.0, scale * 0.32))),
                        cv2.erode(lr_up, k3), cv2.dilate(lr_up, k3))
        ring = (d_out > 2.5) & (d_out < max(16.0, feather * 2.5))
        if np.sum(ring) > 60:
            hp_y = (cv2.cvtColor(hr_patch, cv2.COLOR_BGR2YCrCb).astype(np.float32)[:, :, 0]
                    - cv2.cvtColor(np.clip(hr_lp, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb).astype(np.float32)[:, :, 0])
            flat = ring & (grad_l < 8.0)
            g_std = float(np.std(hp_y[flat])) if np.sum(flat) > 30 else float(np.std(hp_y[ring])) * 0.30
            if g_std > 0.6:
                n_y = cv2.GaussianBlur(np.random.default_rng(2026).normal(0.0, 1.0, (ph, pw)).astype(np.float32), (3, 3), 0.6)
                n_y = n_y / (float(np.std(n_y)) + 1e-6) * (g_std * 0.70)
                ryc = cv2.cvtColor(np.clip(np.round(recon), 0, 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb).astype(np.float32)
                ryc[:, :, 0] = np.clip(ryc[:, :, 0] + n_y, 0.0, 255.0)
                recon = cv2.cvtColor(ryc.astype(np.uint8), cv2.COLOR_YCrCb2BGR).astype(np.float32)

    out = np.clip(np.round(alpha[:, :, None] * recon + (1.0 - alpha[:, :, None]) * hr_f), 0, 255).astype(np.uint8)
    return out, int(np.sum(alpha > 0.01)), round(r_stroke, 2)


def restore_array(hr_bgr: np.ndarray, lr_bgr: np.ndarray) -> Tuple[np.ndarray, RestoreStats]:
    t0 = time.perf_counter()
    H, W = hr_bgr.shape[:2]
    hl, wl = lr_bgr.shape[:2]
    scale = max(W / float(wl), H / float(hl))
    out = hr_bgr.copy()
    regions: List[RegionInfo] = []
    total_px = 0

    for box in _locate_regions(hr_bgr, lr_bgr):
        py0, py1, px0, px1 = box
        patch, mod_px, r_s = _restore_region(hr_bgr[py0:py1, px0:px1], lr_bgr, box, (H, W))
        out[py0:py1, px0:px1] = patch
        total_px += mod_px
        regions.append(RegionInfo(box=box, stroke_radius=r_s, modified_pixels=mod_px))

    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    return out, RestoreStats(scale=round(scale, 3), modified_pixels=total_px, elapsed_ms=elapsed, regions=regions)


def restore_image(raw_path: str, ref_path: str, out_path: str, jpeg_quality: int = 98) -> RestoreStats:
    hr_bgr, meta = _read_image(raw_path)
    lr_bgr, _ = _read_image(ref_path)
    out_bgr, stats = restore_array(hr_bgr, lr_bgr)
    _write_image(out_path, out_bgr, meta, jpeg_quality=jpeg_quality)
    return stats
