import base64
import hashlib
import io
import math
import os
import random
import sys
import zlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .tiles import BLOCK_TYPES

from .terrain import WATER_TYPES


def pick_spawns(grid, w, h, players, seed, spawn_allowed, mtn_core,
                base_r):
    """混战出生点：不分队，所有出生点尽量等距分散。

    硬条件同常规版：基地离海岸线留足距离、四周地形可走。
    用多起点「最远点采样」生成布局：每次选离已选点最远的候选
    （附很小的地形质量偏好与随机扰动），再按「两两最小间距最大、
    各点最近邻距离最均匀」评分挑最优，避免扎堆、排成排或把某个
    玩家落在远处。
    """
    from scipy import ndimage as _ndi
    rng = random.Random(seed + 5171)
    npr = np.random.RandomState(seed + 5171)
    water = np.isin(grid, list(WATER_TYPES))
    land_walk = ~np.isin(grid, list(BLOCK_TYPES))
    walk = (land_walk | mtn_core) & spawn_allowed
    if not walk.any():
        walk = land_walk | mtn_core
    dist_water = _ndi.distance_transform_edt(~water)
    dist_wall = _ndi.distance_transform_edt(walk)
    yy, xx = np.mgrid[0:h, 0:w]
    edge = max(10, int(min(w, h) * 0.09))
    inner = ((xx >= edge) & (xx < w - edge)
             & (yy >= edge) & (yy < h - edge))
    edge_dist = np.minimum(
        np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    edge_pref = np.minimum(edge_dist, min(w, h) * 0.25).astype(np.float64) * 0.25

    m = min(w, h)
    qcap = float(m * 0.18)
    q = (np.minimum(dist_water, qcap) * 1.2
         + np.minimum(dist_wall, qcap) * 0.6
         - np.where(mtn_core, 2.0, 0.0))
    qnorm = np.clip(q / (qcap * 1.8), 0.0, 1.0)

    def eval_layout(pts):
        """返回 (综合分, 最小两两间距)；最小两两间距为主，最近邻极差为辅。"""
        n = len(pts)
        if n < 2:
            return float(m), float(m)
        nn = []
        for i in range(n):
            nn.append(min(
                math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
                for j in range(n) if j != i))
        min_d = min(nn)
        return min_d - 0.35 * (max(nn) - min_d), min_d

    def sample(ys, xs, qs, first):
        """从首点开始的最远点采样；返回坐标列表（候选不足则 None）。"""
        mind = np.hypot(xs - xs[first], ys - ys[first])
        mind[first] = -1.0
        chosen = [(int(xs[first]), int(ys[first]))]
        jit = m * 0.012
        while len(chosen) < players:
            avail = mind >= 0
            if not avail.any():
                return None
            # 距离主导（1 格 = 1 分）；质量分权重很小，只用于近等距点间
            # 微调；随机扰动打破规则排布（不会排成整齐的一排）。
            sc = mind + qs * (m * 0.015) + npr.rand(len(xs)) * jit
            sc[~avail] = -1e9
            k = int(np.argmax(sc))
            chosen.append((int(xs[k]), int(ys[k])))
            mind = np.minimum(mind, np.hypot(xs - xs[k], ys - ys[k]))
            mind[k] = -1.0
        return chosen

    def attempt_layout(ok):
        ys, xs = np.nonzero(ok)
        if len(xs) < players:
            return None, -1e18, 0.0
        qs = qnorm[ys, xs]
        # 首点候选：质量最好的若干点且彼此拉开，多起点选优避免运气差。
        base_sc = qs * 8.0 + edge_pref[ys, xs]
        order = np.argsort(-base_sc)
        tried = []
        best, best_sc, best_min = None, -1e18, 0.0
        for k in order:
            if len(tried) >= 12:
                break
            p0 = (xs[k], ys[k])
            if any(abs(p0[0] - t[0]) < m * 0.10 and
                   abs(p0[1] - t[1]) < m * 0.10 for t in tried):
                continue
            tried.append(p0)
            pts = sample(ys, xs, qs, k)
            if pts is None:
                continue
            sc, min_d = eval_layout(pts)
            if sc > best_sc:
                best, best_sc, best_min = pts, sc, min_d
        return best, best_sc, best_min

    dw_min = max(6.0, base_r + 1.0)
    dw0 = max(dw_min, m * 0.04)
    tiers = [
        (dw0, base_r + 1.0),
        (dw0, base_r + 0.6),
        (dw_min, base_r + 0.3),
        (dw_min, base_r * 0.8),
        (dw_min, base_r * 0.6),
        (max(4.0, base_r * 0.5), 2.0),
    ]
    best, best_score, best_min = None, -1e18, 0.0
    for dw, wall in tiers:
        land_ok = ((~mtn_core) & land_walk & (dist_water >= dw)
                   & (dist_wall >= wall))
        mtn_ok = mtn_core & spawn_allowed & (dist_wall >= base_r + 2.0)
        ok = inner & ((land_ok & spawn_allowed) | mtn_ok)
        cand, sc, min_d = attempt_layout(ok)
        if os.environ.get("MAPGEN_DEBUG"):
            print("[spawn] ok=%d dw=%.1f wall=%.1f -> min_d=%.1f"
                  % (int(ok.sum()), dw, wall, min_d))
        if cand is None:
            continue
        if sc > best_score:
            best, best_score, best_min = cand, sc, min_d
        # 目标间距按整幅地图陆地面积的均分估算；达到就不必再放宽条件。
        # 用全图而非当前候选面积，避免候选很窄时过早接受拥挤的布局。
        sep_target = 0.55 * math.sqrt(w * h * 0.45 / max(1, players))
        if best_min >= sep_target:
            break

    if best is not None:
        rng.shuffle(best)
        return best

    # 极端地形兜底：保证基地不进水、不出界，尽量拉开距离。
    ys, xs = np.nonzero(inner & walk & (dist_water >= dw_min))
    if not len(xs):
        ys, xs = np.nonzero(walk & (dist_water >= max(3.0, base_r * 0.5)))
    if not len(xs):
        ys, xs = np.nonzero(walk)
    if not len(xs):
        return [(w // 2, h // 2) for _ in range(players)]
    qs = qnorm[ys, xs].astype(np.float64)
    rnd = np.array([rng.random() for _ in xs])
    spawns = []
    for _ in range(players):
        sc = qs * 2.0 + rnd * 1.0
        if spawns:
            mind = np.full(len(xs), 1e9)
            for (ex, ey) in spawns:
                mind = np.minimum(mind, np.hypot(xs - ex, ys - ey))
            sc += np.minimum(mind, 40.0) * 0.08
            far = mind >= 1.5
            if far.any():
                sc[~far] = -1e9
        k = int(np.argmax(sc))
        spawns.append((int(xs[k]), int(ys[k])))
        rnd[k] = -1.0
    return spawns
