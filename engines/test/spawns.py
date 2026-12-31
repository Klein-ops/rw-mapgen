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
    """按默认奇偶分队选出生点：同队松散分布在同一片内陆，不排成排。

    硬条件：基地离海岸线留足距离、四周地形可走（山墙会被基地外围
    平整清掉，海不会），避免基地贴在沙嘴/岸边、出兵口正对海面。
    同队点围绕队首点用「最远点采样」散开：彼此拉开间距、各有资源
    圈，又不会散到全图；地形不够时逐级放宽，最后兜底保证不重合。
    """
    from scipy import ndimage as _ndi
    rng = random.Random(seed + 5171)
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

    # 同队目标间距：200x200 上约 28 格（旧版仅 11 格）；同队聚在半径
    # region_r0 的一片内陆里，用最远点采样散开，不排成排也不散满全图。
    m = min(w, h)
    sep_t = max(20, round(m * 0.145))
    region_r0 = max(sep_t * 1.7, m * 0.22)
    dw0 = max(10.0, m * 0.055)

    n_teams = 2 if players > 1 else 1
    team_of = [i % 2 for i in range(players)]
    if players <= 2:
        hints = [(w * 0.24, h * 0.76), (w * 0.76, h * 0.24)]
        zones = [(xx <= w * 0.68) & (yy >= h * 0.32),
                 (xx >= w * 0.32) & (yy <= h * 0.68)]
    else:
        # 两队各占左右半区，中间留一道缓冲带：最近的邻居一定是队友，
        # 不会出现敌队基地比队友还近的开局贴脸。
        gap = max(3.0, min(sep_t * 0.45, m * 0.045))
        hints = [(w * 0.24, h * 0.5), (w * 0.76, h * 0.5)]
        zones = [xx < w * 0.5 - gap, xx >= w * 0.5 + gap]

    qcap = float(m * 0.18)
    q = (np.minimum(dist_water, qcap) * 1.2
         + np.minimum(dist_wall, qcap) * 0.6
         - np.where(mtn_core, 2.0, 0.0))
    qnorm = np.clip(q / (qcap * 1.8), 0.0, 1.0)

    def attempt(ok, sep_floor, region_r, cross_floor):
        all_pts = []            # (x, y, team)
        team_pts = {}
        # 成片候选密度：首点优先选队友也放得下的一片陆地，而不是
        # 一个孤立小碎块（否则第二个人就没地方站）。
        dense = _ndi.uniform_filter(ok.astype(np.float32),
                                    size=2 * int(region_r) + 1,
                                    mode="constant")
        for t in range(n_teams):
            cnt = sum(1 for v in team_of if v == t)
            if cnt == 0:
                continue
            zone = ok & zones[t]
            ys, xs = np.nonzero(zone)
            if len(xs) < cnt:
                return None
            # 首点候选：质量、成片密度、靠队伍区域中心、随机扰动。
            far_enough = np.ones(len(xs), dtype=bool)
            for ex, ey, et in all_pts:
                far_enough &= np.hypot(xs - ex, ys - ey) >= (
                    cross_floor if et != t else sep_floor)
            if not far_enough.any():
                return None
            d_hint = np.hypot(xs - hints[t][0], ys - hints[t][1])
            base_sc = (qnorm[ys, xs] * 8.0 + dense[ys, xs] * 30.0
                       + edge_pref[ys, xs] - d_hint * 0.25
                       + np.array([rng.random() for _ in xs]) * 4.0)
            base_sc[~far_enough] = -1e9
            order = np.argsort(-base_sc)
            placed = None
            best_layout = -1e18
            # 同一档里多试几个起点，选「队友间距拉得最开」的布局；这样
            # 小图/碎地形不会因为首点落在小片空地里就把队友挤在一起。
            tried = []
            for k in order:
                if base_sc[k] <= -1e8 or len(tried) >= 14:
                    break
                p0 = (int(xs[k]), int(ys[k]))
                if any(abs(p0[0] - q[0]) < sep_floor and
                       abs(p0[1] - q[1]) < sep_floor for q in tried):
                    continue
                tried.append(p0)
                pts = [p0]
                cur = all_pts + [(p0[0], p0[1], t)]
                good = True
                while len(pts) < cnt:
                    avail = np.hypot(xs - p0[0], ys - p0[1]) <= region_r
                    mind = np.full(len(xs), float(region_r), dtype=np.float32)
                    for ex, ey, et in cur:
                        d = np.hypot(xs - ex, ys - ey)
                        mind = np.minimum(mind, d)
                        req = cross_floor if et != t else sep_floor
                        avail &= d >= req
                    if not avail.any():
                        good = False
                        break
                    idx = np.nonzero(avail)[0]
                    sc = mind[idx].astype(np.float64) * 1.0
                    sc += qnorm[ys[idx], xs[idx]] * 8.0
                    sc += edge_pref[ys[idx], xs[idx]]
                    sc += np.array([rng.random() for _ in idx]) * 4.0
                    k2 = idx[int(np.argmax(sc))]
                    p = (int(xs[k2]), int(ys[k2]))
                    pts.append(p)
                    cur.append((p[0], p[1], t))
                if not good:
                    continue
                if cnt > 1:
                    min_pair = min(
                        math.hypot(a[0] - b[0], a[1] - b[1])
                        for j, a in enumerate(pts) for b in pts[j + 1:])
                else:
                    min_pair = float(region_r)
                if t > 0 and len(all_pts) >= 2:
                    # 「最近的邻居必须是队友」：异队最近距离要大于同队
                    # 最小间距（含两队），否则玩家会把敌人当最近的邻座。
                    own_inter = min_pair
                    if team_pts.get(0):
                        p0s = team_pts[0]
                        if len(p0s) > 1:
                            own_inter = min(own_inter, min(
                                math.hypot(a[0] - b[0], a[1] - b[1])
                                for j, a in enumerate(p0s)
                                for b in p0s[j + 1:]))
                    cross_d = min(
                        math.hypot(a[0] - b, a[1] - c)
                        for a in pts for (b, c, _et) in all_pts)
                    if cross_d <= own_inter:
                        continue
                layout = min_pair + 0.05 * float(base_sc[k])
                if layout > best_layout:
                    best_layout = layout
                    placed = pts
                # 已经达到目标间距，不必继续试。
                if min_pair >= sep_t:
                    break
            if placed is None:
                return None
            for p in placed:
                all_pts.append((p[0], p[1], t))
            rng.shuffle(placed)
            team_pts[t] = placed
        out = []
        for i in range(players):
            out.append(team_pts[team_of[i]].pop(0))
        return out

    # 离海底线：基地圆盘半径 base_r 内不能进水，所以 dw 不放宽到
    # base_r + 1 以下；先扩大同队聚集范围保间距，最后才降离山距离。
    dw_min = max(6.0, base_r + 1.0)
    region_cap = min(max(region_r0 * 1.5, m * 0.30), m * 0.34)
    tiers = [
        # dw, wall, region_r, sep_floor, cross_floor
        (dw0, base_r + 1.5, region_r0,
         max(base_r + 4, round(sep_t * 0.66)), round(sep_t * 0.85)),
        (dw0, base_r + 1.0, min(region_cap, region_r0 * 1.45),
         max(base_r + 2, round(sep_t * 0.56)), round(sep_t * 0.78)),
        (max(dw_min, dw0 * 0.85), base_r + 0.5,
         min(region_cap, region_r0 * 1.85),
         max(base_r + 1, round(sep_t * 0.46)), round(sep_t * 0.70)),
        (max(dw_min, dw0 * 0.75), base_r * 0.85,
         min(region_cap, region_r0 * 2.25),
         max(base_r * 0.8, round(sep_t * 0.36)), round(sep_t * 0.64)),
        (dw_min, base_r * 0.6, region_cap,
         max(base_r * 0.5, round(sep_t * 0.28)), round(sep_t * 0.56)),
    ]
    spawns = None
    for dw, wall, region_r, sep_floor, cross_floor in tiers:
        land_ok = ((~mtn_core) & land_walk & (dist_water >= dw)
                   & (dist_wall >= wall))
        mtn_ok = mtn_core & spawn_allowed & (dist_wall >= base_r + 2.0)
        ok = inner & ((land_ok & spawn_allowed) | mtn_ok)
        cross_floor = (max(sep_floor * 2.0, m * 0.34)
                       if players <= 2 else cross_floor)
        spawns = attempt(ok, sep_floor, region_r, cross_floor)
        if os.environ.get("MAPGEN_DEBUG"):
            print("[spawn] ok=%d sep_floor=%s region_r=%.1f cross=%.1f -> %s"
                  % (int(ok.sum()), sep_floor, region_r, cross_floor,
                     "OK" if spawns is not None else "fail"))
        if spawns is not None:
            break

    if spawns is None:
        # 极端地形兜底：至少保证基地圆盘不进水、不出界，尽量拉开距离。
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
