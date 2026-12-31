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

from . import tiles as _tiles

from .tiles import TYPE

from .terrain import MTN_TYPES, WATER_TYPES, noise_field


def place_resources(grid, spawns, seed, enterable=None, no_pool=None, density=1.0,
                    cluster_count=2, state=None):
    """在 Items 层摆放资源矿池。

    【分布原则】矿池不能"旱的旱死、涝的涝死"。这一版分三步：

      0) 资源争夺点：2x2 个矿池紧贴着摆成一个 6x6 的整块（矿池之间没有
         任何间隔，远看就是一坨富矿），位置必须远离所有出生点、避开地图
         正中，互相之间也拉开距离。簇里的矿池从总量里抽调，不是额外新增。
      1) 先给每个基地在半径内铺 2~3 个（间距由远到近逐点最大化，
         围着基地散开，不是全挤在基地一角）；
      2) 其余矿池用「最远点采样」：每放一个，就选当前离所有已有矿池
         最远的可放点。这是数学上最均匀的布点方式，天然填满每一块空白，
         包括【能走进去的山体内部】。

    官方一个矿池是 misc 图集 tile 0~8 拼成的 3x3 九宫格，只有中心 tile4
    带 res_pool 属性。
    """
    h, w = grid.shape
    rng = random.Random(seed + 9001)
    rs = np.random.RandomState(seed + 4242)
    items = np.zeros((h, w), dtype=np.uint32)

    tilebase = state.tilebase if state is not None else _tiles.TILESET_BASE
    misc_base = tilebase.get("misc")
    if misc_base is None:
        return items, 0, 0
    # 官方矿池 3x3：tile 0~8，行主序，中心 tile4 带 res_pool
    pool_gids = [misc_base + t for t in range(9)]

    from scipy import ndimage as _ndi

    water = np.isin(grid, list(WATER_TYPES))
    mtn = np.isin(grid, list(MTN_TYPES))
    # 可放矿的陆地：平地 + 能走进去的山体内部。山体内部只认 enterable，
    # 没门的山（实心障碍）内部永远不放矿——玩家根本拿不到。
    usable = (~water) & (~mtn)
    if enterable is not None:
        usable |= (enterable & mtn & ~water)
    if no_pool is not None:
        usable &= ~no_pool
    usable &= ~water

    # 3x3 矿池的中心点：要求整块 3x3 都可用
    center_ok = _ndi.binary_erosion(usable, structure=np.ones((3, 3), bool), border_value=0)

    # 出生点附近留白（矿池不能压基地）
    clear = max(5, int(min(w, h) * 0.045))
    blocked = np.zeros((h, w), dtype=bool)
    for sx, sy in spawns:
        y0, y1 = max(0, sy - clear), min(h, sy + clear + 1)
        x0, x1 = max(0, sx - clear), min(w, sx + clear + 1)
        blocked[y0:y1, x0:x1] = True

    # ---- 矿池总数：由「可到达的陆地总量」× 资源密度决定 ----
    # 【基准对齐官方】统计官方 40 张有矿的可联机地图：每千陆地格矿数中位
    # 0.93（25~75 分位 0.75~1.15），即约 1 个矿 / 1075 陆地格。
    # density=1.0（滑块标准位）= 官方中位密度；280x280 巨大图约 40 矿、
    # 200x200 约 20 矿、110x110 2p 约 6 矿，与官方同尺寸地图大差不差。
    # 滑块 0.5/0.75/1.0/1.25/1.5 线性增减矿数，不改投放算法。
    density = float(np.clip(density, 0.4, 1.8))
    land_cells = int(usable.sum())
    n_total = int(round(land_cells / 1075.0 * density))
    min_n = max(6, len(spawns) * 2)
    if density < 1.0:
        min_n = max(4, int(round(min_n * density)))
    max_n = int(round(150 * max(1.0, density)))
    n_total = int(np.clip(n_total, min_n, max_n))

    lbl, nl = _ndi.label(usable)
    sizes = np.bincount(lbl.ravel()) if nl else np.zeros(1, dtype=int)
    spawn_lbl = set()
    for sx, sy in spawns:
        if 0 <= sx < w and 0 <= sy < h and lbl[sy, sx] > 0:
            spawn_lbl.add(int(lbl[sy, sx]))
    # 能放矿的陆块：够大，或里面有基地，或就是"能进去的山体内部"
    ok_comp = np.zeros(nl + 1, dtype=bool)
    if enterable is not None and nl:
        for bid in np.unique(lbl[enterable & usable]):
            if bid > 0:
                ok_comp[int(bid)] = True
    for i in range(1, nl + 1):
        if sizes[i] >= 240 or i in spawn_lbl:
            ok_comp[i] = True

    viable = center_ok & ok_comp[lbl] & ~blocked

    pool_mask = np.zeros((h, w), dtype=bool)
    occupied = np.zeros((h, w), dtype=bool)
    centers = []

    def try_pool(cx, cy):
        if not viable[cy, cx] or occupied[cy, cx]:
            return False
        # 3x3 之外再留 1 格空地：九宫格紧贴时，两块矿区的边会连成一条
        # 连续的灌木带，远看就是"一坨变形的大矿"。用户原话"挨得太近了，
        # 都变形了"。这里把禁放区放到 5x5，矿池之间永远隔着一格草地。
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if 0 <= cy + dy < h and 0 <= cx + dx < w and occupied[cy + dy, cx + dx]:
                    return False
        t = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                items[cy + dy, cx + dx] = pool_gids[t]
                occupied[cy + dy, cx + dx] = True
                t += 1
        pool_mask[cy, cx] = True
        centers.append((cx, cy))
        return True

    def dist_map():
        # 每格到最近矿池中心的距离 —— 最远点采样的打分依据
        return _ndi.distance_transform_edt(~pool_mask)

    # ---- 0) 资源争夺点：4 矿池贴成 2x2 富矿块 ----
    # 从总量抽调、不新增：把散矿集中成一坨值得抢的地方，总量守恒。
    # 位置：远离出生点、避开正中、彼此拉开。
    # 矿池 3x3 只有中心 t4 是实心坑；中心距须=3（一格矿池尺寸）才能让
    # 四块九宫格完整贴合，拼成 6x6 富矿块；距 1 格会互相吃掉成"一根骨头"。
    n_cluster = int(np.clip(cluster_count, 0, 4))
    per_cluster = 4
    if n_cluster:
        # 先给每个基地留足 2 个散矿，剩下的才拿去做簇
        reserve = len(spawns) * 2 + 2
        n_cluster = min(n_cluster, max(0, (n_total - reserve) // per_cluster))
    placed_clusters = []
    _dbg = os.environ.get("MAPGEN_DEBUG")
    if _dbg:
        print("[dbg] n_total=%s reserve=%s n_cluster=%s" % (n_total, len(spawns) * 2 + 2, n_cluster))
    if n_cluster:
        yy, xx = np.mgrid[0:h, 0:w]
        far = np.full((h, w), 1e9, np.float32)
        for sx, sy in spawns:
            far = np.minimum(far, np.hypot(xx - sx, yy - sy).astype(np.float32))
        # 用户要求"必须远离出生点、不要放在地图正中"。26% 图宽在 200x200
        # 上就是 52 格，比一个基地的视野大得多，抢的时候要真的跑一段路。
        min_far = max(32.0, min(w, h) * 0.26)
        mid_r = min(w, h) * 0.16
        # 矿簇占 7x7（4 个 3x3 矿池 + 中间一格空隙），要求整块都能放矿。
        _ii = np.pad(usable.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        _s6 = np.zeros((h, w), np.int32)
        if h > 7 and w > 7:
            _s6[1:h - 6, 1:w - 6] = (_ii[7:h, 7:w] - _ii[:h - 7, 7:w]
                                     - _ii[7:h, :w - 7] + _ii[:h - 7, :w - 7])
        # 候选点基础条件：7x7 整块可放矿、不贴边
        cok_base = (_s6 == 49)
        cok_base[np.arange(h) < 1, :] = False
        cok_base[np.arange(h) > h - 5, :] = False
        cok_base[:, np.arange(w) < 1] = False
        cok_base[:, np.arange(w) > w - 5] = False
        cok_base &= ~_ndi.binary_dilation(blocked, structure=np.ones((7, 7), bool))
        edge = max(12, int(min(w, h) * 0.08))
        cok_base[:edge, :] = False
        cok_base[-edge:, :] = False
        cok_base[:, :edge] = False
        cok_base[:, -edge:] = False
        _mid_d = np.hypot(xx - w / 2.0, yy - h / 2.0)
        _tries = 0
        # 「远离出生点 + 避开地图正中」两个条件一起，在 10 人图上会把可用
        # 区挤成出生点之间一条很窄的缝，很多种子里 6x6 全平的候选直接为零，
        # 结果一个争夺点都放不出来（实测 clusters=0）。这里按档位逐级放宽：
        # 先按用户要求的严格距离找，找不到才退让，保证至少有 1 处。
        for _relax in (1.00, 0.85, 0.70, 0.55, 0.42):
            if len(placed_clusters) >= n_cluster:
                break
            _mf = max(32.0, min_far * _relax)   # 保底 32 格：太近就等于白送
            _mr = mid_r * _relax
            cok = cok_base & (far >= _mf) & (_mid_d >= _mr)
            while len(placed_clusters) < n_cluster and _tries < 400:
                _tries += 1
                if not cok.any():
                    break
                score = far.copy()
                for (px, py) in placed_clusters:
                    score = np.minimum(score, np.hypot(xx - px, yy - py) * 1.8)
                score[~cok] = -1e9
                k = int(np.argmax(score))
                cy, cx = divmod(k, w)
                # 4 个矿池中心排成 2x2，中心距 4 格：每个 3x3 矿池之间留
                # 一整格空隙。中心距 3 是"刚好贴合"，四块九宫格的边会共用
                # 一条线、中间的灌木和碎石叠在一起，看着像一块被压扁的矿。
                if (cy + 4 >= h or cx + 4 >= w
                        or not all(viable[cy + oy, cx + ox]
                                   for oy in (0, 4) for ox in (0, 4))):
                    cok[cy, cx] = False
                    continue
                _quad = ((cx, cy), (cx + 4, cy), (cx, cy + 4), (cx + 4, cy + 4))
                # 4 块 3x3 各自完整铺开，互不重叠（间距由上面的中心距保证）。
                for (pcx, pcy) in _quad:
                    for _dy in (-1, 0, 1):
                        for _dx in (-1, 0, 1):
                            items[pcy + _dy, pcx + _dx] = pool_gids[(_dy + 1) * 3 + (_dx + 1)]
                            occupied[pcy + _dy, pcx + _dx] = True
                for (pcx, pcy) in _quad:
                    pool_mask[pcy, pcx] = True
                    occupied[pcy, pcx] = True
                    centers.append((pcx, pcy))
                placed_clusters.append((cx + 2.0, cy + 2.0))
                # 簇外 3 格内不再放散矿，保持"一整块"的辨识度
                viable[max(0, cy - 4):cy + 10, max(0, cx - 4):cx + 10] = False
                # 同档位内把已占区域从候选里剔掉，下一轮直接找别的方向
                cok[max(0, cy - 8):cy + 9, max(0, cx - 8):cx + 9] = False

    # ---- 1) 基地配额：2~3 个，围着基地散开 ----
    per_spawn = 3 if n_total >= len(spawns) * 6 else 2
    for sx, sy in spawns:
        isl = int(lbl[sy, sx])
        if isl <= 0:
            continue
        r_in = clear + 2
        r_out = max(r_in + 7, int(min(w, h) * 0.15))
        y0, y1 = max(0, sy - r_out), min(h, sy + r_out + 1)
        x0, x1 = max(0, sx - r_out), min(w, sx + r_out + 1)
        sub = viable[y0:y1, x0:x1] & (lbl[y0:y1, x0:x1] == isl)
        ys, xs = np.nonzero(sub)
        placed = 0
        if len(xs):
            d2s = np.hypot(xs + x0 - sx, ys + y0 - sy)
            alive = np.ones(len(xs), dtype=bool)
            for _ in range(per_spawn):
                if not alive.any():
                    break
                dp = dist_map()[ys + y0, xs + x0]
                # 离已有矿越远越好，同时略微偏好靠近基地（开局别跑太远）
                score = np.where(alive, dp - 0.30 * d2s, -1e9)
                score[(d2s < r_in) | (d2s > r_out)] = -1e9
                k = int(np.argmax(score))
                if score[k] <= -1e8:
                    break
                if try_pool(int(xs[k]) + x0, int(ys[k]) + y0):
                    placed += 1
                alive[k] = False
        if placed < per_spawn:
            # 岛上空间紧（小岛/山内基地）：全岛兜底，不再限半径
            ys2, xs2 = np.nonzero((lbl == isl) & viable)
            for k in rs.permutation(len(xs2)):
                if placed >= per_spawn:
                    break
                if try_pool(int(xs2[k]), int(ys2[k])):
                    placed += 1

    # ---- 2) 最远点采样铺满全图 ----
    count = len(centers)
    guard = 0
    while count < n_total and guard < n_total * 6:
        guard += 1
        dp = dist_map()
        score = dp + rs.rand(h, w) * 0.8      # 轻微随机，避免机械网格感
        score[~viable] = -1e9
        k = int(np.argmax(score))
        y, x = divmod(k, w)
        if score[y, x] <= -1e8:
            break
        if try_pool(x, y):
            count += 1
        else:
            viable[y, x] = False

    # ---- 3) 兜底：面积较大的陆块如果一个矿都没有，补 1 个 ----
    if nl:
        for bid in range(1, len(sizes)):
            if sizes[bid] < 700:
                continue
            if any(lbl[py, px] == bid for px, py in centers):
                continue
            ys3, xs3 = np.nonzero((lbl == bid) & viable)
            if not len(xs3):
                continue
            dp = dist_map()[ys3, xs3]
            for k in np.argsort(-dp)[:400]:
                if try_pool(int(xs3[k]), int(ys3[k])):
                    count += 1
                    break
    return items, count, len(placed_clusters), placed_clusters
# 装饰物密度：严格对齐官方 77 张地图（解析 Items 层实测）。
# 官方的"装饰"主力是 misc.png 的可交互树（id9~14，unit=tree，坦克撞倒）；
# 早期照搬的 longgrass 植被块是带不透明底色的整格图，盖在草地上会变成
# 一块块方形的"乱装饰"，现在只保留可交互树。地面层也保持纯色。
#
# 官方 skirmish 有树的图：树密度中位 12.3 棵/千草地（25~75 分位 3.8~35.3）。
# 官方一张图 82% 只用一种树（几乎都是 id9）。
# 官方树只长在草地上；沙/雪/冰/山几乎不放（个别山地树 <1/千）。
DECO_TREE_PER_1K = 12.3      # 树：官方 skirmish 中位
# 可交互树只用 id9（官方主流，一张图一种树，风格统一不杂乱）
TREE_TID = 9


def place_decorations(grid, items, spawns, seed, keep_clear=5, gate_mask=None,
                      state=None):
    """产出独立装饰层（只含装饰物的新数组）：草地上只放可交互树。

    - 树（misc id9，unit=tree）：密度对齐官方 skirmish 中位 12.3/千草地；
    - 只长在草地/森林/丘陵；沙/雪/冰/山按官方保持基本不放；
    - 避开出生点、矿池与山门；用低频噪声做"成片树林 + 大片留白"，不逐点互斥。

    【隔离契约】只读 grid / items / spawns / gate_mask，绝不修改入参；
    返回的新数组由管道与资源层合并。这样任何新增的 Items 阶段都不会
    改变装饰物的候选集与随机抽样。
    """
    h, w = grid.shape
    rs = np.random.RandomState((seed * 7919 + 13) & 0x7FFFFFFF)
    tilebase = state.tilebase if state is not None else _tiles.TILESET_BASE
    misc_base = tilebase.get("misc")
    deco = np.zeros((h, w), dtype=np.uint32)
    if misc_base is None:
        return deco

    # 长树的地块：草地、森林、丘陵（官方树几乎只在草地上）
    tree_land = np.isin(grid, [TYPE["grass"], TYPE["forest"], TYPE["hill"]])

    blocked = np.zeros((h, w), dtype=bool)
    for sx, sy in spawns:
        x0, x1 = max(0, sx - keep_clear), min(w, sx + keep_clear + 1)
        y0, y1 = max(0, sy - keep_clear), min(h, sy + keep_clear + 1)
        blocked[y0:y1, x0:x1] = True

    # 山门（开在山上的可通行地块）：树是单位，长在门上会挡住entry，必须避开。
    if gate_mask is not None and np.shape(gate_mask) == (h, w):
        blocked |= gate_mask

    taken = items > 0          # 矿池/已有物件不许叠

    # 低频噪声：官方是"成片树林 + 大片空地"，不是均匀撒点。
    # 噪声高的区域树更密，低的区域留白；阈值按目标密度反解。
    clump = noise_field(w, h, seed + 60607, max(10, int(min(w, h) / 14)), 3)
    clump = (clump - clump.min()) / max(1e-6, float(clump.max() - clump.min()))

    def _place(mask, total, gids, salt):
        """在 mask 内按 clump 疏密落 total 个物件，写入独立装饰层。"""
        cand = mask & ~blocked & ~taken
        if not cand.any() or total <= 0:
            return 0
        ys, xs = np.nonzero(cand)
        # 权重：clump 越高越可能落点（成片），最低处也有小概率（留白不至于全空）
        wt = 0.12 + 1.6 * clump[ys, xs]
        wt = wt / wt.sum()
        n = min(int(total), len(ys))
        try:
            idx = rs.choice(len(ys), size=n, replace=False, p=wt)
        except Exception:
            idx = rs.choice(len(ys), size=n, replace=False)
        sy, sx = ys[idx], xs[idx]
        pick = rs.randint(0, len(gids), size=n)
        deco[sy, sx] = np.array(gids, dtype=np.uint32)[pick]
        taken[sy, sx] = True
        return n

    # 树：只长在草地，密度对齐官方中位。树是单位，strictly 避开出生点。
    grass_cells = int(tree_land.sum())
    n_tree = int(round(grass_cells * DECO_TREE_PER_1K / 1000.0))
    _place(tree_land, n_tree, [misc_base + TREE_TID], seed + 1)

    return deco


def place_command_centers(spawns, w, h, state=None):
    """在 Units 层为每个出生点铺一个指挥中心图块。

    第 i 个玩家用图块 id = i（该图块自带 team=i、unit=commandCenter 属性）。
    """
    units = np.zeros((h, w), dtype=np.uint32)
    tilebase = state.tilebase if state is not None else _tiles.TILESET_BASE
    base = tilebase.get("units")
    if base is None:
        return units
    for i, (x, y) in enumerate(spawns):
        if 0 <= x < w and 0 <= y < h:
            units[y, x] = base + i
    return units
