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

from .tiles import BLOCK_TYPES, RIDGE_E, RIDGE_N, RIDGE_S, RIDGE_W, TYPE


# ---------------------------------------------------------------------------
# 柏林噪声
# ---------------------------------------------------------------------------
class Perlin:
    def __init__(self, seed):
        rng = random.Random(seed)
        p = list(range(256))
        rng.shuffle(p)
        self.perm = np.array(p + p, dtype=np.int32)

    @staticmethod
    def _fade(t):
        return t * t * t * (t * (t * 6 - 15) + 10)

    @staticmethod
    def _grad(h, x, y):
        h &= 7
        u = x if h < 4 else y
        v = y if h < 4 else x
        return ((u if (h & 1) == 0 else -u) + (v if (h & 2) == 0 else -v)) * 0.5

    def noise(self, x, y):
        X = int(math.floor(x)) & 255
        Y = int(math.floor(y)) & 255
        xf = x - math.floor(x)
        yf = y - math.floor(y)
        u = self._fade(xf)
        v = self._fade(yf)
        p = self.perm
        aa = p[p[X] + Y]
        ab = p[p[X] + Y + 1]
        ba = p[p[X + 1] + Y]
        bb = p[p[X + 1] + Y + 1]
        x1 = self._grad(aa, xf, yf) + u * (self._grad(ba, xf - 1, yf) - self._grad(aa, xf, yf))
        x2 = self._grad(ab, xf, yf - 1) + u * (self._grad(bb, xf - 1, yf - 1) - self._grad(ab, xf, yf - 1))
        return x1 + v * (x2 - x1)

    def fbm(self, x, y, octaves=5, lac=2.0, gain=0.5):
        total = 0.0
        amplitude = 1.0
        frequency = 1.0
        norm = 0.0
        for _i in range(int(octaves)):
            total = total + amplitude * self.noise(x * frequency, y * frequency)
            norm = norm + amplitude
            amplitude = amplitude * gain
            frequency = frequency * lac
        if norm == 0.0:
            return 0.0
        return total / norm

    def ridged(self, x, y, octaves=5, lac=2.03, gain=0.52):
        """脊状分形（ridged multifractal）。

        与 fbm 的区别：每层取 1-|noise| 再平方，噪声过零处形成尖脊，
        累积后得到的是「细长、分叉、互相连成网络」的山脊线，
        而不是 fbm 那种圆乎乎的高地。山脉的真实形态更接近前者。
        """
        total = 0.0
        amplitude = 1.0
        frequency = 1.0
        norm = 0.0
        weight = 1.0
        for _i in range(int(octaves)):
            n = 1.0 - abs(self.noise(x * frequency, y * frequency))
            n = n * n * weight
            weight = min(1.0, max(0.0, n * 1.8))
            total = total + amplitude * n
            norm = norm + amplitude
            amplitude = amplitude * gain
            frequency = frequency * lac
        if norm == 0.0:
            return 0.0
        return total / norm


class VP:
    """向量化 Perlin 噪声：对整张网格一次性采样，用于域扭曲高度场。

    旧的 noise_field 在粗网格上算再插值，无法做「按坐标偏移采样」的
    域扭曲（domain warping）——而域扭曲正是让海岸线摆脱圆形、变得
    蜿蜒自然的关键。VP 直接接受坐标数组，一次算出整张噪声场。
    """
    def __init__(self, seed):
        rng = random.Random(seed)
        p = list(range(256))
        rng.shuffle(p)
        self.perm = np.array(p + p, dtype=np.int64)

    def noise(self, X, Y):
        Xf = np.floor(X); Yf = np.floor(Y)
        xf = X - Xf; yf = Y - Yf
        Xi = Xf.astype(np.int64) & 255
        Yi = Yf.astype(np.int64) & 255

        def fade(t):
            return t * t * t * (t * (t * 6 - 15) + 10)

        u = fade(xf); v = fade(yf)
        p = self.perm
        AA = p[p[Xi] + Yi]; AB = p[p[Xi] + Yi + 1]
        BA = p[p[Xi + 1] + Yi]; BB = p[p[Xi + 1] + Yi + 1]

        def grad(hh, x, y):
            hh = hh & 7
            uu = np.where(hh < 4, x, y)
            vv = np.where(hh < 4, y, x)
            return (np.where((hh & 1) == 0, uu, -uu) +
                    np.where((hh & 2) == 0, vv, -vv)) * 0.5

        x1 = grad(AA, xf, yf) + u * (grad(BA, xf - 1, yf) - grad(AA, xf, yf))
        x2 = grad(AB, xf, yf - 1) + u * (grad(BB, xf - 1, yf - 1) - grad(AB, xf, yf - 1))
        return x1 + v * (x2 - x1)

    def fbm(self, X, Y, oct=4, lac=2.0, gain=0.5):
        tot = np.zeros_like(X, dtype=np.float32)
        amp = 1.0; freq = 1.0; norm = 0.0
        for _ in range(int(oct)):
            tot += amp * self.noise(X * freq, Y * freq)
            norm += amp; amp *= gain; freq *= lac
        return tot / max(1e-6, norm)

    def ridged(self, X, Y, oct=5, lac=2.03, gain=0.5):
        tot = np.zeros_like(X, dtype=np.float32)
        amp = 1.0; freq = 1.0; norm = 0.0; wt = 1.0
        for _ in range(int(oct)):
            n = 1.0 - np.abs(self.noise(X * freq, Y * freq))
            n = n * n * wt
            wt = np.clip(n * 1.8, 0, 1)
            tot += amp * n
            norm += amp; amp *= gain; freq *= lac
        return tot / max(1e-6, norm)


def _upsample(coarse, w, h, cell):
    gh, gw = coarse.shape
    xs = np.arange(w, dtype=np.float32) / cell
    ys = np.arange(h, dtype=np.float32) / cell
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, gw - 1)
    y1 = np.minimum(y0 + 1, gh - 1)
    tx = (xs - x0)[None, :]
    ty = (ys - y0)[:, None]
    top = coarse[y0[:, None], x0[None, :]] * (1 - tx) + coarse[y0[:, None], x1[None, :]] * tx
    bot = coarse[y1[:, None], x0[None, :]] * (1 - tx) + coarse[y1[:, None], x1[None, :]] * tx
    return top * (1 - ty) + bot * ty


def noise_field(w, h, seed, cell, octaves=5):
    gw = max(4, int(math.ceil(w / cell)) + 2)
    gh = max(4, int(math.ceil(h / cell)) + 2)
    perlin = Perlin(seed)
    coarse = np.empty((gh, gw), dtype=np.float32)
    for y in range(gh):
        for x in range(gw):
            coarse[y, x] = perlin.fbm(x / 3.0, y / 3.0, octaves)
    return _upsample(coarse, w, h, cell)


def _open_mask(mask):
    """形态学开运算（3x3 十字），消掉一格宽的细条。

    按高程分位切出来的山地带常出现一格宽的狭长碎片，在深色丘陵里
    表现为突兀的浅色竖条，看起来像渲染错误。开运算把它们并回丘陵。
    """
    try:
        from scipy import ndimage as ndi
    except Exception:
        return mask
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    return ndi.binary_opening(mask, structure=cross)


def _ocean_only(sea):
    """只保留与地图边界连通的水体（外海）。

    用来区分"海岸线"和"内陆湖"：两者都是海平面以下，
    但只有前者应该出现沙滩。
    """
    try:
        from scipy import ndimage as ndi
    except Exception:
        return sea
    lab, _n = ndi.label(sea, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])
    ids = [int(v) for v in np.unique(border) if v > 0]
    if not ids:
        return sea
    return np.isin(lab, ids)


# ---------------------------------------------------------------------------
# 地形生成
# ---------------------------------------------------------------------------


def generate_terrain(w, h, seed, land_ratio=0.55, relief=1.0, symmetry="rotational"):
    """纯分形噪声地形——彻底摒弃高斯核。

    旧版用 _land_cores() 的若干高斯核 exp(-d²) 叠加当地形主体：高斯等值线
    就是同心圆，于是陆地是圆的、山长在圆心也是圆的。新版主体是一张
    「域扭曲 fBm」连续高度场，海岸线天然蜿蜒、有半岛海湾，山脉则由独立的
    ridged 场决定走向，与陆地形状完全解耦，因此绝不会出现同心圆。
    """
    cell = max(10.0, min(w, h) / 2.5)          # 大陆特征尺度（B 组参数）
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    NX, NY = xx / cell, yy / cell

    def norm(a):
        lo, hi = float(a.min()), float(a.max())
        return (a - lo) / max(1e-6, hi - lo)

    # ---- 大陆高度场：两级域扭曲 fBm ----
    # 一层噪声扰动另一层的采样坐标，打破峰值圆润感，得到蜿蜒海岸线。
    vp1 = VP(seed + 11); vp2 = VP(seed + 22)
    vp3 = VP(seed + 33); vp4 = VP(seed + 44)
    qx = vp1.fbm(NX, NY, 3); qy = vp2.fbm(NX, NY, 3)
    rx = vp3.fbm(NX + 0.8 * qx, NY + 0.8 * qy, 3)
    ry = vp4.fbm(NX + 0.8 * qx + 5.2, NY + 0.8 * qy + 1.3, 3)
    base = vp1.fbm(NX + 0.8 * rx, NY + 0.8 * ry, 4)
    detail = vp2.fbm(NX * (2.5 / 9.0), NY * (2.5 / 9.0), 4)
    field = norm(base) * 0.90 + norm(detail) * 0.10

    # 湿度：独立低频噪声，决定森林/裸土。必须归一化到 0~1，否则
    # forest 的 moist>0.54 判定永不成立，陆地退化成裸土。
    moist = noise_field(w, h, seed + 10007, max(14, int(min(w, h) / 7)), 4)
    moist = norm(moist)

    # 对称化所有影响海陆的场（必须在切海平面之前）
    field = symmetrize(field, symmetry)
    moist = symmetrize(moist, symmetry)
    field = norm(field)

    # ---- 海岸线细化：只在海平面附近加带限白噪声，打破 45° 方块阶梯 ----
    # 用高斯滤波随机场扰动，内陆与深海不受影响。
    try:
        from scipy import ndimage as _ndi
        _cn = np.random.RandomState(int((seed * 2654435761 + 80808) & 0x7FFFFFFF))
        coast_n = _ndi.gaussian_filter(_cn.randn(h, w).astype(np.float32), sigma=1.15)
        coast_n2 = _ndi.gaussian_filter(_cn.randn(h, w).astype(np.float32), sigma=0.55)
        coast_n = norm(coast_n)
        coast_n2 = norm(coast_n2)
    except Exception:
        coast_n = norm(noise_field(w, h, seed + 80808, max(2.5, min(w, h) / 55.0), 3))
        coast_n2 = coast_n
    coast_n = symmetrize(coast_n, symmetry)
    coast_n2 = symmetrize(coast_n2, symmetry)

    sea_level0 = float(np.percentile(field, (1.0 - land_ratio) * 100))
    sigma_w = 0.075
    wgt = np.exp(-((field - sea_level0) ** 2) / (2 * sigma_w * sigma_w))
    field = field + ((coast_n - 0.5) * 0.80 + (coast_n2 - 0.5) * 0.45) * 0.135 * wgt

    # 海平面按目标陆地比例取分位
    sea_level = float(np.percentile(field, (1.0 - land_ratio) * 100))
    sea = field < sea_level
    land = ~sea

    # 高度场：连续 fBm 值本身，海岸低、内陆高，供沙滩/森林/丘陵分层使用
    height = field.copy()

    # ---- 山脉：独立的 ridged 场，只在内陆高值区生长 ----
    # 山脉走向由脊状噪声决定（细长、分叉、成网），与大陆轮廓无关，
    # 因此山不会再是「圆心一个圆顶」。内陆权重让山集中在大陆腹地。
    # 山的形状：用低速 fBm 的"高值团块"，不是 ridged 的"网线"。
    # ridged 场的高值是一条条过零线，画出来必然细长分叉；官方一座山是
    # 一块 20x15 的实体。fBm 的高值区本身就是一个一个的团，取分位阈值
    # 之后就是互不相连的山块，再靠膨胀连成山脉——这才是山的形状。
    cell_r = max(10.0, min(w, h) / 5.0)
    RX, RY = xx / cell_r, yy / cell_r
    blob = vp3.fbm(RX, RY, 4)
    blob = symmetrize(blob, symmetry)
    blob = norm(blob)
    # 和地形高度解耦，否则山的轮廓会一直贴着海岸线走（高度场的等值线
    # 就是海岸线），整张图变成"沿海一圈山脉"。
    ms = blob * relief

    def dilate(mask, n):
        m = mask.copy()
        for _ in range(n):
            m2 = m.copy()
            m2[1:, :] |= m[:-1, :]
            m2[:-1, :] |= m[1:, :]
            m2[:, 1:] |= m[:, :-1]
            m2[:, :-1] |= m[:, 1:]
            m = m2
        return m

    # 海洋分层：按「到陆地的欧氏距离」分带，而不是一圈一圈地膨胀。
    # 逐圈膨胀得到的是切比雪夫距离，等值线是 45° 折线——海岸线因此变成
    # 一格一格的楼梯；欧氏距离的等值线是圆弧，海岸天然就是圆润的。
    from scipy import ndimage as _ndi
    dist = _ndi.distance_transform_edt(~land).astype(np.float32)
    # 低频噪声轻微扰动等值线，免得海岸圆得像用圆规画的
    jitter = (symmetrize(norm(noise_field(w, h, seed + 88231,
                                        max(9, int(cell * 0.75)), 3)), symmetry) - 0.5) * 0.5
    # 距离场本身是整数格，直接阈值会让等值线贴着格子台阶走；
    # 先做一次亚像素平滑，等值线就能斜着穿过格子。
    dist = _ndi.gaussian_filter(dist, 0.9)
    dj = dist + jitter

    grid = np.full((h, w), TYPE["deep"], dtype=np.uint8)
    grid[sea & (dj <= 3.4)] = TYPE["water"]
    grid[sea & (dj <= 0.75)] = TYPE["shallow"]

    # 陆地内部按分位分层：沙滩 / 草地森林 / 丘陵 / 山地 / 岩石山脊
    land_vals = height[land]
    if land_vals.size < 100:
        return grid, height, ms

    def q(p):
        return float(np.percentile(land_vals, p))

    # 沙滩：贴着海平面的一条带，宽度由高程差决定，坡度陡的地方自然变窄。
    # 只铺在真正的海岸线上 —— 内陆湖四周的低地同样是低海拔，
    # 若不加限制会在湖边长出一圈莫名其妙的粉沙。
    # 宽度再用中频噪声调制，避免整条海岸镶一条等宽沙边。
    # 0.22~0.68 太宽了：200 格的地图上沙滩会摊成 4~6 格，整条海岸像镶了
    # 一条粉色围巾，跟官方那种 1~2 格窄沙边完全不是一回事（用户："第二种
    # 地形怎么这么难看"）。压到 0.07~0.22，只留一条窄边。
    beach_n = norm(noise_field(w, h, seed + 91212, max(4.0, min(w, h) / 45.0), 3))
    beach_n = symmetrize(beach_n, symmetry)
    t_beach = sea_level + (q(10) - sea_level) * (0.07 + 0.15 * beach_n)
    t_hill, t_mtn, t_rock = q(77), q(86), q(96.5)

    ocean = _ocean_only(sea)
    near_ocean = ocean
    for _ in range(3):
        near_ocean = dilate(near_ocean, 1)
    beach = land & (height < t_beach) & near_ocean
    grid[beach] = TYPE["sand"]

    inner = land & ~beach
    # 林地只占内陆的一小片：官方地图的草地是成片单一绿色，
    # 深色林地铺得太开就会变成"迷彩"。
    forest = inner & (height < t_hill) & (moist > 0.72)
    grid[forest] = TYPE["forest"]
    grid[inner & ~forest] = TYPE["grass"]

    # 干燥裸土：湿度很低的地方露出地表，给大片草地增加层次。
    # 只是换个可通行的地表，不改变通行性。
    bare = inner & ~forest & (moist < 0.10) & (height < t_hill)
    grid[bare] = TYPE["dirt"]

    hill = _open_mask(land & ~beach & (height >= t_hill) & (height < t_mtn))
    grid[hill] = TYPE["hill"]

    # 山体沿独立的 ridged 脊状场高值区生长 → 细长、分叉、连成山脉，
    # 与大陆轮廓完全解耦，绝不会再出现「同心圆山顶」。
    # 官方原版的山是大块连片台地，不是细长山脊。让 ms 场先做一次 mild
    # 平滑，使相邻脊线融成大块山体；阈值从 84 降到 78 让山更连片。
    ms_s = _ndi.gaussian_filter(ms, 7.5) * 1.22
    land_ms = ms_s[land & ~beach]
    if land_ms.size < 50:
        t_ms, t_rock_ms = 1e9, 1e9                 # 陆地太小则不出山
    else:
        t_ms = float(np.percentile(land_ms, 76))   # 内陆约 22% 出山
        t_rock_ms = float(np.percentile(land_ms, 95))
    # 山脚阈值随中频噪声起伏：山体轮廓不再是平滑等值线的长阶梯，
    # 而是有 1~2 格的自然凸凹，和官方地图的山脚一致。
    edge_n = norm(noise_field(w, h, seed + 30303, max(4.0, min(w, h) / 45.0), 3))
    edge_n = symmetrize(edge_n, symmetry)
    span_ms = max(1e-9, t_rock_ms - t_ms)
    jitter = (edge_n - 0.5) * span_ms * 0.50
    t_ms_f = t_ms + jitter
    t_rock_f = t_rock_ms + jitter
    mtn_raw = land & ~beach & (ms_s >= t_ms_f) & (ms_s < t_rock_f)
    rock_raw = land & ~beach & (ms_s >= t_rock_f)
    mtn = _open_mask(mtn_raw)
    rock = _open_mask(rock_raw)
    # 山体连片：脊状噪声画出来的是细长"田埂"，宽 4~8 格，官方是几十格宽的
    # 大块台地（Valley Arena、Hills 都是）。用 7x7 闭运算把 6 格以内的
    # 脊线并成块，轮廓立刻从"线"变成"面"。
    try:
        from scipy import ndimage as _ndi_cl
        _st7 = np.ones((7, 7), dtype=bool)
        mtn = _ndi_cl.binary_closing(mtn, structure=_st7)
        rock = _ndi_cl.binary_closing(rock, structure=_st7)
        # 再往外长 3 格：闭运算只填凹口，不改变"脊线有多宽"。官方一座山
        # 是十几到几十格宽的实体（Valley Arena 中间那块 24x18），脊状噪声
        # 天生只有 3~6 格，不膨胀就永远是"棕色蛇"。膨胀后再做一次闭运算，
        # 把膨胀造成的尖角磨圆。
        _st3 = np.ones((5, 5), dtype=bool)
        mtn = _ndi_cl.binary_closing(
            _ndi_cl.binary_dilation(mtn, structure=_st3, iterations=1), structure=_st7)
        rock = _ndi_cl.binary_closing(
            _ndi_cl.binary_dilation(rock, structure=_st3, iterations=1), structure=_st7)
    except Exception:
        pass

    # 山体内部补洞：开运算会沿窄颈切掉一些格，在山体里留下 1~2 格的
    # 绿色小洞，远看像山上长了草斑。用 3x3 闭运算把 1 格缝隙填回山体。
    try:
        from scipy import ndimage as _ndi_fill
        _solid = mtn | rock
        _filled = _ndi_fill.binary_closing(_solid, structure=np.ones((3, 3), dtype=bool))
        _holes = _filled & ~_solid
        mtn = mtn | _holes
    except Exception:
        pass
    grid[mtn] = TYPE["mountain"]
    grid[rock] = TYPE["cliff"]
    grid[rock_raw & ~rock] = TYPE["mountain"]     # 细碎岩石并入山地

    # 岩浆默认不生成：官方 lava 图块是大面积拼块，小范围使用容易显得突兀
    grid[grid == TYPE["lava"]] = TYPE["cliff"]

    # 孤立的 1~2 格小山包在缩略图上就是一粒粒棕色麻点，直接抹掉。
    try:
        from scipy import ndimage as _ndi2
        _lbl, _n = _ndi2.label(np.isin(grid, [TYPE["mountain"], TYPE["cliff"]]))
        if _n:
            _sz = _ndi2.sum(np.isin(grid, [TYPE["mountain"], TYPE["cliff"]]), _lbl, range(1, _n + 1))
            _tiny = np.isin(_lbl, [i + 1 for i, v in enumerate(_sz) if v < 28])
            grid[_tiny] = TYPE["grass"]
    except Exception:
        pass

    # 山脚不再额外铺一圈泥土。官方地图里山体是直接压在草地上的，
    # 靠崖沿的暗线分开；之前铺 1~3 格丘陵会在山外形成一圈深棕「护城河」，
    # 比没有过渡更假。
    mtn_mask = (grid == TYPE["mountain"]) | (grid == TYPE["cliff"])
    # 山体内部的 1~2 格草洞（脊状噪声的低谷）会像麻点，填掉小洞。
    try:
        from scipy import ndimage as _ndi
        holes = _ndi.binary_fill_holes(mtn_mask)
        extra = holes & ~mtn_mask
        lab, n = _ndi.label(extra)
        if n:
            sizes = _ndi.sum(extra, lab, range(1, n + 1))
            small = np.isin(lab, [i + 1 for i, sz in enumerate(sizes) if sz <= 40])
            grid[small] = TYPE["mountain"]
    except Exception:
        pass

    return grid, height, ms


def smooth_shapes(grid, iters=2):
    """把山体/森林的轮廓磨圆。

    逐格硬切出来的边界每一格都是一个 90° 直角，几格连起来就是锯齿，
    放大后"棱角分明"。这里用「3x3 加权均值 → 0.5 阈值」反复投票，
    等价于给边界做一次曲率平滑：凸出的单格被吞掉、凹进的单格被填平，
    山脚就从 staircase 变成缓坡状的圆滑曲线。

    只动山体与森林，不动水域（水域的圆角另由浅水过渡图块负责），
    避免把窄海峡或山口封死。
    """
    grid = grid.copy()  # 写时复制：不修改入参，阶段间零共享可变数据
    from scipy import ndimage as ndi

    h, w = grid.shape
    for types, fillers in (
        ((TYPE["mountain"], TYPE["cliff"]), (TYPE["grass"], TYPE["hill"], TYPE["sand"], TYPE["dirt"])),
        ((TYPE["forest"],), (TYPE["grass"], TYPE["hill"])),
    ):
        old = np.isin(grid, types)
        if old.sum() < 40:
            continue
        m = old.astype(np.float32)
        for _ in range(iters):
            m = ndi.uniform_filter(m, 3, mode="nearest")
            m = (m > 0.5).astype(np.float32)
        binm = m > 0.5
        # 开运算削掉 1 格宽的凸刺、闭运算填掉 1 格宽的豁口：
        # 只做均值平滑的话，山脚仍会留一排"狗牙"。
        st = ndi.generate_binary_structure(2, 1)
        binm = ndi.binary_opening(binm, st, iterations=1)
        binm = ndi.binary_closing(binm, st, iterations=1)
        new = binm
        add = new & ~old
        rem = old & ~new
        if add.any():
            # 新长出来的格子沿用邻近山体的具体类型（mountain/cliff），
            # 免得整片 cliff 被抹成 mountain、通行属性跟着变。
            near = np.zeros((h, w), np.float32)
            for t in types:
                f = ndi.uniform_filter((grid == t).astype(np.float32), 3, mode="nearest")
                upd = f > near
                near = np.where(upd, f, near)
                grid[add & upd] = t
            grid[add & (near == 0)] = types[0]
        if rem.any():
            best = np.zeros((h, w), np.int16)
            bestv = np.full((h, w), -1.0, np.float32)
            for t in fillers:
                f = ndi.uniform_filter((grid == t).astype(np.float32), 3, mode="nearest")
                upd = f > bestv
                bestv = np.where(upd, f, bestv)
                best = np.where(upd, t, best)
            grid[rem] = best[rem]
    return grid


def quantize_mountains(grid, block=2, seed=0):
    """把山体轮廓对齐到 block×block 的网格。

    这不是审美调整，是图块拼接的硬约束：官方 ridge 图集只有 9 个「边缘」
    图块，每块的崖壁线画在格子中线附近。只有当每一段台阶都是 2 格宽时，
    相邻图块的线头才能一一对接、连成一条连续折线；1 格台阶必然错位，
    拼出来就是"一截一截的碎线"（对照实验见 work/ 下的阶梯测试图）。

    做法：按 block×block 分块投票，过半数的块判为山，再填掉内部的洞。
    只动 mountain/cliff，不动水与沙滩；新长出来的补成 mountain，
    被削掉的按周围最多的地表回填。spawn、矿、门都在此之后计算，
    因此通行性与贴图始终一致。
    """
    grid = grid.copy()  # 写时复制
    from scipy import ndimage as ndi

    mtn_types = (TYPE["mountain"], TYPE["cliff"], TYPE["peak"])
    mask = np.isin(grid, mtn_types)
    if mask.sum() < block * block * 4:
        return grid
    h, w = grid.shape
    H = (h + block - 1) // block * block
    W = (w + block - 1) // block * block
    pad = np.zeros((H, W), bool)
    pad[:h, :w] = mask
    cnt = pad.reshape(H // block, block, W // block, block).sum(axis=(1, 3))
    # 严格过半：2x2 里至少 3 格是山才保留，避免山被啃得太碎。
    on = cnt > (block * block) // 2
    q = np.repeat(np.repeat(on, block, 0), block, 1)[:h, :w]
    q = ndi.binary_fill_holes(q)
    add = q & ~mask
    rem = mask & ~q
    if add.any():
        grid[add] = TYPE["mountain"]
    if rem.any():
        best = np.zeros((h, w), np.int16)
        bestv = np.full((h, w), -1.0, np.float32)
        for t in (TYPE["grass"], TYPE["hill"], TYPE["sand"], TYPE["dirt"]):
            f = ndi.uniform_filter((grid == t).astype(np.float32), 3, mode="nearest")
            upd = f > bestv
            bestv = np.where(upd, f, bestv)
            best = np.where(upd, t, best)
        grid[rem] = best[rem]
    return grid


def smooth_coastline(grid, iters=2, vote=2):
    """海岸线平滑：先做 3x3 多数表决，再削一格凸刺、填一格小湾。

    地形是从逐格噪声阈值切出来的，海岸线天然是 90° 楼梯：每隔一格就
    冒出一根一格宽的"手指"，沙滩再跟着手指走，远看像锯条（用户截图里
    那片海岸）。

    只削"三面临水"的凸刺是不够的——真实的海岸锯齿大量是"两格宽的小
    鼓包 + 两格宽的小凹口"，这种用曲率修整永远修不干净。所以先做两轮
    3x3 多数表决：8 邻里 6 个以上是水就变水、3 个以下就变陆，中间保持。
    这一步等价于把轮廓上的小毛刺磨掉，但不会像开闭运算那样一刀切。

    保护规则（两条必须同时成立才翻转）：
      * 对向邻格同质 = 一格宽的海峡/陆桥，动了会封航道或断沙洲；
      * 小于 15 格的孤立陆块 = 沙洲群，削了会变成一串虚线。
    """
    grid = grid.copy()  # 写时复制
    water_t = (TYPE["deep"], TYPE["water"], TYPE["shallow"])
    land_t = (TYPE["grass"], TYPE["forest"], TYPE["hill"], TYPE["sand"], TYPE["dirt"])
    from scipy import ndimage as ndi

    def _protect(water, land):
        """哪些格子不许翻转。

        【通道】自己是什么，对向两个邻格也是什么，就说明自己是那条
        一格宽通道的一部分：
          * 陆地格上下都是陆 / 左右都是陆 → 一格宽陆桥（沙洲、堤）
          * 水格上下都是水 / 左右都是水   → 一格宽水道（海峡）
        早先写成"陆地格上下都是水"，正好把削凸刺该动的格子全保护了，
        整条海岸线一格都改不了。
        """
        pw = np.pad(water, 1, mode="edge")
        pl = np.pad(land, 1, mode="edge")
        w_ns = pw[:-2, 1:-1] & pw[2:, 1:-1]
        w_ew = pw[1:-1, :-2] & pw[1:-1, 2:]
        l_ns = pl[:-2, 1:-1] & pl[2:, 1:-1]
        l_ew = pl[1:-1, :-2] & pl[1:-1, 2:]
        prot = (water & (w_ns | w_ew)) | (land & (l_ns | l_ew))
        lbl, nl = ndi.label(land)
        if nl:
            sz = np.bincount(lbl.ravel())
            prot |= land & (sz[lbl] < 15)
        return prot

    # ---- 1) 多数表决：磨掉 1~2 格宽的小鼓包和小凹口 ----
    for _ in range(max(0, int(vote))):
        water = np.isin(grid, water_t)
        land = np.isin(grid, land_t)
        if not water.any() or not land.any():
            break
        prot = _protect(water, land)
        pl = np.pad(land.astype(np.int16), 1, mode="edge")
        cnt = (pl[:-2, :-2] + pl[:-2, 1:-1] + pl[:-2, 2:] +
               pl[1:-1, :-2] + pl[1:-1, 1:-1] + pl[1:-1, 2:] +
               pl[2:, :-2] + pl[2:, 1:-1] + pl[2:, 2:])
        to_water = land & (cnt <= 4) & ~prot & ~np.isin(grid, [TYPE["sand"]])
        to_land = water & (cnt >= 5) & ~prot & ~np.isin(grid, [TYPE["deep"]])
        if not (to_water.any() or to_land.any()):
            break
        if to_water.any():
            grid[to_water] = TYPE["shallow"]
        if to_land.any():
            best = np.full(to_land.shape, TYPE["grass"], np.int16)
            bestv = np.zeros(to_land.shape, np.float32)
            for t in land_t:
                f = ndi.uniform_filter((grid == t).astype(np.float32), 3, mode="nearest")
                upd = f > bestv
                bestv = np.where(upd, f, bestv)
                best = np.where(upd, t, best)
            grid[to_land] = best[to_land]

    # ---- 2) 曲率修整：最后一格毛刺 ----
    for _ in range(max(0, int(iters))):
        water = np.isin(grid, water_t)
        land = np.isin(grid, land_t)
        if not water.any() or not land.any():
            break

        pw = np.pad(water, 1, mode="edge")
        pl = np.pad(land, 1, mode="edge")
        wn = (pw[:-2, 1:-1].astype(np.int8) + pw[2:, 1:-1] +
              pw[1:-1, :-2] + pw[1:-1, 2:])
        ln = (pl[:-2, 1:-1].astype(np.int8) + pl[2:, 1:-1] +
              pl[1:-1, :-2] + pl[1:-1, 2:])
        channel = _protect(water, land)
        _lbl, _nl = ndi.label(land)
        if _nl:
            _sz = np.bincount(_lbl.ravel())
            small = land & (_sz[_lbl] < 15)
        else:
            small = np.zeros_like(land)

        # 陆地凸刺 → 浅水；水域小湾 → 草
        spike = land & (wn >= 3) & ~channel & ~small
        hole = water & (ln >= 3) & ~channel
        if not (spike.any() or hole.any()):
            break
        if spike.any():
            grid[spike] = TYPE["shallow"]
        if hole.any():
            # 填出来的陆地沿用旁边最多的陆地类型（海滩边就填沙）
            best = np.full(hole.shape, TYPE["grass"], np.int16)
            bestv = np.zeros(hole.shape, np.float32)
            for t in land_t:
                f = ndi.uniform_filter((grid == t).astype(np.float32), 3, mode="nearest")
                upd = f > bestv
                bestv = np.where(upd, f, bestv)
                best = np.where(upd, t, best)
            grid[hole] = best[hole]
    return grid


def fill_tiny_ponds(grid, min_cells=12, inland_max=400):
    """填掉内陆的小水洼。

    这类水洼是分形阈值切剩下的碎水，在 20px 网格上就是一两格纯蓝，
    铺在沙地/草地上像"水生成在地面上"的贴纸。用户明确说不要。

    【判据不是面积，是"通不通到地图边缘"】
    早先按连通域面积砍，可这些水洼往往通过一格宽的细水道连到大海，
    跟整片海洋是同一个连通域，面积条件永远不成立，一个都填不掉。
    现在先做一遍从地图边缘出发的水体洪泛：能到边缘的才算海/湖，
    到不了的就是死水，一律填平（inland_max 以上才留）。

    海岸线、与海连通的湖泊、海峡都不受影响。
    """
    grid = grid.copy()  # 写时复制
    from scipy import ndimage as ndi

    # 只按「非深水」做连通域：浅水塘如果按 deep 一起算，会顺着深海沟
    # 连成一整片，面积条件永远不成立，一格都填不掉（实测 n=1）。
    water = np.isin(grid, [TYPE["water"], TYPE["shallow"]])
    if not water.any():
        return grid
    lbl, n = ndi.label(water)
    if n <= 0:
        return grid
    sizes = np.bincount(lbl.ravel())

    # 与地图边缘连通的水块 = 真水体
    border = np.zeros_like(water)
    border[0, :] = water[0, :]
    border[-1, :] = water[-1, :]
    border[:, 0] = water[:, 0]
    border[:, -1] = water[:, -1]
    open_labels = set(int(v) for v in np.unique(lbl[border]) if v)

    land = [TYPE["grass"], TYPE["forest"], TYPE["hill"], TYPE["sand"], TYPE["dirt"],
            TYPE["snow"]]
    for i in range(1, n + 1):
        if i in open_labels and sizes[i] >= inland_max:
            continue
        if sizes[i] >= inland_max:
            continue
        m = lbl == i
        ys, xs = np.nonzero(m)
        # 用四邻里出现最多的陆地类型填平
        cnt = {}
        for y, x in zip(ys.tolist(), xs.tolist()):
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < grid.shape[0] and 0 <= nx < grid.shape[1]:
                    v = int(grid[ny, nx])
                    if v in land:
                        cnt[v] = cnt.get(v, 0) + 1
        fill = max(cnt, key=cnt.get) if cnt else TYPE["grass"]
        grid[m] = fill
    return grid


def prune_tiny_islands(grid, min_cells=15):
    """把海里小于 min_cells 格的孤立陆块并回水面。

    分形阈值 + 海岸线噪声会在海平面附近切出一粒粒 1~4 格的碎岛，填上
    沙滩后就是海面上一堆粉色小方块。smooth_coastline 为了保护沙洲群
    不把它们削碎，特意跳过了 <15 格的陆块；但保留下来更难看，这里
    整块清掉。大岛与面积 >=15 的沙洲不受影响。
    """
    grid = grid.copy()  # 写时复制
    from scipy import ndimage as ndi

    land = ~np.isin(grid, [TYPE["deep"], TYPE["water"], TYPE["shallow"]])
    if not land.any():
        return grid
    # 按四邻判陆块：只靠斜角挂在大陆上的 1~2 格沙嘴在游戏里看起来就是
    # 海里独立的小方块，也一并清掉。
    lbl, n = ndi.label(land)
    if n <= 0:
        return grid
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    tiny = [i for i in range(1, n + 1) if sizes[i] < min_cells]
    if tiny:
        grid[np.isin(lbl, tiny)] = TYPE["shallow"]
    return grid


def add_beaches(grid, width=2, seed=0):
    """沿海岸线补一圈连续的沙滩。

    官方地图上海边是"水→浅滩→沙滩→草地"的完整序列，沙滩连绵不断。
    这里把离水 2 格以内的草地/林地改成沙地，形成完整海滩；
    山体/泥土（崖岸、河岸土坡）保持原样。
    """
    grid = grid.copy()  # 写时复制
    from scipy import ndimage as ndi

    water = np.isin(grid, [TYPE["deep"], TYPE["water"], TYPE["shallow"]])
    if not water.any():
        return grid
    # 海岸线平滑/填塘会把原本贴水的沙滩格留在内陆，变成独立的小沙块。
    # 这些沙块已经连不到任何水面，add_beaches 不会再把它接回海滩，只会
    # 作为方块留在草地/雪原里（雪沙草交界处的方形沙点就是这个）。这里
    # 先把「完全不接触水面」的沙块恢复成周围地表；贴水的连续海滩保留。
    sand = grid == TYPE["sand"]
    if sand.any():
        _lab, _n = ndi.label(sand, structure=np.ones((3, 3), bool))
        if _n:
            _near_w = ndi.binary_dilation(water, structure=np.ones((3, 3), bool))
            _keep = set(int(v) for v in np.unique(_lab[_near_w & sand]) if v)
            _bad_ids = [i for i in range(1, _n + 1) if i not in _keep]
            _land = (TYPE["grass"], TYPE["forest"], TYPE["hill"], TYPE["dirt"])
            for _i in _bad_ids:
                _m = _lab == _i
                _ys, _xs = np.nonzero(_m)
                _cnt = {}
                for _y, _x in zip(_ys.tolist(), _xs.tolist()):
                    for _dy, _dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        _ny, _nx = _y + _dy, _x + _dx
                        if 0 <= _ny < grid.shape[0] and 0 <= _nx < grid.shape[1]:
                            _v = int(grid[_ny, _nx])
                            if _v in _land:
                                _cnt[_v] = _cnt.get(_v, 0) + 1
                _fill = max(_cnt, key=_cnt.get) if _cnt else TYPE["grass"]
                grid[_m] = _fill
    d = ndi.distance_transform_edt(~water)
    # 沙滩宽度的起伏必须"慢"：宽度若按 5 格周期跳变，海岸就会一会儿
    # 没沙滩、一会儿两格沙，远看是毛边。改成一次性低频噪声，宽度锁在
    # 2~3 格。
    # 【为什么必须是 2~3 格】官方 Two Large Islands 的海滩是 3~4 格宽，
    # 而且是"水 → 沙滩 → 草地"的完整序列。沙滩只有 1 格时，内侧被
    # sand2longgrass 吃掉半格、外侧被 sand2shallowwater 吃掉半格，两边
    # 一夹就什么都不剩——缩略图上看就是"沙滩消失、海岸一圈毛边"。
    # d 是"离水几格"：紧贴水的那格 d=1，所以 lim 取 2.x 才是 2 格沙。
    h, w = grid.shape
    n = noise_field(w, h, seed + 77441, max(10.0, min(w, h) / 16.0), 3)
    n = (n - n.min()) / max(1e-6, float(n.max() - n.min()))
    lim = 2.35 + 0.85 * n
    cand = (~water) & (d <= lim) & np.isin(grid, [TYPE["grass"], TYPE["forest"], TYPE["hill"]])
    grid[cand] = TYPE["sand"]
    return grid


def build_levels(grid, ms, seed=0):
    """台地高度等级：0=平地/丘陵，1~3=山体三级台地，-1=水域。

    级与级之间的落差就是崖沿图块的来源——官方地图的山之所以有立体感，
    是因为台地一级级叠上去，而不是一块平涂的棕色。

    两个关键处理：
      * 先做 5x5 均值，把脊状噪声的细碎起伏压成整块台地；
      * 再做两轮 3x3 多数表决，抹掉一格宽的碎台阶——否则崖沿线会在山体
        内部织成一张迷宫网，比没有崖沿还难看。
    """
    lev = np.zeros(grid.shape, dtype=np.int8)
    lev[np.isin(grid, [TYPE["deep"], TYPE["water"], TYPE["shallow"]])] = -1
    marea = np.isin(grid, [TYPE["mountain"], TYPE["cliff"]])
    if not marea.any():
        return lev

    vals = ms.astype(np.float32)
    sm = np.zeros_like(vals)
    k = 0
    for dy in range(-9, 10):
        for dx in range(-9, 10):
            sm += np.roll(np.roll(vals, dy, 0), dx, 1)
            k += 1
    sm /= k

    # 台地等高线原本是绕山峰的同心环，像梯田。叠一层低频扰动，
    # 让每一级台地的边界歪斜、断开，变成一块块错落的山肩。
    hh, ww = grid.shape
    wob = noise_field(ww, hh, int(seed) + 66061, max(10, min(ww, hh) // 9), 3)
    wob = (wob - wob.mean()) / max(1e-6, float(wob.std()))
    sm = sm + wob * 0.10 * float(sm.std())

    mv = sm[marea]
    q1 = float(np.percentile(mv, 66))
    q2 = float(np.percentile(mv, 92))
    q3 = float(np.percentile(mv, 99.2))
    # ---- 台地级数：按每座山自己的厚度决定 ----
    # 官方大山从山脚到山顶有 4~5 圈台地，小石包只有 1 圈，"一层层往里收"
    # 才是高度感的来源。用全图固定百分位分级的问题：66% 的山会落在同一级，
    # 山体内部变成一整片平涂，看起来就是"平贴的棕色块"。
    # 这里改成按距离场等值线分圈，级数由该山厚度决定；再叠低频扰动把
    # 等值线推歪、断开，避免变成年轮靶心。
    from scipy import ndimage as _ndi2
    _lbl, _nc = _ndi2.label(marea)
    _dist = _ndi2.distance_transform_edt(marea)
    _wob = noise_field(ww, hh, int(seed) + 88081, max(8, min(ww, hh) // 7), 3)
    _wob = (_wob - _wob.mean()) / max(1e-6, float(_wob.std()))
    _dw = _dist + _wob * 1.75
    lev[marea] = 1
    for _cid in range(1, _nc + 1):
        _m = _lbl == _cid
        if not _m.any():
            continue
        _thick = float(_dist[_m].max())
        if _thick < 3.2:
            continue                       # 太薄，一级就够（小石包）
        # 每级至少留 4 格宽，否则等值线在 20px 方格上会退化成小方框。
        _lv_n = 2
        _step = _thick / float(_lv_n)
        _lv = np.floor(np.clip(_dw, 0.0, None) / _step).astype(np.int16) + 1
        lev[_m] = np.clip(_lv[_m], 1, _lv_n).astype(np.int8)

    return lev


def largest_land_component(grid):
    """返回最大的可通行陆地区域 mask，出生点只在此区域内选，天然连通。"""
    h, w = grid.shape
    walkable = ~np.isin(grid, list(BLOCK_TYPES))
    seen = np.zeros((h, w), dtype=bool)
    best_mask = np.zeros((h, w), dtype=bool)
    best_size = 0
    ys, xs = np.where(walkable)
    for sy, sx in zip(ys, xs):
        if seen[sy, sx]:
            continue
        mask = np.zeros((h, w), dtype=bool)
        stack = [(int(sx), int(sy))]
        seen[sy, sx] = True
        size = 0
        while stack:
            x, y = stack.pop()
            mask[y, x] = True
            size += 1
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < w and 0 <= ny < h and not seen[ny, nx] and walkable[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((nx, ny))
        if size > best_size:
            best_size, best_mask = size, mask
    return best_mask


def large_land_components(grid, min_frac=0.01):
    """返回所有面积 >= 地图 min_frac 的连通陆块 mask 列表（大块优先）。

    海岛/多大陆图上出生点要能分布到不同大陆，不能全挤在最大那一块。
    只保留够大的陆块，避免出生点落到捡来的小碎岛上。
    """
    h, w = grid.shape
    walkable = ~np.isin(grid, list(BLOCK_TYPES))
    seen = np.zeros((h, w), dtype=bool)
    comps = []
    min_size = max(30, int(w * h * min_frac))
    for sy in range(h):
        for sx in range(w):
            if not walkable[sy, sx] or seen[sy, sx]:
                continue
            mask = np.zeros((h, w), dtype=bool)
            stack = [(sx, sy)]
            seen[sy, sx] = True
            size = 0
            cells = []
            while stack:
                x, y = stack.pop()
                mask[y, x] = True
                size += 1
                cells.append((x, y))
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= nx < w and 0 <= ny < h and not seen[ny, nx] and walkable[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((nx, ny))
            if size >= min_size:
                comps.append((size, mask, cells))
    comps.sort(key=lambda c: -c[0])
    return comps


def symmetrize(field, mode):
    """把高程/湿度场做成严格对称，保证对战双方地形一致。

    rotational: 180° 旋转对称（中心对称）
    mirror:     左右镜像对称
    none:       原样返回
    """
    if mode == "rotational":
        return (field + field[::-1, ::-1]) * 0.5
    if mode == "mirror":
        return (field + field[:, ::-1]) * 0.5
    return field


def symmetrize_grid(grid, mode):
    """把成品地形网格强制做成严格对称。

    噪声场在生成前已经对称化，但开凿山口、平整出生点这些步骤是
    局部随机修改，会在半边留下痕迹。这里以"前半个地图"为准，把
    改动镜像到另一半，保证两边地形逐格一致。
    """
    if mode == "none":
        return grid
    h, w = grid.shape
    yy, xx = np.mgrid[0:h, 0:w]
    out = grid.copy()
    if mode == "rotational":
        first = (yy < h // 2) | ((yy == h // 2) & (xx < w // 2))
        out[~first] = grid[::-1, ::-1][~first]
    elif mode == "mirror":
        first = xx < w // 2
        out[~first] = grid[:, ::-1][~first]
    return out
def flatten_area(grid, x, y, radius=6, seed=0):
    """把基地周围整片清成开阔平地。

    半径必须够大：基地本身占 1 格，但玩家要在周围铺工厂/炮塔/出兵口，
    旧版半径 3 格让基地紧贴山脊，兵一出门就撞山（用户截图里的现象）。

    重要：外轮廓用角度谐波扰动，绝不挖出正圆。旧版按 d² <= r² 判定，
    在 tile 网格上会形成一个像素级完美的阶梯圆环——在实际游戏画面里
    极其工整刺眼（用户反馈「一个圈，很奇怪」）。现在半径随角度起伏
    ±30%，边界变成自然的不规则空地；内圈仍保留足够大的平整区放建筑。
    """
    grid = grid.copy()  # 写时复制
    h, w = grid.shape
    ph1 = ((seed * 2654435761) & 0xFFFF) / 65536.0 * math.tau
    ph2 = ((seed * 1597334677) & 0xFFFF) / 65536.0 * math.tau
    ph3 = ((seed * 3812015801) & 0xFFFF) / 65536.0 * math.tau
    # 基地所处环境：海滩基地就铺沙，内陆基地铺草。避免在沙滩中间
    # 挖出一块突兀的绿色圆盘。
    R0 = max(2, min(4, radius))
    sub0 = grid[max(0, y - R0):y + R0 + 1, max(0, x - R0):x + R0 + 1]
    beach_like = float(np.mean(sub0 == TYPE["sand"])) > 0.22
    center_type = TYPE["sand"] if beach_like else TYPE["grass"]
    mtn_set = (TYPE["mountain"], TYPE["cliff"], TYPE["hill"])
    span = radius + 3
    for dy in range(-span, span + 1):
        for dx in range(-span, span + 1):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            d2 = dx * dx + dy * dy
            if d2 == 0:
                r_eff = float(radius)
                ang = 0.0
            else:
                ang = math.atan2(dy, dx)
                # 三个不同频率的谐波叠加：大起伏定轮廓，小起伏破阶梯
                r_eff = radius * (1.0
                                  + 0.16 * math.sin(3 * ang + ph1)
                                  + 0.09 * math.sin(7 * ang + ph2)
                                  + 0.05 * math.sin(13 * ang + ph3))
            r_eff = max(radius * 0.72, r_eff)   # 保证最小空地仍够放建筑
            if d2 > (r_eff + 1.4) ** 2:
                continue
            # 只清可通行地形与山脚，绝不填海——海边基地保留海岸线
            if grid[ny, nx] in (TYPE["deep"], TYPE["water"], TYPE["shallow"]):
                continue
            if d2 <= (r_eff - 2.0) ** 2:
                # 内圈：保证一块干净的、可铺建筑的地面
                grid[ny, nx] = center_type
            else:
                # 外圈：平地保持原地形，只把山/丘陵挖成泥土。
                # 旧版在这里整圈主动铺 dirt，会在草地上围出一圈闭合
                # 的深色土环，看起来像护城河（用户截图里的「怪圈」）。
                if grid[ny, nx] in mtn_set:
                    grid[ny, nx] = TYPE["hill"]
    return grid


def reachable_from(grid, start):
    h, w = grid.shape
    sx, sy = start
    if not (0 <= sx < w and 0 <= sy < h) or grid[sy, sx] in BLOCK_TYPES:
        return set()
    walkable = ~np.isin(grid, list(BLOCK_TYPES))
    seen = {(sx, sy)}
    queue = [(sx, sy)]
    head = 0
    while head < len(queue):
        x, y = queue[head]
        head += 1
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in seen and walkable[ny, nx]:
                seen.add((nx, ny))
                queue.append((nx, ny))
    return seen


# ---------------------------------------------------------------------------
# 山门（gate）：所有地形整形完成后，在最终网格上开，否则掩码会错位。
# 步骤：①找山边界，沿外法线切 5 格宽矩形口子、深达内部、门外延一格当门槛；
#      ②用坦克规则（墙/水不可走、4 邻连通）BFS 验证门外能走进门内，不通则换向重试；
#      ③只有真能走进去的山体内部才放矿。
# ---------------------------------------------------------------------------
MTN_TYPES = (TYPE["mountain"], TYPE["cliff"], TYPE["peak"])
WATER_TYPES = (TYPE["deep"], TYPE["water"], TYPE["shallow"])
# 只开正东南西北四个方向：斜向的门在 20px 方格上会切出锯齿状的喇叭口，
# 门口宽窄不一（用户截图里"只有两格能进"就是这么来的）。正向门是一条
# 干净的 5 格直线，门外那一格门槛也正好是 5 格，一眼能认出来。
GATE_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
GATE_HALF = 2.5          # 半宽 → 口子净宽 5 格
GATE_MIN_CELLS = 150     # 小于此面积的山是「小障碍」，不开门
GATE_APRON = 1.2         # 向山外延伸的深度（1 格门槛）
GATE_EDGE_ROOM = 5       # 门朝外方向到地图边界至少留这么多格，避免开在贴边死胡同


def mountain_structure(grid, gate=None):
    """拆出「墙 / 山体内部」两层。

    墙：山体格子里 8 邻（含斜角）任一方向临非山的那一圈——斜角也堵死，
        坦克不可能从墙角缝里挤进去；
    内部：山体里除墙以外的格子，坦克可走。
    """
    h, w = grid.shape
    mtn = np.isin(grid, list(MTN_TYPES))
    p = np.pad(mtn, 1, mode="constant", constant_values=False)
    edge = np.zeros((h, w), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            edge |= ~p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    wall = edge & mtn
    if gate is not None:
        wall &= ~gate
    interior = mtn & ~wall
    if gate is not None:
        interior &= ~gate
    return mtn, wall, interior


def wide_mountain_interior(grid, min_radius):
    """返回能放基地的宽阔山体内部掩码。

    山体内部坦克可走（只有外圈墙带 large-cliff），内切半径 >= min_radius
    的内部块才放得下基地、且平整基地时不会挖穿外圈墙。小内部不强求。
    网格调用前已对称化，本函数不引入随机性，结果严格对称。
    """
    from scipy import ndimage as _ndi
    h, w = grid.shape
    _m, _wall, interior = mountain_structure(grid)
    if not interior.any():
        return np.zeros((h, w), dtype=bool)
    dist = _ndi.distance_transform_edt(interior)
    core = interior & (dist >= min_radius)
    lbl, n = _ndi.label(core)
    if n == 0:
        return np.zeros((h, w), dtype=bool)
    sizes = np.bincount(lbl.ravel())
    keep = np.zeros((h, w), dtype=bool)
    floor = max(200, int(0.005 * w * h))
    for cid in range(1, n + 1):
        if sizes[cid] >= floor:
            keep |= (lbl == cid)
    return keep


def _run_len(ok, x, y, dx, dy, limit):
    """从 (x,y) 沿 (dx,dy) 连续满足 ok 的格数（用于量门外有多开阔）。"""
    h, w = ok.shape
    n = 0
    cx, cy = x + dx, y + dy
    while 0 <= cx < w and 0 <= cy < h and n < limit and ok[cy, cx]:
        n += 1
        cx += dx
        cy += dy
    return n


def _land_frac(land, x, y, r):
    h, w = land.shape
    y0, y1 = max(0, y - r), min(h, y + r + 1)
    x0, x1 = max(0, x - r), min(w, x + r + 1)
    return float(land[y0:y1, x0:x1].mean())


def _gate_cells(gx, gy, nx, ny, depth, half=GATE_HALF, apron=GATE_APRON, mtn=None):
    """沿外法线 (nx,ny) 切出的矩形口子。

    坐标分解：a = 沿法线（负=山内，正=山外），u = 沿切线（口的宽度方向）。
    门外只保留【紧贴山脚的一圈】——矩形斜着切过阶梯状山脚时，角上会伸出
    两三格棕色，看着像山体长了个瘤；这里逐格裁掉"不挨着山"的门外格，
    门槛就正好是一格。
    """
    tx, ty = -ny, nx
    cells = []
    r = int(math.ceil(depth)) + 2
    for oy in range(-r, r + 1):
        for ox in range(-r, r + 1):
            a = ox * nx + oy * ny      # 正 = 朝山外，负 = 朝山内
            u = ox * tx + oy * ty
            if -depth <= a <= apron and abs(u) <= half:
                cells.append((gx + ox, gy + oy))
    if mtn is not None:
        h, w = mtn.shape
        p = np.pad(mtn, 1, mode="constant", constant_values=False)
        keep = []
        for (cx, cy) in cells:
            if not (0 <= cx < w and 0 <= cy < h):
                continue
            if mtn[cy, cx]:
                keep.append((cx, cy))          # 山内：切墙/通道
                continue
            window = p[cy:cy + 3, cx:cx + 3]   # 山外：只留贴着山脚的一圈
            if window.any():
                keep.append((cx, cy))
        cells = keep
    return cells


def _gate_no_leak(mtn, cells, gx, gy, nx, ny, half=GATE_HALF):
    """门格（山内那些）除了门口那一圈，不许再贴到草地。

    只要真的有大半截门格侧面直接贴着草地，玩家就能从侧面走进山体——
    那是一条切穿山角的隧道，不是门。判定时把门口附近（沿法线 a≥-0.6、
    横向 |u|≤half+1.2）的邻格算作"门口"，其余位置贴到草地一律否掉。
    """
    h, w = mtn.shape
    tx, ty = -ny, nx
    cs = set(cells)
    for (cx, cy) in cells:
        if not mtn[cy, cx]:
            continue                      # 门槛自己在山外，跳过
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                x2, y2 = cx + dx, cy + dy
                if not (0 <= x2 < w and 0 <= y2 < h):
                    continue
                if (x2, y2) in cs or mtn[y2, x2]:
                    continue
                a = (x2 - gx) * nx + (y2 - gy) * ny
                u = (x2 - gx) * tx + (y2 - gy) * ty
                if a < -0.6 or abs(u) > half + 1.2:
                    return False
    return True


def _gate_check(grid, mtn, wall, cells, gx, gy, nx, ny, depth):
    """局部 BFS：门外 2 格 → 门内最深一格，必须真的走得通。

    判定规则和游戏里完全一致：墙(large-cliff)不可走、水不可走、4 邻连通。
    这一步是「坦克能不能进去」的唯一可信验证，不能省。
    """
    h, w = grid.shape
    R = int(depth) + 9
    x0, x1 = max(0, int(gx - R)), min(w, int(gx + R) + 1)
    y0, y1 = max(0, int(gy - R)), min(h, int(gy + R) + 1)
    water = np.isin(grid[y0:y1, x0:x1], list(WATER_TYPES))
    block = wall[y0:y1, x0:x1].copy()
    for (cx, cy) in cells:
        if x0 <= cx < x1 and y0 <= cy < y1:
            block[cy - y0, cx - x0] = False
    passable = (~water) & (~block)
    H, W = passable.shape
    sx, sy = int(round(gx + nx * 2)) - x0, int(round(gy + ny * 2)) - y0
    tx, ty = int(round(gx - nx * depth)) - x0, int(round(gy - ny * depth)) - y0
    if not (0 <= sx < W and 0 <= sy < H and 0 <= tx < W and 0 <= ty < H):
        return False
    if not passable[sy, sx] or not passable[ty, tx]:
        return False
    seen = np.zeros((H, W), dtype=bool)
    stack = [(sx, sy)]
    seen[sy, sx] = True
    while stack:
        cx, cy = stack.pop()
        if cx == tx and cy == ty:
            return True
        for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ax, ay = cx + ddx, cy + ddy
            if 0 <= ax < W and 0 <= ay < H and passable[ay, ax] and not seen[ay, ax]:
                seen[ay, ax] = True
                stack.append((ax, ay))
    return False


def carve_gates(grid, seed):
    """在最终地形上开山门，返回 (gate_mask, enterable_interior)。

    gate_mask 可能包含山外一格（门槛），渲染时一并画成山体色。
    enterable_interior 只含「从山外真的走得到」的山体内部——矿池只放这里。
    """
    h, w = grid.shape
    gate = np.zeros((h, w), dtype=bool)
    # side_dir：门两侧"崖壁"应该朝向门的那条边（按 RIDGE_N/E/S/W 位存）。
    # 门本身是山体色，全靠这两条侧壁把"切开的山口"和"山脚"区分开。
    side_dir = np.zeros((h, w), dtype=np.uint8)
    mtn, wall0, _ = mountain_structure(grid)
    if not mtn.any():
        return gate, np.zeros((h, w), dtype=bool), side_dir

    from scipy import ndimage as _ndi
    water = np.isin(grid, list(WATER_TYPES))
    land = ~water
    lbl, ncomp = _ndi.label(mtn)
    sizes = np.bincount(lbl.ravel())

    p = np.pad(mtn, 1, mode="constant", constant_values=False)
    edge = np.zeros((h, w), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            edge |= ~p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    edge &= mtn

    rng = random.Random((seed * 7919 + 104729) & 0x7FFFFFFF)

    interior0 = mtn & ~wall0
    # 山体厚度场：门内最深那格必须离任何一个山外格 ≥ 2 格，
    # 否则这条"门"其实是从薄山脊上切穿了，两头都漏。
    thick_map = _ndi.distance_transform_edt(mtn)
    for cid in range(1, ncomp + 1):
        n_cells = int(sizes[cid])
        if n_cells < GATE_MIN_CELLS:
            continue
        ys, xs = np.nonzero((lbl == cid) & edge)
        if not len(xs):
            continue
        # 山越大门越多：150~900 两扇，900~2200 三扇，更大四扇。
        n_gates = 2 + (1 if n_cells >= 900 else 0) + (1 if n_cells >= 2200 else 0)
        min_sep = max(13.0, math.sqrt(n_cells) * 0.55)
        order = list(range(len(xs)))
        rng.shuffle(order)
        placed = []
        for idx in order:
            if len(placed) >= n_gates:
                break
            gx, gy = int(xs[idx]), int(ys[idx])
            if any(math.hypot(gx - px, gy - py) < min_sep for px, py in placed):
                continue

            # 选朝向：门外越开阔、山体越厚越好。这样门不会开在墙角、
            # 也不会朝着一格宽的地峡或海面。
            best = None
            for dx, dy in GATE_DIRS:
                L = math.hypot(dx, dy)
                nx, ny = dx / L, dy / L
                # 朝外方向若几步就撞到地图边界，门就开在贴边的窄条上：
                # 门槛外一格即虚空，兵站在边界上进退不得（山体贴边时尤其明显）。
                # 排除这种朝向，让门改开在朝地图内部的一侧。
                if dx > 0: _edge_room = w - 1 - gx
                elif dx < 0: _edge_room = gx
                elif dy > 0: _edge_room = h - 1 - gy
                else: _edge_room = gy
                if _edge_room < GATE_EDGE_ROOM:
                    continue
                if _run_len(land & ~mtn, gx, gy, dx, dy, 12) < 2:
                    continue
                ox, oy = int(round(gx + nx)), int(round(gy + ny))
                if not (0 <= ox < w and 0 <= oy < h) or not land[oy, ox]:
                    continue
                frac4 = _land_frac(land, ox, oy, 4)
                if frac4 < 0.70:
                    continue
                # 从墙格沿 -n 往里走，第一次碰到「山体内部」的步数 = 门深。
                # 不能拿"连续墙格数"当深度：山脊只有一两格宽时，沿脊走十格
                # 都还是墙，门就会变成一条贴着山脚的长条（截图里那种大棕块）。
                depth0 = None
                for k in range(1, 8):
                    tx2, ty2 = int(round(gx - nx * k)), int(round(gy - ny * k))
                    if not (0 <= tx2 < w and 0 <= ty2 < h) or not mtn[ty2, tx2]:
                        break
                    if interior0[ty2, tx2]:
                        depth0 = k + 1
                        break
                if depth0 is None:
                    continue            # 这是一条窄山脊，没有内部，不适合开门
                score = (frac4 * 10.0
                         + _run_len(land & ~mtn, gx, gy, dx, dy, 12) * 0.8
                         - depth0 * 0.35)
                if best is None or score > best[0]:
                    best = (score, nx, ny, depth0)
            if best is None:
                continue

            _score, nx, ny, depth0 = best
            for extra in (0, 1, 2):
                depth = min(7, depth0 + extra)
                cells = _gate_cells(gx, gy, nx, ny, depth, mtn=mtn)
                if len(cells) < (GATE_HALF * 2.0) * (depth + 1.0) * 0.45:
                    continue
                if any(not land[y2, x2] for x2, y2 in cells):
                    continue          # 别把门开到水里
                if not _gate_no_leak(mtn, cells, gx, gy, nx, ny):
                    continue          # 山太薄，门格侧面直接贴草地 → 隧道，否掉
                if not _gate_check(grid, mtn, wall0, cells, gx, gy, nx, ny, depth):
                    continue          # 口子被墙角挡住 / 深度不够 → 加深重试
                for x2, y2 in cells:
                    gate[y2, x2] = True
                # 侧壁：贴着门左右两边的那排山体格，画一道朝门内的短崖线，
                # 门口就从"山脚断了"变成"两壁夹着一条坡道"。
                tx, ty = -ny, nx
                for (x2, y2) in cells:
                    if not mtn[y2, x2]:
                        continue
                    u = (x2 - gx) * tx + (y2 - gy) * ty
                    if abs(u) < GATE_HALF - 1.2:
                        continue            # 只取最外侧两排
                    for sgn in (1, -1):
                        sx2 = int(round(x2 + sgn * tx))
                        sy2 = int(round(y2 + sgn * ty))
                        if not (0 <= sx2 < w and 0 <= sy2 < h):
                            continue
                        if not mtn[sy2, sx2] or gate[sy2, sx2]:
                            continue
                        if not wall0[sy2, sx2]:
                            continue        # 只给真正的"墙"补侧壁，内部不描线
                        dx2, dy2 = x2 - sx2, y2 - sy2
                        bit = RIDGE_N if dy2 < 0 else RIDGE_S if dy2 > 0 else (
                            RIDGE_E if dx2 > 0 else RIDGE_W)
                        side_dir[sy2, sx2] |= np.uint8(bit)
                placed.append((gx, gy))
                break

    # 哪些山体内部真的走得到：统一按「墙不可走」做一次全图连通标记，
    # 山外任何一块可走陆地都算外面，能连上的内部才算能进。
    _m, wall, interior = mountain_structure(grid, gate)
    passable = land & ~wall
    plbl, _pn = _ndi.label(passable)
    outside_ids = np.unique(plbl[~mtn & passable])
    outside_ids = outside_ids[outside_ids > 0]
    enterable = np.zeros((h, w), dtype=bool)
    if len(outside_ids):
        reach = np.isin(plbl, outside_ids)
        enterable = interior & reach
    return gate, enterable, side_dir
# ---------------------------------------------------------------------------
# 单张地图生成
# ---------------------------------------------------------------------------

# 环境主题：只替换可通行地表，绝不动水面、山体与通行属性。
BIOMES = ("mixed", "temperate", "desert", "snow")


def apply_biome(grid, biome, seed, symmetry="rotational"):
    """按环境主题给陆地换肤。返回 (grid, bmap)。

    bmap 是逐格的 biome 编号，和地形解耦：山体靠它决定用哪套材质图集。
    编号 0 草原 / 1 沙漠 / 2 雪原 / 3 干旱裸岩（地表仍是草，山是土色的）。

      mixed     陆地切成 4 块独立气候区（雪原 / 草原 / 裸岩 / 沙漠），
                每块都是连片的大区域，边界用低频噪声 + 多数投票磨过
      temperate 保持原样，山全部是草山
      desert    整片陆地换成沙地（官方 Desert 图 92% 都是沙）
      snow      整片陆地换成雪地

    【为什么要"大块"】早先 mixed 只用一张 `dry > 0.80` 的噪声把草换成沙，
    结果沙斑像撒芝麻一样嵌在草原里，一块一块互不相连。现实里沙漠、草原、
    雪原都是按气候带整片铺开的，不会互相嵌套。现在改成低频分区 + 连通域
    过滤：小于 3% 陆地面积的碎块一律并进邻居，剩下的都是整片。
    """
    grid = grid.copy()  # 写时复制：换肤只产出新网格，不改入参
    biome = (biome or "mixed").strip().lower()
    if biome not in BIOMES:
        biome = "mixed"
    h, w = grid.shape
    bmap = np.zeros((h, w), np.uint8)

    land5 = np.isin(grid, [TYPE["grass"], TYPE["forest"], TYPE["hill"],
                           TYPE["dirt"], TYPE["sand"]])

    if biome == "temperate":
        return grid, bmap

    if biome == "desert":
        grid[land5] = TYPE["sand"]
        bmap[:] = 1
        return grid, bmap

    if biome == "snow":
        grid[land5] = TYPE["snow"]
        bmap[:] = 2
        return grid, bmap

    # ---- mixed：4 块独立气候区 ----
    # 整张陆地（含山体）都参与分区，山才不会在两种气候的交界处变成
    # 一张孤零零的"外来贴图"。
    land = ~np.isin(grid, [TYPE["deep"], TYPE["water"], TYPE["shallow"]])
    # 气候场用 VP 全分辨率逐像素采样 + 域扭曲，和高度场同一套。
    # 旧版 noise_field 在 7x7 稀疏格点上算再双线性插值：格子内部等值线
    # 是直线，边界因此出现直边和折角尖头（雪原切出三角形）。全分辨率
    # 采样没有插值台阶，域扭曲打乱衰减方向，边界才是自然曲线。
    cell_c = max(16.0, min(w, h) / 3.2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    NX, NY = xx / cell_c, yy / cell_c
    vq1 = VP(seed + 656561); vq2 = VP(seed + 656562)
    wx = vq1.fbm(NX, NY, 3); wy = vq2.fbm(NX, NY, 3)
    vc = VP(seed + 656565)
    zone = vc.fbm(NX + 0.9 * wx, NY + 0.9 * wy, 4)
    zone = symmetrize(zone.astype(np.float32), symmetry)
    lo, hi = float(zone.min()), float(zone.max())
    zn = (zone - lo) / max(1e-6, hi - lo)

    vals = zn[land]
    if vals.size < 400:
        return grid, bmap

    try:
        from scipy import ndimage as _ndi_b
        # 只在【连续场】上做极轻高斯平滑，压掉单格毛刺但保留曲线形态。
        # 绝不再对离散标签做 uniform_filter+argmax 多数投票——box 滤波取
        # 众数会把弯曲边界磨成轴对齐的直角阶梯，这正是"像切下来"的根源。
        zn_s = _ndi_b.gaussian_filter(zn, sigma=1.0)
        vals_s = zn_s[land]
    except Exception:
        zn_s, vals_s = zn, vals

    q1, q2, q3 = np.percentile(vals_s, [18, 72, 88])
    # 比例：草原 54% / 雪原 18% / 干旱裸岩 16% / 沙漠 12%。
    # 草原必须是主体——地图叫"草原"，而且官方绝大多数图也是草为底。
    z = np.zeros((h, w), np.uint8)            # 0 草原
    z[zn_s < q1] = 2                          # 2 雪原（最冷的一端）
    z[(zn_s >= q2) & (zn_s < q3)] = 3         # 3 干旱裸岩（地表是草，山是土色）
    z[zn_s >= q3] = 1                         # 1 沙漠（最干的一端）

    try:
        from scipy import ndimage as _ndi_b
        # 连通域过滤只抹掉 <0.6% 的芝麻碎块；阈值从 3% 降下来，
        # 保留气候带边缘自然伸出的半岛和弯曲，不再削成规整大块。
        min_area = max(24, int(land.sum() * 0.006))
        # 只在【陆地】上判连通：气候场也给水面算了值，若把水面算进连通域，
        # 陆地上一格孤雪/孤沙会顺着海里同气候区连成"巨块"而逃过清理，
        # 留在草地上就是一格白方块/沙方块（雪草交界、雪沙草交界都踩过）。
        zland = np.where(land, z, np.uint8(255))
        lm_lab, _lm_n = _ndi_b.label(land, structure=np.ones((3, 3), bool))
        info = []
        labs = {}
        for _k in (1, 2, 3):
            lab, n = _ndi_b.label(zland == _k)
            if n <= 0:
                continue
            labs[_k] = lab
            sizes = np.bincount(lab.ravel())
            _idx = np.flatnonzero(lab)
            if _idx.size == 0:
                continue
            _lv = lab.ravel()[_idx]
            _uniq, _first = np.unique(_lv, return_index=True)
            _lm_of = np.zeros(n + 1, np.int64)
            _lm_of[_uniq] = lm_lab.ravel()[_idx[_first]]
            for i in range(1, n + 1):
                if sizes[i]:
                    info.append((_k, i, int(sizes[i]), int(_lm_of[i])))
        # 每块陆地只保护面积最大的气候区（小岛整块一个气候时不会被误删）
        best = {}
        for _k, _i, _sz, _lm in info:
            if _sz > best.get(_lm, 0):
                best[_lm] = _sz
        _small = np.zeros_like(land)
        for _k, _i, _sz, _lm in info:
            if _sz < min_area and _sz != best.get(_lm, 0):
                _small |= labs[_k] == _i
        if _small.any():
            zland[_small] = 9
            # 水面也当成待回填，最近邻只会取陆地里的非 9 区
            _fg = (zland == 9) | (~land)
            _ind = _ndi_b.distance_transform_edt(_fg, return_distances=False,
                                                 return_indices=True)
            zland = zland[tuple(_ind)]
        # 去掉 1 格宽的气候凸起：本格四邻里 >=3 个是同一邻居气候就并进去。
        # 官方 21 格过渡表没有"三面都是别的地表"的块，硬选半边会在雪草
        # 交界留下别扭的白方块；把凸起磨掉后所有边界都能走直边/凹角表。
        for _ in range(2):
            _p = np.pad(zland, 1, mode="constant", constant_values=255)
            _c = zland
            _nb = (_p[:-2, 1:-1], _p[1:-1, 2:],
                   _p[2:, 1:-1], _p[1:-1, :-2])
            _new = _c.copy()
            for _cand in _nb:
                _cnt = sum((_n == _cand).astype(np.uint8) for _n in _nb)
                _sel = land & (_cand != _c) & (_cand != 255) & (_cnt >= 3)
                _new[_sel] = _cand[_sel]
            if np.array_equal(_new, _c):
                break
            zland = _new
        z = zland
    except Exception:
        pass

    bmap[land] = z[land]
    # 一座山只能有一种材质。山体横跨两种气候的交界时，逐格取会得到
    # "上半截草山、下半截土山"，中间一道硬缝——同一块石头上半绿下半棕，
    # 比不换材质还假。按连通域取面积最大的那一类，整座山统一。
    try:
        from scipy import ndimage as _ndi_m
        _mtn_m = np.isin(grid, [TYPE["mountain"], TYPE["cliff"], TYPE["peak"]])
        _lab, _n = _ndi_m.label(_mtn_m, structure=np.ones((3, 3), bool))
        for _i, _sl in enumerate(_ndi_m.find_objects(_lab), start=1):
            if _sl is None:
                continue
            _sub = _lab[_sl] == _i
            _vals = bmap[_sl][_sub]
            if _vals.size == 0:
                continue
            bmap[_sl][_sub] = int(np.bincount(_vals, minlength=4).argmax())
    except Exception:
        pass
    # 山体材质统一用 argmax，遇到并列票数时遍历顺序会让对称两半选到
    # 不同图集（最多十几格）。以半图为准强制镜像，和 symmetrize_grid
    # 对 grid 的处理保持一致，确保竞技地图逐格严格对称。
    if symmetry == "rotational":
        # 用 (h-1)/2 严格切半：偶数尺寸下中心两行分属前后，配对的
        # (y,x) 与 (h-1-y,w-1-x) 必落在不同半区，镜像才能全覆盖。
        # 旧的 h//2 判断会把中心附近一对都归到保留半区，漏掉 2 格。
        _first = np.broadcast_to(np.arange(h)[:, None] < (h - 1) / 2.0, (h, w))
        bmap[~_first] = bmap[::-1, ::-1][~_first]
    elif symmetry == "mirror":
        _half = np.broadcast_to(np.arange(w)[None, :] < (w - 1) / 2.0, (h, w))
        bmap[~_half] = bmap[:, ::-1][~_half]
    m_sand = land & (bmap == 1)
    m_snow = land & (bmap == 2)
    # 沙漠/雪原只换「可通行地表」；山体不在这里改，材质由 bmap 决定。
    grid[land5 & m_sand] = TYPE["sand"]
    grid[land5 & m_snow] = TYPE["snow"]
    return grid, bmap
