#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""铁锈战争（Rusted Warfare）地图生成器

用脊状分形 + 分位分层生成地形，输出标准 Tiled .tmx 地图：

  - 地形纹理由游戏官方图集提供（assets/terrain、assets/base），
    以 base64 内嵌为 embedded_png，导出的 .tmx 单文件即可分发
  - 保留官方 tileset 名称（游戏按名称识别地形，如 Mountain 不可通行）
  - 图块按官方属性表标注 water / cliff / large-cliff / block-land / res_pool
  - 山脉由脊状分形（ridged multifractal）生成，呈细长分叉的山系，
    边缘带程序复刻的立体崖壁描边；大山体开凿 2~3 个宽 3~5 格的山口，
    小山体与细长山脊保持完整作为纯障碍
  - 出生点限制在最大的连通陆块上，再做连通性复核与补路
  - 支持中心对称 / 左右镜像，地形与出生点一起镜像
  - 草丛、灌木、碎石等装饰铺在 Items 层，纯视觉不影响通行
  - 一个种子对应一张地图，批量生成时种子依次 +1
"""

import base64
import io
import math
import os
import random
import sys
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

TILE = 20
ASSET_DIR = Path(__file__).resolve().parent / "assets"
TERRAIN_DIR = ASSET_DIR / "terrain"
BASE_DIR = ASSET_DIR / "base"

# ---------------------------------------------------------------------------
# 官方图集定义
# key: (tileset 名称, png, 列数, 行数, 可平铺变体 tile id, 图块属性)
# ---------------------------------------------------------------------------
# 只保留实际用到的图集。通行性由图集名决定（Mountain 不可走、Water 限船），
# 图块属性只给装饰物用（res_pool 等）；地形图块本身不带 cliff/block-land。
# MTN_CLIFF_TIDS：21 格崖壁图集里属于「墙」的 8 格（九宫格外环）；
# t4 台面、t9/t12 空位均不带 large-cliff。
MTN_CLIFF_TIDS = [0, 1, 2, 3, 5, 6, 7, 8]

# 山体外墙（崖壁）通行属性。默认 large-cliff：仅大型机甲 + 运输机降落可过；
# 实验开关「更难以通行的山体」开启时切为 lava-cliff：所有单位都不可通行。
WALL_ATTR = "large-cliff"

TILESETS = [
    ("deep_water", "Deep Water",     "deepwater.png",    1,  1,  [0],                          ["water"]),
    ("water",      "Water",          "water.png",        1,  1,  [0],                          ["water"]),
    ("shallow",    "Shallow Water",  "shallowwater.png", 3,  2,  [0, 1, 3],                    ["water"]),
    ("sand",       "Sand",           "sand.png",         7,  6,  [0],                          []),
    ("snow",       "Snow",           "snow.png",         8, 10,  [0],                          []),
    ("grass",      "Long Grass",     "longgrass.png",    5,  10, [0, 1, 2],                    []),
    ("dirt",       "Dirt",           "dirt.png",         5,  2,  [0],                          []),
    # Mountain 无通行属性：山体内部坦克可走；只最外圈墙带 large-cliff；
    # 门 = 把墙的一段切成可通行图块，坦克经门入山。
    ("mountain",   "Mountain",       "mountain.png",     7,  5,  [0, 1, 2],                  []),
    ("stone",      "Stone",          "stone.png",        6,  6,  [12],                         []),
    # 山→空地崖壁图集 mountain2mountain_ridge.png（3x7=21 格），圆角立面带
    # alpha 透明边，与草地无缝相接。同一张图挂两份：
    #   mtn_cliff     带 large-cliff → 四正邻低地的最外圈墙；
    #   mtn_cliff_int 无属性         → 内凹角补线（四邻全山，须可走）。
    # 六种山体材质共用这 21 格，只换台面 t4 的材质（逐像素比对官方一致）：
    # mountain/longgrass/sand/snow/stone/dirt，崖壁线不变。
    # t9/t12 空位、t4 台面不带 cliff；外环 t0~t8 是墙；内凹角 t10/t11/t13/t14
    # 官方带 cliff，但四正全山仅斜角可挤入，这里保持可走、只借它补线。
    ("mtn_cliff",     "Mountain Cliff",         "mtn2mtn_ridge.png",          3, 7, MTN_CLIFF_TIDS, ["large-cliff"]),
    ("mtn_grass_ridge", "Mountain Cliff Grass", "mtn2longgrass_ridge.png",    3, 7, MTN_CLIFF_TIDS, ["large-cliff"]),
    ("mtn_sand_ridge",  "Mountain Cliff Sand",  "mountain2sand_ridge.png",    3, 7, MTN_CLIFF_TIDS, ["large-cliff"]),
    ("mtn_snow_ridge",  "Mountain Cliff Snow",  "mountain2snow_ridge.png",    3, 7, MTN_CLIFF_TIDS, ["large-cliff"]),
    ("mtn_stone_ridge", "Mountain Cliff Stone", "mountain2stone_ridge.png",   3, 7, MTN_CLIFF_TIDS, ["large-cliff"]),
    ("mtn_dirt_ridge",  "Mountain Cliff Dirt",  "mountain2dirt_ridge.png",    3, 7, MTN_CLIFF_TIDS, ["large-cliff"]),
    ("mtn_cliff_int", "Mountain Cliff Inner",   "mtn2mtn_ridge.png",    3, 7, [], []),
    # 官方「山 → 草地」过渡图集（mountain2longgrass_flat.png，3 列 x 7 行）。
    # 铺在崖壁【外侧】一格，棕绿以斑点渐变相接，山脚才不会像贴纸描边。
    # 两层是叠加关系：崖壁负责高度，过渡负责软化山脚。
    ("mtn_grass", "Mountain LongGrass Flat", "mtn2longgrass_flat.png", 3, 7, [], []),
    # 官方另外三张同构的山脚过渡图（同样 3 列 x 7 行、同样的方向排列）。
    # 沙漠/雪原/泥地上必须用对应的一张：拿草地版盖到沙面上会露出一圈绿边。
    ("mtn_sand", "Mountain Sand Flat", "mountain2sand_flat.png", 3, 7, [], []),
    ("mtn_snow", "Mountain Snow Flat", "mountain2snow_flat.png", 3, 7, [], []),
    ("mtn_dirt", "Mountain Dirt Flat", "mountain2dirt_flat.png", 3, 7, [], []),
    # 纯山面 + large-cliff：当前无代码引用（外圈走 mtn_cliff），但删掉会改
    # 后面所有图集的 firstgid，不值得为一个没用的 key 动全局编号。
    # 判断「官方怎么用某套图」须先扫全部 77 张统计用量，别随手挑一张——
    # Two Sides 是平顶高原（不用崖壁），Hills/Valley Arena 才大量用 ridge。
    ("mtn_blk", "Mountain Block", "mountain.png", 7, 5, [], ["large-cliff"]),
]

# key -> (png, cols)，用于取图块原图
TILESET_SRC = {k: (png, cols) for k, _n, png, cols, _r, _v, _p in TILESETS}

TYPE_NAMES = ["deep", "water", "shallow", "sand", "grass", "forest",
              "dirt", "hill", "mountain", "cliff", "lava", "snow", "peak"]
TYPE = {n: i for i, n in enumerate(TYPE_NAMES)}

BLOCK_TYPES = {TYPE["deep"], TYPE["water"], TYPE["shallow"],
               TYPE["mountain"], TYPE["cliff"], TYPE["lava"], TYPE["peak"]}
SOFT_MOUNTAIN = {TYPE["mountain"]}
HARD_CLIFF = {TYPE["cliff"]}

GID_INFO = {}
TYPE_GIDS = {}

# 每种地形用哪些图块。注意：不同地形可以共用同一个图集的不同图块，
# 例如森林和草地都来自 longgrass.png —— 但森林用的是同一批图块，
# 靠高密度灌木装饰来区分（详见 DECO_RULES）。
TERRAIN_SOURCES = {
    # 【官方只有一种海】官方 Beach landing 的整片海面采样是
    # (17,82,177)/(19,84,179)，正是 shallowwater.png 的 t0/t1/t3；
    # 官方从来没有"深海深蓝 + 浅海亮蓝"的分层。之前 deep/water/shallow
    # 各用一张图，海上出现三道色带，用户说的"贴图完全用错了"就是它。
    "deep":     ("shallow",    [0]),
    "water":    ("shallow",    [0]),
    "shallow":  ("shallow",    [0]),
    "sand":     ("sand",       [0, 9, 12]),
    # 雪原：snow.png 只有 t0 是可平铺的纯雪，t1/t2 是冰圈/冰刺，
    # 只能极少量点缀，否则整片雪地会变成满屏冰疙瘩。
    "snow":     ("snow",       [0]),
    "grass":    ("grass",      [0, 1, 2]),
    # 森林底色直接用草地，靠高密度灌木装饰形成"林地"。
    # 曾试过用 longgrass 的深色灌木冠层(29/30/31/35/36)铺底，但它们是
    # 独立的树丛图案，平铺后会出现明显的规则网格，比纯色更难看。
    "forest":   ("grass",      [0, 1, 2]),
    # 丘陵用草地纹理：官方地图的山是直接压在草地上的，丘陵若用泥土色，
    # 会沿等高线在山外勾出一圈深棕「护城河」，比没有过渡更假。
    "hill":     ("grass",      [0, 1, 2]),
    "dirt":     ("dirt",       [0, 1, 2]),
    # 山顶与山坡都用官方 Mountain 图集的棕色地表 + 岩石/陨坑装饰，
    # 和官方地图一致；不再用灰色 Stone 图集当山顶（灰石头不像山）。
    "mountain": ("mountain",   [0, 1, 2]),
    "cliff":    ("mountain",   [0, 1, 2]),
    "peak":     ("mountain",   [0, 1, 2]),
}

# 官方图集的完整变体用法。
#
# 之前每种地形只取 3 个「纯色」图块，官方图集里大量带石头、土坑、灌木、花草的
# 变体全部闲置——这正是原版地图看起来细腻、我们的图像贴了一张平涂色的原因。
# 这里按「绝大多数纯地表 + 少量点缀」的权重把整张图集用起来：
#   权重和 = 1000，按格坐标哈希取，既随机又完全可复现。
VARIANT_POOLS = {
    # longgrass：0/1/2 纯草三档明度；整格大灌木/树冠铺满会成绿方块，弃用，
    # 只留极稀疏小土坑点缀。
    "grass": [(0, 965), (1, 15), (2, 15), (5, 2), (6, 2), (7, 1)],
    # 森林：底色仍是草地，靠低密度树冠块 + 灌木装饰形成"林相"
    "forest": [(0, 900), (1, 25), (2, 25), (15, 14), (16, 14), (17, 8),
               (29, 9), (30, 5), (35, 5)],
    # mountain.png：0/1/2 纯山体（整格棕色碎石，唯一可平铺的底纹）。
    # 6/7/8 是自带灰色巨石的格子、9 是土坑、13/28 是仙人掌/大石——这些
    # 都是"单格装饰"，占满整格。一旦混进平铺池，山体上就冒出一块块灰色
    # 巨石，看着像贴图错位。碎石改由 Items 层的小 rock 装饰表达。
    # mountain.png：逐格实测与纯底纹的差异，只有 0/1/2 是"纯山体"，
    # 7/8 是自带小碎石的格子，9 是散石，10~12 是【18px 的环形土坑】，
    # 13 是仙人掌，21/22 是 2x2 大灰岩的碎片。
    # 之前把 10~12、21、22 也铺进山体，结果整座山都是同心圆和大石块，
    # 用户原话"这么难看的地形，不要这种地形"。现在只留纯底纹。
    "mountain": [(0, 970), (1, 20), (2, 10)],
    # sand.png：0 纯沙，7/8/9 沙坑，10~12 沙地植被
    # 沙地：t10/t11 是"整格带绿植的沙丘"，平铺在沙漠上就是一格一格
    # 的小绿方块，远看像撒了一地青菜（用户截图里那片绿点）。整段拿掉，
    # 只留纯沙 + 深浅沙纹。
    "sand": [(0, 955), (7, 22), (8, 14), (9, 6), (12, 3)],
    # 雪地：纯雪占绝大多数；t1 冰圈、t2 冰刺只是稀疏点缀
    "snow": [(0, 960), (1, 26), (2, 10)],
    # dirt.png 5x2 全部是纯泥土的不同纹理，全部用上
    "dirt": [(0, 260), (1, 200), (2, 180), (3, 130), (4, 110),
             (5, 70), (6, 30), (7, 8), (8, 4), (9, 2)],
    # 丘陵：和草地同图集，权重基本一致，避免草地与丘陵交界出现色带
    "hill":  [(0, 965), (1, 15), (2, 15), (5, 2), (6, 2), (7, 1)],
    # 峰顶与山坡同一套底纹：官方地图上没有"灰岩峰"，山顶就是更高的
    # 同一片山体。Stone 图集只做极稀疏的裸岩点缀（见 terrain_to_gids）。
    "peak": [(0, 970), (1, 20), (2, 10)],
}

# 山体按高程分层用不同材质（均取自官方 mountain.png）：高处略多小碎石，
# 低处仍是纯碎石底纹，表达"越往上越嶙峋"而不满山灰石。
# 只用 0/1/2（碎石三档明度）+ 7/8（自带小碎石）。
MTN_LEV_POOLS = {
    1: [(0, 975), (1, 15), (2, 10)],
    2: [(0, 968), (1, 18), (2, 12), (7, 8)],
    3: [(0, 962), (1, 18), (2, 12), (7, 8)],
    4: [(0, 956), (1, 18), (2, 12), (8, 14)],
}

# 装饰物：官方 decoration.png（透明底，铺 Items 层，不影响通行）。
# 铁律：只用「单格完整素材」，多格大件的单格是碎片（半棵树/半块石），禁用。
# 土坑 10/11/12 虽完整，但是 18px 环，平铺满山是圈，也停用。
# 完整单格：2 3 4 7 8 9 10 11 12 14 15 16 17 19。
DECO_TILES = {
    "tuft":   [2, 3, 4],   # 草丛（由疏到密，全部单格完整）
    "rock":   [7, 8, 9],   # 碎石（全部单格完整）
    "bush":   [17, 19],    # 小灌木（单格完整；17 是带土的小树，19 是矮灌木）
}
DECO_GIDS = {}
TYPE_GID_POOL = {}          # 地形类型 -> 可用 GID 列表（由图集基址推算）
TILESET_BASE = {}           # 图集 key -> firstgid


def _b64_png(data):
    return base64.b64encode(data).decode("ascii")


# ---------------------------------------------------------------------------
# 崖沿（ridge）图块 —— 官方地图「高度差」的来源
# 台地外沿：深红褐折线 + 土色唇边 + 窄软阴影；通行靠 large-cliff 属性生效。
# 原版 ridge 图集未随素材导出，按官方截图像素剖面复刻：底色仍用官方 PNG，
# 只在最外 3px 叠崖沿（从高到低：141,101,85→86,38,22→25,7,7→46,33,27→97,70,57）。
# ---------------------------------------------------------------------------
RIDGE_N, RIDGE_E, RIDGE_S, RIDGE_W = 1, 2, 4, 8
RIDGE_NE, RIDGE_SE, RIDGE_SW, RIDGE_NW = 16, 32, 64, 128
RIDGE_DIRS = [(RIDGE_N, 0, -1), (RIDGE_E, 1, 0), (RIDGE_S, 0, 1), (RIDGE_W, -1, 0),
              (RIDGE_NE, 1, -1), (RIDGE_SE, 1, 1), (RIDGE_SW, -1, 1), (RIDGE_NW, -1, -1)]

# ridge 图集方向语义（逐像素量得，与 flat 同编号同侧；当前不用于画台地）：
# t1/t7/t3/t5 = 低地在南/北/东/西；t0/t2/t6/t8 = 右下/左下/右上/左上；t4 纯台面。
# 不用它画山体内部：内部 lev 边界全是 45° 锯齿，这套图块首尾接不上，
# 会渲成一串断续爪印。官方 Hills 山体 100% 是 mountain.png t0。

# ---- 官方 21 格 flat 图集方向表（解析 77 张官方 TMX 全量反查，命中 99%~100%）----
#   n4: N→t7 E→t3 S→t1 W→t5；N+E→t18 N+W→t20 S+E→t12 S+W→t14
#   n4=0 且单个斜角: NE→t6 SE→t0 SW→t2 NW→t8
# 注意：t12/t14/t18/t20 是「三面低地」凹角块；t0/t2/t6/t8 是「四面山、斜角
# 漏低地」补角块。两组对调会糊出绿方块/直角缺口，勿混。
FLAT_SIDE = {RIDGE_N: 7, RIDGE_E: 3, RIDGE_S: 1, RIDGE_W: 5}
FLAT_CORNER = {RIDGE_N | RIDGE_E: 18, RIDGE_N | RIDGE_W: 20,
               RIDGE_S | RIDGE_E: 12, RIDGE_S | RIDGE_W: 14}
FLAT_DIAG = {RIDGE_NE: 6, RIDGE_SE: 0, RIDGE_SW: 2, RIDGE_NW: 8}


def flat_pick(n4, nd):
    """按官方表选 flat 图块序号；返回 None 表示这一格不该铺过渡块。

    n4 = 四正邻格是低地的位掩码（N=1 E=2 S=4 W=8）
    nd = 四斜邻格是低地的位掩码（NE=1 SE=2 SW=4 NW=8）
    """
    if n4 in FLAT_SIDE:
        return FLAT_SIDE[n4]
    if n4 in FLAT_CORNER:
        return FLAT_CORNER[n4]
    if n4 == 0:
        if nd in FLAT_DIAG:
            return FLAT_DIAG[nd]
        # 两个以上斜角同时漏低地：官方数据里没有稳定对应，取第一个
        for _b in (RIDGE_NE, RIDGE_SE, RIDGE_SW, RIDGE_NW):
            if nd & _b:
                return FLAT_DIAG[_b]
        return None
    # 三面低地：官方采样量小且不一致，取缺口对面那条直边（半格土最厚）
    _open = (~n4) & 15
    return FLAT_SIDE.get(_open)


# ---- 官方 21 格 ridge 图集方向表（逐像素量得，六套图集分组朝向一致）----
# 三组几何不同，勿混用：
#   直边 t1/t3/t5/t7：草在南/东/北/西（单边表同 flat）。
#   凹角 t0/t2/t6/t8：岩石占 79~87%，缺口在 SE/SW/NE/NW；用于「四正全山、
#         仅一斜邻低地」，山包住低地尖角。
#   凸角 t10/t11/t13/t14：低地占 77~85%，岩石只在朝山内侧一角，
#         t10/t11/t13/t14 岩石分别在 NW/NE/SW/SE；墙往外拐时用。
# 凸角误用凹角会让岩石顶到转角外沿（四角冒棕方块、墙线撑到山外）。
RIDGE_SIDE = FLAT_SIDE
RIDGE_CORNER = {RIDGE_N | RIDGE_W: 14, RIDGE_N | RIDGE_E: 13,
                RIDGE_S | RIDGE_E: 10, RIDGE_S | RIDGE_W: 11}


def ridge_pick(n4, nd):
    """按官方 ridge 表选图块序号；None 表示这一格没有低地，不铺墙线。"""
    if n4 in RIDGE_SIDE:
        return RIDGE_SIDE[n4]
    if n4 in RIDGE_CORNER:
        return RIDGE_CORNER[n4]
    if n4 == 0:
        if nd in FLAT_DIAG:
            return FLAT_DIAG[nd]
        for _b in (RIDGE_NE, RIDGE_SE, RIDGE_SW, RIDGE_NW):
            if nd & _b:
                return FLAT_DIAG[_b]
        return None
    # 三面低地（n4 有三位）：本格是"凸出一格的山齿"，即转角处的那个尖。
    # 图块只有两半，画不下三面低地，只能画"山占哪一半"。
    # 官方 Kingdoms 反查：低地 N/E/S（山在 W）→ t3，低地 N/S/W（山在 E）→ t5。
    # t3 = 低地在 E、t5 = 低地在 W，所以要拿【山方向的对向】去查 RIDGE_SIDE。
    # 旧写法直接拿山方向查，t3/t5、t1/t7 正好互换——转角的墙就此 180° 反。
    _open = (~n4) & 15
    _face = {RIDGE_N: RIDGE_S, RIDGE_E: RIDGE_W,
             RIDGE_S: RIDGE_N, RIDGE_W: RIDGE_E}.get(_open, 0)
    return RIDGE_SIDE.get(_face)


_ry, _rx = np.mgrid[0:TILE, 0:TILE].astype(np.float32)
_RPY = _ry + 0.5
_RPX = _rx + 0.5

RIDGE_R = 9.5           # 转角圆弧半径（px）——接近半格，让相邻格的圆弧能接成连续曲线，消掉方块锯齿
# 图块上是否直接画崖沿。开着会在 20px 网格上画出 90° 台阶（这是网格的物理
# 极限）；官方那张图的边缘是引擎按地形轮廓实时描的，任意角度都平滑。
# 关掉后图块只负责底色 + large-cliff 属性，预览图另用「平滑等值线」描边。
# 崖壁/圆角直接烘焙进内嵌 tileset 的图块，游戏里真实生效（不是只画预览）。
RIDGE_DRAW = True
CORNER_ON = False
RIDGE_LEVELS = (0.90, 2.40, 3.60, 5.00)   # 红棕 / 纯黑 / 暗 / 亮唇 的分界

_RIDGE_FAMILIES = {}    # family -> (png, cols, tid, strength)

# 各崖沿底色：直接取官方图集的纯地表块，纹理与地面完全连续
# strength：山体崖壁要"突出"（0.95），草地/沙地的台地线要收敛（0.42）
_RIDGE_FAMILIES.update({
    "mountain": ("mountain.png", 7, 0, 0.95),
    # 山体内部台地之间的台阶线：坦克能过，只是高度差，所以强度压低，
    # 看起来是"一级台地"而不是又一道墙。
    # 台地边界只留极弱的一层过渡：图块拼出来的台地线必然是 90° 折线，
    # 一旦画清楚就变成"一圈圈方框"，比没有还糟。所以它的作用仅仅是
    # 让明度分层的边界不至于硬拼，强度压到 0.30。
    "terrace":  ("mountain.png", 7, 0, 0.30),
    "peak":     ("mountain.png", 7, 0, 0.95),
    # 台地等级越高，底色越亮：官方山体的"一级级往上"不只靠黑线，
    # 更靠每级之间那点明度差，否则线看起来只是画上去的框。
    # 四级台地底纹：同一张纯地表，按 MTN_TINT 调明度。strength=0
    # 表示它只负责底色，不画崖壁（崖壁由 mountain / terrace 家族画）。
    "mtn1":     ("mountain.png", 7, 0, 0.0),
    "mtn2":     ("mountain.png", 7, 0, 0.0),
    "mtn3":     ("mountain.png", 7, 0, 0.0),
    "mtn4":     ("mountain.png", 7, 0, 0.0),
    "grass":    ("longgrass.png", 5, 0, 0.34),
    "sand":     ("sand.png", 7, 0, 0.42),
    "dirt":     ("dirt.png", 5, 0, 0.40),
    # 门：和山体内部同一种棕色地表（用户要求"颜色改得跟山一样"）。
    # 可读性不靠颜色对比，而靠两条硬线索：
    #   * 门口那段近黑色的崖壁折线被整段切开（宽 5 格）；
    #   * 门口往山外的草地里多铺一格山体色门槛。
    # 不在 cliff 家族里，所以不画崖壁、不带属性；block=False 可通行。
    "gate":     ("mountain.png", 7, 0, 0.95),
})
# 山脚过渡带 = 官方 flat 图集（每底材 21 格）：铺在【山体格】上，把靠低地
# 半格画成低地色，让低地咬进山体半格；低地格保持原图。方向五图一致：
# t1/t7/t3/t5=低地在南/北/东/西，t12/14/18/20 凹角、t0/2/6/8 补角。
# 前缀：空=草 s=沙 w=雪 d=泥 h=浅水。
_EDGE_SRC = (("", "mtn2longgrass_flat.png"), ("s", "mountain2sand_flat.png"),
             ("w", "mountain2snow_flat.png"), ("d", "mountain2dirt_flat.png"),
             ("h", "mountain2shallowwater_flat.png"))
for _pre, _png in _EDGE_SRC:
    for _i in range(21):
        _RIDGE_FAMILIES["flat%s%d" % (_pre, _i)] = (_png, 3, _i, 0.0)
        _RIDGE_FAMILIES["edge%s%d" % (_pre, _i)] = (_png, 3, _i, 0.92)

# 墙 = 官方 A2B - Ridge 图集（半格台面 + 深棕崖壁线 + 半格低地）。
# 77 张官方地图逐格反查：单边表与 flat 相同（N/E/S/W→t7/t3/t1/t5，
# 斜角→t8/t6/t0/t2）。一格含山面+崖线+低地，正是原版山缘墙画法；
# flat 同位置是平缓坡（无线），只能做山坡不能做墙。
_EDGE_RIDGE_SRC = (("", "mtn2longgrass_ridge.png"),
                   ("s", "mountain2sand_ridge.png"),
                   ("w", "mountain2snow_ridge.png"),
                   ("d", "mountain2dirt_ridge.png"),
                   ("h", "mountain2shallowwater_ridge.png"))
for _pre, _png in _EDGE_RIDGE_SRC:
    if not (TERRAIN_DIR / _png).exists():
        continue
    for _i in range(21):
        _RIDGE_FAMILIES["rg%s%d" % (_pre, _i)] = (_png, 3, _i, 0.0)

# 山脚过渡图集补齐石头/山对山两张：山脚下如果是裸岩或另一层山，要用对应
# 的那一张，否则会在石面上糊一圈草色、在山脚下糊一圈沙色。
# 影子尾巴：山脚过渡块之外再铺一圈，只压暗、不改底纹。
# 一格 20px 的过渡块最多画出半格坡，缩到全图尺度就是一条细线；
# 真山脚的影子要跨两格才读得出来。
_RIDGE_FAMILIES["sh_g"] = ("longgrass.png", 5, 0, 0.0)
_RIDGE_FAMILIES["sh_s"] = ("sand.png", 7, 0, 0.0)
_RIDGE_FAMILIES["sh_w"] = ("snow.png", 8, 0, 0.0)
_RIDGE_FAMILIES["sh_d"] = ("dirt.png", 5, 0, 0.0)
_RIDGE_FAMILIES["flat_stone"] = ("mountain2stone_flat.png", 3, 1, 0.0)
_RIDGE_FAMILIES["flat_mtn"] = ("mountain2mountain_flat.png", 3, 1, 0.0)

# ---- 六种山体材质 ----
# 整座山（台面 + 崖壁线）都取自同一个官方图集，family 名 mf_<材质>_<tile>：
#   t4            山体内部台面（颜色与对应地形底纹逐像素一致）
#   t0~t8         最外一圈的崖壁线 + 台面
#   t10/t11/t13/t14 内凹角补线
# 全是官方原图，不做任何重绘。
MTN_FACES = {
    "soil":  "mtn2mtn_ridge.png",
    "grass": "mtn2longgrass_ridge.png",
    "sand":  "mountain2sand_ridge.png",
    "snow":  "mountain2snow_ridge.png",
    "stone": "mountain2stone_ridge.png",
    "dirt":  "mountain2dirt_ridge.png",
}
for _k, _png in MTN_FACES.items():
    for _i in range(21):
        _RIDGE_FAMILIES["mf_%s_%d" % (_k, _i)] = (_png, 3, _i, 0.0)

# 山顶台面相对地面的明度系数。草山必须压一点：草色台面与山下草地完全
# 同色，不压就只剩一圈线、山体整个"消失"。土/沙/雪/石本身与地面有明度
# 差或色相差，保持官方原色。
MTN_FACE_TINT = {"grass": 0.76, "sand": 0.70, "snow": 0.80, "soil": 0.92}

# biome 编号 -> 山体材质 key。编号与 apply_biome() 写出的 bmap 一致。
BIOME_FACE = {0: "grass", 1: "sand", 2: "snow", 3: "soil", 4: "dirt", 5: "stone"}
# biome 编号 -> 山脚过渡图集前缀（"" 是草地版，s/w/d 分别是沙/雪/泥）
BIOME_EDGE = {0: "", 1: "s", 2: "w", 3: "d", 4: "", 5: ""}
# 崖顶：纯山面 + 内侧压暗。这套是"没有 mtn2mtn_ridge 时的退路"，
# 现在山体外圈走 mtn_cliff 官方九宫格，这里只剩 fallback 作用。
# 【别再拿它替换 mtn_cliff】纯山面 + 画出来的暗边，观感就是一块平贴的
# 棕色补丁，用户直接说"谁让你自己画山了"。
_RIDGE_FAMILIES["mtn_top"] = ("mountain.png", 7, 0, 0.0)
# 山体台面：官方 Mountain 图集 t0，原图直铺。官方地图里山体只用这一格。
_RIDGE_FAMILIES["raw_mtn"] = ("mountain.png", 7, 0, 0.0)
# 墙格：纯山体底纹（不带线），属性由 mtn_cliff 图集负责。
_RIDGE_FAMILIES["mtnwall"] = ("mountain.png", 7, 0, 0.0)
# 山脚外第 2、3 圈草地：只压暗、不画任何图案。
# 一格 20px 的过渡块最多压出 10px 的渐变，缩到全图尺度就只剩一条细边，
# 山看起来还是"贴"在草地上。真实的山脚影子要跨两三格才读得出"高"，
# 所以在过渡块之外再铺两圈递减的暗草地，把影子的尾巴接出去。
_RIDGE_FAMILIES["shade1"] = ("longgrass.png", 5, 0, 0.0)
_RIDGE_FAMILIES["shade2"] = ("longgrass.png", 5, 0, 0.0)
# 每档内部的起止暗度：整格纯色会在图上拼出"同心方框"，必须让格内也从
# 靠山一侧往远处渐亮，相邻格才连得成一条连续的影子。
_SHADE_K = {"shade1": (0.66, 0.82), "shade2": (0.82, 0.95)}


def _rounded_dist(lo_mask, R=RIDGE_R):
    """像素到「圆角矩形边界」的内侧距离。

    lo_mask 中置位的方向表示该侧邻格更低——边界落在那一侧。
    相邻两条边都低时，该角用半径 R 的 1/4 圆弧过渡：这正是官方崖沿
    看起来圆润、而直角拼块看起来"棱角分明"的差别所在。
    圆弧外侧距离为负，由调用方裁掉（保持底纹，不画线）。
    """
    INF = 1e9
    d = np.full((TILE, TILE), INF, np.float32)
    if lo_mask & RIDGE_N:
        d = np.minimum(d, _RPY)
    if lo_mask & RIDGE_S:
        d = np.minimum(d, TILE - _RPY)
    if lo_mask & RIDGE_W:
        d = np.minimum(d, _RPX)
    if lo_mask & RIDGE_E:
        d = np.minimum(d, TILE - _RPX)

    corners = ((RIDGE_N, RIDGE_E, TILE - R, R, 1, -1),
               (RIDGE_E, RIDGE_S, TILE - R, TILE - R, 1, 1),
               (RIDGE_S, RIDGE_W, R, TILE - R, -1, 1),
               (RIDGE_W, RIDGE_N, R, R, -1, -1))
    for a, b, cx, cy, sx, sy in corners:
        if (lo_mask & a) and (lo_mask & b):
            zone = ((_RPX >= cx) if sx > 0 else (_RPX <= cx)) & \
                   ((_RPY >= cy) if sy > 0 else (_RPY <= cy))
            dc = R - np.sqrt((_RPX - cx) ** 2 + (_RPY - cy) ** 2)
            d = np.where(zone, dc, d)
    return d

# 台地明度：越高越亮。这是"高度感"里唯一不需要画线的手段——
# 和人眼读地形晕渲是同一套逻辑。幅度取 6%，再大就变成一块块色斑了。
MTN_TINT = {"mtn1": 0.96, "mtn2": 1.02, "mtn3": 1.08, "mtn4": 1.13}
RIDGE_GIDS = {}         # (family, lo, hi, block) -> gid
RIDGE_IMAGES = {}       # gid -> PIL.Image（预览用；TMX 里是内嵌 PNG）
_RIDGE_ORDER = []
_RIDGE_BASE_GID = 0
_RIDGE_XML = ""
_TEX_CACHE = {}


def _tile_rgb(png, cols, tid):
    key = (png, int(tid))
    arr = _TEX_CACHE.get(key)
    if arr is None:
        im = Image.open(TERRAIN_DIR / png).convert("RGB")
        c, r = tid % cols, tid // cols
        arr = np.array(im.crop((c * TILE, r * TILE, c * TILE + TILE, r * TILE + TILE)))
        _TEX_CACHE[key] = arr
    return arr


BLANK_RGB = np.array([0, 138, 118])   # 官方图集里的透明占位色 trans="008a76"


def _tile_is_blank(png, cols, tid):
    """官方图集里有些格子整块填的是透明色 008a76（例如 dirt 的 3、4 号），
    它们在图集里是「空位」。convert("RGB") 会把它们变成实心青色，必须排除。"""
    a = _tile_rgb(png, cols, tid).astype(np.int16)
    return bool(np.all(np.abs(a - BLANK_RGB.astype(np.int16)) <= 2))


WATER_FAMILIES = {
    # family -> (png, cols, tid, 渐变的另一端颜色, 过渡宽度 px, 混合强度)
    # 三层水（深水 0,22,70 / 中水 1,43,122 / 浅水 19,83,178）本来是一条
    # 硬邦邦的三色台阶带，官方海岸线是深浅渐变过去的。这里让每格在自己
    # 靠浅一侧做一段颜色过渡，过渡带用同一个圆角距离场，转角自然成圆弧。
    "w_deep":    ("deepwater.png",    1, 0, (1, 43, 122),   4.0, 0.62, 1.00),
    "w_mid":     ("water.png",        1, 0, (19, 83, 178),  3.2, 0.55, 1.00),
    # 浅水图块本身是亮蓝，铺一圈像给海岸描了条荧光边；乘 0.84 压暗，
    # 让它只比中水略亮一点，过渡就自然了。
    "w_shallow": ("shallowwater.png", 3, 0, (176, 214, 236), 1.8, 0.38, 0.84),
}


def _water_tile(base, lo_mask, target, width, mix):
    """水格靠浅一侧的柔和过渡（不是暗线，是颜色渐变）。"""
    rgb = base.astype(np.float32)
    if not lo_mask:
        return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    d = _rounded_dist(lo_mask)
    t = np.clip(1.0 - d / float(width), 0.0, 1.0) ** 1.35
    t = t * mix
    tg = np.array(target, np.float32)
    out = rgb * (1.0 - t[..., None]) + tg * t[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _edge_tile(base, side_mask, line_at=5.0, shadow_to=19.0):
    """山脚「官方过渡块 + 朝外渐隐投影」（画在山体外的低地格上）。

    为什么还要压暗：官方 flat 图块本身只画了"靠山半格土色裙边 + 外侧
    地貌色"，两种颜色明度接近，铺在草地上几乎看不出边界（实测草色
    裙边和草地只差 8%）。补一层从山脚往外渐亮的投影，山脚的坡才立起来。

    早先用 _rounded_dist 算距离场，但它的量纲是"到最近边界的距离"，
    最多 10px，`s >= 5` 只覆盖格子中心一小撮，压暗实际只有 10%，肉眼
    完全看不出来。这里改成直接按方向做线性坡度：靠山一侧 1.0、远侧 0，
    整格都在渐变里。

    side_mask：山体在本格的哪几侧（RIDGE_N/E/S/W 位或）。
    """
    rgb = base.astype(np.float32)
    out = rgb.copy()
    if not side_mask or not RIDGE_DRAW:
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    wgt = np.zeros((TILE, TILE), np.float32)
    cnt = np.zeros((TILE, TILE), np.float32)
    if side_mask & RIDGE_N:
        wgt += np.linspace(1, 0, TILE, dtype=np.float32)[:, None]
        cnt += 1
    if side_mask & RIDGE_S:
        wgt += np.linspace(0, 1, TILE, dtype=np.float32)[:, None]
        cnt += 1
    if side_mask & RIDGE_W:
        wgt += np.linspace(1, 0, TILE, dtype=np.float32)[None, :]
        cnt += 1
    if side_mask & RIDGE_E:
        wgt += np.linspace(0, 1, TILE, dtype=np.float32)[None, :]
        cnt += 1
    wgt = wgt / np.maximum(cnt, 1.0)
    # 0.62 → 1.0：靠山处压掉近四成，到山脚外一格恢复本色。
    k = (0.62 + 0.38 * (1.0 - wgt)).astype(np.float32)
    out = out * k[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _shade2_tile(base, side_mask, k_near=0.84):
    """山脚第二圈：整格轻微压暗，靠山侧最暗、远侧回到本色。

    和 _edge_tile 用同一套线性坡度，只是力度轻得多——第二圈已经离开
    山体一格，再压四成就是一块死暗的补丁。0.84 刚好把影子的尾巴接出去，
    读起来是"山脚外的地面被山挡住了一点光"。
    """
    rgb = base.astype(np.float32)
    out = rgb.copy()
    if not side_mask or not RIDGE_DRAW:
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    wgt = np.zeros((TILE, TILE), np.float32)
    cnt = np.zeros((TILE, TILE), np.float32)
    if side_mask & RIDGE_N:
        wgt += np.linspace(1, 0, TILE, dtype=np.float32)[:, None]; cnt += 1
    if side_mask & RIDGE_S:
        wgt += np.linspace(0, 1, TILE, dtype=np.float32)[:, None]; cnt += 1
    if side_mask & RIDGE_W:
        wgt += np.linspace(1, 0, TILE, dtype=np.float32)[None, :]; cnt += 1
    if side_mask & RIDGE_E:
        wgt += np.linspace(0, 1, TILE, dtype=np.float32)[None, :]; cnt += 1
    wgt = wgt / np.maximum(cnt, 1.0)
    k = (k_near + (1.0 - k_near) * (1.0 - wgt)).astype(np.float32)
    out = out * k[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _top_shade(base, side_mask, k_in=0.46, w_px=7.0):
    """山体【崖顶】：从轮廓线往山里 5px 压暗，往外立刻回到本色。

    为什么需要它：山体平铺 mountain.png 时整块是同一种棕，边缘只靠外侧
    过渡块那一条暗带，山看起来是"贴在地面上的补丁"，没有高度。真正让
    人读出"这是一道崖"的，是崖顶那圈【内侧】的暗——光从上方来，崖壁
    会把崖顶边缘压暗。官方 flat 过渡块只做了外侧，内侧这一圈官方是靠
    山体轮廓本身的锯齿+材质差蒙混过去的，放大看就是平的。

    只做 5px 渐变、不描边，所以不会出现旧版那种"一节一节的锯齿黑链"。
    """
    rgb = base.astype(np.float32)
    if not side_mask or not RIDGE_DRAW:
        return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    s = _rounded_dist(side_mask, R=3.0)
    t = np.clip(s / float(w_px), 0.0, 1.0).astype(np.float32)
    k = (k_in + (1.0 - k_in) * t).astype(np.float32)
    return Image.fromarray(np.clip(rgb * k[..., None], 0, 255).astype(np.uint8))


def _shade_tile(base, side_mask, k_near, k_far):
    """山脚外侧第 2、3 圈草地：整格压暗，且格内从靠山一侧往远处渐亮。

    只用纯色压暗，两圈之间会出现一道明显的色阶，整片影子在图上就是
    "两层同心方框"。让每一格自己也有 16% 的亮度渐变，跨格就接得上，
    读起来是一条连续的影子尾巴。

    side_mask：山体在本格的哪几侧；为 0 时退化成纯色。
    """
    rgb = base.astype(np.float32)
    if not side_mask or not RIDGE_DRAW:
        k = 0.5 * (k_near + k_far)
        return Image.fromarray(np.clip(rgb * k, 0, 255).astype(np.uint8))
    s = _rounded_dist(side_mask, R=0.0)
    t = np.clip(s / float(TILE), 0.0, 1.0).astype(np.float32)
    k = (k_near + (k_far - k_near) * t).astype(np.float32)
    out = rgb * k[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _ridge_tile(base, lo_mask, hi_mask, strength=0.95, low_tex=None, cliff=True):
    """在官方底纹上画地形过渡图块。

    两种模式（关键：普通地形绝不画暗线，那是满屏横杠的根源）：
      cliff=True  —— 山体专用：画官方剖面的崖壁（亮唇→红棕立面→近黑→低地
                     阴影），这是"山有真实高度差、边缘突出"的视觉来源。
      cliff=False —— 普通地形：只把 90° 角尖用低地纹理咬成 1/4 圆弧，让水陆、
                     沙草边界圆滑，不画任何描边。
    """
    rgb = base.astype(np.float32)
    out = rgb.copy()

    if not cliff:
        # 普通地形（草/沙/泥，水岸）：把角尖用低地纹理咬成 1/4 圆弧，
        # 让水陆边界圆滑。山体不走这条——官方山崖是阶梯线，不是圆角。
        if lo_mask and RIDGE_DRAW:
            d = _rounded_dist(lo_mask)
            m_out = d < 0
            if m_out.any() and low_tex is not None:
                low = low_tex.astype(np.float32)
                out[m_out] = low[m_out]
        # 低地格：山脚在这一侧 → 往外有一段渐隐的投影。
        if hi_mask and RIDGE_DRAW:
            dp = _rounded_dist(hi_mask)
            band = dp < _PS[-1]
            if band.any():
                k = np.where(band, np.interp(dp, _PS, _PK), 1.0).astype(np.float32)
                out = out * k[..., None]
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    if not lo_mask or not RIDGE_DRAW:
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    # ---- 山体崖壁 ----
    # 山体侧用接近直角的半径（保留官方阶梯感）；水岸/陆地用大半径磨圆。
    s = _rounded_dist(lo_mask, R=2.0)
    band = (s >= _S2[0]) & (s < _S2[-1])
    if band.any():
        a = np.where(band, np.interp(s, _S2, _A2), 0.0).astype(np.float32) * strength
        col = np.stack([np.interp(s, _S2, _R2),
                        np.interp(s, _S2, _G2),
                        np.interp(s, _S2, _B2)], axis=-1).astype(np.float32)
        out = out * (1.0 - a[..., None]) + col * a[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _reset_ridges(first_gid):
    global _RIDGE_BASE_GID, _RIDGE_XML
    _RIDGE_BASE_GID = int(first_gid)
    RIDGE_GIDS.clear()
    RIDGE_IMAGES.clear()
    del _RIDGE_ORDER[:]
    _RIDGE_XML = ""


def _ridge_gid(family, lo_mask, hi_mask, block, low_type=None):
    key = ("r", family, int(lo_mask), int(hi_mask), 1 if block else 0,
           None if low_type is None else int(low_type))
    gid = RIDGE_GIDS.get(key)
    if gid is None:
        gid = _RIDGE_BASE_GID + len(_RIDGE_ORDER)
        RIDGE_GIDS[key] = gid
        _RIDGE_ORDER.append(key)
    return gid


# ---------------------------------------------------------------------------
# 岸线圆角贴片
#
# 单层图块永远画不出"格子内的一条斜线"，所以 20px 网格上的海岸线必然是
# 一格一格的 90° 台阶——这就是用户说的"棱角分明"。
# 这里在 Items 层（渲染在 Ground 之上）叠一张带 alpha 的贴片：在每一条
# 水陆交界的直角处，用邻接地形的纹理把"角尖"盖成 1/4 圆弧。
# 因为贴片只是覆盖像素，不改变 Ground 的通行判定，也不占用地形图块。
# ---------------------------------------------------------------------------
CORNER_R = 6.5
_CORNER_BITS = (
    (1, CORNER_R, CORNER_R),                      # NW
    (2, TILE - CORNER_R, CORNER_R),               # NE
    (4, TILE - CORNER_R, TILE - CORNER_R),        # SE
    (8, CORNER_R, TILE - CORNER_R),               # SW
)


def _type_texture(tidx):
    """某地形类型的代表纹理（变体池里的第一个）。"""
    name = TYPE_NAMES[int(tidx)] if 0 <= int(tidx) < len(TYPE_NAMES) else "grass"
    key, variants = TERRAIN_SOURCES.get(name, ("grass", [0]))
    png, cols = TILESET_SRC.get(key, ("longgrass.png", 5))
    tid = variants[0] if variants else 0
    return _tile_rgb(png, cols, tid)


def _corner_tile(over_type, mask):
    """用 over_type 的纹理 + 圆弧 alpha，把格子的角尖盖掉。"""
    rgb = _type_texture(over_type).astype(np.float32)
    a = np.zeros((TILE, TILE), np.float32)
    for bit, cx, cy in _CORNER_BITS:
        if not (mask & bit):
            continue
        inzone = ((_RPX <= CORNER_R) if cx <= CORNER_R else (_RPX >= TILE - CORNER_R)) & \
                 ((_RPY <= CORNER_R) if cy <= CORNER_R else (_RPY >= TILE - CORNER_R))
        dist = np.hypot(_RPX - cx, _RPY - cy)
        a = np.maximum(a, np.clip(dist - CORNER_R + 1.2, 0.0, 1.0) * inzone)
    out = np.dstack([np.clip(rgb, 0, 255), a * 255.0]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def _corner_gid(over_type, mask):
    key = ("c", int(over_type), int(mask))
    gid = RIDGE_GIDS.get(key)
    if gid is None:
        gid = _RIDGE_BASE_GID + len(_RIDGE_ORDER)
        RIDGE_GIDS[key] = gid
        _RIDGE_ORDER.append(key)
    return gid


def _corner_covers(etype):
    """找出所有需要圆角化的地形交界角。

    返回 {(y, x): (覆盖纹理的地形 id, 角掩码)}。
    规则统一：自己是一种地形，相邻两边都是别的地形时，这个角就是直角，
    用邻接地形把角尖盖成圆弧。山体不参与——它有自己的崖沿图块。
    """
    h, w = etype.shape
    skip = (TYPE["mountain"], TYPE["cliff"], TYPE["peak"], TYPE["lava"], TYPE["snow"])
    pad_t = np.pad(etype, 1, mode="edge")
    res = {}
    # bit, 邻1(dx,dy), 邻2(dx,dy)
    quads = ((1, 0, -1, -1, -1), (2, 1, 0, 1, -1),
             (4, 1, 1, 1, 1), (8, 0, 1, -1, 1))
    for y in range(h):
        for x in range(w):
            v = int(etype[y, x])
            if v in skip:
                continue
            mask = 0
            pick = -1
            for bit, ax, ay, bx, by in quads:
                t1 = int(pad_t[y + 1 + ay, x + 1 + ax])
                t2 = int(pad_t[y + 1 + by, x + 1 + bx])
                if t1 == v or t2 == v or t1 in skip or t2 in skip:
                    continue
                mask |= bit
                if pick < 0:
                    pick = t1 if TYPE_NAMES[t1] in ("sand", "dirt") else t2
            if mask:
                res[(y, x)] = (int(pick), mask)
    return res


def _flush_ridges():
    """把用到的崖沿图块拼成一张内嵌 PNG + tileset XML。"""
    global _RIDGE_XML
    if not _RIDGE_ORDER:
        _RIDGE_XML = ""
        return
    count = len(_RIDGE_ORDER)
    # 必须拼成多行网格：单行 550 格 = 11000px 宽，超过手机 GPU 的
    # 最大纹理尺寸（常见 4096/8192），游戏里会直接加载失败。
    grid_cols = 16
    grid_rows = (count + grid_cols - 1) // grid_cols
    atlas = Image.new("RGBA", (TILE * grid_cols, TILE * grid_rows), (0, 0, 0, 0))
    block_ids = []
    for i, key in enumerate(_RIDGE_ORDER):
        if key[0] == "c":
            _, over_type, mask = key
            img = _corner_tile(over_type, mask)
        else:
            _, family, lo_mask, hi_mask, block, low_type = key
            if family in WATER_FAMILIES:
                png, cols, tid, target, width, mix, tk = WATER_FAMILIES[family]
                wbase = np.clip(_tile_rgb(png, cols, tid).astype(np.float32) * tk, 0, 255)
                img = _water_tile(wbase, lo_mask, target, width, mix).convert("RGBA")
            else:
                png, cols, tid, strength = _RIDGE_FAMILIES[family]
                _base = _tile_rgb(png, cols, tid)
                _tk = MTN_TINT.get(family)
                if _tk is None and family.startswith("mf_"):
                    # 只压台面（t4）。外环 t0~t8 是崖壁和山脚裙边，压暗会把
                    # 唯一的轮廓线索也压没，整座山就彻底融进地面了。
                    _p = family.split("_")
                    if _p[2] == "4":
                        _tk = MTN_FACE_TINT.get(_p[1])
                if _tk:
                    _base = np.clip(_base.astype(np.float32) * _tk, 0, 255)
                # 门(gate)保持纯泥土色：不咬角，免得被草地纹理吃掉变成绿洞。
                low_tex = _type_texture(low_type) if (low_type is not None and family != "gate") else None
                if family == "mtn_top":
                    # 崖顶：纯山面 + 内侧压暗。hi_mask 是「低地在本格的哪几侧」
                    # （注意与 edge 家族相反：edge 画在低地格上，传的是山在哪侧）。
                    img = _top_shade(_base, hi_mask if hi_mask else lo_mask).convert("RGBA")
                elif family.startswith("raw"):
                    # 官方原图直铺：不压暗、不描边、不咬角，一个像素都不改。
                    # 山体台面走这条——官方 Hills 地图 11304 格山体 100%
                    # 是 mountain.png 的 t0，就是原图。任何"美化"都是自绘。
                    img = Image.fromarray(np.asarray(_base, dtype=np.uint8)).convert("RGBA")
                elif family.startswith("edge"):
                    # 山脚过渡块：直接用官方 flat 原图，一格像素都不改。
                    # 之前这里走 _edge_tile 自绘压暗，把官方那条 8px 宽的
                    # 土色裙边压成了暗绿，缩略图上山脚只剩一条细线——
                    # 用户说的"过渡贴图用错了"就是这个。官方图块本身已经
                    # 画好了「靠山半格土 + 外侧半格地形」，任何二次加工
                    # 都只会把它毁掉。
                    img = _base.convert("RGBA")
                elif family.startswith("sh_"):
                    img = _shade2_tile(_base, hi_mask).convert("RGBA")
                elif family in _SHADE_K:
                    # 影子尾巴：整格压暗 + 格内朝外渐亮
                    _kn, _kf = _SHADE_K[family]
                    img = _shade_tile(_base, hi_mask, _kn, _kf).convert("RGBA")
                else:
                    cliff = family in ("mountain", "peak", "terrace",
                                       "mtn1", "mtn2", "mtn3", "mtn4")
                    img = _ridge_tile(_base, lo_mask, hi_mask,
                                      strength, low_tex, cliff).convert("RGBA")
            if block:
                block_ids.append(i)
        c, r = i % grid_cols, i // grid_cols
        atlas.paste(img, (c * TILE, r * TILE))
        RIDGE_IMAGES[_RIDGE_BASE_GID + i] = img
    buf = io.BytesIO()
    atlas.save(buf, "PNG")
    data = buf.getvalue()
    lines = ['<tileset firstgid="%d" name="RW Ridge" tilewidth="20" tileheight="20" '
             'tilecount="%d" columns="%d">' % (_RIDGE_BASE_GID, count, grid_cols),
             ' <properties>',
             '  <property name="embedded_png" value="%s"/>' % _b64_png(data),
             ' </properties>',
             ' <image source="assets/tilesets/bitmaps/rw_ridge.png" width="%d" height="%d"/>'
             % (atlas.width, atlas.height)]
    for tid in block_ids:
        # 山体外墙属性由 WALL_ATTR 决定：默认 large-cliff（仅大型机甲+运输机降落
        # 可过），开启「更难以通行的山体」后为 lava-cliff（全单位不可通行）。
        lines.append(' <tile id="%d"><properties>'
                     '<property name="%s" value=""/>'
                     '</properties></tile>' % (tid, WALL_ATTR))
    lines.append('</tileset>')
    _RIDGE_XML = "\n".join(lines)


class TilesetBuilder:
    def __init__(self):
        self.firstgid = 1
        self.base = {}
        self.xml_parts = []
        for key, name, png, cols, rows, variants, props in TILESETS:
            # 官方图集默认声明 large-cliff；按当前外墙属性开关动态替换
            props = [WALL_ATTR if pr == "large-cliff" else pr for pr in props]
            path = TERRAIN_DIR / png
            if not path.exists():
                raise FileNotFoundError("缺少官方图集: %s" % path)
            data = path.read_bytes()
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
            count = cols * rows
            self.base[key] = self.firstgid
            for tid in range(count):
                GID_INFO[self.firstgid + tid] = (png, cols, tid)
            TYPE_GIDS[key] = [self.firstgid + tid for tid in variants]

            lines = ['<tileset firstgid="%d" name="%s" tilewidth="20" tileheight="20" '
                     'tilecount="%d" columns="%d">' % (self.firstgid, name, count, cols),
                     ' <properties>',
                     '  <property name="embedded_png" value="%s"/>' % _b64_png(data),
                     ' </properties>',
                     ' <image source="assets/tilesets/bitmaps/%s" width="%d" height="%d" trans="008a76"/>'
                     % (png, w, h)]
            for tid in range(count):
                # variants 为空 = 整张图集的每一格都要挂属性（例如山脊图集
                # 21 格全是 cliff）；否则只给 variants 里列出的格子挂。
                if props and (tid in variants or not variants):
                    lines.append(' <tile id="%d">' % tid)
                    lines.append('  <properties>')
                    for prop in props:
                        lines.append('   <property name="%s" value=""/>' % prop)
                    lines.append('  </properties>')
                    lines.append(' </tile>')
            lines.append('</tileset>')
            self.xml_parts.append("\n".join(lines))
            self.firstgid += count
        self._append_misc()

    # 说明：曾经有一个程序化生成的「崖壁描边图集」(_build_edge_atlas /
    # EDGE_GIDS)，按 4 邻掩码给每个山格边缘画 3px 深色线。它已被移除，
    # 原因：山体内部 mountain/cliff 等值线是正交阶梯，描边图块沿阶梯画出
    # 大量横平竖直的深色线，就是用户看到的「大规模横杠」——这不是噪声
    # 产物，是那个自绘描边的 artifact。现在山体统一用官方 mountain 图集，
    # 边缘干净、开口由地形本身决定，绝不会再有笔直的横杠。

    def _append_misc(self):
        path = BASE_DIR / "misc.png"
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
        count, cols = 18, 3
        self.base["misc"] = self.firstgid
        for tid in range(count):
            GID_INFO[self.firstgid + tid] = ("misc.png", cols, tid)
        gid = self.firstgid + 4
        GID_INFO[gid] = ("misc.png", cols, 4)
        TYPE_GIDS["res_pool"] = [gid]
        lines = ['<tileset firstgid="%d" name="misc" tilewidth="20" tileheight="20" '
                 'tilecount="%d" columns="%d">' % (self.firstgid, count, cols),
                 ' <properties>',
                 '  <property name="embedded_png" value="%s"/>' % _b64_png(data),
                 ' </properties>',
                 ' <image source="assets/tilesets/bitmaps/misc.png" width="%d" height="%d"/>' % (w, h),
                 ' <tile id="4">',
                 '  <properties>',
                 '   <property name="res_pool" value=""/>',
                 '  </properties>',
                 ' </tile>']
        # 官方 misc.tsx：tile 9~14 是可交互树（unit=tree，坦克撞上去会倒）。
        # 照抄官方：tile9 无 type；tile10~14 依次 type=1.0~1.4；均 team=none。
        for _tid in range(9, 15):
            lines.extend([' <tile id="%d">' % _tid,
                          '  <properties>',
                          '   <property name="team" value="none"/>'])
            if _tid >= 10:
                lines.append('   <property name="type" value="1.%d"/>' % (_tid - 10))
            lines.extend(['   <property name="unit" value="tree"/>',
                          '  </properties>',
                          ' </tile>'])
        lines.append('</tileset>')
        self.xml_parts.append("\n".join(lines))
        self.firstgid += count
        self._append_decoration()

    def _append_decoration(self):
        """官方 decoration.png：草丛/碎石/土坑/灌木/仙人掌，全部透明底单格物件。"""
        path = BASE_DIR / "decoration.png"
        if not path.exists():
            return
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
        cols, count = 7, 35
        self.base["deco"] = self.firstgid
        for tid in range(count):
            GID_INFO[self.firstgid + tid] = ("decoration.png", cols, tid)
        for key, tids in DECO_TILES.items():
            DECO_GIDS[key] = [self.firstgid + tid for tid in tids]
        lines = ['<tileset firstgid="%d" name="decoration" tilewidth="20" tileheight="20" '
                 'tilecount="%d" columns="%d">' % (self.firstgid, count, cols),
                 ' <properties>',
                 '  <property name="embedded_png" value="%s"/>' % _b64_png(data),
                 ' </properties>',
                 ' <image source="assets/tilesets/bitmaps/decoration.png" width="%d" height="%d"/>'
                 % (w, h),
                 '</tileset>']
        self.xml_parts.append("\n".join(lines))
        self.firstgid += count
        self._append_units()

    def _append_units(self):
        """单位图块集。

        Units 是「地块层」而不是对象层 —— 单位必须以图块形式铺上去。
        图块自身携带 team / unit 两个属性，一个队伍对应一格，所以这里
        生成 50 格（RW 最多 50 队）。图块不需要真实美术：游戏画的是单位
        精灵，所以用全透明图，避免万一被绘制时出现方块。
        """
        cols, rows = 5, 10
        count = cols * rows
        img = Image.new("RGBA", (cols * TILE, rows * TILE), (0, 0, 0, 0))
        buf = io.BytesIO()
        img.save(buf, "PNG")
        data = buf.getvalue()
        self.base["units"] = self.firstgid
        lines = ['<tileset firstgid="%d" name="CommandCenter" tilewidth="20" tileheight="20" '
                 'tilecount="%d" columns="%d">' % (self.firstgid, count, cols),
                 ' <properties>',
                 '  <property name="embedded_png" value="%s"/>' % _b64_png(data),
                 ' </properties>',
                 ' <image source="assets/tilesets/bitmaps/units.png" width="%d" height="%d"/>'
                 % (cols * TILE, rows * TILE)]
        for tid in range(count):
            lines.append(' <tile id="%d">' % tid)
            lines.append('  <properties>')
            lines.append('   <property name="team" value="%d" type="int"/>' % tid)
            lines.append('   <property name="unit" value="commandCenter"/>')
            lines.append('  </properties>')
            lines.append(' </tile>')
        lines.append('</tileset>')
        self.xml_parts.append("\n".join(lines))
        self.firstgid += count

    def xml(self):
        return "\n".join(self.xml_parts)


_TS_BASE_XML = None
TILESET_TOTAL = 0       # 官方图集占用的图块总数；崖沿图块从它之后开始编号


def set_wall_attr(attr):
    """切换山体外墙属性，并让缓存的官方图集 XML 失效以便按新属性重建。"""
    global WALL_ATTR, _TS_BASE_XML
    if attr != WALL_ATTR:
        WALL_ATTR = attr
        _TS_BASE_XML = None


def tileset_xml():
    """构建（并缓存）图集 XML：官方图集 + 本图实际用到的崖沿图块。

    官方图集固定，缓存一次；崖沿图块随每张地图的台地形状变化，由
    terrain_to_gids() 生成后再拼到末尾，所以这里每次都带上 _RIDGE_XML。
    """
    global _TS_BASE_XML, TILESET_TOTAL
    if _TS_BASE_XML is None:
        builder = TilesetBuilder()
        _TS_BASE_XML = builder.xml()
        TILESET_TOTAL = builder.firstgid - 1
        TILESET_BASE.clear()
        TILESET_BASE.update(builder.base)
        TYPE_GID_POOL.clear()
        for tname, (tkey, tids) in TERRAIN_SOURCES.items():
            base = builder.base.get(tkey)
            if base is None:
                continue
            TYPE_GID_POOL[tname] = [base + t for t in tids]
    return _TS_BASE_XML + ("\n" + _RIDGE_XML if _RIDGE_XML else "")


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


def ridged_field(w, h, seed, cell, octaves=5):
    gw = max(4, int(math.ceil(w / cell)) + 2)
    gh = max(4, int(math.ceil(h / cell)) + 2)
    perlin = Perlin(seed)
    coarse = np.empty((gh, gw), dtype=np.float32)
    for y in range(gh):
        for x in range(gw):
            coarse[y, x] = perlin.ridged(x / 3.0, y / 3.0, octaves)
    return _upsample(coarse, w, h, cell)


# 山脊尺度与权重：MTN_CELL_SCALE 越大山脉越宽厚，越小越细长
MTN_CELL_SCALE = 0.95
MTN_WEIGHT = 0.80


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
def _land_cores(w, h, seed, symmetry):
    """生成若干「大陆核」——每座陆地的核心隆起。

    【为什么要引入】旧版用一个从中心向外单调衰减的径向场，导致高度场
    永远是「中心一个单峰」，无论什么种子、什么陆地比例，海平面切出来
    的都是一整块中心大陆，永远不可能出现两片分离的大陆或群岛。

    改成多核叠加后：核的数量、位置、大小都由种子决定，有的种子是一整块
    大陆（核聚在一起），有的是两片大陆，有的是群岛。海平面一切，核之间
    的低地自然成海，陆块就分开了。

    对称模式下核也成对生成，保证生成的陆块分布对双方公平。
    """
    rng = random.Random((seed ^ 0x51C0FFEE) & 0xFFFFFFFF)
    cx, cy = w / 2.0, h / 2.0
    rx, ry = w * 0.36, h * 0.36
    # 核数量偏向 2~4，偶尔 5+（群岛）。至少 2 个方向，配合对称形成多块。
    k = rng.choice([2, 2, 2, 3, 3, 3, 4, 4, 5])

    # 把核均匀分散到不同扇区，避免随机角度挤在一起永远连成一块。
    # 每个扇区中心角 + 小扰动；半径拉到中外圈；sigma 足够小，
    # 使相邻核之间的高斯谷底低于海平面 —— 陆块才能真正被海分开。
    phase = rng.uniform(0, 2 * math.pi)
    base_cores = []
    for i in range(k):
        ang = phase + 2 * math.pi * i / k + rng.uniform(-0.14, 0.14)
        dist = rng.uniform(0.72, 1.05)
        px = cx + math.cos(ang) * rx * dist
        py = cy + math.sin(ang) * ry * dist
        sigma = min(w, h) * rng.uniform(0.065, 0.105)
        amp = rng.uniform(0.90, 1.15)
        base_cores.append((px, py, sigma, amp))

    cores = list(base_cores)
    if symmetry == "rotational":
        # 中心对称：每个核加一个 180° 对映核
        cores += [(w - px, h - py, s, a) for px, py, s, a in base_cores]
    elif symmetry == "mirror":
        cores += [(w - px, py, s, a) for px, py, s, a in base_cores]
    return cores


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


def add_beaches(grid, width=2, seed=0):
    """沿海岸线补一圈连续的沙滩。

    官方地图上海边是"水→浅滩→沙滩→草地"的完整序列，沙滩连绵不断。
    这里把离水 2 格以内的草地/林地改成沙地，形成完整海滩；
    山体/泥土（崖岸、河岸土坡）保持原样。
    """
    from scipy import ndimage as ndi

    water = np.isin(grid, [TYPE["deep"], TYPE["water"], TYPE["shallow"]])
    if not water.any():
        return grid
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


def flatten_area(grid, x, y, radius=6, seed=0):
    """把基地周围整片清成开阔平地。

    半径必须够大：基地本身占 1 格，但玩家要在周围铺工厂/炮塔/出兵口，
    旧版半径 3 格让基地紧贴山脊，兵一出门就撞山（用户截图里的现象）。

    重要：外轮廓用角度谐波扰动，绝不挖出正圆。旧版按 d² <= r² 判定，
    在 tile 网格上会形成一个像素级完美的阶梯圆环——在实际游戏画面里
    极其工整刺眼（用户反馈「一个圈，很奇怪」）。现在半径随角度起伏
    ±30%，边界变成自然的不规则空地；内圈仍保留足够大的平整区放建筑。
    """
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


def _open_base_exit(grid, x, y, radius, rng):
    """挖开包围基地的山脊，保证至少有一个宽出口连向外部开阔地。

    做法：从基地向 8 个方向各探测一条「走廊」，把走廊里的山改成泥土，
    直到离开基地周围的山环。选可通行比例最高的方向优先开挖，保证出口
    真的通向大陆腹地而不是另一座山。只挖山/丘陵，绝不填海。
    """
    h, w = grid.shape
    mountains = {TYPE["mountain"], TYPE["cliff"], TYPE["hill"]}

    # 每个方向探测：统计沿该方向 radius 步内有多少山，山越多越该挖
    dirs = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1),
                   (1, 1), (1, -1), (-1, 1), (-1, -1)):
        mtn_count = 0
        sea_count = 0
        for step in range(2, radius + 1):
            nx, ny = x + dx * step, y + dy * step
            if not (2 <= nx < w - 2 and 2 <= ny < h - 2):
                break
            if grid[ny, nx] in mountains:
                mtn_count += 1
            elif grid[ny, nx] in (TYPE["deep"], TYPE["water"], TYPE["shallow"]):
                sea_count += 1
        dirs.append((mtn_count - sea_count * 2, dx, dy, sea_count))

    dirs.sort(reverse=True)
    # 挖 2~3 条出口走廊，宽度 3 格，确保兵能成队开出
    for _score, dx, dy, sea_count in dirs[:3]:
        if sea_count > radius * 0.6:      # 这个方向基本是海，不开
            continue
        # 走廊横向宽度（垂直方向），用半宽 1 → 全宽 3 格
        tx, ty = -dy, dx
        for step in range(1, radius + 1):
            cx = x + dx * step
            cy = y + dy * step
            for off in range(-1, 2):
                nx, ny = cx + tx * off, cy + ty * off
                if not (1 <= nx < w - 1 and 1 <= ny < h - 1):
                    continue
                if grid[ny, nx] in mountains:
                    grid[ny, nx] = TYPE["hill"]


def _carve_corridor(grid, a, b):
    """在两点之间直接挖一条宽 5 的走廊（只动山体，不填海）。

    作为 A* 山口开凿失败时的兜底：宁可留一条略直的人工通道，也不能出现
    「两个基地互相到不了」的地图。
    """
    h, w = grid.shape
    x0, y0 = a
    x1, y1 = b
    steps = max(abs(x1 - x0), abs(y1 - y0)) + 1
    dug = False
    for i in range(steps + 1):
        cx = int(round(x0 + (x1 - x0) * i / steps))
        cy = int(round(y0 + (y1 - y0) * i / steps))
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                nx, ny = cx + dx, cy + dy
                if (0 <= nx < w and 0 <= ny < h and dx * dx + dy * dy <= 5 and
                        grid[ny, nx] in (TYPE["mountain"], TYPE["cliff"], TYPE["hill"])):
                    grid[ny, nx] = TYPE["hill"]
                    dug = True
    return dug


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


def carve_mountain_pass(grid, start, goal, rng):
    """A* 找最省力路径，沿路把山体改成泥土，形成自然山口。"""
    import heapq
    h, w = grid.shape
    sx, sy = start
    gx, gy = goal

    def cost(x, y):
        t = grid[y, x]
        if t in (TYPE["deep"], TYPE["water"], TYPE["shallow"]):
            return 60.0
        if t == TYPE["lava"]:
            return 80.0
        if t == TYPE["cliff"]:
            return 14.0
        if t == TYPE["mountain"]:
            return 7.0
        return 1.0

    heap = [(0.0, 0.0, sx, sy)]
    gscore = {sx: {sy: 0.0}}
    came = {}
    visited = set()
    while heap:
        f, g, x, y = heapq.heappop(heap)
        if (x, y) in visited:
            continue
        visited.add((x, y))
        if (x, y) == (gx, gy):
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            step = cost(nx, ny) * (1.4142 if dx and dy else 1.0)
            ng = g + step
            row = gscore.setdefault(nx, {})
            if ng < row.get(ny, 1e18):
                row[ny] = ng
                came[(nx, ny)] = (x, y)
                hh = math.hypot(nx - gx, ny - gy) * 1.2
                heapq.heappush(heap, (ng + hh, ng, nx, ny))
        if len(visited) > 150000:
            break

    if (gx, gy) not in came and (gx, gy) != (sx, sy):
        return False
    path = []
    cur = (gx, gy)
    while cur != (sx, sy):
        path.append(cur)
        cur = came.get(cur)
        if cur is None:
            return False
    path.append((sx, sy))
    width = 2 if min(w, h) >= 200 else 1
    for (x, y) in path:
        for dy in range(-width, width + 1):
            for dx in range(-width, width + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and dx * dx + dy * dy <= width * width + 1:
                    t = grid[ny, nx]
                    # 只挖山体打通陆路，绝不填海——海岛图上两块大陆之间
                    # 隔着的海必须保留，否则会把群岛又连成一整块大陆。
                    if t in SOFT_MOUNTAIN or t in HARD_CLIFF or t == TYPE["hill"]:
                        grid[ny, nx] = TYPE["hill"]
    return True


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



def place_resources(grid, spawns, seed, enterable=None, no_pool=None, density=1.0,
                    cluster_count=2):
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

    misc_base = TILESET_BASE.get("misc")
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


def terrain_to_gids(grid, lev, seed, items=None, gate_mask=None, side_dir=None,
                    bmap=None):
    """把地形网格转成 GID 网格（含官方风格的崖沿图块）。

    分两步：
      1) 底色：从整张官方图集的变体里按权重取——纯地表占多数，石块、土坑、
         花草、灌木按小概率点缀；逐格坐标哈希，同种子完全可复现。
      2) 崖沿：按台地高度差算出每格「哪几侧更低、哪几侧更高」，换成对应的
         ridge 图块。

    bmap：整张图的 biome 分区（0 草 / 1 沙 / 2 雪 / 3 泥 / 4 石 / 5 土）。
    山体材质按它选：草山用 mtn2longgrass_ridge、沙山用 mountain2sand_ridge、
    雪山用 mountain2snow_ridge……每张图集的 t4 台面色与对应地形底纹逐像素
    一致，所以"山顶换成草地"之后，山和地面是同一种材质，只有崖壁线分得开。
    """
    tileset_xml()
    h, w = grid.shape
    out = np.zeros((h, w), dtype=np.uint32)

    # ridge 图块号必须在【第一次】用 _ridge_gid 之前定好基数，并把上一次
    # 生成留下的表清空。早先这行放在山体填充之后（2855 行），山体用的
    # mtn1~mtn4 先按旧基数注册、随后被这里 clear 掉，gid 直接指向不存在的
    # 图块——地图上山体整片变成空洞，只剩外圈崖顶。所有 _ridge_gid 调用
    # 都必须在它之后。
    _reset_ridges(TILESET_TOTAL + 1)

    # 峰顶：最高的那一级台地换成官方 Stone 图集（灰岩峰）
    etype = grid.copy()
    etype[np.isin(grid, [TYPE["mountain"], TYPE["cliff"]]) & (lev >= 4)] = TYPE["peak"]

    yy, xx = np.mgrid[0:h, 0:w]
    # 变体哈希用 murmur3 的 finalizer：早先的 (x*A)^(y*B) 再取低位，
    # 相邻坐标会撞到相近的桶，山体上会连成整片"土坑斑"，非常刺眼。
    # 这里混合三步再用高位，分布均匀，同种子仍完全可复现。
    hsh = (xx.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
           ^ yy.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
           ^ np.uint64((int(seed) * 2654435761 * 0x165667B19E3779F9) & 0xFFFFFFFFFFFFFFFF))
    hsh ^= hsh >> np.uint64(33)
    hsh *= np.uint64(0xFF51AFD7ED558CCD)
    hsh ^= hsh >> np.uint64(33)
    hsh *= np.uint64(0xC4CEB9FE1A85EC53)
    hsh ^= hsh >> np.uint64(33)
    rhash = (hsh >> np.uint64(40)).astype(np.float64) / float(1 << 24)

    def _fill(mask, pool, base, src_png, src_cols):
        """在一批格子上按权重铺图块（同一套哈希，保证可复现）。"""
        pool = [(t, wt) for t, wt in pool
                if not _tile_is_blank(src_png, src_cols, t)]
        if not pool:
            pool = [(0, 1)]
        tiles = np.array([t for t, _wt in pool], dtype=np.uint32)
        weights = np.array([wt for _t, wt in pool], dtype=np.float64)
        cum = np.cumsum(weights)
        cum /= cum[-1]
        idx = np.searchsorted(cum, rhash[mask], side="right")
        out[mask] = base + tiles[np.minimum(idx, len(tiles) - 1)]

    # 每格所属山体的面积：小山（< 40 格）整块都是坡，用 biome 材质做成
    # 草丘/沙丘/雪丘；大山内部是台面，回填官方土色。
    mtn_size = None
    mtn_dist = None
    try:
        from scipy import ndimage as _ndi_sz
        _mtn_any = np.isin(etype, (TYPE["mountain"], TYPE["cliff"], TYPE["peak"]))
        if _mtn_any.any():
            _lab_m, _n_m = _ndi_sz.label(_mtn_any, structure=np.ones((3, 3), bool))
            _sz = np.bincount(_lab_m.ravel())
            mtn_size = _sz[_lab_m].astype(np.int32)
            # 每格到山体外沿的距离：1 = 最外一圈，往里递增。
            mtn_dist = _ndi_sz.distance_transform_edt(_mtn_any).astype(np.float32)
    except Exception:
        mtn_size = None
        mtn_dist = None

    def _face(mask, tid, block=False):
        """把山体格按 biome 铺成对应材质的官方图块。

        同一个 tid 在不同 biome 落到完全不同的图集上（草山 / 沙山 / 雪山 /
        石山 / 泥山 / 土山）。t4 是台面，t0~t8 是崖壁外环，t10~t14 是内凹角。

        【最外一圈一律土色，这是官方山的画法】
        官方的山，坡脚永远是土棕，地貌色（草/沙/雪）只出现在山顶台面。
        拿 10p 日本地区那张雪山看最清楚：低地绿 → 山坡土棕（5~8 格）→
        山顶白（2~5 格）。Valley Arena 的圆丘同样是"土棕外圈 + 浅色内心"。

        为什么不能让边缘也用地貌色：山脚的过渡块（mountain2<biome>_flat）
        靠山那半格画死了是土棕。如果山体边缘是草色，这半格土棕就变成了
        一条夹在草色山体和草色草地之间的棕边——实测就是用户说的
        "过度贴图不对"。边缘用土色之后，过渡块土棕→山体土棕是同一个色，
        只剩外侧那半格做土→草的渐变，一次单调过渡，干干净净。
        """
        if not mask.any():
            return
        # 【整座山只用一种官方图块】
        # 官方 Hills 地图 Ground 层 11304 格山体，100% 是 mountain.png 的
        # t0——不按地貌换色、不按高度分档、不描边、不压暗。
        # 曾经按 biome 把台面换成草/沙/雪并给山缘留 8 格土色圈，结果是
        # "棕色环 + 绿色心"：绿心读起来是个坑，方向整个反了。
        out[mask] = np.uint32(_ridge_gid("raw_mtn", 0, 0, block))

    for tname, tidx in TYPE.items():
        mask = etype == tidx
        if not mask.any():
            continue
        tkey = TERRAIN_SOURCES.get(tname, ("grass", []))[0]
        base = int(TILESET_BASE.get(tkey, 1))
        src_png, src_cols = TILESET_SRC.get(tkey, ("longgrass.png", 5))
        if tname in ("mountain", "cliff", "peak"):
            # 山体内部：整片铺对应材质图集的 t4（台面）。
            # 不再按 lev 分四档明度——台面本身已经是"这一带的地表色"，
            # 再压明度就会和山下的地面差出一圈可见的色阶，反而像贴纸。
            # 层次感交给崖壁线（外环）和山脚过渡（flat）去表达。
            _face(mask, 4)
            continue
        pool = VARIANT_POOLS.get(tname)
        if not pool:
            pool = [(t, 1) for t in TERRAIN_SOURCES.get(tname, ("grass", [0]))[1]]
        _fill(mask, pool, base, src_png, src_cols)

    # ---- 地形过渡图块：山体崖壁 + 陆地圆角 + 水岸渐变 ----
    # 关键教训：普通地形之间（草/沙/泥/林）只磨圆角，绝不画暗线崖壁；
    # 只有山体（硬高差、坦克上不去）才画官方剖面的崖壁暗带。
    # 之前给所有有高差的格子都画暗线，结果满屏横杠、草地脏乱。
    WATER_IDS = (TYPE["deep"], TYPE["water"], TYPE["shallow"])
    MTN_IDS = (TYPE["mountain"], TYPE["cliff"], TYPE["peak"])
    LAND_IDS = (TYPE["sand"], TYPE["grass"], TYPE["forest"], TYPE["dirt"], TYPE["hill"])
    # 类别等级：水 0 < 沙 1 < 草/林/泥/丘 2 < 山 3。等级差决定谁被谁磨圆。
    cat = np.full(len(TYPE_NAMES), 2, np.int16)
    cat[list(WATER_IDS)] = 0
    cat[TYPE["sand"]] = 1
    cat[list(MTN_IDS)] = 3
    cell_cat = cat[etype]
    # 山体【不再】按台地等级细分。山体内部是可通行的高地（坦克能开进去、
    # 能放矿），一旦把内部台地当成"更低的一级"，相邻两级的边界就会算出
    # lo、整座山内部被铺满崖壁图块——视觉上处处是墙，实际却能开进去。
    # 高度感改由 mountain 图块按 lev 分层的材质差表达：只换底纹、不画线。
    pet = np.pad(etype, 1, mode="edge")
    pcat = np.pad(cell_cat, 1, mode="edge")

    # lo：哪几条边邻着更低的地形；low_type：这些邻格里等级最低的类型
    # （用来把角尖"咬"成低地纹理，得到圆角而不是 90° 台阶）。
    lo = np.zeros((h, w), np.int32)
    lowest = np.full((h, w), 9, np.int16)
    low_type = np.full((h, w), TYPE["grass"], np.int16)
    for bit, dx, dy in RIDGE_DIRS[:4]:
        nb_cat = pcat[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        nb_et = pet[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        lower = nb_cat < cell_cat
        lo |= np.where(lower, bit, 0).astype(np.int32)
        take = lower & (nb_cat < lowest)
        low_type = np.where(take, nb_et, low_type).astype(np.int16)
        lowest = np.where(take, nb_cat, lowest).astype(np.int16)

    fam_of = {"sand": "sand", "grass": "grass", "forest": "grass",
              "dirt": "dirt", "hill": "grass"}

    # 【不做水面渐变】这一段原来是"深水→中水→浅水→岸线泡沫"的自绘过渡：
    # 给每个水格在靠浅一侧贴一块程序生成的渐变贴片。它在海面上留下一圈
    # 深蓝色小方块（贴片的暗角），是纯自绘的东西。
    # 官方地图整片海就是 shallowwater 的一种图块，没有任何渐变——
    # 见 5 行说明：77 张官方地图里海面只有一种材质。全部删除。

    # ---- 山的三层结构：墙 / 山体内部 / 门 ----
    # 铁律：崖壁图块只表示「不可通行」。山体内部是能开进去、能放矿的高地，
    # 必须铺普通山体土块（mountain.png 的纯碎石底纹）。之前把内部也铺成
    # 崖壁块，整座山看起来全是墙、实际却能开进去，视觉和通行完全对不上。
    mtn_all = np.isin(etype, MTN_IDS)
    gate = gate_mask if gate_mask is not None else np.zeros((h, w), dtype=bool)
    # 门可以落在山外一格（门槛），所以这里【不能】再和 mtn_all 取交集，
    # 否则门槛会被裁掉、门口又缩回墙里——这正是旧版"只剩两格"的直接原因。
    gate &= ~np.isin(etype, WATER_IDS)

    # ---- 山体的三层结构：最外一圈 / 内部 / 门 ----
    # 铁律：「看着是崖」和「走不进去」必须落在同一批格子上。
    # 山体内部能开进去、能放矿，铺官方 mountain.png t0，不带任何崖线；
    # 最外一圈也铺 t0，但带 large-cliff 属性（走不进去）。
    # 旧版内部铺满台线却能开进去，视觉和通行完全对不上，就是这个铁律被破坏。
    body = mtn_all & ~gate
    outer_low = ~mtn_all & ~gate

    # 外圈 = 四正方向邻外部低地的格。
    # lo_wall 记下「低地在本格哪几侧」，后面选 flat 过渡块全靠它。
    wall = np.zeros((h, w), dtype=bool)
    lo_wall = np.zeros((h, w), np.int32)
    p_out = np.pad(outer_low, 1, mode="constant", constant_values=False)
    for _bit, _dx, _dy in RIDGE_DIRS[:4]:
        _nb = p_out[1 + _dy:1 + _dy + h, 1 + _dx:1 + _dx + w]
        wall |= _nb
        lo_wall |= np.where(_nb, _bit, 0).astype(np.int32)
    wall &= body

    # ---- 属性层：只有贴「山外」的那圈才是墙 ----
    # 贴图不动；wall_attr 只决定 large-cliff 落点。
    # wall 按「4 邻低地」算，会误把山内盆地/窄谷四周也算成墙，把谷地封死。
    # 「山外」= 从边界出发、不穿山（门算山）可达的非山格；贴山内低地的是内部，须可走。
    # 只做减法（wall_attr ⊆ wall）：绝不新增 cliff，外墙不松，山体仍由墙+门包裹。
    wall_attr = wall
    try:
        from scipy import ndimage as _ndi_w
        _free = ~mtn_all & ~gate
        _sdw = np.zeros((h, w), dtype=bool)
        _sdw[0, :] = _free[0, :]
        _sdw[-1, :] = _free[-1, :]
        _sdw[:, 0] |= _free[:, 0]
        _sdw[:, -1] |= _free[:, -1]
        _outside = _ndi_w.binary_propagation(_sdw, mask=_free)
        _pow = np.pad(_outside, 1, mode="constant", constant_values=False)
        _touch8 = np.zeros((h, w), dtype=bool)
        for _dx in (-1, 0, 1):
            for _dy in (-1, 0, 1):
                if _dx or _dy:
                    _touch8 |= _pow[1 + _dy:1 + _dy + h, 1 + _dx:1 + _dx + w]
        # 斜向密封：4 邻全是山、斜邻却直接是山外的那一格，是内凹拐角。
        # 它不在原来的 4 邻墙里，会铺成纯山面、不带 large-cliff——玩家从
        # 外面斜踩上来就能进内部。补进 wall，按凹角块（t8/t6/t0/t2）画。
        wall |= body & ~wall & _touch8
        # 属性跟着扩到 8 邻：斜着贴山外的墙一律戴 large-cliff。
        # 只影响斜向暴露的那一圈，内壁（斜邻也不通外）照旧摘掉。
        wall_attr = wall & _touch8
    except Exception:
        pass

    # 门的侧壁：门两旁的山体格，朝门那一侧补一条边——这是门框，不是堵门。
    if side_dir is not None:
        lo_wall = np.where(wall, lo_wall | side_dir.astype(np.int32), lo_wall)

    # ---- 山体最外一圈：官方原图 mountain t0 + large-cliff 属性 ----
    # 官方 Hills 地图里 Mountain Mountain - Ridge / mountain2<biome>_ridge 这类
    # 崖壁块，一格都不铺在山体最外圈（11304 格山体 100% 是 mountain.png 的
    # t0，崖壁块只占 376 格、出现在内部真有落差的地方）。山与低地的交界
    # 完全交给山脚那一圈 flat 过渡块。
    # 我们之前把 ridge 铺在最外圈，得到的是"棕色山体 → 深色描边 → 浅色土坡
    # → 草地"三层硬拼，缩略图上就是围着山的一圈黑框。
    # 这里保留 block（large-cliff）：这一圈确实走不进去，属性和画面要对得上。
    if wall.any():
        _wy, _wx = np.nonzero(wall)
        _has_block = wall_attr[_wy, _wx]
        for _flag in (True, False):
            _sel = _has_block == _flag
            if _sel.any():
                out[_wy[_sel], _wx[_sel]] = np.uint32(_ridge_gid("raw_mtn", 0, 0, _flag))

    # ---- 山体内部不画台地崖线 ----
    # mountain ridge 图块靠相邻首尾相接成线，只适合沿网格轴走的官方崖线。
    # 我们的 lev 边界全是 45° 锯齿，角块首尾差一格接不上，会渲成断续虚线。
    # 官方 Hills 山体 100% 是 mountain t0，没有真实落差就不硬画——
    # 山体保持整片 t0，山脚交给 flat 过渡块。


    # ---- 山脚过渡：铺在山体最外一圈 ----
    # flat 铺在【山体格】上，把靠低地那半格画成草，让绿色咬进山体半格；
    # 铺在低地格上会反过来推出一圈土色带。方向表勿把凹角/补角对调。
    # 用哪套 flat 看【这一侧低地地形】，不看全图 biome——按 biome 会让
    # 挨沙滩的山脚套草版，夹出一条绿边。
    _PN = ("", "s", "w", "d", "h")
    _type_pre = {TYPE["sand"]: 1, TYPE["snow"]: 2, TYPE["dirt"]: 3}
    # 水边用官方 Mountain ShallowWater - Flat（h），不再退化成沙版——
    # 官方的山水交界是水滴咬进岩壁，套沙版会在山脚糊一圈沙色。
    for _wt in WATER_IDS:
        _type_pre[_wt] = 4
    _pre_map = np.zeros((h, w), np.uint8)
    _pe = np.pad(etype, 1, mode="edge")
    # 先四正、再四斜：凹角格（4 邻全山）只有斜邻有低地，靠后四个才能取到材质。
    for _dx, _dy in ((0, -1), (1, 0), (0, 1), (-1, 0),
                     (1, -1), (1, 1), (-1, 1), (-1, -1)):
        _nb = _pe[1 + _dy:1 + _dy + h, 1 + _dx:1 + _dx + w]
        for _tt, _pi in _type_pre.items():
            _sel = (_nb == _tt) & (_pre_map == 0)
            _pre_map[_sel] = _pi
    # 斜角 / 凹角 / 直边一律走官方表（见文件头 FLAT_SIDE / FLAT_CORNER /
    # FLAT_DIAG 的推导过程）。之前这里对调了凹角块和补角块，凹口被糊上
    # 几乎全绿的 t12/t14/t18/t20，斜角又留成 20px 直角缺口。
    _p_low = np.pad(~mtn_all & ~gate, 1, mode="constant", constant_values=False)
    if wall.any():
        _wy, _wx = np.nonzero(wall)
        for _y, _x in zip(_wy.tolist(), _wx.tolist()):
            _n4 = int(lo_wall[_y, _x]) & (RIDGE_N | RIDGE_E | RIDGE_S | RIDGE_W)
            _nd = 0
            if not _n4:
                for _bit, _dx, _dy in ((RIDGE_NE, 1, -1), (RIDGE_SE, 1, 1),
                                       (RIDGE_SW, -1, 1), (RIDGE_NW, -1, -1)):
                    if _p_low[1 + _dy + _y, 1 + _dx + _x]:
                        _nd |= _bit
            _t = ridge_pick(_n4, _nd)
            if _t is None:
                # 四面都是低地的孤立山尖：官方没有对应块，保持原图不铺，
                # 宁可留一个硬边方块，也不自己造一块过渡。
                continue
            _pre = _PN[int(_pre_map[_y, _x])]
            # 贴山外的那一圈（wall_attr）才是墙：铺官方 A2B - Ridge 原图，
            # 半格山面 + 深棕崖壁线 + 半格低地。
            # 贴着山内低地的内壁（wall_attr=False）不是墙，只是盆地边沿，
            # 铺 flat 做平缓过渡——内壁画崖壁线会让山体内部又出现一圈"墙"，
            # 这正是用户之前否掉的那个画面。
            if bool(wall_attr[_y, _x]):
                _fam = "rg%s%d" % (_pre, int(_t))
                if _fam not in _RIDGE_FAMILIES:
                    _fam = "flat%s%d" % (_pre, int(_t))
            else:
                _fam = "flat%s%d" % (_pre, int(_t))
            out[_y, _x] = _ridge_gid(_fam, 0, 0, bool(wall_attr[_y, _x]))

    # ---- 陆地地形之间的过渡（官方 A2B_flat 全套）----
    # 按「本格 A、邻格 B」动态选图，文件名 <本格>2<邻格>，铺在本格上、画进邻格色。
    # 21 格朝向表由 77 张官方 TMX 量得，所有图集一致：
    #   t1/t3/t5/t7 = B 在南/东/西/北；t0/t2/t6/t8 = B 在 SE/SW/NE/NW
    # 只铺 A 一侧（照抄官方 tsx 的 A B - Flat 清单），B 侧保持原图——
    # 两边都铺会成两条平行色带。沙、雪侧主动铺；草只对泥土/岩石/水时铺。
    # 铺反了（b2a）会让沙滩只剩 1 格硬切，或草格套一圈暗绿阴影。
    _LF = {}
    _FLAT_PAIRS = (
        ("sand", "longgrass"), ("sand", "dirt"), ("sand", "snow"),
        ("sand", "stone"), ("sand", "ice"), ("sand", "lava"),
        ("snow", "longgrass"), ("snow", "dirt"), ("snow", "sand"),
        ("snow", "stone"), ("snow", "ice"),
        ("longgrass", "dirt"), ("longgrass", "stone"),
        ("longgrass", "ice"), ("longgrass", "lava"),
        ("dirt", "stone"), ("dirt", "ice"), ("dirt", "lava"),
        ("stone", "lava"),
        # 水陆过渡：官方 Sand / LongGrass / Snow ShallowWater - Flat，铺在
        # 陆地格上，让水"咬"进岸线半格。少了这一层，海岸线就是一排 20px
        # 直角台阶（官方 Two Large Islands 的海岸线是圆滑曲线，靠的就是这批块）。
        ("sand", "shallowwater"), ("longgrass", "shallowwater"),
        ("snow", "shallowwater"), ("dirt", "shallowwater"),
    )
    for _a, _b in _FLAT_PAIRS:
        _f = "%s2%s_flat.png" % (_a, _b)
        if (TERRAIN_DIR / _f).exists():
            _LF[(_a, _b)] = _f
    _LC = {TYPE[n]: c for n, c in (("grass", "longgrass"), ("forest", "longgrass"),
                                   ("hill", "longgrass"), ("sand", "sand"),
                                   ("snow", "snow"), ("dirt", "dirt"))}
    # 邻居是水时统一按浅水处理（全图水面只用 shallowwater 一种图块）。
    # 只参与"邻格"查询：铺过渡块的本格永远是非水的陆地格（_lt_ok 已排除）。
    for _wt in WATER_IDS:
        _LC[_wt] = "shallowwater"
    # 方向语义、角块/斜角块的选择全部走文件头的官方表 FLAT_SIDE /
    # FLAT_CORNER / FLAT_DIAG（77 张官方地图 Ground 层全量反查得到）。
    # 旧实现只按四正方向计数、永远只取四条直边，斜向的沙草边界就被排成
    # 一格一格的半格色块，拐角处两块直边正交相接、内侧留一个 20px 缺口——
    # 缩略图上看就是"撒了一把沙角+草角的小方块"。
    # 官方在拐角用的是 t12/t14/t18/t20 这组凹角块、斜角用 t0/t2/t6/t8，
    # 边界才会像手画的那样收成一条干净的斜线。
    for _k in _LF:
        for _i in range(21):
            _RIDGE_FAMILIES["lt_%s_%s_%d" % (_k[0], _k[1], _i)] = (_LF[_k], 3, _i, 0.0)
    # 山脚过渡已经铺在山体最外一圈（wall）上，低地格不再有 ring 需要避开
    _lt_ok = ~mtn_all & ~gate & ~np.isin(etype, WATER_IDS)
    for _y, _x in zip(*np.nonzero(_lt_ok)):
        _a = _LC.get(int(etype[_y, _x]))
        if _a is None:
            continue
        # 8 邻里出现的异类地形，按出现次数 + 固定优先级选一个主方向。
        _cnt = {}
        for _dx, _dy in ((0, -1), (1, 0), (0, 1), (-1, 0),
                         (1, 1), (-1, 1), (1, -1), (-1, -1)):
            _ny, _nx = _y + _dy, _x + _dx
            if not (0 <= _ny < h and 0 <= _nx < w):
                continue
            _b = _LC.get(int(etype[_ny, _nx]))
            if _b is None or _b == _a:
                continue
            if (_a, _b) not in _LF:
                continue
            _cnt.setdefault(_b, 0)
            _cnt[_b] += 1
        if not _cnt:
            continue
        _b = max(_cnt, key=lambda k: (_cnt[k], k))
        # 四正 / 四斜各自的位掩码，交给官方表选块。
        _n4 = _nd = 0
        for _bit, _dx, _dy in ((RIDGE_N, 0, -1), (RIDGE_E, 1, 0),
                               (RIDGE_S, 0, 1), (RIDGE_W, -1, 0)):
            _ny, _nx = _y + _dy, _x + _dx
            if 0 <= _ny < h and 0 <= _nx < w and _LC.get(int(etype[_ny, _nx])) == _b:
                _n4 |= _bit
        for _bit, _dx, _dy in ((RIDGE_NE, 1, -1), (RIDGE_SE, 1, 1),
                               (RIDGE_SW, -1, 1), (RIDGE_NW, -1, -1)):
            _ny, _nx = _y + _dy, _x + _dx
            if 0 <= _ny < h and 0 <= _nx < w and _LC.get(int(etype[_ny, _nx])) == _b:
                _nd |= _bit
        _t = flat_pick(_n4, _nd)
        if _t is None:
            continue
        out[_y, _x] = _ridge_gid("lt_%s_%s_%d" % (_a, _b, _t), 0, 0, False)

    # ---- 雪岸：从【水面】这一侧铺 ----
    # 官方素材里没有 snow2shallowwater_flat，只有反方向的
    # shallowwater2snow_flat（水面那格结一层薄雪壳，t3 的雪在东侧 7%、
    # t12~t20 凹角 27%）。所以雪和水的交界只能反过来从水面格铺，
    # 铺在雪格上无图可用——这就是雪地地图海岸线一排 20px 直角台阶的原因。
    for _i in range(21):
        _RIDGE_FAMILIES["wsnow_%d" % _i] = ("shallowwater2snow_flat.png", 3, _i, 0.0)
    _water_cells = np.isin(etype, WATER_IDS)
    _snow = etype == TYPE["snow"]
    if _water_cells.any() and _snow.any():
        _ps = np.pad(_snow, 1, mode="constant", constant_values=False)
        _wy, _wx = np.nonzero(_water_cells)
        for _y, _x in zip(_wy.tolist(), _wx.tolist()):
            _n4 = _nd = 0
            for _bit, _dx, _dy in ((RIDGE_N, 0, -1), (RIDGE_E, 1, 0),
                                   (RIDGE_S, 0, 1), (RIDGE_W, -1, 0)):
                if _ps[1 + _dy + _y, 1 + _dx + _x]:
                    _n4 |= _bit
            if not _n4:
                continue
            for _bit, _dx, _dy in ((RIDGE_NE, 1, -1), (RIDGE_SE, 1, 1),
                                   (RIDGE_SW, -1, 1), (RIDGE_NW, -1, -1)):
                if _ps[1 + _dy + _y, 1 + _dx + _x]:
                    _nd |= _bit
            _t = flat_pick(_n4, _nd)
            if _t is None:
                continue
            out[_y, _x] = _ridge_gid("wsnow_%d" % _t, 0, 0, False)

    # 门：山体里的那段门洞。深处保持固定山体色；贴外界那一端铺官方
    # Mountain↔外界 - Flat 过渡块，门洞才不像直角硬切。
    # 77 图实测：山开口用直边 t1/t3/t5/t7、凹角 t12/t14/t18/t20（外界色
    # 咬进半格），图集按门外地形选（草/沙/雪/泥/水）——外界不固定、块固定。
    # 全用官方原图直铺、不自绘；flat 块不带 large-cliff，通行不变。
    # 门槛格保持原地形（不在 gate&mtn_all 里）；门洞深处四周皆山、无低地，
    # flat_pick 返回 None，仍落回纯山体色。
    _low_gate = ~mtn_all          # 非山格都算低地（含门外门槛格）
    _pg = np.pad(_low_gate, 1, mode="constant", constant_values=False)
    for y, x in zip(*np.nonzero(gate & mtn_all)):
        _n4 = 0
        for _bit, _dx, _dy in ((RIDGE_N, 0, -1), (RIDGE_E, 1, 0),
                               (RIDGE_S, 0, 1), (RIDGE_W, -1, 0)):
            if _pg[1 + _dy + y, 1 + _dx + x]:
                _n4 |= _bit
        _nd = 0
        if not _n4:
            for _bit, _dx, _dy in ((RIDGE_NE, 1, -1), (RIDGE_SE, 1, 1),
                                   (RIDGE_SW, -1, 1), (RIDGE_NW, -1, -1)):
                if _pg[1 + _dy + y, 1 + _dx + x]:
                    _nd |= _bit
        _t = flat_pick(_n4, _nd) if (_n4 or _nd) else None
        if _t is not None:
            _pre = _PN[int(_pre_map[y, x])]
            out[y, x] = _ridge_gid("flat%s%d" % (_pre, _t), 0, 0, False)
        else:
            out[y, x] = _ridge_gid("gate", 0, 0, False)

    # ---- 低地一侧的圆角 ----
    # 只磨【真正的转角】：自己是一种地形、相邻两边都是别的地形。
    # 早先只要有一条边临水就磨，结果整条海岸线上每个格子都被咬掉一个
    # 扇形，连起来就是一排锯齿——用户截图里那条"梳齿状"海边就是这个。
    # 直边留给图块本身，转角才倒圆。
    def _pop2(mask):
        return ((mask & 1 != 0).astype(np.int8) + (mask & 2 != 0) +
                (mask & 4 != 0) + (mask & 8 != 0)) >= 2

    # 陆地/沙滩：靠低地磨圆角（不画暗线），只在两条边同时更低时做。
    m_land = (np.isin(etype, LAND_IDS) & _pop2(lo)
              & np.isin(low_type, [TYPE["sand"], TYPE["dirt"]])
              )
    for y, x in zip(*np.nonzero(m_land)):
        fam = fam_of.get(TYPE_NAMES[int(etype[y, x])])
        if fam is None:
            continue
        # 山脚不在这里投影：投影已经由 edge 图块（_edge_tile）画在草地上。
        out[y, x] = _ridge_gid(fam, int(lo[y, x]), 0, False,
                               int(low_type[y, x]))

    _flush_ridges()
    return out


# 装饰物密度：严格对齐官方 77 张地图（解析 Items 层实测）。
# 官方的"装饰"主力是 misc.png 的可交互树（id9~14，unit=tree，坦克撞倒），
# 其次是 longgrass.png 的灌木/草丛植被块；decoration.png 官方仅在 416 格用到，
# 不是主力。地面层基本是纯色（草 id0 占 91%），装饰几乎全在 Items 层。
#
# 官方 skirmish 有树的图：树密度中位 12.3 棵/千草地（25~75 分位 3.8~35.3）。
# 全 77 图灌木 3.5 丛/千草地。官方一张图 82% 只用一种树（几乎都是 id9）。
# 官方树/灌木只长在草地上；沙/雪/冰/山几乎不放（个别山地树 <1/千）。
DECO_TREE_PER_1K = 12.3      # 树：官方 skirmish 中位
DECO_SHRUB_PER_1K = 3.5      # 灌木：官方全图统计
# longgrass 植被块（草丛/灌木，单格完整，从官方 Items 层统计高频 id）
SHRUB_TIDS = (5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 19, 20, 21, 22)
# 可交互树只用 id9（官方主流，一张图一种树，风格统一不杂乱）
TREE_TID = 9


def place_decorations(grid, items, spawns, seed, keep_clear=5, gate_mask=None):
    """在 Items 层铺装饰物，严格对齐官方：草地上放可交互树 + 灌木。

    - 树（misc id9，unit=tree）：密度对齐官方 skirmish 中位 12.3/千草地；
    - 灌木（longgrass 植被块）：约 3.5/千草地；
    - 只长在草地/森林/丘陵；沙/雪/冰/山按官方保持基本不放；
    - 避开出生点、矿池与山门；用低频噪声做"成片树林 + 大片留白"，不逐点互斥。
    """
    h, w = grid.shape
    rs = np.random.RandomState((seed * 7919 + 13) & 0x7FFFFFFF)
    misc_base = TILESET_BASE.get("misc")
    grass_base = TILESET_BASE.get("grass")
    if misc_base is None or grass_base is None:
        return 0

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

    count = 0

    def _place(mask, total, gids, salt):
        """在 mask 内按 clump 疏密落 total 个物件，返回落点数。"""
        nonlocal count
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
        items[sy, sx] = np.array(gids, dtype=np.uint32)[pick]
        taken[sy, sx] = True
        count += n
        return n

    # 树：只长在草地，密度对齐官方中位。树是单位，strictly 避开出生点。
    grass_cells = int(tree_land.sum())
    n_tree = int(round(grass_cells * DECO_TREE_PER_1K / 1000.0))
    _place(tree_land, n_tree, [misc_base + TREE_TID], seed + 1)

    # 灌木：草地 + 森林，密度对齐官方。用 longgrass 植被块（多种随机）。
    shrub_land = np.isin(grid, [TYPE["grass"], TYPE["forest"], TYPE["hill"]])
    n_shrub = int(round(grass_cells * DECO_SHRUB_PER_1K / 1000.0))
    _place(shrub_land, n_shrub, [grass_base + t for t in SHRUB_TIDS], seed + 2)

    return count


def place_command_centers(spawns, w, h):
    """在 Units 层为每个出生点铺一个指挥中心图块。

    第 i 个玩家用图块 id = i（该图块自带 team=i、unit=commandCenter 属性）。
    """
    units = np.zeros((h, w), dtype=np.uint32)
    base = TILESET_BASE.get("units")
    if base is None:
        return units
    for i, (x, y) in enumerate(spawns):
        if 0 <= x < w and 0 <= y < h:
            units[y, x] = base + i
    return units


def encode_layer(grid):
    flat = np.asarray(grid, dtype="<u4").tobytes()
    return base64.b64encode(zlib.compress(flat, 9)).decode("ascii")


def layer_xml(name, lid, grid, w, h):
    return ('<layer id="%d" name="%s" width="%d" height="%d">\n'
            ' <data encoding="base64" compression="zlib">\n%s\n</data>\n</layer>'
            % (lid, name, w, h, encode_layer(grid)))


def write_tmx(path, w, h, seed, players, terrain_gid, items, spawns, intro, ts_xml,
              units=None, cluster_pts=None):
    if units is None:
        units = np.zeros((h, w), dtype=np.uint32)
    cluster_pts = cluster_pts or []
    layers = [
        layer_xml("Ground", 1, terrain_gid, w, h),
        layer_xml("set", 2, terrain_gid, w, h),
        layer_xml("Items", 3, items, w, h),
        layer_xml("Units", 4, units, w, h),
    ]
    next_object_id = 2 + len(cluster_pts)
    xml = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<map version="1.2" tiledversion="1.4.3" orientation="orthogonal" '
           'renderorder="right-down" width="%d" height="%d" tilewidth="20" tileheight="20" '
           'infinite="0" nextlayerid="6" nextobjectid="%d">' % (w, h, next_object_id),
           ts_xml]
    xml.extend(layers)
    xml.append('<objectgroup id="5" name="Triggers">')
    xml.append(' <object id="1" name="map_info" x="0" y="0" width="20" height="20">')
    xml.append('  <properties>')
    xml.append('   <property name="type" value="skirmish"/>')
    xml.append('   <property name="introText" value="%s"/>' % intro.replace('"', "&quot;"))
    xml.append('  </properties>')
    xml.append(' </object>')
    # 资源富集点名称：官方 mapText 对象。不写 activatedBy 即常驻显示，
    # 属性 text/text_zh/textColor/textSize 均照官方地图集格式。文字压在
    # 富矿块（6x6 格）正上方约一格，避免盖住矿池本身。
    for i, (gx, gy) in enumerate(cluster_pts):
        oid = 2 + i
        px = gx * 20.0
        py = gy * 20.0 - 22.0
        xml.append(' <object id="%d" name="资源富集点" type="mapText" '
                   'x="%.2f" y="%.2f">' % (oid, px, py))
        xml.append('  <properties>')
        xml.append('   <property name="text" value="资源富集点"/>')
        xml.append('   <property name="textColor" value="#FFD700"/>')
        xml.append('   <property name="textSize" value="20"/>')
        xml.append('   <property name="text_zh" value="资源富集点"/>')
        xml.append('  </properties>')
        xml.append(' </object>')
    xml.append('</objectgroup>')
    xml.append('</map>')
    Path(path).write_text("\n".join(xml), encoding="utf-8")


def _chaikin(pts, iters=2):
    for _ in range(iters):
        out = []
        n = len(pts)
        for i in range(n):
            p, q = pts[i], pts[(i + 1) % n]
            out.append(0.75 * p + 0.25 * q)
            out.append(0.25 * p + 0.75 * q)
        pts = np.array(out)
    return pts


def _contours(field, level=0.0):
    """取连续标量场的等值线环（亚像素），按面积从大到小返回。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure()
    try:
        # 四周补一圈低于等值线的常量：贴着地图边缘的陆块若不补，contour
        # 会返回不闭合线段，Chaikin 首尾一接就成了横跨全图的巨大三角。
        lo = float(np.nanmin(field)) - 5.0
        padded = np.pad(field.astype(np.float32), 1, mode="constant",
                        constant_values=lo)
        cs = plt.contour(padded, levels=[level])
        segs = [s - 1.0 for s in (cs.allsegs[0] if cs.allsegs else [])]
    finally:
        plt.close(fig)
    out = []
    for s in segs:
        if len(s) < 4:
            continue
        a = 0.5 * abs(np.dot(s[:, 0], np.roll(s[:, 1], 1)) -
                      np.dot(s[:, 1], np.roll(s[:, 0], 1)))
        if a < 1.0:
            continue
        out.append((s, a))
    out.sort(key=lambda t: -t[1])
    return out


def _sdf_of(mask):
    """二值掩膜 → 有符号距离场（内正外负，单位=格）。"""
    from scipy import ndimage as ndi

    m = mask.astype(bool)
    if m.all():
        return np.full(m.shape, 1e3, np.float32)
    if not m.any():
        return np.full(m.shape, -1e3, np.float32)
    return (ndi.distance_transform_edt(m) -
            ndi.distance_transform_edt(~m)).astype(np.float32)


def _round_field(mask, sigma=0.85, grow=0.0):
    """掩膜 → 圆滑场（0 等值线即磨圆后的边界）。

    直接在格心网格上取等值线，边界是每 20px 一个 90° 的阶梯；就算 Chaikin
    磨光，台阶仍会留成一圈等周期的小波浪（放大看像饼干模具压的荷叶边）。
    先转成有符号距离场再高斯模糊，0 等值线就变成曲率连续的曲线，20px
    台阶彻底消失，海岸/山脚才是官方那种真正的圆角。
    """
    from scipy import ndimage as ndi

    f = _sdf_of(mask) + float(grow)
    return ndi.gaussian_filter(f, sigma, mode="nearest")


_NOISE_CACHE = {}


def _edge_noise(shape, freq, seed=0):
    """平滑值噪声（约 ±1），让崖线/岸线有手绘般的不规则起伏。"""
    from scipy import ndimage as ndi

    key = (shape[0], shape[1], round(float(freq), 2), seed)
    hit = _NOISE_CACHE.get(key)
    if hit is not None:
        return hit
    rng = np.random.default_rng(9173 + seed)
    gh = int(shape[0] / freq) + 4
    gw = int(shape[1] / freq) + 4
    small = rng.standard_normal((gh, gw)).astype(np.float32)
    big = ndi.zoom(small, float(freq), order=3)
    big = big[:shape[0], :shape[1]]
    if big.shape != shape:
        pad = np.zeros(shape, np.float32)
        pad[:big.shape[0], :big.shape[1]] = big
        big = pad
    mx = float(np.abs(big).max()) or 1.0
    big = (big / mx).astype(np.float32)
    if shape[0] * shape[1] <= 4_000_000:
        _NOISE_CACHE[key] = big
    return big


# 官方崖壁横剖面（单位：游戏像素，正=高台内侧，负=低地一侧）。
# 实测自官方截图（960x540，自相关确认 20px=1 格，即 1:1）的一段水平崖线：
#   内侧地面 115 → 亮唇 +26%（2~3px）→ 红棕立面 15px→26（暖色 R-B≈63，6px）
#   → 近黑裂缝 8（3px，R-B 掉到 15）→ 中性灰影 46→70（3px）→ 低地 110
# 关键：立面和裂缝是**实色**，几乎盖住地表纹理（不是给地面乘个系数），
# 所以看起来是"一堵岩石墙"，而不是"描了条深色边"。
_S_CLIFF = np.array([-6.0, -4.6, -3.2, -2.0, -1.2, -0.6, 0.2,
                     1.2, 2.6, 4.0, 5.2, 6.2, 7.6], np.float32)
# 高台内侧为正、低地一侧为负。官方实测（960x540 截图，20px=1 格）：
#   内侧地面 105 → 崖顶亮唇 → 立面 89/78/64/47/32（暖棕，几乎不透纹理）
#   → 崖脚 15/8 近黑 → 低地 17/38/50/76 → 地面 116
# 关键是**硬边**：立面和黑缝都是实色整段，只有两头各 1~2px 过渡，
# 所以放大看是"一块岩石墙"，而不是一圈羽化过的描边。
_A_CLIFF = np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.94,
                     0.96, 0.96, 0.94, 0.86, 0.55, 0.00], np.float32)
_R_CLIFF = np.array([110, 92, 74, 52, 26, 12, 24,
                     34, 46, 58, 70, 90, 120], np.float32)
_G_CLIFF = np.array([92, 74, 58, 38, 16, 3, 6,
                     11, 18, 24, 33, 50, 74], np.float32)
_B_CLIFF = np.array([80, 62, 48, 30, 10, 0, 1,
                     3, 6, 10, 19, 36, 58], np.float32)
# 低地一侧只做乘法压暗：阴影落在草地上就该是"深绿"，混棕色会得到一圈
# 脏兮兮的土色描边，而且草地比沙地暗，实色阴影在草地上根本看不出来。
_K_CLIFF = np.array([1.00, 0.80, 0.55, 0.34, 0.18, 0.12, 1.00,
                     1.00, 1.00, 1.00, 1.00, 1.00, 1.00], np.float32)

# ---- 崖壁剖面（按官方游戏内截图逐像素采样）----
# 山脚是 8~10px 的完整明暗结构，非一条黑线：草地→变暗→最暗(99,81,49)
# →暗棕→红棕→山体本色。靠「先提亮、再转暗、压到最暗、回本色」表现体积。
# s = 到边界距离（0=边界向内），只铺靠边 8px，其余保留官方纹理。
# 最暗只到 (99,81,49)（比本色暗三成），纯黑描边对比度是官方 4 倍，禁用。
_S2 = np.array([0.0, 1.2, 2.6, 4.0, 6.0], np.float32)
# 立面实测仅约 4px：最暗压在边界线上，往内 4px 迅速回本色；铺 13px 会成粗黑框。
_A2 = np.array([0.96, 0.94, 0.78, 0.40, 0.00], np.float32)
_R2 = np.array([48, 86, 118, 136, 143], np.float32)
_G2 = np.array([22, 38, 78, 100, 103], np.float32)
_B2 = np.array([16, 22, 56, 82, 86], np.float32)

# ---- 低地一侧的投影 ----
# 台地显「凸」靠影子落在低处：草/沙靠山侧要压暗，且须跨边界画到低地格。
# 用乘法压暗（叠黑会发脏）：草变深绿、沙变深黄。影子朝远离山体方向渐隐。
_PS = np.array([0.0, 7.0, 13.0, 20.0], np.float32)
_PK = np.array([0.50, 0.58, 0.80, 1.00], np.float32)


def _draw_cliff(out, m, u, seed=0):
    """按官方剖面在 m 的边界上叠一条"岩石墙"。

    大块台地用标准 14px 剖面；两三格的小石包若也套 14px，整颗会被描边吞掉，
    官方那种小石包是没有崖线的——所以小块按 1/1.7 收窄。
    """
    from scipy import ndimage as ndi

    lb, n = ndi.label(m)
    if n > 1:
        sz = np.bincount(lb.ravel())
        # 面积单位是画布像素，换算成「格」再比较
        cell_px = (TILE * u) ** 2
        lim = 30.0 * cell_px
        small_ids = [i for i in range(1, n + 1) if 0 < sz[i] <= lim]
        if small_ids:
            big = m & ~np.isin(lb, small_ids)
            if big.any():
                out = _draw_cliff_core(out, big, u, seed)
            small = m & np.isin(lb, small_ids)
            # 十几格以上的小石包给一条细一点的崖线；再小的（3~4 格的碎石）
            # 干脆不画——官方地图上这种小石头就是一块贴图，没有边。
            tiny_ids = [i for i in small_ids if sz[i] <= 12 * cell_px]
            if tiny_ids:
                small = small & ~np.isin(lb, tiny_ids)
            if small.any():
                out = _draw_cliff_core(out, small, u * 3.0, seed + 3)
            return out
    return _draw_cliff_core(out, m, u, seed)


def _draw_cliff_core(out, m, u, seed=0):
    """实际绘制：把距离换算成游戏像素，再按官方剖面插值上色。

    官方崖线实测结构（单位游戏像素，正=高台内侧）：
        +8 亮唇 +25%（受光的崖顶）→ +7..0 红棕立面（渐暗，暖色 R-B≈63）
        → 0..-2 近黑崖脚裂缝 → -2..-6 低地灰影（慢慢恢复地面）
    立面是实色（盖住地表纹理），所以看着是"一堵墙"而不是"描了条边"。
    """
    from scipy import ndimage as ndi

    if not m.any():
        return out
    d_in = ndi.distance_transform_edt(m).astype(np.float32)
    d_out = ndi.distance_transform_edt(~m).astype(np.float32)
    s = (d_in - d_out) / max(u, 1e-6)          # 换成游戏像素

    # 崖线不是数学曲线：叠两层噪声让它在 1~3px 尺度上自然抖动
    s = s + 0.9 * _edge_noise(m.shape, max(3.0, 7.0 * u), seed) \
          + 0.45 * _edge_noise(m.shape, max(1.5, 2.6 * u), seed + 5)

    band = (s > -9.0) & (s < 12.0)
    if not band.any():
        return out

    k = np.where(band, np.interp(s, _S_CLIFF, _K_CLIFF), 1.0).astype(np.float32)
    a = np.where(band, np.interp(s, _S_CLIFF, _A_CLIFF), 0.0).astype(np.float32)

    # 立面颜色带一点地表颗粒感，避免一整条塑料色
    lum = out.mean(2) * (1.0 / 150.0)
    grain = (0.90 + 0.22 * lum)[..., None]
    col = np.stack([np.interp(s, _S_CLIFF, _R_CLIFF),
                    np.interp(s, _S_CLIFF, _G_CLIFF),
                    np.interp(s, _S_CLIFF, _B_CLIFF)], axis=-1).astype(np.float32)
    out = out * k[..., None]
    out = out * (1.0 - a[..., None]) + col * grain * a[..., None]

    # 崖顶亮唇：官方是"地面本身被照亮"，纹理仍在，所以用乘法而不是盖色
    lip = np.exp(-((s - 6.6) / 1.3) ** 2) * band
    out = np.clip(out * (1.0 + 0.12 * lip[..., None]), 0, 255)
    return out


def _tile_pattern(tex, u, tint=1.0):
    """把 20px 图块按当前缩放做成可平铺阵列（缩小时先做面积平均，避免闪）。"""
    t = np.clip(tex.astype(np.float32) * float(tint), 0, 255)
    n = max(1, int(round(TILE * u)))
    if n == TILE:
        return t.astype(np.float32), TILE
    src = t.astype(np.uint8)
    if n < TILE:
        pat = np.asarray(Image.fromarray(src).resize((n, n), Image.BOX))
    else:
        pat = np.asarray(Image.fromarray(src).resize((n, n), Image.NEAREST))
    return pat.astype(np.float32), n


def _smooth_ground(grid, lev, scale):
    """按官方地图的视觉规则重绘地面。

    官方地形有三条硬规则，之前的实现一条都没对上：
      1. 地表底纹在整片区域里是连续的，高台不会被调亮成另一种颜色；
      2. 高差靠一条**很粗**的崖壁线表达（亮唇→红棕立面→近黑→低地阴影，
         总宽约 13px≈0.65 格），所以远看山的边缘非常"跳"；
      3. 海岸线是圆润曲线，深度分层是几条平行的平滑曲线。
    这里用有符号距离场 + 等值线把边界磨圆，再按实测剖面叠崖壁。
    """
    from scipy import ndimage as ndi

    h, w = grid.shape
    H, W = h * scale, w * scale
    u = scale / float(TILE)                    # 画布像素 / 游戏像素
    seed_sand = int(abs(float(grid[0, 0]) * 31 + float(grid[-1, -1]) * 17)) % 97
    mtn_ids = (TYPE["mountain"], TYPE["cliff"], TYPE["peak"])
    mtn_cell = np.isin(grid, mtn_ids)
    water_cell = np.isin(grid, (TYPE["deep"], TYPE["water"], TYPE["shallow"]))
    land_cell = ~water_cell

    # 离岸距离（格）：水内为正、陆上 0。用它取等值线，深浅水带就是一组
    # 彼此平行、天然圆滑的曲线，而不是逐圈膨胀出来的 45° 折线。
    # 注意方向：edt(m) 是"每个 m 像素到最近的非 m 像素"的距离，
    # 所以 edt(water_cell) 在陆上为 0、在水里递增（离岸距离），
    # edt(land_cell) 则是陆上离水距离（内陆深度）。两者别写反。
    d_shore = ndi.distance_transform_edt(water_cell).astype(np.float32)
    d_shore = ndi.gaussian_filter(d_shore, 1.0) if water_cell.any() else np.zeros((h, w), np.float32)
    if land_cell.any():
        d_inland = ndi.distance_transform_edt(land_cell).astype(np.float32)
        d_inland = ndi.gaussian_filter(d_inland, 0.8)
    else:
        d_inland = np.zeros_like(d_shore)

    # 画布：先铺满草地底纹，任何缝隙都不会露出黑底
    out = np.zeros((H, W, 3), np.float32)
    pat, pn = _tile_pattern(_type_texture(TYPE["grass"]), u)
    ry = np.arange(H) % pn
    rx = np.arange(W) % pn
    out[:] = pat[ry][:, rx]
    lab = np.zeros((H, W), np.int16)

    # 层（低 → 高）：森林/泥土/丘陵/沙滩/各高度山体/水
    # 值为连续场，取 0 等值线；grow 让相邻类型轻微重叠，避免缝隙。
    layers = []
    for tname in ("forest", "dirt", "hill"):
        layers.append((_round_field(grid == TYPE[tname], 0.85, 0.45),
                       _type_texture(TYPE[tname]), 1.0, tname))
    for k in (1, 2, 3, 4):
        layers.append((_round_field(mtn_cell & (lev == k), 0.72, 0.30),
                       _type_texture(TYPE["mountain"]),
                       MTN_TINT["mtn%d" % k], "mtn%d" % k))
    # 水最后铺，保证海岸线由水的圆滑等值线说了算。水色不做三层硬色带，
    # 而是按离岸距离连续混色——官方海面是从浅滩一路渐变到深海的。
    wfield = _round_field(water_cell, 1.45, 0.25)
    _lb, _nl = ndi.label(land_cell)
    if _nl:
        _sz = np.bincount(_lb.ravel())
        _small = np.isin(_lb, [i for i in range(1, _nl + 1) if _sz[i] <= 80])
        if _small.any():
            # 小岛在 1.45 格高斯模糊下会被水体吞掉。以前用常数 -5 强压，
            # 常数场没有距离梯度，等值线就沿原始格子边界走 → 岸线变成
            # 一格一格的方块折角，连沙滩都跟着方。正确做法是用小岛自身
            # 的 SDF（连续距离场）去压水场：岛内为负、岛外为正，取 min
            # 后 0 等值线自然是一条圆滑曲线。
            # 高模糊场（1.45）负责主岸线的圆滑，但会把小岛整个抹平；
            # 低模糊场（0.5）能保住小岛。只在小岛邻域用低模糊场替换，
            # 让小岛完整露出水面，沙滩只在外围一圈。
            w_sharp = ndi.gaussian_filter(_sdf_of(water_cell), 0.5, mode="nearest")
            near = ndi.binary_dilation(_small, iterations=5)
            # 只替换真正孤立的小岛邻域：连着主大陆的窄半岛若也用低模糊场，
            # 根部会留一个尖角。用 erosion 把贴近大陆的部分剔除掉。
            mainland = ndi.binary_erosion(land_cell & ~_small, iterations=4)
            near = near & ~ndi.binary_dilation(mainland, iterations=3)
            wfield = np.where(near, w_sharp - 0.15, wfield).astype(np.float32)
    layers.append((wfield, _type_texture(TYPE["shallow"]), 0.72, "water"))

    from matplotlib.path import Path as MPath
    for idx, (field, tex, tint, name) in enumerate(layers):
        if float(field.max()) < 0.0:
            continue
        if float(field.min()) >= 0.0:
            mask_img = Image.new("L", (W, H), 255)   # 整层覆盖
            m = np.ones((H, W), bool)
        else:
            rings = _contours(field, 0.0)
            if not rings:
                continue
            big = [(_chaikin(r, 2) * scale, a) for r, a in rings]
            paths = [MPath(r) for r, _a in big]
            mask_img = Image.new("L", (W, H), 0)
            dr = ImageDraw.Draw(mask_img)
            for i, (ring, area) in enumerate(big):
                depth = 0
                p0 = tuple(ring[0])
                for j, pj in enumerate(paths):
                    if j == i or big[j][1] <= area:
                        continue
                    if pj.contains_point(p0):
                        depth += 1
                pts = [(float(q[0]), float(q[1])) for q in ring]
                if depth % 2 == 1:
                    # 洞：必须真的挖掉。以前这里是 continue，结果大环先被
                    # 整个填满，洞里的东西（海中小岛、山间湖）就被盖住了。
                    dr.polygon(pts, fill=0)
                    dr.line(pts + pts[:2], fill=0, width=2)
                    continue
                dr.polygon(pts, fill=255)
                dr.line(pts + pts[:2], fill=255, width=2)
            m = np.asarray(mask_img) > 127
        if not m.any():
            continue
        pat, pn = _tile_pattern(tex, u, tint)
        ys, xs = np.nonzero(m) if not m.all() else (None, None)
        if ys is None:
            out[:] = pat[ry][:, rx]
        else:
            out[ys, xs] = pat[ry[ys], rx[xs]]
        lab[m] = idx + 1

    # 水体渐变：浅水 → 中水 → 深水，按离岸距离连续混合
    wlabel = next((i + 1 for i, l in enumerate(layers) if l[3] == "water"), 0)
    if wlabel:
        wm = lab == wlabel
        if wm.any():
            # 关键：不能用 ndi.zoom(d_shore) —— d_shore 是格心上的整数
            # 距离，双线性放大后每格内是一个线性金字塔，等深浅线就呈一格
            # 一个的方块/菱形。wmask 是多边形平滑后的曲线边界，在画布
            # 空间直接算 EDT 得到的是到曲线的连续距离，没有格纹。
            dw_c = ndi.distance_transform_edt(wm).astype(np.float32) / float(scale)
            p_sh, _n = _tile_pattern(_type_texture(TYPE["shallow"]), u, 0.72)
            p_md, pn = _tile_pattern(_type_texture(TYPE["water"]), u, 1.0)
            p_dp, _n2 = _tile_pattern(_type_texture(TYPE["deep"]), u, 1.0)
            ry2 = np.arange(H) % pn
            rx2 = np.arange(W) % pn
            ys, xs = np.nonzero(wm)
            a1 = np.clip((dw_c[ys, xs] - 0.75) / 0.95, 0.0, 1.0)[:, None]
            a2 = np.clip((dw_c[ys, xs] - 2.0) / 1.3, 0.0, 1.0)[:, None]
            c = p_sh[ry2[ys], rx2[xs]] * (1 - a1) + p_md[ry2[ys], rx2[xs]] * a1
            c = c * (1 - a2) + p_dp[ry2[ys], rx2[xs]] * a2
            out[ys, xs] = c

    # 沙滩：沿水岸线外侧铺一条宽度随机的沙带。必须用画布空间的距离场，
    # 才能保证沙带和水的圆滑岸线严丝合缝；用两套各自取等值线会在缝上
    # 漏出绿边，看着像沙滩被啃掉一块。
    if wlabel:
        wmask = lab == wlabel
        if wmask.any():
            dland = ndi.distance_transform_edt(~wmask).astype(np.float32)
            # 宽度用低频噪声（几十格一个起伏），高频抖动会让沙滩外缘
            # 变成一圈锯齿；边缘再羽化 1.5px，避免硬台阶。
            wpx = (1.15 + 1.45 * _edge_noise((H, W), max(40.0, 70.0 * u), 11)) * scale
            alpha = np.clip((wpx - dland) / (1.5 * u), 0.0, 1.0)
            mtn_lab = [i + 1 for i, l in enumerate(layers) if l[3].startswith("mtn")]
            if mtn_lab:
                alpha = np.where(np.isin(lab, mtn_lab), 0.0, alpha)
            alpha = np.where(wmask, 0.0, alpha)
            sm = alpha > 0.02
            if sm.any():
                p_sd, pn3 = _tile_pattern(_type_texture(TYPE["sand"]), u, 1.0)
                ry3 = np.arange(H) % pn3
                rx3 = np.arange(W) % pn3
                ys, xs = np.nonzero(sm)
                a3 = alpha[ys, xs][:, None]
                out[ys, xs] = out[ys, xs] * (1 - a3) + p_sd[ry3[ys], rx3[xs]] * a3

    # 崖壁：官方高台边缘是一条很粗的崖线，远看非常"跳"
    mtn_labels = [i + 1 for i, l in enumerate(layers) if l[3].startswith("mtn")]
    if mtn_labels:
        # 官方山体内部是均匀的岩石地表，只有**外缘**一条粗崖边。
        # 以前对每一级台地 lab==li 各画一圈，等级 1..4 就叠成四层同心
        # 年轮（靶心），官方完全没有。合并所有台地只画一条外轮廓线；
        # 台地层次靠 MTN_TINT 的轻微明度差表达，不再叠粗黑线。
        m = np.isin(lab, mtn_labels)
        if m.any():
            out = _draw_cliff(out, m, u, seed=1)

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def render_preview(path, gid_grid, items, spawns, max_side=1200, grid=None, lev=None,
                   cap_px=160):
    """按 GID 逐块拼贴渲染封面——必须和游戏加载 .tmx 的渲染完全一致。

    以前这里走 `_smooth_ground()` 单独画一套"像素级平滑图"，只有封面好看，
    游戏里加载 .tmx 看到的仍是方块图块，两者对不上。现在崖壁/圆角都已经
    烘焙进图块本身，封面按 GID 拼贴即可与游戏逐像素一致。
    """
    h, w = gid_grid.shape
    long_side = max(w, h)
    if long_side >= 400:
        # 400 格以上的巨型图：官方同尺寸地图的封面就是 500x500（例如
        # assets/maps 里 400x400 的官方图），160 会把整条崖壁糊成一块棕色，
        # 封面和游戏内看到的地形对不上。这里跟着官方走，上限放到 500。
        # 同时保证 2px/格 渲染，避免 scale 掉到 1（每格只剩 1 像素，
        # 崖壁线全部丢失）。
        max_side = max(max_side, long_side * 2)
        cap_px = max(cap_px or 0, 500)
    scale = max(1, int(max_side / long_side))
    out = Image.new("RGB", (w * scale, h * scale), (10, 20, 30))
    draw = ImageDraw.Draw(out)
    cache = {}

    def tile_img(gid):
        if gid in cache:
            return cache[gid]
        if int(gid) in RIDGE_IMAGES:
            tile = RIDGE_IMAGES[int(gid)].copy()
            if scale == 1:
                # 巨型图（400x400）边长大过 max_side，scale 只能取 1：每格
                # 只有 1 像素。此时必须把 20x20 图块整体缩成 1x1 求平均色，
                # 绝不能直接贴原图——原图会压到右边/下边 19 格上，最后每格
                # 只剩图块左上角那一个像素，预览满屏规则色点（假崖壁框）。
                tile = tile.resize((1, 1), Image.BOX)
            else:
                # 缩略图用 LANCZOS 而不是 NEAREST：崖壁只有 4px，直接跳采样
                # 会把它整条丢掉，封面上的山就变成一块平的棕色。
                tile = tile.resize((scale, scale),
                                   Image.NEAREST if scale >= 20 else Image.LANCZOS)
            cache[gid] = tile
            return tile
        png, cols, tid = GID_INFO.get(int(gid), ("longgrass.png", 5, 0))
        p = (BASE_DIR if png in ("misc.png", "decoration.png") else TERRAIN_DIR) / png
        if not p.exists():
            p = TERRAIN_DIR / "longgrass.png"
        im = Image.open(p).convert("RGBA")
        x, y = (tid % cols) * TILE, (tid // cols) * TILE
        tile = im.crop((x, y, x + TILE, y + TILE))
        if scale == 1:
            # 同上：1 像素/格时整块缩成 1x1，取平均色。
            tile = tile.resize((1, 1), Image.BOX)
        else:
            tile = tile.resize((scale, scale), Image.NEAREST)
        cache[gid] = tile
        return tile

    for y in range(h):
        for x in range(w):
            out.paste(tile_img(gid_grid[y, x]), (x * scale, y * scale))

    # Items 层：装饰物按贴图带透明合成；资源矿池另外画亮点标记
    res_gids = set()
    for g in TYPE_GIDS.get("res_pool", []):
        res_gids.add(int(g))
    ys, xs = np.where(items > 0)
    for x, y in zip(xs, ys):
        gid = int(items[y, x])
        if gid in res_gids:
            # 矿池标记要做醒目：官方 misc 矿池贴图本身是暗色矿坑，
            # 缩小到封面尺度几乎看不见，玩家会以为这片没矿。
            r = max(3, int(scale * 0.85))
            cx, cy = x * scale + scale // 2, y * scale + scale // 2
            draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                         fill=(255, 226, 96), outline=(128, 74, 0))
        else:
            out.paste(tile_img(gid), (x * scale, y * scale), tile_img(gid))
    TEAM_COLORS = [(76, 175, 80), (244, 67, 54), (255, 235, 59), (33, 150, 243),
                   (255, 152, 0), (156, 39, 176), (0, 188, 212), (233, 30, 99)]
    for i, (x, y) in enumerate(spawns):
        color = TEAM_COLORS[i % len(TEAM_COLORS)]
        r = max(3, scale * 2)
        cx, cy = x * scale + scale // 2, y * scale + scale // 2
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline=(255, 255, 255))

    # 普通地图的封面压到 160x160——官方小图封面就是这个尺寸，再大没有意义。
    # 巨型图（>=400 格）已在上面放宽到 500x500：游戏支持 500（官方 400x400
    # 地图的封面就是 500x500），160 对 400 格来说每格不到 0.4px，崖壁线会
    # 整条消失，封面看起来像一块平涂的棕色，和游戏内对不上。
    if cap_px and max(out.size) > cap_px:
        _sc = cap_px / float(max(out.size))
        out = out.resize((max(1, int(round(out.width * _sc))),
                          max(1, int(round(out.height * _sc)))), Image.LANCZOS)
    out.save(path)


# 平滑等值线描边：官方的崖壁是引擎按地形轮廓实时描出来的，任意角度都
# 平滑。20px 的图块画不出这种曲线（最多画到 90° 台阶 + 小圆角），
# 所以预览图改成在像素级按「平滑等值线」描边——曲线跨格连续，和官方一致。
EDGE_GROUPS = [
    # (地形 id 元组, 暗带强度, 亮唇强度, 平滑半径(格), 带宽)
    ((TYPE["mountain"], TYPE["cliff"], TYPE["peak"]), 0.86, 0.34, 1.35, 0.46),
    ((TYPE["hill"],), 0.22, 0.08, 1.2, 0.30),
    ((TYPE["deep"], TYPE["water"], TYPE["shallow"]), 0.10, 0.05, 1.2, 0.26),
]


def _draw_smooth_edges(img, grid, scale):
    from scipy import ndimage as ndi

    h, w = grid.shape
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    for types, kd, kr, sigma, wfrac in EDGE_GROUPS:
        mask = np.isin(grid, types).astype(np.float32)
        if mask.sum() < 20:
            continue
        # 先把格子硬边放大 4 倍再高斯：磨圆半径只有几个像素，轮廓位置
        # 几乎不动（直接在原分辨率高斯会把整条边推进一格，差半个身位）。
        up = 4
        big = np.kron(mask, np.ones((up, up), np.float32))
        sm = ndi.gaussian_filter(big, sigma, mode="nearest")
        s8 = np.clip(sm * 255.0, 0, 255).astype(np.uint8)
        img2 = Image.fromarray(s8, "L").resize((w * scale, h * scale), Image.BILINEAR)
        S = np.asarray(img2, dtype=np.float32) / 255.0
        # 关键：先在像素级把「地形边界」本身变成渐变。
        # Ground 层是 20px 方块的硬拼，边界必然是 90° 台阶；这里用平滑
        # 后的类型场 S 把两种地表纹理混合，台阶就被"溶解"成一条过渡带，
        # 边界可以是任意角度的曲线——和官方引擎描边的效果一致。
        wgt = np.clip((S - 0.5) / 0.30 + 0.5, 0.0, 1.0)
        tex = _type_texture(types[0]).astype(np.float32)
        tiled = np.tile(tex, (arr.shape[0] // TILE + 1, arr.shape[1] // TILE + 1, 1))
        tiled = tiled[:arr.shape[0], :arr.shape[1]]
        blur = np.clip(1.0 - np.abs(S - 0.5) / 0.30, 0.0, 1.0)
        arr = arr * (1 - (wgt * blur)[..., None]) + tiled * (wgt * blur)[..., None]

        band = np.exp(-((S - 0.5) / wfrac) ** 2)
        # 靠格子内侧的暗带更重（模拟崖壁阴影），外侧快速收掉
        inside = np.clip((S - 0.5) / 0.42, 0.0, 1.0)
        arr = arr * (1.0 - kd * band * (0.40 + 0.60 * inside))[..., None]
        rim = np.exp(-((S - 0.5 - 0.40) / 0.22) ** 2)
        arr = np.clip(arr * (1.0 + kr * rim[..., None]), 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


# ---------------------------------------------------------------------------
# 单张地图生成
# ---------------------------------------------------------------------------
SIZES = {
    "small": (96, 96), "medium": (144, 144), "large": (200, 200),
    "huge": (280, 280), "epic": (400, 400),
}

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
        for _k in (1, 2, 3):
            lab, n = _ndi_b.label(z == _k)
            if n <= 1:
                continue
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            small = [i for i in range(1, n + 1) if sizes[i] < min_area]
            if small:
                z[np.isin(lab, small)] = 9
        if (z == 9).any():
            _ind = _ndi_b.distance_transform_edt(z == 9, return_distances=False,
                                                 return_indices=True)
            z = z[tuple(_ind)]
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


def generate_one(seed, w, h, players, symmetry="rotational", land_ratio=0.55, relief=1.0,
                 resource_density=1.0, biome="mixed", cluster_count=2,
                 label_clusters=False, hard_walls=False):
    # 山体外墙属性：默认 large-cliff；实验开关开启时 lava-cliff（全单位不可通行）。
    # 必须在 tileset_xml() 之前设置，使官方图集 XML 缓存按新属性重建。
    set_wall_attr("lava-cliff" if hard_walls else "large-cliff")
    tileset_xml()  # 确保 GID_INFO / TYPE_GIDS 已就绪
    rng = random.Random(seed)
    grid, elev, ms = generate_terrain(w, h, seed, land_ratio, relief, symmetry)
    # 注意：山门【不能】在这里开。此时地形还没对称化、没磨圆、没铺沙滩、
    # 没平整基地，算出来的门到最终地形上必然错位（旧版只剩两格能进就是
    # 这个原因）。山门统一放到所有整形结束之后，见下方 carve_gates。
    grid = symmetrize_grid(grid, symmetry)
    # 轮廓磨圆：把逐格硬切留下的 90° 锯齿磨成圆滑曲线（山脚/林缘）
    grid = smooth_shapes(grid, iters=3)
    # 山体轮廓对齐 2 格网格。
    #
    # 这不是审美选择，是图块拼接的硬约束：mtn2mtn_ridge 的九宫格每块只画
    # 一条边或一个角，线头落在格子中线（x=8 / y=9~11）。只有当每一级台阶
    # 都是 2 格宽时，相邻边块的线头才能一一对接、连成一条折线；1 格台阶
    # 必然错位，拼出来是"一截一截的碎线"。
    # 实测 1 格台阶在 20px 图块上也确实像"锯齿楼梯"，比 2 格方块难看。
    grid = quantize_mountains(grid, block=2, seed=seed)
    # 海岸线曲率平滑：削掉逐格阈值切出来的一格宽"手指"和小湾。
    # 放在山体量化之后：那时地形已经不再变动，平滑出来的海岸不会被
    # 后续的山体整形重新切碎。只动陆地，不碰山体，通行性不变。
    grid = smooth_coastline(grid, iters=3, vote=4)
    # 填掉礁石级的小水洼：1~2 格纯蓝铺在陆地上，看着就是"水漏到地上了"。
    # 小水洼在 20px 网格上就是"地上挖了个水坑"，尤其在沙漠/雪原主题里
    # 和沙面、雪面完全不搭，用户明确说不要。60 格以内一律填平，只留真正
    # 的湖（那种才会被当成地形，而不是贴纸）。
    grid = fill_tiny_ponds(grid, inland_max=60)
    # 沙滩：沿海岸铺 2 格连续沙带（官方海岸的标准结构）
    grid = add_beaches(grid, width=2, seed=seed)
    # 允许出生点分布到所有「够大的」陆块——海岛/多大陆图上，出生点应
    # 各据一方，而不是全挤在最大那块。碎小块（<1% 面积）不用于出生。
    # 只有「够大」的陆块才放基地：曾经有个 171 格的孤岛被选中，基地开局就
    # 被海困死（connected=False）。门槛按地图面积 8% 起步，凑不够队伍数
    # 再逐级放宽，最后兜底用最大陆块。
    # 这游戏有海军：隔海的小岛只要面积够、能放下基地和矿池，就允许自成
    # 一岛。上一版把门槛卡到「主大陆级别」是错的——那会把合法的岛战图
    # 判成不可用。现在只排除真正放不下基地的小碎岛（<0.6% 面积或 <80 格）。
    comps = large_land_components(grid, min_frac=0.006)
    if comps:
        _floor = max(80, int(0.006 * w * h))
        comps = [c for c in comps if c[0] >= _floor]
    spawn_allowed = np.zeros((h, w), dtype=bool)
    for _size, mask, _cells in comps:
        spawn_allowed |= mask
    if not spawn_allowed.any():
        spawn_allowed = largest_land_component(grid)

    # 宽阔山体内部也可作出生点：内部坦克可走、只有外圈墙挡人。只收内切
    # 半径足够大的核心区——小内部放不下基地、也未必开得出门，不强求。
    # 山内基地跳过平整（平整会把中心挖成非山，四周山格随即被判成墙困死）。
    base_r = max(6, int(min(w, h) * 0.035))
    mtn_core = wide_mountain_interior(grid, max(9, int(min(w, h) * 0.05)))
    spawn_allowed = spawn_allowed | mtn_core

    # 出生点：按默认奇偶分队，同队在同一片开阔内陆里松散分布；基地四周
    # 留足陆地、远离海岸，不再排成一排，也不会贴在沙嘴/岸边。
    spawns = pick_spawns(grid, w, h, players, seed,
                         spawn_allowed, mtn_core, base_r)

    # 基地周围清出足够大的开阔平地（半径随地图尺寸，至少 6 格）。
    # 山内出生点不平整：内部本就开阔可走，平整反而把中心挖成非山、
    # 四周山格被重判成墙，把基地困死在自造的墙圈里。
    # 对称化以半张图为源覆盖另一半：对称位置也要一起平整，否则落在被
    # 覆盖半区的基地会被未平整（可能仍是海水/山体）的地形盖掉。
    def _sym_pts(x, y):
        if symmetry == "rotational":
            return [(x, y), (w - 1 - x, h - 1 - y)]
        if symmetry == "mirror":
            return [(x, y), (w - 1 - x, y)]
        return [(x, y)]

    for i, (x, y) in enumerate(spawns):
        for (fx, fy) in _sym_pts(x, y):
            if mtn_core[fy, fx]:
                continue
            flatten_area(grid, fx, fy, base_r, seed=seed + i * 7919)

    # 基地出口/出生点连通全交给山门（carve_gates），不再挖走廊：
    # 走廊会在墙上多开一条既非门非墙的缝，两侧山格被误判成墙、封死内部。
    # 门 = 墙上开洞、允许所有陆军通行；每座大山开 2~4 扇门即可保证连通，
    # 山体保持完整、内部 100% 可通行。
    base = spawns[0]

    # 最后再清理一次基地周围（可能贴到基地），然后镜像。
    for i, (x, y) in enumerate(spawns):
        for (fx, fy) in _sym_pts(x, y):
            if mtn_core[fy, fx]:
                continue
            flatten_area(grid, fx, fy, base_r, seed=seed + i * 7919)
    grid = symmetrize_grid(grid, symmetry)

    # 统计用：所有出生点是否落在同一块陆地上（隔海不算，海军图正常为 False）。
    land_connected = all(p in reachable_from(grid, base) for p in spawns)

    # 地形到这里彻底定型（对称化 / 磨圆 / 沙滩 / 平整都做完了），
    # 山体保持完整，现在才开山门：掩码和最终网格逐格一致，不会再被墙吞掉一半。
    gate_mask, enterable_mtn, gate_side = carve_gates(grid, seed)

    # 所有整形结束（基地平整、山门开凿）之后再统一换肤，基地周围、
    # 门槛等处的草地也会跟着主题走，不会留下绿色圆盘。
    grid, bmap = apply_biome(grid, biome, seed, symmetry)

    items, res_count, n_clusters_placed, cluster_pts = place_resources(
        grid, spawns, seed, enterable=enterable_mtn, no_pool=gate_mask,
        density=resource_density, cluster_count=cluster_count)
    # 有海军，隔海不算断开。connected 只要求每个出生岛能自给自足：
    # 附近有资源池（place_resources 会为每个基地放 2~3 个），且岛本身
    # 够大（出生点已在 spawn_allowed 里筛过）。
    res_base = TILESET_BASE.get("misc")
    if res_base is None:
        connected = True
    else:
        res_center = res_base + 4
        rr = max(10, int(min(w, h) * 0.17))
        connected = True
        for sx, sy in spawns:
            y0, y1 = max(0, sy - rr), min(h, sy + rr + 1)
            x0, x1 = max(0, sx - rr), min(w, sx + rr + 1)
            if not (items[y0:y1, x0:x1] == res_center).any():
                connected = False
                break
    deco_count = place_decorations(grid, items, spawns, seed, gate_mask=gate_mask)
    lev = build_levels(grid, ms, seed)
    terrain_gid = terrain_to_gids(grid, lev, seed + 77, items, gate_mask, gate_side,
                                  bmap=bmap)

    land = float(np.mean(~np.isin(grid, list(BLOCK_TYPES)))) * 100
    mountain_pct = float(np.mean(np.isin(grid, [TYPE["mountain"], TYPE["cliff"], TYPE["peak"]]))) * 100

    return {
        "grid": grid, "lev": lev, "terrain": terrain_gid, "items": items, "spawns": spawns,
        "units": place_command_centers(spawns, w, h),
        "res_count": res_count, "clusters": n_clusters_placed,
        "cluster_pts": cluster_pts if label_clusters else [],
        "land_pct": land, "connected": bool(connected),
        "land_connected": bool(land_connected), "mountain_pct": mountain_pct,
        "gate": gate_mask, "gate_side": gate_side,
        "enterable": enterable_mtn, "bmap": bmap,
    }


def verify_tmx(path, w, h, players=None):
    root = ET.parse(path).getroot()
    assert root.get("width") == str(w) and root.get("height") == str(h)
    layers = {el.get("name"): el for el in root if el.tag == "layer"}
    assert set(layers) >= {"Ground", "set", "Items", "Units"}
    for name, el in layers.items():
        raw = zlib.decompress(base64.b64decode(el.find("data").text.strip()))
        assert len(raw) == w * h * 4, "%s 数据长度错误" % name

    def values(name):
        raw = zlib.decompress(base64.b64decode(layers[name].find("data").text.strip()))
        return np.frombuffer(raw, dtype="<u4")

    assert (values("Ground") > 0).all(), "Ground 层必须铺满"
    if players:
        n = int((values("Units") > 0).sum())
        assert n == players, "Units 层应有 %d 个指挥中心，实际 %d" % (players, n)
    ts = [el for el in root if el.tag == "tileset"]
    assert ts, "缺少 tileset"
    # 所有用到的 GID 必须落在已声明图集的范围内，否则游戏里会出现空块
    gid_max = 0
    for t in ts:
        gid_max = max(gid_max, int(t.get("firstgid")) + int(t.get("tilecount")) - 1)
    used = values("Ground")
    assert int(used.max()) <= gid_max, "Ground 引用了未声明的 GID：%d > %d" % (
        int(used.max()), gid_max)
    for t in ts:
        assert t.get("name"), "tileset 缺少名称"
        props = {p.get("name") for p in t.findall("./properties/property")}
        assert "embedded_png" in props, "%s 图集未内嵌" % t.get("name")
    objs = [o for o in root.iter("object") if o.get("name") == "map_info"]
    assert objs, "缺少 map_info"
    return True
