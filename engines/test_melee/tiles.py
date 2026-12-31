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

GID_INFO = {}
TYPE_GIDS = {}

# 每种地形用哪些图块。注意：不同地形可以共用同一个图集的不同图块，
# 例如森林和草地都来自 longgrass.png —— 但森林用的是同一批图块，
# 靠高密度灌木装饰来区分。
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
    # 森林：底色仍是草地；不铺 15~17/29/35 那类整格树丛块——它们是
    # 带不透明底色的方形贴图，混在草地里就是一块块绿方块，真正的树
    # 由 Items 层的可交互树表达。
    "forest": [(0, 965), (1, 15), (2, 15), (5, 2), (6, 2), (7, 1)],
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
    # 三面低地：官方采样量小且不一致，取「本格所在一侧」的对向直边。
    # 图块只能画两半：低地在三边时，把 B（邻格地表）画在本格的对侧，
    # 保住本格那一侧的材质。旧写法直接拿 _open 查表，把 B 画到了本格
    # 所在一侧，单格凸起处整块材质被翻面（雪地凸进草地变成白方块）。
    _open = (~n4) & 15
    _face = {RIDGE_N: RIDGE_S, RIDGE_E: RIDGE_W,
             RIDGE_S: RIDGE_N, RIDGE_W: RIDGE_E}.get(_open, 0)
    return FLAT_SIDE.get(_face)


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
# 崖壁/圆角直接烘焙进内嵌 tileset 的图块，游戏里真实生效。
RIDGE_DRAW = True

_RIDGE_STATIC_FAMILIES = {}    # family -> (png, cols, tid, strength)

# 各崖沿底色：直接取官方图集的纯地表块，纹理与地面完全连续
# strength：山体崖壁要"突出"（0.95），草地/沙地的台地线要收敛（0.42）
_RIDGE_STATIC_FAMILIES.update({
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
        _RIDGE_STATIC_FAMILIES["flat%s%d" % (_pre, _i)] = (_png, 3, _i, 0.0)
        _RIDGE_STATIC_FAMILIES["edge%s%d" % (_pre, _i)] = (_png, 3, _i, 0.92)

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
        _RIDGE_STATIC_FAMILIES["rg%s%d" % (_pre, _i)] = (_png, 3, _i, 0.0)

# 山脚过渡图集补齐石头/山对山两张：山脚下如果是裸岩或另一层山，要用对应
# 的那一张，否则会在石面上糊一圈草色、在山脚下糊一圈沙色。
# 影子尾巴：山脚过渡块之外再铺一圈，只压暗、不改底纹。
# 一格 20px 的过渡块最多画出半格坡，缩到全图尺度就是一条细线；
# 真山脚的影子要跨两格才读得出来。
_RIDGE_STATIC_FAMILIES["sh_g"] = ("longgrass.png", 5, 0, 0.0)
_RIDGE_STATIC_FAMILIES["sh_s"] = ("sand.png", 7, 0, 0.0)
_RIDGE_STATIC_FAMILIES["sh_w"] = ("snow.png", 8, 0, 0.0)
_RIDGE_STATIC_FAMILIES["sh_d"] = ("dirt.png", 5, 0, 0.0)
_RIDGE_STATIC_FAMILIES["flat_stone"] = ("mountain2stone_flat.png", 3, 1, 0.0)
_RIDGE_STATIC_FAMILIES["flat_mtn"] = ("mountain2mountain_flat.png", 3, 1, 0.0)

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
        _RIDGE_STATIC_FAMILIES["mf_%s_%d" % (_k, _i)] = (_png, 3, _i, 0.0)

# 山顶台面相对地面的明度系数。草山必须压一点：草色台面与山下草地完全
# 同色，不压就只剩一圈线、山体整个"消失"。土/沙/雪/石本身与地面有明度
# 差或色相差，保持官方原色。
MTN_FACE_TINT = {"grass": 0.76, "sand": 0.70, "snow": 0.80, "soil": 0.92}

# 崖顶：纯山面 + 内侧压暗。这套是"没有 mtn2mtn_ridge 时的退路"，
# 现在山体外圈走 mtn_cliff 官方九宫格，这里只剩 fallback 作用。
# 【别再拿它替换 mtn_cliff】纯山面 + 画出来的暗边，观感就是一块平贴的
# 棕色补丁，用户直接说"谁让你自己画山了"。
_RIDGE_STATIC_FAMILIES["mtn_top"] = ("mountain.png", 7, 0, 0.0)
# 山体台面：官方 Mountain 图集 t0，原图直铺。官方地图里山体只用这一格。
_RIDGE_STATIC_FAMILIES["raw_mtn"] = ("mountain.png", 7, 0, 0.0)
# 墙格：纯山体底纹（不带线），属性由 mtn_cliff 图集负责。
_RIDGE_STATIC_FAMILIES["mtnwall"] = ("mountain.png", 7, 0, 0.0)
# 山脚外第 2、3 圈草地：只压暗、不画任何图案。
# 一格 20px 的过渡块最多压出 10px 的渐变，缩到全图尺度就只剩一条细边，
# 山看起来还是"贴"在草地上。真实的山脚影子要跨两三格才读得出"高"，
# 所以在过渡块之外再铺两圈递减的暗草地，把影子的尾巴接出去。
_RIDGE_STATIC_FAMILIES["shade1"] = ("longgrass.png", 5, 0, 0.0)
_RIDGE_STATIC_FAMILIES["shade2"] = ("longgrass.png", 5, 0, 0.0)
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


class TilesetState:
    """每代地图独立的图集状态，取代模块级可变全局。

    静态表（_RIDGE_STATIC_FAMILIES / WATER_FAMILIES / MTN_TINT 等）只读共享；
    实例持有该次生成的 wall_attr、官方图集 XML、GID 映射、ridge 注册表与
    动态 family 表。模块级同名变量只是「最近一次生成」的快照，供
    tileset_xml() / render_preview() 与诊断工具读取，生成逻辑不再读写它们。
    """
    def __init__(self, wall_attr="large-cliff"):
        self.wall_attr = wall_attr
        self.base_xml = None
        self.total = 0
        self.tilebase = {}
        self.gid_info = {}
        self.type_gids = {}
        self.type_gid_pool = {}
        self.deco_gids = {}
        self.ridge_base_gid = 0
        self.ridge_gids = {}
        self.ridge_images = {}
        self.ridge_order = []
        self.ridge_xml = ""
        self.families = dict(_RIDGE_STATIC_FAMILIES)

    def ensure_base(self):
        """构建（并缓存）官方图集 XML 与 GID 表。"""
        if self.base_xml is None:
            builder = TilesetBuilder(self)
            self.base_xml = builder.xml()
            self.total = builder.firstgid - 1
            self.tilebase.update(builder.base)
            for tname, (tkey, tids) in TERRAIN_SOURCES.items():
                base = self.tilebase.get(tkey)
                if base is not None:
                    self.type_gid_pool[tname] = [base + t for t in tids]
        return self.base_xml

    def xml(self):
        return self.ensure_base() + ("\n" + self.ridge_xml if self.ridge_xml else "")

    def reset_ridges(self, first_gid):
        self.ridge_base_gid = int(first_gid)
        self.ridge_gids.clear()
        self.ridge_images.clear()
        del self.ridge_order[:]
        self.ridge_xml = ""

    def ridge_gid(self, family, lo_mask, hi_mask, block, low_type=None):
        key = ("r", family, int(lo_mask), int(hi_mask), 1 if block else 0,
               None if low_type is None else int(low_type))
        gid = self.ridge_gids.get(key)
        if gid is None:
            gid = self.ridge_base_gid + len(self.ridge_order)
            self.ridge_gids[key] = gid
            self.ridge_order.append(key)
        return gid

    def flush_ridges(self):
        _flush_ridges(self)

    def publish(self):
        """把本代状态同步到模块级快照，供外部工具与 XML/预览接口读取。"""
        global _ACTIVE_STATE, WALL_ATTR, _TS_BASE_XML, TILESET_TOTAL
        global TILESET_BASE, GID_INFO, TYPE_GIDS, TYPE_GID_POOL, DECO_GIDS
        global _RIDGE_BASE_GID, RIDGE_GIDS, RIDGE_IMAGES, _RIDGE_ORDER, _RIDGE_XML
        _ACTIVE_STATE = self
        WALL_ATTR = self.wall_attr
        _TS_BASE_XML = self.base_xml
        TILESET_TOTAL = self.total
        TILESET_BASE.clear(); TILESET_BASE.update(self.tilebase)
        GID_INFO.clear(); GID_INFO.update(self.gid_info)
        TYPE_GIDS.clear(); TYPE_GIDS.update(self.type_gids)
        TYPE_GID_POOL.clear(); TYPE_GID_POOL.update(self.type_gid_pool)
        DECO_GIDS.clear(); DECO_GIDS.update(self.deco_gids)
        _RIDGE_BASE_GID = self.ridge_base_gid
        RIDGE_GIDS.clear(); RIDGE_GIDS.update(self.ridge_gids)
        RIDGE_IMAGES.clear(); RIDGE_IMAGES.update(self.ridge_images)
        del _RIDGE_ORDER[:]; _RIDGE_ORDER.extend(self.ridge_order)
        _RIDGE_XML = self.ridge_xml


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


def _flush_ridges(state):
    """把用到的崖沿图块拼成一张内嵌 PNG + tileset XML。"""
    if not state.ridge_order:
        state.ridge_xml = ""
        return
    count = len(state.ridge_order)
    # 必须拼成多行网格：单行 550 格 = 11000px 宽，超过手机 GPU 的
    # 最大纹理尺寸（常见 4096/8192），游戏里会直接加载失败。
    grid_cols = 16
    grid_rows = (count + grid_cols - 1) // grid_cols
    atlas = Image.new("RGBA", (TILE * grid_cols, TILE * grid_rows), (0, 0, 0, 0))
    block_ids = []
    for i, key in enumerate(state.ridge_order):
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
                png, cols, tid, strength = state.families[family]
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
        state.ridge_images[state.ridge_base_gid + i] = img
    buf = io.BytesIO()
    atlas.save(buf, "PNG")
    data = buf.getvalue()
    lines = ['<tileset firstgid="%d" name="RW Ridge" tilewidth="20" tileheight="20" '
             'tilecount="%d" columns="%d">' % (state.ridge_base_gid, count, grid_cols),
             ' <properties>',
             '  <property name="embedded_png" value="%s"/>' % _b64_png(data),
             ' </properties>',
             ' <image source="assets/tilesets/bitmaps/rw_ridge.png" width="%d" height="%d"/>'
             % (atlas.width, atlas.height)]
    for tid in block_ids:
        # 山体外墙属性由 wall_attr 决定：默认 large-cliff（仅大型机甲+运输机降落
        # 可过），开启「更难以通行的山体」后为 lava-cliff（全单位不可通行）。
        lines.append(' <tile id="%d"><properties>'
                     '<property name="%s" value=""/>'
                     '</properties></tile>' % (tid, state.wall_attr))
    lines.append('</tileset>')
    state.ridge_xml = "\n".join(lines)


class TilesetBuilder:
    def __init__(self, state):
        self.state = state
        self.firstgid = 1
        self.base = {}
        self.xml_parts = []
        for key, name, png, cols, rows, variants, props in TILESETS:
            # 官方图集默认声明 large-cliff；按当前外墙属性开关动态替换
            props = [state.wall_attr if pr == "large-cliff" else pr for pr in props]
            path = TERRAIN_DIR / png
            if not path.exists():
                raise FileNotFoundError("缺少官方图集: %s" % path)
            data = path.read_bytes()
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
            count = cols * rows
            self.base[key] = self.firstgid
            for tid in range(count):
                state.gid_info[self.firstgid + tid] = (png, cols, tid)
            state.type_gids[key] = [self.firstgid + tid for tid in variants]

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

    def _append_misc(self):
        path = BASE_DIR / "misc.png"
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
        count, cols = 18, 3
        self.base["misc"] = self.firstgid
        for tid in range(count):
            self.state.gid_info[self.firstgid + tid] = ("misc.png", cols, tid)
        gid = self.firstgid + 4
        self.state.type_gids["res_pool"] = [gid]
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
            self.state.gid_info[self.firstgid + tid] = ("decoration.png", cols, tid)
        for key, tids in DECO_TILES.items():
            self.state.deco_gids[key] = [self.firstgid + tid for tid in tids]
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


_ACTIVE_STATE = None    # 最近一次生成的 TilesetState（模块级快照的拥有者）
_TS_BASE_XML = None
TILESET_TOTAL = 0       # 官方图集占用的图块总数；崖沿图块从它之后开始编号


def set_wall_attr(attr):
    """兼容旧接口：切换山体外墙属性（generate_one 每次新建独立状态）。"""
    state = _ACTIVE_STATE
    if state is None or state.wall_attr != attr:
        state = TilesetState(attr)
        state.publish()


def tileset_xml():
    """返回当前状态的图集 XML：官方图集 + 本图实际用到的崖沿图块。"""
    state = _ACTIVE_STATE
    if state is None:
        state = TilesetState()
        state.publish()
    return state.xml()
@dataclass(frozen=True)
class WallGeometry:
    """山墙几何：一次算出、供山脚/陆地/雪岸/门过渡子阶段只读复用。"""
    etype: np.ndarray
    mtn_all: np.ndarray
    gate: np.ndarray
    wall: np.ndarray
    lo_wall: np.ndarray
    wall_attr: np.ndarray
    pre_map: np.ndarray
    pn: tuple
    water_ids: tuple
    mtn_ids: tuple
    h: int
    w: int


def terrain_to_gids(grid, lev, seed, items=None, gate_mask=None, side_dir=None,
                    bmap=None, state=None):
    """把地形网格转成 GID 网格：底色 → 山墙几何 → 四类过渡，逐阶段渲染。

    bmap：整张图的 biome 分区（0 草 / 1 沙 / 2 雪 / 3 泥 / 4 石 / 5 土）。
    山体材质按它选：草山用 mtn2longgrass_ridge、沙山用 mountain2sand_ridge、
    雪山用 mountain2snow_ridge……每张图集的 t4 台面色与对应地形底纹逐像素
    一致，所以"山顶换成草地"之后，山和地面是同一种材质，只有崖壁线分得开。
    """
    if state is None:
        state = _ACTIVE_STATE if _ACTIVE_STATE is not None else TilesetState()
    state.ensure_base()
    h, w = grid.shape
    out = np.zeros((h, w), dtype=np.uint32)
    # ridge 图块号必须在第一次用 state.ridge_gid 之前定好基数并清空旧表，
    # 否则先注册的图块会指向上一代的编号、地图上山体整片变成空洞。
    state.reset_ridges(state.total + 1)
    etype = grid.copy()
    etype[np.isin(grid, [TYPE["mountain"], TYPE["cliff"]]) & (lev >= 4)] = TYPE["peak"]
    water_ids = (TYPE["deep"], TYPE["water"], TYPE["shallow"])
    mtn_ids = (TYPE["mountain"], TYPE["cliff"], TYPE["peak"])

    _stage_ground_base(state, etype, seed, out)
    geom = _stage_wall_geometry(etype, gate_mask, side_dir, h, w, water_ids, mtn_ids)
    _stage_mountain_ridge(state, geom, out)
    _stage_land_transitions(state, geom, out)
    _stage_snow_water(state, geom, out)
    _stage_gate_transitions(state, geom, out)
    state.flush_ridges()
    return out


def _stage_ground_base(state, etype, seed, out):
    """底色：按坐标哈希从官方变体池铺图块，山体铺统一台面。"""
    h, w = etype.shape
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
        out[mask] = np.uint32(state.ridge_gid("raw_mtn", 0, 0, block))

    for tname, tidx in TYPE.items():
        mask = etype == tidx
        if not mask.any():
            continue
        tkey = TERRAIN_SOURCES.get(tname, ("grass", []))[0]
        base = int(state.tilebase.get(tkey, 1))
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


def _stage_wall_geometry(etype, gate_mask, side_dir, h, w, water_ids, mtn_ids):
    """山墙几何：墙 / 内壁 / 门 / 低地材质分区，只读计算不写 GID。"""
    # ---- 山的三层结构：墙 / 山体内部 / 门 ----
    # 铁律：崖壁图块只表示「不可通行」。山体内部是能开进去、能放矿的高地，
    # 必须铺普通山体土块（mountain.png 的纯碎石底纹）。之前把内部也铺成
    # 崖壁块，整座山看起来全是墙、实际却能开进去，视觉和通行完全对不上。
    mtn_all = np.isin(etype, mtn_ids)
    gate = gate_mask if gate_mask is not None else np.zeros((h, w), dtype=bool)
    # 门可以落在山外一格（门槛），所以这里【不能】再和 mtn_all 取交集，
    # 否则门槛会被裁掉、门口又缩回墙里——这正是旧版"只剩两格"的直接原因。
    gate = gate & ~np.isin(etype, water_ids)  # 只读入参：不改动调用方的 gate_mask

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

    # ---- 低地材质分区：山脚过渡块按这一侧低地地形选套图 ----
    _PN = ("", "s", "w", "d", "h")
    _type_pre = {TYPE["sand"]: 1, TYPE["snow"]: 2, TYPE["dirt"]: 3}
    # 水边用官方 Mountain ShallowWater - Flat（h），不再退化成沙版——
    # 官方的山水交界是水滴咬进岩壁，套沙版会在山脚糊一圈沙色。
    for _wt in water_ids:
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
    return WallGeometry(etype=etype, mtn_all=mtn_all, gate=gate, wall=wall,
                        lo_wall=lo_wall, wall_attr=wall_attr, pre_map=_pre_map,
                        pn=_PN, water_ids=water_ids, mtn_ids=mtn_ids, h=h, w=w)


def _stage_mountain_ridge(state, geom, out):
    """山体外圈与山脚过渡：官方原图 + A2B ridge/flat 单侧铺。"""
    etype, mtn_all, gate = geom.etype, geom.mtn_all, geom.gate
    wall, lo_wall, wall_attr = geom.wall, geom.lo_wall, geom.wall_attr
    _pre_map, _PN, h, w = geom.pre_map, geom.pn, geom.h, geom.w

    # ---- 山体最外一圈：官方原图 mountain t0 + large-cliff 属性 ----
    if wall.any():
        _wy, _wx = np.nonzero(wall)
        _has_block = wall_attr[_wy, _wx]
        for _flag in (True, False):
            _sel = _has_block == _flag
            if _sel.any():
                out[_wy[_sel], _wx[_sel]] = np.uint32(state.ridge_gid("raw_mtn", 0, 0, _flag))

    # ---- 山脚过渡：铺在山体最外一圈 ----
    # flat 铺在【山体格】上，把靠低地那半格画成草，让绿色咬进山体半格；
    # 用哪套 flat 看【这一侧低地地形】，不看全图 biome——按 biome 会让
    # 挨沙滩的山脚套草版，夹出一条绿边。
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
                if _fam not in state.families:
                    _fam = "flat%s%d" % (_pre, int(_t))
            else:
                _fam = "flat%s%d" % (_pre, int(_t))
            out[_y, _x] = state.ridge_gid(_fam, 0, 0, bool(wall_attr[_y, _x]))


def _stage_land_transitions(state, geom, out):
    """陆地地形之间的过渡：官方 A2B_flat 全套（含岸线）。"""
    etype, mtn_all, gate = geom.etype, geom.mtn_all, geom.gate
    h, w, water_ids = geom.h, geom.w, geom.water_ids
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
        ("snow", "longgrass"), ("snow", "dirt"),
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
    for _wt in water_ids:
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
            state.families["lt_%s_%s_%d" % (_k[0], _k[1], _i)] = (_LF[_k], 3, _i, 0.0)
    # 山脚过渡已经铺在山体最外一圈（wall）上，低地格不再有 ring 需要避开
    _lt_ok = ~mtn_all & ~gate & ~np.isin(etype, water_ids)
    for _y, _x in zip(*np.nonzero(_lt_ok)):
        _a = _LC.get(int(etype[_y, _x]))
        if _a is None:
            continue
        # 先看四正邻、再看四斜邻：正交边界比斜角更硬，避免斜邻反客为主。
        # 同一侧邻多种低地时，等级越低越优先（水 > 沙 > 泥 > 草 > 雪），
        # 让水岸沙带、雪岸连成一条干净的过渡，不被杂色圆角切碎。
        _prio = {"shallowwater": 0, "sand": 1, "dirt": 2,
                 "longgrass": 3, "snow": 4}
        _b = None
        for _offs in (((0, -1), (1, 0), (0, 1), (-1, 0)),
                      ((1, 1), (-1, 1), (1, -1), (-1, -1))):
            _cnt = {}
            for _dx, _dy in _offs:
                _ny, _nx = _y + _dy, _x + _dx
                if not (0 <= _ny < h and 0 <= _nx < w):
                    continue
                _c = _LC.get(int(etype[_ny, _nx]))
                if _c is None or _c == _a or (_a, _c) not in _LF:
                    continue
                _cnt[_c] = _cnt.get(_c, 0) + 1
            if _cnt:
                _b = max(_cnt, key=lambda k: (_cnt[k], -_prio.get(k, 9)))
                break
        if _b is None:
            continue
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
        out[_y, _x] = state.ridge_gid("lt_%s_%s_%d" % (_a, _b, _t), 0, 0, False)


def _stage_snow_water(state, geom, out):
    """雪岸：从【水面】这一侧铺官方 shallowwater2snow_flat。"""
    etype, water_ids = geom.etype, geom.water_ids
    # ---- 雪岸：从【水面】这一侧铺 ----
    # 官方素材里没有 snow2shallowwater_flat，只有反方向的
    # shallowwater2snow_flat（水面那格结一层薄雪壳，t3 的雪在东侧 7%、
    # t12~t20 凹角 27%）。所以雪和水的交界只能反过来从水面格铺，
    # 铺在雪格上无图可用——这就是雪地地图海岸线一排 20px 直角台阶的原因。
    for _i in range(21):
        state.families["wsnow_%d" % _i] = ("shallowwater2snow_flat.png", 3, _i, 0.0)
    _water_cells = np.isin(etype, water_ids)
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
            for _bit, _dx, _dy in ((RIDGE_NE, 1, -1), (RIDGE_SE, 1, 1),
                                   (RIDGE_SW, -1, 1), (RIDGE_NW, -1, -1)):
                if _ps[1 + _dy + _y, 1 + _dx + _x]:
                    _nd |= _bit
            if not (_n4 or _nd):
                continue
            _t = flat_pick(_n4, _nd)
            if _t is None:
                continue
            out[_y, _x] = state.ridge_gid("wsnow_%d" % _t, 0, 0, False)


def _stage_gate_transitions(state, geom, out):
    """门洞过渡：贴外界那一端铺官方 Mountain↔外界 flat 过渡块。"""
    mtn_all, gate = geom.mtn_all, geom.gate
    _pre_map, _PN = geom.pre_map, geom.pn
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
            out[y, x] = state.ridge_gid("flat%s%d" % (_pre, _t), 0, 0, False)
        else:
            out[y, x] = state.ridge_gid("gate", 0, 0, False)
