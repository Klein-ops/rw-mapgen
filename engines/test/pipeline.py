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

from .tiles import BLOCK_TYPES, TYPE, TilesetState, terrain_to_gids

from .terrain import add_beaches, apply_biome, build_levels, carve_gates, fill_tiny_ponds, flatten_area, generate_terrain, large_land_components, largest_land_component, prune_tiny_islands, quantize_mountains, reachable_from, smooth_coastline, smooth_shapes, symmetrize_grid, wide_mountain_interior

from .spawns import pick_spawns

from .items import place_command_centers, place_decorations, place_resources


# ---------------------------------------------------------------------------
# 阶段管道与数据契约
#
# 稳定性四原则（针对「加新功能却影响旧功能」这类耦合）：
#   1. 地形阶段产出 TerrainResult 后冻结（数组只读），后续阶段若试图改地形
#      会立刻报错，而不是静默改变装饰物/资源的抽样分布；
#   2. 阶段函数只读入参、写时复制，返回新数组，不共享可变全局状态；
#   3. Items 层由资源层与装饰层各自独立产出，管道末尾按固定优先级合并；
#      新增 Items 阶段不会改变装饰物的候选集与随机抽样；
#   4. StageLedger 在 MAPGEN_AUDIT=1 时打印每阶段指纹，便于回归定位。
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GenerationConfig:
    """单张地图的全部输入参数，阶段之间只读传递。"""
    seed: int
    w: int
    h: int
    players: int
    symmetry: str
    land_ratio: float
    relief: float
    resource_density: float
    biome: str
    cluster_count: int
    label_clusters: bool
    hard_walls: bool


@dataclass(frozen=True)
class TerrainResult:
    """地形定型快照：地形阶段的唯一产出，freeze 后全程只读。"""
    grid: np.ndarray
    ms: np.ndarray
    spawns: list
    gate: np.ndarray
    enterable: np.ndarray
    gate_side: np.ndarray
    bmap: np.ndarray
    land_connected: bool

    def freeze(self):
        for arr in (self.grid, self.ms, self.gate, self.enterable,
                    self.gate_side, self.bmap):
            arr.flags.writeable = False
        return self


class StageLedger:
    """阶段账本：默认关闭（零开销），MAPGEN_AUDIT=1 时输出各阶段数据指纹。"""
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.records = []

    @staticmethod
    def _digest(obj):
        if isinstance(obj, np.ndarray):
            return hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest()[:12]
        return None

    def checkpoint(self, name, **fields):
        if not self.enabled:
            return
        digests = {}
        for k, v in fields.items():
            d = self._digest(v)
            if d is not None:
                digests[k] = d
        self.records.append((name, digests))
        print("[stage] %-22s %s" % (
            name, " ".join("%s=%s" % kv for kv in digests.items())))


def _build_terrain(cfg, ledger):
    """地形阶段管道：生成、整形、出生点、山门、换肤，产出并冻结 TerrainResult。"""
    seed, w, h, players = cfg.seed, cfg.w, cfg.h, cfg.players
    symmetry, land_ratio, relief = cfg.symmetry, cfg.land_ratio, cfg.relief
    grid, elev, ms = generate_terrain(w, h, seed, land_ratio, relief, symmetry)
    ledger.checkpoint("地形初稿", grid=grid)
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
    # 清掉海面 1~4 格的碎岛：填沙后会变成散落的粉色方块。
    grid = prune_tiny_islands(grid, min_cells=15)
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
            grid = flatten_area(grid, fx, fy, base_r, seed=seed + i * 7919)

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
            grid = flatten_area(grid, fx, fy, base_r, seed=seed + i * 7919)
    grid = symmetrize_grid(grid, symmetry)
    ledger.checkpoint("基地平整+对称", grid=grid)

    # 统计用：所有出生点是否落在同一块陆地上（隔海不算，海军图正常为 False）。
    land_connected = all(p in reachable_from(grid, base) for p in spawns)

    # 地形到这里彻底定型（对称化 / 磨圆 / 沙滩 / 平整都做完了），
    # 山体保持完整，现在才开山门：掩码和最终网格逐格一致，不会再被墙吞掉一半。
    gate_mask, enterable_mtn, gate_side = carve_gates(grid, seed)
    ledger.checkpoint("山门", gate=gate_mask)

    # 所有整形结束（基地平整、山门开凿）之后再统一换肤，基地周围、
    # 门槛等处的草地也会跟着主题走，不会留下绿色圆盘。
    grid, bmap = apply_biome(grid, cfg.biome, seed, symmetry)
    ledger.checkpoint("换肤", grid=grid, bmap=bmap)

    return TerrainResult(grid=grid, ms=ms, spawns=spawns, gate=gate_mask,
                         enterable=enterable_mtn, gate_side=gate_side,
                         bmap=bmap, land_connected=bool(land_connected)).freeze()


def _build_items(cfg, terrain, state, ledger):
    """Items 阶段管道：资源层与装饰层各自独立产出，最后按固定优先级合并。"""
    res_items, res_count, n_clusters_placed, cluster_pts = place_resources(
        terrain.grid, terrain.spawns, cfg.seed,
        enterable=terrain.enterable, no_pool=terrain.gate,
        density=cfg.resource_density, cluster_count=cfg.cluster_count, state=state)
    ledger.checkpoint("资源矿池", items=res_items)
    # 有海军，隔海不算断开。connected 只要求每个出生岛能自给自足：
    # 附近有资源池（place_resources 会为每个基地放 2~3 个），且岛本身
    # 够大（出生点已在 spawn_allowed 里筛过）。
    res_base = state.tilebase.get("misc")
    if res_base is None:
        connected = True
    else:
        res_center = res_base + 4
        rr = max(10, int(min(cfg.w, cfg.h) * 0.17))
        connected = True
        for sx, sy in terrain.spawns:
            y0, y1 = max(0, sy - rr), min(cfg.h, sy + rr + 1)
            x0, x1 = max(0, sx - rr), min(cfg.w, sx + rr + 1)
            if not (res_items[y0:y1, x0:x1] == res_center).any():
                connected = False
                break

    # 装饰物只读地形快照与资源层，产出独立装饰层；与资源层互不写对方数组。
    deco = place_decorations(terrain.grid, res_items, terrain.spawns, cfg.seed,
                             gate_mask=terrain.gate, state=state)
    ledger.checkpoint("装饰物", deco=deco)
    items = res_items.copy()
    _deco = deco > 0
    items[_deco] = deco[_deco]
    return items, res_count, n_clusters_placed, cluster_pts, connected


def _render_ground(cfg, terrain, items, state, ledger):
    """渲染阶段管道：台地等级 + Ground 层 GID（只读 TerrainResult 与 Items）。"""
    lev = build_levels(terrain.grid, terrain.ms, cfg.seed)
    terrain_gid = terrain_to_gids(terrain.grid, lev, cfg.seed + 77, items,
                                  terrain.gate, terrain.gate_side,
                                  bmap=terrain.bmap, state=state)
    ledger.checkpoint("Ground 贴图", terrain=terrain_gid)
    return lev, terrain_gid


def generate_one(seed, w, h, players, symmetry="rotational", land_ratio=0.55, relief=1.0,
                 resource_density=1.0, biome="mixed", cluster_count=2,
                 label_clusters=False, hard_walls=False):
    """单张地图生成入口：地形 → Items → 渲染三个隔离管道，阶段间只读传递。"""
    cfg = GenerationConfig(seed, w, h, players, symmetry, land_ratio, relief,
                           resource_density, biome, cluster_count,
                           label_clusters, hard_walls)
    ledger = StageLedger(enabled=(os.environ.get("MAPGEN_AUDIT") == "1"))
    # 每代地图独立一份图集状态；外墙属性决定图集 XML 里的 large/lava-cliff。
    state = TilesetState("lava-cliff" if cfg.hard_walls else "large-cliff")
    state.ensure_base()  # 确保 gid_info / type_gids / tilebase 已就绪

    terrain = _build_terrain(cfg, ledger)
    items, res_count, n_clusters_placed, cluster_pts, connected = _build_items(
        cfg, terrain, state, ledger)
    lev, terrain_gid = _render_ground(cfg, terrain, items, state, ledger)
    state.publish()  # 同步快照供 tileset_xml() / render_preview() 读取

    land = float(np.mean(~np.isin(terrain.grid, list(BLOCK_TYPES)))) * 100
    mountain_pct = float(np.mean(np.isin(
        terrain.grid, [TYPE["mountain"], TYPE["cliff"], TYPE["peak"]]))) * 100

    return {
        "grid": terrain.grid.copy(), "lev": lev, "terrain": terrain_gid,
        "items": items, "spawns": terrain.spawns,
        "units": place_command_centers(terrain.spawns, cfg.w, cfg.h, state=state),
        "res_count": res_count, "clusters": n_clusters_placed,
        "cluster_pts": cluster_pts if cfg.label_clusters else [],
        "land_pct": land, "connected": bool(connected),
        "land_connected": terrain.land_connected, "mountain_pct": mountain_pct,
        "gate": terrain.gate.copy(), "gate_side": terrain.gate_side.copy(),
        "enterable": terrain.enterable.copy(), "bmap": terrain.bmap.copy(),
    }
