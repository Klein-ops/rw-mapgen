# -*- coding: utf-8 -*-
"""引擎适配器：把归一化参数交给本目录的 rw_mapgen 生成地图。

每个引擎目录都有一份同结构 engine.py。后端只认这个接口：
    generate(job) -> 元数据 dict
job 是一个 tuple/dict，携带归一化参数与输出路径。算法全在本目录 rw_mapgen.py 里。
"""
from pathlib import Path

# 由注册中心注入本引擎专属的 rw_mapgen 模块（不靠 sys.path / import 缓存，
# 否则同进程加载多个引擎时会互相串用同一份生成代码）。
mg = None


def resolve_size(size_name, width, height):
    """把引擎声明的尺寸名解析成 (w, h)。各引擎可自定义尺寸体系。"""
    sizes = {
        "small": (96, 96), "medium": (144, 144), "large": (200, 200),
        "huge": (280, 280), "epic": (400, 400),
    }
    if size_name == "custom":
        return (max(48, min(500, int(width) or 300)),
                max(48, min(500, int(height) or 300)))
    return sizes.get(size_name, sizes["large"])


def generate(job):
    """生成单张地图并落盘，返回元数据。

    job 字段：
        seed_num, w, h, players, symmetry, land, relief, resources,
        biome, cluster_count, out_dir, name, want_preview
    """
    # 前 13 项为通用字段；第 14 项起为本引擎 manifest 声明的 generator_arg。
    (seed_num, w, h, players, symmetry, land, relief, resources,
     biome, cluster_count, out_dir, name, want_preview, *extra) = job
    label_clusters = bool(extra[0]) if len(extra) > 0 else False
    hard_walls = bool(extra[1]) if len(extra) > 1 else False
    strategy_walls = int(extra[2] or 0) if len(extra) > 2 else 0

    result = mg.generate_one(
        seed_num, w, h, players, symmetry, land, relief,
        resource_density=resources, biome=biome, cluster_count=cluster_count,
        label_clusters=label_clusters, hard_walls=hard_walls,
        strategy_walls=strategy_walls)

    tmx_path = Path(out_dir) / (name + ".tmx")
    intro = "Seed:%d | %dx%d | %dP | 陆地 %.0f%%" % (
        seed_num, w, h, players, result["land_pct"])
    mg.write_tmx(str(tmx_path), w, h, seed_num, players,
                 result["terrain"], result["items"], result["spawns"],
                 intro, mg.tileset_xml(), units=result["units"],
                 cluster_pts=result.get("cluster_pts", []))
    mg.verify_tmx(str(tmx_path), w, h, players)

    if want_preview:
        mg.render_preview(
            str(Path(out_dir) / (name + "_map.png")),
            result["terrain"], result["items"], result["spawns"],
            max_side=640, grid=result["grid"], lev=result["lev"], cap_px=160)

    return {
        "seed": seed_num, "name": name, "tmx": name + ".tmx",
        "png": (name + "_map.png") if want_preview else None,
        "land": round(result["land_pct"], 1),
        "mountain": round(result["mountain_pct"], 1),
        "resources": result["res_count"],
        "connected": bool(result["connected"]),
        "spawns": result["spawns"],
    }
