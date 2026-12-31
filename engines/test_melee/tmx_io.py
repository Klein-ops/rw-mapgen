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

from .tiles import BASE_DIR, TERRAIN_DIR, TILE


def encode_layer(grid):
    flat = np.asarray(grid, dtype="<u4").tobytes()
    return base64.b64encode(zlib.compress(flat, 9)).decode("ascii")


def layer_xml(name, lid, grid, w, h):
    return ('<layer id="%d" name="%s" width="%d" height="%d">\n'
            ' <data encoding="base64" compression="zlib">\n%s\n</data>\n</layer>'
            % (lid, name, w, h, encode_layer(grid)))


def _xml_escape(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _property_xml(name, value):
    """按 Tiled 属性类型输出 <property>；bool/int/float 保留类型便于分析。"""
    if isinstance(value, bool):
        ptype, val = "bool", "true" if value else "false"
    elif isinstance(value, int):
        ptype, val = "int", str(value)
    elif isinstance(value, float):
        ptype, val = "float", repr(value)
    else:
        ptype, val = "string", str(value)
    return '   <property name="%s" type="%s" value="%s"/>' % (
        _xml_escape(name), ptype, _xml_escape(val))


def write_tmx(path, w, h, seed, players, terrain_gid, items, spawns, intro, ts_xml,
              units=None, cluster_pts=None, meta=None):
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
           'infinite="0" nextlayerid="6" nextobjectid="%d">' % (w, h, next_object_id)]
    # 地图元数据写在 <map><properties>：不影响图层/GID，且随单张 .tmx 一起流传，
    # 便于统计分析与反向还原生成参数。meta=None 时输出与旧版逐字节一致。
    if meta:
        xml.append(' <properties>')
        for pname, pval in meta:
            xml.append(_property_xml(pname, pval))
        xml.append(' </properties>')
    xml.append(ts_xml)
    xml.extend(layers)
    xml.append('<objectgroup id="5" name="Triggers">')
    xml.append(' <object id="1" name="map_info" x="0" y="0" width="20" height="20">')
    xml.append('  <properties>')
    xml.append('   <property name="type" value="skirmish"/>')
    xml.append('   <property name="introText" value="%s"/>' % _xml_escape(intro))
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


def render_preview(path, gid_grid, items, spawns, max_side=1200, grid=None, lev=None,
                   cap_px=160):
    """按 GID 逐块拼贴渲染封面，与游戏加载 .tmx 的渲染一致。"""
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
        if int(gid) in _tiles.RIDGE_IMAGES:
            tile = _tiles.RIDGE_IMAGES[int(gid)].copy()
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
        png, cols, tid = _tiles.GID_INFO.get(int(gid), ("longgrass.png", 5, 0))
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
    for g in _tiles.TYPE_GIDS.get("res_pool", []):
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
