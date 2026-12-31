# -*- coding: utf-8 -*-
"""核心生成入口：按职责拆分到同目录各模块，这里统一导出公共接口。"""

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

from .tiles import (
    ASSET_DIR,
    BASE_DIR,
    BLANK_RGB,
    BLOCK_TYPES,
    CORNER_R,
    DECO_TILES,
    FLAT_CORNER,
    FLAT_DIAG,
    FLAT_SIDE,
    MTN_CLIFF_TIDS,
    MTN_FACES,
    MTN_FACE_TINT,
    MTN_TINT,
    RIDGE_CORNER,
    RIDGE_DIRS,
    RIDGE_DRAW,
    RIDGE_E,
    RIDGE_N,
    RIDGE_NE,
    RIDGE_NW,
    RIDGE_R,
    RIDGE_S,
    RIDGE_SE,
    RIDGE_SIDE,
    RIDGE_SW,
    RIDGE_W,
    TERRAIN_DIR,
    TERRAIN_SOURCES,
    TILE,
    TILESETS,
    TILESET_SRC,
    TYPE,
    TYPE_NAMES,
    TilesetBuilder,
    TilesetState,
    VARIANT_POOLS,
    WATER_FAMILIES,
    WallGeometry,
    _CORNER_BITS,
    _EDGE_RIDGE_SRC,
    _EDGE_SRC,
    _RIDGE_STATIC_FAMILIES,
    _RPX,
    _RPY,
    _SHADE_K,
    _TEX_CACHE,
    _b64_png,
    _corner_tile,
    _flush_ridges,
    _k,
    _png,
    _pre,
    _ridge_tile,
    _rounded_dist,
    _rx,
    _ry,
    _shade2_tile,
    _shade_tile,
    _stage_gate_transitions,
    _stage_ground_base,
    _stage_land_transitions,
    _stage_mountain_ridge,
    _stage_snow_water,
    _stage_wall_geometry,
    _tile_is_blank,
    _tile_rgb,
    _top_shade,
    _type_texture,
    _water_tile,
    flat_pick,
    ridge_pick,
    set_wall_attr,
    terrain_to_gids,
    tileset_xml,
)
from .terrain import (
    BIOMES,
    GATE_APRON,
    GATE_DIRS,
    GATE_EDGE_ROOM,
    GATE_HALF,
    GATE_MIN_CELLS,
    MTN_TYPES,
    Perlin,
    VP,
    WATER_TYPES,
    _gate_cells,
    _gate_check,
    _gate_no_leak,
    _land_frac,
    _ocean_only,
    _open_mask,
    _run_len,
    _upsample,
    add_beaches,
    apply_biome,
    build_levels,
    carve_gates,
    fill_tiny_ponds,
    flatten_area,
    generate_terrain,
    large_land_components,
    largest_land_component,
    mountain_structure,
    noise_field,
    prune_tiny_islands,
    quantize_mountains,
    reachable_from,
    smooth_coastline,
    smooth_shapes,
    symmetrize,
    symmetrize_grid,
    wide_mountain_interior,
)
from .spawns import (
    pick_spawns,
)
from .items import (
    DECO_TREE_PER_1K,
    TREE_TID,
    place_command_centers,
    place_decorations,
    place_resources,
)
from .tmx_io import (
    _property_xml,
    _xml_escape,
    encode_layer,
    layer_xml,
    render_preview,
    verify_tmx,
    write_tmx,
)
from .pipeline import (
    GenerationConfig,
    StageLedger,
    TerrainResult,
    _build_items,
    _build_terrain,
    _render_ground,
    generate_one,
)


def __getattr__(name):
    """动态全局（图集/瓦片状态）转发到 tiles 模块，保持原单文件的读写语义。"""
    from . import tiles as _tiles
    if hasattr(_tiles, name):
        return getattr(_tiles, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
