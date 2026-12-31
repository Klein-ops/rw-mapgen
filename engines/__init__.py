# -*- coding: utf-8 -*-
"""地图生成引擎注册中心。

一个「引擎」= 一个自包含目录：
    engines/<目录名>/
        manifest.json   参数声明 + 元信息（网页据此渲染表单、后端据此校验）
        rw_mapgen.py    生成核心入口（测试版为职责模块包，归档版为单文件快照）
        engine.py       适配器：把归一化参数交给本引擎的 rw_mapgen 生成地图

设计目标：
  - 归档版（channel=stable）的**生成结果**永不变 —— 代码物理隔离在自己目录里，
    校验/配置层可以重构，但必须逐字节复现旧引擎输出（tools/engines_baseline.py 护栏）。
  - 每个引擎类型可有自己的测试版（channel=testing + 对应 type），新功能先落对应类型的测试版。
  - 发布新版本 = 复制测试版目录成新目录、改 manifest 元信息，绝不改旧版。
  - 新增引擎无需改本文件：自动扫描 engines/ 下所有含 manifest.json 的子目录。
  - manifest 结构由 manifest.schema.json（jsonschema）校验，参数归一化与跨字段
    约束由 validation.py（pydantic v2 动态模型）按声明执行。
"""
import json
import importlib.util
import sys
from pathlib import Path

from . import validation

ENGINES_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = ENGINES_DIR / "default_engine.json"
TYPES_CONFIG = ENGINES_DIR / "engine_types.json"
SITE_CONFIG = ENGINES_DIR.parent / "site_config.json"

# engine_id -> 引擎描述（懒加载，第一次用到时才读 manifest / 加载适配器）
_REGISTRY = None


def _read_manifest(path):
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    try:
        validation.check_manifest(m)
    except ValueError as exc:
        raise ValueError("%s: %s" % (path, exc)) from exc
    return m


def engine_types():
    """读取引擎类型配置（engine_types.json），按 order 排序返回。"""
    with open(TYPES_CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    validation.validate_engine_types(cfg)
    types = list(cfg["types"])
    types.sort(key=lambda t: (t.get("order", 999), t["id"]))
    return types


def list_engine_types():
    """给前端的引擎类型列表（id + 显示名 + 测试版目录）。"""
    return [{"id": t["id"], "name": t["name"], "test_dir": t.get("test_dir", "")}
            for t in engine_types()]


def test_engine_of(type_id):
    """取某类型的测试版引擎描述；按 manifest 的 type + channel 判定，不按目录名硬编码。"""
    for info in _load_registry().values():
        m = info["manifest"]
        if m["channel"] == "testing" and m.get("type") == type_id:
            return info
    return None


def _load_registry():
    """扫描 engines/ 目录，构建 {id: info}。目录名即模块包名。"""
    global _REGISTRY
    if _REGISTRY is not None:
        return _REGISTRY
    types = {t["id"]: t for t in engine_types()}
    reg = {}
    for d in sorted(ENGINES_DIR.iterdir()):
        mf = d / "manifest.json"
        if not d.is_dir() or not mf.exists():
            continue
        manifest = _read_manifest(mf)
        eid = manifest["id"]
        if eid in reg:
            raise ValueError("引擎 id 重复: %s" % eid)
        tid = manifest.get("type")
        if tid not in types:
            raise ValueError("引擎 %s 的 type 未在 engine_types.json 声明: %r" % (eid, tid))
        type_name = types[tid]["name"]
        version = manifest["version"]
        reg[eid] = {
            "id": eid,
            "dir": d,
            "manifest": manifest,
            "type_name": type_name,
            # 界面展示的完整名字：引擎类型名 + 版本号
            "display_name": "%s %s" % (type_name, version),
            "_adapter": None,
        }
    _REGISTRY = reg
    return reg


def list_engines():
    """返回给前端的引擎列表（按类型、类型内 stable 在前 testing 在后排序）。"""
    reg = _load_registry()
    type_order = {t["id"]: t.get("order", 999) for t in engine_types()}
    order = {"stable": 0, "testing": 1}
    items = []
    for info in reg.values():
        m = info["manifest"]
        items.append({
            "id": m["id"],
            "name": info["display_name"],
            "type": m["type"],
            "type_name": info["type_name"],
            "version": m["version"],
            "short": m.get("short", m["id"]),
            "channel": m["channel"],
            "description": m.get("description", ""),
            "params": m["params"],
            "constraints": m.get("constraints", []),
        })
    items.sort(key=lambda e: (type_order.get(e["type"], 999),
                              order.get(e["channel"], 9), e["id"]))
    return items


def get_engine(engine_id):
    """取引擎描述；未知 id 返回 None。"""
    return _load_registry().get(engine_id)


def default_engine_selection():
    """返回默认引擎的 (type, version, id)，全部由 default_engine.json 决定。

    配置支持 default_type + default_version（按类型与版本选择），兼容旧的
    default_engine（按 id 选择）；配置缺失/失效时回退到该类型或全局第一个 stable。
    """
    items = list_engines()
    try:
        with open(DEFAULT_CONFIG, encoding="utf-8") as f:
            cfg = json.load(f)
        validation.validate_default_engine(cfg)
    except (OSError, ValueError, TypeError):
        cfg = {}
    dtype = str(cfg.get("default_type", "")).strip()
    dver = str(cfg.get("default_version", "")).strip()
    did = str(cfg.get("default_engine", "")).strip()

    if dtype and dver:
        hits = [e for e in items if e["type"] == dtype and e["version"] == dver]
        hits.sort(key=lambda e: 0 if e["channel"] == "stable" else 1)
        if hits:
            e = hits[0]
            return e["type"], e["version"], e["id"]

    if did:
        for e in items:
            if e["id"] == did:
                return e["type"], e["version"], e["id"]

    for e in items:
        if (not dtype or e["type"] == dtype) and e["channel"] == "stable":
            return e["type"], e["version"], e["id"]
    if items:
        e = items[0]
        return e["type"], e["version"], e["id"]
    return None, None, None


def default_engine_id():
    """默认引擎 id；改默认类型/版本只需编辑 default_engine.json（无需改代码）。"""
    return default_engine_selection()[2]


def site_config():
    """读取站点界面配置（site_config.json）：文案、历史上限档位、文件保留时长。

    前端两个页面共用这一份，改文案/档位只改 JSON，不动前端代码。
    配置缺失或损坏时返回空字典，前端按内建兜底值渲染，不影响生成。
    """
    try:
        with open(SITE_CONFIG, encoding="utf-8") as f:
            cfg = json.load(f)
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def site_config_for(engine_id):
    """按引擎合并站点配置：全局为底，engines.<id> 逐项覆盖 text/history/ttl。

    未给某引擎写覆盖时等价于全局配置。这样每个引擎可以有自己的文案、
    历史上限档位、文件保留时长，而不用改前端代码。
    """
    cfg = site_config()
    overrides = cfg.get("engines")
    patch = overrides.get(engine_id) if isinstance(overrides, dict) else None
    if not isinstance(patch, dict):
        return cfg
    out = dict(cfg)
    for section in ("text", "history", "ttl"):
        sub = patch.get(section)
        if isinstance(sub, dict):
            base = out.get(section)
            merged = dict(base) if isinstance(base, dict) else {}
            merged.update(sub)
            out[section] = merged
    return out


def ttl_minutes_for(engine_id):
    """取指定引擎生效的文件保留分钟数（引擎级 ttl.minutes 优先于全局）。"""
    ttl = site_config_for(engine_id).get("ttl")
    try:
        return max(1, int((ttl or {}).get("minutes", 10)))
    except (TypeError, ValueError):
        return 10


def _safe_modname(engine_id):
    return engine_id.replace(".", "_").replace("-", "_")


def load_adapter(engine_id):
    """加载并返回该引擎的 engine.py 模块（进程内缓存）。

    隔离关键：每个引擎的 rw_mapgen.py 用「带 engine_id 的唯一模块名」独立加载，
    再显式注入适配器（adapter.mg）。绝不依赖 sys.path + import 缓存 —— 否则
    同进程加载多个引擎时，后加载的会拿到 sys.modules['rw_mapgen'] 里先加载的
    那份代码，测试版改动就永远不生效。
    """
    info = get_engine(engine_id)
    if info is None:
        raise ValueError("未知引擎: %s" % engine_id)
    if info["_adapter"] is not None:
        return info["_adapter"]

    d = info["dir"]
    tag = _safe_modname(engine_id)

    # 1) 独立加载本引擎的生成核心
    #    包式（有 __init__.py）：核心按职责拆成多个模块，仅各引擎自己的包命名空间；
    #    单文件（旧归档版）：保持原加载方式，逐字节不变。
    mg_name = "_rwmapgen_%s" % tag
    init_py = d / "__init__.py"
    if init_py.exists():
        pkg_spec = importlib.util.spec_from_file_location(
            mg_name, init_py, submodule_search_locations=[str(d)])
        if pkg_spec is None or pkg_spec.loader is None:
            raise ImportError("无法加载生成核心包: %s" % d)
        pkg = importlib.util.module_from_spec(pkg_spec)
        sys.modules[mg_name] = pkg
        pkg_spec.loader.exec_module(pkg)
        mg_module = getattr(pkg, "rw_mapgen")
    else:
        mg_spec = importlib.util.spec_from_file_location(mg_name, d / "rw_mapgen.py")
        if mg_spec is None or mg_spec.loader is None:
            raise ImportError("无法加载生成模块: %s" % (d / "rw_mapgen.py"))
        mg_module = importlib.util.module_from_spec(mg_spec)
        sys.modules[mg_name] = mg_module
        mg_spec.loader.exec_module(mg_module)

    # 2) 加载适配器 engine.py，并注入专属 rw_mapgen
    ad_name = "_rwengine_%s" % tag
    ad_spec = importlib.util.spec_from_file_location(ad_name, d / "engine.py")
    if ad_spec is None or ad_spec.loader is None:
        raise ImportError("无法加载引擎适配器: %s" % (d / "engine.py"))
    adapter = importlib.util.module_from_spec(ad_spec)
    sys.modules[ad_name] = adapter
    ad_spec.loader.exec_module(adapter)
    adapter.mg = mg_module

    info["_adapter"] = adapter
    return adapter


def normalize(engine_id, form_dict):
    """按引擎 manifest 用 pydantic 动态模型校验并归一化表单。

    - 只接受声明过的参数（未声明的一律丢弃）。
    - 按 type 转换、数值裁剪到 [min, max]、枚举非法回退默认、缺失取默认、
      visible_when 条件隐藏回退默认。
    - manifest 声明的 constraints（跨字段约束）由 pydantic 严格执行，
      违反时抛 pydantic.ValidationError。
    """
    info = get_engine(engine_id)
    if info is None:
        raise ValueError("未知引擎: %s" % engine_id)
    return validation.parse_form(info["manifest"], form_dict)
