# -*- coding: utf-8 -*-
"""地图生成引擎注册中心。

一个「引擎」= 一个自包含目录：
    engines/<目录名>/
        manifest.json   参数声明 + 元信息（网页据此渲染表单、后端据此校验）
        rw_mapgen.py    该版本的完整生成代码快照（含 assets/ 图集）
        engine.py       适配器：把归一化参数交给本引擎的 rw_mapgen 生成地图

设计目标：
  - 归档版（channel=stable）只读，永不被后续改动影响 —— 代码物理隔离在自己目录里。
  - 测试版（channel=testing）唯一，所有新改动只落在它上面。
  - 发布新版本 = 复制测试版目录成新目录、改 manifest 元信息，绝不改旧版。
  - 新增引擎无需改本文件：自动扫描 engines/ 下所有含 manifest.json 的子目录。
"""
import json
import importlib.util
import sys
from pathlib import Path

ENGINES_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = ENGINES_DIR / "default_engine.json"
SITE_CONFIG = ENGINES_DIR.parent / "site_config.json"

# engine_id -> 引擎描述（懒加载，第一次用到时才读 manifest / 加载适配器）
_REGISTRY = None


def _read_manifest(path):
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    required = ("id", "name", "channel", "params")
    for k in required:
        if k not in m:
            raise ValueError("manifest 缺字段 %s: %s" % (k, path))
    if m["channel"] not in ("stable", "testing"):
        raise ValueError("channel 必须是 stable/testing: %s" % path)
    keys = [p["key"] for p in m["params"]]
    if len(keys) != len(set(keys)):
        raise ValueError("参数 key 重复: %s" % path)
    return m


def _load_registry():
    """扫描 engines/ 目录，构建 {id: info}。目录名即模块包名。"""
    global _REGISTRY
    if _REGISTRY is not None:
        return _REGISTRY
    reg = {}
    for d in sorted(ENGINES_DIR.iterdir()):
        mf = d / "manifest.json"
        if not d.is_dir() or not mf.exists():
            continue
        manifest = _read_manifest(mf)
        eid = manifest["id"]
        if eid in reg:
            raise ValueError("引擎 id 重复: %s" % eid)
        reg[eid] = {
            "id": eid,
            "dir": d,
            "manifest": manifest,
            "_adapter": None,
        }
    _REGISTRY = reg
    return reg


def list_engines():
    """返回给前端的引擎列表（按 stable 在前、testing 在后排序）。"""
    reg = _load_registry()
    order = {"stable": 0, "testing": 1}
    items = []
    for info in reg.values():
        m = info["manifest"]
        items.append({
            "id": m["id"],
            "name": m["name"],
            "short": m.get("short", m["id"]),
            "channel": m["channel"],
            "description": m.get("description", ""),
            "params": m["params"],
        })
    items.sort(key=lambda e: (order.get(e["channel"], 9), e["id"]))
    return items


def get_engine(engine_id):
    """取引擎描述；未知 id 返回 None。"""
    return _load_registry().get(engine_id)


def default_engine_id():
    """默认引擎由 default_engine.json 决定；配置缺失/失效时回退到第一个 stable。

    改默认引擎只需编辑 default_engine.json（无需改代码）。
    """
    items = list_engines()
    ids = {e["id"] for e in items}
    try:
        with open(DEFAULT_CONFIG, encoding="utf-8") as f:
            configured = str(json.load(f).get("default_engine", "")).strip()
    except (OSError, ValueError, TypeError):
        configured = ""
    if configured in ids:
        return configured
    for e in items:
        if e["channel"] == "stable":
            return e["id"]
    return items[0]["id"] if items else None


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

    # 1) 独立加载本引擎的 rw_mapgen.py
    mg_name = "_rwmapgen_%s" % tag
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
    """按引擎的 manifest 参数声明，把提交表单 dict 归一化。

    - 只接受声明过的参数（未声明的一律丢弃 —— 这正是"不同引擎参数不一样"）。
    - 按 type 转换：int / float / bool / str。
    - 越界的数值裁剪到 [min, max]；枚举值不在 options 内则回退到默认值。
    - 缺失参数用 manifest 的 default。
    - visible_when 不满足的参数保留默认值，不参与生成（避免隐藏字段污染）。
    返回归一化后的 dict。
    """
    info = get_engine(engine_id)
    if info is None:
        raise ValueError("未知引擎: %s" % engine_id)
    params = info["manifest"]["params"]
    by_key = {p["key"]: p for p in params}
    out = {}

    # 第一遍：取值并转换
    for p in params:
        key = p["key"]
        raw = form_dict.get(key, None)
        if raw is None or raw == "":
            out[key] = p.get("default")
            continue
        typ = p.get("type", "str")
        try:
            if typ == "int":
                val = int(float(raw))
            elif typ == "float":
                val = float(raw)
            elif typ == "bool":
                if isinstance(raw, bool):
                    val = raw
                else:
                    val = str(raw).strip().lower() in ("1", "true", "yes", "on")
            else:
                val = str(raw)
        except (ValueError, TypeError):
            val = p.get("default")

        # 数值裁剪
        if typ in ("int", "float") and val is not None:
            if "min" in p:
                val = max(p["min"], val)
            if "max" in p:
                val = min(p["max"], val)

        # 枚举校验
        if "options" in p:
            allowed = [o["value"] for o in p["options"]]
            if val not in allowed:
                val = p.get("default")

        out[key] = val

    # 第二遍：visible_when 不满足的参数回退默认值（条件隐藏的字段不算用户输入）
    for p in params:
        vw = p.get("visible_when")
        if not vw:
            continue
        ctrl = out.get(vw.get("key"))
        if ctrl != vw.get("equals"):
            out[p["key"]] = p.get("default")

    return out
