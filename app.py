#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""铁锈战争地图生成器 Web 服务

浏览器提交参数 -> 后端用柏林噪声批量生成 .tmx 地图 -> 自动打包 zip 供下载导入。
使用游戏官方图集（assets/tilesets），地形属性按官方规则映射。
"""
import copy
import hashlib
import multiprocessing as mp
import os
import shutil
import threading
import time
import uuid
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from typing import Annotated
from pydantic import Field, StringConstraints, TypeAdapter, ValidationError

import engines as eng
from gen_worker import generate_one_to_disk

BASE = Path(__file__).resolve().parent
WORK = BASE / "work"
WORK.mkdir(exist_ok=True)

# 地图文件保留时长：任务完成后只开放下载这么多秒，到期自动从磁盘删除。
# 默认分钟数来自 site_config.json 的 ttl.minutes（引擎级可覆盖），
# 环境变量 RW_MAP_TTL（秒）最高优先。
_RW_TTL = os.environ.get("RW_MAP_TTL")


def ttl_seconds_for(engine_id=None):
    if _RW_TTL is not None:
        return max(60, int(_RW_TTL))
    return max(60, eng.ttl_minutes_for(engine_id) * 60)


TTL_SECONDS = ttl_seconds_for()
# 后台清理线程的扫描间隔（秒）
CLEAN_INTERVAL = 15
# 批量生成并行进程数上限。单张 200x200 约 0.7s，串行 30 张要 20s+；
# 并行 4 路可压到 6~8s，同时内存占用可控。
MAX_WORKERS = max(1, min(4, os.cpu_count() or 2))
# 必须用 spawn：uvicorn 是多线程进程，fork 会连子进程一起继承被锁住的
# 内部锁（logging / numpy / 线程池），导致子进程永久卡死。
_POOL_CTX = mp.get_context("spawn")

class FreshStaticFiles(StaticFiles):
    """静态文件每次向浏览器重新校验（配合 ETag，未改则 304），避免旧内核/代理长期缓存旧样式。"""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app = FastAPI(title="铁锈战争地图生成器")
app.mount("/static", FreshStaticFiles(directory=str(BASE / "static")), name="static")


@app.middleware("http")
async def json_charset(request, call_next):
    resp = await call_next(request)
    ct = resp.headers.get("content-type", "")
    if ct.startswith("application/json") and "charset=" not in ct.lower():
        resp.headers["content-type"] = ct + "; charset=utf-8"
    return resp

# 图集 XML 里含每张图各自的崖沿图块，必须在 generate_one 之后再取，
# 不能在启动时缓存——否则 TMX 会引用到未声明的 GID。
LOCK = threading.Lock()
TASKS = {}


SEED_RAW_MAX = (1 << 32) - 1
# 底层数值安全边界由 pydantic 类型声明校验；面向用户的规则在 manifest.constraints 里
_RAW_DIGITS = TypeAdapter(Annotated[str, StringConstraints(pattern=r"^[0-9]+$")])
_RAW_UINT32 = TypeAdapter(Annotated[int, Field(ge=0, le=SEED_RAW_MAX)])


def derive_seed(text, index=0, mode="hash"):
    """把用户输入派生为 32 位数值种子。

    mode="hash"（默认）：BLAKE2b 取 4 字节，中文/字母/数字/符号都兼容；
    批量时把序号一起纳入哈希，保证每张地图种子互不相关。
    mode="raw"：只接受 0~2^32-1 的十进制整数，直接作为数值种子（批量顺延
    +index）；非法输入抛 ValueError，绝不静默回退哈希。
    """
    if mode == "raw":
        s = str(text).strip()
        try:
            _RAW_DIGITS.validate_python(s)
            base = _RAW_UINT32.validate_python(int(s))
            return _RAW_UINT32.validate_python(base + index)
        except ValidationError as exc:
            raise ValueError("原始输入不是合法的 32 位十进制整数：%s" % text) from exc
    raw = ("%s#%d" % (text, index)).encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=4).digest()
    return int.from_bytes(digest, "little")


def seed_mode_of(engine_id, p):
    """按引擎声明取种子模式；未声明该参数的引擎一律保持默认哈希。"""
    params = eng.get_engine(engine_id)["manifest"].get("params", [])
    if not any(pp.get("key") == "seed_mode" for pp in params):
        return "hash"
    return "raw" if p.get("seed_mode") == "raw" else "hash"


@app.get("/")
def index():
    return FileResponse(str(BASE / "static" / "index.html"), headers={"Cache-Control": "no-cache"})


@app.get("/api/engines")
def api_engines():
    """给网页端列出可用引擎、参数声明及站点界面配置，表单按此动态渲染。"""
    items = eng.list_engines()
    by_engine = {}
    for e in items:
        cfg = eng.site_config_for(e["id"])
        ttl = dict(cfg.get("ttl") or {})
        ttl["minutes"] = max(1, ttl_seconds_for(e["id"]) // 60)
        cfg["ttl"] = ttl
        by_engine[e["id"]] = cfg
    return {
        "engines": items,
        "engine_types": eng.list_engine_types(),
        "default": eng.default_engine_id(),
        "default_type": eng.default_engine_selection()[0],
        "default_version": eng.default_engine_selection()[1],
        "site": eng.site_config(),
        "site_by_engine": by_engine,
        "ttl_minutes": max(1, TTL_SECONDS // 60),
    }


@app.post("/api/generate")
async def generate(request: Request):
    """接收任意表单字段；具体支持哪些参数由所选引擎的 manifest 决定。

    用 Request.form() 而不是固定 Form 参数列表，是为了让新引擎能声明全新参数
    （旧代码不用改）；引擎 manifest 未声明的字段会在 normalize() 里被丢弃。
    """
    form = await request.form()
    form_dict = dict(form)
    engine_id = str(form_dict.get("engine", "") or "").strip()
    if eng.get_engine(engine_id) is None:
        engine_id = eng.default_engine_id()

    # 按引擎 manifest 用 pydantic 动态模型归一化并校验；
    # 违反声明式约束（如 raw 模式输入中文）返回 400 JSON 错误
    try:
        p = eng.normalize(engine_id, form_dict)
    except ValidationError as exc:
        msg = exc.errors()[0]["msg"]
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, "):]
        return JSONResponse({"error": msg}, status_code=400)

    seed_text = str(p.get("seed") or "").strip() or "2024"
    count = int(p.get("count") or 1)
    seed_mode = seed_mode_of(engine_id, p)

    task_id = uuid.uuid4().hex[:12]
    task_dir = WORK / task_id
    (task_dir / "maps").mkdir(parents=True, exist_ok=True)

    TASKS[task_id] = {
        "status": "queued", "progress": 0, "total": count,
        "maps": [], "error": "", "created": time.time(),
        "seed_text": seed_text, "seed": derive_seed(seed_text, 0, seed_mode),
        "seed_mode": seed_mode, "count": count,
        "engine_id": engine_id,
    }
    threading.Thread(
        target=run_generation,
        args=(task_id, engine_id, p),
        daemon=True,
    ).start()
    return {"task_id": task_id}


def run_generation(task_id, engine_id, p):
    task = TASKS[task_id]
    task["status"] = "running"
    try:
        with LOCK:
            seed_text = str(p.get("seed") or "").strip() or "2024"
            seed_mode = seed_mode_of(engine_id, p)
            count = int(p.get("count") or 1)
            players = int(p.get("players") or 2)
            symmetry = p.get("symmetry") or "rotational"
            land = float(p.get("land") or 0.55)
            relief = float(p.get("relief") or 1.0)
            resources = float(p.get("resources") or 1.0)
            biome = p.get("biome") or "mixed"
            # 0（关闭/无富矿点）是合法值，不能用 `or 2` —— 那会把 0 误判成 2
            _cluster_raw = p.get("cluster")
            cluster_count = int(_cluster_raw) if _cluster_raw is not None else 2
            want_preview = bool(p.get("preview"))
            size_name = p.get("size") or "large"
            # 引擎 manifest 声明了 generator_arg 的额外字段统一透传给适配器，
            # 新增此类参数时无需再改 app.py（归档版无声明，为空字典）。
            extra_args = {
                gp["key"]: p.get(gp["key"])
                for gp in eng.get_engine(engine_id)["manifest"]["params"]
                if gp.get("generator_arg")
            }

            adapter = eng.load_adapter(engine_id)
            # 尺寸体系由引擎自己定义（manifest 声明 + resolve_size 实现）
            w, h = adapter.resolve_size(size_name, p.get("width"), p.get("height"))

            out_dir = WORK / task_id / "maps"
            jobs = []
            for i in range(count):
                s = derive_seed(seed_text, i, seed_mode)  # 按引擎模式派生的 32 位数值种子
                name = "rwmap_%dx%d_s%d_%dp" % (w, h, s, players)
                jobs.append({
                    "engine_id": engine_id,
                    "seed_num": s, "w": w, "h": h, "players": players,
                    "symmetry": symmetry, "land": land, "relief": relief,
                    "resources": resources, "biome": biome,
                    "cluster_count": cluster_count, "out_dir": str(out_dir),
                    "name": name, "want_preview": want_preview,
                    "meta": build_map_meta(engine_id, p, seed_text, seed_mode,
                                           s, w, h, i + 1),
                    **extra_args,
                })

            results = [None] * count
            workers = min(count, MAX_WORKERS)
            if workers <= 1:
                for i, job in enumerate(jobs):
                    results[i] = generate_one_to_disk(job)
                    task["progress"] = i + 1
                    task["maps"] = [r for r in results if r is not None]
            else:
                with ProcessPoolExecutor(max_workers=workers,
                                         mp_context=_POOL_CTX) as ex:
                    futs = {ex.submit(generate_one_to_disk, job): i
                            for i, job in enumerate(jobs)}
                    done = 0
                    for fut in as_completed(futs):
                        i = futs[fut]
                        results[i] = fut.result()
                        done += 1
                        task["progress"] = done
                        task["maps"] = [r for r in results if r is not None]
            results = [r for r in results if r is not None]
            for i, r in enumerate(results):
                r["index"] = i + 1

            engine_name = eng.get_engine(engine_id)["display_name"]
            manifest = build_manifest(seed_text, count, size_name, w, h, players,
                                      symmetry, land, relief, resources, biome,
                                      cluster_count, results,
                                      engine_name=engine_name, engine_id=engine_id,
                                      seed_mode=seed_mode)
            (out_dir / "manifest.txt").write_text(manifest, encoding="utf-8")

            zip_path = WORK / task_id / "maps.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                # 这个 zip 仅供「解压后手动放进 maps 目录」使用，不是给游戏内
                # 「导入文件」按钮直接读的——后者会把 .zip 改成 .rwmod 当模组装。
                # 所以封面 _map.png 也要打进去，用户解压到 maps 就能直接配对。
                for item in sorted(out_dir.iterdir()):
                    if item.suffix.lower() in (".tmx", ".png", ".txt"):
                        zf.write(item, item.name)
            ttl_seconds = ttl_seconds_for(engine_id)
            task.update(
                status="done",
                zip_size=zip_path.stat().st_size,
                manifest=manifest,
                size_label="%dx%d" % (w, h),
                ttl_seconds=ttl_seconds,
                # 下载窗口从这一刻开始计时，到期文件自动删除
                expires_at=time.time() + ttl_seconds,
            )
    except Exception as exc:
        task.update(status="error", error=str(exc),
                    expires_at=time.time() + 120)


def build_map_meta(engine_id, p, seed_text, seed_mode, seed_num, w, h, index):
    """构造写入 .tmx <map><properties> 的元数据（有序 (name, value) 列表）。

    仅当引擎 manifest 声明 metadata=true 时返回；归档版返回 None，输出零变化。
    只放引擎、原始种子、种子映射信息、实际尺寸与归一化参数，不放时间戳或路径，
    保证同一组参数反复生成得到逐字节一致的 .tmx，便于分析并反向还原参数。
    """
    info = eng.get_engine(engine_id)
    if not info or not info["manifest"].get("metadata"):
        return None
    manifest = info["manifest"]
    meta = [
        ("rwgen_version", "1"),
        ("rwgen_engine", engine_id),
        ("rwgen_engine_name", manifest.get("name", engine_id)),
        ("rwgen_seed_mode", seed_mode),
        ("rwgen_seed_input", seed_text),
    ]
    # 启用哈希映射时同时记录映射后的数值种子；原始输入模式下只给原始种子
    if seed_mode == "hash":
        meta.append(("rwgen_seed_mapped", seed_num))
    meta += [
        ("rwgen_map_width", w),
        ("rwgen_map_height", h),
        ("rwgen_batch_index", index),
    ]
    for pp in manifest["params"]:
        k = pp["key"]
        if k in ("seed", "seed_mode") or pp.get("widget") in ("seed_settings", "batchrand"):
            continue
        v = p.get(k)
        if v is not None:
            meta.append(("rwgen_" + k, v))
    return meta


def build_manifest(seed_text, count, size_name, w, h, players, symmetry,
                   land, relief, resources, biome, cluster_count, results,
                   engine_name="地图生成引擎 1.0", engine_id=None, seed_mode="hash"):
    sym_label = {"rotational": "中心对称", "mirror": "左右镜像", "none": "随机"}.get(
        symmetry, symmetry)
    biome_label = {"mixed": "混合地貌", "temperate": "温带草原",
                   "desert": "沙漠", "snow": "雪原"}.get(biome, biome)
    cluster_label = {0: "无", 1: "1 处", 2: "2 处", 3: "3 处",
                     4: "4 处"}.get(cluster_count, "—")
    # 陆地比例按引擎声明显示：测试版用百分比，归档版保持原小数
    land_pct_disp = False
    if engine_id:
        info = eng.get_engine(engine_id)
        if info:
            for pp in info["manifest"].get("params", []):
                if pp.get("key") == "land" and pp.get("display") == "percent":
                    land_pct_disp = True
    land_disp = ('%.0f%%' % (land * 100)) if land_pct_disp else ('%.2f' % land)
    lines = [
        "铁锈战争（Rusted Warfare）地图包",
        "=" * 52,
        "生成时间: %s" % time.strftime("%Y-%m-%d %H:%M:%S"),
        "生成引擎: %s" % engine_name,
        "参数: 输入种子=%s%s, 数量=%d, 尺寸=%s(%dx%d), 玩家=%d, 对称=%s, 陆地=%s, 起伏=%.2f, 资源密度=%.2f"
        % (seed_text, ", 种子模式=原始输入" if seed_mode == "raw" else "",
           count, size_name, w, h, players, sym_label, land_disp, relief, resources),
        "环境: %s | 资源争夺点: %s" % (biome_label, cluster_label),
        "图集: 官方原版图集（已内嵌）",
        "",
        "本批文件保留 %d 分钟，到期自动删除。" % max(1, TTL_SECONDS // 60),
        "",
        "地图清单:",
    ]
    for r in results:
        lines.append("  %2d. %s | 数值种子 %d | 陆地 %.1f%% | 山地 %.1f%% | 资源 %d | 连通 %s"
                     % (r["index"], r["tmx"], r["seed"], r["land"], r["mountain"],
                        r["resources"], "是" if r["connected"] else "否"))
    lines += [
        "",
        "导入方式:",
        "  下载单独的 .tmx，游戏内「自定义地图 -> 导入文件」选中即可。",
        "  或解压 zip，把 .tmx 与 _map.png 一起放到:",
        "    安卓 Rusted Warfare/maps/    PC 游戏目录/mods/maps/",
        "  ※ 不要用「导入新mod」选 .zip，游戏会把它当成模组。",
    ]
    return "\n".join(lines)


def _expired_response(task_id):
    """任务不存在或已过期时统一返回 410，提示重新生成。"""
    task = TASKS.get(task_id)
    if task is None:
        return JSONResponse({"error": "地图已过期或已被清理，请重新生成"}, status_code=410)
    exp = task.get("expires_at")
    if exp and time.time() > exp:
        return JSONResponse({"error": "下载时间已到，地图已自动删除，请重新生成"}, status_code=410)
    return None


@app.get("/api/status/{task_id}")
def status(task_id: str):
    task = TASKS.get(task_id)
    if task is None:
        return JSONResponse({"error": "任务不存在或已过期"}, status_code=404)
    data = {k: v for k, v in task.items() if k != "created"}
    exp = task.get("expires_at")
    data["ttl_left"] = max(0, int(exp - time.time())) if exp else None
    data["ttl_total"] = task.get("ttl_seconds") or TTL_SECONDS
    return data


@app.get("/api/preview/{task_id}/{filename}")
def preview(task_id: str, filename: str):
    bad = _expired_response(task_id)
    if bad:
        return bad
    safe = Path(filename).name
    path = WORK / task_id / "maps" / safe
    if not path.exists() or path.suffix.lower() != ".png":
        return JSONResponse({"error": "文件不存在"}, status_code=404)
    return FileResponse(str(path), media_type="image/png")


@app.get("/api/map/{task_id}/{filename}")
def download_map(task_id: str, filename: str):
    """单张地图下载。直接给 .tmx，游戏才会识别为地图而非模组。"""
    bad = _expired_response(task_id)
    if bad:
        return bad
    safe = Path(filename).name
    if not safe.lower().endswith(".tmx"):
        return JSONResponse({"error": "仅支持 .tmx 文件"}, status_code=400)
    path = WORK / task_id / "maps" / safe
    if not path.exists():
        return JSONResponse({"error": "文件不存在"}, status_code=404)
    return FileResponse(str(path), filename=safe, media_type="application/octet-stream")


@app.get("/api/download/{task_id}")
def download(task_id: str):
    bad = _expired_response(task_id)
    if bad:
        return bad
    path = WORK / task_id / "maps.zip"
    if not path.exists():
        return JSONResponse({"error": "打包文件尚未生成"}, status_code=404)
    return FileResponse(
        str(path),
        filename="rusted_warfare_maps_%s.zip" % task_id,
        media_type="application/zip",
    )


def _cleaner_loop():
    """后台清理线程：到期任务连同磁盘目录一起删除。

    同时兜底清理「孤儿目录」——进程重启后 TASKS 是空的，之前生成的文件
    再也无法通过接口访问，留着只是占磁盘。
    """
    while True:
        try:
            now = time.time()
            for task_id, task in list(TASKS.items()):
                exp = task.get("expires_at")
                if exp and now > exp:
                    shutil.rmtree(WORK / task_id, ignore_errors=True)
                    TASKS.pop(task_id, None)
            for d in WORK.iterdir():
                if not d.is_dir() or d.name in TASKS:
                    continue
                try:
                    if now - d.stat().st_mtime > TTL_SECONDS:
                        shutil.rmtree(d, ignore_errors=True)
                except OSError:
                    pass
        except Exception:
            pass
        time.sleep(CLEAN_INTERVAL)


@app.on_event("startup")
def start_cleaner():
    # 服务刚启动时内存里没有任何任务，磁盘上残留的旧目录都不可达，直接清空
    for d in WORK.iterdir():
        if d.is_dir() and d.name not in TASKS:
            shutil.rmtree(d, ignore_errors=True)
    threading.Thread(target=_cleaner_loop, daemon=True).start()


def _run_server():
    """直接运行入口：沙箱平台按 `python app.py` 拉起服务，需前台常驻。"""
    host = os.environ.get("HOST", "0.0.0.0")
    try:
        port = int(os.environ.get("PORT", "3000"))
    except ValueError:
        port = 3000
    # 端口已有服务（手动启动或平台自启动的另一个实例）：直接退出，
    # 避免两个实例互相覆盖 pidfile。
    import socket
    with socket.socket() as s:
        s.settimeout(0.5)
        in_use = s.connect_ex(("127.0.0.1", port)) == 0
    if in_use:
        print("端口 %d 已有服务在运行，跳过启动" % port, flush=True)
        return

    pidfile = WORK / "server.pid"
    try:
        other = int(pidfile.read_text(encoding="utf-8").strip())
        # 只认「确实是本项目的 app.py 进程」的旧 pidfile，防止重启后 PID 被复用
        with open("/proc/%d/cmdline" % other, "rb") as f:
            same_app = b"app.py" in f.read()
        if other != os.getpid() and same_app:
            pidfile = None  # 不覆盖仍存活的其它实例的 pidfile
    except (OSError, ValueError):
        pass
    if pidfile is not None:
        pidfile.write_text(str(os.getpid()), encoding="utf-8")
    try:
        import uvicorn
        uvicorn.run(app, host=host, port=port)
    finally:
        try:
            if (pidfile is not None and pidfile.exists()
                    and pidfile.read_text(encoding="utf-8").strip() == str(os.getpid())):
                pidfile.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    _run_server()
