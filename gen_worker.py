# -*- coding: utf-8 -*-
"""批量生成的子进程工作单元。

独立成模块，是为了让 multiprocessing 的 spawn 模式只导入这一小段代码，
而不是把整个 FastAPI 应用（连同静态目录挂载、启动钩子）重新导入一遍。
生成算法不在这里 —— 这里只按 job 里的 engine_id 把归一化参数交给对应引擎。
"""
import engines as eng


def generate_one_to_disk(job):
    """生成单张地图并直接落盘，返回元数据。

    job 是一个 dict：
        engine_id, seed_num, w, h, players, symmetry, land, relief,
        resources, biome, cluster_count, out_dir, name, want_preview
    另可带引擎 manifest 声明了 generator_arg 的额外字段，按声明顺序追加到
    inner 尾部。归档版未声明这些字段，inner 仍是原来的 13 项，适配器解包不变。
    不把 numpy 数组 pickle 回主进程 —— 让子进程自己写 TMX/PNG 更快。
    """
    adapter = eng.load_adapter(job["engine_id"])
    inner = [
        job["seed_num"], job["w"], job["h"], job["players"], job["symmetry"],
        job["land"], job["relief"], job["resources"], job["biome"],
        job["cluster_count"], job["out_dir"], job["name"], job["want_preview"],
    ]
    info = eng.get_engine(job["engine_id"])
    for p in info["manifest"]["params"]:
        if p.get("generator_arg"):
            inner.append(job.get(p["key"]))
    # 元数据仅在声明 metadata=true 的引擎上传递；归档版适配器仍只收一个参数
    meta = job.get("meta")
    if meta is not None:
        return adapter.generate(tuple(inner), meta)
    return adapter.generate(tuple(inner))
