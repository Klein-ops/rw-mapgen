# 铁锈战争地图生成器核心引擎

《铁锈战争》(Rusted Warfare) 地图生成核心：按种子与参数生成标准 Tiled `.tmx` 地图（官方图集 base64 内嵌，单文件即可导入游戏）及预览图。

本仓库只含核心引擎、参数声明与官方贴图；Web 服务和界面由使用方自行接入。

## 目录结构

```
engines/
├── __init__.py                 注册中心：自动发现、manifest 加载、参数归一化
├── validation.py               jsonschema + pydantic v2 声明式校验
├── manifest.schema.json        manifest 结构约束
├── default_engine.json         默认引擎（default_type + default_version）
├── default_engine.schema.json
├── engine_types.json           引擎类型配置（id、名称、排序、测试版目录）
├── engine_types.schema.json
├── v1_0/                       通用引擎 1.0
├── v1.1/                       通用引擎 1.1
├── v2.0/                       通用引擎 2.0
├── v3.0/                       通用引擎 3.0（默认）
├── test/                       通用引擎测试版（职责模块结构）
└── test_melee/                 混战模式测试版
    ├── manifest.json           参数与元信息声明
    ├── engine.py               适配器：generate(job)、resolve_size()
    ├── __init__.py             包入口
    ├── rw_mapgen.py            公共接口导出
    ├── tiles.py                图集、瓦片纹理与过渡贴图
    ├── terrain.py              噪声、地形生成与整形、山门、换肤
    ├── spawns.py               出生点策略
    ├── items.py                资源、装饰与指挥中心
    ├── tmx_io.py               .tmx 写入、预览图与校验
    ├── pipeline.py             阶段管道编排 generate_one()
    └── assets/                 官方图集贴图（base/、terrain/）
```

每个 `engines/<id>/` 目录自包含：新增引擎只需增加目录并在 manifest 声明 `type` 与 `version`；类型在 `engine_types.json` 声明，默认引擎在 `default_engine.json` 声明。引擎完整名字由「类型名 + 版本号」组成。混战模式（`melee`）默认随机地形，出生点不分队、全局等距分散。

测试版核心按职责拆分：每个引擎类型目录自包含完整的职责模块副本，**任意模块都可能产生类型特有差异**，没有固定可变或不可变的文件。跨类型同步修复时，只需复制实际改动的那个模块文件（如修过渡贴图复制 `tiles.py`），无需适配；归档版保留单文件快照以保证历史产出不变。

## 接入

依赖：Python 3、numpy、Pillow、scipy、jsonschema、pydantic>=2。

```python
import engines as eng

# 引擎列表与参数声明（用于构建界面）
items = eng.list_engines()
types = eng.list_engine_types()

# 按 manifest 归一化并校验表单参数
params = eng.normalize("v3.0", {"seed": "12345", "size": "medium", ...})

# 加载该引擎专属的生成核心并生成地图
adapter = eng.load_adapter("v3.0")
w, h = adapter.resolve_size(params["size"], params.get("width"), params.get("height"))
adapter.generate(job)
```

`job` 为 tuple（或 dict），依次携带 `seed_num, w, h, players, symmetry, land, relief, resources, biome, cluster_count, out_dir, name, want_preview`，之后按 manifest 中 `generator_arg` 的顺序追加额外参数；`generate(job, meta=None)` 支持传入写入 `<map><properties>` 的元数据列表。详见各引擎 `engine.py`。

## 许可证

本项目以 [GNU Affero General Public License v3.0](LICENSE) 开源发布。
