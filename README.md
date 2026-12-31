# 铁锈战争地图生成器

网页版《铁锈战争》(Rusted Warfare) 地图生成服务。在网页上填写参数，后端按种子生成标准 Tiled `.tmx` 地图（官方图集 base64 内嵌，单文件即可导入游戏），并打包下载。

采用**多引擎架构**：每个引擎是一份独立的生成代码快照与参数声明，可接收不同参数、互不干扰；归档版本只读，测试版独立迭代。

## 技术栈

- 后端：Python 3、FastAPI、uvicorn、numpy、Pillow、scipy
- 前端：原生 HTML / CSS / JavaScript，无构建步骤

## 目录结构

```
.
├── app.py                    FastAPI 应用：路由、任务调度、文件清理
├── gen_worker.py             批量生成子进程工作单元
├── site_config.json          站点界面配置（文案、历史上限档位、文件保留时长、分引擎覆盖）
├── requirements.txt          Python 依赖
├── engines/
│   ├── __init__.py           引擎自动发现、manifest 加载、参数归一化、配置合并
│   ├── default_engine.json   默认引擎配置（default_type + default_version，兼容 default_engine）
│   ├── default_engine.schema.json  默认引擎配置 schema
│   ├── engine_types.json     引擎类型配置（类型 id、名称、排序、测试版目录）
│   ├── engine_types.schema.json    引擎类型配置 schema
│   ├── v1_0/                 归档引擎 1.0（通用引擎 1.0）
│   ├── v1.1/                 归档引擎 1.1（通用引擎 1.1）
│   ├── v2.0/                 归档引擎 2.0（通用引擎 2.0）
│   ├── v3.0/                 归档引擎 3.0（通用引擎 3.0，默认）
│   └── test/                 测试版引擎
│       ├── manifest.json     该引擎的参数声明（表单由此动态渲染）
│       ├── engine.py         适配器：把归一化参数交给生成核心
│       ├── rw_mapgen.py      地图生成核心
│       └── assets/           该引擎专用的官方图集贴图
└── static/
    ├── index.html            主站页面
    ├── app.js                主站逻辑（表单、历史、导入、全屏历史页）
    └── style.css             主站样式
```

每个 `engines/<id>/` 目录自包含：更换或新增引擎只需增删该目录，主程序会自动扫描 `engines/*/manifest.json` 并加载对应适配器，无需改动后端路由或前端页面。

引擎按「类型 + 版本」组织：类型定义在 `engines/engine_types.json`（含 `test_dir`，即该类型的测试版目录），每个引擎在 manifest 里声明所属 `type` 与 `version`，完整名字为「类型名 + 版本号」（如「通用引擎 3.0」）。每个类型可有一个自己的测试版（`channel=testing`，版本号显示「测试版」）。页面上的「引擎类型」与「版本」下拉框、以及发布脚本 `tools/publish_engine.py --type <类型id>` 均由这两份配置驱动，新增类型或引擎无需改前后端代码。默认引擎在 `engines/default_engine.json` 里以 `default_type` + `default_version` 指定（兼容旧 `default_engine` id 写法），由 schema 校验。

## 运行

```bash
pip install -r requirements.txt
python3 app.py            # 也可 uvicorn app:app --host 0.0.0.0 --port 3000
```

沙箱环境用 `./serve.sh {start|stop|restart|status}` 管理进程（后台常驻 + pidfile）；
平台自启动命令为 `python3 app.py`（监听 `0.0.0.0:3000`，可用 `HOST` / `PORT` 环境变量覆盖）。

打开 `http://localhost:3000` 访问主站。

生成产物与任务状态默认放在 `work/` 目录（已加入 `.gitignore`），地图文件在保留时长到期后由后台清理任务自动删除；保留时长可在 `site_config.json` 的 `ttl.minutes` 配置，也可用环境变量 `RW_MAP_TTL`（秒）覆盖。

## HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 主站页面 |
| GET | `/api/engines` | 返回引擎类型、引擎列表、参数声明、默认引擎与站点配置 |
| POST | `/api/generate` | 表单提交生成任务，返回 `task_id` |
| GET | `/api/status/{task_id}` | 查询任务进度与生成结果 |
| GET | `/api/preview/{task_id}/{filename}` | 获取预览图 |
| GET | `/api/map/{task_id}/{filename}` | 下载单张 `.tmx` 地图 |
| GET | `/api/download/{task_id}` | 打包下载全部结果 `.zip` |

`/api/generate` 接收任意表单字段，由所选引擎的 `manifest.json` 决定支持哪些参数；未声明的字段会被丢弃，数值越界与枚举值会在归一化阶段裁剪或回退。

## 配置说明

### 引擎参数 `engines/<id>/manifest.json`

元信息中的 `type`（所属引擎类型，须在 `engine_types.json` 中声明）与 `version`（版本号）为必填；页面版本下拉只显示 `version`，完整名字由「类型名 + 版本号」组合。`name` 仅作为兼容字段供 `.tmx` 元数据使用。

每个参数声明 `key`、类型、控件类型（`widget`）、默认值、分组、取值约束等，网页表单据此动态渲染，后端 `normalize()` 据此校验。支持的参数类型与控件见各引擎 manifest 示例。新增引擎或改动已有控件的选项只需编辑对应 manifest，无需修改前端代码；新增控件类型才需要扩展 `static/app.js` 的渲染逻辑。

### 站点界面 `site_config.json`

集中管理页面文案、历史上限档位与文件保留时长：

| 大类 | 内容 |
|---|---|
| `text` | 页面标题、按钮、页脚、规格条与历史区文案；`ttl_note` 中的 `{n}` 自动替换为实际分钟数 |
| `history` | `limits` 档位数组、`default_limit`、`default_save` |
| `ttl.minutes` | 文件保留分钟数，同时决定后端保留时长与页面显示文案 |
| `engines` | 按引擎 id 覆盖上述任意项，未覆写的沿用全局 |

前端用 `data-text` / `data-text-list` 标记可配置文案，由 `/api/engines` 下发；改配置重启服务后生效，无需改前端代码。

### 本地生成历史

浏览器 `localStorage` 中记录每次生成的参数（不存地图本身），支持查看历史、一键导入参数复现、设置最多保存条数（按档位吸附）与关闭历史保存。这部分纯本地，不上传服务器。

## 许可证

本项目以 [GNU Affero General Public License v3.0](LICENSE) 开源发布。
