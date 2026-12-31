# -*- coding: utf-8 -*-
"""manifest 驱动的声明式校验层（jsonschema + pydantic v2）。

职责：
  1. 结构校验：用 jsonschema Draft 2020-12 校验每个 engines/*/manifest.json，
     坏 manifest 在引擎加载阶段就被拒绝。
  2. 动态模型：按 manifest 的 params 声明，用 pydantic.create_model 为**每个引擎**
     生成独立参数模型；类型、默认值、数值边界、枚举集合、条件可见性、跨字段
     约束全部来自声明，不写死任何参数名或引擎 id。
  3. 兼容归档版：归档版没有 constraints，沿用「越界裁剪 / 枚举非法回退默认 /
     宽容类型转换」的既有语义，保证生成结果与归档时逐字节一致。
  4. 严格约束：manifest 声明 constraints 后，when 条件命中即由 pydantic
     TypeAdapter(StringConstraints / Field) 执行模式、范围与批量顺延校验，
     违反抛 pydantic.ValidationError（由 FastAPI 转成 400 JSON）。

前端通过 /api/engines 拿到同一份 manifest（含 constraints），按同一套声明做
即时提示；校验规则只写一次，不散落在后端与两个前端。
"""
import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal

from jsonschema import Draft202012Validator
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    BeforeValidator,
    create_model,
    model_validator,
)

SCHEMA_PATH = Path(__file__).resolve().parent / "manifest.schema.json"
_SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
_MANIFEST_VALIDATOR = Draft202012Validator(_SCHEMA)

TYPES_SCHEMA_PATH = Path(__file__).resolve().parent / "engine_types.schema.json"
_TYPES_SCHEMA = json.loads(TYPES_SCHEMA_PATH.read_text(encoding="utf-8"))
_TYPES_VALIDATOR = Draft202012Validator(_TYPES_SCHEMA)

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "default_engine.schema.json"
_DEFAULT_SCHEMA = json.loads(DEFAULT_SCHEMA_PATH.read_text(encoding="utf-8"))
_DEFAULT_VALIDATOR = Draft202012Validator(_DEFAULT_SCHEMA)


def validate_manifest_structure(manifest):
    """用 jsonschema 校验 manifest 结构；失败抛 ValueError（含定位路径）。"""
    err = next(_MANIFEST_VALIDATOR.iter_errors(manifest), None)
    if err is not None:
        loc = ".".join(str(x) for x in err.absolute_path) or "<root>"
        raise ValueError("manifest 结构非法 @ %s: %s" % (loc, err.message))
    return manifest


def validate_engine_types(config):
    """用 jsonschema 校验引擎类型配置；id 不得重复。"""
    err = next(_TYPES_VALIDATOR.iter_errors(config), None)
    if err is not None:
        loc = ".".join(str(x) for x in err.absolute_path) or "<root>"
        raise ValueError("engine_types 结构非法 @ %s: %s" % (loc, err.message))
    ids = [t["id"] for t in config["types"]]
    if len(ids) != len(set(ids)):
        raise ValueError("engine_types 类型 id 重复: %s" % ids)
    dirs = [t["test_dir"] for t in config["types"] if t.get("test_dir")]
    if len(dirs) != len(set(dirs)):
        raise ValueError("engine_types 测试版目录重复: %s" % dirs)
    return config


def validate_default_engine(config):
    """用 jsonschema 校验默认引擎配置（default_type + default_version 或旧 default_engine）。"""
    err = next(_DEFAULT_VALIDATOR.iter_errors(config), None)
    if err is not None:
        loc = ".".join(str(x) for x in err.absolute_path) or "<root>"
        raise ValueError("default_engine 结构非法 @ %s: %s" % (loc, err.message))
    return config


def _coerce(raw, typ, default):
    """按声明类型转换；空值或转换失败回退默认值（归档版宽容语义）。"""
    if raw is None or raw == "":
        return default
    try:
        if typ == "int":
            return int(float(raw))
        if typ == "float":
            return float(raw)
        if typ == "bool":
            if isinstance(raw, bool):
                return raw
            return str(raw).strip().lower() in ("1", "true", "yes", "on")
        return str(raw)
    except (ValueError, TypeError):
        return default


def _clamp(val, p):
    if "min" in p:
        val = max(p["min"], val)
    if "max" in p:
        val = min(p["max"], val)
    return val


def _fallback_enum(val, allowed, default):
    return val if val in allowed else default


def _normalize_value(raw, p):
    """按声明执行宽容归一化：类型转换 -> 数值裁剪 -> 枚举非法回退。"""
    val = _coerce(raw, p.get("type", "str"), p.get("default"))
    if p.get("type") in ("int", "float") and ("min" in p or "max" in p):
        val = _clamp(val, p)
    if "options" in p:
        allowed = tuple(o["value"] for o in p["options"])
        val = _fallback_enum(val, allowed, p.get("default"))
    return val


def _param_annotation(p):
    """把单个参数声明转成 Pydantic 注解（含类型、裁剪、枚举回退与字段边界）。"""
    typ = p.get("type", "str")
    default = p.get("default")
    py_type = {"int": int, "float": float, "bool": bool}.get(typ, str)
    ops = [BeforeValidator(lambda raw, decl=p: _normalize_value(raw, decl))]

    options = p.get("options")
    if options:
        allowed = tuple(o["value"] for o in options)
        # Literal 让 Pydantic 引擎最终断言值确实落在声明的选项集合中
        return Annotated[Literal.__getitem__(allowed), *ops], default

    bounds = {}
    if typ in ("int", "float"):
        if "min" in p:
            bounds["ge"] = p["min"]
        if "max" in p:
            bounds["le"] = p["max"]
    if bounds:
        ops.append(Field(**bounds))
    return Annotated[py_type, *ops], default


def check_manifest(manifest):
    """完整校验 manifest：jsonschema 结构 + 动态引用语义。"""
    validate_manifest_structure(manifest)
    return _check_declarations(manifest)


def _check_declarations(manifest):
    """检查 jsonschema 无法表达的动态引用语义（引用存在的 key、default 在 options 内）。"""
    params = manifest["params"]
    keys = {p["key"] for p in params}
    if len(keys) != len(params):
        raise ValueError("manifest %s: 参数 key 重复" % manifest["id"])
    by_key = {p["key"]: p for p in params}
    for p in params:
        key = p["key"]
        if "min" in p and "max" in p and p["min"] > p["max"]:
            raise ValueError("manifest %s: %s min > max" % (manifest["id"], key))
        if "options" in p:
            allowed = [o["value"] for o in p["options"]]
            if p["default"] not in allowed:
                raise ValueError("manifest %s: %s default 不在 options 内" %
                                 (manifest["id"], key))
        vw = p.get("visible_when")
        if vw and vw["key"] not in keys:
            raise ValueError("manifest %s: %s visible_when 引用未知 key %s" %
                             (manifest["id"], key, vw["key"]))
    for c in manifest.get("constraints", []):
        if c["when"]["key"] not in keys or c["then"]["field"] not in keys:
            raise ValueError("manifest %s: constraint 引用未知 key" % manifest["id"])
        then = c["then"]
        if "pattern" in then:
            re.compile(then["pattern"])
        if "min" in then and "max" in then and then["min"] > then["max"]:
            raise ValueError("manifest %s: constraint min > max" % manifest["id"])
        if then.get("count_field", "count") not in keys:
            raise ValueError("manifest %s: constraint count_field 未知" % manifest["id"])
    return by_key


class _ValidatedParams(BaseModel):
    """动态模型基类：禁止额外字段，只接受 manifest 声明的参数。"""
    model_config = ConfigDict(extra="ignore")


def _make_after_validator(manifest, by_key):
    """把 visible_when 回退与跨字段 constraints 编排成 Pydantic after-validator。"""
    params = manifest["params"]
    vw_list = [(p["key"], p["visible_when"]["key"], p["visible_when"]["equals"],
                p["default"]) for p in params if p.get("visible_when")]
    constraints = manifest.get("constraints", [])

    def _validate(self):
        data = self.model_dump()
        # 条件隐藏字段回退默认值，再执行跨字段约束
        for field, ctrl, equals, default in vw_list:
            if data.get(ctrl) != equals:
                data[field] = default
                setattr(self, field, default)
        for c in constraints:
            if data.get(c["when"]["key"]) != c["when"]["equals"]:
                continue
            then = c["then"]
            field = then["field"]
            value = data.get(field)
            text = "" if value is None else str(value).strip()
            problems = []
            if "pattern" in then:
                adapter = TypeAdapter(
                    Annotated[str, StringConstraints(pattern=then["pattern"])])
                try:
                    adapter.validate_python(text)
                except ValidationError:
                    problems.append("pattern")
            if "min" in then or "max" in then:
                if "pattern" not in then or not problems:
                    bounds = {}
                    if "min" in then:
                        bounds["ge"] = then["min"]
                    if "max" in then:
                        bounds["le"] = then["max"]
                    adapter = TypeAdapter(Annotated[int, Field(**bounds)])
                    try:
                        adapter.validate_python(int(text))
                    except (ValidationError, ValueError):
                        problems.append("range")
            count_field = then.get("count_field", "count")
            count = int(data.get(count_field) or 1)
            if "batch_max" in then and not problems:
                try:
                    TypeAdapter(
                        Annotated[int, Field(le=then["batch_max"])]
                    ).validate_python(int(text) + max(0, count - 1))
                except (ValidationError, ValueError):
                    problems.append("batch")
            if problems:
                messages = then.get("messages") or {}
                message = messages.get(problems[0]) or then.get("message") or (
                    "%s 不满足声明式约束" % by_key[field].get("label", field))
                variables = dict(then)
                variables.update({"value": str(value), "count": count})
                for k, v in variables.items():
                    message = message.replace("{%s}" % k, str(v))
                raise ValueError(message)
        return self

    return model_validator(mode="after")(_validate)


def build_model(manifest):
    """按 manifest 声明动态构造该引擎的 Pydantic 参数模型（缓存）。"""
    fields = {}
    for p in manifest["params"]:
        ann, default = _param_annotation(p)
        fields[p["key"]] = (ann, default)
    _check_declarations(manifest)
    model = create_model(
        "Params_" + str(manifest["id"]).replace(".", "_"),
        __base__=_ValidatedParams,
        __validators__={"_after": _make_after_validator(manifest,
                                                        {p["key"]: p
                                                         for p in manifest["params"]})},
        **fields,
    )
    return model


def parse_form(manifest, form_dict):
    """按引擎 manifest 校验并归一化表单，返回归一化 dict。

    违反 manifest 的跨字段约束时抛 pydantic.ValidationError。
    """
    model = build_model(manifest)
    return model.model_validate(form_dict).model_dump()
