"""隔离失效复询规划器 —— 场景模型。

全部数据均为本地合成数据（schema 见 README.md）。一个场景描述：

* ``causes``  : 潜在原因，每个原因带一个处置结论 ``disposition``；
* ``fields``  : 可检查的合成证据字段，带检查费用、在每个原因下的三值观察
  （``true`` / ``false`` / ``unknown``）、许可范围与可用性门；
* ``gates``   : 字段级可用性门，只有当一段已观察事实全部成立时字段才开放；
* ``initial_available`` : 无门字段是否默认可读（默认 True）。

观察语义（对应题面）：

* 一次查询必须在 *所有尚可行原因* 下都获准（许可覆盖）；
* 字段还必须满足其可用性门（门的事实可能由“上一条观察”共同决定）；
* 收到 ``unknown`` 时，只保留与“上一条观察 + 本次未知”两次观察同时相容的
  候选——本实现统一按“候选与全部已观察事实相容”处理，unknown 仅通过其
  自身的 ``unknown`` 相容集收窄候选，绝不重置此前观察。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any

#: 三值观察常量
TRUE = "true"
FALSE = "false"
UNKNOWN = "unknown"
OUTCOMES = (TRUE, FALSE, UNKNOWN)

#: 门规则允许的判定式
GATE_OPS = ("eq", "neq")


class ModelError(ValueError):
    """场景数据不合法。"""


@dataclass(frozen=True)
class GateClause:
    """可用性门中的一条判定：字段 ``field`` 的观察必须等于/不等于 ``value``。"""

    field: str
    op: str
    value: str

    def to_dict(self) -> dict[str, Any]:
        return {"field": self.field, "op": self.op, "value": self.value}


@dataclass(frozen=True)
class Field:
    """一个合成证据字段。"""

    name: str
    cost: int
    observations: dict[str, str]          # cause -> 三值观察
    allowed_for: frozenset[str]           # 获准读取该字段的原因
    gates: tuple[GateClause, ...] = ()    # 可用性门（全部满足才开放）

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "cost": self.cost,
            "observations": dict(self.observations),
            "allowed_for": sorted(self.allowed_for),
            "gates": [c.to_dict() for c in self.gates],
        }


@dataclass(frozen=True)
class Cause:
    """一个潜在原因及其支持的处置结论。"""

    name: str
    disposition: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "disposition": self.disposition}


@dataclass(frozen=True)
class Scenario:
    """完整调查场景。"""

    name: str
    causes: tuple[Cause, ...]
    fields: tuple[Field, ...]
    initial_available: bool = True
    description: str = ""

    # ---- 便捷索引（frozen 后惰性缓存） ----
    _index: dict[str, Any] = dc_field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def build(
        cls,
        name: str,
        causes: list[Cause],
        fields: list[Field],
        initial_available: bool = True,
        description: str = "",
    ) -> "Scenario":
        cause_names = [c.name for c in causes]
        if len(cause_names) != len(set(cause_names)):
            raise ModelError("原因名称必须唯一")
        if not causes:
            raise ModelError("至少需要一个潜在原因")
        cause_set = set(cause_names)

        field_names = [f.name for f in fields]
        if len(field_names) != len(set(field_names)):
            raise ModelError("字段名称必须唯一")
        if not fields:
            raise ModelError("至少需要一个证据字段")

        for f in fields:
            if f.cost < 0:
                raise ModelError(f"字段 {f.name} 费用不能为负")
            observed_causes = set(f.observations)
            if observed_causes != cause_set:
                missing = cause_set - observed_causes
                extra = observed_causes - cause_set
                raise ModelError(
                    f"字段 {f.name} 的观察必须覆盖全部原因（缺 {sorted(missing)}，"
                    f"多余 {sorted(extra)}）"
                )
            for cause, outcome in f.observations.items():
                if outcome not in OUTCOMES:
                    raise ModelError(
                        f"字段 {f.name} 在原因 {cause} 下的观察 {outcome!r} 非法，"
                        f"应为 {OUTCOMES} 之一"
                    )
            if not f.allowed_for <= cause_set:
                raise ModelError(
                    f"字段 {f.name} 的许可范围含未知原因: "
                    f"{sorted(f.allowed_for - cause_set)}"
                )
            for clause in f.gates:
                if clause.field not in field_names:
                    raise ModelError(
                        f"字段 {f.name} 的门引用了不存在的字段 {clause.field}"
                    )
                if clause.op not in GATE_OPS:
                    raise ModelError(
                        f"门判定算子 {clause.op!r} 非法，应为 {GATE_OPS}"
                    )
                if clause.value not in OUTCOMES:
                    raise ModelError(f"门判定值 {clause.value!r} 非法")
        # 门不能依赖自身（否则该字段永远无法首次读取）
        for f in fields:
            for clause in f.gates:
                if clause.field == f.name:
                    raise ModelError(f"字段 {f.name} 的可用性门不能依赖自身")

        index: dict[str, Any] = {
            "cause_index": {c.name: i for i, c in enumerate(causes)},
            "field_index": {f.name: i for i, f in enumerate(fields)},
        }
        return cls(
            name=name,
            causes=tuple(causes),
            fields=tuple(fields),
            initial_available=initial_available,
            description=description,
            _index=index,
        )

    @property
    def cause_index(self) -> dict[str, int]:
        return self._index["cause_index"]

    @property
    def field_index(self) -> dict[str, int]:
        return self._index["field_index"]

    def field(self, name: str) -> Field:
        return self.fields[self.field_index[name]]

    def cause(self, name: str) -> Cause:
        return self.causes[self.cause_index[name]]

    def all_causes_mask(self) -> int:
        return (1 << len(self.causes)) - 1

    def mask_names(self, mask: int) -> list[str]:
        return [c.name for i, c in enumerate(self.causes) if mask & (1 << i)]

    def gate_satisfied(self, field: Field, facts: dict[str, str]) -> bool:
        """判定字段的可用性门是否被已观察事实满足。"""
        for clause in field.gates:
            observed = facts.get(clause.field)
            if observed is None:
                return False
            if clause.op == "eq" and observed != clause.value:
                return False
            if clause.op == "neq" and observed == clause.value:
                return False
        return True

    def with_denied_permission(
        self, field_name: str, cause_name: str
    ) -> "Scenario":
        """派生场景：撤回原因 ``cause_name`` 对字段 ``field_name`` 的读取许可。

        若该许可本来就不存在，则原样返回（调用方据此识别“空撤回”）。
        """
        target = self.field(field_name)
        if cause_name not in target.allowed_for:
            return self
        new_fields: list[Field] = []
        for f in self.fields:
            if f.name == field_name:
                f = Field(
                    name=f.name,
                    cost=f.cost,
                    observations=dict(f.observations),
                    allowed_for=f.allowed_for - {cause_name},
                    gates=f.gates,
                )
            new_fields.append(f)
        return Scenario.build(
            name=f"{self.name}|deny:{field_name}->{cause_name}",
            causes=list(self.causes),
            fields=new_fields,
            initial_available=self.initial_available,
            description=self.description
            + f" [派生：撤回 {cause_name} 对 {field_name} 的许可]",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "initial_available": self.initial_available,
            "causes": [c.to_dict() for c in self.causes],
            "fields": [f.to_dict() for f in self.fields],
        }


def _require(obj: Any, key: str, ctx: str) -> Any:
    if not isinstance(obj, dict) or key not in obj:
        raise ModelError(f"{ctx} 缺少字段 {key!r}")
    return obj[key]


def parse_scenario(data: Any) -> Scenario:
    """解析并严格校验 JSON 数据。"""
    if not isinstance(data, dict):
        raise ModelError("场景顶层必须是对象")
    name = data.get("name", "synthetic")
    if not isinstance(name, str) or not name:
        raise ModelError("场景 name 必须是非空字符串")
    description = data.get("description", "")
    initial_available = bool(data.get("initial_available", True))

    raw_causes = _require(data, "causes", name)
    if not isinstance(raw_causes, list) or not raw_causes:
        raise ModelError("causes 必须是非空数组")
    causes: list[Cause] = []
    for row in raw_causes:
        cname = _require(row, "name", "cause")
        disposition = _require(row, "disposition", f"cause {cname}")
        if not isinstance(cname, str) or not isinstance(disposition, str):
            raise ModelError("原因 name/disposition 必须是字符串")
        causes.append(Cause(cname, disposition))

    raw_fields = _require(data, "fields", name)
    if not isinstance(raw_fields, list) or not raw_fields:
        raise ModelError("fields 必须是非空数组")
    fields: list[Field] = []
    for row in raw_fields:
        fname = _require(row, "name", "field")
        cost = _require(row, "cost", f"field {fname}")
        if not isinstance(cost, int) or isinstance(cost, bool) or cost < 0:
            raise ModelError(f"字段 {fname} 的 cost 必须是非负整数")
        observations = _require(row, "observations", f"field {fname}")
        if not isinstance(observations, dict):
            raise ModelError(f"字段 {fname} 的 observations 必须是对象")
        allowed = row.get("allowed_for")
        if allowed is None:
            # 简写：缺省表示对所有原因获准
            allowed = [c.name for c in causes]
        if not isinstance(allowed, list) or not all(
            isinstance(x, str) for x in allowed
        ):
            raise ModelError(f"字段 {fname} 的 allowed_for 必须是字符串数组")
        raw_gates = row.get("gates", [])
        if not isinstance(raw_gates, list):
            raise ModelError(f"字段 {fname} 的 gates 必须是数组")
        gates = [
            GateClause(
                field=_require(g, "field", f"gate of {fname}"),
                op=_require(g, "op", f"gate of {fname}"),
                value=_require(g, "value", f"gate of {fname}"),
            )
            for g in raw_gates
        ]
        fields.append(
            Field(
                name=fname,
                cost=cost,
                observations=dict(observations),
                allowed_for=frozenset(allowed),
                gates=tuple(gates),
            )
        )

    return Scenario.build(
        name=name,
        causes=causes,
        fields=fields,
        initial_available=initial_available,
        description=description,
    )


def load_scenario(path: str | Path) -> Scenario:
    """从本地 JSON 文件加载场景（只读本地合成文件）。"""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return parse_scenario(data)
