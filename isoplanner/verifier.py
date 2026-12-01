"""可独立检查的最优性证明与验证器。

证书（certificate）是一份自描述 JSON，任何人都可以不看 :mod:`isoplanner.planner`
的实现，仅凭 :mod:`isoplanner.model` 的场景定义独立复核：

1. **树合法性** —— 沿树重放：查询字段未读过、许可覆盖全部当前候选、
   可用性门满足；每个分支按场景表精确收窄候选（含 unknown 分支）；
   每个处置叶的全部剩余候选确实支持同一结论；
2. **代价正确** —— 独立按树重算每条根→叶路径代价，其最大值等于证书值；
3. **最优性（Bellman 归纳）** —— 验证器自带一份 *独立实现* 的记忆化 DP
   （不同的数据结构与循环顺序），对证书全量表中的每个状态独立重算：
   叶状态必须为 0；不可行状态必须所有动作都走不通；其余状态必须等于
   “所有合法动作中 ``cost + max(分支值)`` 的最小值”，且证书选中的动作
   达到该最小值；
4. **完整性** —— 独立 DP 访问到的状态集合与证书表一致，根状态在表中。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .model import OUTCOMES, ModelError, Scenario

INF = 1 << 62


class VerificationError(AssertionError):
    """验证失败。"""


# ----------------------------------------------------------------------
# 证书构造
# ----------------------------------------------------------------------
def build_certificate(scenario: Scenario, result: Any) -> dict[str, Any]:
    """把规划器结果包装成自描述证书。"""
    from .planner import INF as PLANNER_INF

    payload = {
        "schema_version": 1,
        "scenario": scenario.to_dict(),
        "result": {
            "scenario_name": result.scenario_name,
            "feasible": result.feasible,
            "optimum": None if result.optimum >= PLANNER_INF else result.optimum,
            "root_state_id": result.root_state_id,
            "stats": result.stats,
            "tree": result.tree,
            "state_table": result.state_table,
        },
    }
    payload["fingerprint"] = _fingerprint(payload)
    return payload


def _fingerprint(payload: dict[str, Any]) -> str:
    """对除指纹外的全部内容取规范化 SHA-256（纯本地计算）。"""
    body = {k: v for k, v in payload.items() if k != "fingerprint"}
    blob = json.dumps(
        body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def write_certificate(
    cert: dict[str, Any], path: str | Path
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(cert, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return p


# ----------------------------------------------------------------------
# 独立 DP（刻意不导入 planner，保证实现独立）
# ----------------------------------------------------------------------
@dataclass
class _IndependentDP:
    scenario: Scenario
    memo: dict[Any, int] = field(default_factory=dict)
    order: list[Any] = field(default_factory=list)

    def _outcome_index(self, value: str) -> int:
        return OUTCOMES.index(value)

    def _verdict_of(self, mask: int) -> str | None:
        verdict: str | None = None
        for i, cause in enumerate(self.scenario.causes):
            if mask & (1 << i):
                if verdict is None:
                    verdict = cause.disposition
                elif verdict != cause.disposition:
                    return None
        return verdict

    def _legal(self, mask: int, facts: frozenset[tuple[int, int]]) -> list[int]:
        """独立重写的合法性判定：未读 + 许可覆盖 + 门满足。"""
        read = {fi for fi, _ in facts}
        facts_by_name = {
            self.scenario.fields[fi].name: OUTCOMES[oi] for fi, oi in facts
        }
        moves: list[int] = []
        for fi, fld in enumerate(self.scenario.fields):
            if fi in read:
                continue
            allowed_bitmask = 0
            for cause_name in fld.allowed_for:
                allowed_bitmask |= 1 << self.scenario.cause_index[cause_name]
            if (mask & allowed_bitmask) != mask:
                continue
            gate_ok = True
            for clause in fld.gates:
                seen = facts_by_name.get(clause.field)
                if seen is None:
                    gate_ok = False
                    break
                if clause.op == "eq" and seen != clause.value:
                    gate_ok = False
                    break
                if clause.op == "neq" and seen == clause.value:
                    gate_ok = False
                    break
            if not gate_ok:
                continue
            if not fld.gates and not self.scenario.initial_available:
                continue
            moves.append(fi)
        return moves

    def eval(self, mask: int, facts: frozenset[tuple[int, int]]) -> int:
        key = (mask, facts)
        if key in self.memo:
            return self.memo[key]
        self.order.append(key)
        if mask == 0:
            self.memo[key] = INF
            return INF
        if self._verdict_of(mask) is not None:
            self.memo[key] = 0
            return 0
        best = INF
        for fi in self._legal(mask, facts):
            fld = self.scenario.fields[fi]
            # 不按“是否分叉”剪枝：不分叉的查询仍可能打开后续字段的可用性门。
            # 终止性由每字段每条路径至多读一次保证。
            branch_max = 0
            feasible = True
            for outcome in OUTCOMES:
                sub = 0
                for ci, cause in enumerate(self.scenario.causes):
                    if not (mask & (1 << ci)):
                        continue
                    if fld.observations[cause.name] == outcome:
                        sub |= 1 << ci
                if sub == 0:
                    continue
                child = self.eval(
                    sub, frozenset(facts | {(fi, self._outcome_index(outcome))})
                )
                if child >= INF:
                    feasible = False
                    break
                branch_max = max(branch_max, child)
            if not feasible:
                continue
            best = min(best, fld.cost + branch_max)
        self.memo[key] = best
        return best


# ----------------------------------------------------------------------
# 验证器
# ----------------------------------------------------------------------
@dataclass
class VerificationReport:
    ok: bool
    checks: list[str]
    independent_optimum: int | None
    independent_state_count: int
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": self.checks,
            "independent_optimum": self.independent_optimum,
            "independent_state_count": self.independent_state_count,
            "errors": self.errors,
        }


def verify_certificate(cert: dict[str, Any]) -> VerificationReport:
    """完整独立验证；任何一项失败都会在 errors 中给出原因。"""
    checks: list[str] = []
    errors: list[str] = []

    def fail(msg: str) -> None:
        errors.append(msg)

    # ---- 0. 指纹 ----
    expected_fp = cert.get("fingerprint")
    actual_fp = _fingerprint(
        {k: v for k, v in cert.items() if k != "fingerprint"}
    )
    if expected_fp == actual_fp:
        checks.append("指纹 SHA-256 与证书内容一致")
    else:
        fail(f"指纹不一致：证书 {expected_fp!r}，实算 {actual_fp!r}")

    try:
        scenario = _scenario_from_cert(cert)
    except ModelError as exc:
        fail(f"场景 schema 校验失败：{exc}")
        return VerificationReport(False, checks, None, 0, errors)
    checks.append("场景 schema 与字段覆盖校验通过")

    result = cert.get("result", {})
    table = result.get("state_table", [])
    tree = result.get("tree")
    feasible = bool(result.get("feasible"))

    # ---- 1. 独立 DP 全量重算 ----
    dp = _IndependentDP(scenario)
    root_mask = (1 << len(scenario.causes)) - 1
    root_value = dp.eval(root_mask, frozenset())
    independent_optimum = None if root_value >= INF else root_value
    checks.append(
        f"独立 DP 重算完成：访问 {len(dp.memo)} 个状态，"
        f"根值={independent_optimum}"
    )

    # ---- 2. 全量表逐行 Bellman 核对 ----
    _verify_state_table(scenario, dp, table, checks, errors)

    # ---- 3. 表完整性：独立 DP 的状态都在表中，反之亦然 ----
    cert_keys = {
        _table_row_key(scenario, row) for row in table
    }
    dp_keys = set(dp.memo.keys())
    missing = dp_keys - cert_keys
    extra = cert_keys - dp_keys
    if not missing and not extra:
        checks.append(f"状态表完整：{len(cert_keys)} 个状态与独立 DP 完全一致")
    else:
        if missing:
            fail(f"证书表缺少独立 DP 到达的 {len(missing)} 个状态，例如 "
                 f"{sorted(map(_key_repr, list(missing)[:3]))}")
        if extra:
            fail(f"证书表含独立 DP 不可达的 {len(extra)} 个状态，例如 "
                 f"{sorted(map(_key_repr, list(extra)[:3]))}")

    # ---- 4. 根状态与最优值 ----
    root_row = next(
        (r for r in table if r.get("state_id") == result.get("root_state_id")),
        None,
    )
    if root_row is None:
        fail("根状态 id 在状态表中不存在")
    else:
        if set(root_row.get("candidates", [])) != {
            c.name for c in scenario.causes
        } or root_row.get("facts"):
            fail("根状态不是（全部原因，零事实）")
        else:
            checks.append("根状态为（全部候选原因，空观察事实）")
        row_val = root_row.get("value")
        # 顶层 optimum 必须与根状态表值一致，防止只篡改摘要字段
        top_optimum = result.get("optimum")
        if feasible and top_optimum != row_val:
            fail(
                f"证书顶层最优值 optimum={top_optimum} 与根状态表值 {row_val} 不一致"
            )
        if feasible and row_val != independent_optimum:
            fail(
                f"根状态值 {row_val} 与独立最优值 {independent_optimum} 不一致"
            )
        elif feasible and top_optimum == row_val:
            checks.append(f"最优最坏代价 {independent_optimum} 经独立 DP 确认")
        if not feasible and root_value < INF:
            fail("证书声称不可行，但独立 DP 找到合法树")

    # ---- 5. 树合法性与路径代价 ----
    if feasible:
        if not isinstance(tree, dict):
            fail("可行实例必须附带复询树")
        else:
            path_max = _verify_tree(scenario, tree, root_mask, frozenset(),
                                    0, errors)
            if path_max is not None:
                checks.append(
                    f"复询树合法：所有查询满足许可覆盖与可用性门，"
                    f"叶结论全员支持；最坏路径代价={path_max}"
                )
                if path_max != independent_optimum:
                    fail(
                        f"树最坏代价 {path_max} 与独立最优值 "
                        f"{independent_optimum} 不一致"
                    )
                else:
                    checks.append("树最坏代价与独立最优值相等")
    else:
        checks.append("实例不可行：独立 DP 确认不存在合法处置树")

    return VerificationReport(
        ok=not errors,
        checks=checks,
        independent_optimum=independent_optimum,
        independent_state_count=len(dp.memo),
        errors=errors,
    )


def _scenario_from_cert(cert: dict[str, Any]) -> Scenario:
    from .model import parse_scenario

    return parse_scenario(cert["scenario"])


def _table_row_key(
    scenario: Scenario, row: dict[str, Any]
) -> tuple[int, frozenset[tuple[int, int]]]:
    mask = 0
    for name in row["candidates"]:
        mask |= 1 << scenario.cause_index[name]
    facts = frozenset(
        (
            scenario.field_index[f["field"]],
            OUTCOMES.index(f["outcome"]),
        )
        for f in row.get("facts", [])
    )
    return mask, facts


def _key_repr(key: tuple[int, frozenset[tuple[int, int]]]) -> str:
    mask, facts = key
    return f"(mask={mask:b}, facts={sorted((fi, OUTCOMES[oi]) for fi, oi in facts)})"


def _verify_state_table(
    scenario: Scenario,
    dp: _IndependentDP,
    table: list[dict[str, Any]],
    checks: list[str],
    errors: list[str],
) -> None:
    if not isinstance(table, list) or not table:
        errors.append("状态表缺失或为空")
        return
    seen_ids: set[int] = set()
    rows_ok = 0
    for row in table:
        sid = row.get("state_id")
        if not isinstance(sid, int) or sid in seen_ids:
            errors.append(f"状态 id 非法或重复：{sid!r}")
            return
        seen_ids.add(sid)
        key = _table_row_key(scenario, row)
        mask, facts = key
        if key not in dp.memo:
            errors.append(f"状态 {sid} 不被独立 DP 可达：{_key_repr(key)}")
            continue
        ind_value = dp.memo[key]
        legal = dp._legal(mask, facts)  # 独立重算合法动作
        cert_legal = [
            scenario.field_index[name]
            for name in row.get("legal_fields", [])
        ]
        if sorted(legal) != sorted(cert_legal):
            errors.append(
                f"状态 {sid} 合法动作不一致：证书 "
                f"{row.get('legal_fields')}，独立重算 "
                f"{[scenario.fields[i].name for i in legal]}"
            )
            continue

        verdict = dp._verdict_of(mask)
        if verdict is not None:
            # 叶：必须值为 0 且不选字段
            if row.get("is_leaf") is not True or row.get("value") != 0:
                errors.append(f"叶状态 {sid} 标记或值错误（应为 0）")
                continue
        elif ind_value >= INF:
            if not row.get("infeasible") or row.get("value") is not None:
                errors.append(f"不可行状态 {sid} 标记错误")
                continue
        else:
            # Bellman：独立枚举全部合法动作并取最小值（含不分叉但可能开门的动作）
            expected = INF
            for fi in legal:
                fld = scenario.fields[fi]
                branch_max = 0
                feasible = True
                for outcome in OUTCOMES:
                    sub = 0
                    for ci, cause in enumerate(scenario.causes):
                        if (mask & (1 << ci)) and (
                            fld.observations[cause.name] == outcome
                        ):
                            sub |= 1 << ci
                    if sub == 0:
                        continue
                    child_key = (
                        sub,
                        frozenset(
                            facts
                            | {(fi, OUTCOMES.index(outcome))}
                        ),
                    )
                    child_val = dp.memo.get(child_key)
                    if child_val is None or child_val >= INF:
                        feasible = False
                        break
                    branch_max = max(branch_max, child_val)
                if feasible:
                    expected = min(expected, fld.cost + branch_max)
            if expected != row.get("value") or expected != ind_value:
                errors.append(
                    f"状态 {sid} Bellman 值错误：证书 {row.get('value')}，"
                    f"独立重算 {expected if expected < INF else None}"
                )
                continue
            chosen = row.get("chosen_field")
            if chosen is None:
                errors.append(f"可行状态 {sid} 缺少选中字段")
                continue
            chosen_fi = scenario.field_index[chosen]
            if chosen_fi not in legal:
                errors.append(f"状态 {sid} 选中字段 {chosen} 不是合法查询")
                continue
            # 选中动作必须达到最小值
            fld = scenario.fields[chosen_fi]
            branch_max = 0
            for outcome in OUTCOMES:
                sub = 0
                for ci, cause in enumerate(scenario.causes):
                    if (mask & (1 << ci)) and (
                        fld.observations[cause.name] == outcome
                    ):
                        sub |= 1 << ci
                if sub == 0:
                    continue
                child_val = dp.memo[
                    (sub, frozenset(facts | {(chosen_fi, OUTCOMES.index(outcome))}))
                ]
                branch_max = max(branch_max, child_val)
            if fld.cost + branch_max != ind_value:
                errors.append(
                    f"状态 {sid} 选中动作 {chosen} 未达到 Bellman 最小值"
                )
                continue
        rows_ok += 1
    checks.append(f"状态表 {rows_ok}/{len(table)} 行通过独立 Bellman 归纳核对")


def _verify_tree(
    scenario: Scenario,
    node: dict[str, Any],
    mask: int,
    facts: frozenset[tuple[int, int]],
    spent: int,
    errors: list[str],
) -> int | None:
    """返回该子树的最坏路径代价；失败返回 None 并记录错误。"""
    kind = node.get("kind")
    node_candidates = set(node.get("candidates", []))
    if node_candidates != set(scenario.mask_names(mask)):
        errors.append(
            f"树节点候选 {sorted(node_candidates)} 与重放结果 "
            f"{sorted(scenario.mask_names(mask))} 不一致"
        )
        return None

    if kind == "leaf":
        # 处置叶必须得到所有剩余候选支持
        dispositions = {
            scenario.cause(name).disposition for name in node_candidates
        }
        if len(dispositions) != 1:
            errors.append(f"叶节点候选处置不唯一：{sorted(dispositions)}")
            return None
        if node.get("disposition") not in dispositions:
            errors.append("叶节点声明的处置与候选支持的结论不符")
            return None
        supporters = set(node.get("supporters", []))
        if supporters != node_candidates:
            errors.append("叶节点 supporters 必须恰好等于全部剩余候选")
            return None
        return spent

    if kind != "query":
        errors.append(f"未知树节点类型：{kind!r}")
        return None

    field_name = node.get("field")
    try:
        fi = scenario.field_index[field_name]
    except KeyError:
        errors.append(f"树查询了不存在的字段 {field_name!r}")
        return None
    fld = scenario.fields[fi]

    # 未读过
    if any(f == fi for f, _ in facts):
        errors.append(f"字段 {field_name} 在同一条路径上被重复查询")
        return None
    # 许可覆盖
    for ci, cause in enumerate(scenario.causes):
        if mask & (1 << ci) and cause.name not in fld.allowed_for:
            errors.append(
                f"查询 {field_name} 未在候选原因 {cause.name} 下获准"
            )
            return None
    # 可用性门
    facts_by_name = {
        scenario.fields[f].name: OUTCOMES[oi] for f, oi in facts
    }
    if not scenario.gate_satisfied(fld, facts_by_name):
        errors.append(f"查询 {field_name} 时可用性门未满足")
        return None

    branches = node.get("branches", {})
    if set(branches) - set(OUTCOMES):
        errors.append(f"字段 {field_name} 出现非法观察分支")
        return None

    worst: int | None = None
    covered = 0
    for outcome, child in branches.items():
        sub = 0
        for ci, cause in enumerate(scenario.causes):
            if (mask & (1 << ci)) and (
                fld.observations[cause.name] == outcome
            ):
                sub |= 1 << ci
        if sub == 0:
            errors.append(
                f"字段 {field_name} 的 {outcome} 分支在当前候选下不可能出现"
            )
            return None
        covered |= sub
        sub_worst = _verify_tree(
            scenario,
            child,
            sub,
            frozenset(facts | {(fi, OUTCOMES.index(outcome))}),
            spent + fld.cost,
            errors,
        )
        if sub_worst is None:
            return None
        worst = sub_worst if worst is None else max(worst, sub_worst)
    if covered != mask:
        errors.append(f"字段 {field_name} 的分支未覆盖全部候选原因")
        return None
    return worst


def verify_file(cert_path: str | Path) -> VerificationReport:
    cert = json.loads(Path(cert_path).read_text(encoding="utf-8"))
    return verify_certificate(cert)
