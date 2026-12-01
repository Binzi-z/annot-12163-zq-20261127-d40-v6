"""小规模全枚举：短树与短时序的独立暴力枚举。

两类枚举互为对照：

1. :func:`enumerate_trees` —— 不使用记忆化 DP，直接递归枚举 *全部* 完整
   合法复询树（合法查询判定在此独立重写，只依赖 :mod:`isoplanner.model`），
   逐棵计算最坏路径代价，取最小值与规划器 DP 的最优值对照；
2. 短时序枚举复用 :mod:`isoplanner.runtime` 中的幂等/朴素引擎，对照
   “已记账但响应丢失 + 重放”下两种引擎的取字段次数。

全枚举只在小问题（字段数少、树数量有界）上运行，并带显式数量上限，
超出时返回 ``truncated=True`` 而不是静默截断。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .model import OUTCOMES, Scenario
from .planner import solve_scenario
from .runtime import (
    IdempotentEngine,
    NaiveEngine,
    enumerate_timelines,
    idempotency_invariant_cases,
)

#: 全枚举树数量的硬上限，防止小问题上意外组合爆炸
DEFAULT_TREE_CAP = 20_000


@dataclass
class TreeEnumerationResult:
    scenario_name: str
    complete_tree_count: int
    truncated: bool
    brute_force_optimum: int | None        # None = 不存在完整合法树
    dp_optimum: int | None
    agrees: bool
    min_cost_tree: dict[str, Any] | None
    sample_trees: list[dict[str, Any]] = field(default_factory=list)


def _legal_field_names(
    scenario: Scenario, mask: int, facts: dict[str, str], read: set[str]
) -> list[str]:
    """独立于 planner 的合法查询判定。"""
    moves: list[str] = []
    for fld in scenario.fields:
        if fld.name in read:
            continue
        # 许可覆盖：每个尚可行原因都获准
        for ci, cause in enumerate(scenario.causes):
            if mask & (1 << ci) and cause.name not in fld.allowed_for:
                break
        else:
            # 可用性门
            if fld.gates:
                if not scenario.gate_satisfied(fld, facts):
                    continue
            elif not scenario.initial_available:
                continue
            moves.append(fld.name)
    return moves


def _unanimous(scenario: Scenario, mask: int) -> str | None:
    verdict: str | None = None
    for ci, cause in enumerate(scenario.causes):
        if mask & (1 << ci):
            if verdict is None:
                verdict = cause.disposition
            elif verdict != cause.disposition:
                return None
    return verdict


def _sub_masks(scenario: Scenario, mask: int, field_name: str) -> dict[str, int]:
    fld = scenario.field(field_name)
    parts: dict[str, int] = {}
    for outcome in OUTCOMES:
        sub = 0
        for ci, cause in enumerate(scenario.causes):
            if (mask & (1 << ci)) and fld.observations[cause.name] == outcome:
                sub |= 1 << ci
        if sub:
            parts[outcome] = sub
    return parts


def enumerate_trees(
    scenario: Scenario,
    cap: int = DEFAULT_TREE_CAP,
    sample_size: int = 5,
) -> TreeEnumerationResult:
    """暴力枚举全部完整合法复询树，并与 DP 最优值对照。

    递归函数返回当前状态下的全部完整子树 ``{"tree", "worst_cost"}``，
    父节点对各分支子树做局部笛卡尔积，每棵组合树的最坏代价独立计算。
    """
    dp_result = solve_scenario(scenario)
    dp_optimum = dp_result.optimum if dp_result.feasible else None
    truncated = False

    def recurse(
        mask: int, facts: dict[str, str], read: set[str], spent: int
    ) -> list[dict[str, Any]]:
        nonlocal truncated
        verdict = _unanimous(scenario, mask)
        if verdict is not None:
            return [
                {
                    "tree": {
                        "kind": "leaf",
                        "candidates": scenario.mask_names(mask),
                        "disposition": verdict,
                    },
                    "worst_cost": spent,
                }
            ]

        moves = _legal_field_names(scenario, mask, facts, read)
        all_trees: list[dict[str, Any]] = []
        for field_name in moves:
            if len(all_trees) >= cap:
                truncated = True
                break
            fld = scenario.field(field_name)
            parts = _sub_masks(scenario, mask, field_name)
            # 不分叉的查询也保留：它可能是后续可用性门的必要前置。
            branch_options: dict[str, list[dict[str, Any]]] = {}
            feasible = True
            for outcome, sub in parts.items():
                options = recurse(
                    sub,
                    {**facts, field_name: outcome},
                    read | {field_name},
                    spent + fld.cost,
                )
                if not options:
                    feasible = False
                    break
                branch_options[outcome] = options
            if not feasible:
                continue

            # 局部分支笛卡尔积
            outcomes = list(branch_options)

            def combine(idx: int, picked: dict[str, dict[str, Any]]) -> None:
                if len(all_trees) >= cap:
                    truncated = True
                    return
                if idx == len(outcomes):
                    worst = spent + fld.cost + max(
                        option["worst_cost"] - (spent + fld.cost)
                        for option in picked.values()
                    )
                    all_trees.append(
                        {
                            "tree": {
                                "kind": "query",
                                "field": field_name,
                                "cost": fld.cost,
                                "candidates": scenario.mask_names(mask),
                                "branches": {
                                    o_name: picked[o_name]["tree"]
                                    for o_name in outcomes
                                },
                            },
                            "worst_cost": worst,
                        }
                    )
                    return
                o_name = outcomes[idx]
                for option in branch_options[o_name]:
                    picked[o_name] = option
                    combine(idx + 1, picked)
                    if len(all_trees) >= cap:
                        truncated = True
                        return

            combine(0, {})

        return all_trees

    complete = recurse(scenario.all_causes_mask(), {}, set(), 0)

    if complete and not truncated:
        best = min(complete, key=lambda row: row["worst_cost"])
        brute_optimum: int | None = best["worst_cost"]
        min_tree = best
    elif complete:
        # 截断时仍报告已见最小值，但标记 truncated，不宣称全局最优
        best = min(complete, key=lambda row: row["worst_cost"])
        brute_optimum = best["worst_cost"]
        min_tree = best
    else:
        brute_optimum = None
        min_tree = None

    agrees = (not truncated) and brute_optimum == dp_optimum
    return TreeEnumerationResult(
        scenario_name=scenario.name,
        complete_tree_count=len(complete),
        truncated=truncated,
        brute_force_optimum=brute_optimum,
        dp_optimum=dp_optimum,
        agrees=agrees,
        min_cost_tree=min_tree,
        sample_trees=complete[:sample_size],
    )


def enumerate_short_timelines(max_len: int = 4) -> dict[str, Any]:
    """短时序全枚举：两种引擎的全部序列与幂等不变量对照。"""
    idem_rows = enumerate_timelines(IdempotentEngine, max_len)
    naive_rows = enumerate_timelines(NaiveEngine, max_len)
    invariant_cases = idempotency_invariant_cases(max_len)

    # 全局断言：任何序列下幂等引擎的 field_fetch 次数都不超过朴素引擎
    naive_by_ops = {tuple(r["ops"]): r for r in naive_rows}
    violations = []
    for row in idem_rows:
        other = naive_by_ops[tuple(row["ops"])]
        if row["field_fetch_count"] > other["field_fetch_count"]:
            violations.append(row["ops"])

    # 短时序中“重放不新增取字段”的直接证据：含 lose 且含同键重试的序列
    replay_evidence = [
        {
            "ops": row["ops"],
            "field_fetch_count": row["field_fetch_count"],
            "checkout_count": row["checkout_count"],
        }
        for row in idem_rows
        if any("lose" in op for op in row["ops"])
        and any("retry" in op for op in row["ops"])
    ][:10]

    return {
        "max_len": max_len,
        "idempotent_sequences": len(idem_rows),
        "naive_sequences": len(naive_rows),
        "invariant_violations": violations,
        "invariant_holds": not violations,
        "saved_fetch_cases": invariant_cases[:20],
        "saved_fetch_case_count": len(invariant_cases),
        "replay_evidence": replay_evidence,
    }
