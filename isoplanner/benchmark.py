"""撤回单项许可的搜索节点统计与全量 DP 表参考差异。

对基准场景逐项撤回 ``(字段, 原因)`` 许可，每次重新求解并：

1. 统计 *实际搜索节点*：记忆化访问状态数、评估的合法动作数、转移数；
2. 记录可行性翻转与最优最坏代价变化；
3. 做 *全量参考差异*：把基准与派生场景的完整 DP 表规范成
   ``(候选集合, 观察事实集合) -> (值, 合法字段)`` 后逐状态比对，
   报告新增/消失状态与共同状态上的值变化。

全程纯本地计算，结果可序列化复核。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .model import Scenario
from .planner import Planner


@dataclass
class StateSnapshot:
    """单个 DP 状态的规范快照，用于全量表差异比对。"""

    candidates: frozenset[str]
    facts: frozenset[tuple[str, str]]
    value: int | None
    legal_fields: frozenset[str]
    chosen_field: str | None
    is_leaf: bool

    @staticmethod
    def from_table(rows: list[dict[str, Any]]) -> dict[tuple, "StateSnapshot"]:
        snap: dict[tuple, StateSnapshot] = {}
        for row in rows:
            key = (
                frozenset(row["candidates"]),
                frozenset(
                    (f["field"], f["outcome"]) for f in row.get("facts", [])
                ),
            )
            snap[key] = StateSnapshot(
                candidates=frozenset(row["candidates"]),
                facts=frozenset(
                    (f["field"], f["outcome"]) for f in row.get("facts", [])
                ),
                value=row["value"],
                legal_fields=frozenset(row.get("legal_fields", [])),
                chosen_field=row.get("chosen_field"),
                is_leaf=bool(row.get("is_leaf")),
            )
        return snap


def diff_state_tables(
    base_rows: list[dict[str, Any]],
    derived_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """全量 DP 表差异：新增/消失状态、共同状态值与合法动作变化。"""
    base = StateSnapshot.from_table(base_rows)
    derived = StateSnapshot.from_table(derived_rows)
    base_keys = set(base)
    derived_keys = set(derived)

    added = sorted(
        (
            {
                "candidates": sorted(k[0]),
                "facts": sorted(k[1]),
                "value": derived[k].value,
            }
            for k in derived_keys - base_keys
        ),
        key=lambda r: (r["candidates"], r["facts"]),
    )
    removed = sorted(
        (
            {
                "candidates": sorted(k[0]),
                "facts": sorted(k[1]),
                "value": base[k].value,
            }
            for k in base_keys - derived_keys
        ),
        key=lambda r: (r["candidates"], r["facts"]),
    )
    value_changes: list[dict[str, Any]] = []
    legal_changes: list[dict[str, Any]] = []
    for key in sorted(base_keys & derived_keys):
        b, d = base[key], derived[key]
        if b.value != d.value:
            value_changes.append(
                {
                    "candidates": sorted(key[0]),
                    "facts": sorted(key[1]),
                    "base_value": b.value,
                    "derived_value": d.value,
                }
            )
        if b.legal_fields != d.legal_fields:
            legal_changes.append(
                {
                    "candidates": sorted(key[0]),
                    "facts": sorted(key[1]),
                    "base_legal": sorted(b.legal_fields),
                    "derived_legal": sorted(d.legal_fields),
                }
            )
    return {
        "base_state_count": len(base),
        "derived_state_count": len(derived),
        "states_added": added,
        "states_removed": removed,
        "value_changes": value_changes,
        "legal_field_changes": legal_changes,
    }


@dataclass
class DenialResult:
    field: str
    cause: str
    effective: bool
    base_optimum: int | None
    derived_optimum: int | None
    feasibility_flipped: bool
    optimum_delta: int | None
    stats: dict[str, int]
    table_diff_summary: dict[str, Any]
    table_diff: dict[str, Any] = field(repr=False)


def run_permission_denial_benchmark(
    scenario: Scenario,
    include_full_diff: bool = True,
) -> dict[str, Any]:
    """撤回每一项现存许可，统计搜索节点与全量参考差异。"""
    base_planner = Planner(scenario)
    base_result = base_planner.solve()
    base_optimum = base_result.optimum if base_result.feasible else None

    denials: list[DenialResult] = []
    # 只撤回真实存在的许可（空撤回无信息量，单独计数）
    pairs = [
        (fld.name, cause_name)
        for fld in scenario.fields
        for cause_name in sorted(fld.allowed_for)
    ]
    empty_denials = 0
    for fld in scenario.fields:
        for cause in scenario.causes:
            if cause.name not in fld.allowed_for:
                empty_denials += 1

    for field_name, cause_name in pairs:
        derived = scenario.with_denied_permission(field_name, cause_name)
        d_result = Planner(derived).solve()
        d_optimum = d_result.optimum if d_result.feasible else None

        feasibility_flipped = base_result.feasible != d_result.feasible
        if base_optimum is not None and d_optimum is not None:
            optimum_delta: int | None = d_optimum - base_optimum
        else:
            optimum_delta = None
        effective = (
            feasibility_flipped
            or optimum_delta not in (None, 0)
            or d_result.stats != base_result.stats
        )

        table_diff = diff_state_tables(
            base_result.state_table, d_result.state_table
        )
        summary = {
            "base_state_count": table_diff["base_state_count"],
            "derived_state_count": table_diff["derived_state_count"],
            "states_added": len(table_diff["states_added"]),
            "states_removed": len(table_diff["states_removed"]),
            "value_changes": len(table_diff["value_changes"]),
            "legal_field_changes": len(table_diff["legal_field_changes"]),
        }
        denials.append(
            DenialResult(
                field=field_name,
                cause=cause_name,
                effective=effective,
                base_optimum=base_optimum,
                derived_optimum=d_optimum,
                feasibility_flipped=feasibility_flipped,
                optimum_delta=optimum_delta,
                stats=d_result.stats,
                table_diff_summary=summary,
                table_diff=table_diff if include_full_diff else {},
            )
        )

    aggregate = {
        "permission_pairs_revoked": len(pairs),
        "empty_denials_skipped": empty_denials,
        "effective_denials": sum(1 for d in denials if d.effective),
        "feasibility_flips": sum(1 for d in denials if d.feasibility_flipped),
        "total_search_states_across_runs": sum(
            d.stats["states_visited"] for d in denials
        ),
        "max_states_visited": max(
            (d.stats["states_visited"] for d in denials), default=0
        ),
        "max_legal_moves_evaluated": max(
            (d.stats["legal_moves_evaluated"] for d in denials), default=0
        ),
    }
    return {
        "scenario": scenario.name,
        "description": scenario.description,
        "base": {
            "feasible": base_result.feasible,
            "optimum": base_optimum,
            "stats": base_result.stats,
            "state_count": len(base_result.state_table),
        },
        "aggregate": aggregate,
        "denials": [asdict(d) for d in denials],
    }
