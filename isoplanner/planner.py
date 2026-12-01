"""最坏代价最优复询树的记忆化动态规划。

状态空间
========
DP 状态 ``(S, facts)``：

* ``S``     —— 尚可行原因的位掩码（每个原因一位）；
* ``facts`` —— 已观察事实的元组，元素为 ``(字段下标, 观察值下标)``，
  按字段下标排序，因此同一事实集合有唯一表示。

合法查询（题面“一次查询要在所有尚可行的原因下都获准”）
======================================================
字段 ``f`` 在状态 ``(S, facts)`` 下是合法查询，当且仅当：

1. ``f`` 尚未读取（重试不产生新查询，见 :mod:`isoplanner.runtime`）；
2. 许可覆盖：``S`` 中的每个原因都在 ``f.allowed_for`` 内；
3. 可用性：无门字段在 ``initial_available`` 下默认可读；带门字段的
   全部门判定都被 ``facts`` 满足（门可由上一条观察共同决定）。

转移与 unknown 语义
===================
查询字段 ``f`` 后按观察值划分候选：分支 ``o`` 保留
``S`` 中在 ``f`` 下观察为 ``o`` 的原因。``unknown`` 与 true/false 一样
只是一个观察值——分支候选天然与“此前全部观察 + 本次 unknown”同时相容，
不会重置任何历史事实。

终止与最坏代价
==============
* 候选为空的状态不可达，值为 ``INF``（一旦某查询会产生空分支即非法）；
* 候选原因的处置结论完全一致时，状态是处置叶，值为 0；
* 否则取 ``min_f (cost(f) + max_o V(子状态))``。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from .model import OUTCOMES, Scenario

#: 不可行标记（任何合法树的真实代价都远小于它）
INF = 1 << 62


@dataclass(frozen=True)
class SolveResult:
    """一次求解的完整结果。"""

    scenario_name: str
    feasible: bool
    optimum: int                     # 最优最坏代价；不可行时为 INF
    tree: dict[str, Any] | None      # 可序列化的复询树
    root_state_id: int
    state_table: list[dict[str, Any]]   # 全量 DP 表（可独立复核）
    stats: dict[str, int]            # 实际搜索节点等统计


class Planner:
    """场景上的记忆化 DP 求解器。"""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        n_causes = len(scenario.causes)
        n_fields = len(scenario.fields)
        self.n_causes = n_causes
        self.n_fields = n_fields

        # ---- 预计算：许可位掩码、观察位掩码、处置 ----
        self.allowed_mask: list[int] = [0] * n_fields
        # outcome_masks[f][o] = 在字段 f 下观察为 o 的原因位掩码
        self.outcome_masks: list[list[int]] = [
            [0, 0, 0] for _ in range(n_fields)
        ]
        self.costs: list[int] = [0] * n_fields
        for fi, f in enumerate(scenario.fields):
            self.costs[fi] = f.cost
            for cause_name in f.allowed_for:
                self.allowed_mask[fi] |= 1 << scenario.cause_index[cause_name]
            for ci, cause in enumerate(scenario.causes):
                outcome = f.observations[cause.name]
                oi = OUTCOMES.index(outcome)
                self.outcome_masks[fi][oi] |= 1 << ci

        self.dispositions = [c.disposition for c in scenario.causes]

        # ---- 记忆化存储 ----
        self._value: dict[tuple[int, tuple[tuple[int, int], ...]], int] = {}
        self._choice: dict[
            tuple[int, tuple[tuple[int, int], ...]], int
        ] = {}
        self._state_id: dict[tuple[int, tuple[tuple[int, int], ...]], int] = {}
        self._order: list[tuple[int, tuple[tuple[int, int], ...]]] = []

        # ---- 统计 ----
        self.leaf_states = 0
        self.infeasible_states = 0
        self.legal_moves_evaluated = 0
        self.transitions_taken = 0

    # ------------------------------------------------------------------
    # 状态工具
    # ------------------------------------------------------------------
    def _facts_to_dict(
        self, facts: tuple[tuple[int, int], ...]
    ) -> dict[str, str]:
        return {
            self.scenario.fields[fi].name: OUTCOMES[oi] for fi, oi in facts
        }

    def _unanimous_disposition(self, mask: int) -> str | None:
        """候选原因是否支持同一个处置结论；是则返回该结论。"""
        verdict: str | None = None
        m = mask
        while m:
            low = m & -m
            ci = low.bit_length() - 1
            d = self.dispositions[ci]
            if verdict is None:
                verdict = d
            elif verdict != d:
                return None
            m ^= low
        return verdict

    def legal_moves(
        self, mask: int, facts: tuple[tuple[int, int], ...]
    ) -> list[int]:
        """返回当前状态下全部合法查询的字段下标。"""
        read = {fi for fi, _ in facts}
        facts_dict = self._facts_to_dict(facts)
        moves: list[int] = []
        for fi, f in enumerate(self.scenario.fields):
            if fi in read:
                continue
            # 许可覆盖：所有尚可行原因都获准
            if (mask & self.allowed_mask[fi]) != mask:
                continue
            # 可用性门
            if f.gates:
                if not self.scenario.gate_satisfied(f, facts_dict):
                    continue
            elif not self.scenario.initial_available:
                continue
            moves.append(fi)
        return moves

    def partition(
        self, mask: int, fi: int
    ) -> list[tuple[int, int]]:
        """查询字段 fi 后的 (观察下标, 子候选掩码) 列表，只含非空分支。"""
        result: list[tuple[int, int]] = []
        for oi in range(3):
            sub = mask & self.outcome_masks[fi][oi]
            if sub:
                result.append((oi, sub))
        return result

    # ------------------------------------------------------------------
    # DP 本体
    # ------------------------------------------------------------------
    def solve(self) -> SolveResult:
        root = self.scenario.all_causes_mask()
        root_facts: tuple[tuple[int, int], ...] = ()
        # 深度上界：每个字段至多读取一次
        sys.setrecursionlimit(10_000 + 4 * (self.n_fields + self.n_causes))
        optimum = self._eval(root, root_facts)
        feasible = optimum < INF
        tree = self._build_tree(root, root_facts) if feasible else None

        table = self._build_state_table()
        stats = {
            "states_visited": len(self._order),
            "leaf_states": self.leaf_states,
            "infeasible_states": self.infeasible_states,
            "legal_moves_evaluated": self.legal_moves_evaluated,
            "transitions_taken": self.transitions_taken,
        }
        return SolveResult(
            scenario_name=self.scenario.name,
            feasible=feasible,
            optimum=optimum if feasible else INF,
            tree=tree,
            root_state_id=self._state_id[(root, root_facts)],
            state_table=table,
            stats=stats,
        )

    def _register(
        self, key: tuple[int, tuple[tuple[int, int], ...]]
    ) -> int:
        sid = self._state_id.get(key)
        if sid is None:
            sid = len(self._order)
            self._state_id[key] = sid
            self._order.append(key)
        return sid

    def _eval(
        self, mask: int, facts: tuple[tuple[int, int], ...]
    ) -> int:
        key = (mask, facts)
        if key in self._value:
            return self._value[key]
        self._register(key)

        # 空候选：不可达状态
        if mask == 0:
            self.infeasible_states += 1
            self._value[key] = INF
            return INF

        # 处置叶：剩余候选支持同一结论
        verdict = self._unanimous_disposition(mask)
        if verdict is not None:
            self.leaf_states += 1
            self._value[key] = 0
            self._choice[key] = -1
            return 0

        best = INF
        best_field = -1
        for fi in self.legal_moves(mask, facts):
            self.legal_moves_evaluated += 1
            parts = self.partition(mask, fi)
            # 注意：不能因“只有一个非空分支（不分叉）”而跳过该查询——
            # 它虽不收窄候选，却可能通过新增已观察事实打开后续字段的可用性门。
            # 终止性由“每字段每条路径至多读一次”保证（facts 单调增长）。
            worst = self.costs[fi]
            ok = True
            for oi, sub in parts:
                child_facts = tuple(sorted(facts + ((fi, oi),)))
                child_val = self._eval(sub, child_facts)
                self.transitions_taken += 1
                if child_val >= INF:
                    ok = False
                    break
                cand = self.costs[fi] + child_val
                if cand > worst:
                    worst = cand
            if ok and worst < best:
                best = worst
                best_field = fi

        if best_field < 0:
            self.infeasible_states += 1
            best = INF
        self._value[key] = best
        self._choice[key] = best_field
        return best

    # ------------------------------------------------------------------
    # 复询树与全量表
    # ------------------------------------------------------------------
    def _build_tree(
        self, mask: int, facts: tuple[tuple[int, int], ...]
    ) -> dict[str, Any]:
        key = (mask, facts)
        sid = self._state_id[key]
        verdict = self._unanimous_disposition(mask)
        if verdict is not None:
            return {
                "kind": "leaf",
                "state_id": sid,
                "candidates": self.scenario.mask_names(mask),
                "disposition": verdict,
                "supporters": self.scenario.mask_names(mask),
            }
        fi = self._choice[key]
        if fi < 0:
            return {
                "kind": "dead_end",
                "state_id": sid,
                "candidates": self.scenario.mask_names(mask),
            }
        branches: dict[str, Any] = {}
        for oi, sub in self.partition(mask, fi):
            child_facts = tuple(sorted(facts + ((fi, oi),)))
            branches[OUTCOMES[oi]] = self._build_tree(sub, child_facts)
        return {
            "kind": "query",
            "state_id": sid,
            "field": self.scenario.fields[fi].name,
            "cost": self.costs[fi],
            "candidates": self.scenario.mask_names(mask),
            "branches": branches,
        }

    def _build_state_table(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for sid, key in enumerate(self._order):
            mask, facts = key
            fi = self._choice.get(key, -2)
            value = self._value[key]
            moves = self.legal_moves(mask, facts)
            move_evals: list[dict[str, Any]] = []
            if fi != -1 and value < INF:
                # 仅为最优选择记录完整分支值，验证器会独立重算全部动作
                parts = self.partition(mask, fi)
                branch_values: dict[str, int] = {}
                for oi, sub in parts:
                    child_facts = tuple(sorted(facts + ((fi, oi),)))
                    branch_values[OUTCOMES[oi]] = self._value[
                        (sub, child_facts)
                    ]
                move_evals.append(
                    {
                        "field": self.scenario.fields[fi].name,
                        "branch_values": branch_values,
                        "worst_case": self.costs[fi]
                        + max(branch_values.values()),
                    }
                )
            rows.append(
                {
                    "state_id": sid,
                    "candidates": self.scenario.mask_names(mask),
                    "facts": [
                        {
                            "field": self.scenario.fields[fi2].name,
                            "outcome": OUTCOMES[oi],
                        }
                        for fi2, oi in facts
                    ],
                    "legal_fields": [
                        self.scenario.fields[m].name for m in moves
                    ],
                    "is_leaf": self._unanimous_disposition(mask) is not None,
                    "chosen_field": (
                        self.scenario.fields[fi].name if fi >= 0 else None
                    ),
                    "value": value if value < INF else None,
                    "infeasible": value >= INF,
                    "chosen_move_detail": move_evals,
                }
            )
        return rows


def solve_scenario(scenario: Scenario) -> SolveResult:
    """便捷入口：求解一个场景。"""
    return Planner(scenario).solve()
