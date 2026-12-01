"""DP 规划器语义测试：许可覆盖、unknown 交集、可用性门、不可行性、最坏代价。"""

import unittest

from isoplanner.model import (
    FALSE,
    TRUE,
    UNKNOWN,
    Cause,
    Field,
    GateClause,
    Scenario,
)
from isoplanner.planner import INF, Planner, solve_scenario
from isoplanner.scenarios import handcrafted_scenarios


class HandcraftedOptimumTests(unittest.TestCase):
    def test_known_optima(self) -> None:
        expected = {
            "handcrafted_A_split_and_dispose": 5,
            "handcrafted_B_unknown_intersection": 2,
            "handcrafted_C_gated_fields": 2,
        }
        for scenario in handcrafted_scenarios():
            with self.subTest(scenario=scenario.name):
                result = solve_scenario(scenario)
                self.assertTrue(result.feasible)
                self.assertEqual(result.optimum, expected[scenario.name])
                self.assertIsNotNone(result.tree)


class InfeasibleTests(unittest.TestCase):
    def test_permission_gap_makes_root_infeasible(self) -> None:
        # 两个原因处置不同；唯一字段只对 C1 获准，根状态下不是合法查询
        scenario = Scenario.build(
            "infeasible_perm",
            [Cause("C1", "d1"), Cause("C2", "d2")],
            [
                Field(
                    "F1",
                    cost=3,
                    observations={"C1": TRUE, "C2": FALSE},
                    allowed_for=frozenset({"C1"}),
                )
            ],
        )
        result = solve_scenario(scenario)
        self.assertFalse(result.feasible)
        self.assertEqual(result.optimum, INF)
        self.assertIsNone(result.tree)
        self.assertGreaterEqual(result.stats["infeasible_states"], 1)


class UnknownIntersectionTests(unittest.TestCase):
    def test_unknown_keeps_only_compatible_candidates(self) -> None:
        # F1: C1=true；C2/C3=unknown，且 C2/C3 同处置 -> unknown 分支即叶
        scenario = Scenario.build(
            "unknown_intersect",
            [Cause("C1", "d1"), Cause("C2", "d2"), Cause("C3", "d2")],
            [
                Field(
                    "F1",
                    cost=4,
                    observations={
                        "C1": TRUE, "C2": UNKNOWN, "C3": UNKNOWN,
                    },
                    allowed_for=frozenset({"C1", "C2", "C3"}),
                )
            ],
        )
        result = solve_scenario(scenario)
        self.assertTrue(result.feasible)
        self.assertEqual(result.optimum, 4)
        branches = result.tree["branches"]
        self.assertEqual(
            set(branches["unknown"]["candidates"]), {"C2", "C3"}
        )
        self.assertEqual(branches["unknown"]["disposition"], "d2")
        self.assertEqual(branches["true"]["candidates"], ["C1"])
        self.assertNotIn("false", branches)  # 该分支不可达，不应出现


class GatedFieldTests(unittest.TestCase):
    def test_gated_field_illegal_until_observed(self) -> None:
        scenario = Scenario.build(
            "gated",
            [Cause("C1", "d1"), Cause("C2", "d2"), Cause("C3", "d3")],
            [
                Field(
                    "F1",
                    cost=2,
                    observations={"C1": TRUE, "C2": FALSE, "C3": FALSE},
                    allowed_for=frozenset({"C1", "C2", "C3"}),
                ),
                Field(
                    "F2",
                    cost=6,
                    observations={"C1": FALSE, "C2": TRUE, "C3": FALSE},
                    allowed_for=frozenset({"C1", "C2", "C3"}),
                    gates=(GateClause("F1", "eq", FALSE),),
                ),
            ],
        )
        planner = Planner(scenario)
        root_mask = scenario.all_causes_mask()
        # 根状态（无事实）下 F2 因门未满足而非法，只有 F1
        self.assertEqual(planner.legal_moves(root_mask, ()), [0])

        result = solve_scenario(scenario)
        self.assertTrue(result.feasible)
        # F1=false 后候选 {C2,C3}，仍需 F2 区分；最坏路径 2+6=8
        self.assertEqual(result.optimum, 8)
        false_node = result.tree["branches"]["false"]
        self.assertEqual(false_node["field"], "F2")


class WorstCaseCostTests(unittest.TestCase):
    def test_clean_expensive_split_beats_no_split_cheap(self) -> None:
        scenario = Scenario.build(
            "worstcase",
            [Cause("C1", "d1"), Cause("C2", "d2")],
            [
                # 便宜但不分叉：两原因观察相同，无法区分
                Field(
                    "F_noise",
                    cost=2,
                    observations={"C1": TRUE, "C2": TRUE},
                    allowed_for=frozenset({"C1", "C2"}),
                ),
                # 贵但一次干净分开
                Field(
                    "F_clean",
                    cost=10,
                    observations={"C1": TRUE, "C2": FALSE},
                    allowed_for=frozenset({"C1", "C2"}),
                ),
            ],
        )
        result = solve_scenario(scenario)
        self.assertTrue(result.feasible)
        self.assertEqual(result.optimum, 10)
        self.assertEqual(result.tree["field"], "F_clean")

    def test_zero_cost_query_allowed(self) -> None:
        scenario = Scenario.build(
            "zero",
            [Cause("C1", "d1"), Cause("C2", "d2")],
            [
                Field(
                    "F0",
                    cost=0,
                    observations={"C1": TRUE, "C2": FALSE},
                    allowed_for=frozenset({"C1", "C2"}),
                )
            ],
        )
        result = solve_scenario(scenario)
        self.assertEqual(result.optimum, 0)
        self.assertTrue(result.tree["kind"], "query")


class GateOpenerRegressionTests(unittest.TestCase):
    def test_non_splitting_query_required_to_open_gate(self) -> None:
        # 反例回归：F_opener 在两个原因下观察相同（不分叉），但只有读过它，
        # 能区分原因的 F_decider 才开放。剪掉非分叉查询会误判为不可行。
        scenario = Scenario.build(
            "gate_opener",
            [Cause("C1", "d1"), Cause("C2", "d2")],
            [
                Field(
                    "F_opener",
                    cost=1,
                    observations={"C1": TRUE, "C2": TRUE},
                    allowed_for=frozenset({"C1", "C2"}),
                ),
                Field(
                    "F_decider",
                    cost=5,
                    observations={"C1": TRUE, "C2": FALSE},
                    allowed_for=frozenset({"C1", "C2"}),
                    gates=(GateClause("F_opener", "eq", TRUE),),
                ),
            ],
        )
        result = solve_scenario(scenario)
        self.assertTrue(result.feasible)
        # 必须先读 F_opener（1）再读 F_decider（5），最坏代价 6
        self.assertEqual(result.optimum, 6)
        self.assertEqual(result.tree["field"], "F_opener")
        # 唯一的 true 分支下接 F_decider
        child = result.tree["branches"]["true"]
        self.assertEqual(child["field"], "F_decider")

        # 暴力枚举必须得到同一最优值
        from isoplanner.enumerate import enumerate_trees

        brute = enumerate_trees(scenario)
        self.assertFalse(brute.truncated)
        self.assertTrue(brute.agrees)
        self.assertEqual(brute.brute_force_optimum, 6)


class StateTableTests(unittest.TestCase):
    def test_table_has_root_and_leaf_rows(self) -> None:
        scenario = handcrafted_scenarios()[0]
        result = solve_scenario(scenario)
        root = next(
            row for row in result.state_table
            if row["state_id"] == result.root_state_id
        )
        self.assertEqual(
            set(root["candidates"]), {c.name for c in scenario.causes}
        )
        self.assertEqual(root["facts"], [])
        leaf_rows = [row for row in result.state_table if row["is_leaf"]]
        self.assertTrue(leaf_rows)
        self.assertTrue(all(row["value"] == 0 for row in leaf_rows))


if __name__ == "__main__":
    unittest.main()
