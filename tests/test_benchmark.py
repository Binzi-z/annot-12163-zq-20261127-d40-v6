"""撤回许可基准与全量 DP 表差异测试。"""

import unittest

from isoplanner.benchmark import (
    StateSnapshot,
    diff_state_tables,
    run_permission_denial_benchmark,
)
from isoplanner.planner import Planner
from isoplanner.scenarios import grouped_scenario, handcrafted_scenarios


class DiffStateTablesTests(unittest.TestCase):
    def test_identical_tables_have_no_diff(self) -> None:
        scenario = handcrafted_scenarios()[0]
        rows = Planner(scenario).solve().state_table
        diff = diff_state_tables(rows, rows)
        self.assertEqual(diff["states_added"], [])
        self.assertEqual(diff["states_removed"], [])
        self.assertEqual(diff["value_changes"], [])
        self.assertEqual(diff["legal_field_changes"], [])

    def test_denial_shrinks_legal_fields(self) -> None:
        scenario = handcrafted_scenarios()[1]  # F3 对 C4 无许可
        base_rows = Planner(scenario).solve().state_table
        derived = scenario.with_denied_permission("F1", "C1")
        d_rows = Planner(derived).solve().state_table
        diff = diff_state_tables(base_rows, d_rows)
        # 至少有一个共同状态的合法字段集合发生变化
        self.assertTrue(diff["legal_field_changes"])
        change = diff["legal_field_changes"][0]
        self.assertNotIn("F1", change["derived_legal"])


class PermissionDenialBenchmarkTests(unittest.TestCase):
    def test_benchmark_structure_and_counts(self) -> None:
        scenario = grouped_scenario(
            n_groups=2, group_size=2, fields_per_group=2, seed=11
        )
        report = run_permission_denial_benchmark(scenario)
        agg = report["aggregate"]
        # 撤回项数等于现存许可总数
        n_permissions = sum(len(f.allowed_for) for f in scenario.fields)
        self.assertEqual(agg["permission_pairs_revoked"], n_permissions)
        self.assertEqual(len(report["denials"]), n_permissions)
        # 每项都带实际搜索节点统计与全量差异
        for denial in report["denials"]:
            self.assertIn("states_visited", denial["stats"])
            self.assertGreaterEqual(denial["stats"]["states_visited"], 1)
            self.assertIn("table_diff_summary", denial)
            self.assertIn("table_diff", denial)

    def test_feasibility_flip_is_recorded(self) -> None:
        # 构造单字段、许可只覆盖一个原因的场景：撤回后根状态必然不可行
        from isoplanner.model import Cause, Field, Scenario

        scenario = Scenario.build(
            "flip",
            [Cause("C1", "d1"), Cause("C2", "d2")],
            [
                Field(
                    "F1",
                    cost=1,
                    observations={"C1": "true", "C2": "false"},
                    allowed_for=frozenset({"C1", "C2"}),
                )
            ],
        )
        report = run_permission_denial_benchmark(scenario)
        # 撤回 C2 对 F1 的许可后，根状态查询不再被全部候选获准
        flips = [d for d in report["denials"] if d["feasibility_flipped"]]
        self.assertTrue(flips)
        flipped = flips[0]
        self.assertIsNone(flipped["derived_optimum"])
        self.assertEqual(flipped["base_optimum"], 1)

    def test_state_snapshot_keying(self) -> None:
        scenario = handcrafted_scenarios()[0]
        rows = Planner(scenario).solve().state_table
        snap = StateSnapshot.from_table(rows)
        self.assertEqual(len(snap), len(rows))
        # 键为 (候选集合, 事实集合)
        key = next(iter(snap))
        self.assertEqual(len(key), 2)
        self.assertIsInstance(key[0], frozenset)
        self.assertIsInstance(key[1], frozenset)


if __name__ == "__main__":
    unittest.main()
