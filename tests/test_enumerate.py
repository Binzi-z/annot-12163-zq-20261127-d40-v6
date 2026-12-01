"""短树/短时序全枚举测试。"""

import unittest

from isoplanner.enumerate import (
    DEFAULT_TREE_CAP,
    enumerate_short_timelines,
    enumerate_trees,
)
from isoplanner.runtime import IdempotentEngine, NaiveEngine
from isoplanner.scenarios import handcrafted_scenarios


class TreeEnumerationTests(unittest.TestCase):
    def test_brute_force_matches_dp(self) -> None:
        for scenario in handcrafted_scenarios():
            with self.subTest(scenario=scenario.name):
                res = enumerate_trees(scenario)
                self.assertFalse(res.truncated)
                self.assertTrue(res.agrees)
                self.assertIsNotNone(res.brute_force_optimum)
                self.assertGreater(res.complete_tree_count, 0)

    def test_cap_is_honored(self) -> None:
        # cap=1 必然截断，且截断时不宣称与 DP 一致
        res = enumerate_trees(handcrafted_scenarios()[0], cap=1)
        self.assertTrue(res.truncated)
        self.assertFalse(res.agrees)
        self.assertLessEqual(res.complete_tree_count, DEFAULT_TREE_CAP)


class TimelineEnumerationTests(unittest.TestCase):
    def test_invariant_holds_and_evidence_exists(self) -> None:
        report = enumerate_short_timelines(max_len=4)
        self.assertTrue(report["invariant_holds"])
        self.assertEqual(report["invariant_violations"], [])
        self.assertEqual(
            report["idempotent_sequences"], report["naive_sequences"]
        )
        self.assertGreater(report["saved_fetch_case_count"], 0)
        self.assertTrue(report["replay_evidence"])

    def test_replay_does_not_refetch_but_naive_does(self) -> None:
        fields = {"F1": {"value": "v", "owner": "C1"}}
        perms = {"C1": {"F1"}}
        seq = [
            ("checkout", ("F1", "C1", "k1")),
            ("lose", ("F1", "C1", "k1")),
            ("checkout_retry", ("F1", "C1", "k1")),
        ]
        idem = IdempotentEngine(
            fields={k: dict(v) for k, v in fields.items()},
            permissions={k: set(v) for k, v in perms.items()},
        )
        naive = NaiveEngine(
            fields={k: dict(v) for k, v in fields.items()},
            permissions={k: set(v) for k, v in perms.items()},
        )
        for op in seq:
            name, args = op
            if name == "lose":
                idem.lose_response(*args)
                naive.lose_response(*args)
            else:
                idem.checkout(*args)
                naive.checkout(*args)
        self.assertEqual(idem.ledger.count("field_fetch"), 1)
        self.assertEqual(naive.ledger.count("field_fetch"), 2)
        # 重放命中缓存，返回相同值
        replay = idem.checkout("F1", "C1", "k1")
        self.assertTrue(replay.ok)
        self.assertEqual(idem.ledger.count("field_fetch"), 1)


if __name__ == "__main__":
    unittest.main()
