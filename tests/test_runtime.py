"""双进程屏障运行时测试（真实 spawn 两个本地进程）。"""

import json
import tempfile
import unittest
from pathlib import Path

from isoplanner.runtime import (
    IdempotentEngine,
    NaiveEngine,
    run_barrier_demo,
)


class EngineUnitTests(unittest.TestCase):
    def test_revoke_blocks_checkout(self) -> None:
        engine = IdempotentEngine(
            fields={"F1": {"value": "v"}},
            permissions={"C1": {"F1"}},
        )
        self.assertTrue(engine.checkout("F1", "C1", "k").ok)
        engine.revoke("F1", "C1")
        # 已签出状态下重复请求走幂等缓存仍然成功；先归还再验证许可
        engine.checkin("F1", "C1")
        again = engine.checkout("F1", "C1", "k2")
        self.assertFalse(again.ok)
        self.assertEqual(again.reason, "permission_denied")

    def test_naive_refetches_on_retry(self) -> None:
        engine = NaiveEngine(
            fields={"F1": {"value": "v"}},
            permissions={"C1": {"F1"}},
        )
        engine.checkout("F1", "C1", "k")
        engine.checkout("F1", "C1", "k")
        self.assertEqual(engine.ledger.count("field_fetch"), 2)

    def test_checkin_requires_holder(self) -> None:
        engine = IdempotentEngine(
            fields={"F1": {"value": "v"}},
            permissions={"C1": {"F1"}},
        )
        bad = engine.checkin("F1", "C1")
        self.assertFalse(bad.ok)
        self.assertEqual(bad.reason, "not_holder")


class BarrierProcessTests(unittest.TestCase):
    def test_two_process_demo_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_barrier_demo(Path(tmp), timeout=30)
        # 两个真实进程都正常结束（异常退出会在 run_barrier_demo 内抛出）
        self.assertEqual(report["script_steps"], 14)
        self.assertTrue(
            all(a["passed"] for a in report["assertions"]),
            report["assertions"],
        )
        summary = report["summary"]
        # 核心结论：决定树重试不新增字段读取
        self.assertEqual(summary["field_fetch_count"], 2)
        self.assertEqual(summary["revoke_count"], 1)
        self.assertEqual(summary["response_lost_count"], 1)
        self.assertEqual(summary["checked_out"], {})

    def test_ledger_persisted_to_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = run_barrier_demo(Path(tmp), timeout=30)
            on_disk = [
                json.loads(line)
                for line in Path(report["ledger_path"])
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
        self.assertEqual(on_disk, report["summary"]["ledger"])
        # 序号连续且只含合法事件类型
        self.assertEqual([e["seq"] for e in on_disk], list(range(len(on_disk))))
        self.assertTrue(
            all(
                e["kind"]
                in {
                    "field_fetch", "checkout", "checkin",
                    "revoke", "response_lost",
                }
                for e in on_disk
            )
        )


if __name__ == "__main__":
    unittest.main()
