"""独立验证器测试：正向通过 + 多种篡改必须被拒绝。"""

import hashlib
import json
import unittest

from isoplanner.planner import solve_scenario
from isoplanner.scenarios import handcrafted_scenarios
from isoplanner.verifier import build_certificate, verify_certificate


def _make_cert(index: int = 0) -> dict:
    scenario = handcrafted_scenarios()[index]
    result = solve_scenario(scenario)
    return build_certificate(scenario, result)


def _recompute_fingerprint(cert: dict) -> None:
    body = {k: v for k, v in cert.items() if k != "fingerprint"}
    cert["fingerprint"] = hashlib.sha256(
        json.dumps(
            body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


class VerifyPositiveTests(unittest.TestCase):
    def test_all_handcrafted_certs_pass(self) -> None:
        for i in range(3):
            with self.subTest(i=i):
                report = verify_certificate(_make_cert(i))
                self.assertTrue(report.ok, report.errors)
                self.assertEqual(report.errors, [])

    def test_independent_optimum_matches(self) -> None:
        cert = _make_cert(0)
        report = verify_certificate(cert)
        self.assertEqual(
            report.independent_optimum, cert["result"]["optimum"]
        )
        self.assertEqual(
            report.independent_state_count,
            len(cert["result"]["state_table"]),
        )


class VerifyTamperTests(unittest.TestCase):
    def test_fingerprint_tamper_detected(self) -> None:
        cert = _make_cert(0)
        cert["fingerprint"] = "0" * 64
        report = verify_certificate(cert)
        self.assertFalse(report.ok)
        self.assertTrue(any("指纹" in e for e in report.errors))

    def test_optimum_tamper_detected(self) -> None:
        cert = _make_cert(0)
        cert["result"]["optimum"] = 999
        # 连同指纹一起伪造，证明 Bellman 核对本身能抓住（不靠指纹）
        _recompute_fingerprint(cert)
        report = verify_certificate(cert)
        self.assertFalse(report.ok)
        self.assertTrue(
            any("最优值" in e or "Bellman" in e for e in report.errors),
            report.errors,
        )

    def test_tree_permission_violation_detected(self) -> None:
        cert = _make_cert(1)  # 含受限字段 F3
        # 把树的根查询强行改成在根状态不合法的 F3
        tree = cert["result"]["tree"]
        tree["field"] = "F3"
        _recompute_fingerprint(cert)
        report = verify_certificate(cert)
        self.assertFalse(report.ok)
        self.assertTrue(
            any("获准" in e or "合法" in e or "候选" in e for e in report.errors),
            report.errors,
        )

    def test_leaf_disposition_tamper_detected(self) -> None:
        cert = _make_cert(0)
        leaf = cert["result"]["tree"]["branches"]["true"]
        leaf["disposition"] = "fabricated_disposition"
        _recompute_fingerprint(cert)
        report = verify_certificate(cert)
        self.assertFalse(report.ok)
        self.assertTrue(
            any("处置" in e or "候选" in e for e in report.errors),
            report.errors,
        )

    def test_missing_state_row_detected(self) -> None:
        cert = _make_cert(2)
        table = cert["result"]["state_table"]
        removed = table.pop()
        _recompute_fingerprint(cert)
        report = verify_certificate(cert)
        self.assertFalse(report.ok)
        self.assertTrue(
            any("缺少" in e or "完整" in e for e in report.errors),
            report.errors,
        )
        self.assertIsNotNone(removed)

    def test_malformed_scenario_rejected(self) -> None:
        cert = _make_cert(0)
        del cert["scenario"]["fields"][0]["observations"]
        _recompute_fingerprint(cert)
        report = verify_certificate(cert)
        self.assertFalse(report.ok)
        self.assertTrue(any("schema" in e for e in report.errors))


class InfeasibleCertificateTests(unittest.TestCase):
    def test_infeasible_instance_verified(self) -> None:
        from isoplanner.model import Cause, Field, Scenario

        scenario = Scenario.build(
            "infeasible_cert",
            [Cause("C1", "d1"), Cause("C2", "d2")],
            [
                Field(
                    "F1",
                    cost=3,
                    observations={"C1": "true", "C2": "false"},
                    allowed_for=frozenset({"C1"}),
                )
            ],
        )
        result = solve_scenario(scenario)
        self.assertFalse(result.feasible)
        cert = build_certificate(scenario, result)
        report = verify_certificate(cert)
        self.assertTrue(report.ok, report.errors)
        self.assertIsNone(report.independent_optimum)


if __name__ == "__main__":
    unittest.main()
