"""模型与场景校验测试。"""

import unittest

from isoplanner.model import (
    FALSE,
    TRUE,
    UNKNOWN,
    Cause,
    Field,
    GateClause,
    ModelError,
    Scenario,
    parse_scenario,
)
from isoplanner.scenarios import grouped_scenario, handcrafted_scenarios


def _field(name: str, observations: dict[str, str], **kw: object) -> Field:
    return Field(
        name=name,
        cost=int(kw.get("cost", 1)),
        observations=observations,
        allowed_for=frozenset(
            kw.get("allowed_for", tuple(observations))  # type: ignore[arg-type]
        ),
        gates=tuple(kw.get("gates", ())),  # type: ignore[arg-type]
    )


class ModelValidationTests(unittest.TestCase):
    def _causes(self) -> list[Cause]:
        return [Cause("C1", "d1"), Cause("C2", "d2")]

    def test_duplicate_cause_rejected(self) -> None:
        with self.assertRaises(ModelError):
            Scenario.build(
                "x",
                [Cause("C1", "d1"), Cause("C1", "d2")],
                [_field("F1", {"C1": TRUE, "C2": FALSE})],
            )

    def test_missing_observation_rejected(self) -> None:
        with self.assertRaises(ModelError):
            Scenario.build(
                "x",
                self._causes(),
                [_field("F1", {"C1": TRUE})],
            )

    def test_illegal_outcome_rejected(self) -> None:
        with self.assertRaises(ModelError):
            Scenario.build(
                "x",
                self._causes(),
                [_field("F1", {"C1": TRUE, "C2": "maybe"})],
            )

    def test_unknown_permission_rejected(self) -> None:
        with self.assertRaises(ModelError):
            Scenario.build(
                "x",
                self._causes(),
                [
                    _field(
                        "F1",
                        {"C1": TRUE, "C2": FALSE},
                        allowed_for=("C1", "C9"),
                    )
                ],
            )

    def test_self_gate_rejected(self) -> None:
        with self.assertRaises(ModelError):
            Scenario.build(
                "x",
                self._causes(),
                [
                    _field(
                        "F1",
                        {"C1": TRUE, "C2": FALSE},
                        gates=(GateClause("F1", "eq", TRUE),),
                    )
                ],
            )

    def test_gate_unknown_field_rejected(self) -> None:
        with self.assertRaises(ModelError):
            Scenario.build(
                "x",
                self._causes(),
                [
                    _field(
                        "F1",
                        {"C1": TRUE, "C2": FALSE},
                        gates=(GateClause("F9", "eq", TRUE),),
                    )
                ],
            )

    def test_gate_satisfaction(self) -> None:
        scenario = Scenario.build(
            "x",
            self._causes(),
            [
                _field("F1", {"C1": TRUE, "C2": FALSE}),
                _field(
                    "F2",
                    {"C1": TRUE, "C2": TRUE},
                    gates=(GateClause("F1", "eq", TRUE),),
                ),
            ],
        )
        f2 = scenario.field("F2")
        self.assertFalse(scenario.gate_satisfied(f2, {}))
        self.assertTrue(scenario.gate_satisfied(f2, {"F1": TRUE}))
        self.assertFalse(scenario.gate_satisfied(f2, {"F1": FALSE}))

    def test_parse_roundtrip(self) -> None:
        scenario = handcrafted_scenarios()[0]
        again = parse_scenario(scenario.to_dict())
        self.assertEqual(again.name, scenario.name)
        self.assertEqual(len(again.fields), len(scenario.fields))
        self.assertEqual(
            set(again.field("F1").allowed_for),
            set(scenario.field("F1").allowed_for),
        )

    def test_deny_permission_derivation(self) -> None:
        scenario = handcrafted_scenarios()[1]
        before = scenario.field("F3").allowed_for
        self.assertIn("C1", before)
        derived = scenario.with_denied_permission("F3", "C1")
        self.assertNotIn("C1", derived.field("F3").allowed_for)
        # 原场景不被修改
        self.assertIn("C1", scenario.field("F3").allowed_for)
        # 撤回本就不存在的许可：原样返回同一对象（空撤回）
        empty = scenario.with_denied_permission("F3", "C4")
        self.assertIs(empty, scenario)

    def test_grouped_scenario_deterministic(self) -> None:
        a = grouped_scenario(seed=7)
        b = grouped_scenario(seed=7)
        self.assertEqual(a.to_dict(), b.to_dict())
        causes = {c.name for c in a.causes}
        self.assertTrue(
            all(set(f.observations) == causes for f in a.fields)
        )
        self.assertEqual(a.name, "grouped_synthetic")


class OutcomeConstantTests(unittest.TestCase):
    def test_outcomes(self) -> None:
        self.assertEqual((TRUE, FALSE, UNKNOWN), ("true", "false", "unknown"))


if __name__ == "__main__":
    unittest.main()
