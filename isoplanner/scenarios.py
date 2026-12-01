"""本地合成场景库与确定性分组场景生成器。

全部数据由代码确定性合成，不访问网络。包含：

* :func:`handcrafted_scenarios` —— 三个手工小场景，分别覆盖
  「单观察排除多原因」「unknown 相容交集」「门由上一条观察共同决定」；
* :func:`grouped_scenario` —— 确定性随机（固定种子）的分组场景，
  原因按组分处置结论，字段带许可范围、门与三值观察，供撤回许可基准使用。
"""

from __future__ import annotations

import random

from .model import FALSE, TRUE, UNKNOWN, Cause, Field, GateClause, Scenario


def handcrafted_scenarios() -> list[Scenario]:
    # ------------------------------------------------------------------
    # 场景 A：一次观察同时排除多个原因 + 不同处置结论
    # 原因 C1/C2 处置 isolate，C3/C4 处置 quarantine。
    # 字段 F1 把 {C1,C2} 与 {C3,C4} 一次分开；F2 进一步区分组内原因。
    # ------------------------------------------------------------------
    causes_a = [
        Cause("C1", "isolate"),
        Cause("C2", "isolate"),
        Cause("C3", "quarantine"),
        Cause("C4", "quarantine"),
    ]
    fields_a = [
        Field(
            name="F1",
            cost=5,
            observations={
                "C1": TRUE, "C2": TRUE,
                "C3": FALSE, "C4": FALSE,
            },
            allowed_for=frozenset({"C1", "C2", "C3", "C4"}),
        ),
        Field(
            name="F2",
            cost=3,
            observations={
                "C1": TRUE, "C2": FALSE,
                "C3": TRUE, "C4": UNKNOWN,
            },
            allowed_for=frozenset({"C1", "C2", "C3", "C4"}),
        ),
        Field(
            name="F3",
            cost=4,
            observations={
                "C1": FALSE, "C2": UNKNOWN,
                "C3": FALSE, "C4": TRUE,
            },
            allowed_for=frozenset({"C1", "C2", "C3", "C4"}),
        ),
    ]
    scenario_a = Scenario.build(
        name="handcrafted_A_split_and_dispose",
        causes=causes_a,
        fields=fields_a,
        description="一次观察同时排除多个原因，处置叶需候选结论一致",
    )

    # ------------------------------------------------------------------
    # 场景 B：unknown 相容交集。
    # F1 下 C3 给出 unknown；收到 unknown 时只能保留与两次观察相容的候选。
    # 另有一个受限字段 F3：C4 无许可，因此在含 C4 的状态下 F3 非法。
    # ------------------------------------------------------------------
    causes_b = [
        Cause("C1", "isolate"),
        Cause("C2", "isolate"),
        Cause("C3", "quarantine"),
        Cause("C4", "quarantine"),
    ]
    fields_b = [
        Field(
            name="F1",
            cost=2,
            observations={
                "C1": TRUE, "C2": FALSE,
                "C3": UNKNOWN, "C4": UNKNOWN,
            },
            allowed_for=frozenset({"C1", "C2", "C3", "C4"}),
        ),
        Field(
            name="F2",
            cost=7,
            observations={
                "C1": TRUE, "C2": TRUE,
                "C3": TRUE, "C4": FALSE,
            },
            allowed_for=frozenset({"C1", "C2", "C3", "C4"}),
        ),
        Field(
            name="F3",
            cost=1,
            observations={
                "C1": FALSE, "C2": TRUE,
                "C3": FALSE, "C4": TRUE,
            },
            # C4 无许可：根状态下 F3 不是合法查询
            allowed_for=frozenset({"C1", "C2", "C3"}),
        ),
    ]
    scenario_b = Scenario.build(
        name="handcrafted_B_unknown_intersection",
        causes=causes_b,
        fields=fields_b,
        description="unknown 分支只保留与全部观察相容的候选；含受限许可字段",
    )

    # ------------------------------------------------------------------
    # 场景 C：可用性门由上一条观察共同决定。
    # F2 只有在 F1=true 时开放；F3 只有在 F1=false 时开放。
    # ------------------------------------------------------------------
    causes_c = [
        Cause("C1", "isolate"),
        Cause("C2", "quarantine"),
        Cause("C3", "quarantine"),
    ]
    fields_c = [
        Field(
            name="F1",
            cost=2,
            observations={"C1": TRUE, "C2": FALSE, "C3": FALSE},
            allowed_for=frozenset({"C1", "C2", "C3"}),
        ),
        Field(
            name="F2",
            cost=6,
            observations={"C1": TRUE, "C2": TRUE, "C3": FALSE},
            allowed_for=frozenset({"C1", "C2", "C3"}),
            gates=(GateClause("F1", "eq", TRUE),),
        ),
        Field(
            name="F3",
            cost=6,
            observations={"C1": FALSE, "C2": TRUE, "C3": FALSE},
            allowed_for=frozenset({"C1", "C2", "C3"}),
            gates=(GateClause("F1", "eq", FALSE),),
        ),
    ]
    scenario_c = Scenario.build(
        name="handcrafted_C_gated_fields",
        causes=causes_c,
        fields=fields_c,
        description="后续字段的可用性门由上一条观察决定",
    )
    return [scenario_a, scenario_b, scenario_c]


def grouped_scenario(
    n_groups: int = 3,
    group_size: int = 3,
    fields_per_group: int = 2,
    seed: int = 20261202,
    name: str = "grouped_synthetic",
) -> Scenario:
    """确定性生成分组场景。

    * 原因 ``G{g}.C{i}`` 按组赋予处置结论（组间结论互不相同）；
    * 每组 ``fields_per_group`` 个字段，另有两个全局字段；
    * 观察由固定种子的随机数生成，权重 unknown=0.15；
    * 每个字段随机对个别原因收紧许可（约 12% 的原因被排除）；
    * 组内第二个字段带门：要求同组第一个字段观察为 true。
    """
    rng = random.Random(seed)
    dispositions = ["isolate", "quarantine", "contain", "observe", "harden"]

    causes: list[Cause] = []
    for g in range(n_groups):
        disposition = dispositions[g % len(dispositions)]
        for i in range(group_size):
            causes.append(Cause(f"G{g}.C{i}", disposition))
    cause_names = [c.name for c in causes]

    def draw_outcome() -> str:
        return rng.choices(
            [TRUE, FALSE, UNKNOWN], weights=[0.45, 0.40, 0.15], k=1
        )[0]

    fields: list[Field] = []
    # 全局字段：对所有原因获准
    for gi in range(2):
        observations = {cname: draw_outcome() for cname in cause_names}
        fields.append(
            Field(
                name=f"global_F{gi}",
                cost=rng.randint(2, 8),
                observations=observations,
                allowed_for=frozenset(cause_names),
            )
        )

    for g in range(n_groups):
        group_causes = [f"G{g}.C{i}" for i in range(group_size)]
        first_name = f"G{g}.F0"
        for k in range(fields_per_group):
            fname = f"G{g}.F{k}"
            # 许可：随机排除约 12% 的原因（至少保留一个）
            allowed = [
                cname
                for cname in cause_names
                if rng.random() > 0.12 or cname in group_causes
            ]
            if not allowed:
                allowed = list(cause_names)
            observations = {cname: draw_outcome() for cname in cause_names}
            # 保证组内字段对本组原因有区分度
            for idx, cname in enumerate(group_causes):
                observations[cname] = (
                    TRUE if idx % 2 == 0 else (FALSE if k == 0 else UNKNOWN)
                )
            gates = ()
            if k >= 1:
                gates = (GateClause(first_name, "eq", TRUE),)
            fields.append(
                Field(
                    name=fname,
                    cost=rng.randint(1, 10),
                    observations=observations,
                    allowed_for=frozenset(allowed),
                    gates=gates,
                )
            )

    return Scenario.build(
        name=name,
        causes=causes,
        fields=fields,
        description=(
            f"确定性分组合成场景：{n_groups} 组 × {group_size} 原因，"
            f"{len(fields)} 字段，seed={seed}"
        ),
    )


def all_local_scenarios() -> list[Scenario]:
    """供 CLI/测试统一使用的全部本地场景。"""
    scenarios = handcrafted_scenarios()
    scenarios.append(grouped_scenario())
    return scenarios
