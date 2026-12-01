# 隔离失效复询流程的最小成本决策树

在一台离线 Windows 演练机上排查**虚构的隔离失效**。本项目仅用 Python 3.12
标准库、仅读写本地合成文件，实现一个能输出**可验结论**的复询规划器：
给定潜在原因、合成证据字段、许可范围与检查费用，求合法复询树的
**最坏代价最小值**，并给出可独立检查的最优性证明。

## 1. 问题建模

### 1.1 输入（本地合成 JSON）

```jsonc
{
  "name": "scenario",
  "causes": [
    {"name": "C1", "disposition": "isolate"}   // 原因 -> 它支持的处置结论
  ],
  "fields": [
    {
      "name": "F1",
      "cost": 5,                                // 检查费用（非负整数）
      "observations": {"C1": "true", "C2": "unknown"}, // 三值，覆盖全部原因
      "allowed_for": ["C1", "C2"],              // 许可范围
      "gates": [                                // 可选：可用性门
        {"field": "F0", "op": "eq", "value": "true"}
      ]
    }
  ]
}
```

* 观察取值只有 `true` / `false` / `unknown` 三种；
* `gates` 支持 `eq` / `neq`，门内判定全部满足时字段才开放，因此
  “某条观察与上一条共同决定可继续读取的字段”可直接表达；
* `allowed_for` 缺省表示对全部原因获准。

### 1.2 四条题面规则如何落地

| 题面规则 | 实现位置与判定 |
| --- | --- |
| 一次查询要在**所有尚可行原因**下都获准 | 字段允许位掩码必须覆盖当前候选掩码 `(mask & allowed) == mask`（`planner.Planner.legal_moves`） |
| 观察可同时排除数个原因 | 查询后按三值把候选掩码切成若干分支，一次收窄多个原因 |
| 收到未知，只保留与**两次观察同时相容**的候选 | 状态事实 `facts` 单调累积、从不重置；`unknown` 与 true/false 同为一个观察值，分支候选天然与“历史全部观察 + 本次未知”相容 |
| 处置叶必须得到**所有剩余候选都支持**的结论 | 候选原因的处置结论集合大小为 1 时才允许成叶（`_unanimous_disposition`），否则必须继续查询 |
| 可用性门由上一条观察共同决定 | `Scenario.gate_satisfied` 用已观察事实逐判定式核对 |

终止性：每个字段在同一条根→叶路径上至多读取一次，事实集合单调增长，
状态空间有限。

### 1.3 动态规划

状态为 `(候选原因位掩码 S, 已观察事实 facts)`，记忆化求解：

* `S` 中原因处置一致 → 叶，值 `0`；
* 否则对每个合法字段 `f`：`V(S,f) = cost(f) + max_o V(S_o, facts∪{f=o})`，
  其中 `S_o` 是观察为 `o` 的候选子集（空分支不参与 max）；
* `V(S) = min_f V(S,f)`，所有动作都走不通时该状态不可行（`INF`）。

注意：**不能**因为一个查询“不分叉”（所有候选同值）就剪掉——它虽不收窄
候选，却可能是打开后续可用性门的必要前置。该约束有专门的回归测试
`GateOpenerRegressionTests` 守护。

## 2. 可独立检查的最优性证明

每次 `solve` 产出一份自描述证书 `*.cert.json`，包含场景、复询树、
**全量 DP 状态表**与 SHA-256 指纹。`verifier.py` 不依赖 `planner.py`，
自带一份独立实现的记忆化 DP（不同数据结构：frozenset 事实、独立合法性
判定与循环顺序），执行五类核对：

1. 指纹与内容一致；场景 schema 与字段覆盖校验；
2. 全量表**逐行 Bellman 归纳**：叶=0、不可行状态无可用动作、其余状态等于
   全部合法动作的 `cost + max(分支值)` 最小值，且证书选中动作达到该最小值；
3. 状态表完整性：独立 DP 到达的状态集合与证书表完全一致；
4. 根状态为（全部原因，空事实），顶层最优值与独立 DP 根值一致；
5. 独立重放复询树：许可覆盖、可用性门、分支收窄、叶结论全员支持，
   并按树重算最坏路径代价，必须等于独立最优值。

篡改最优值、树查询、叶处置、删除状态行、破坏 schema 等均有负向测试
（`tests/test_verifier.py`），验证失败时 `verify` 子命令退出码为 1。

## 3. 双进程屏障证据运行时

`runtime.py` 用 `multiprocessing` 的 **spawn** 上下文启动两个真实本地进程
（证据服务、调查客户端），通过 `Barrier` 双屏障锁步，确定性地交错：

* 证据签出（checkout，按 `(字段, 幂等键)` 去重）；
* 撤销（revoke）；
* **已记账但响应丢失**（服务端账本保留，客户端只感知超时）；
* 同幂等键重放（决定树重试）。

管道拓扑为四条单向管道，每个管道端只被一个进程持有，杜绝读者竞争。
核心不变量由账本断言并落盘：`field_fetch` 全程只有 F1、F2 各一次，
**决定树重试不会多拿一条字段**；同时提供不去重的 `NaiveEngine` 作为
反面对照（同序列下重试会再次取字段）。

## 4. 小规模全枚举

* **短树**：`enumerate_trees` 不用记忆化，递归枚举全部完整合法复询树，
  逐棵算最坏代价，最小值必须与 DP 最优值相等；带显式 `cap`，超限标记
  `truncated` 而非静默截断。
* **短时序**：对幂等/朴素两种引擎枚举同一组操作序列（默认长度 ≤4，
  各 1554 条），核对“幂等引擎取字段次数恒不超过朴素引擎”，并给出
  响应丢失后重放不新增取字段的直接证据。

## 5. 分组场景与撤回许可基准

`scenarios.py` 提供三个手工小场景（一次排除多原因、unknown 相容交集、
门由上一条观察决定）和一个固定种子的确定性分组场景。`benchmark.py`
逐项撤回现存许可，对每个派生场景重新求解并记录：

* 实际搜索节点数、合法动作评估数、转移数；
* 可行性翻转与最优最坏代价变化；
* **全量参考差异**：把基准与派生场景的完整 DP 表规范成
  `(候选集合, 事实集合) -> (值, 合法字段)` 后逐状态比对，报告新增/消失
  状态、共同状态上的值变化与合法字段变化。

## 6. 使用方式

```bash
# 完整本地流水线（产物在 out/）
python -m isoplanner demo-all --out out

# 单个场景求解 + 独立验证
python -m isoplanner solve out/inputs/handcrafted_A_split_and_dispose.json --out out/solve
python -m isoplanner verify out/solve/handcrafted_A_split_and_dispose.cert.json --out out/verify

# 短树/短时序全枚举
python -m isoplanner enumerate --out out/enumerate

# 真实双进程屏障演示
python -m isoplanner runtime-demo --out out/runtime

# 分组撤回许可基准
python -m isoplanner benchmark --groups 3 --group-size 3 --out out/benchmark
```

## 7. 测试

```bash
python -m unittest discover -s tests -v
```

43 个用例覆盖：schema 校验、DP 语义（许可覆盖/unknown 交集/门/不可行/
最坏代价/开门前置回归）、验证器正向与五类篡改负向、短树与短时序全枚举、
双进程屏障账本不变量、撤回基准与全量差异。

## 8. 目录结构

```
isoplanner/
  model.py       场景模型、schema 严格校验、许可撤回派生
  planner.py     记忆化 DP、复询树、全量状态表与搜索统计
  verifier.py    独立 DP、Bellman 逐行核对、树重放、指纹证书
  enumerate.py   短树暴力全枚举（与 DP 对照）
  runtime.py     幂等/朴素引擎、短时序枚举、双进程屏障演示
  scenarios.py   手工场景与确定性分组场景生成
  benchmark.py   撤回许可的搜索节点统计与全量 DP 表差异
  main.py        CLI 子命令
tests/           unittest 测试套件
out/             本地运行产物（证书、树、DP 表、账本、报告）
```

所有数据均为本地合成，不发起任何网络访问。
