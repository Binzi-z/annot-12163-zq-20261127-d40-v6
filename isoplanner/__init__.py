"""隔离失效复询规划器（Python 3.12 标准库，仅本地合成数据）。

模块组成：

* :mod:`isoplanner.model`      —— 场景模型、schema 与严格校验；
* :mod:`isoplanner.planner`    —— 最坏代价最优复询树的记忆化 DP；
* :mod:`isoplanner.verifier`   —— 独立验证器与可验证书；
* :mod:`isoplanner.enumerate`  —— 小规模短树/短时序全枚举；
* :mod:`isoplanner.runtime`    —— 双进程屏障证据运行时；
* :mod:`isoplanner.scenarios`  —— 合成场景生成；
* :mod:`isoplanner.benchmark`  —— 撤回许可的搜索节点统计与全量参考差异。
"""

__version__ = "1.0.0"
