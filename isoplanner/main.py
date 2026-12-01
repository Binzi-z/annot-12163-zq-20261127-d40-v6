"""命令行入口：全部子命令只读写本地合成文件。

子命令
======
* ``solve``      求解一个场景，写出复询树、全量 DP 表与可验证书；
* ``verify``     独立验证证书，失败时退出码为 1；
* ``enumerate``  小规模短树/短时序全枚举并与 DP 对照；
* ``runtime-demo``  真实双进程屏障演示（签出/撤销/响应丢失/重放）；
* ``benchmark``  分组场景逐项撤回许可的搜索节点统计与全量参考差异；
* ``demo-all``   在本地 out/ 目录跑完整流水线。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .benchmark import run_permission_denial_benchmark
from .enumerate import enumerate_short_timelines, enumerate_trees
from .model import ModelError, load_scenario
from .planner import solve_scenario
from .runtime import run_barrier_demo
from .scenarios import all_local_scenarios, grouped_scenario, handcrafted_scenarios
from .verifier import VerificationError, build_certificate, verify_file


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def _resolve_scenario(path: str | None):
    if path:
        return load_scenario(path)
    # 缺省取手工场景中的第一个，保证无参数也可复现
    return handcrafted_scenarios()[0]


def cmd_solve(args: argparse.Namespace) -> int:
    scenario = _resolve_scenario(args.scenario)
    result = solve_scenario(scenario)
    out = Path(args.out)
    cert = build_certificate(scenario, result)
    cert_path = _write_json(out / f"{scenario.name}.cert.json", cert)
    tree_path = _write_json(
        out / f"{scenario.name}.tree.json",
        result.tree if result.feasible else {"feasible": False},
    )
    table_path = _write_json(
        out / f"{scenario.name}.dp_table.json", result.state_table
    )
    print(f"场景：{scenario.name}")
    print(f"可行性：{'可行' if result.feasible else '不可行'}")
    print(
        "最优最坏代价："
        + (str(result.optimum) if result.feasible else "不存在合法复询树")
    )
    print(f"搜索状态数：{result.stats['states_visited']}，"
          f"合法动作评估：{result.stats['legal_moves_evaluated']}，"
          f"转移：{result.stats['transitions_taken']}")
    print(f"证书：{cert_path}")
    print(f"复询树：{tree_path}")
    print(f"全量 DP 表：{table_path}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    report = verify_file(args.certificate)
    payload = report.to_dict()
    out = Path(args.out)
    _write_json(out / "verification_report.json", payload)
    for line in payload["checks"]:
        print(f"[PASS] {line}")
    if not report.ok:
        for err in payload["errors"]:
            print(f"[FAIL] {err}", file=sys.stderr)
        print("验证失败", file=sys.stderr)
        return 1
    print(
        f"验证通过：独立 DP 最优值={report.independent_optimum}，"
        f"独立状态数={report.independent_state_count}"
    )
    return 0


def cmd_enumerate(args: argparse.Namespace) -> int:
    out = Path(args.out)
    tree_reports = []
    for scenario in handcrafted_scenarios():
        res = enumerate_trees(scenario, cap=args.cap)
        tree_reports.append(
            {
                "scenario": scenario.name,
                "complete_tree_count": res.complete_tree_count,
                "truncated": res.truncated,
                "brute_force_optimum": res.brute_force_optimum,
                "dp_optimum": res.dp_optimum,
                "agrees": res.agrees,
                "min_cost_tree": res.min_cost_tree,
                "sample_trees": res.sample_trees,
            }
        )
        if not res.agrees:
            raise VerificationError(
                f"全枚举与 DP 在场景 {scenario.name} 上不一致"
            )
    timeline_report = enumerate_short_timelines(max_len=args.timeline_len)
    payload = {
        "tree_enumeration": tree_reports,
        "timeline_enumeration": timeline_report,
    }
    _write_json(out / "enumeration_report.json", payload)
    for row in tree_reports:
        print(
            f"[TREE] {row['scenario']}: 完整合法树 {row['complete_tree_count']} 棵，"
            f"暴力最优={row['brute_force_optimum']}，DP 最优={row['dp_optimum']}，"
            f"一致={row['agrees']}"
        )
    print(
        f"[TIME] 幂等序列 {timeline_report['idempotent_sequences']} 条，"
        f"朴素序列 {timeline_report['naive_sequences']} 条，"
        f"幂等不变量成立={timeline_report['invariant_holds']}，"
        f"节省取字段的时序 {timeline_report['saved_fetch_case_count']} 条"
    )
    return 0


def cmd_runtime_demo(args: argparse.Namespace) -> int:
    report = run_barrier_demo(args.out)
    print(f"屏障脚本步数：{report['script_steps']}（真实双进程 spawn）")
    for assertion in report["assertions"]:
        flag = "PASS" if assertion["passed"] else "FAIL"
        detail = f" ({assertion['detail']})" if assertion["detail"] else ""
        print(f"[{flag}] {assertion['name']}{detail}")
    print(
        f"field_fetch={report['summary']['field_fetch_count']}，"
        f"checkout={report['summary']['checkout_count']}，"
        f"revoke={report['summary']['revoke_count']}，"
        f"response_lost={report['summary']['response_lost_count']}"
    )
    print(f"账本与报告：{args.out}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    scenario = grouped_scenario(
        n_groups=args.groups,
        group_size=args.group_size,
        fields_per_group=args.fields_per_group,
        seed=args.seed,
    )
    # 先把基准场景本身落盘，保证输入可独立复查
    out = Path(args.out)
    _write_json(out / "benchmark_scenario.json", scenario.to_dict())
    report = run_permission_denial_benchmark(
        scenario, include_full_diff=not args.summary_only
    )
    _write_json(out / "permission_denial_benchmark.json", report)
    base = report["base"]
    agg = report["aggregate"]
    print(f"分组场景：{scenario.name}")
    print(
        f"基准：可行={base['feasible']}，最优={base['optimum']}，"
        f"状态数={base['state_count']}"
    )
    print(
        f"撤回许可 {agg['permission_pairs_revoked']} 项"
        f"（空撤回 {agg['empty_denials_skipped']} 项未计），"
        f"有效撤回 {agg['effective_denials']} 项，"
        f"可行性翻转 {agg['feasibility_flips']} 次"
    )
    print(
        f"全部派生运行实际搜索状态合计 {agg['total_search_states_across_runs']}，"
        f"单运行最大状态数 {agg['max_states_visited']}，"
        f"单运行最大动作评估 {agg['max_legal_moves_evaluated']}"
    )
    for d in report["denials"]:
        if d["effective"]:
            s = d["table_diff_summary"]
            print(
                f"  - 撤回 {d['field']}<-{d['cause']}: "
                f"最优 {d['base_optimum']} -> {d['derived_optimum']}，"
                f"状态 {s['base_state_count']} -> {s['derived_state_count']}，"
                f"新增 {s['states_added']}，消失 {s['states_removed']}，"
                f"值变化 {s['value_changes']}"
            )
    print(f"全量参考差异已写入：{out / 'permission_denial_benchmark.json'}")
    return 0


def cmd_demo_all(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rc = 0
    for scenario in all_local_scenarios():
        scenario_path = _write_json(
            out / "inputs" / f"{scenario.name}.json", scenario.to_dict()
        )
        sub = argparse.Namespace(
            scenario=str(scenario_path), out=str(out / "solve")
        )
        rc |= cmd_solve(sub)
        cert = out / "solve" / f"{scenario.name}.cert.json"
        rc |= cmd_verify(
            argparse.Namespace(
                certificate=str(cert), out=str(out / "verify")
            )
        )
    rc |= cmd_enumerate(
        argparse.Namespace(
            out=str(out / "enumerate"),
            cap=20_000,
            timeline_len=4,
        )
    )
    rc |= cmd_runtime_demo(
        argparse.Namespace(out=str(out / "runtime"))
    )
    rc |= cmd_benchmark(
        argparse.Namespace(
            out=str(out / "benchmark"),
            groups=3,
            group_size=3,
            fields_per_group=2,
            seed=20261202,
            summary_only=False,
        )
    )
    print(f"\n全流水线完成，产物目录：{out.resolve()}")
    return 0 if rc == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m isoplanner",
        description="隔离失效复询规划器（仅本地合成数据，Python 3.12 标准库）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_solve = sub.add_parser("solve", help="求解场景并产出可验证书")
    p_solve.add_argument("scenario", nargs="?", help="场景 JSON 路径")
    p_solve.add_argument("--out", default="out/solve")
    p_solve.set_defaults(func=cmd_solve)

    p_verify = sub.add_parser("verify", help="独立验证证书")
    p_verify.add_argument("certificate")
    p_verify.add_argument("--out", default="out/verify")
    p_verify.set_defaults(func=cmd_verify)

    p_enum = sub.add_parser("enumerate", help="短树/短时序全枚举")
    p_enum.add_argument("--out", default="out/enumerate")
    p_enum.add_argument("--cap", type=int, default=20_000)
    p_enum.add_argument("--timeline-len", type=int, default=4)
    p_enum.set_defaults(func=cmd_enumerate)

    p_rt = sub.add_parser("runtime-demo", help="双进程屏障证据运行时演示")
    p_rt.add_argument("--out", default="out/runtime")
    p_rt.set_defaults(func=cmd_runtime_demo)

    p_bm = sub.add_parser("benchmark", help="撤回许可搜索节点与全量参考差异")
    p_bm.add_argument("--out", default="out/benchmark")
    p_bm.add_argument("--groups", type=int, default=3)
    p_bm.add_argument("--group-size", type=int, default=3)
    p_bm.add_argument("--fields-per-group", type=int, default=2)
    p_bm.add_argument("--seed", type=int, default=20261202)
    p_bm.add_argument("--summary-only", action="store_true")
    p_bm.set_defaults(func=cmd_benchmark)

    p_all = sub.add_parser("demo-all", help="运行完整本地流水线")
    p_all.add_argument("--out", default="out")
    p_all.set_defaults(func=cmd_demo_all)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ModelError as exc:
        print(f"场景数据错误：{exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"文件不存在：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
