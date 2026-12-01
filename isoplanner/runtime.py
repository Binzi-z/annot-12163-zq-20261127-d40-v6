"""双进程屏障证据运行时与短时序枚举。

本模块只触碰本地合成文件，包含两层：

1. **纯引擎层**（:class:`IdempotentEngine` / :class:`NaiveEngine`）
   —— 不依赖多进程，供短时序全枚举使用。证据服务维护只增账本，
   签出（checkout）按幂等键去重：“已记账但响应丢失”后的重放只重发缓存
   响应，绝不重新取字段；朴素引擎不去重，作为反面对照。

2. **真实双进程层**（:func:`run_barrier_demo`）
   —— Windows spawn 上下文下的两个本地进程（证据服务 + 调查客户端），
   每一步用 :class:`multiprocessing.Barrier` 双屏障锁步，确定性地交错
   签出、撤销（revoke）、已记账响应丢失与重放。

决定树重试语义：客户端对同一 ``(字段, 幂等键)`` 的重复 checkout 是一次
*重放* 而不是新查询——账本里 ``field_fetch`` 只记一次，因此“复验不会由于
决定树重试而多拿一条字段”。
"""

from __future__ import annotations

import json
import multiprocessing as mp
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ----------------------------------------------------------------------
# 账本
# ----------------------------------------------------------------------
LEDGER_EVENTS = (
    "field_fetch",     # 服务端真正取了一次字段（去重计数以此为准）
    "checkout",        # 一次签出记账（含重放）
    "checkin",         # 归还
    "revoke",          # 撤回许可
    "response_lost",   # 已记账但响应在返回途中丢失
)


@dataclass
class Ledger:
    """只增账本；可选同步写入本地 JSONL 文件。"""

    entries: list[dict[str, Any]] = field(default_factory=list)
    path: Path | None = None

    def append(self, kind: str, **payload: Any) -> dict[str, Any]:
        if kind not in LEDGER_EVENTS:
            raise ValueError(f"未知账本事件 {kind!r}")
        entry = {"seq": len(self.entries), "kind": kind, **payload}
        self.entries.append(entry)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def count(self, kind: str) -> int:
        return sum(1 for e in self.entries if e["kind"] == kind)

    def to_list(self) -> list[dict[str, Any]]:
        return list(self.entries)


# ----------------------------------------------------------------------
# 纯引擎层（短时序枚举用）
# ----------------------------------------------------------------------
@dataclass
class EngineResult:
    ok: bool
    response: dict[str, Any] | None
    reason: str | None = None


class _BaseEngine:
    """两引擎共用的最小合成证据状态机。"""

    def __init__(
        self,
        fields: dict[str, dict[str, Any]],
        permissions: dict[str, set[str]],
    ) -> None:
        # fields[field] = {"value": ..., "owner": cause}
        self.fields = fields
        # permissions[cause] = 该原因获准读取的字段集合
        self.permissions = permissions
        self.checked_out: dict[str, str] = {}   # field -> holder
        self.ledger = Ledger()
        self.replay_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def _permit_ok(self, field: str, cause: str) -> bool:
        return field in self.permissions.get(cause, set())

    def revoke(self, field: str, cause: str) -> EngineResult:
        self.permissions.setdefault(cause, set()).discard(field)
        self.ledger.append("revoke", field=field, cause=cause)
        return EngineResult(True, None)

    def checkin(self, field: str, cause: str) -> EngineResult:
        if self.checked_out.get(field) != cause:
            return EngineResult(False, None, "not_holder")
        del self.checked_out[field]
        self.ledger.append("checkin", field=field, cause=cause)
        return EngineResult(True, None)

    # 子类实现
    def checkout(
        self, field: str, cause: str, idem_key: str
    ) -> EngineResult:
        raise NotImplementedError

    def lose_response(
        self, field: str, cause: str, idem_key: str
    ) -> EngineResult:
        """模拟“已记账但响应丢失”：账本保留，客户端收不到响应。"""
        self.ledger.append(
            "response_lost", field=field, cause=cause, idem_key=idem_key
        )
        return EngineResult(False, None, "response_lost")


class IdempotentEngine(_BaseEngine):
    """生产语义：幂等签出，重放不重新取字段。"""

    def checkout(
        self, field: str, cause: str, idem_key: str
    ) -> EngineResult:
        key = (field, idem_key)
        # 已记账：直接重放缓存，不产生新的 field_fetch
        if key in self.replay_cache:
            self.ledger.append(
                "checkout",
                field=field,
                cause=cause,
                idem_key=idem_key,
                replay=True,
            )
            return EngineResult(True, dict(self.replay_cache[key]))

        if field not in self.fields:
            return EngineResult(False, None, "unknown_field")
        if not self._permit_ok(field, cause):
            return EngineResult(False, None, "permission_denied")
        if field in self.checked_out and self.checked_out[field] != cause:
            return EngineResult(False, None, "held_by_other")

        # 首次签出：真正取一次字段
        self.ledger.append("field_fetch", field=field, cause=cause)
        self.checked_out[field] = cause
        response = {
            "field": field,
            "value": self.fields[field]["value"],
            "idem_key": idem_key,
        }
        self.replay_cache[key] = dict(response)
        self.ledger.append(
            "checkout",
            field=field,
            cause=cause,
            idem_key=idem_key,
            replay=False,
        )
        return EngineResult(True, response)


class NaiveEngine(_BaseEngine):
    """反面对照：无幂等去重，每次 checkout 都重新取字段。"""

    def checkout(
        self, field: str, cause: str, idem_key: str
    ) -> EngineResult:
        if field not in self.fields:
            return EngineResult(False, None, "unknown_field")
        if not self._permit_ok(field, cause):
            return EngineResult(False, None, "permission_denied")
        if field in self.checked_out and self.checked_out[field] != cause:
            return EngineResult(False, None, "held_by_other")

        self.ledger.append("field_fetch", field=field, cause=cause)
        self.checked_out[field] = cause
        response = {
            "field": field,
            "value": self.fields[field]["value"],
            "idem_key": idem_key,
        }
        self.ledger.append(
            "checkout",
            field=field,
            cause=cause,
            idem_key=idem_key,
            replay=False,
        )
        return EngineResult(True, response)


# ----------------------------------------------------------------------
# 短时序全枚举
# ----------------------------------------------------------------------
def _alphabet(engine_cls: type[_BaseEngine]) -> list[tuple[str, tuple]]:
    """固定操作字母表（合成数据，单原因 C1、两字段 F1/F2）。"""
    return [
        ("checkout", ("F1", "C1", "k1")),
        ("checkout_retry", ("F1", "C1", "k1")),
        ("checkout_other", ("F2", "C1", "k2")),
        ("lose", ("F1", "C1", "k1")),
        ("revoke", ("F1", "C1")),
        ("checkin", ("F1", "C1")),
    ]


def _apply(
    engine: _BaseEngine, op: tuple[str, tuple]
) -> EngineResult:
    name, args = op
    if name in ("checkout", "checkout_retry"):
        return engine.checkout(*args)
    if name == "checkout_other":
        return engine.checkout(*args)
    if name == "lose":
        return engine.lose_response(*args)
    if name == "revoke":
        return engine.revoke(*args)
    if name == "checkin":
        return engine.checkin(*args)
    raise ValueError(name)


def enumerate_timelines(
    engine_cls: type[_BaseEngine],
    max_len: int = 4,
    fields: dict[str, dict[str, Any]] | None = None,
    permissions: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """枚举长度 1..max_len 的全部操作序列及其引擎结果与账本。

    不按成功/失败剪枝：两种引擎必须在 *同一组* 序列上对照，因此每个前缀
    都展开完整字母表，失败操作原样记录（失败不改变引擎状态）。
    """
    fields = fields or {
        "F1": {"value": "signed", "owner": "C1"},
        "F2": {"value": "sealed", "owner": "C1"},
    }
    permissions = permissions or {"C1": {"F1", "F2"}}
    alphabet = _alphabet(engine_cls)
    found: list[dict[str, Any]] = []

    def dfs(prefix: list[tuple[str, tuple]]) -> None:
        if len(prefix) >= max_len:
            return
        for op in alphabet:
            engine = engine_cls(
                fields={k: dict(v) for k, v in fields.items()},
                permissions={k: set(v) for k, v in permissions.items()},
            )
            seq = prefix + [op]
            results = [_apply(engine, step) for step in seq]
            found.append(
                {
                    "ops": [f"{name}{args}" for name, args in seq],
                    "results": [
                        {"ok": r.ok, "reason": r.reason} for r in results
                    ],
                    "field_fetch_count": engine.ledger.count("field_fetch"),
                    "checkout_count": engine.ledger.count("checkout"),
                    "ledger": engine.ledger.to_list(),
                }
            )
            dfs(seq)

    dfs([])
    return found


def idempotency_invariant_cases(max_len: int = 4) -> list[dict[str, Any]]:
    """对照两种引擎，返回全部“同序列下幂等引擎取字段更少”的时序。"""
    idem = {
        tuple(row["ops"]): row
        for row in enumerate_timelines(IdempotentEngine, max_len)
    }
    naive = {
        tuple(row["ops"]): row
        for row in enumerate_timelines(NaiveEngine, max_len)
    }
    cases: list[dict[str, Any]] = []
    for key, idem_row in idem.items():
        naive_row = naive[key]
        if idem_row["field_fetch_count"] < naive_row["field_fetch_count"]:
            cases.append(
                {
                    "ops": list(key),
                    "idempotent_fetches": idem_row["field_fetch_count"],
                    "naive_fetches": naive_row["field_fetch_count"],
                    "saved": naive_row["field_fetch_count"]
                    - idem_row["field_fetch_count"],
                }
            )
    return cases


# ----------------------------------------------------------------------
# 真实双进程屏障层
# ----------------------------------------------------------------------
def _new_engine() -> IdempotentEngine:
    return IdempotentEngine(
        fields={
            "F1": {"value": "signed", "owner": "C1"},
            "F2": {"value": "sealed", "owner": "C1"},
            "F3": {"value": "rotated", "owner": "C1"},
        },
        permissions={"C1": {"F1", "F2", "F3"}},
    )


# 锁步脚本：每一步双方都恰好执行 ① Barrier 对齐 ② 该步约定的零次或一次
# 管道收发（客户 send 与服务 recv 严格配对）③ 再次 Barrier 对齐。
# 因此不会出现一方等屏障、另一方阻塞在管道上的死锁。
def _default_script() -> list[tuple[str, str]]:
    return [
        # 1. 正常签出 F1（首次，真正取一次字段）
        ("svc_recv_checkout", "cli_send_F1_k1"),
        ("svc_send_F1_ok", "cli_recv_F1_ok"),
        # 2. 签出 F2：服务已记账，但响应在途中丢失
        ("svc_recv_checkout_lose_F2", "cli_send_F2_k2"),
        # 3. 同幂等键重放 F2：命中缓存，不新增 field_fetch
        ("svc_recv_replay_F2", "cli_send_F2_k2_retry"),
        ("svc_send_F2_replay", "cli_recv_F2_replay"),
        # 4. 服务主动撤销 F3（本步无管道收发）
        ("svc_revoke_F3", "cli_idle"),
        # 5. 客户端请求已撤销的 F3，被拒
        ("svc_recv_checkout_F3", "cli_send_F3_k3"),
        ("svc_send_denied", "cli_recv_denied"),
        # 6. 决定树重试 F1（同幂等键）：不新增 field_fetch
        ("svc_recv_replay_F1", "cli_send_F1_k1_retry"),
        ("svc_send_F1_replay", "cli_recv_F1_replay"),
        # 7. 归还 F1
        ("svc_recv_checkin_F1", "cli_send_checkin_F1"),
        ("svc_send_checkin_ok", "cli_recv_checkin_ok"),
        # 8. 归还 F2（响应曾丢失，但签出状态在服务端始终保留）
        ("svc_recv_checkin_F2", "cli_send_checkin_F2"),
        ("svc_send_checkin_F2_ok", "cli_recv_checkin_F2_ok"),
    ]


def _service_main(
    conn: Any,
    report_conn: Any,
    barrier: Any,
    script: list[tuple[str, str]],
    ledger_path: str,
) -> None:
    """服务进程。

    ``conn``        —— 服务↔客户业务管道（收请求、发响应）；
    ``report_conn`` —— 服务→父进程的摘要管道（不与业务流量竞争）。
    """
    engine = _new_engine()
    engine.ledger.path = Path(ledger_path)
    # 清空旧账本，保证演示可重复
    engine.ledger.path.write_text("", encoding="utf-8")
    log: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None

    for step, (svc_event, _cli_event) in enumerate(script):
        barrier.wait()
        if svc_event == "svc_recv_checkout":
            req = conn.recv()
            r = engine.checkout(req["field"], req["cause"], req["idem_key"])
            pending = {"ok": r.ok, "response": r.response, "reason": r.reason}
        elif svc_event == "svc_send_F1_ok":
            conn.send(pending)
            pending = None
        elif svc_event == "svc_recv_checkout_lose_F2":
            req = conn.recv()
            r = engine.checkout(req["field"], req["cause"], req["idem_key"])
            # 记账保留，响应丢弃：客户端只感知到超时
            engine.lose_response(req["field"], req["cause"], req["idem_key"])
            log.append({"step": step, "actor": "service", "event": svc_event,
                        "booked": r.ok})
        elif svc_event == "svc_recv_replay_F2":
            req = conn.recv()
            r = engine.checkout(req["field"], req["cause"], req["idem_key"])
            pending = {"ok": r.ok, "response": r.response, "reason": r.reason,
                       "replay": True}
        elif svc_event == "svc_send_F2_replay":
            conn.send(pending)
            pending = None
        elif svc_event == "svc_revoke_F3":
            engine.revoke("F3", "C1")
        elif svc_event == "svc_recv_checkout_F3":
            req = conn.recv()
            r = engine.checkout(req["field"], req["cause"], req["idem_key"])
            pending = {"ok": r.ok, "response": r.response, "reason": r.reason}
        elif svc_event == "svc_send_denied":
            conn.send(pending)
            pending = None
        elif svc_event == "svc_recv_replay_F1":
            req = conn.recv()
            r = engine.checkout(req["field"], req["cause"], req["idem_key"])
            pending = {"ok": r.ok, "response": r.response, "reason": r.reason,
                       "replay": True}
        elif svc_event == "svc_send_F1_replay":
            conn.send(pending)
            pending = None
        elif svc_event == "svc_recv_checkin_F1":
            req = conn.recv()
            r = engine.checkin(req["field"], req["cause"])
            pending = {"ok": r.ok, "reason": r.reason}
        elif svc_event == "svc_send_checkin_ok":
            conn.send(pending)
            pending = None
        elif svc_event == "svc_recv_checkin_F2":
            req = conn.recv()
            r = engine.checkin(req["field"], req["cause"])
            pending = {"ok": r.ok, "reason": r.reason}
        elif svc_event == "svc_send_checkin_F2_ok":
            conn.send(pending)
            pending = None
        else:
            raise RuntimeError(f"服务端未知脚本事件 {svc_event!r}")
        log.append({"step": step, "actor": "service", "event": svc_event})
        barrier.wait()

    if pending is not None:
        raise RuntimeError("服务端存在未发送的挂起响应")
    # 终态对账：摘要经独立的服务→父进程管道回传，不与业务流量竞争
    summary = {
        "field_fetch_count": engine.ledger.count("field_fetch"),
        "checkout_count": engine.ledger.count("checkout"),
        "revoke_count": engine.ledger.count("revoke"),
        "checkin_count": engine.ledger.count("checkin"),
        "response_lost_count": engine.ledger.count("response_lost"),
        "permissions": {k: sorted(v) for k, v in engine.permissions.items()},
        "checked_out": dict(engine.checked_out),
        "ledger": engine.ledger.to_list(),
        "service_log": log,
    }
    report_conn.send({"__summary__": summary})
    report_conn.close()


def _client_main(
    conn: Any,
    log_conn: Any,
    barrier: Any,
    script: list[tuple[str, str]],
) -> None:
    """客户端进程。

    ``conn``     —— 服务↔客户业务管道（发请求、收响应）；
    ``log_conn`` —— 客户→父进程的日志管道。
    """
    received: list[dict[str, Any]] = []
    log: list[dict[str, Any]] = []

    # 每个客户端事件对应固定请求（send 类）或纯接收（recv 类）
    requests = {
        "cli_send_F1_k1": {"field": "F1", "cause": "C1", "idem_key": "k1"},
        "cli_send_F2_k2": {"field": "F2", "cause": "C1", "idem_key": "k2"},
        "cli_send_F2_k2_retry": {
            "field": "F2", "cause": "C1", "idem_key": "k2"
        },
        "cli_send_F3_k3": {"field": "F3", "cause": "C1", "idem_key": "k3"},
        "cli_send_F1_k1_retry": {
            "field": "F1", "cause": "C1", "idem_key": "k1"
        },
        "cli_send_checkin_F1": {"field": "F1", "cause": "C1"},
        "cli_send_checkin_F2": {"field": "F2", "cause": "C1"},
    }
    recv_events = {
        "cli_recv_F1_ok",
        "cli_recv_F2_replay",
        "cli_recv_denied",
        "cli_recv_F1_replay",
        "cli_recv_checkin_ok",
        "cli_recv_checkin_F2_ok",
    }

    for step, (_svc_event, cli_event) in enumerate(script):
        barrier.wait()
        if cli_event == "cli_idle":
            pass
        elif cli_event in requests:
            conn.send(requests[cli_event])
        elif cli_event in recv_events:
            received.append(conn.recv())
        else:
            raise RuntimeError(f"客户端未知脚本事件 {cli_event!r}")
        log.append({"step": step, "actor": "client", "event": cli_event})
        barrier.wait()

    # 客户端日志经独立的客户→父进程管道回传
    log_conn.send({"__client_log__": log, "__received__": received})
    log_conn.close()


class _Channel:
    """把单向管道的收发端适配成 ``send``/``recv`` 接口（可 pickle）。"""

    def __init__(self, recv_fn: Any, send_fn: Any) -> None:
        self._recv = recv_fn
        self._send = send_fn

    def send(self, payload: Any) -> None:
        self._send(payload)

    def recv(self) -> Any:
        return self._recv()


def run_barrier_demo(
    out_dir: str | Path,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """运行真实双进程屏障演示，返回含账本断言的完整报告。

    管道拓扑（每个管道端只被一个进程持有，杜绝读者竞争）：

    * 请求管道：客户写 → 服务读；
    * 响应管道：服务写 → 客户读；
    * 摘要管道：服务写 → 父进程读；
    * 日志管道：客户写 → 父进程读。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ledger_path = out / "ledger.jsonl"
    ctx = mp.get_context("spawn")

    req_r, req_w = ctx.Pipe(duplex=False)
    resp_r, resp_w = ctx.Pipe(duplex=False)
    svc_rep_r, svc_rep_w = ctx.Pipe(duplex=False)
    cli_log_r, cli_log_w = ctx.Pipe(duplex=False)
    barrier = ctx.Barrier(2)
    script = _default_script()

    # 服务端：读请求、写响应、写摘要
    service = ctx.Process(
        target=_service_main,
        args=(
            _Channel(req_r.recv, resp_w.send),
            svc_rep_w,
            barrier,
            script,
            str(ledger_path),
        ),
        name="evidence-service",
    )
    # 客户端：写请求、读响应、写日志
    client = ctx.Process(
        target=_client_main,
        args=(
            _Channel(resp_r.recv, req_w.send),
            cli_log_w,
            barrier,
            script,
        ),
        name="investigator-client",
    )
    service.start()
    client.start()
    client.join(timeout)
    service.join(timeout)
    if client.is_alive() or service.is_alive():
        client.terminate()
        service.terminate()
        raise RuntimeError("屏障演示超时（可能死锁）")
    if service.exitcode != 0 or client.exitcode != 0:
        raise RuntimeError(
            f"子进程退出码异常 service={service.exitcode} client={client.exitcode}"
        )

    summary = svc_rep_r.recv()["__summary__"]
    client_msg = cli_log_r.recv()
    client_log = client_msg["__client_log__"]
    svc_rep_r.close()
    cli_log_r.close()
    # ---- 关键不变量断言 ----
    assertions: list[dict[str, Any]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        assertions.append({"name": name, "passed": bool(cond), "detail": detail})
        if not cond:
            raise AssertionError(f"运行时不变量失败：{name} {detail}")

    # F1、F2 各只真正取过一次；F3 被撤回从未取出
    check(
        "field_fetch_total_is_2",
        summary["field_fetch_count"] == 2,
        f"actual={summary['field_fetch_count']}",
    )
    check(
        "f3_never_fetched_after_revoke",
        all(
            not (e["kind"] == "field_fetch" and e.get("field") == "F3")
            for e in summary["ledger"]
        ),
    )
    # 决定树重试（F1/k1 第二次）与 F2 重放都不新增 field_fetch
    fetch_fields = [
        e["field"] for e in summary["ledger"] if e["kind"] == "field_fetch"
    ]
    check("no_duplicate_fetch", sorted(fetch_fields) == ["F1", "F2"],
          f"fetches={fetch_fields}")
    check(
        "lost_booking_persisted",
        summary["response_lost_count"] == 1
        and any(
            e["kind"] == "checkout" and e.get("field") == "F2"
            for e in summary["ledger"]
        ),
    )
    check("revoke_recorded", summary["revoke_count"] == 1)
    checkin_fields = [
        e["field"] for e in summary["ledger"] if e["kind"] == "checkin"
    ]
    check(
        "checkin_recorded_once_per_field",
        sorted(checkin_fields) == ["F1", "F2"],
        f"checkins={checkin_fields}",
    )
    check("all_fields_returned", summary["checked_out"] == {})

    on_disk = [
        json.loads(line)
        for line in ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    check("ledger_file_matches_memory", on_disk == summary["ledger"])

    report = {
        "script_steps": len(script),
        "summary": summary,
        "client_log": client_log,
        "assertions": assertions,
        "ledger_path": str(ledger_path),
    }
    (out / "runtime_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
