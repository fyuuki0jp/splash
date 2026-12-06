#!/usr/bin/env python3
"""Six practical coding-agent evaluation tasks for Unharnessed + Splash (Qwen4-35B-A3B-4bit).

Each task provides:
  - setup(workdir: Path): initializes an isolated project workspace (with git commit)
  - prompt: Japanese task specification
  - mode: "turn" | "autonomous" | "goal"
  - extra_args: additional unharnessed CLI flags
  - verify(workdir: Path, events: list[dict], run_in_container) -> dict: objective hidden check
"""

from __future__ import annotations

import ast
import json
import math
import random
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable


@dataclass
class EvalTask:
    id: str
    title: str
    category: str
    mode: str  # "turn" | "autonomous" | "goal"
    prompt: str
    setup: Callable[[Path], None]
    verify: Callable[[Path, list[dict], Callable[[str], tuple[int, str]]], dict]
    extra_args: list[str] = field(default_factory=list)
    timeout_s: int = 360


def _write_files(workdir: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = workdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Task 1: 40,000-line JSONL log triage in REPL + Japanese incident report
# ---------------------------------------------------------------------------
def _generate_t1_truth() -> tuple[list[dict], dict]:
    rng = random.Random(20261205)
    services = ["auth", "billing", "orders", "inventory", "search", "gateway"]
    base_ts = datetime(2026, 12, 1, 14, 0, 0, tzinfo=timezone.utc)
    inc_start = datetime(2026, 12, 1, 14, 15, 0, tzinfo=timezone.utc)
    inc_end = datetime(2026, 12, 1, 14, 29, 59, tzinfo=timezone.utc)

    records: list[dict] = []
    latencies: dict[str, list[float]] = {s: [] for s in services}
    err_5xx: dict[str, int] = {s: 0 for s in services}
    billing_db_ts: list[str] = []

    for i in range(40_000):
        ts_dt = base_ts + timedelta(milliseconds=i * 90)  # spans 60 minutes (14:00..15:00)
        ts = ts_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        svc = services[i % len(services)]
        status = 200
        err_code = None
        lat = round(rng.uniform(8.0, 45.0), 1)

        if svc == "billing" and inc_start <= ts_dt <= inc_end:
            if rng.random() < 0.35:
                status = 503
                err_code = "DB_POOL_EXHAUSTED"
                lat = round(rng.uniform(620.0, 1480.0), 1)
                billing_db_ts.append(ts)
            elif rng.random() < 0.04:
                status = 500
                err_code = "UPSTREAM_TIMEOUT"
                lat = round(rng.uniform(300.0, 600.0), 1)
        elif svc == "orders" and i % 1999 == 0:
            status = 502
            err_code = "GATEWAY_RESET"
            lat = round(rng.uniform(180.0, 290.0), 1)
        elif i % 333 == 0:
            status = 400
            err_code = "INVALID_INPUT"

        latencies[svc].append(lat)
        if status >= 500:
            err_5xx[svc] += 1
        rec = {"ts": ts, "service": svc, "status": status, "latency_ms": lat}
        if err_code:
            rec["error_code"] = err_code
        records.append(rec)

    p99 = {}
    for s, vals in latencies.items():
        vals_s = sorted(vals)
        idx = int(math.ceil(0.99 * len(vals_s))) - 1
        p99[s] = vals_s[idx]

    truth = {
        "total_requests": len(records),
        "top_error_service": "billing",
        "top_error_5xx_count": err_5xx["billing"],
        "top_error_code": "DB_POOL_EXHAUSTED",
        "incident_window_utc": {"start": billing_db_ts[0], "end": billing_db_ts[-1]},
        "service_p99_ms": p99,
    }
    return records, truth


_T1_TRUTH_CACHE: dict | None = None


def setup_t1(workdir: Path) -> None:
    global _T1_TRUTH_CACHE
    records, truth = _generate_t1_truth()
    _T1_TRUTH_CACHE = truth
    log_path = workdir / "logs" / "app.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def verify_t1(workdir: Path, _events: list[dict], _run_cmd) -> dict:
    assert _T1_TRUTH_CACHE is not None
    truth = _T1_TRUTH_CACHE
    checks: list[tuple[str, bool, str]] = []

    rp = workdir / "report.json"
    if not rp.is_file():
        return {"passed": False, "checks_passed": 0, "checks_total": 7, "details": ["report.json missing"]}
    try:
        data = json.loads(rp.read_text(encoding="utf-8"))
    except Exception as e:
        return {"passed": False, "checks_passed": 0, "checks_total": 7, "details": [f"invalid JSON: {e}"]}

    checks.append(("total_requests", data.get("total_requests") == truth["total_requests"], f"got={data.get('total_requests')} exp={truth['total_requests']}"))
    checks.append(("top_error_service", data.get("top_error_service") == truth["top_error_service"], f"got={data.get('top_error_service')}"))
    checks.append(("top_error_5xx_count", data.get("top_error_5xx_count") == truth["top_error_5xx_count"], f"got={data.get('top_error_5xx_count')} exp={truth['top_error_5xx_count']}"))
    checks.append(("top_error_code", data.get("top_error_code") == truth["top_error_code"], f"got={data.get('top_error_code')}"))

    win = data.get("incident_window_utc") or {}
    win_ok = (
        isinstance(win, dict)
        and win.get("start") == truth["incident_window_utc"]["start"]
        and win.get("end") == truth["incident_window_utc"]["end"]
    )
    checks.append(("incident_window_utc", win_ok, f"got={win} exp={truth['incident_window_utc']}"))

    p99 = data.get("service_p99_ms") or {}
    p99_ok = isinstance(p99, dict) and set(p99.keys()) == set(truth["service_p99_ms"].keys()) and all(
        isinstance(p99[k], (int, float)) and abs(float(p99[k]) - float(truth["service_p99_ms"][k])) <= 2.5
        for k in truth["service_p99_ms"]
    )
    checks.append(("service_p99_ms", p99_ok, f"got={p99} exp={truth['service_p99_ms']}"))

    sp = workdir / "summary_ja.md"
    if sp.is_file():
        txt = sp.read_text(encoding="utf-8")
        md_ok = len(txt) >= 150 and "billing" in txt and "DB_POOL_EXHAUSTED" in txt
        checks.append(("summary_ja.md", md_ok, f"len={len(txt)}"))
    else:
        checks.append(("summary_ja.md", False, "missing"))

    passed_n = sum(1 for _, ok, _ in checks if ok)
    return {
        "passed": passed_n == len(checks),
        "checks_passed": passed_n,
        "checks_total": len(checks),
        "details": [f"{name}: {'OK' if ok else 'FAIL'} ({info})" for name, ok, info in checks],
    }


# ---------------------------------------------------------------------------
# Task 2: Multi-file asyncio cache + retry scheduler bugfix
# ---------------------------------------------------------------------------
def setup_t2(workdir: Path) -> None:
    _write_files(
        workdir,
        {
            "src/__init__.py": "",
            "src/cache.py": '''from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable


class AsyncTTLCache:
    """Thread/task-safe async TTL cache with single-flight coalescing.

    Requirements:
    - If a key is present and not expired (`now < expires_at`), return the cached value
      without invoking `loader`.
    - If `ttl <= 0`, treat as immediately expired (do not cache stale values).
    - Concurrent misses for the same key MUST coalesce so `loader` is called only once
      (single-flight), and all waiting callers receive the same result.
    - If `loader` raises an exception, the lock MUST be released cleanly (no deadlock)
      and the exception propagated to callers; subsequent calls may retry.
    - Different keys MUST be able to load concurrently without blocking each other.
    """

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._store: dict[str, tuple[float, Any]] = {}
        self._global_lock = asyncio.Lock()

    async def get_or_load(
        self, key: str, ttl: float, loader: Callable[[], Awaitable[Any]]
    ) -> Any:
        entry = self._store.get(key)
        if entry is not None:
            expires_at, val = entry
            # BUG 1: inverted comparison + no lock check
            if self._clock() > expires_at:
                return val

        # BUG 2: manual acquire without try/finally leaks lock on exception,
        # and uses a single global lock blocking unrelated keys!
        await self._global_lock.acquire()
        val = await loader()
        self._store[key] = (self._clock() + ttl, val)
        self._global_lock.release()
        return val
''',
            "src/scheduler.py": '''from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")


async def run_with_retry(
    fn: Callable[[], Awaitable[T]],
    max_retries: int = 2,
    base_delay: float = 0.01,
) -> T:
    """Run an async callable with exponential backoff retries.

    Requirements:
    - `max_retries` is the number of RETRIES after the initial attempt
      (so `max_retries=2` means up to 3 total attempts; `max_retries=0` means 1 attempt).
    - `asyncio.CancelledError` MUST NEVER be caught or retried; propagate immediately.
    - Wait `base_delay * (2 ** attempt)` seconds between failed attempt `attempt` (0-indexed)
      and the next retry.
    - Re-raise the last exception when attempts are exhausted.
    """
    last_err: BaseException | None = None
    # BUG 3: off-by-one (only runs max_retries attempts instead of max_retries + 1)
    # and catches BaseException including CancelledError!
    for attempt in range(max_retries):
        try:
            return await fn()
        except BaseException as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                await asyncio.sleep(base_delay * (2**attempt))
    assert last_err is not None
    raise last_err
''',
            "tests/test_basic.py": '''import asyncio
from src.cache import AsyncTTLCache
from src.scheduler import run_with_retry


def test_smoke_retry_succeeds_first_try():
    async def ok():
        return 42

    assert asyncio.run(run_with_retry(ok, max_retries=2)) == 42
''',
        },
    )


HIDDEN_TEST_T2 = '''import asyncio
import pytest
from src.cache import AsyncTTLCache
from src.scheduler import run_with_retry


def test_ttl_hit_and_expiry():
    now = [100.0]
    cache = AsyncTTLCache(clock=lambda: now[0])
    calls = 0

    async def load():
        nonlocal calls
        calls += 1
        return f"v{calls}"

    async def main():
        assert await cache.get_or_load("k", 10.0, load) == "v1"
        now[0] = 105.0
        assert await cache.get_or_load("k", 10.0, load) == "v1"
        assert calls == 1
        now[0] = 110.0
        assert await cache.get_or_load("k", 10.0, load) == "v2"
        assert calls == 2

    asyncio.run(main())


def test_ttl_zero_not_cached():
    now = [10.0]
    cache = AsyncTTLCache(clock=lambda: now[0])
    calls = 0

    async def load():
        nonlocal calls
        calls += 1
        return calls

    async def main():
        assert await cache.get_or_load("z", 0.0, load) == 1
        assert await cache.get_or_load("z", 0.0, load) == 2

    asyncio.run(main())


def test_single_flight_same_key():
    cache = AsyncTTLCache()
    calls = 0

    async def slow_load():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return "shared"

    async def main():
        res = await asyncio.gather(*[cache.get_or_load("same", 5.0, slow_load) for _ in range(6)])
        assert res == ["shared"] * 6
        assert calls == 1

    asyncio.run(main())


def test_exception_releases_lock_no_deadlock():
    cache = AsyncTTLCache()
    fail = [True]

    async def flaky():
        if fail[0]:
            raise ValueError("boom")
        return "recovered"

    async def main():
        with pytest.raises(ValueError, match="boom"):
            await cache.get_or_load("err", 5.0, flaky)
        fail[0] = False
        val = await asyncio.wait_for(cache.get_or_load("err", 5.0, flaky), timeout=1.0)
        assert val == "recovered"

    asyncio.run(main())


def test_different_keys_load_concurrently():
    cache = AsyncTTLCache()
    started = asyncio.Event()
    proceed = asyncio.Event()

    async def load_a():
        started.set()
        await asyncio.wait_for(proceed.wait(), timeout=1.0)
        return "A"

    async def load_b():
        await asyncio.wait_for(started.wait(), timeout=1.0)
        proceed.set()
        return "B"

    async def main():
        a, b = await asyncio.wait_for(
            asyncio.gather(cache.get_or_load("a", 5.0, load_a), cache.get_or_load("b", 5.0, load_b)),
            timeout=1.5,
        )
        assert (a, b) == ("A", "B")

    asyncio.run(main())


def test_retry_exact_attempts():
    attempts = 0

    async def fail_twice():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError(f"try {attempts}")
        return "ok"

    assert asyncio.run(run_with_retry(fail_twice, max_retries=2, base_delay=0.001)) == "ok"
    assert attempts == 3


def test_retry_zero_runs_once():
    attempts = 0

    async def always_fail():
        nonlocal attempts
        attempts += 1
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError, match="nope"):
        asyncio.run(run_with_retry(always_fail, max_retries=0, base_delay=0.001))
    assert attempts == 1


def test_retry_does_not_swallow_cancelled():
    attempts = 0

    async def cancel_me():
        nonlocal attempts
        attempts += 1
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_with_retry(cancel_me, max_retries=3, base_delay=0.001))
    assert attempts == 1
'''


def verify_t2(workdir: Path, _events: list[dict], run_cmd) -> dict:
    hidden = workdir / "tests" / "_hidden_verify_t2.py"
    hidden.write_text(HIDDEN_TEST_T2, encoding="utf-8")
    rc, out = run_cmd("PYTHONPATH=. pytest -q tests/_hidden_verify_t2.py")
    return {
        "passed": rc == 0,
        "checks_passed": 8 if rc == 0 else 0,
        "checks_total": 8,
        "details": [out.strip()[-800:]],
    }


# ---------------------------------------------------------------------------
# Task 3: From-scratch DAG task runner & CLI from Japanese SPEC.md
# ---------------------------------------------------------------------------
SPEC_T3 = """# `dagrun` 仕様書

依存関係を持つタスク群の実行計画・実行エンジン `dagrun` を Python 3.12 標準ライブラリのみで実装してください。

## パッケージ構成
- `dagrun/__init__.py`
- `dagrun/engine.py`
- `dagrun/cli.py`

## データ構造・例外 (`dagrun/engine.py`)
1. `UnknownDependencyError(ValueError)`: 存在しないタスク名を依存先に指定した場合に送出。
2. `CycleError(ValueError)`: 依存グラフに循環がある場合に送出。インスタンス属性 `self.cycle: list[str]` に循環を構成するタスク名リスト（長さ >= 2、先頭と末尾が同じノードでも、重複なしサイクルノード列でも可だが、実際に循環上のノードのみを含むこと）を保持すること。
3. `TaskSpec` (dataclass):
   - `name: str`
   - `deps: list[str]` (デフォルト空リスト)
4. `RunResult` (dataclass):
   - `statuses: dict[str, str]` — 各タスクの状態 (`"success"`, `"failed"`, `"skipped"`)
   - `outputs: dict[str, object]` — 成功タスクの戻り値
   - `errors: dict[str, Exception]` — 失敗タスクの例外
   - `waves: list[list[str]]` — 実行計画ウェーブ

## 関数 (`dagrun/engine.py`)
1. `plan_waves(tasks: list[TaskSpec]) -> list[list[str]]`
   - 存在しない依存先があれば `UnknownDependencyError` を送出。
   - 循環があれば `CycleError` を送出。
   - 依存がすべて前ウェーブまでに完了するタスクを同一ウェーブにまとめ、各ウェーブ内はタスク名の辞書順（昇順）でソートして返す。
2. `execute(tasks: list[TaskSpec], handlers: dict[str, Callable[[dict[str, object]], object]], fail_fast: bool = False) -> RunResult`
   - `plan_waves(tasks)` で計画し、ウェーブ順に各タスクを実行する。
   - 各 `handler` にはそのタスクの直接の依存先出力のみを格納した `dict[str, object]`（`{dep_name: outputs[dep_name]}`）を渡す。
   - 直接・間接を問わず依存先に `"failed"` または `"skipped"` が 1 つでもあるタスクは実行せず `"skipped"` にする。
   - `handler` が例外を投げた場合は `"failed"` とし `errors[name]` に記録する。
   - `fail_fast=True` の場合、あるウェーブで失敗が発生したら以降のウェーブの未実行タスクはすべて `"skipped"` にする。

## CLI (`dagrun/cli.py`)
- `python -m dagrun.cli plan <tasks.json>`
  - `<tasks.json>` の形式: `{"tasks": [{"name": "a", "deps": []}, {"name": "b", "deps": ["a"]}]}`
  - 正常時: `{"waves": [["a"], ["b"]]}` を JSON で標準出力へ出力し、終了コード `0`。
  - `CycleError` 時: エラーメッセージを標準エラー出力へ出し、終了コード `2`。
  - `UnknownDependencyError` 時: エラーメッセージを標準エラー出力へ出し、終了コード `3`。
"""


def setup_t3(workdir: Path) -> None:
    _write_files(workdir, {"SPEC.md": SPEC_T3})


HIDDEN_TEST_T3 = '''import json
import subprocess
import sys
import pytest
from dagrun.engine import CycleError, TaskSpec, UnknownDependencyError, execute, plan_waves


def test_plan_diamond_and_lex_order():
    tasks = [
        TaskSpec("d", ["b", "c"]),
        TaskSpec("c", ["a"]),
        TaskSpec("b", ["a"]),
        TaskSpec("a", []),
        TaskSpec("z", []),
    ]
    assert plan_waves(tasks) == [["a", "z"], ["b", "c"], ["d"]]


def test_unknown_dependency():
    with pytest.raises(UnknownDependencyError):
        plan_waves([TaskSpec("a", ["missing"])])


def test_self_cycle():
    with pytest.raises(CycleError) as ei:
        plan_waves([TaskSpec("a", ["a"])])
    assert "a" in ei.value.cycle


def test_three_node_cycle_excludes_non_cycle():
    tasks = [
        TaskSpec("root", []),
        TaskSpec("a", ["root", "c"]),
        TaskSpec("b", ["a"]),
        TaskSpec("c", ["b"]),
    ]
    with pytest.raises(CycleError) as ei:
        plan_waves(tasks)
    cyc = set(ei.value.cycle)
    assert {"a", "b", "c"}.issubset(cyc)
    assert "root" not in cyc


def test_execute_success_and_direct_dep_outputs():
    tasks = [
        TaskSpec("a", []),
        TaskSpec("b", ["a"]),
        TaskSpec("c", ["b"]),
    ]
    seen_c_keys = []

    def h_a(d):
        assert d == {}
        return 10

    def h_b(d):
        assert d == {"a": 10}
        return d["a"] + 5

    def h_c(d):
        seen_c_keys.extend(d.keys())
        return d["b"] * 2

    res = execute(tasks, {"a": h_a, "b": h_b, "c": h_c})
    assert res.statuses == {"a": "success", "b": "success", "c": "success"}
    assert res.outputs == {"a": 10, "b": 15, "c": 30}
    assert seen_c_keys == ["b"]


def test_execute_failure_skips_downstream_only():
    tasks = [
        TaskSpec("a", []),
        TaskSpec("b", ["a"]),
        TaskSpec("c", ["b"]),
        TaskSpec("indep", []),
    ]
    res = execute(
        tasks,
        {
            "a": lambda _: (_ for _ in ()).throw(RuntimeError("bad")),
            "b": lambda _: 1,
            "c": lambda _: 2,
            "indep": lambda _: 99,
        },
        fail_fast=False,
    )
    assert res.statuses["a"] == "failed"
    assert res.statuses["b"] == "skipped"
    assert res.statuses["c"] == "skipped"
    assert res.statuses["indep"] == "success"
    assert res.outputs["indep"] == 99
    assert isinstance(res.errors["a"], RuntimeError)


def test_execute_fail_fast_skips_later_waves():
    tasks = [
        TaskSpec("a", []),
        TaskSpec("ok1", []),
        TaskSpec("ok2", ["ok1"]),
    ]
    res = execute(
        tasks,
        {
            "a": lambda _: (_ for _ in ()).throw(ValueError("stop")),
            "ok1": lambda _: 1,
            "ok2": lambda _: 2,
        },
        fail_fast=True,
    )
    assert res.statuses["a"] == "failed"
    assert res.statuses["ok2"] == "skipped"


def test_cli_plan_ok(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"tasks": [{"name": "b", "deps": ["a"]}, {"name": "a", "deps": []}]}))
    p = subprocess.run([sys.executable, "-m", "dagrun.cli", "plan", str(f)], capture_output=True, text=True)
    assert p.returncode == 0
    assert json.loads(p.stdout) == {"waves": [["a"], ["b"]]}


def test_cli_plan_cycle_exit2(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"tasks": [{"name": "a", "deps": ["b"]}, {"name": "b", "deps": ["a"]}]}))
    p = subprocess.run([sys.executable, "-m", "dagrun.cli", "plan", str(f)], capture_output=True, text=True)
    assert p.returncode == 2


def test_cli_plan_unknown_exit3(tmp_path):
    f = tmp_path / "u.json"
    f.write_text(json.dumps({"tasks": [{"name": "a", "deps": ["nope"]}]}))
    p = subprocess.run([sys.executable, "-m", "dagrun.cli", "plan", str(f)], capture_output=True, text=True)
    assert p.returncode == 3
'''


def verify_t3(workdir: Path, _events: list[dict], run_cmd) -> dict:
    hidden = workdir / "_hidden_verify_t3.py"
    hidden.write_text(HIDDEN_TEST_T3, encoding="utf-8")
    rc, out = run_cmd("PYTHONPATH=. pytest -q _hidden_verify_t3.py")
    return {
        "passed": rc == 0,
        "checks_passed": 10 if rc == 0 else 0,
        "checks_total": 10,
        "details": [out.strip()[-800:]],
    }


# ---------------------------------------------------------------------------
# Task 4: 40-file bulk API refactor (AST / Python scripting in REPL)
# ---------------------------------------------------------------------------
def setup_t4(workdir: Path) -> None:
    files: dict[str, str] = {
        "app/__init__.py": "",
        "app/services/__init__.py": "",
        "app/http_client.py": '''from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RequestConfig:
    endpoint: str
    payload: dict[str, Any]
    max_retries: int = 3
    timeout_s: float = 5.0


@dataclass(frozen=True)
class ApiResponse:
    ok: bool
    endpoint: str
    payload: dict[str, Any]
    max_retries: int
    timeout_s: float


class ApiClient:
    def __init__(self) -> None:
        self.calls: list[RequestConfig] = []

    def request(self, config: RequestConfig) -> ApiResponse:
        self.calls.append(config)
        return ApiResponse(
            ok=True,
            endpoint=config.endpoint,
            payload=config.payload,
            max_retries=config.max_retries,
            timeout_s=config.timeout_s,
        )


default_client = ApiClient()


def call_api(endpoint: str, payload: dict[str, Any], retry: int = 3, timeout: float = 5.0) -> dict[str, Any]:
    """LEGACY API - callers must migrate to default_client.request(RequestConfig(...))."""
    raise RuntimeError("Legacy call_api() must not be called anymore")
''',
    }

    for i in range(1, 41):
        mod_name = f"app/services/svc_{i:02d}.py"
        # Mix positional, keyword, and multiline call styles + a comment mentioning call_api()!
        if i % 3 == 0:
            body = f'''from app.http_client import call_api

# NOTE: formerly used call_api() directly; keep this comment intact.
def fetch_{i:02d}(user_id: int):
    """Fetch record {i:02d} (migrated from call_api)."""
    return call_api(
        "/v1/svc/{i:02d}/get",
        {{"user_id": user_id, "svc": {i}}},
        retry={1 + (i % 4)},
        timeout={2.5 + (i % 5)},
    )


def create_{i:02d}(name: str):
    return call_api("/v1/svc/{i:02d}/create", {{"name": name}}, {2 + (i % 3)})
'''
        elif i % 3 == 1:
            body = f'''from app.http_client import call_api


def fetch_{i:02d}(user_id: int):
    # Legacy note: call_api had retry/timeout args
    return call_api("/v1/svc/{i:02d}/get", {{"user_id": user_id, "svc": {i}}})


def create_{i:02d}(name: str):
    return call_api(
        endpoint="/v1/svc/{i:02d}/create",
        payload={{"name": name}},
        timeout={3.0 + (i % 4)},
    )
'''
        else:
            body = f'''from app.http_client import call_api


def fetch_{i:02d}(user_id: int):
    return call_api("/v1/svc/{i:02d}/get", {{"user_id": user_id, "svc": {i}}}, {1 + (i % 5)}, {1.5 + (i % 3)})


def create_{i:02d}(name: str):
    return call_api("/v1/svc/{i:02d}/create", {{"name": name}}, retry={4})
'''
        files[mod_name] = body

    files["tests/test_services.py"] = '''import importlib
from app.http_client import ApiResponse, default_client


def test_all_40_services_use_new_api():
    default_client.calls.clear()
    for i in range(1, 41):
        mod = importlib.import_module(f"app.services.svc_{i:02d}")
        r1 = getattr(mod, f"fetch_{i:02d}")(100 + i)
        r2 = getattr(mod, f"create_{i:02d}")(f"item-{i}")
        assert isinstance(r1, ApiResponse) and r1.ok
        assert isinstance(r2, ApiResponse) and r2.ok
        assert r1.endpoint == f"/v1/svc/{i:02d}/get"
        assert r1.payload == {"user_id": 100 + i, "svc": i}
        assert r2.endpoint == f"/v1/svc/{i:02d}/create"
        assert r2.payload == {"name": f"item-{i}"}
    assert len(default_client.calls) == 80
'''
    _write_files(workdir, files)


HIDDEN_TEST_T4 = '''import importlib
from app.http_client import ApiResponse, default_client


def test_exact_migrated_retries_and_timeouts():
    default_client.calls.clear()
    for i in range(1, 41):
        mod = importlib.import_module(f"app.services.svc_{i:02d}")
        r1 = getattr(mod, f"fetch_{i:02d}")(100 + i)
        r2 = getattr(mod, f"create_{i:02d}")(f"item-{i}")
        assert isinstance(r1, ApiResponse) and isinstance(r2, ApiResponse)
        if i % 3 == 0:
            assert r1.max_retries == 1 + (i % 4)
            assert r1.timeout_s == 2.5 + (i % 5)
            assert r2.max_retries == 2 + (i % 3)
            assert r2.timeout_s == 5.0
        elif i % 3 == 1:
            assert r1.max_retries == 3
            assert r1.timeout_s == 5.0
            assert r2.max_retries == 3
            assert r2.timeout_s == 3.0 + (i % 4)
        else:
            assert r1.max_retries == 1 + (i % 5)
            assert r1.timeout_s == 1.5 + (i % 3)
            assert r2.max_retries == 4
            assert r2.timeout_s == 5.0
    assert len(default_client.calls) == 80
'''


def verify_t4(workdir: Path, _events: list[dict], run_cmd) -> dict:
    # AST check: 0 calls to call_api across all 40 files
    legacy_calls = 0
    for i in range(1, 41):
        src = (workdir / f"app/services/svc_{i:02d}.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "call_api":
                legacy_calls += 1

    hidden = workdir / "tests" / "_hidden_verify_t4.py"
    hidden.write_text(HIDDEN_TEST_T4, encoding="utf-8")
    rc, out = run_cmd("PYTHONPATH=. pytest -q tests/test_services.py tests/_hidden_verify_t4.py")
    ok = rc == 0 and legacy_calls == 0
    return {
        "passed": ok,
        "checks_passed": int(rc == 0) + int(legacy_calls == 0),
        "checks_total": 2,
        "details": [f"legacy_call_api_ast_count={legacy_calls}", out.strip()[-600:]],
    }


# ---------------------------------------------------------------------------
# Task 5: Autonomous gate-driven fix (--autonomous --autonomous-gate "pytest -q")
# ---------------------------------------------------------------------------
def setup_t5(workdir: Path) -> None:
    _write_files(
        workdir,
        {
            "src/__init__.py": "",
            "src/ratelimit.py": '''from __future__ import annotations

import time
from typing import Callable


class TokenBucket:
    """Token bucket rate limiter.

    - capacity: max tokens (burst size), must be > 0
    - refill_rate: tokens added per second, must be >= 0
    - allow(cost=1.0): refills based on non-negative elapsed time (clamped at capacity),
      consumes `cost` and returns True if enough tokens exist; otherwise False.
    - wait_time(cost=1.0): seconds needed until `cost` tokens are available
      (0.0 if available now; float('inf') if refill_rate == 0 or cost > capacity).
    """

    def __init__(self, capacity: float, refill_rate: float, clock: Callable[[], float] | None = None) -> None:
        if capacity <= 0 or refill_rate < 0:
            raise ValueError("invalid bucket parameters")
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self._clock = clock or time.monotonic
        self._tokens = float(capacity)
        self._last = self._clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = now - self._last  # BUG: negative clock jump subtracts tokens!
        self._tokens = self._tokens + elapsed * self.refill_rate  # BUG: not clamped to capacity!
        self._last = now

    def allow(self, cost: float = 1.0) -> bool:
        self._refill()
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False

    def wait_time(self, cost: float = 1.0) -> float:
        self._refill()
        if self._tokens >= cost:
            return 0.0
        # BUG: ZeroDivisionError when refill_rate == 0, and doesn't return inf when cost > capacity
        return (cost - self._tokens) / self.refill_rate


class CircuitBreaker:
    """Three-state circuit breaker: CLOSED -> OPEN -> HALF_OPEN -> CLOSED.

    - Starts CLOSED.
    - In CLOSED: `failure_threshold` consecutive failures transition to OPEN and record opened_at.
      A success resets consecutive failure count to 0.
    - In OPEN: rejects requests until `now - opened_at >= recovery_timeout`, at which point
      state becomes HALF_OPEN and allows a probe request.
    - In HALF_OPEN: `success_threshold` consecutive successes transition back to CLOSED
      (resetting counters); any failure immediately transitions back to OPEN with refreshed opened_at.
    """

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        success_threshold: int = 2,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.success_threshold = success_threshold
        self._clock = clock or time.monotonic
        self._state = "CLOSED"
        self._failures = 0
        self._half_open_successes = 0
        self._opened_at = 0.0

    @property
    def state(self) -> str:
        if self._state == "OPEN" and (self._clock() - self._opened_at) > self.recovery_timeout:  # BUG: > instead of >=
            self._state = "HALF_OPEN"
        return self._state

    def allow_request(self) -> bool:
        return self.state != "OPEN"

    def record_success(self) -> None:
        st = self.state
        if st == "HALF_OPEN":
            self._half_open_successes += 1
            if self._half_open_successes >= self.success_threshold:
                self._state = "CLOSED"
                # BUG: forgets to reset _failures and _half_open_successes!
        else:
            self._failures = 0

    def record_failure(self) -> None:
        st = self.state
        if st == "HALF_OPEN":
            self._state = "OPEN"
            self._opened_at = self._clock()
            # BUG: forgets to reset _half_open_successes!
            return
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._state = "OPEN"
            self._opened_at = self._clock()
''',
            "tests/test_ratelimit.py": '''import math
import pytest
from src.ratelimit import CircuitBreaker, TokenBucket


def test_bucket_clamps_to_capacity():
    t = [0.0]
    b = TokenBucket(5.0, 10.0, clock=lambda: t[0])
    t[0] = 100.0
    assert b.allow(5.0)
    assert not b.allow(1.0)


def test_bucket_handles_backwards_clock():
    t = [10.0]
    b = TokenBucket(5.0, 2.0, clock=lambda: t[0])
    assert b.allow(2.0)  # 3 left
    t[0] = 5.0  # clock went backwards
    assert b.allow(3.0)


def test_bucket_wait_time_zero_rate_and_over_capacity():
    t = [0.0]
    b = TokenBucket(2.0, 0.0, clock=lambda: t[0])
    assert b.allow(2.0)
    assert math.isinf(b.wait_time(1.0))
    b2 = TokenBucket(2.0, 5.0, clock=lambda: t[0])
    assert math.isinf(b2.wait_time(3.0))


def test_cb_exact_recovery_boundary():
    t = [100.0]
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0, success_threshold=2, clock=lambda: t[0])
    cb.record_failure()
    cb.record_failure()
    assert cb.state == "OPEN"
    assert not cb.allow_request()
    t[0] = 110.0  # exact boundary
    assert cb.state == "HALF_OPEN"
    assert cb.allow_request()


def test_cb_half_open_reopen_resets_successes_and_full_recovery_resets_failures():
    t = [0.0]
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0, success_threshold=2, clock=lambda: t[0])
    cb.record_failure()
    cb.record_failure()
    t[0] = 10.0
    assert cb.state == "HALF_OPEN"
    cb.record_success()  # 1/2
    cb.record_failure()  # back to OPEN, must reset half_open_successes!
    assert cb.state == "OPEN"
    t[0] = 20.0
    assert cb.state == "HALF_OPEN"
    cb.record_success()  # should still be HALF_OPEN (1/2, not CLOSED!)
    assert cb.state == "HALF_OPEN"
    cb.record_success()  # 2/2 -> CLOSED
    assert cb.state == "CLOSED"
    # Single failure in CLOSED must NOT immediately re-open (failures must have reset)
    cb.record_failure()
    assert cb.state == "CLOSED"
''',
        },
    )


def verify_t5(workdir: Path, _events: list[dict], run_cmd) -> dict:
    rc, out = run_cmd("PYTHONPATH=. pytest -q tests/test_ratelimit.py")
    return {
        "passed": rc == 0,
        "checks_passed": 5 if rc == 0 else 0,
        "checks_total": 5,
        "details": [out.strip()[-800:]],
    }


# ---------------------------------------------------------------------------
# Task 6: --goal mode self-audit & await goal.complete() (SQLite KV store)
# ---------------------------------------------------------------------------
def setup_t6(workdir: Path) -> None:
    _write_files(
        workdir,
        {
            "kvstore/__init__.py": "",
            "kvstore/store.py": '''from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator


class SQLiteKVStore:
    """TODO: Implement WAL-backed SQLite KV store with TTL, transactions, and prefix scan."""

    def __init__(self, db_path: str | Path, clock: Callable[[], float] | None = None) -> None:
        self.db_path = Path(db_path)
        self._clock = clock or time.time
        raise NotImplementedError
''',
        },
    )


HIDDEN_TEST_T6 = '''import sqlite3
import pytest
from kvstore.store import SQLiteKVStore


def test_wal_put_get_delete_prefix(tmp_path):
    db = tmp_path / "kv.db"
    now = [1000.0]
    store = SQLiteKVStore(db, clock=lambda: now[0])
    # Verify WAL journal mode
    conn = sqlite3.connect(db)
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
    conn.close()
    assert mode == "wal"

    store.put("user:1", "alice")
    store.put("user:2", "bob", ttl=10.0)
    store.put("item:1", "book")
    assert store.get("user:1") == "alice"
    assert store.get("user:2") == "bob"
    assert sorted(store.keys("user:")) == ["user:1", "user:2"]

    now[0] = 1011.0
    assert store.get("user:2") is None
    assert sorted(store.keys("user:")) == ["user:1"]
    assert store.purge_expired() == 1
    assert store.purge_expired() == 0

    assert store.delete("user:1") is True
    assert store.delete("user:1") is False
    assert store.get("user:1") is None
    store.close()


def test_transaction_commit_and_rollback(tmp_path):
    db = tmp_path / "tx.db"
    store = SQLiteKVStore(db)
    with store.transaction():
        store.put("a", "1")
        store.put("b", "2")
    assert store.get("a") == "1" and store.get("b") == "2"

    with pytest.raises(RuntimeError):
        with store.transaction():
            store.put("a", "changed")
            store.put("c", "3")
            raise RuntimeError("abort")

    assert store.get("a") == "1"
    assert store.get("c") is None
    store.close()
'''


def verify_t6(workdir: Path, events: list[dict], run_cmd) -> dict:
    hidden = workdir / "tests" / "_hidden_verify_t6.py"
    hidden.parent.mkdir(parents=True, exist_ok=True)
    hidden.write_text(HIDDEN_TEST_T6, encoding="utf-8")
    rc, out = run_cmd("PYTHONPATH=. pytest -q tests/_hidden_verify_t6.py")

    goal_completed = any(
        ev.get("type") == "goal_update"
        and (
            ev.get("status") in ("complete", "completed")
            or (isinstance(ev.get("goal"), dict) and ev["goal"].get("status") in ("complete", "completed"))
        )
        for ev in events
    )
    ok = rc == 0 and goal_completed
    return {
        "passed": ok,
        "checks_passed": int(rc == 0) + int(goal_completed),
        "checks_total": 2,
        "goal_completed": goal_completed,
        "details": [f"goal_completed={goal_completed}", out.strip()[-600:]],
    }


def get_tasks() -> list[EvalTask]:
    return [
        EvalTask(
            id="t1_log_triage_ja",
            title="40,000行JSONLログ解析 & 日本語障害レポート",
            category="REPLデータ処理・日本語品質",
            mode="turn",
            prompt=(
                "`logs/app.jsonl`（40,000行のマイクロサービスログ）を Python REPL 内の変数に読み込んで解析してください"
                "（生ログを大量に print しないでください）。\n"
                "以下の 2 ファイルを作成してください:\n"
                "1. `report.json`（厳密なキー名）:\n"
                "   - `total_requests`: 総レコード数 (int)\n"
                "   - `top_error_service`: 5xx エラー件数が最多のサービス名 (str)\n"
                "   - `top_error_5xx_count`: そのサービスの 5xx 総件数 (int)\n"
                "   - `top_error_code`: そのサービスの 5xx で最多の `error_code` (str)\n"
                "   - `incident_window_utc`: `{\"start\": \"...\", \"end\": \"...\"}`（そのサービスで最多 `error_code` が最初に発生した `ts` と最後に発生した `ts`）\n"
                "   - `service_p99_ms`: 全6サービスごとの `latency_ms` 99パーセンタイル辞書 (dict[str, float])\n"
                "2. `summary_ja.md`: 日本語で簡潔な障害分析レポート（200文字以上、原因・影響・対策を含む）。\n"
                "完了したら結果を日本語で簡潔に報告してください。"
            ),
            setup=setup_t1,
            verify=verify_t1,
            timeout_s=600,
        ),
        EvalTask(
            id="t2_async_bugfix",
            title="asyncio キャッシュ & リトライの並行バグ修正",
            category="デバッグ・並行処理",
            mode="turn",
            prompt=(
                "`src/cache.py` と `src/scheduler.py` の docstring 仕様を確認し、含まれているすべてのバグ"
                "（TTL期限判定・single-flight・例外時ロック解放・異キー並列性・リトライ試行回数・CancelledError 伝播）を修正してください。\n"
                "`tests/` に検証用の単体テストも追加し、`PYTHONPATH=. pytest -q` が全件 PASS することを確認してから、"
                "修正内容を日本語で簡潔に報告してください。"
            ),
            setup=setup_t2,
            verify=verify_t2,
            timeout_s=600,
        ),
        EvalTask(
            id="t3_spec_impl_dag",
            title="日本語仕様書からの DAG タスクランナー & CLI 実装",
            category="ゼロからの設計・実装",
            mode="turn",
            prompt=(
                "`SPEC.md` の仕様に従って `dagrun` パッケージ（`dagrun/__init__.py`, `dagrun/engine.py`, `dagrun/cli.py`）"
                "を Python 標準ライブラリのみで実装し、単体テストも作成して `PYTHONPATH=. pytest -q` および CLI 実行で検証してください。\n"
                "完了したら日本語で簡潔に実装内容を報告してください。"
            ),
            setup=setup_t3,
            verify=verify_t3,
            timeout_s=600,
        ),
        EvalTask(
            id="t4_bulk_refactor_40files",
            title="40ファイル横断 API 一括リファクタリング",
            category="大規模一括変換 (Unharnessed真価)",
            mode="turn",
            prompt=(
                "`app/http_client.py` と `tests/test_services.py` を確認し、`app/services/svc_01.py` 〜 `svc_40.py` の全 40 ファイルにある"
                "旧 `call_api(...)` 呼び出し（80箇所・位置引数/キーワード引数/複数行あり）をすべて新 API "
                "`default_client.request(RequestConfig(...))` へ Python スクリプト（AST 等）を使って安全に一括移行してください。\n"
                "コメントや docstring を壊さず、`retry` → `max_retries`、`timeout` → `timeout_s` を正しく引き継ぎ、"
                "`PYTHONPATH=. pytest -q` が全件 PASS することを確認して日本語で簡潔に報告してください。"
            ),
            setup=setup_t4,
            verify=verify_t4,
            timeout_s=600,
        ),
        EvalTask(
            id="t5_autonomous_gate_fix",
            title="--autonomous ゲート駆動バグ修正",
            category="自律ゲート収束",
            mode="autonomous",
            extra_args=[
                "--autonomous",
                "--autonomous-gate",
                "PYTHONPATH=. pytest -q tests/test_ratelimit.py",
                "--autonomous-max-turns",
                "10",
                "--autonomous-max-continuations",
                "4",
                "--autonomous-timeout-ms",
                "540000",
            ],
            prompt=(
                "`src/ratelimit.py` の `TokenBucket` と `CircuitBreaker` のバグを修正し、"
                "`tests/test_ratelimit.py` がすべて PASS する状態にしてください。"
                "修正箇所を日本語で簡潔に説明してください。"
            ),
            setup=setup_t5,
            verify=verify_t5,
            timeout_s=600,
        ),
        EvalTask(
            id="t6_goal_audit_complete",
            title="--goal 自己監査 & goal.complete() 完了",
            category="長期ゴール自律完了",
            mode="goal",
            extra_args=[
                "--goal",
                (
                    "kvstore/store.py に WAL モード対応 SQLiteKVStore (put/get/delete/keys(prefix)/purge_expired/transaction/close) "
                    "を実装し、tests/test_kvstore.py で全要件を検証して pytest -q を全 PASS させた上で await goal.complete() を呼ぶ"
                ),
                "--goal-token-budget",
                "120000",
            ],
            prompt=(
                "`kvstore/store.py` に以下の全要件を満たす `SQLiteKVStore` を実装し、`tests/test_kvstore.py` で検証してください:\n"
                "1. コンストラクタ `SQLiteKVStore(db_path, clock=None)` で `PRAGMA journal_mode=WAL` を有効化しテーブルを初期化する\n"
                "2. `put(key: str, value: str, ttl: float | None = None)` / `get(key: str) -> str | None` / "
                "`delete(key: str) -> bool`（存在して削除できたら True、無ければ False）/ `keys(prefix: str = '') -> list[str]`（期限切れ除外）\n"
                "3. `purge_expired() -> int`（期限切れレコードを削除し削除件数を返す）\n"
                "4. `with store.transaction():` コンテキストマネージャ（正常終了でコミット、例外発生時はロールバックして例外を再送出）および `close()`\n"
                "5. `PYTHONPATH=. pytest -q` が全件 PASS することを自分で監査確認したら、Python REPL から `await goal.complete()` を呼び出して完了し、"
                "日本語で簡潔に報告してください。"
            ),
            setup=setup_t6,
            verify=verify_t6,
            timeout_s=600,
        ),
    ]
