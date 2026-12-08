#!/usr/bin/env python3
"""Run the 6-task Unharnessed coding-agent evaluation suite in isolated Docker containers
against a local Splash server (Qwen4-35B-A3B-4bit)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from tasks import EvalTask, get_tasks  # noqa: E402


def load_ja_auditor():
    spec = importlib.util.spec_from_file_location("patch_zh", str(REPO_ROOT / "scripts" / "patch-qwen4-zh-ban.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.is_han, mod.build_jp_safe_kanji()


def get_splash_status(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def diff_splash(before: dict, after: dict, output_tokens: int) -> dict:
    mtb, mta = before.get("model_timing", {}), after.get("model_timing", {})
    scb, sca = before.get("scheduler", {}), after.get("scheduler", {})
    sb, sa = before.get("streamed_experts", {}), after.get("streamed_experts", {})
    db, da = sb.get("decode", {}), sa.get("decode", {})

    dec_wall_s = (
        mta.get("decode", {}).get("total_wall_ms", 0.0)
        - mtb.get("decode", {}).get("total_wall_ms", 0.0)
    ) / 1000.0
    pre_wall_s = (
        mta.get("prefill", {}).get("total_wall_ms", 0.0)
        - mtb.get("prefill", {}).get("total_wall_ms", 0.0)
    ) / 1000.0
    dec_cyc = sca.get("decode_batches", 0) - scb.get("decode_batches", 0)
    pre_rows = sca.get("prefill_rows", 0) - scb.get("prefill_rows", 0)

    routed = da.get("routed", 0) - db.get("routed", 0)
    read = da.get("read", 0) - db.get("read", 0)
    prefetched = da.get("prefetched", 0) - db.get("prefetched", 0)
    phys_gb = after.get("memory_governor", {}).get("host_telemetry", {}).get("phys_footprint_bytes", 0) / 1e9

    return {
        "decode_tokens": output_tokens,
        "decode_cycles": dec_cyc,
        "decode_wall_s": round(dec_wall_s, 2),
        "decode_tps": round(output_tokens / dec_wall_s, 2) if dec_wall_s > 0 else 0.0,
        "tokens_per_cycle": round(output_tokens / dec_cyc, 2) if dec_cyc > 0 else 0.0,
        "prefill_tokens": pre_rows,
        "prefill_wall_s": round(pre_wall_s, 2),
        "prefill_tps": round(pre_rows / pre_wall_s, 1) if pre_wall_s > 0 else 0.0,
        "expert_hit_pct": round(100.0 * (routed - read) / routed, 1) if routed > 0 else 0.0,
        "expert_prefetch_pct": round(100.0 * prefetched / read, 1) if read > 0 else 0.0,
        "phys_footprint_gb": round(phys_gb, 3),
    }


def parse_events(raw_stdout: str) -> tuple[list[dict], dict]:
    events: list[dict] = []
    for line in raw_stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    turns = 0
    tool_calls = 0
    tool_errors = 0
    provider_errors: list[str] = []
    input_tokens = 0
    cache_read_tokens = 0
    output_tokens = 0
    max_turn_output = 0
    length_stops = 0
    thinking_chars = 0
    assistant_texts: list[str] = []
    goal_statuses: list[str] = []

    for ev in events:
        etype = ev.get("type")
        if etype == "turn_end":
            turns += 1
            msg = ev.get("message") or {}
            usage = msg.get("usage") or {}
            input_tokens += int(usage.get("input") or 0)
            cache_read_tokens += int(usage.get("cacheRead") or 0)
            out_tok = int(usage.get("output") or 0)
            output_tokens += out_tok
            if out_tok > max_turn_output:
                max_turn_output = out_tok
            if msg.get("stopReason") == "length":
                length_stops += 1
            if msg.get("stopReason") == "error" and msg.get("errorMessage"):
                provider_errors.append(str(msg["errorMessage"]))
            for block in msg.get("content") or []:
                btype = block.get("type")
                if btype == "toolCall":
                    tool_calls += 1
                elif btype == "thinking":
                    thinking_chars += len(block.get("thinking") or "")
                elif btype == "text":
                    txt = block.get("text") or ""
                    if txt.strip():
                        assistant_texts.append(txt)
            for tr in ev.get("toolResults") or []:
                if tr.get("isError"):
                    tool_errors += 1
        elif etype == "goal_update":
            st = ev.get("status")
            if not st and isinstance(ev.get("goal"), dict):
                st = ev["goal"].get("status")
            if st:
                goal_statuses.append(str(st))

    total_prompt = input_tokens + cache_read_tokens
    metrics = {
        "turns": turns,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "provider_errors": provider_errors,
        "input_tokens": input_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_hit_pct": round(100.0 * cache_read_tokens / total_prompt, 1) if total_prompt > 0 else 0.0,
        "output_tokens": output_tokens,
        "max_turn_output": max_turn_output,
        "length_stops": length_stops,
        "thinking_chars": thinking_chars,
        "goal_statuses": goal_statuses,
        "final_text": assistant_texts[-1] if assistant_texts else "",
        "all_assistant_text": "\n".join(assistant_texts),
    }
    return events, metrics


def run_task(
    task: EvalTask,
    *,
    port: int,
    image: str,
    model: str,
    thinking: str,
    max_tokens: int,
    no_timeout: bool,
    timeout_override: int | None,
    work_root: Path,
    out_dir: Path,
    is_han,
    jp_safe: set[str],
) -> dict:
    workdir = work_root / task.id
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    task.setup(workdir)

    # Initialize git repo inside workspace (required by --autonomous snapshot logic)
    subprocess.run(
        ["git", "init", "-q"],
        cwd=workdir,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Eval Setup"], cwd=workdir, check=True)
    subprocess.run(["git", "config", "user.email", "setup@example.local"], cwd=workdir, check=True)
    subprocess.run(["git", "add", "-A"], cwd=workdir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial workspace"], cwd=workdir, check=True)

    # Wait until Splash has no lingering active requests from any previous run
    for _ in range(30):
        sb = get_splash_status(port)
        if not sb.get("active_requests"):
            break
        time.sleep(1)

    cname = f"uh-eval-{task.id}"
    subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        cname,
        "--add-host=host.docker.internal:host-gateway",
        "-v",
        f"{workdir}:/workspace",
        "-w",
        "/workspace",
        "-e",
        "UNHARNESSED_OFFLINE=1",
        "-e",
        f"SPLASH_BASE_URL=http://host.docker.internal:{port}/v1",
        "-e",
        f"SPLASH_MODEL_ID={model}",
        "-e",
        f"SPLASH_MAX_TOKENS={max_tokens}",
        image,
        "unharnessed",
        "--offline",
        "--no-session",
        "--provider",
        "splash",
        "--model",
        model,
        "--thinking",
        thinking,
        "--mode",
        "json",
        *task.extra_args,
        "-p",
        task.prompt,
    ]

    t0 = time.perf_counter()
    timed_out = False
    eff_timeout = None if no_timeout else (timeout_override if timeout_override is not None else task.timeout_s)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=eff_timeout,
        )
        rc = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -1
        stdout = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Allow Splash to observe TCP disconnect and cancel the in-flight request
        for _ in range(15):
            if not get_splash_status(port).get("active_requests"):
                break
            time.sleep(0.5)
    wall_s = round(time.perf_counter() - t0, 2)

    (out_dir / f"{task.id}.events.jsonl").write_text(stdout, encoding="utf-8")
    if stderr.strip():
        (out_dir / f"{task.id}.stderr.log").write_text(stderr, encoding="utf-8")

    events, uh_metrics = parse_events(stdout)

    sa = get_splash_status(port)
    splash_delta = diff_splash(sb, sa, uh_metrics["output_tokens"])

    def run_in_container(shell_cmd: str) -> tuple[int, str]:
        p = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{workdir}:/workspace",
                "-w",
                "/workspace",
                "--entrypoint",
                "sh",
                image,
                "-c",
                shell_cmd,
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return p.returncode, p.stdout + ("\n" + p.stderr if p.stderr else "")

    verify_res = task.verify(workdir, events, run_in_container)

    # Audit Japanese text (assistant outputs + summary_ja.md if present)
    ja_corpus = uh_metrics["all_assistant_text"]
    md_path = workdir / "summary_ja.md"
    if md_path.is_file():
        ja_corpus += "\n" + md_path.read_text(encoding="utf-8")
    bad_han = [c for c in ja_corpus if is_han(c) and c not in jp_safe]
    hangul = [c for c in ja_corpus if ("\uAC00" <= c <= "\uD7A3") or ("\u1100" <= c <= "\u11FF") or ("\u3130" <= c <= "\u318F")]
    han_total = sum(1 for c in ja_corpus if is_han(c))
    ja_audit = {
        "han_total": han_total,
        "non_jis_han_count": len(bad_han),
        "non_jis_han_chars": "".join(dict.fromkeys(bad_han)),
        "hangul_count": len(hangul),
        "mojibake_count": ja_corpus.count("\ufffd"),
    }

    result = {
        "id": task.id,
        "title": task.title,
        "category": task.category,
        "mode": task.mode,
        "exit_code": rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "passed": bool(verify_res["passed"]) and not timed_out,
        "verify": verify_res,
        "unharnessed": {k: v for k, v in uh_metrics.items() if k != "all_assistant_text"},
        "splash": splash_delta,
        "ja_audit": ja_audit,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="Host Splash server port")
    parser.add_argument("--image", default="splash-unharnessed-eval:latest", help="Docker image name")
    parser.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit", help="Splash model ID")
    parser.add_argument("--thinking", default="high", help="Unharnessed --thinking level (low, high, xhigh; default: high)")
    parser.add_argument("--max-tokens", type=int, default=65536, help="Model maxTokens per turn in models.json (default: 65536)")
    parser.add_argument("--no-timeout", action="store_true", help="Disable per-task wall-clock timeout")
    parser.add_argument("--timeout-s", type=int, default=None, help="Override per-task wall-clock timeout (seconds)")
    parser.add_argument("--only", default="", help="Comma-separated task IDs to run (default: all)")
    parser.add_argument("--out-dir", default=None, help="Output directory for logs and summary.json")
    args = parser.parse_args()

    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (Path.home() / ".cache" / "splash-eval-results" / ts)
    work_root = Path.home() / ".cache" / "splash-eval-workspaces" / ts
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    st = get_splash_status(args.port)
    if not st.get("ready"):
        raise SystemExit(f"Splash server on port {args.port} is not ready")

    is_han, jp_safe = load_ja_auditor()
    tasks = get_tasks()
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        tasks = [t for t in tasks if t.id in wanted]

    print(
        f"Starting Unharnessed Docker Eval | model={args.model} thinking={args.thinking} "
        f"| slots={st['streamed_experts']['slots']}/{st['streamed_experts']['experts']} "
        f"| tasks={len(tasks)}",
        flush=True,
    )

    results: list[dict] = []
    for task in tasks:
        print(f"\n=== [{task.id}] {task.title} (mode={task.mode}) ===", flush=True)
        res = run_task(
            task,
            port=args.port,
            image=args.image,
            model=args.model,
            thinking=args.thinking,
            max_tokens=args.max_tokens,
            no_timeout=args.no_timeout,
            timeout_override=args.timeout_s,
            work_root=work_root,
            out_dir=out_dir,
            is_han=is_han,
            jp_safe=jp_safe,
        )
        results.append(res)
        u = res["unharnessed"]
        s = res["splash"]
        ja = res["ja_audit"]
        status_str = "PASS" if res["passed"] else ("TIMEOUT" if res["timed_out"] else "FAIL")
        print(
            f"  Result: {status_str} ({res['verify']['checks_passed']}/{res['verify']['checks_total']}) "
            f"| wall={res['wall_s']}s | turns={u['turns']} tools={u['tool_calls']} (err={u['tool_errors']}) "
            f"| out={u['output_tokens']} max_out={u['max_turn_output']} len_stop={u['length_stops']} "
            f"| decode={s['decode_tps']} tok/s ({s['tokens_per_cycle']} tok/cyc) "
            f"| prefill={s['prefill_tps']} tok/s ({s['prefill_wall_s']}s) "
            f"| cache_hit={u['cache_hit_pct']}% | phys={s['phys_footprint_gb']} GB "
            f"| zh_leak={ja['non_jis_han_count']}/{ja['han_total']} kr={ja['hangul_count']}",
            flush=True,
        )
        if not res["passed"]:
            print("  Verify details:", res["verify"]["details"], flush=True)

    passed_total = sum(1 for r in results if r["passed"])
    summary = {
        "timestamp": ts,
        "model": args.model,
        "thinking": args.thinking,
        "server_reasoning_effort": st.get("reasoning_effort"),
        "max_tokens": args.max_tokens,
        "image": args.image,
        "passed": passed_total,
        "total": len(results),
        "results": results,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== EVAL COMPLETE: {passed_total}/{len(results)} PASSED | summary: {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
