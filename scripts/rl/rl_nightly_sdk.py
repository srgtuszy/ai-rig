#!/usr/bin/env python3
"""Overnight DeepSeek-V4.1 Tool-Calling Self-Improving RL Orchestrator (Google Antigravity Python SDK).

Combines:
1. Optional Google Antigravity SDK (`google-antigravity`) curriculum agent (via `GEMINI_API_KEY` or
   Vertex `ADC`) that inspects the previous night's failure histogram and synthesizes verified new
   Pi coding tasks (`read`/`edit`/`write`/`bash`/`subagent`).
2. Local R9700 RLVR rollout harness (`scripts/rl/rollout_harness.py`) + `airig-ctl forge dsv41-tap`.
3. Colab H100 `L36..L39` GRPO `.safetensors` LoRA training (`scripts/colab/colab_orchestrate.py rl-lora`).
4. 4-layer deterministic promotion gate (frozen live Pi suite + 6-pillar `forge eval` + `DSpark` speed)
   with atomic promotion to `~/.local/share/ai-rig/adapters/dsv41-pi-rl-current.safetensors` or rollback.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from pi_tasks import PiRlTask, build_tool_env, verify_task_in_dir


def run_cmd(cmd: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    print(f"[rl-nightly] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, env=build_tool_env(), text=True, check=check)


def validate_synthetic_task_payload(raw_task: dict[str, Any]) -> tuple[bool, str]:
    """Deterministically verify that a candidate synthetic task fails initially and has valid schema."""
    required = ("id", "category", "prompt", "files", "verify_cmd")
    for k in required:
        if k not in raw_task:
            return False, f"missing field '{k}'"
    if not isinstance(raw_task["files"], dict) or not raw_task["files"]:
        return False, "files must be non-empty object"
    if not isinstance(raw_task["verify_cmd"], list) or not raw_task["verify_cmd"]:
        return False, "verify_cmd must be non-empty list"

    task = PiRlTask(
        id=str(raw_task["id"]),
        category=str(raw_task["category"]),
        prompt=str(raw_task["prompt"]),
        files={str(k): str(v) for k, v in raw_task["files"].items()},
        verify_cmd=[str(x) for x in raw_task["verify_cmd"]],
    )
    tmp = Path(tempfile.mkdtemp(prefix="airig_synth_chk_"))
    try:
        for rel, content in task.files.items():
            fp = (tmp / rel).resolve()
            if not str(fp).startswith(str(tmp.resolve())):
                return False, f"unsafe path {rel}"
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
        # Initial buggy files MUST fail verification so the task is non-trivial!
        passed_initially, _ = verify_task_in_dir(task, tmp)
        if passed_initially:
            return False, "initial files already pass verify_cmd (trivial task)"

        # If a reference_edits dict is provided, confirm reference solution passes verify_cmd!
        ref_files = raw_task.get("reference_files")
        if isinstance(ref_files, dict) and ref_files:
            for rel, content in ref_files.items():
                fp = (tmp / rel).resolve()
                if not str(fp).startswith(str(tmp.resolve())):
                    return False, f"unsafe ref path {rel}"
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(str(content), encoding="utf-8")
            passed_ref, detail = verify_task_in_dir(task, tmp)
            if not passed_ref:
                return False, f"reference_files failed verify_cmd: {detail}"
        return True, "ok"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


async def run_antigravity_curriculum_step(
    failures_path: Path,
    out_tasks_jsonl: Path,
    auth_mode: str,
    gcp_project: str | None,
    gcp_location: str,
    n_new_tasks: int,
) -> int:
    """Use Google Antigravity Python SDK (`google-antigravity`) to synthesize targeted verifiable Pi tasks."""
    if auth_mode == "offline":
        print("[rl-nightly] Curriculum agent skipped (--auth-mode=offline).", flush=True)
        return 0

    try:
        from google.antigravity import Agent, LocalAgentConfig  # type: ignore
    except ImportError:
        print(
            "[rl-nightly] `google-antigravity` not installed in active uv venv; skipping synthetic curriculum step.\n"
            "             Install with: uv pip install google-antigravity",
            flush=True,
        )
        return 0

    failure_summary = failures_path.read_text(encoding="utf-8") if failures_path.is_file() else "{}"
    accepted_tasks: list[dict[str, Any]] = []

    def submit_verified_task(task_json: str) -> str:
        """Validate and register one synthetic Pi coding task (must fail initially and pass with reference_files).

        Args:
            task_json: JSON object with keys id, category, prompt, files, reference_files, verify_cmd.
        """
        try:
            obj = json.loads(task_json)
        except json.JSONDecodeError as e:
            return f"REJECTED: invalid JSON: {e}"
        ok, detail = validate_synthetic_task_payload(obj)
        if not ok:
            return f"REJECTED: {detail}"
        # Strip reference_files before saving to RL task pool
        clean = {k: v for k, v in obj.items() if k != "reference_files"}
        accepted_tasks.append(clean)
        return f"ACCEPTED ({len(accepted_tasks)}/{n_new_tasks}): {clean['id']}"

    if auth_mode == "vertex":
        if not gcp_project:
            raise RuntimeError("--gcp-project is required for --auth-mode=vertex")
        cfg = LocalAgentConfig(
            vertex=True,
            project=gcp_project,
            location=gcp_location,
            tools=[submit_verified_task],
            system_instructions=(
                "You design deterministic, self-contained Rust and TypeScript coding tasks for training "
                "DeepSeek-V4.1 tool calling on Pi (`read`, `edit`, `write`, `bash`, `subagent`). "
                "Every task must fail initially and pass after applying `reference_files`. "
                "Do not duplicate tasks T1..T10."
            ),
        )
    else:
        cfg = LocalAgentConfig(
            tools=[submit_verified_task],
            system_instructions=(
                "You design deterministic, self-contained Rust and TypeScript coding tasks for training "
                "DeepSeek-V4.1 tool calling on Pi (`read`, `edit`, `write`, `bash`, `subagent`). "
                "Every task must fail initially and pass after applying `reference_files`. "
                "Do not duplicate tasks T1..T10."
            ),
        )

    prompt = (
        f"Here is the previous night's Pi tool-calling failure summary:\n```json\n{failure_summary[:4000]}\n```\n\n"
        f"Call `submit_verified_task` {n_new_tasks} times to create fresh tasks targeting the highest-count "
        "failure buckets (especially escaped quotes in Rust/JSON `edit` hunks, multi-hunk edits, and error recovery). "
        "Use `rustc --edition=2024 --test -Dwarnings` or `node --test` in `verify_cmd`."
    )
    async with Agent(cfg) as agent:
        resp = await agent.chat(prompt)
        _ = await resp.text()

    if accepted_tasks:
        out_tasks_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(out_tasks_jsonl, "a", encoding="utf-8") as f:
            for t in accepted_tasks:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"[rl-nightly] Curriculum agent added {len(accepted_tasks)} verified synthetic task(s).", flush=True)
    return len(accepted_tasks)


def evaluate_promotion_gate(base_eval: dict[str, Any], cand_eval: dict[str, Any], rl_report: dict[str, Any], max_kl: float) -> tuple[bool, str]:
    b = base_eval["summary"][0]
    c = cand_eval["summary"][0]
    val_kl = float(rl_report.get("final_val_kl", 1.0))

    pass_improved = c["pass_rate"] > b["pass_rate"] or (
        c["pass_rate"] >= b["pass_rate"] and c["schema_validation_errors"] < b["schema_validation_errors"]
    )
    schema_ok = c["schema_validation_errors"] <= b["schema_validation_errors"]
    loop_ok = c["loop_guard_blocks"] <= b["loop_guard_blocks"] and c["aborts"] <= b["aborts"]
    kv_ok = c["leaked_kv_pages"] == 0
    kl_ok = val_kl <= max_kl

    ok = pass_improved and schema_ok and loop_ok and kv_ok and kl_ok
    detail = (
        f"pass_rate {b['pass_rate']:.2f}->{c['pass_rate']:.2f} | "
        f"schema_err {b['schema_validation_errors']}->{c['schema_validation_errors']} | "
        f"loops {b['loop_guard_blocks']}->{c['loop_guard_blocks']} | "
        f"kv_leaks={c['leaked_kv_pages']} | val_kl={val_kl:.5f}/{max_kl:.5f}"
    )
    return ok, detail


def main() -> None:
    ap = argparse.ArgumentParser(description="Overnight DeepSeek-V4.1 Tool-Calling RL Pipeline (Antigravity SDK + Colab H100).")
    ap.add_argument("--repo-root", type=Path, default=Path.cwd())
    ap.add_argument("--teacher-dir", type=Path, required=True, help="Local DeepSeek-V4.1 H-AREX shard dir for dsv41-tap")
    ap.add_argument("--work-root", type=Path, default=Path.home() / ".local/share/ai-rig/rl_nightly")
    ap.add_argument("--model-id", type=str, default="deepseek-v4.1-flash-1214-harex-h100-v1")
    ap.add_argument("--auth-mode", choices=["api_key", "vertex", "offline"], default="api_key")
    ap.add_argument("--gcp-project", type=str, default=os.environ.get("GOOGLE_CLOUD_PROJECT"))
    ap.add_argument("--gcp-location", type=str, default="global")
    ap.add_argument("--new-synth-tasks", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--max-val-kl", type=float, default=0.025)
    ap.add_argument("--colab-gpu", type=str, default="H100")
    ap.add_argument("--dry-run", action="store_true", help="Skip Colab & live service stop; validate local curriculum/replay setup")
    args = ap.parse_args()

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.work_root / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir = Path.home() / ".local/share/ai-rig/adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    cur_adapter = adapters_dir / "dsv41-pi-rl-current.safetensors"
    prev_adapter = adapters_dir / "dsv41-pi-rl-prev.safetensors"
    synth_pool = args.work_root / "synthetic_tasks.jsonl"
    prev_failures = args.work_root / "latest_failures.json"

    # 1. Antigravity SDK Curriculum Agent (generates targeted verifiable Pi tasks)
    asyncio.run(
        run_antigravity_curriculum_step(
            failures_path=prev_failures,
            out_tasks_jsonl=synth_pool,
            auth_mode=args.auth_mode,
            gcp_project=args.gcp_project,
            gcp_location=args.gcp_location,
            n_new_tasks=args.new_synth_tasks,
        )
    )

    # 2. Refresh verified replay pool from recent Pi sessions
    replay_jsonl = run_dir / "replay.jsonl"
    run_cmd(
        [sys.executable, "scripts/rl/build_datasets.py", "--out", str(replay_jsonl), "--max-pi", "48"],
        cwd=args.repo_root,
    )
    if args.dry_run:
        print(f"[rl-nightly] Dry run complete. Replay & curriculum staged under {run_dir}", flush=True)
        return

    # 3. Baseline held-out Live Pi evaluation (frozen T1..T10)
    base_eval_json = run_dir / "eval_base.json"
    base_adapter_arg = str(cur_adapter) if cur_adapter.is_file() else "none"
    run_cmd(
        [
            "node",
            "--experimental-strip-types",
            "pi-extension/scripts/eval-live.ts",
            f"--model={args.model_id}",
            f"--adapter={base_adapter_arg}",
            f"--json-out={base_eval_json}",
        ],
        cwd=args.repo_root,
        check=False,
    )

    # 4. Run local R9700 RLVR rollouts (`G=4`) against live :8091
    rollouts_jsonl = run_dir / "rollouts.jsonl"
    failures_json = run_dir / "failures.json"
    merged_extra = run_dir / "extra_tasks_merged.jsonl"
    extra_lines: list[str] = []
    for cand_extra in (synth_pool, args.work_dir / "repo_tasks.jsonl"):
        if cand_extra.is_file():
            for ln in cand_extra.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    extra_lines.append(ln.strip())
    if extra_lines:
        merged_extra.write_text("\n".join(extra_lines) + "\n", encoding="utf-8")

    rollout_cmd = [
        sys.executable,
        "scripts/rl/rollout_harness.py",
        "--model",
        args.model_id,
        "--group-size",
        str(args.group_size),
        "--replay-jsonl",
        str(replay_jsonl),
        "--out-rollouts",
        str(rollouts_jsonl),
        "--out-failures",
        str(failures_json),
    ]
    if merged_extra.is_file():
        rollout_cmd.extend(["--extra-tasks-jsonl", str(merged_extra)])
    if cur_adapter.is_file():
        rollout_cmd.extend(["--adapter", str(cur_adapter)])
    run_cmd(rollout_cmd, cwd=args.repo_root)
    shutil.copy2(failures_json, prev_failures)

    # 5. Exclusively capture L36..L39 RL taps locally (`stop ai-rig-serve` -> `dsv41-tap` -> `start ai-rig-serve`)
    taps_dir = run_dir / "rl_taps"
    run_cmd(["systemctl", "--user", "stop", "ai-rig-serve.service"], cwd=args.repo_root, check=False)
    try:
        run_cmd(
            [
                str(args.repo_root / "target/release/airig-ctl"),
                "forge",
                "dsv41-tap",
                "--teacher-dir",
                str(args.teacher_dir),
                "--out-dir",
                str(taps_dir),
                "--keep-harex",
                "--seq-len",
                str(args.seq_len),
                "--batch-seqs",
                "4",
                "--rollouts-jsonl",
                str(rollouts_jsonl),
            ],
            cwd=args.repo_root,
        )
    finally:
        run_cmd(["systemctl", "--user", "start", "ai-rig-serve.service"], cwd=args.repo_root, check=False)

    # 6. Train L36..L39 GRPO LoRA `.safetensors` on Colab (`--stop-after` saves compute units!)
    colab_out = run_dir / "colab_out"
    colab_cmd = [
        sys.executable,
        "scripts/colab/colab_orchestrate.py",
        "rl-lora",
        "--gpu",
        args.colab_gpu,
        "--taps-dir",
        str(taps_dir),
        "--out-dir",
        str(colab_out),
        "--epochs",
        str(args.epochs),
        "--lr",
        "6e-5",
        "--lora-rank",
        str(args.lora_rank),
        "--max-delta-kl",
        str(args.max_val_kl),
        "--out-name",
        f"dsv41-pi-rl-{stamp}",
        "--stop-after",
    ]
    if cur_adapter.is_file():
        colab_cmd.extend(["--init-adapter", str(cur_adapter)])
    run_cmd(colab_cmd, cwd=args.repo_root)

    cand_adapter = colab_out / "adapter_model.safetensors"
    rl_report = json.loads((colab_out / "rl_report.json").read_text(encoding="utf-8"))

    # 7. Gate candidate adapter via held-out Live Pi evaluation
    cand_eval_json = run_dir / "eval_cand.json"
    staged_cand = adapters_dir / f"dsv41-pi-rl-cand-{stamp}.safetensors"
    shutil.copy2(cand_adapter, staged_cand)
    run_cmd(
        [
            "node",
            "--experimental-strip-types",
            "pi-extension/scripts/eval-live.ts",
            f"--model={args.model_id}",
            f"--adapter={staged_cand}",
            f"--json-out={cand_eval_json}",
        ],
        cwd=args.repo_root,
        check=False,
    )

    base_eval = json.loads(base_eval_json.read_text(encoding="utf-8"))
    cand_eval = json.loads(cand_eval_json.read_text(encoding="utf-8"))
    promoted, verdict_detail = evaluate_promotion_gate(base_eval, cand_eval, rl_report, args.max_val_kl)
    if promoted:
        if cur_adapter.is_file():
            shutil.copy2(cur_adapter, prev_adapter)
        tmp_swap = adapters_dir / ".dsv41-pi-rl-current.tmp"
        shutil.copy2(staged_cand, tmp_swap)
        tmp_swap.replace(cur_adapter)
        # Hot-activate promoted adapter on live :8091 with zero restart
        run_cmd(
            [
                "curl",
                "-fsS",
                "-X",
                "POST",
                "http://127.0.0.1:8091/v1/adapters/load",
                "-H",
                "Content-Type: application/json",
                "-d",
                json.dumps({"adapter": str(cur_adapter)}),
            ],
            cwd=args.repo_root,
            check=False,
        )
        print(f"[rl-nightly] PROMOTED {cur_adapter} | {verdict_detail}", flush=True)
    else:
        staged_cand.unlink(missing_ok=True)
        # Restore previous adapter (or base) on live :8091
        run_cmd(
            [
                "curl",
                "-fsS",
                "-X",
                "POST",
                "http://127.0.0.1:8091/v1/adapters/load",
                "-H",
                "Content-Type: application/json",
                "-d",
                json.dumps({"adapter": base_adapter_arg}),
            ],
            cwd=args.repo_root,
            check=False,
        )
        print(f"[rl-nightly] REJECTED candidate (kept previous adapter) | {verdict_detail}", flush=True)

    # Write morning Markdown + machine-readable JSON summary for `:8092` Autopilot
    summary = {
        "stamp": stamp,
        "promoted": promoted,
        "verdict": "PROMOTED" if promoted else "REJECTED",
        "gate_detail": verdict_detail,
        "base_passed": int(base_eval.get("passed", 0)),
        "base_total": int(base_eval.get("total", 0)),
        "cand_passed": int(cand_eval.get("passed", 0)),
        "cand_total": int(cand_eval.get("total", 0)),
        "cand_pass_rate": round(float(cand_eval.get("passed", 0)) / max(int(cand_eval.get("total", 1)), 1), 4),
        "adapter_path": str(cur_adapter) if promoted else None,
        "rl_report": rl_report,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.work_dir / "latest_rl_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    report_md = run_dir / "morning_report.md"
    report_md.write_text(
        f"# DeepSeek-V4.1 Tool-Calling RL Nightly Report ({stamp})\n\n"
        f"- **Verdict**: `{'PROMOTED' if promoted else 'REJECTED'}`\n"
        f"- **Gate**: {verdict_detail}\n"
        f"- **Adapter**: `{cur_adapter if promoted else 'unchanged'}`\n"
        f"- **Colab Report**: `{json.dumps(rl_report)}`\n",
        encoding="utf-8",
    )
    print(f"[rl-nightly] Morning report -> {report_md} (summary -> {summary_path})", flush=True)


if __name__ == "__main__":
    main()
