#!/usr/bin/env python3
"""Local R9700 Pi Tool-Calling RLVR Rollout Harness:
Samples G trajectories/task against live `:8091`, executes sandboxed Pi tools (`read`, `edit`,
`write`, `bash`, `subagent`), grades deterministic RLVR rewards, computes GRPO advantages,
and writes `rollouts.jsonl` + `failures.json` for `airig-ctl forge dsv41-tap --rollouts-jsonl`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
import urllib.request
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from dsv41_format import (
    DSV41_EOS,
    PI_TOOL_SCHEMAS,
    format_dsv41_chat,
    has_short_think_loop,
    render_dsml_tool_calls,
    validate_tool_call_schema,
)
from pi_tasks import PiRlTask, build_tool_env, builtin_train_tasks, load_external_tasks, verify_task_in_dir


SYSTEM_PROMPT = (
    "You are a ruthless staff software engineer running on Pi and AI-Rig. "
    "Verify file contents with `read` before editing, modify files with valid JSON `edit` arrays "
    "(never patch code via `bash`), pivot immediately on any error without repeating failing calls, "
    "run exact verification commands before finishing, and keep `<think>` terse and execution-focused."
)


def call_airig_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    adapter: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "stream": False,
    }
    if adapter:
        payload["airig_adapter"] = adapter
    if session_id:
        payload["session_id"] = session_id
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.loads(resp.read().decode("utf-8"))


def release_airig_session(base_url: str, session_id: str) -> None:
    try:
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/swarm/release",
            data=json.dumps({"session_id": session_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as _:
            pass
    except Exception:
        pass


def execute_sandbox_tool(
    work_dir: Path,
    name: str,
    args: dict[str, Any],
) -> tuple[bool, str]:
    """Execute Pi's built-in tool semantics strictly inside `work_dir`."""
    def _safe_path(raw: str) -> Path:
        p = (work_dir / raw).resolve()
        if not str(p).startswith(str(work_dir.resolve())):
            raise ValueError(f"path escapes workspace: {raw}")
        return p

    try:
        if name == "read":
            p = _safe_path(str(args["path"]))
            if not p.is_file():
                return False, f"File not found: {args['path']}"
            lines = p.read_text(encoding="utf-8").splitlines()
            off = max(1, int(args.get("offset", 1)))
            lim = int(args.get("limit", 400))
            chunk = lines[off - 1 : off - 1 + lim]
            return True, "\n".join(f"{off + i}: {ln}" for i, ln in enumerate(chunk))

        if name == "write":
            p = _safe_path(str(args["path"]))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args["content"]), encoding="utf-8")
            return True, f"Wrote {len(str(args['content']))} bytes to {args['path']}"

        if name == "edit":
            p = _safe_path(str(args["path"]))
            if not p.is_file():
                return False, f"File not found: {args['path']}"
            content = p.read_text(encoding="utf-8")
            edits = args["edits"]
            updated = content
            for idx, hunk in enumerate(edits):
                old_t = str(hunk["oldText"])
                new_t = str(hunk["newText"])
                if old_t not in updated:
                    return False, f"Could not find edits[{idx}] in {args['path']}. oldText must match exactly."
                updated = updated.replace(old_t, new_t, 1)
            if updated == content:
                return False, f"No changes made to {args['path']}."
            p.write_text(updated, encoding="utf-8")
            return True, f"Applied {len(edits)} edit(s) to {args['path']}"

        if name == "bash":
            cmd = str(args["command"])
            res = subprocess.run(
                ["bash", "-lc", cmd],
                cwd=work_dir,
                env=build_tool_env(),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            out = (res.stdout + res.stderr).strip()[:3000]
            if res.returncode != 0:
                return False, f"{out}\nCommand exited with code {res.returncode}"
            return True, out or "(no output)"

        if name == "subagent":
            tasks_list = args.get("tasks")
            if isinstance(tasks_list, list) and tasks_list:
                outputs = []
                for idx, item in enumerate(tasks_list):
                    t_desc = str(item.get("task", ""))
                    # Deterministic local read-only subagent execution for files mentioned in task description
                    found = []
                    for fp in sorted(work_dir.rglob("*")):
                        if fp.is_file():
                            rel = fp.relative_to(work_dir).as_posix()
                            if rel in t_desc or fp.name in t_desc:
                                found.append(f"[{rel}]\n{fp.read_text(encoding='utf-8')[:1200]}")
                    outputs.append(f"Task {idx + 1} ({item.get('agent', 'scout')}):\n" + ("\n".join(found) or "No matching files."))
                return True, "\n\n".join(outputs)
            return True, "Subagent completed."

        return False, f"Unsupported tool: {name}"
    except Exception as exc:
        return False, f"Tool error ({name}): {exc}"


def run_single_rollout(
    task: PiRlTask,
    base_url: str,
    model: str,
    temperature: float,
    max_turns: int,
    max_tokens: int,
    adapter: str | None,
) -> dict[str, Any]:
    work_dir = Path(tempfile.mkdtemp(prefix=f"airig_rl_{task.id}_"))
    session_id = f"rl-{task.id}-{uuid.uuid4().hex[:8]}"
    try:
        for rel, content in task.files.items():
            fp = work_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task.prompt},
        ]
        turn_records: list[dict[str, Any]] = []
        schema_errors = 0
        edit_failures = 0
        think_loops = 0
        verbose_think_turns = 0
        duplicate_calls = 0
        seen_sigs: set[str] = set()
        tool_counts: Counter[str] = Counter()
        failure_tags: list[str] = []

        for _ in range(max_turns):
            prompt_str = format_dsv41_chat(
                messages,
                tools=PI_TOOL_SCHEMAS,
                enable_thinking=True,
                reasoning_budget=50,
                add_generation_prompt=True,
            )
            resp = call_airig_chat(
                base_url=base_url,
                model=model,
                messages=messages,
                tools=PI_TOOL_SCHEMAS,
                temperature=temperature,
                max_tokens=max_tokens,
                adapter=adapter,
                session_id=session_id,
            )
            choice = resp["choices"][0]["message"]
            reasoning = str(choice.get("reasoning_content") or "")
            content = str(choice.get("content") or "")
            tcs = choice.get("tool_calls") or []
            if has_short_think_loop(reasoning):
                think_loops += 1
                failure_tags.append("think_short_loop")
            if len(reasoning.split()) > 450:
                verbose_think_turns += 1
                failure_tags.append("verbose_think")

            norm_tcs = []
            for tc in tcs:
                fn = tc.get("function", tc)
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed_args = raw_args
                norm_tcs.append({"id": tc.get("id", f"call_{len(norm_tcs)}"), "name": fn.get("name", ""), "arguments": parsed_args})

            completion_str = (
                f"{reasoning}</think>"
                + (f"\n{content}" if content.strip() else "")
                + ("\n\n" + render_dsml_tool_calls(norm_tcs) if norm_tcs else "")
                + DSV41_EOS
            )
            turn_records.append({"prompt": prompt_str, "completion": completion_str})

            messages.append(
                {
                    "role": "assistant",
                    "reasoning_content": reasoning,
                    "content": content,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"], ensure_ascii=False)
                                if not isinstance(tc["arguments"], str)
                                else tc["arguments"],
                            },
                        }
                        for tc in norm_tcs
                    ],
                }
            )
            if not norm_tcs:
                break

            for tc in norm_tcs:
                tname = str(tc["name"])
                targs = tc["arguments"]
                tool_counts[tname] += 1
                errs = validate_tool_call_schema(tname, targs, PI_TOOL_SCHEMAS)
                sig = f"{tname}:{json.dumps(targs, sort_keys=True, ensure_ascii=False) if isinstance(targs, dict) else targs}"
                if sig in seen_sigs:
                    duplicate_calls += 1
                    failure_tags.append(f"dup_call:{tname}")
                seen_sigs.add(sig)

                if errs:
                    schema_errors += 1
                    failure_tags.append(f"schema:{tname}")
                    result_txt = f'Validation failed for tool "{tname}":\n' + "\n".join(f"  - {e}" for e in errs)
                else:
                    ok, result_txt = execute_sandbox_tool(work_dir, tname, targs)
                    if not ok and tname == "edit":
                        edit_failures += 1
                        failure_tags.append("edit_mismatch")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result_txt,
                    }
                )

        verified_ok, verify_detail = verify_task_in_dir(task, work_dir)
        if not verified_ok:
            failure_tags.append("verify_fail")

        # Deterministic RLVR scalar reward in [0.0, 1.0]:
        # +0.30 clean schema/DSML, +0.20 tool discipline, +0.50 deterministic verification pass
        r_schema = 0.30 if schema_errors == 0 else max(0.0, 0.30 - 0.15 * schema_errors)
        disc_ok = True
        if task.require_edit and tool_counts["edit"] == 0:
            disc_ok = False
            failure_tags.append("skipped_edit")
        if task.require_read and tool_counts["read"] == 0:
            disc_ok = False
            failure_tags.append("skipped_read")
        if tool_counts["bash"] > task.max_bash_calls:
            disc_ok = False
            failure_tags.append("bash_overuse")
        if task.expect_subagent and tool_counts["subagent"] == 0:
            disc_ok = False
            failure_tags.append("skipped_subagent")
        if duplicate_calls > 0 or think_loops > 0 or edit_failures > 0 or verbose_think_turns > 1:
            disc_ok = False
        r_disc = 0.20 if disc_ok else max(0.0, 0.10 - 0.05 * (duplicate_calls + think_loops + edit_failures + max(0, verbose_think_turns - 1)))
        r_verify = 0.50 if verified_ok else 0.0
        reward = round(r_schema + r_disc + r_verify, 4)

        return {
            "task_id": task.id,
            "category": task.category,
            "reward": reward,
            "verified_ok": verified_ok,
            "verify_detail": verify_detail,
            "schema_errors": schema_errors,
            "edit_failures": edit_failures,
            "think_loops": think_loops,
            "duplicate_calls": duplicate_calls,
            "tool_counts": dict(tool_counts),
            "failure_tags": failure_tags,
            "turns": turn_records,
        }
    finally:
        release_airig_session(base_url, session_id)
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run local Pi RLVR rollouts and write GRPO rollouts.jsonl.")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8091/v1")
    ap.add_argument("--model", type=str, default="deepseek-v4.1-flash-1214-harex-h100-v1")
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--extra-tasks-jsonl", type=Path, default=None)
    ap.add_argument("--replay-jsonl", type=Path, default=None)
    ap.add_argument("--replay-ratio", type=float, default=0.18)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--out-rollouts", type=Path, required=True)
    ap.add_argument("--out-failures", type=Path, required=True)
    args = ap.parse_args()

    tasks = builtin_train_tasks()
    if args.extra_tasks_jsonl:
        tasks.extend(load_external_tasks(args.extra_tasks_jsonl))

    grpo_records: list[dict[str, Any]] = []
    failure_hist: Counter[str] = Counter()
    task_summaries: list[dict[str, Any]] = []

    for task in tasks:
        group = [
            run_single_rollout(
                task,
                args.base_url,
                args.model,
                args.temperature,
                args.max_turns,
                args.max_tokens,
                args.adapter,
            )
            for _ in range(args.group_size)
        ]
        rewards = [g["reward"] for g in group]
        mean_r = sum(rewards) / max(len(rewards), 1)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / max(len(rewards), 1)
        std_r = math.sqrt(var_r)

        for g in group:
            for tag in g["failure_tags"]:
                failure_hist[tag] += 1
            if std_r < 1e-4:
                # Zero within-group variance: keep only high-reward winners as positive ReST-EM signal
                adv = 0.25 if g["reward"] >= 0.90 else 0.0
            else:
                adv = max(-2.5, min(2.5, (g["reward"] - mean_r) / (std_r + 1e-4)))
            if abs(adv) < 1e-4:
                continue
            for turn in g["turns"]:
                grpo_records.append(
                    {
                        "prompt": turn["prompt"],
                        "completion": turn["completion"],
                        "advantage": round(float(adv), 5),
                        "reward": g["reward"],
                        "is_replay": False,
                        "group_id": task.id,
                    }
                )

        passed = sum(1 for g in group if g["verified_ok"])
        task_summaries.append(
            {
                "task_id": task.id,
                "category": task.category,
                "pass_at_g": f"{passed}/{len(group)}",
                "mean_reward": round(mean_r, 4),
                "std_reward": round(std_r, 4),
                "schema_errors": sum(g["schema_errors"] for g in group),
            }
        )
        print(
            f"[rlvr] {task.id:30s} pass={passed}/{len(group)} mean_r={mean_r:.3f} std={std_r:.3f}",
            flush=True,
        )

    # Mix replay records (15-20%) to prevent catastrophic forgetting and keep KL anchored
    if args.replay_jsonl and args.replay_jsonl.is_file() and grpo_records:
        replay_all = [
            json.loads(ln)
            for ln in args.replay_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        n_replay = max(1, int(len(grpo_records) * args.replay_ratio))
        for rec in replay_all[:n_replay]:
            rec["is_replay"] = True
            grpo_records.append(rec)

    args.out_rollouts.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_rollouts, "w", encoding="utf-8") as f:
        for rec in grpo_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    args.out_failures.parent.mkdir(parents=True, exist_ok=True)
    args.out_failures.write_text(
        json.dumps(
            {
                "model": args.model,
                "adapter": args.adapter,
                "n_tasks": len(tasks),
                "n_grpo_records": len(grpo_records),
                "failure_histogram": dict(failure_hist.most_common()),
                "tasks": task_summaries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[rlvr] Wrote {len(grpo_records)} GRPO/replay records -> {args.out_rollouts}")
    print(f"[rlvr] Wrote failure breakdown -> {args.out_failures}")


if __name__ == "__main__":
    main()
