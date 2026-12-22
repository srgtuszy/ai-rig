#!/usr/bin/env python3
"""Convert public HF tool-calling datasets and local Pi sessions into DeepSeek-V4.1 DSML RL/replay JSONL."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

from dsv41_format import (
    DSV41_EOS,
    PI_TOOL_SCHEMAS,
    format_dsv41_chat,
    render_dsml_tool_calls,
    validate_tool_call_schema,
)


def convert_pi_sessions_to_replay(
    sessions_glob: str,
    max_records: int = 128,
) -> list[dict[str, Any]]:
    """Harvest verified, error-free Pi tool-call turns from `~/.pi/agent/sessions/*/*.jsonl`."""
    records: list[dict[str, Any]] = []
    files = sorted(glob.glob(sessions_glob), reverse=True)
    for fp in files:
        if len(records) >= max_records:
            break
        entries: list[dict[str, Any]] = []
        try:
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
        except Exception:
            continue

        # Build map of toolCallId -> isError so we strictly keep ONLY error-free tool calls!
        tc_error: dict[str, bool] = {}
        for e in entries:
            if e.get("type") != "message":
                continue
            m = e.get("message", {})
            if m.get("role") == "toolResult" and m.get("toolCallId"):
                tc_error[str(m["toolCallId"])] = bool(m.get("isError", False))

        history: list[dict[str, Any]] = []
        for e in entries:
            if len(records) >= max_records:
                break
            if e.get("type") != "message":
                continue
            m = e.get("message", {})
            role = m.get("role")
            if role == "user":
                content = m.get("content", "")
                if isinstance(content, list):
                    content = "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict) and c.get("type") == "text")
                history.append({"role": "user", "content": str(content)[:4000]})
            elif role == "toolResult":
                content = m.get("content", "")
                if isinstance(content, list):
                    content = "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict) and c.get("type") == "text")
                history.append({"role": "tool", "content": str(content)[:2000]})
            elif role == "assistant":
                blocks = m.get("content", [])
                if not isinstance(blocks, list):
                    continue
                reasoning = ""
                text = ""
                tcs: list[dict[str, Any]] = []
                all_ok = True
                for b in blocks:
                    if not isinstance(b, dict):
                        continue
                    bt = b.get("type")
                    if bt == "thinking":
                        reasoning += str(b.get("thinking", ""))
                    elif bt == "text":
                        text += str(b.get("text", ""))
                    elif bt == "toolCall":
                        tc_id = str(b.get("id", ""))
                        tname = str(b.get("name", ""))
                        targs = b.get("arguments", {})
                        if tc_error.get(tc_id, True):
                            all_ok = False
                            break
                        if validate_tool_call_schema(tname, targs, PI_TOOL_SCHEMAS):
                            all_ok = False
                            break
                        tcs.append({"name": tname, "arguments": targs})
                if all_ok and tcs and history:
                    # Keep recent 6 turns of context so sequences stay compact for L36-L39 tapping
                    window = history[-6:]
                    prompt = format_dsv41_chat(
                        [{"role": "system", "content": "You are Pi coding agent running on AI-Rig."}] + window,
                        tools=PI_TOOL_SCHEMAS,
                        enable_thinking=True,
                        reasoning_budget=65,
                        add_generation_prompt=True,
                    )
                    comp = (
                        f"{reasoning[:800]}</think>"
                        + (f"\n{text}" if text.strip() else "")
                        + "\n\n"
                        + render_dsml_tool_calls(tcs)
                        + DSV41_EOS
                    )
                    records.append(
                        {
                            "prompt": prompt,
                            "completion": comp,
                            "advantage": 1.0,
                            "reward": 1.0,
                            "is_replay": True,
                            "group_id": f"pi_log_{Path(fp).stem[:16]}",
                        }
                    )
                history.append(
                    {
                        "role": "assistant",
                        "reasoning_content": reasoning[:600],
                        "content": text[:1000],
                        "tool_calls": tcs,
                    }
                )
    return records


def convert_hf_xlam_or_toolace(
    dataset_name: str,
    split: str = "train",
    max_records: int = 128,
) -> list[dict[str, Any]]:
    """Convert `Salesforce/xlam-function-calling-60k`, `Salesforce/APIGen-MT-5k`, or `Team-ACE/ToolACE`
    into exact DeepSeek-V4.1 `<｜DSML｜ calls>` JSONL records via Hugging Face `datasets` streaming.
    """
    from datasets import load_dataset  # type: ignore

    ds = load_dataset(dataset_name, split=split, streaming=True)
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(records) >= max_records:
            break
        tools_raw = row.get("tools") or []
        if isinstance(tools_raw, str):
            try:
                tools_raw = json.loads(tools_raw)
            except json.JSONDecodeError:
                continue
        if not isinstance(tools_raw, list) or not tools_raw:
            continue

        tools_norm = []
        for t in tools_raw:
            if not isinstance(t, dict):
                continue
            if "function" in t:
                tools_norm.append(t)
            else:
                tools_norm.append({"type": "function", "function": t})

        query = row.get("query") or ""
        answers_raw = row.get("answers")
        if query and answers_raw is not None:
            if isinstance(answers_raw, str):
                try:
                    answers_raw = json.loads(answers_raw)
                except json.JSONDecodeError:
                    continue
            if not isinstance(answers_raw, list) or not answers_raw:
                continue
            tcs = []
            valid = True
            for ans in answers_raw:
                if not isinstance(ans, dict) or not ans.get("name"):
                    valid = False
                    break
                tname = str(ans["name"])
                targs = ans.get("arguments", {})
                if validate_tool_call_schema(tname, targs, tools_norm):
                    valid = False
                    break
                tcs.append({"name": tname, "arguments": targs})
            if not valid or not tcs:
                continue
            prompt = format_dsv41_chat(
                [
                    {"role": "system", "content": "Invoke the exact required tools with valid JSON arguments."},
                    {"role": "user", "content": str(query)},
                ],
                tools=tools_norm,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            comp = render_dsml_tool_calls(tcs) + DSV41_EOS
            records.append(
                {
                    "prompt": prompt,
                    "completion": comp,
                    "advantage": 1.0,
                    "reward": 1.0,
                    "is_replay": True,
                    "group_id": f"{dataset_name.replace('/', '_')}_{idx}",
                }
            )
            continue

        # Multi-turn ShareGPT-style (`Salesforce/APIGen-MT-5k`: conversations + tools + system)
        convs = row.get("conversations")
        if isinstance(convs, list) and convs:
            sys_txt = str(row.get("system") or "Invoke the exact required tools with valid JSON arguments.")[:1500]
            hist: list[dict[str, Any]] = [{"role": "system", "content": sys_txt}]
            for turn in convs:
                if len(records) >= max_records:
                    break
                if not isinstance(turn, dict):
                    continue
                frm = str(turn.get("from", ""))
                val = str(turn.get("value", ""))
                if frm == "human":
                    hist.append({"role": "user", "content": val[:2000]})
                elif frm == "observation":
                    hist.append({"role": "tool", "content": val[:2000]})
                elif frm == "gpt":
                    hist.append({"role": "assistant", "content": val[:1500]})
                elif frm == "function_call":
                    try:
                        fc = json.loads(val)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(fc, dict) or not fc.get("name"):
                        continue
                    tname = str(fc["name"])
                    targs = fc.get("arguments", {})
                    if tname == "think":
                        continue
                    if validate_tool_call_schema(tname, targs, tools_norm):
                        continue
                    tc = {"name": tname, "arguments": targs}
                    if len(hist) >= 2:
                        prompt = format_dsv41_chat(
                            hist[:1] + hist[1:][-6:],
                            tools=tools_norm,
                            enable_thinking=False,
                            add_generation_prompt=True,
                        )
                        comp = render_dsml_tool_calls([tc]) + DSV41_EOS
                        records.append(
                            {
                                "prompt": prompt,
                                "completion": comp,
                                "advantage": 1.0,
                                "reward": 1.0,
                                "is_replay": True,
                                "group_id": f"{dataset_name.replace('/', '_')}_{idx}",
                            }
                        )
                    hist.append({"role": "assistant", "content": "", "tool_calls": [tc]})
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Build DeepSeek-V4.1 DSML replay/warm-start JSONL.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pi-sessions-glob", type=str, default=str(Path.home() / ".pi/agent/sessions/*/*.jsonl"))
    ap.add_argument("--max-pi", type=int, default=64)
    ap.add_argument("--hf-dataset", type=str, action="append", default=[], help="Optional HF dataset repo ID(s)")
    ap.add_argument("--max-hf-per-ds", type=int, default=64)
    args = ap.parse_args()

    out_records: list[dict[str, Any]] = []
    if args.max_pi > 0:
        pi_recs = convert_pi_sessions_to_replay(args.pi_sessions_glob, max_records=args.max_pi)
        print(f"[datasets] Harvested {len(pi_recs)} verified Pi session tool-call turns.")
        out_records.extend(pi_recs)

    for ds_name in args.hf_dataset:
        hf_recs = convert_hf_xlam_or_toolace(ds_name, max_records=args.max_hf_per_ds)
        print(f"[datasets] Converted {len(hf_recs)} verified records from {ds_name}.")
        out_records.extend(hf_recs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[datasets] Wrote {len(out_records)} total records -> {args.out}")


if __name__ == "__main__":
    main()
