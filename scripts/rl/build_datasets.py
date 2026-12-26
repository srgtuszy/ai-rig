#!/usr/bin/env python3
"""Convert public HF datasets (tool-calling + OpenFrontier-10K) and local Pi sessions into DeepSeek-V4.1 RL/SFT/DPO/replay JSONL."""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
from pathlib import Path
import random
import re
from typing import Any

from dsv41_format import (
    DSV41_EOS,
    PI_TOOL_SCHEMAS,
    format_dsv41_chat,
    render_dsml_tool_calls,
    validate_tool_call_schema,
)

DPO_PAIR_REWARD_BASE = 1000.0
DEFAULT_OPENFRONTIER_DOMAINS = (
    "kernel",
    "terminal_code",
    "engineering_swe",
    "cyber",
    "omniscience_cal",
    "low_refusal_aligned",
    "calibration_style",
    "ml_math",
    "ai_research",
    "ai_ml_research",
)
_THINK_BLOCK_RE = re.compile(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)$", re.DOTALL)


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


def _estimate_tokens(text: str) -> int:
    """Conservative BPE token estimate (~3.6 chars/tok + overhead so traces fit cleanly inside `seq_len`)."""
    if not text:
        return 0
    return max(1, int(len(text) / 3.6) + 6)


def _split_think_assistant_text(content: str) -> tuple[str, str, bool]:
    """Extract `(reasoning, solution, has_think)` from an assistant message that may start with `<think>...</think>`."""
    raw = (content or "").strip()
    m = _THINK_BLOCK_RE.match(raw)
    if m:
        return m.group(1).strip(), m.group(2).strip(), True
    if raw.startswith("<think>"):
        # Unclosed `<think>` (common in rejected repetition-loop traces): keep body after `<think>`
        return raw[len("<think>") :].strip(), "", True
    return "", raw, False


def _load_hf_parquet_rows(repo_id: str, config_name: str) -> list[dict[str, Any]]:
    """Load a single-file Hugging Face Parquet subset via `huggingface_hub` + `pyarrow` (fast, no heavy `datasets` dep),
    falling back to `datasets.load_dataset` when `pyarrow` is unavailable.
    """
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        rel_path = f"data/{config_name}/train-00000-of-00001.parquet"
        local_pq = hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset")
        table = pq.read_table(local_pq)
        return table.to_pylist()
    except Exception:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(repo_id, config_name, split="train")
        return [dict(r) for r in ds]


def _stratified_select(
    buckets: dict[str, list[dict[str, Any]]],
    domain_order: list[str],
    max_items: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministic round-robin selection across domains so smaller high-value domains (cyber, abstention, kernels)
    receive balanced representation alongside large math/research domains.
    """
    rng = random.Random(seed)
    ordered_domains = [d for d in domain_order if buckets.get(d)]
    for d in sorted(buckets.keys()):
        if d not in ordered_domains and buckets[d]:
            ordered_domains.append(d)

    # Shuffle deterministically within each bucket (except callers can pre-prioritize if desired)
    queues: dict[str, list[dict[str, Any]]] = {}
    for d in ordered_domains:
        items = list(buckets[d])
        rng.shuffle(items)
        queues[d] = items

    selected: list[dict[str, Any]] = []
    while len(selected) < max_items:
        progressed = False
        for d in ordered_domains:
            q = queues[d]
            if q and len(selected) < max_items:
                selected.append(q.pop())
                progressed = True
        if not progressed:
            break
    return selected


def convert_openfrontier_sft(
    repo_id: str = "aimar00/OpenFrontier-10K",
    allowed_domains: list[str] | None = None,
    max_records: int = 96,
    max_est_tokens: int = 920,
    reasoning_budget: int = 75,
    seed: int = 42,
    rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Convert verified `OpenFrontier-10K` (`default`) traces into DeepSeek-V4.1 SFT JSONL records
    filtered to fit cleanly inside `dsv41-tap` (`seq_len <= 1024`) without mid-answer truncation.
    """
    if max_records <= 0:
        return []
    src_rows = rows if rows is not None else _load_hf_parquet_rows(repo_id, "default")
    domain_list = list(allowed_domains) if allowed_domains else list(DEFAULT_OPENFRONTIER_DOMAINS)
    domain_set = set(domain_list)

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in src_rows:
        if not row.get("verified", True):
            continue
        domain = str(row.get("domain") or "").strip()
        if domain_set and domain not in domain_set:
            continue
        prompt_txt = str(row.get("prompt") or "").strip()
        solution = str(row.get("solution") or "").strip()
        reasoning = str(row.get("reasoning") or "").strip()
        if not prompt_txt or not solution:
            continue

        has_think = bool(reasoning)
        dsv_prompt = format_dsv41_chat(
            [{"role": "user", "content": prompt_txt}],
            tools=None,
            enable_thinking=has_think,
            reasoning_budget=reasoning_budget,
            add_generation_prompt=True,
        )
        if has_think:
            comp = f"{reasoning}</think>\n{solution}{DSV41_EOS}"
        else:
            comp = f"{solution}{DSV41_EOS}"

        # Conservative total token estimate (prompt + completion) so neither prompt nor answer truncates
        p_est = _estimate_tokens(dsv_prompt)
        reported_out = int(row.get("output_tokens") or 0)
        c_est = max(_estimate_tokens(comp), reported_out + 8 if reported_out > 0 else 0)
        if p_est + c_est > max_est_tokens:
            continue

        buckets[domain].append(
            {
                "prompt": dsv_prompt,
                "completion": comp,
                "advantage": 0.0,
                "reward": 1.0,
                "is_replay": False,
                "record_type": "sft",
                "domain": domain,
                "source": str(row.get("source") or ""),
                "teacher_model": str(row.get("model") or ""),
                "est_tokens": p_est + c_est,
                "group_id": str(row.get("id") or f"of10k_sft_{len(buckets[domain])}"),
            }
        )

    return _stratified_select(buckets, domain_list, max_items=max_records, seed=seed)


def convert_openfrontier_dpo_pairs(
    repo_id: str = "aimar00/OpenFrontier-10K",
    allowed_domains: list[str] | None = None,
    max_pairs: int = 32,
    max_est_tokens: int = 920,
    reasoning_budget: int = 75,
    prioritize_loops: bool = True,
    seed: int = 42,
    rows: list[dict[str, Any]] | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Convert `OpenFrontier-10K` (`preferences_clean`) into paired `(chosen, rejected)` DeepSeek-V4.1 records.
    Encodes DPO pairing using `reward = DPO_PAIR_REWARD_BASE + pair_id` and `advantage = +1.0 / -1.0`,
    100% compatible with unmodified `airig-ctl forge dsv41-tap --rollouts-jsonl`.
    """
    if max_pairs <= 0:
        return []
    src_rows = rows if rows is not None else _load_hf_parquet_rows(repo_id, "preferences_clean")
    domain_list = list(allowed_domains) if allowed_domains else list(DEFAULT_OPENFRONTIER_DOMAINS)
    domain_set = set(domain_list)

    loop_candidates: list[dict[str, Any]] = []
    domain_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in src_rows:
        domain = str(row.get("domain") or "").strip()
        if domain_set and domain not in domain_set:
            continue
        prompt_txt = str(row.get("prompt") or "").strip()
        chosen_msgs = row.get("chosen") or []
        rejected_msgs = row.get("rejected") or []
        if not prompt_txt or not isinstance(chosen_msgs, list) or not isinstance(rejected_msgs, list):
            continue
        if not chosen_msgs or not rejected_msgs:
            continue
        chosen_raw = str(chosen_msgs[-1].get("content") or "").strip()
        rejected_raw = str(rejected_msgs[-1].get("content") or "").strip()
        if not chosen_raw or not rejected_raw:
            continue

        c_reason, c_sol, c_has_think = _split_think_assistant_text(chosen_raw)
        r_reason, r_sol, r_has_think = _split_think_assistant_text(rejected_raw)
        if not c_sol and not c_reason:
            continue

        use_think = c_has_think or r_has_think
        dsv_prompt = format_dsv41_chat(
            [{"role": "user", "content": prompt_txt}],
            tools=None,
            enable_thinking=use_think,
            reasoning_budget=reasoning_budget,
            add_generation_prompt=True,
        )

        if use_think:
            c_comp = (f"{c_reason}</think>\n{c_sol}" if c_has_think else f"</think>\n{c_sol}") + DSV41_EOS
            if r_has_think:
                r_comp = (f"{r_reason}</think>\n{r_sol}" if r_sol else r_reason) + DSV41_EOS
            else:
                r_comp = f"</think>\n{r_sol}{DSV41_EOS}"
        else:
            c_comp = f"{c_sol}{DSV41_EOS}"
            r_comp = f"{r_sol}{DSV41_EOS}"

        p_est = _estimate_tokens(dsv_prompt)
        c_est = p_est + _estimate_tokens(c_comp)
        r_est = p_est + _estimate_tokens(r_comp)
        if c_est > max_est_tokens:
            continue
        # For rejected loop traces, allow slightly longer raw text (dsv41-tap keeps prefix up to seq_len),
        # while still preferring pairs where both sides fit cleanly inside the tap window.
        rej_reason = str(row.get("rejected_reason") or "")
        is_loop = "loop_detected" in rej_reason
        if not is_loop and r_est > max_est_tokens:
            continue
        if is_loop and p_est > max_est_tokens - 160:
            continue

        item = {
            "id": str(row.get("id") or ""),
            "domain": domain,
            "source": str(row.get("source") or ""),
            "rejected_reason": rej_reason,
            "dsv_prompt": dsv_prompt,
            "c_comp": c_comp,
            "r_comp": r_comp,
            "c_est": c_est,
            "r_est": min(r_est, max_est_tokens),
        }
        if prioritize_loops and is_loop:
            loop_candidates.append(item)
        else:
            domain_buckets[domain].append(item)

    rng = random.Random(seed + 101)
    rng.shuffle(loop_candidates)
    chosen_items: list[dict[str, Any]] = []
    # Reserve up to half of DPO budget for loop_detected pairs (direct defense against <think> loops)
    loop_cap = min(len(loop_candidates), max(1, max_pairs // 2)) if prioritize_loops else 0
    chosen_items.extend(loop_candidates[:loop_cap])

    rem = max_pairs - len(chosen_items)
    if rem > 0:
        # Put leftover loop candidates back into their domain buckets so they can still fill unused slots
        for leftover in loop_candidates[loop_cap:]:
            domain_buckets[leftover["domain"]].append(leftover)
        chosen_items.extend(_stratified_select(domain_buckets, domain_list, max_items=rem, seed=seed + 202))

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for pair_idx, it in enumerate(chosen_items, start=1):
        pair_reward = float(DPO_PAIR_REWARD_BASE + pair_idx)
        base_meta = {
            "prompt": it["dsv_prompt"],
            "is_replay": False,
            "domain": it["domain"],
            "source": it["source"],
            "rejected_reason": it["rejected_reason"],
            "group_id": it["id"] or f"of10k_dpo_{pair_idx:04d}",
        }
        rec_c = {
            **base_meta,
            "completion": it["c_comp"],
            "advantage": 1.0,
            "reward": pair_reward,
            "record_type": "dpo_chosen",
            "est_tokens": it["c_est"],
        }
        rec_r = {
            **base_meta,
            "completion": it["r_comp"],
            "advantage": -1.0,
            "reward": pair_reward,
            "record_type": "dpo_rejected",
            "est_tokens": it["r_est"],
        }
        pairs.append((rec_c, rec_r))
    return pairs


def assemble_sft_dpo_batches(
    sft_records: list[dict[str, Any]],
    dpo_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    replay_records: list[dict[str, Any]],
    batch_seqs: int = 8,
    val_batches: int = 1,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Pack SFT rows, DPO `(chosen, rejected)` pairs, and Pi/DSML replay KL anchors into `batch_seqs`-aligned
    batches so:
      1. Total count is an exact multiple of `batch_seqs` (`dsv41-tap` requirement).
      2. Every DPO `(chosen, rejected)` pair sits consecutively at even/odd indices `(2k, 2k+1)` inside the SAME batch.
      3. The final `val_batches * batch_seqs` records form a stratified validation split (Pi replay + held-out SFT),
         matching `dsv41-tap`'s tail-batch validation split convention.
    """
    if batch_seqs < 2 or batch_seqs % 2 != 0:
        raise ValueError(f"batch_seqs ({batch_seqs}) must be an even integer >= 2 for DPO pair alignment")

    rng = random.Random(seed + 303)
    sft_pool = list(sft_records)
    rep_pool = list(replay_records)
    dpo_pool = list(dpo_pairs)
    rng.shuffle(sft_pool)
    rng.shuffle(rep_pool)
    rng.shuffle(dpo_pool)

    # 1. Carve stratified validation tail (only SFT + replay so `_eval_val_kl()` never measures KL on rejected loops)
    val_slots = val_batches * batch_seqs
    val_records: list[dict[str, Any]] = []
    if val_slots > 0 and (len(sft_pool) + len(rep_pool) + 2 * len(dpo_pool)) >= 2 * batch_seqs:
        want_rep_val = min(len(rep_pool) // 3, val_slots // 2)
        if want_rep_val == 0 and len(rep_pool) >= 2:
            want_rep_val = min(2, val_slots // 2)
        want_sft_val = min(len(sft_pool), val_slots - want_rep_val)
        val_records.extend(rep_pool[:want_rep_val])
        rep_pool = rep_pool[want_rep_val:]
        val_records.extend(sft_pool[:want_sft_val])
        sft_pool = sft_pool[want_sft_val:]
        while len(val_records) < val_slots and rep_pool:
            val_records.append(rep_pool.pop())
        while len(val_records) < val_slots and sft_pool:
            val_records.append(sft_pool.pop())

    # 2. Group all remaining training items into 2-slot units so DPO pairs always land on `(2k, 2k+1)` inside one batch
    singles: list[dict[str, Any]] = []
    # Interleave SFT and replay singles evenly
    si, ri = 0, 0
    while si < len(sft_pool) or ri < len(rep_pool):
        if si < len(sft_pool):
            singles.append(sft_pool[si])
            si += 1
        if si < len(sft_pool):
            singles.append(sft_pool[si])
            si += 1
        if ri < len(rep_pool):
            singles.append(rep_pool[ri])
            ri += 1

    single_units: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (singles[i], singles[i + 1]) for i in range(0, len(singles) - 1, 2)
    ]
    units_per_batch = batch_seqs // 2
    all_units: list[tuple[dict[str, Any], dict[str, Any]]] = []
    # Spread DPO pairs evenly across batches alongside SFT/replay units
    n_dpo = len(dpo_pool)
    n_sng = len(single_units)
    if n_dpo == 0:
        all_units = single_units
    elif n_sng == 0:
        all_units = dpo_pool
    else:
        total_u = n_dpo + n_sng
        di = 0
        ui = 0
        for step in range(total_u):
            # Bresenham-style interleaving
            want_dpo = (di * total_u) <= (step * n_dpo)
            if want_dpo and di < n_dpo:
                all_units.append(dpo_pool[di])
                di += 1
            elif ui < n_sng:
                all_units.append(single_units[ui])
                ui += 1
            elif di < n_dpo:
                all_units.append(dpo_pool[di])
                di += 1

    # Trim training units to an exact multiple of `units_per_batch`
    usable_units = (len(all_units) // units_per_batch) * units_per_batch
    train_records: list[dict[str, Any]] = []
    for a, b in all_units[:usable_units]:
        train_records.append(a)
        train_records.append(b)

    if len(val_records) == val_slots and val_slots > 0:
        return train_records + val_records
    # Fallback when total records < 2 batches: keep exact multiple of batch_seqs
    combined = train_records + val_records
    usable = (len(combined) // batch_seqs) * batch_seqs
    return combined[:usable] if usable > 0 else combined


def summarize_dataset(records: list[dict[str, Any]], batch_seqs: int, val_batches: int) -> dict[str, Any]:
    type_counts: dict[str, int] = defaultdict(int)
    domain_counts: dict[str, int] = defaultdict(int)
    rej_reasons: dict[str, int] = defaultdict(int)
    est_toks: list[int] = []
    for r in records:
        rt = str(r.get("record_type") or ("replay" if r.get("is_replay") else "other"))
        type_counts[rt] += 1
        dom = str(r.get("domain") or ("pi_replay" if r.get("is_replay") else "unknown"))
        domain_counts[dom] += 1
        if rt == "dpo_rejected" and r.get("rejected_reason"):
            rej_reasons[str(r["rejected_reason"])] += 1
        if "est_tokens" in r:
            est_toks.append(int(r["est_tokens"]))
    n_total = len(records)
    n_batches = n_total // max(batch_seqs, 1)
    n_val = min(val_batches * batch_seqs, n_total) if n_batches >= 2 else 0
    return {
        "total_records": n_total,
        "batch_seqs": batch_seqs,
        "total_batches": n_batches,
        "train_records": n_total - n_val,
        "val_records": n_val,
        "record_types": dict(sorted(type_counts.items())),
        "domains": dict(sorted(domain_counts.items())),
        "dpo_rejected_reasons": dict(sorted(rej_reasons.items())),
        "est_tokens_min": min(est_toks) if est_toks else 0,
        "est_tokens_median": sorted(est_toks)[len(est_toks) // 2] if est_toks else 0,
        "est_tokens_max": max(est_toks) if est_toks else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build DeepSeek-V4.1 DSML replay or OpenFrontier-10K SFT+DPO JSONL.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pi-sessions-glob", type=str, default=str(Path.home() / ".pi/agent/sessions/*/*.jsonl"))
    ap.add_argument("--max-pi", type=int, default=64)
    ap.add_argument("--hf-dataset", type=str, action="append", default=[], help="Optional HF tool-calling dataset repo ID(s)")
    ap.add_argument("--max-hf-per-ds", type=int, default=64)
    ap.add_argument(
        "--openfrontier",
        action="store_true",
        help="Include filtered aimar00/OpenFrontier-10K SFT (`default`) + DPO (`preferences_clean`) records.",
    )
    ap.add_argument("--openfrontier-repo", type=str, default="", help="Override OpenFrontier HF dataset repo ID")
    ap.add_argument("--max-openfrontier-sft", type=int, default=96)
    ap.add_argument("--max-openfrontier-dpo-pairs", type=int, default=32)
    ap.add_argument(
        "--openfrontier-domains",
        type=str,
        default=",".join(DEFAULT_OPENFRONTIER_DOMAINS),
        help="Comma-separated OpenFrontier-10K domains to include.",
    )
    ap.add_argument("--max-est-tokens", type=int, default=920, help="Conservative token ceiling for dsv41-tap (<=1024)")
    ap.add_argument("--reasoning-budget", type=int, default=75, help="DeepSeek-V4.1 Reasoning Effort header (1-100)")
    ap.add_argument("--batch-seqs", type=int, default=8, help="dsv41-tap batch size for exact DPO pair alignment")
    ap.add_argument("--val-batches", type=int, default=1, help="Number of tail validation batches (dsv41-tap convention)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stats-out", type=Path, default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    replay_records: list[dict[str, Any]] = []
    if args.max_pi > 0:
        pi_recs = convert_pi_sessions_to_replay(args.pi_sessions_glob, max_records=args.max_pi)
        print(f"[datasets] Harvested {len(pi_recs)} verified Pi session tool-call turns.")
        replay_records.extend(pi_recs)

    for ds_name in args.hf_dataset:
        hf_recs = convert_hf_xlam_or_toolace(ds_name, max_records=args.max_hf_per_ds)
        print(f"[datasets] Converted {len(hf_recs)} verified records from {ds_name}.")
        replay_records.extend(hf_recs)

    of_repo = args.openfrontier_repo or ("aimar00/OpenFrontier-10K" if args.openfrontier else "")
    if of_repo:
        domains = [d.strip() for d in args.openfrontier_domains.split(",") if d.strip()]
        sft_recs = convert_openfrontier_sft(
            repo_id=of_repo,
            allowed_domains=domains,
            max_records=args.max_openfrontier_sft,
            max_est_tokens=args.max_est_tokens,
            reasoning_budget=args.reasoning_budget,
            seed=args.seed,
        )
        dpo_pairs = convert_openfrontier_dpo_pairs(
            repo_id=of_repo,
            allowed_domains=domains,
            max_pairs=args.max_openfrontier_dpo_pairs,
            max_est_tokens=args.max_est_tokens,
            reasoning_budget=args.reasoning_budget,
            seed=args.seed,
        )
        print(
            f"[datasets] OpenFrontier ({of_repo}): selected {len(sft_recs)} SFT traces + "
            f"{len(dpo_pairs)} DPO pairs ({2 * len(dpo_pairs)} rows) within <= {args.max_est_tokens} est tokens."
        )
        out_records = assemble_sft_dpo_batches(
            sft_records=sft_recs,
            dpo_pairs=dpo_pairs,
            replay_records=replay_records,
            batch_seqs=args.batch_seqs,
            val_batches=args.val_batches,
            seed=args.seed,
        )
    else:
        out_records = replay_records

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = summarize_dataset(out_records, batch_seqs=args.batch_seqs, val_batches=args.val_batches)
    print(f"[datasets] Wrote {len(out_records)} total records -> {args.out}")
    print(f"[datasets] Summary: {json.dumps(summary, sort_keys=True)}")
    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
