#!/usr/bin/env python3
"""Exact DeepSeek-V4.1 `<｜DSML｜ calls>` prompt formatter, parser, and Pi tool schema validator."""

from __future__ import annotations

import json
import re
from typing import Any

DSV41_BOS = "<｜begin▁of▁sentence｜>"
DSV41_EOS = "<｜end▁of▁sentence｜>"
DSV41_SYS = "<｜System｜>"
DSV41_USER = "<｜User｜>"
DSV41_ASST = "<｜Assistant｜>"
DSV41_DSML = "｜DSML｜"

PI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read the contents of a file. Use offset and limit for large files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to read"},
                    "offset": {"type": "integer", "description": "1-indexed line number to start from"},
                    "limit": {"type": "integer", "description": "Maximum number of lines to read"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Make precise text replacements in a file using an array of exact oldText/newText edits.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to edit"},
                    "edits": {
                        "type": "array",
                        "description": "List of exact search-and-replace hunks",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {"type": "string"},
                                "newText": {"type": "string"},
                            },
                            "required": ["oldText", "newText"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write full content to a file, creating parent directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to write"},
                    "content": {"type": "string", "description": "Full file contents"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "subagent",
            "description": "Delegate isolated tasks to read-only or worker subagents. Pass `tasks` for parallel runs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "agent": {"type": "string", "enum": ["scout", "analyst", "reviewer", "worker"]},
                    "task": {"type": "string"},
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "agent": {"type": "string", "enum": ["scout", "analyst", "reviewer", "worker"]},
                                "task": {"type": "string"},
                            },
                            "required": ["agent", "task"],
                        },
                    },
                },
            },
        },
    },
]


def render_dsv41_tools_block(tools: list[dict[str, Any]]) -> str:
    if not tools:
        return ""
    schemas = []
    for t in tools:
        fn = t.get("function", t)
        if isinstance(fn, dict):
            cleaned = {k: v for k, v in fn.items() if k not in ("namespace", "defer_loading", "strict")}
            schemas.append(json.dumps(cleaned, ensure_ascii=False))
    if not schemas:
        return ""
    header = (
        "## Tools\n\n"
        'You have access to a set of tools to help answer the user\'s question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:\n\n'
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="$TOOL_NAME">\n'
        '<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>\n'
        "...\n"
        "</｜DSML｜ invoke>\n"
        '<｜DSML｜ invoke name="$TOOL_NAME2">\n'
        "...\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>\n\n"
        'String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n\n'
        "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
        "Otherwise, output directly after </think> with tool calls or final response.\n\n"
        "### Available Tool Schemas\n\n"
    )
    return (
        header
        + "\n".join(schemas)
        + "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
    )


def render_dsml_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    if not tool_calls:
        return ""
    parts = [f"<{DSV41_DSML} calls>"]
    for tc in tool_calls:
        fn = tc.get("function", tc)
        name = str(fn.get("name", ""))
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        lines = [f'<{DSV41_DSML} invoke name="{name}">']
        for k, v in args.items():
            if isinstance(v, str):
                lines.append(
                    f'<{DSV41_DSML} parameter name="{k}" string="true">{v}</{DSV41_DSML} parameter>'
                )
            else:
                js = json.dumps(v, ensure_ascii=False)
                lines.append(
                    f'<{DSV41_DSML} parameter name="{k}" string="false">{js}</{DSV41_DSML} parameter>'
                )
        lines.append(f"</{DSV41_DSML} invoke>")
        parts.append("\n".join(lines))
    parts.append(f"</{DSV41_DSML} calls>")
    return "\n".join(parts)


def format_dsv41_chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
    reasoning_budget: int = 65,
    add_generation_prompt: bool = True,
) -> str:
    """Exact mirror of `format_dsv41_prompt` in `crates/airig-router/src/dsv41_chat.rs`."""
    tools_block = render_dsv41_tools_block(tools or [])
    out = [DSV41_BOS]
    sys_content = ""
    rest: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") in ("system", "developer") and not rest and not sys_content:
            sys_content = str(m.get("content", ""))
        else:
            rest.append(m)

    if enable_thinking or sys_content or tools_block:
        out.append(DSV41_SYS)
    if enable_thinking:
        out.append(
            f"Reasoning Effort: {max(1, min(100, reasoning_budget))} "
            "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        )
    if sys_content:
        out.append(sys_content)
    if tools_block:
        if sys_content:
            out.append("\n\n")
        out.append(tools_block)

    i = 0
    while i < len(rest):
        m = rest[i]
        role = m.get("role", "user")
        if role in ("user", "tool"):
            out.append(DSV41_USER)
            blocks: list[str] = []
            while i < len(rest) and rest[i].get("role") in ("user", "tool"):
                cur = rest[i]
                if cur.get("role") == "tool":
                    blocks.append(f"<tool_result>{cur.get('content', '')}</tool_result>")
                else:
                    blocks.append(str(cur.get("content", "")))
                i += 1
            out.append("\n\n".join(blocks))
            if i < len(rest) or add_generation_prompt:
                out.append(DSV41_ASST)
                out.append("<think>" if enable_thinking else "</think>")
            continue

        if role == "assistant":
            if enable_thinking:
                reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
                out.append(str(reasoning))
                out.append("</think>")
            content = str(m.get("content") or "")
            if content:
                out.append(content)
            tcs = m.get("tool_calls") or []
            if tcs:
                out.append("\n\n" + render_dsml_tool_calls(tcs))
            out.append(DSV41_EOS)
        i += 1

    return "".join(out)


def validate_tool_call_schema(
    tool_name: str,
    arguments: Any,
    tools: list[dict[str, Any]],
) -> list[str]:
    """Validate a tool call against JSON Schema required keys and basic types."""
    errors: list[str] = []
    if tool_name.startswith(("tools.", "functions.", "default_api.")):
        errors.append(f"prefixed tool name: {tool_name}")
    tool_map = {t.get("function", t).get("name"): t.get("function", t) for t in tools}
    if tool_name not in tool_map:
        errors.append(f"unknown tool: {tool_name}")
        return errors
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as e:
            errors.append(f"malformed JSON arguments: {e}")
            return errors
    if not isinstance(arguments, dict):
        errors.append(f"arguments must be object, got {type(arguments).__name__}")
        return errors

    params = tool_map[tool_name].get("parameters", {})
    props = params.get("properties", {})
    for req in params.get("required", []):
        if req not in arguments:
            errors.append(f"missing required field '{req}'")
    for k, v in arguments.items():
        spec = props.get(k)
        if not spec:
            continue
        expected = spec.get("type")
        if expected == "string" and not isinstance(v, str):
            errors.append(f"{k}: expected string, got {type(v).__name__}")
        elif expected == "integer" and (isinstance(v, bool) or not isinstance(v, int)):
            errors.append(f"{k}: expected integer, got {type(v).__name__}")
        elif expected == "boolean" and not isinstance(v, bool):
            errors.append(f"{k}: expected boolean, got {type(v).__name__}")
        elif expected == "array":
            if not isinstance(v, list):
                errors.append(f"{k}: expected array, got {type(v).__name__}")
            else:
                item_spec = spec.get("items", {})
                if item_spec.get("type") == "object":
                    item_req = item_spec.get("required", [])
                    for idx, elem in enumerate(v):
                        if not isinstance(elem, dict):
                            errors.append(f"{k}.{idx}: expected object, got {type(elem).__name__}")
                        else:
                            for r in item_req:
                                if r not in elem:
                                    errors.append(f"{k}.{idx}.{r}: missing")
        elif expected == "object" and not isinstance(v, dict):
            errors.append(f"{k}: expected object, got {type(v).__name__}")
    return errors


_SHORT_THINK_REPEAT_RE = re.compile(r"(.{8,40}?)(?:\s*\1){3,}")


def has_short_think_loop(reasoning: str) -> bool:
    if not reasoning:
        return False
    return _SHORT_THINK_REPEAT_RE.search(reasoning[-600:]) is not None
