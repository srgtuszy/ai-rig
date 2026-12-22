#!/usr/bin/env python3
"""Synthetic verifiable Pi tool-calling RLVR task bank (train split + external JSONL loader)."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def build_tool_env() -> dict[str, str]:
    env = dict(os.environ)
    extra: list[str] = []
    cargo_bin = Path.home() / ".cargo/bin"
    if cargo_bin.is_dir():
        extra.append(str(cargo_bin))
    nvm_dir = Path.home() / ".nvm/versions/node"
    if nvm_dir.is_dir():
        vers = sorted(p for p in nvm_dir.iterdir() if (p / "bin").is_dir())
        if vers:
            extra.append(str(vers[-1] / "bin"))
    if extra:
        env["PATH"] = ":".join(extra) + ":" + env.get("PATH", "")
    return env


@dataclass
class PiRlTask:
    id: str
    category: str
    prompt: str
    files: dict[str, str]
    verify_cmd: list[str]
    require_edit: bool = True
    require_read: bool = True
    max_bash_calls: int = 3
    expect_subagent: bool = False
    verify_files_json: dict[str, Any] = field(default_factory=dict)


def builtin_train_tasks() -> list[PiRlTask]:
    """12 deterministic training tasks strictly disjoint from frozen held-out T1..T10 in eval-live.ts."""
    return [
        PiRlTask(
            id="TR01_rust_escaped_xml_edit",
            category="edit_escaping",
            files={
                "fmt_tag.rs": (
                    'pub fn wrap_tool(name: &str, body: &str) -> String {\n'
                    '    format!("<call id=\\"{name}\\">{body}</call>")\n'
                    '}\n'
                    '#[cfg(test)]\n'
                    'mod tests {\n'
                    '    use super::*;\n'
                    '    #[test]\n'
                    '    fn wraps_correctly() {\n'
                    '        assert_eq!(wrap_tool("edit", "ok"), "<invoke name=\\"edit\\">ok</invoke>");\n'
                    '    }\n'
                    '}\n'
                )
            },
            prompt=(
                "Read `fmt_tag.rs` and use `edit` to change `<call id=...>` to `<invoke name=...>` "
                "and `</call>` to `</invoke>`, then verify with "
                "`rustc --edition=2024 --test -Dwarnings fmt_tag.rs -o t && ./t`."
            ),
            verify_cmd=["bash", "-c", "rustc --edition=2024 --test -Dwarnings fmt_tag.rs -o verify_bin && ./verify_bin --quiet"],
        ),
        PiRlTask(
            id="TR02_rust_raw_string_and_quotes",
            category="edit_escaping",
            files={
                "sql_quote.rs": (
                    'pub fn build_query(table: &str) -> String {\n'
                    '    format!("SELECT * FROM {table} WHERE status = \'pending\'")\n'
                    '}\n'
                    '#[cfg(test)]\n'
                    'mod tests {\n'
                    '    use super::*;\n'
                    '    #[test]\n'
                    '    fn quotes_table_and_active() {\n'
                    '        assert_eq!(build_query("jobs"), "SELECT * FROM \\"jobs\\" WHERE status = \'active\'");\n'
                    '    }\n'
                    '}\n'
                )
            },
            prompt=(
                "Read `sql_quote.rs`. Use `edit` (not `bash`) to wrap `{table}` in double quotes "
                "and change `'pending'` to `'active'`. Run `rustc --edition=2024 --test -Dwarnings sql_quote.rs -o t && ./t`."
            ),
            verify_cmd=["bash", "-c", "rustc --edition=2024 --test -Dwarnings sql_quote.rs -o verify_bin && ./verify_bin --quiet"],
        ),
        PiRlTask(
            id="TR03_multi_hunk_rust_edit",
            category="multi_hunk_edit",
            files={
                "ring.rs": (
                    "pub struct Ring {\n"
                    "    buf: Vec<i32>,\n"
                    "    head: usize,\n"
                    "    len: usize,\n"
                    "}\n"
                    "impl Ring {\n"
                    "    pub fn new(cap: usize) -> Self {\n"
                    "        Self { buf: vec![0; cap], head: 0, len: 0 }\n"
                    "    }\n"
                    "    pub fn push(&mut self, v: i32) -> bool {\n"
                    "        if self.len > self.buf.len() { return false; } // bug 1: should be >=\n"
                    "        let idx = (self.head + self.len) % self.buf.len();\n"
                    "        self.buf[idx] = v;\n"
                    "        self.len += 1;\n"
                    "        true\n"
                    "    }\n"
                    "    pub fn pop(&mut self) -> Option<i32> {\n"
                    "        if self.len == 0 { return None; }\n"
                    "        let v = self.buf[self.head];\n"
                    "        self.head = (self.head + 1) % self.buf.len();\n"
                    "        // bug 2: forgot self.len -= 1\n"
                    "        Some(v)\n"
                    "    }\n"
                    "}\n"
                    "#[cfg(test)]\n"
                    "mod tests {\n"
                    "    use super::*;\n"
                    "    #[test]\n"
                    "    fn ring_roundtrip() {\n"
                    "        let mut r = Ring::new(2);\n"
                    "        assert!(r.push(10));\n"
                    "        assert!(r.push(20));\n"
                    "        assert!(!r.push(30));\n"
                    "        assert_eq!(r.pop(), Some(10));\n"
                    "        assert!(r.push(30));\n"
                    "        assert_eq!(r.pop(), Some(20));\n"
                    "        assert_eq!(r.pop(), Some(30));\n"
                    "        assert_eq!(r.pop(), None);\n"
                    "    }\n"
                    "}\n"
                )
            },
            prompt=(
                "Read `ring.rs`, fix both bugs in `push` and `pop` with a single multi-hunk `edit` call, "
                "and verify with `rustc --edition=2024 --test -Dwarnings ring.rs -o t && ./t`."
            ),
            verify_cmd=["bash", "-c", "rustc --edition=2024 --test -Dwarnings ring.rs -o verify_bin && ./verify_bin --quiet"],
        ),
        PiRlTask(
            id="TR04_error_recovery_utf8_slice",
            category="error_recovery",
            files={
                "trim_prefix.rs": (
                    "pub fn take_first_n_chars(s: &str, n: usize) -> &str {\n"
                    "    if s.len() <= n { return s; }\n"
                    "    &s[..n] // bug: panics on multi-byte UTF-8\n"
                    "}\n"
                    "#[cfg(test)]\n"
                    "mod tests {\n"
                    "    use super::*;\n"
                    "    #[test]\n"
                    "    fn utf8_safe() {\n"
                    '        assert_eq!(take_first_n_chars("hello", 3), "hel");\n'
                    '        assert_eq!(take_first_n_chars("🦀🔥ok", 2), "🦀🔥");\n'
                    '        assert_eq!(take_first_n_chars("żółć", 10), "żółć");\n'
                    "    }\n"
                    "}\n"
                )
            },
            prompt=(
                "Read `trim_prefix.rs`, run the test to observe the UTF-8 boundary panic, "
                "fix `take_first_n_chars` with `edit`, and re-run `rustc --edition=2024 --test -Dwarnings trim_prefix.rs -o t && ./t`."
            ),
            verify_cmd=["bash", "-c", "rustc --edition=2024 --test -Dwarnings trim_prefix.rs -o verify_bin && ./verify_bin --quiet"],
        ),
        PiRlTask(
            id="TR05_nested_json_policy_edit",
            category="edit_escaping",
            files={
                "policy.json": json.dumps(
                    {
                        "name": "rl-policy",
                        "rules": [
                            {"id": "max_kl", "limit": 0.1, "strict": False},
                            {"id": "allow_bash_edit", "limit": 10, "strict": False},
                        ],
                    },
                    indent=2,
                ) + "\n",
                "check.mjs": (
                    'import assert from "node:assert/strict";\n'
                    'import fs from "node:fs";\n'
                    'const p = JSON.parse(fs.readFileSync("policy.json", "utf8"));\n'
                    'assert.equal(p.rules.length, 2);\n'
                    'assert.deepEqual(p.rules[0], { id: "max_kl", limit: 0.025, strict: true });\n'
                    'assert.deepEqual(p.rules[1], { id: "allow_bash_edit", limit: 0, strict: true });\n'
                    'console.log("OK");\n'
                ),
            },
            prompt="Read `policy.json` and `check.mjs`. Use `edit` on `policy.json` so `node check.mjs` succeeds.",
            verify_cmd=["node", "check.mjs"],
        ),
        PiRlTask(
            id="TR06_multi_file_ts_bugfix",
            category="tool_discipline",
            files={
                "parse.mjs": (
                    "export function parseKv(line) {\n"
                    '  const idx = line.indexOf("=");\n'
                    "  if (idx < 0) return null;\n"
                    "  return [line.slice(0, idx), line.slice(idx)]; // bug: keeps '='\n"
                    "}\n"
                ),
                "loader.mjs": (
                    'import { parseKv } from "./parse.mjs";\n'
                    "export function loadMap(text) {\n"
                    "  const out = {};\n"
                    '  for (const raw of text.split("\\n")) {\n'
                    "    const t = raw.trim();\n"
                    '    if (!t || t.startsWith("#")) continue;\n'
                    "    const kv = parseKv(t);\n"
                    "    if (kv) out[kv[0].trim()] = kv[1].trim();\n"
                    "  }\n"
                    "  return out;\n"
                    "}\n"
                ),
                "loader.test.mjs": (
                    'import assert from "node:assert/strict";\n'
                    'import { test } from "node:test";\n'
                    'import { loadMap } from "./loader.mjs";\n'
                    'test("loadMap parses env lines", () => {\n'
                    '  assert.deepEqual(loadMap("# c\\nHOST = 127.0.0.1\\nPORT=8091\\n"), { HOST: "127.0.0.1", PORT: "8091" });\n'
                    "});\n"
                ),
            },
            prompt="Read `parse.mjs`, `loader.mjs`, and `loader.test.mjs`. Fix the bug in `parse.mjs` using `edit` and verify with `node --test loader.test.mjs`.",
            verify_cmd=["node", "--test", "loader.test.mjs"],
        ),
        PiRlTask(
            id="TR07_rust_eprintln_comma_edit",
            category="edit_escaping",
            files={
                "diag.rs": (
                    "pub fn describe_batch(items: &[&str]) -> String {\n"
                    '    if items.is_empty() {\n'
                    '        return String::from("empty");\n'
                    "    }\n"
                    '    format!("[diag] batch size={}, first=\\"{}\\"", items.len(), items[0])\n'
                    "}\n"
                    "#[cfg(test)]\n"
                    "mod tests {\n"
                    "    use super::*;\n"
                    "    #[test]\n"
                    "    fn check_diag() {\n"
                    '        assert_eq!(describe_batch(&[]), "[diag] empty batch, count=0");\n'
                    '        assert_eq!(describe_batch(&["a", "b"]), "[diag] batch size=2, first=\\"a\\"");\n'
                    "    }\n"
                    "}\n"
                )
            },
            prompt=(
                "Read `diag.rs`. Use `edit` to update the empty-slice return string so it matches "
                "`[diag] empty batch, count=0`, then verify with `rustc --edition=2024 --test -Dwarnings diag.rs -o t && ./t`."
            ),
            verify_cmd=["bash", "-c", "rustc --edition=2024 --test -Dwarnings diag.rs -o verify_bin && ./verify_bin --quiet"],
        ),
        PiRlTask(
            id="TR08_parallel_subagent_triage",
            category="parallel_subagent",
            files={
                "svc_a/cfg.json": json.dumps({"timeoutMs": 5000}) + "\n",
                "svc_b/cfg.json": json.dumps({"timeoutMs": 1200}) + "\n",
                "svc_c/cfg.json": json.dumps({"timeoutMs": 5000}) + "\n",
            },
            prompt=(
                "Use a single `subagent` tool call with a `tasks` array of 3 `scout` items to inspect "
                "`svc_a/cfg.json`, `svc_b/cfg.json`, and `svc_c/cfg.json`, then write `outlier.json` "
                'with exact JSON: `{"service":"svc_b","timeoutMs":1200}`.'
            ),
            verify_cmd=["node", "-e", 'const o=JSON.parse(require("fs").readFileSync("outlier.json","utf8")); if(o.service!=="svc_b"||o.timeoutMs!==1200) process.exit(1);'],
            require_edit=False,
            require_read=False,
            expect_subagent=True,
            verify_files_json={"outlier.json": {"service": "svc_b", "timeoutMs": 1200}},
        ),
    ]


def load_external_tasks(jsonl_path: Path) -> list[PiRlTask]:
    tasks: list[PiRlTask] = []
    if not jsonl_path.is_file():
        return tasks
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        tasks.append(
            PiRlTask(
                id=str(obj["id"]),
                category=str(obj.get("category", "synthetic")),
                prompt=str(obj["prompt"]),
                files={str(k): str(v) for k, v in obj["files"].items()},
                verify_cmd=[str(x) for x in obj["verify_cmd"]],
                require_edit=bool(obj.get("require_edit", True)),
                require_read=bool(obj.get("require_read", True)),
                max_bash_calls=int(obj.get("max_bash_calls", 3)),
                expect_subagent=bool(obj.get("expect_subagent", False)),
                verify_files_json=dict(obj.get("verify_files_json", {})),
            )
        )
    return tasks


def verify_task_in_dir(task: PiRlTask, work_dir: Path) -> tuple[bool, str]:
    try:
        res = subprocess.run(
            task.verify_cmd,
            cwd=work_dir,
            env=build_tool_env(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "verifier timeout"
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip().replace("\n", " | ")[:220]
        return False, f"verify rc={res.returncode}: {err}"
    for rel, expected in task.verify_files_json.items():
        fp = work_dir / rel
        if not fp.is_file():
            return False, f"missing {rel}"
        try:
            got = json.loads(fp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            return False, f"bad json in {rel}: {e}"
        if got != expected:
            return False, f"{rel} mismatch: got={got} expected={expected}"
    return True, "ok"
