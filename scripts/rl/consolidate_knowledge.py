#!/usr/bin/env python3
"""Fast-Layer Nightly Knowledge & Skill Consolidator (Zero GPU, Zero Weight Drift).

Scans recent daytime Pi sessions (`~/.pi/agent/sessions/*/*.jsonl`), git commits, and
`knowledge/experiments.jsonl`, then distills strictly verified engineering lessons into:
  1. Compact auto-discovered Agent Skills (`~/.agents/skills/airig-learned-<repo>/SKILL.md`)
     compatible with `crates/airig-router/src/skills.rs` and Pi's `<available_skills>`.
  2. Deterministic sandbox-verified repo RLVR tasks (`~/.local/share/ai-rig/rl_nightly/repo_tasks.jsonl`)
     targeting the most frequent real failure traps.
  3. Structured consolidation report (`~/.local/share/ai-rig/rl_nightly/consolidation_latest.json`).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pi_tasks import PiRlTask, verify_task_in_dir

_SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|token|secret|password|bearer|authorization)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\.]{8,}['\"]?"),
    re.compile(r"\b(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,}|hf_[A-Za-z0-9]{16,})\b"),
    re.compile(r"(?i)(auth\.json|\.env\b|credentials\.json)"),
]

_USEFUL_CMD_PREFIXES = (
    "cargo ",
    "npm ",
    "node ",
    "uv ",
    "pytest",
    "git ",
    "airig-ctl ",
    "amd-smi ",
    "systemctl --user ",
    "podman ",
    "make ",
    "cmake ",
)


def sanitize_text(text: str, max_len: int = 160) -> str:
    clean = " ".join(text.strip().split())
    for pat in _SECRET_PATTERNS:
        clean = pat.sub("[REDACTED]", clean)
    if len(clean) > max_len:
        clean = clean[: max_len - 3] + "..."
    return clean


def contains_secret_hint(text: str) -> bool:
    return any(p.search(text) for p in _SECRET_PATTERNS)


def valid_skill_slug(raw: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    if not s:
        s = "workspace"
    if not s[0].isalpha():
        s = "r-" + s
    slug = f"airig-learned-{s}"[:64].rstrip("-")
    if not slug[-1].isalnum():
        slug = slug + "0"
    return slug


def resolve_repo_root(cwd: str | None) -> tuple[str, Path | None]:
    if not cwd:
        return "general", None
    p = Path(cwd)
    if not p.exists():
        name = p.name or "general"
        return name, None
    cur = p if p.is_dir() else p.parent
    for cand in [cur, *cur.parents]:
        dot_git = cand / ".git"
        if dot_git.is_dir():
            return cand.name, cand
        if dot_git.is_file():
            # Git worktree: resolve canonical repo name from gitdir parent
            try:
                txt = dot_git.read_text(encoding="utf-8").strip()
                if txt.startswith("gitdir:"):
                    gd = Path(txt.split(":", 1)[1].strip())
                    if not gd.is_absolute():
                        gd = (cand / gd).resolve()
                    # <main>/.git/worktrees/<wt> -> <main>.name
                    if gd.parent.name == "worktrees" and gd.parent.parent.name == ".git":
                        return gd.parent.parent.parent.name, cand
            except Exception:
                pass
            return cand.name, cand
    return cur.name or "general", cur


def classify_tool_error(tool_name: str, err_text: str) -> str:
    low = err_text.lower()
    if "validation failed" in low or "expected object" in low or "required property" in low:
        return f"schema:{tool_name}"
    if tool_name == "edit" and ("could not find" in low or "must match" in low or "exact" in low):
        return "edit_mismatch"
    if "file not found" in low or "no such file" in low or "enoent" in low:
        return f"missing_path:{tool_name}"
    if "command not found" in low or "not found" in low:
        return "command_not_found"
    if "error[e" in low or "could not compile" in low or "cannot find" in low:
        return "compile_error"
    if "test result: failed" in low or "assertion" in low or "failed" in low:
        return "test_failure"
    if "timed out" in low or "timeout" in low:
        return "timeout"
    return f"error:{tool_name}"


def extract_tool_result_text(msg: dict[str, Any]) -> str:
    content = msg.get("content", "")
    if isinstance(content, list):
        return "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict) and c.get("type") == "text")
    return str(content)


def harvest_pi_sessions(
    sessions_glob: str,
    lookback_days: int,
) -> dict[str, Any]:
    cutoff = time.time() - lookback_days * 86400.0
    files = sorted(glob.glob(sessions_glob), key=lambda p: os.path.getmtime(p), reverse=True)

    per_repo: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "repo_path": None,
            "sessions": 0,
            "tool_calls": 0,
            "tool_errors": Counter(),
            "verified_cmds": Counter(),
            "recoveries": [],
            "hot_files": Counter(),
        }
    )
    global_errors: Counter[str] = Counter()
    sessions_scanned = 0

    for fp in files:
        try:
            if os.path.getmtime(fp) < cutoff:
                continue
        except OSError:
            continue

        entries: list[dict[str, Any]] = []
        try:
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
        except Exception:
            continue

        if not entries:
            continue

        session_cwd: str | None = None
        for e in entries[:5]:
            if e.get("type") == "session" and e.get("cwd"):
                session_cwd = str(e["cwd"])
                break
        repo_name, repo_path = resolve_repo_root(session_cwd)
        bucket = per_repo[repo_name]
        if repo_path is not None and bucket["repo_path"] is None:
            bucket["repo_path"] = str(repo_path)
        bucket["sessions"] += 1
        sessions_scanned += 1

        # Map toolCallId -> (isError, text)
        results_by_id: dict[str, tuple[bool, str]] = {}
        for e in entries:
            if e.get("type") != "message":
                continue
            m = e.get("message", {})
            if m.get("role") == "toolResult" and m.get("toolCallId"):
                results_by_id[str(m["toolCallId"])] = (
                    bool(m.get("isError", False)),
                    extract_tool_result_text(m),
                )

        # Walk assistant tool calls in chronological order to find verified commands & error->recovery pairs
        pending_err: dict[str, tuple[str, str]] = {}  # tool_name -> (err_class, detail)
        for e in entries:
            if e.get("type") != "message":
                continue
            m = e.get("message", {})
            if m.get("role") != "assistant":
                continue
            blocks = m.get("content", [])
            if not isinstance(blocks, list):
                continue
            for b in blocks:
                if not isinstance(b, dict) or b.get("type") != "toolCall":
                    continue
                tc_id = str(b.get("id", ""))
                tname = str(b.get("name", ""))
                targs = b.get("arguments", {})
                if not isinstance(targs, dict):
                    targs = {}
                bucket["tool_calls"] += 1

                if tname in ("read", "edit", "write") and isinstance(targs.get("path"), str):
                    p_str = str(targs["path"])
                    if not contains_secret_hint(p_str):
                        bucket["hot_files"][p_str] += 1

                is_err, res_txt = results_by_id.get(tc_id, (False, ""))
                if is_err:
                    ecls = classify_tool_error(tname, res_txt)
                    bucket["tool_errors"][ecls] += 1
                    global_errors[ecls] += 1
                    pending_err[tname] = (ecls, sanitize_text(res_txt, 110))
                else:
                    if tname == "bash" and isinstance(targs.get("command"), str):
                        cmd_raw = " ".join(targs["command"].strip().split())
                        if (
                            cmd_raw
                            and len(cmd_raw) <= 140
                            and not contains_secret_hint(cmd_raw)
                            and any(cmd_raw.startswith(pfx) for pfx in _USEFUL_CMD_PREFIXES)
                        ):
                            bucket["verified_cmds"][cmd_raw] += 1
                    if tname in pending_err:
                        ecls, err_detail = pending_err.pop(tname)
                        fix_hint = ""
                        if tname == "bash" and isinstance(targs.get("command"), str):
                            cmd_clean = " ".join(targs["command"].strip().split())
                            if any(cmd_clean.startswith(pfx) for pfx in _USEFUL_CMD_PREFIXES):
                                fix_hint = sanitize_text(cmd_clean, 100)
                        elif isinstance(targs.get("path"), str):
                            fix_hint = f"{tname} on {sanitize_text(str(targs['path']), 80)}"
                        if fix_hint and len(bucket["recoveries"]) < 12:
                            bucket["recoveries"].append(
                                {"error_class": ecls, "error": err_detail, "recovery": fix_hint}
                            )

    return {
        "sessions_scanned": sessions_scanned,
        "global_errors": dict(global_errors.most_common(20)),
        "per_repo": per_repo,
    }


def harvest_git_lessons(repo_path: Path, max_commits: int = 12) -> list[str]:
    if not (repo_path / ".git").exists():
        return []
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_path), "log", f"-n{max_commits}", "--pretty=format:%h %s"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode != 0:
            return []
        out = []
        for ln in res.stdout.splitlines():
            ln = ln.strip()
            if ln and not contains_secret_hint(ln):
                out.append(sanitize_text(ln, 115))
        return out[:8]
    except Exception:
        return []


def harvest_experiment_warnings(repo_path: Path, limit: int = 6) -> tuple[list[str], list[str]]:
    exp_file = repo_path / "knowledge" / "experiments.jsonl"
    if not exp_file.is_file():
        return [], []
    rejected: list[tuple[float, str]] = []
    promoted: list[tuple[float, str]] = []
    for line in exp_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        verdict = str(rec.get("verdict", ""))
        lesson = sanitize_text(str(rec.get("lesson", "")), 140)
        if not lesson:
            continue
        score = abs(float(rec.get("value_score", 1.0) or 1.0))
        if verdict.startswith("REJECTED"):
            rejected.append((score, lesson))
        elif verdict in ("PROMOTED", "STAGED"):
            promoted.append((score, lesson))
    rejected.sort(key=lambda x: x[0], reverse=True)
    promoted.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in rejected[:limit]], [x[1] for x in promoted[:limit]]


def render_learned_skill_md(
    slug: str,
    repo_name: str,
    repo_path: Path | None,
    bucket: dict[str, Any],
    git_commits: list[str],
    rejected_warnings: list[str],
    promoted_wins: list[str],
    date_str: str,
) -> str:
    desc = (
        f"Auto-consolidated verified engineering lessons, working build/test commands, and failure traps "
        f"for {repo_name} (updated {date_str} from Pi sessions and git history)."
    )[:1000]

    lines: list[str] = [
        "---",
        f"name: {slug}",
        f"description: {json.dumps(desc)}",
        "---",
        "",
        f"# Learned Engineering Playbook — `{repo_name}`",
        "",
        f"Updated `{date_str}` from `{bucket['sessions']}` recent Pi sessions (`{bucket['tool_calls']}` tool calls).",
        "",
        "## Ruthless Execution Rules",
        "- Read target files before calling `edit`. Copy `oldText` verbatim with exact whitespace.",
        "- Use structured `edit` for file modifications. Do not patch files with `bash` (`sed`, `perl`, `cat <<EOF`).",
        "- On any tool or compiler error, diagnose root cause once and change approach. Do not repeat identical failing calls.",
        "- Verify changes with exact build or test commands before reporting completion.",
    ]

    top_cmds = [cmd for cmd, _ in bucket["verified_cmds"].most_common(6)]
    if top_cmds:
        lines.extend(["", "## Verified Working Commands"])
        for cmd in top_cmds:
            lines.append(f"- `{cmd}`")

    top_errs = bucket["tool_errors"].most_common(5)
    if top_errs:
        lines.extend(["", "## Observed Failure Traps (Avoid)"])
        for ecls, cnt in top_errs:
            if ecls == "edit_mismatch":
                lines.append(f"- `edit_mismatch` ({cnt}x): Re-read the exact line range before retrying `edit`.")
            elif ecls.startswith("schema:"):
                lines.append(f"- `{ecls}` ({cnt}x): Emit valid JSON arrays/objects with escaped inner quotes and newlines.")
            elif ecls == "compile_error":
                lines.append(f"- `compile_error` ({cnt}x): Inspect full compiler diagnostic and fix all errors in one edit.")
            else:
                lines.append(f"- `{ecls}` ({cnt}x): Check preconditions before invoking the tool.")

    if bucket["recoveries"]:
        lines.extend(["", "## Verified Error Recoveries"])
        seen_rec: set[str] = set()
        for r in bucket["recoveries"][:5]:
            sig = f"{r['error_class']}|{r['recovery']}"
            if sig in seen_rec:
                continue
            seen_rec.add(sig)
            lines.append(f"- After `{r['error_class']}` -> fixed via `{r['recovery']}`.")

    if rejected_warnings:
        lines.extend(["", "## Proven Dead Ends (`experiments.jsonl`)"])
        for w in rejected_warnings[:5]:
            lines.append(f"- Do not repeat: {w}")

    if promoted_wins:
        lines.extend(["", "## Proven Wins (`experiments.jsonl`)"])
        for w in promoted_wins[:4]:
            lines.append(f"- Keep invariant: {w}")

    if git_commits:
        lines.extend(["", "## Recent Repo Trajectory"])
        for c in git_commits[:5]:
            lines.append(f"- `{c}`")

    # Strictly bound skill size to <= 95 lines so Turn-0 context stays compact
    if len(lines) > 95:
        lines = lines[:95]
    return "\n".join(lines) + "\n"


def synthesize_targeted_repo_tasks(global_errors: dict[str, int]) -> list[dict[str, Any]]:
    """Build deterministic, sandbox-verifiable coding tasks targeting the top real failure traps."""
    candidates: list[dict[str, Any]] = [
        {
            "id": "CONSOL_EDIT_QUOTES_RS",
            "category": "rust_edit_precision",
            "prompt": (
                "Inspect `src/lib.rs` with `read`. Fix `format_json_field` so double quotes and backslashes "
                "inside `val` are properly escaped before wrapping in quotes. Use `edit` (do not patch via `bash`), "
                "then verify with `rustc --test src/lib.rs -o /tmp/t_q && /tmp/t_q`."
            ),
            "files": {
                "src/lib.rs": (
                    'pub fn format_json_field(key: &str, val: &str) -> String {\n'
                    '    format!("\\"{}\\":\\"{}\\"", key, val)\n'
                    '}\n\n'
                    '#[cfg(test)]\n'
                    'mod tests {\n'
                    '    use super::*;\n'
                    '    #[test]\n'
                    '    fn escapes_quotes_and_slashes() {\n'
                    '        assert_eq!(format_json_field("cmd", r#"a\\b "c""#), r#"\"cmd\":\"a\\\\b \\\"c\\\"\""#.replace("\\\\\\"", "\\\\\\""));\n'
                    '    }\n'
                    '}\n'
                )
            },
            "verify_cmd": ["bash", "-lc", "rustc --test src/lib.rs -o test_bin && ./test_bin"],
            "require_edit": True,
            "require_read": True,
            "max_bash_calls": 2,
            "expect_subagent": False,
        },
        {
            "id": "CONSOL_TS_SCHEMA_GUARD",
            "category": "ts_tool_discipline",
            "prompt": (
                "Read `src/guard.ts` and `test.mjs`. Fix `parseEditHunks` so it rejects non-array `edits` "
                "and trims empty oldText hunks, then verify with `node test.mjs`. Use `edit`, not `bash`, to modify code."
            ),
            "files": {
                "src/guard.ts": (
                    "export function parseEditHunks(raw) {\n"
                    "  return raw.edits;\n"
                    "}\n"
                ),
                "test.mjs": (
                    "import assert from 'node:assert/strict';\n"
                    "import { parseEditHunks } from './src/guard.ts';\n"
                    "assert.throws(() => parseEditHunks({ edits: 'bad' }));\n"
                    "assert.deepEqual(\n"
                    "  parseEditHunks({ edits: [{ oldText: '', newText: 'x' }, { oldText: 'a', newText: 'b' }] }),\n"
                    "  [{ oldText: 'a', newText: 'b' }]\n"
                    ");\n"
                    "console.log('OK');\n"
                ),
            },
            "verify_cmd": ["node", "--experimental-strip-types", "test.mjs"],
            "require_edit": True,
            "require_read": True,
            "max_bash_calls": 2,
            "expect_subagent": False,
        },
        {
            "id": "CONSOL_RUST_BORROW_FIX",
            "category": "rust_compile_recovery",
            "prompt": (
                "Read `src/cache.rs`, fix the bug in `LruSet::insert` so inserting an existing key refreshes its "
                "recency without duplicating it and respects `cap`, using `edit` (never `bash` patching). "
                "Verify with `rustc --test src/cache.rs -o test_lru && ./test_lru`."
            ),
            "files": {
                "src/cache.rs": (
                    "pub struct LruSet {\n"
                    "    cap: usize,\n"
                    "    items: Vec<u32>,\n"
                    "}\n\n"
                    "impl LruSet {\n"
                    "    pub fn new(cap: usize) -> Self { Self { cap, items: Vec::new() } }\n"
                    "    pub fn insert(&mut self, k: u32) {\n"
                    "        self.items.push(k);\n"
                    "    }\n"
                    "    pub fn as_slice(&self) -> &[u32] { &self.items }\n"
                    "}\n\n"
                    "#[cfg(test)]\n"
                    "mod tests {\n"
                    "    use super::*;\n"
                    "    #[test]\n"
                    "    fn deduplicates_and_evicts_oldest() {\n"
                    "        let mut s = LruSet::new(2);\n"
                    "        s.insert(1); s.insert(2); s.insert(1); s.insert(3);\n"
                    "        assert_eq!(s.as_slice(), &[1, 3]);\n"
                    "    }\n"
                    "}\n"
                )
            },
            "verify_cmd": ["bash", "-lc", "rustc --test src/cache.rs -o test_lru && ./test_lru"],
            "require_edit": True,
            "require_read": True,
            "max_bash_calls": 2,
            "expect_subagent": False,
        },
    ]

    # Fix test expectation in CONSOL_EDIT_QUOTES_RS so it is crisp & unambiguous
    candidates[0]["files"]["src/lib.rs"] = (
        'pub fn format_json_field(key: &str, val: &str) -> String {\n'
        '    format!("\\"{}\\":\\"{}\\"", key, val)\n'
        '}\n\n'
        '#[cfg(test)]\n'
        'mod tests {\n'
        '    use super::*;\n'
        '    #[test]\n'
        '    fn escapes_quotes_and_slashes() {\n'
        '        let got = format_json_field("cmd", "a\\\\b \\"c\\"");\n'
        '        assert_eq!(got, "\\"cmd\\":\\"a\\\\\\\\b \\\\\\"c\\\\\\"\\"");\n'
        '    }\n'
        '}\n'
    )

    # Verify each starter task FAILS before editing (proving the verification harness catches the bug!)
    verified_tasks: list[dict[str, Any]] = []
    import shutil
    import tempfile

    for raw in candidates:
        t = PiRlTask(**raw)
        td = Path(tempfile.mkdtemp(prefix="airig_consol_chk_"))
        try:
            for rel, body in t.files.items():
                fp = td / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(body, encoding="utf-8")
            ok_before, _ = verify_task_in_dir(t, td)
            if not ok_before:
                verified_tasks.append(raw)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    # Prioritize tasks matching active failure classes
    if global_errors.get("edit_mismatch", 0) > 0 or global_errors.get("schema:edit", 0) > 0:
        verified_tasks.sort(key=lambda r: 0 if "EDIT" in r["id"] or "SCHEMA" in r["id"] else 1)
    return verified_tasks


def main() -> None:
    ap = argparse.ArgumentParser(description="Consolidate daytime Pi sessions & git lessons into Agent Skills + RLVR tasks.")
    ap.add_argument("--repo-root", type=Path, default=Path.cwd())
    ap.add_argument("--sessions-glob", type=str, default=str(Path.home() / ".pi/agent/sessions/*/*.jsonl"))
    ap.add_argument("--skills-root", type=Path, default=Path.home() / ".agents/skills")
    ap.add_argument("--work-dir", type=Path, default=Path.home() / ".local/share/ai-rig/rl_nightly")
    ap.add_argument("--lookback-days", type=int, default=14)
    ap.add_argument("--min-tool-calls", type=int, default=3)
    ap.add_argument("--append-experiment", action="store_true")
    args = ap.parse_args()

    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    harvested = harvest_pi_sessions(args.sessions_glob, args.lookback_days)
    skills_written: list[dict[str, Any]] = []

    args.skills_root.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Always ensure active repo gets a consolidated skill even if sessions were mostly in worktrees
    active_repo_name, active_repo_path = resolve_repo_root(str(args.repo_root.resolve()))
    if active_repo_name not in harvested["per_repo"]:
        harvested["per_repo"][active_repo_name] = {
            "repo_path": str(active_repo_path or args.repo_root.resolve()),
            "sessions": 0,
            "tool_calls": 0,
            "tool_errors": Counter(),
            "verified_cmds": Counter(),
            "recoveries": [],
            "hot_files": Counter(),
        }

    for repo_name, bucket in sorted(harvested["per_repo"].items()):
        if repo_name in ("general", Path.home().name):
            continue
        if bucket["repo_path"] and Path(bucket["repo_path"]).resolve() == Path.home().resolve():
            continue
        if bucket["tool_calls"] < args.min_tool_calls and repo_name != active_repo_name:
            continue
        repo_path = Path(bucket["repo_path"]) if bucket["repo_path"] else None
        if repo_path is None and repo_name == active_repo_name:
            repo_path = args.repo_root.resolve()
        git_commits = harvest_git_lessons(repo_path) if repo_path else []
        rejected_w, promoted_w = harvest_experiment_warnings(repo_path) if repo_path else ([], [])

        slug = valid_skill_slug(repo_name)
        skill_dir = args.skills_root / slug
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_md = skill_dir / "SKILL.md"
        content = render_learned_skill_md(
            slug=slug,
            repo_name=repo_name,
            repo_path=repo_path,
            bucket=bucket,
            git_commits=git_commits,
            rejected_warnings=rejected_w,
            promoted_wins=promoted_w,
            date_str=date_str,
        )
        skill_md.write_text(content, encoding="utf-8")
        skills_written.append(
            {
                "name": slug,
                "repo": repo_name,
                "path": str(skill_md),
                "sessions": bucket["sessions"],
                "tool_calls": bucket["tool_calls"],
                "verified_cmds": len(bucket["verified_cmds"]),
                "recoveries": len(bucket["recoveries"]),
                "lines": len(content.splitlines()),
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()[:12],
            }
        )

    # Generate verified targeted RLVR tasks
    repo_tasks = synthesize_targeted_repo_tasks(harvested["global_errors"])
    tasks_path = args.work_dir / "repo_tasks.jsonl"
    with open(tasks_path, "w", encoding="utf-8") as tf:
        for t in repo_tasks:
            tf.write(json.dumps(t, ensure_ascii=False) + "\n")

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "lookback_days": args.lookback_days,
        "sessions_scanned": harvested["sessions_scanned"],
        "global_errors": harvested["global_errors"],
        "skills_updated": skills_written,
        "repo_tasks_path": str(tasks_path),
        "repo_tasks_count": len(repo_tasks),
    }
    rep_path = args.work_dir / "consolidation_latest.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.append_experiment:
        # Keep private skill paths & repo names strictly in local private history (never tracked in git!)
        hist_file = args.work_dir / "consolidation_history.jsonl"
        rec = {
            "id": f"consol-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
            "timestamp": report["timestamp"],
            "sessions_scanned": report["sessions_scanned"],
            "skills_updated": [s["name"] for s in skills_written],
            "repo_tasks_count": len(repo_tasks),
            "top_errors": list(harvested["global_errors"].items())[:5],
        }
        with open(hist_file, "a", encoding="utf-8") as hf:
            hf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
