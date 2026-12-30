#!/usr/bin/env python3
"""AsmEvo-Style RDNA4 (`gfx1201`) AMDGCN Assembly Extractor, Metadata-Aware Rebuilder & Differential Verifier.

Implements a source-optional / post-lowering `gfx1201` AMDGCN `.s` optimization harness inspired by
`AsmEvo` (`arXiv:2608.20711`), calibrated specifically for AMD RDNA4 (`gfx1201`, Wave32, Code Object v6):

  1. `extract`: Extracts a standalone, round-trip-assemblable single-kernel `.s` + `K0.hsaco` binary
     oracle from a full `.s` or `.hip` file (including referenced `.rodata` LUT `@object` tables and
     the kernel's `.amdgpu_metadata` YAML entry) and verifies Stage-0 round-trip rebuild (`S0`).
  2. `profile`: Summarizes basic-block hot windows, RDNA4 wait counters (`s_wait_loadcnt`, `s_wait_dscnt`,
     `s_wait_kmcnt`), `s_delay_alu`, LDS `ds_bpermute_b32`, VOPD `v_dual_*`, `v_wmma_*`, and branches.
  3. `rebuild`: Rescans edited `.s` for `v0..vN`, `s0..sN`, and `vcc` usage, regenerates consistent
     `.amdhsa_kernel` + `.amdgpu_metadata` resource fields while freezing `.kernarg_segment_size` / `.args`
     ABI against `K0`, assembles `<cand>.hsaco` in ~80 ms via `clang++ -x assembler`, and gates on RDNA4
     silicon invariants (`Wave32`, `0` VGPR/SGPR spills, `0` scratch, `LDS <= max_lds`).
  4. `eval`: Compiles and runs a paired C++ differential-equivalence + interleaved A/B `hipEventElapsedTime`
     driver (`K0.hsaco` vs `K_cand.hsaco` in the same GPU context) so correctness strictly precedes timing
     and R9700 dynamic SMU clock drift cancels across paired trials.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any


def resolve_rocm_root() -> Path:
    env_p = os.environ.get("ROCM_PATH")
    if env_p and Path(env_p).is_dir():
        return Path(env_p)
    if Path("/opt/rocm").is_dir():
        return Path("/opt/rocm")
    return Path("/opt/rocm-7.2.4")


def build_rocm_env(rocm: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{rocm / 'bin'}:{rocm / 'llvm/bin'}:{env.get('PATH', '')}"
    ld = f"{rocm / 'lib'}:/opt/rocm-7.2.4/lib"
    env["LD_LIBRARY_PATH"] = f"{ld}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else ld
    if Path("/usr/lib/gcc/x86_64-linux-gnu/13").is_dir():
        gp = "/usr/lib/gcc/x86_64-linux-gnu/13:/usr/lib/x86_64-linux-gnu"
        env["LIBRARY_PATH"] = f"{gp}:{env['LIBRARY_PATH']}" if env.get("LIBRARY_PATH") else gp
    return env


def gcc_extra_flags() -> list[str]:
    if Path("/usr/lib/gcc/x86_64-linux-gnu/13").is_dir():
        return ["--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13"]
    return []


def parse_amdgpu_notes(notes_out: str) -> list[dict[str, Any]]:
    idx = notes_out.find("amdhsa.kernels:")
    if idx < 0:
        return []
    body = notes_out[idx:]
    blocks = re.split(r"\n  - (?=\.[a-z_]+:)", body)[1:]
    kernels: list[dict[str, Any]] = []
    for blk in blocks:
        def _num(key: str, default: int = 0) -> int:
            m = re.search(rf"^\s*\.{key}:\s*(\d+)", blk, flags=re.MULTILINE)
            return int(m.group(1)) if m else default

        def _str(key: str) -> str:
            m = re.search(rf"^\s*\.{key}:\s*([^\s\n]+)", blk, flags=re.MULTILINE)
            return m.group(1).strip() if m else ""

        name = _str("name")
        if not name:
            continue
        kernels.append(
            {
                "name": name,
                "vgpr_count": _num("vgpr_count"),
                "sgpr_count": _num("sgpr_count"),
                "lds_bytes": _num("group_segment_fixed_size"),
                "scratch_bytes": _num("private_segment_fixed_size"),
                "vgpr_spills": _num("vgpr_spill_count"),
                "sgpr_spills": _num("sgpr_spill_count"),
                "kernarg_size": _num("kernarg_segment_size"),
                "wavefront_size": _num("wavefront_size", 32),
                "wgp_mode": _num("workgroup_processor_mode", 1),
            }
        )
    return kernels


def summarize_asm_instructions(lines: list[str]) -> dict[str, Any]:
    counts = {
        "total_instructions": 0,
        "global_load": 0,
        "global_store": 0,
        "ds_load": 0,
        "ds_store": 0,
        "ds_bpermute": 0,
        "s_load": 0,
        "s_wait_loadcnt": 0,
        "s_wait_loadcnt_zero": 0,
        "s_wait_dscnt": 0,
        "s_wait_kmcnt": 0,
        "s_delay_alu": 0,
        "v_dual": 0,
        "v_dpp_or_permlane": 0,
        "v_fma": 0,
        "v_wmma": 0,
        "branches": 0,
    }
    in_meta = False
    for raw in lines:
        s = raw.strip()
        if s.startswith(".amdhsa_kernel") or s.startswith(".amdgpu_metadata"):
            in_meta = True
            continue
        if s.startswith(".end_amdhsa_kernel") or s.startswith(".end_amdgpu_metadata"):
            in_meta = False
            continue
        if in_meta or not s or s.startswith(";") or s.startswith(".") or s.endswith(":"):
            continue
        op = s.split()[0]
        counts["total_instructions"] += 1
        if op.startswith("global_load"):
            counts["global_load"] += 1
        elif op.startswith("global_store"):
            counts["global_store"] += 1
        elif op.startswith("ds_bpermute"):
            counts["ds_bpermute"] += 1
        elif op.startswith("ds_load") or op.startswith("ds_read"):
            counts["ds_load"] += 1
        elif op.startswith("ds_store") or op.startswith("ds_write"):
            counts["ds_store"] += 1
        elif op.startswith("s_load"):
            counts["s_load"] += 1
        elif op == "s_wait_loadcnt":
            counts["s_wait_loadcnt"] += 1
            if "0x0" in s or s.endswith(" 0"):
                counts["s_wait_loadcnt_zero"] += 1
        elif op == "s_wait_dscnt":
            counts["s_wait_dscnt"] += 1
        elif op == "s_wait_kmcnt":
            counts["s_wait_kmcnt"] += 1
        elif op == "s_delay_alu":
            counts["s_delay_alu"] += 1
        elif op.startswith("v_dual_"):
            counts["v_dual"] += 1
            if "fmac" in s or "fma_" in s:
                counts["v_fma"] += s.count("fmac") + s.count("fma_")
        elif "_dpp" in op or op.startswith("v_permlane"):
            counts["v_dpp_or_permlane"] += 1
        elif "fmac" in op or "fma_" in op:
            counts["v_fma"] += 1
        elif op.startswith("v_wmma_"):
            counts["v_wmma"] += 1
        elif op.startswith("s_cbranch") or op == "s_branch":
            counts["branches"] += 1
    return counts


def scan_register_usage(lines: list[str]) -> tuple[int, int, bool]:
    """Return `(next_free_vgpr, numbered_sgpr, uses_vcc)` across instruction lines."""
    max_v = 0
    max_s = 1
    uses_vcc = False
    re_v_range = re.compile(r"\bv\[(\d+):(\d+)\]")
    re_v_single = re.compile(r"\bv(\d+)\b")
    re_s_range = re.compile(r"\bs\[(\d+):(\d+)\]")
    re_s_single = re.compile(r"\bs(\d+)\b")
    re_vcc = re.compile(r"\bvcc(?:_lo|_hi)?\b")

    in_meta = False
    for raw in lines:
        code = raw.split(";")[0].strip()
        if code.startswith(".amdhsa_kernel") or code.startswith(".amdgpu_metadata"):
            in_meta = True
            continue
        if code.startswith(".end_amdhsa_kernel") or code.startswith(".end_amdgpu_metadata"):
            in_meta = False
            continue
        if in_meta or not code or code.startswith(".") or code.endswith(":"):
            continue
        for a, b in re_v_range.findall(code):
            max_v = max(max_v, int(a), int(b))
        for a in re_v_single.findall(code):
            max_v = max(max_v, int(a))
        for a, b in re_s_range.findall(code):
            max_s = max(max_s, int(a), int(b))
        for a in re_s_single.findall(code):
            max_s = max(max_s, int(a))
        if re_vcc.search(code):
            uses_vcc = True
    return max_v + 1, max_s + 1, uses_vcc


def update_asm_metadata(asm_text: str, kernel: str) -> tuple[str, dict[str, int]]:
    lines = asm_text.splitlines()
    next_vgpr, numbered_sgpr, uses_vcc = scan_register_usage(lines)
    reserve_vcc = 1 if uses_vcc else 0
    meta_sgpr_count = numbered_sgpr + (2 if uses_vcc else 0)

    txt = asm_text
    txt = re.sub(
        r"(\.amdhsa_next_free_vgpr\s+)\d+",
        rf"\g<1>{next_vgpr}",
        txt,
    )
    txt = re.sub(
        r"(\.amdhsa_next_free_sgpr\s+)\d+",
        rf"\g<1>{numbered_sgpr}",
        txt,
    )
    txt = re.sub(
        r"(\.amdhsa_reserve_vcc\s+)\d+",
        rf"\g<1>{reserve_vcc}",
        txt,
    )
    txt = re.sub(
        rf"(\.set\s+{re.escape(kernel)}\.num_vgpr,\s*)\d+",
        rf"\g<1>{next_vgpr}",
        txt,
    )
    txt = re.sub(
        rf"(\.set\s+{re.escape(kernel)}\.numbered_sgpr,\s*)\d+",
        rf"\g<1>{numbered_sgpr}",
        txt,
    )
    txt = re.sub(
        r"(\.vgpr_count:\s+)\d+",
        rf"\g<1>{next_vgpr}",
        txt,
    )
    txt = re.sub(
        r"(\.sgpr_count:\s+)\d+",
        rf"\g<1>{meta_sgpr_count}",
        txt,
    )
    return txt, {
        "vgpr_count": next_vgpr,
        "numbered_sgpr": numbered_sgpr,
        "sgpr_count": meta_sgpr_count,
        "reserve_vcc": reserve_vcc,
    }


def assemble_hsaco(
    asm_path: Path,
    out_hsaco: Path,
    arch: str,
    max_lds: int,
    expected_kernarg_size: int | None = None,
) -> dict[str, Any]:
    rocm = resolve_rocm_root()
    env = build_rocm_env(rocm)
    clang = rocm / "llvm/bin/clang++"
    readelf = rocm / "llvm/bin/llvm-readelf"

    cmd = [
        str(clang),
        "-x",
        "assembler",
        "-target",
        "amdgcn-amd-amdhsa",
        f"-mcpu={arch}",
        str(asm_path),
        "-o",
        str(out_hsaco),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Assembler failed:\n{(res.stderr or res.stdout).strip()[:2000]}")

    notes = subprocess.run(
        [str(readelf), "--notes", str(out_hsaco)],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    kernels = parse_amdgpu_notes(notes.stdout)
    if not kernels:
        raise RuntimeError("No AMDGPU kernel metadata found in assembled HSACO.")
    k = kernels[0]
    if k["wavefront_size"] != 32:
        raise RuntimeError(f"ABI/Wavefront gate failed: got Wave{k['wavefront_size']}, expected Wave32")
    if k["scratch_bytes"] > 0 or k["vgpr_spills"] > 0 or k["sgpr_spills"] > 0:
        raise RuntimeError(
            f"Spill gate failed: scratch={k['scratch_bytes']}B vgpr_spills={k['vgpr_spills']} sgpr_spills={k['sgpr_spills']}"
        )
    if k["lds_bytes"] > max_lds:
        raise RuntimeError(f"LDS gate failed: {k['lds_bytes']}B > {max_lds}B")
    if expected_kernarg_size is not None and k["kernarg_size"] != expected_kernarg_size:
        raise RuntimeError(
            f"ABI gate failed: kernarg_segment_size changed ({k['kernarg_size']} != {expected_kernarg_size})"
        )
    return k


def extract_single_kernel_asm(full_asm_text: str, kernel: str, arch: str) -> str:
    lines = full_asm_text.splitlines()
    label_idx = None
    for i, ln in enumerate(lines):
        if ln == f"{kernel}:" or ln.startswith(f"{kernel}: ") or ln.startswith(f"{kernel}:\t"):
            label_idx = i
            break
    if label_idx is None:
        raise RuntimeError(f"Kernel `{kernel}` not found in assembly input.")

    start_idx = label_idx
    while start_idx > 0 and (
        lines[start_idx - 1].strip().startswith((".protected", ".globl", ".p2align", ".type"))
    ):
        start_idx -= 1

    end_idx = None
    for i in range(label_idx + 1, len(lines)):
        if lines[i].strip().startswith(f".set {kernel}.num_named_barrier"):
            end_idx = i + 1
            break
    if end_idx is None:
        for i in range(label_idx + 1, len(lines)):
            if lines[i].strip() == ".end_amdhsa_kernel":
                end_idx = min(len(lines), i + 10)
                break
    if end_idx is None:
        raise RuntimeError(f"Could not find end of kernel `{kernel}` in assembly input.")

    kernel_lines = lines[start_idx:end_idx]
    kernel_body_txt = "\n".join(kernel_lines)

    # Extract any referenced .rodata @object tables (e.g. _ZL13D_IQ2XXS_GRID)
    ref_syms = sorted(set(re.findall(r"\b(_ZL[A-Za-z0-9_]+)\b", kernel_body_txt)))
    rodata_blocks: list[str] = []
    for sym in ref_syms:
        sym_type_idx = None
        sym_end_idx = None
        for i, ln in enumerate(lines):
            if ln.strip().startswith(f".type\t{sym},@object") or ln.strip().startswith(f".type {sym},@object"):
                sym_type_idx = i
            elif sym_type_idx is not None and (
                ln.strip().startswith(f".size\t{sym},") or ln.strip().startswith(f".size {sym},")
            ):
                sym_end_idx = i + 1
                break
        if sym_type_idx is not None and sym_end_idx is not None:
            rodata_blocks.append("\n".join(lines[sym_type_idx:sym_end_idx]))

    # Extract matching YAML entry inside .amdgpu_metadata ... .end_amdgpu_metadata
    meta_start = full_asm_text.find("\t.amdgpu_metadata")
    if meta_start < 0:
        meta_start = full_asm_text.find(".amdgpu_metadata")
    meta_end = full_asm_text.find(".end_amdgpu_metadata", max(0, meta_start))
    if meta_start < 0 or meta_end < 0:
        raise RuntimeError("Missing `.amdgpu_metadata` section in assembly input.")

    meta_body = full_asm_text[meta_start:meta_end]
    k_idx = meta_body.find("amdhsa.kernels:")
    t_idx = meta_body.find("\namdhsa.target:")
    if k_idx < 0 or t_idx < 0:
        raise RuntimeError("Malformed `amdhsa.kernels` YAML inside `.amdgpu_metadata`.")

    entries_raw = meta_body[k_idx + len("amdhsa.kernels:") : t_idx]
    entries = re.split(r"\n  - (?=\.[a-z_]+:)", entries_raw)[1:]
    matched_entry = None
    for ent in entries:
        if re.search(rf"^\s*\.name:\s+{re.escape(kernel)}\s*$", ent, flags=re.MULTILINE):
            matched_entry = "  - " + ent.rstrip()
            break
    if matched_entry is None:
        raise RuntimeError(f"Kernel `{kernel}` metadata entry not found in `.amdgpu_metadata`.")

    out_parts = [
        f'\t.amdgcn_target "amdgcn-amd-amdhsa--{arch}"',
        "\t.amdhsa_code_object_version 6",
        "\t.text",
        kernel_body_txt,
    ]
    if rodata_blocks:
        out_parts.append('\t.section\t.rodata,"a",@progbits')
        out_parts.extend(rodata_blocks)
    out_parts.append(
        "\t.amdgpu_metadata\n---\namdhsa.kernels:\n"
        f"{matched_entry}\n"
        f"amdhsa.target:   amdgcn-amd-amdhsa--{arch}\n"
        "amdhsa.version:\n  - 1\n  - 2\n...\n\n\t.end_amdgpu_metadata\n"
    )
    return "\n".join(out_parts)


def cmd_extract(args: argparse.Namespace) -> int:
    rocm = resolve_rocm_root()
    env = build_rocm_env(rocm)
    clang = rocm / "llvm/bin/clang++"

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.asm is not None:
        full_asm = args.asm.read_text(encoding="utf-8")
    elif args.hip is not None:
        tmp_s = out_dir / "_full_tmp.s"
        inc_flags = ["-I", str(args.hip.resolve().parent)]
        for inc in args.include_dir:
            inc_flags.extend(["-I", str(inc)])
        cmd = [
            str(clang),
            "-x",
            "hip",
            "-D__HIP_PLATFORM_AMD__=1",
            str(args.hip),
            "--cuda-device-only",
            f"--offload-arch={args.arch}",
            *gcc_extra_flags(),
            "-O3",
            *inc_flags,
            "-S",
            "-o",
            str(tmp_s),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60, check=False)
        if res.returncode != 0:
            print(f"FAIL [clang++ -S]: {(res.stderr or res.stdout).strip()[:1500]}", file=sys.stderr)
            return 1
        full_asm = tmp_s.read_text(encoding="utf-8")
        tmp_s.unlink(missing_ok=True)
    else:
        print("FAIL: specify either --asm or --hip", file=sys.stderr)
        return 1

    single_s = extract_single_kernel_asm(full_asm, args.kernel, args.arch)
    k0_s = out_dir / f"{args.kernel}.k0.s"
    cand_s = out_dir / f"{args.kernel}.cand.s"
    k0_hsaco = out_dir / f"{args.kernel}.k0.hsaco"
    k0_s.write_text(single_s, encoding="utf-8")
    if not cand_s.exists() or args.overwrite_cand:
        cand_s.write_text(single_s, encoding="utf-8")

    meta = assemble_hsaco(k0_s, k0_hsaco, args.arch, args.max_lds)
    isa = summarize_asm_instructions(single_s.splitlines())
    report = {
        "stage": "S0_extract_and_roundtrip_ok",
        "kernel": args.kernel,
        "k0_s": str(k0_s),
        "cand_s": str(cand_s),
        "k0_hsaco": str(k0_hsaco),
        "metadata": meta,
        "isa_summary": isa,
    }
    (out_dir / f"{args.kernel}.k0.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    text = args.asm.read_text(encoding="utf-8")
    lines = text.splitlines()
    isa = summarize_asm_instructions(lines)
    blocks: list[dict[str, Any]] = []
    cur_label = "entry"
    cur_start = 1
    cur_lines: list[str] = []

    for idx, ln in enumerate(lines, start=1):
        s = ln.strip()
        if s.startswith(".amdhsa_kernel") or s.startswith(".amdgpu_metadata"):
            break
        if re.match(r"^[A-Za-z0-9_.$]+:", s):
            if cur_lines:
                bsum = summarize_asm_instructions(cur_lines)
                if bsum["total_instructions"] > 0:
                    blocks.append(
                        {
                            "label": cur_label,
                            "start_line": cur_start,
                            "end_line": idx - 1,
                            **bsum,
                        }
                    )
            cur_label = s.split(":")[0]
            cur_start = idx
            cur_lines = []
        else:
            cur_lines.append(ln)
    if cur_lines:
        bsum = summarize_asm_instructions(cur_lines)
        if bsum["total_instructions"] > 0:
            blocks.append({"label": cur_label, "start_line": cur_start, "end_line": len(lines), **bsum})

    blocks.sort(
        key=lambda b: (
            b["s_wait_loadcnt_zero"] * 8
            + b["ds_bpermute"] * 4
            + b["s_wait_dscnt"] * 3
            + b["global_load"] * 3
            + b["total_instructions"]
        ),
        reverse=True,
    )
    print(json.dumps({"isa_summary": isa, "top_hot_blocks": blocks[: args.top]}, indent=2))
    return 0


def cmd_rebuild(args: argparse.Namespace) -> int:
    raw_txt = args.cand_s.read_text(encoding="utf-8")
    updated_txt, reg_scan = update_asm_metadata(raw_txt, args.kernel)
    if not args.no_write_back:
        args.cand_s.write_text(updated_txt, encoding="utf-8")

    expected_ka = None
    if args.k0_json is not None and args.k0_json.is_file():
        k0_info = json.loads(args.k0_json.read_text(encoding="utf-8"))
        expected_ka = k0_info.get("metadata", {}).get("kernarg_size")

    with tempfile.NamedTemporaryFile("w", suffix=".s", delete=False, encoding="utf-8") as tf:
        tf.write(updated_txt)
        tmp_s = Path(tf.name)
    try:
        meta = assemble_hsaco(tmp_s, args.out_hsaco, args.arch, args.max_lds, expected_ka)
    finally:
        tmp_s.unlink(missing_ok=True)

    isa = summarize_asm_instructions(updated_txt.splitlines())
    print(
        json.dumps(
            {
                "stage": "G1_rebuild_and_static_abi_ok",
                "kernel": args.kernel,
                "out_hsaco": str(args.out_hsaco),
                "rescan": reg_scan,
                "metadata": meta,
                "isa_summary": isa,
            },
            indent=2,
        )
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    rocm = resolve_rocm_root()
    env = build_rocm_env(rocm)
    hipcc = rocm / "bin/hipcc"

    if not args.k0_hsaco.is_file() or not args.cand_hsaco.is_file() or not args.driver.is_file():
        print("FAIL: --k0-hsaco, --cand-hsaco, and --driver must exist", file=sys.stderr)
        return 1

    tmp_dir = Path(tempfile.mkdtemp(prefix="asmevo_gfx1201_eval_"))
    try:
        bin_path = tmp_dir / "paired_eval"
        cmd = [
            str(hipcc),
            *gcc_extra_flags(),
            f"--offload-arch={args.arch}",
            "-O3",
            "-Werror",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            str(args.driver),
            "-o",
            str(bin_path),
        ]
        comp = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=45, check=False)
        if comp.returncode != 0:
            print(f"FAIL [driver compile]:\n{(comp.stderr or comp.stdout).strip()[:1800]}", file=sys.stderr)
            return 1

        run = subprocess.run(
            [str(bin_path), str(args.k0_hsaco), str(args.cand_hsaco), args.kernel],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        out = (run.stdout + "\n" + run.stderr).strip()
        if run.returncode != 0:
            print(f"FAIL [G2_functional_equivalence_or_runtime rc={run.returncode}]:\n{out}", file=sys.stderr)
            return 1

        print(out)
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="AsmEvo-style RDNA4 gfx1201 AMDGCN assembly optimizer harness.")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract standalone single-kernel .s + K0.hsaco oracle")
    p_ext.add_argument("--asm", type=Path, default=None)
    p_ext.add_argument("--hip", type=Path, default=None)
    p_ext.add_argument("--kernel", type=str, required=True)
    p_ext.add_argument("--out-dir", type=Path, required=True)
    p_ext.add_argument("--arch", type=str, default="gfx1201")
    p_ext.add_argument("--include-dir", type=Path, action="append", default=[])
    p_ext.add_argument("--max-lds", type=int, default=16384)
    p_ext.add_argument("--overwrite-cand", action="store_true")
    p_ext.set_defaults(func=cmd_extract)

    p_prof = sub.add_parser("profile", help="Profile basic-block hot windows and wait/DPP/WMMA counts in .s")
    p_prof.add_argument("--asm", type=Path, required=True)
    p_prof.add_argument("--top", type=int, default=12)
    p_prof.set_defaults(func=cmd_profile)

    p_reb = sub.add_parser("rebuild", help="Rescan VGPR/SGPR usage, update metadata, and assemble .hsaco")
    p_reb.add_argument("--cand-s", type=Path, required=True)
    p_reb.add_argument("--out-hsaco", type=Path, required=True)
    p_reb.add_argument("--kernel", type=str, required=True)
    p_reb.add_argument("--k0-json", type=Path, default=None)
    p_reb.add_argument("--arch", type=str, default="gfx1201")
    p_reb.add_argument("--max-lds", type=int, default=16384)
    p_reb.add_argument("--no-write-back", action="store_true")
    p_reb.set_defaults(func=cmd_rebuild)

    p_ev = sub.add_parser("eval", help="Run paired K0 vs K' differential equivalence + interleaved timing")
    p_ev.add_argument("--k0-hsaco", type=Path, required=True)
    p_ev.add_argument("--cand-hsaco", type=Path, required=True)
    p_ev.add_argument("--kernel", type=str, required=True)
    p_ev.add_argument("--driver", type=Path, required=True)
    p_ev.add_argument("--arch", type=str, default="gfx1201")
    p_ev.set_defaults(func=cmd_eval)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
