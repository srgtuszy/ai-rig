#!/usr/bin/env python3
"""Deterministic RDNA4 (`gfx1201`) HIP Kernel Compiler, HSACO Silicon Gate, and R9700 Benchmark Verifier.

Enforces empirical RDNA4 `gfx1201` invariants (`knowledge/rdna4_gfx1201_playbook.md`):
  1. Pure standalone `<hip/hip_runtime.h>` C++ (no PyTorch/ATen wrappers, no CDNA `mfma`, no `SWDEV-532959` `cvt_pk_f32_fp8`).
  2. Zero-warning compilation via `hipcc --genco --offload-arch=gfx1201 -O3 -Werror`.
  3. AMDGPU ELF metadata check (`clang-offload-bundler` + `llvm-readelf --notes`):
     - `.wavefront_size == 32`
     - `.private_segment_fixed_size == 0`, `.vgpr_spill_count == 0`, `.sgpr_spill_count == 0`
     - `.group_segment_fixed_size <= max_lds` (default `16,384` B for >=4 WG/WGP occupancy)
  4. Optional live R9700 numerical + `hipEventElapsedTime` speedup gate (`--harness harness.cpp`).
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


def build_hip_env(rocm: Path) -> dict[str, str]:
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


def check_source_guardrails(src_text: str) -> list[str]:
    errors: list[str] = []
    if "__builtin_amdgcn_cvt_pk_f32_fp8" in src_text:
        errors.append(
            "Banned intrinsic `__builtin_amdgcn_cvt_pk_f32_fp8` (ROCm LLVM bug SWDEV-532959 on gfx1201); "
            "use single-element `__builtin_amdgcn_cvt_f32_fp8(packed_u32, byte_sel)`."
        )
    if "__builtin_amdgcn_mfma_" in src_text:
        errors.append(
            "Banned CDNA/MI300 intrinsic `__builtin_amdgcn_mfma_*`; RDNA4 gfx1201 uses Wave32 WMMA v2 "
            "(`__builtin_amdgcn_wmma_*_w32_gfx12`)."
        )
    if re.search(r"#\s*include\s*<(?:torch|ATen)/", src_text):
        errors.append("Do not include PyTorch/ATen headers; write standalone `<hip/hip_runtime.h>` kernels.")
    if re.search(r"__shfl_(?:down|xor|up)(?:_sync)?\s*\(\s*[^,()]+\s*,\s*32\s*(?:,|\))", src_text):
        errors.append("Detected Wave64 shuffle offset `32`; RDNA4 gfx1201 runs in Wave32 (`warpSize == 32`, max offset 16).")
    return errors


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
                "wavefront_size": _num("wavefront_size", 32),
            }
        )
    return kernels


def query_free_vram_mb() -> int | None:
    try:
        res = subprocess.run(
            ["amd-smi", "metric", "-g", "0", "-m"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        m = re.search(r"FREE_VRAM:\s*(\d+)\s*MB", res.stdout)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify standalone RDNA4 gfx1201 HIP kernel compilation, HSACO metadata, and speedup.")
    ap.add_argument("--kernel", type=Path, default=Path("kernel.hip"))
    ap.add_argument("--harness", type=Path, default=None)
    ap.add_argument("--arch", type=str, default="gfx1201")
    ap.add_argument("--max-lds", type=int, default=16384)
    ap.add_argument("--max-vgprs", type=int, default=0, help="Optional max VGPR cap (0 = no cap)")
    ap.add_argument("--require-symbol", type=str, action="append", default=[])
    ap.add_argument("--require-isa", type=str, action="append", default=[], help="Regex required in llvm-objdump disassembly")
    ap.add_argument("--max-rel-l2", type=float, default=1e-4)
    ap.add_argument("--min-speedup", type=float, default=1.0)
    ap.add_argument("--skip-gpu", action="store_true")
    args = ap.parse_args()

    if not args.kernel.is_file():
        print(f"FAIL: kernel file not found: {args.kernel}", file=sys.stderr)
        return 1

    src_text = args.kernel.read_text(encoding="utf-8")
    src_errs = check_source_guardrails(src_text)
    if src_errs:
        for e in src_errs:
            print(f"FAIL [source-guardrail]: {e}", file=sys.stderr)
        return 1

    rocm = resolve_rocm_root()
    env = build_hip_env(rocm)
    hipcc = rocm / "bin/hipcc"
    bundler = rocm / "llvm/bin/clang-offload-bundler"
    readelf = rocm / "llvm/bin/llvm-readelf"
    objdump = rocm / "llvm/bin/llvm-objdump"

    tmp_dir = Path(tempfile.mkdtemp(prefix="airig_hip_verify_"))
    try:
        hsaco_path = tmp_dir / "cand.hsaco"
        comp_cmd = [
            str(hipcc),
            *gcc_extra_flags(),
            "--genco",
            f"--offload-arch={args.arch}",
            "-O3",
            "-Werror",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-Wno-gcc-compat",
            str(args.kernel),
            "-o",
            str(hsaco_path),
        ]
        comp = subprocess.run(comp_cmd, env=env, capture_output=True, text=True, timeout=45, check=False)
        if comp.returncode != 0:
            print(f"FAIL [hipcc --genco]:\n{(comp.stderr or comp.stdout).strip()[:1500]}", file=sys.stderr)
            return 1

        raw_hdr = hsaco_path.read_bytes()[:24]
        elf_path = tmp_dir / "cand_device.o"
        if raw_hdr.startswith(b"__CLANG_OFFLOAD_BUNDLE__"):
            ub = subprocess.run(
                [
                    str(bundler),
                    "--unbundle",
                    "--type=o",
                    f"--targets=hipv4-amdgcn-amd-amdhsa--{args.arch}",
                    f"--input={hsaco_path}",
                    f"--output={elf_path}",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if ub.returncode != 0:
                print(f"FAIL [clang-offload-bundler]: {ub.stderr.strip()[:600]}", file=sys.stderr)
                return 1
        else:
            elf_path = hsaco_path

        notes_res = subprocess.run(
            [str(readelf), "--notes", str(elf_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        kernels = parse_amdgpu_notes(notes_res.stdout)
        if not kernels:
            print("FAIL [hsaco-notes]: 0 `__global__` device kernels exported in HSACO.", file=sys.stderr)
            return 1

        for req_sym in args.require_symbol:
            if not any(req_sym in k["name"] for k in kernels):
                found = [k["name"] for k in kernels]
                print(f"FAIL [missing-symbol]: required `{req_sym}` not found in exported kernels {found}", file=sys.stderr)
                return 1

        for k in kernels:
            if k["wavefront_size"] != 32:
                print(f"FAIL [wavefront]: {k['name']} compiled as Wave{k['wavefront_size']} (expected Wave32 on {args.arch})", file=sys.stderr)
                return 1
            if k["scratch_bytes"] > 0 or k["vgpr_spills"] > 0 or k["sgpr_spills"] > 0:
                print(
                    f"FAIL [register-spill]: {k['name']} has scratch={k['scratch_bytes']}B "
                    f"vgpr_spills={k['vgpr_spills']} sgpr_spills={k['sgpr_spills']} (must be 0)",
                    file=sys.stderr,
                )
                return 1
            if k["lds_bytes"] > args.max_lds:
                print(
                    f"FAIL [lds-occupancy]: {k['name']} uses {k['lds_bytes']}B static LDS > {args.max_lds}B gate",
                    file=sys.stderr,
                )
                return 1
            if args.max_vgprs > 0 and k["vgpr_count"] > args.max_vgprs:
                print(
                    f"FAIL [vgpr-budget]: {k['name']} uses {k['vgpr_count']} VGPRs > {args.max_vgprs} budget",
                    file=sys.stderr,
                )
                return 1

        if args.require_isa:
            dis = subprocess.run(
                [str(objdump), f"--mcpu={args.arch}", "-d", str(elf_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            for pat in args.require_isa:
                if not re.search(pat, dis.stdout):
                    print(f"FAIL [isa-check]: expected instruction matching `{pat}` not found in {args.arch} disassembly", file=sys.stderr)
                    return 1

        report: dict[str, Any] = {"arch": args.arch, "kernels": kernels}

        if args.harness is not None and not args.skip_gpu:
            if not args.harness.is_file():
                print(f"FAIL: harness file not found: {args.harness}", file=sys.stderr)
                return 1
            free_mb = query_free_vram_mb()
            if free_mb is not None and free_mb < 64:
                print(f"FAIL [vram-busy]: only {free_mb} MiB free VRAM (< 64 MiB required for micro-benchmark)", file=sys.stderr)
                return 1

            bin_path = tmp_dir / "bench_runner"
            link_cmd = [
                str(hipcc),
                *gcc_extra_flags(),
                f"--offload-arch={args.arch}",
                "-O3",
                "-Werror",
                "-Wno-unused-parameter",
                "-Wno-gcc-compat",
                "-I",
                str(args.kernel.resolve().parent),
                str(args.harness),
                "-o",
                str(bin_path),
            ]
            lk = subprocess.run(link_cmd, env=env, capture_output=True, text=True, timeout=45, check=False)
            if lk.returncode != 0:
                print(f"FAIL [hipcc harness build]:\n{(lk.stderr or lk.stdout).strip()[:1500]}", file=sys.stderr)
                return 1

            run_res = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True, timeout=20, check=False)
            out_txt = (run_res.stdout + "\n" + run_res.stderr).strip()
            if run_res.returncode != 0:
                print(f"FAIL [gpu-harness rc={run_res.returncode}]: {out_txt[:1000]}", file=sys.stderr)
                return 1

            m_rel = re.search(r"REL_L2=([0-9.eE+-]+|nan|inf)", out_txt, flags=re.IGNORECASE)
            m_spd = re.search(r"SPEEDUP=([0-9.eE+-]+)", out_txt)
            if not m_rel or not m_spd:
                print(f"FAIL [harness-parse]: missing REL_L2/SPEEDUP in output: {out_txt[:500]}", file=sys.stderr)
                return 1

            rel_l2 = float(m_rel.group(1))
            speedup = float(m_spd.group(1))
            report["rel_l2"] = rel_l2
            report["speedup_x"] = speedup

            if not (rel_l2 <= args.max_rel_l2):
                print(f"FAIL [numerical-parity]: rel_l2={rel_l2:.3e} exceeds max_rel_l2={args.max_rel_l2:.3e}", file=sys.stderr)
                return 1
            if speedup < args.min_speedup:
                print(
                    f"FAIL [speedup-gate]: speedup={speedup:.2f}x < required {args.min_speedup:.2f}x ({out_txt})",
                    file=sys.stderr,
                )
                return 1

        print("PASS:", json.dumps(report))
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
