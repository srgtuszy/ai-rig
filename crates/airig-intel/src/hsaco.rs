use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HsacoKernelMetrics {
    pub name: String,
    pub vgpr_count: u32,
    pub sgpr_count: u32,
    pub lds_bytes: u32,
    pub scratch_bytes: u32,
    pub vgpr_spills: u32,
    pub sgpr_spills: u32,
    pub wavefront_size: u32,
    pub max_flat_workgroup_size: u32,
    pub wgp_mode: u32,
    pub uses_dynamic_stack: bool,
    pub est_max_wg_per_cu_by_lds: u32,
    pub est_max_waves_per_simd_by_vgpr: u32,
    pub lds_gate_ok: bool,
    pub spill_gate_ok: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HsacoDisasmSummary {
    pub kernel: String,
    pub total_instructions: usize,
    pub wmma_count: usize,
    pub vopd_dual_issue_count: usize,
    pub lds_ops_count: usize,
    pub global_mem_ops_count: usize,
    pub waitcnt_count: usize,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LdsViolationDiff {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_lds: Option<u32>,
    pub candidate_lds: u32,
    pub limit: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpillViolationDiff {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_scratch: Option<u32>,
    pub candidate_scratch: u32,
    pub candidate_vgpr_spills: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChangedKernelDiff {
    pub name: String,
    pub vgpr_delta: i64,
    pub lds_delta: i64,
    pub scratch_delta: i64,
    pub candidate: HsacoKernelMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HsacoGateDiff {
    pub passed: bool,
    pub new_lds_violations: Vec<LdsViolationDiff>,
    pub new_spill_violations: Vec<SpillViolationDiff>,
    pub changed_kernels: Vec<ChangedKernelDiff>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HsacoInspectionReport {
    pub hsaco_path: String,
    pub total_kernels: usize,
    pub max_lds_limit_bytes: u32,
    pub lds_violations: Vec<HsacoKernelMetrics>,
    pub spill_violations: Vec<HsacoKernelMetrics>,
    pub kernels: Vec<HsacoKernelMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disasm: Option<HsacoDisasmSummary>,
}

#[derive(Debug, Clone)]
pub struct InspectHsacoOptions<'a> {
    pub repo_root: &'a Path,
    pub hsaco_path: Option<&'a Path>,
    pub compile_fresh: bool,
    pub filter: Option<&'a str>,
    pub disasm_kernel: Option<&'a str>,
    pub max_lds_bytes: Option<u32>,
    pub disasm_max_lines: Option<usize>,
}

impl<'a> InspectHsacoOptions<'a> {
    pub fn new(repo_root: &'a Path) -> Self {
        Self {
            repo_root,
            hsaco_path: None,
            compile_fresh: false,
            filter: None,
            disasm_kernel: None,
            max_lds_bytes: None,
            disasm_max_lines: None,
        }
    }
}

pub fn diff_hsaco_reports(
    baseline: &HsacoInspectionReport,
    candidate: &HsacoInspectionReport,
) -> HsacoGateDiff {
    let mut base_map: HashMap<&str, &HsacoKernelMetrics> = HashMap::new();
    for k in &baseline.kernels {
        base_map.insert(k.name.as_str(), k);
    }

    let mut new_lds_violations = Vec::new();
    let mut new_spill_violations = Vec::new();
    let mut changed_kernels = Vec::new();

    for ck in &candidate.kernels {
        let bk = base_map.get(ck.name.as_str()).copied();
        let changed = match bk {
            None => true,
            Some(b) => {
                b.vgpr_count != ck.vgpr_count
                    || b.sgpr_count != ck.sgpr_count
                    || b.lds_bytes != ck.lds_bytes
                    || b.scratch_bytes != ck.scratch_bytes
                    || b.vgpr_spills != ck.vgpr_spills
            }
        };

        if changed {
            changed_kernels.push(ChangedKernelDiff {
                name: ck.name.clone(),
                vgpr_delta: ck.vgpr_count as i64 - bk.map_or(0, |b| b.vgpr_count as i64),
                lds_delta: ck.lds_bytes as i64 - bk.map_or(0, |b| b.lds_bytes as i64),
                scratch_delta: ck.scratch_bytes as i64 - bk.map_or(0, |b| b.scratch_bytes as i64),
                candidate: ck.clone(),
            });
        }

        let must_hold_16k =
            ck.name.starts_with("moe_wmma_dn_") || bk.is_none_or(|b| b.lds_gate_ok);
        if !ck.lds_gate_ok
            && (must_hold_16k || bk.is_some_and(|b| ck.lds_bytes > b.lds_bytes))
        {
            new_lds_violations.push(LdsViolationDiff {
                name: ck.name.clone(),
                baseline_lds: bk.map(|b| b.lds_bytes),
                candidate_lds: ck.lds_bytes,
                limit: candidate.max_lds_limit_bytes,
            });
        }

        if !ck.spill_gate_ok
            && (bk.is_none_or(|b| {
                b.spill_gate_ok
                    || ck.scratch_bytes > b.scratch_bytes
                    || ck.vgpr_spills > b.vgpr_spills
            }))
        {
            new_spill_violations.push(SpillViolationDiff {
                name: ck.name.clone(),
                baseline_scratch: bk.map(|b| b.scratch_bytes),
                candidate_scratch: ck.scratch_bytes,
                candidate_vgpr_spills: ck.vgpr_spills,
            });
        }
    }

    HsacoGateDiff {
        passed: new_lds_violations.is_empty() && new_spill_violations.is_empty(),
        new_lds_violations,
        new_spill_violations,
        changed_kernels,
    }
}

pub fn resolve_rocm_root() -> PathBuf {
    if let Ok(p) = std::env::var("ROCM_PATH") {
        let pb = PathBuf::from(&p);
        if pb.exists() {
            return pb;
        }
    }
    let def = PathBuf::from("/opt/rocm");
    if def.exists() {
        return def;
    }
    PathBuf::from("/opt/rocm-7.2.4")
}

pub fn find_latest_hsaco(repo_or_target_root: &Path) -> Option<PathBuf> {
    let candidate_roots = [
        repo_or_target_root.join("target/release/build"),
        repo_or_target_root.join("release/build"),
        repo_or_target_root.join("target/debug/build"),
        repo_or_target_root.join("debug/build"),
    ];

    let mut best_path: Option<PathBuf> = None;
    let mut best_mtime = SystemTime::UNIX_EPOCH;

    for build_dir in &candidate_roots {
        let Ok(rd) = fs::read_dir(build_dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("airig-hip-") {
                continue;
            }
            let cand = entry.path().join("out/gfx1201_ops.hsaco");
            if let Ok(meta) = fs::metadata(&cand)
                && meta.is_file()
            {
                let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                if best_path.is_none() || mtime > best_mtime {
                    best_mtime = mtime;
                    best_path = Some(cand);
                }
            }
        }
    }
    best_path
}

pub fn compile_standalone_hsaco(repo_root: &Path, out_path: &Path) -> Result<PathBuf, String> {
    let rocm = resolve_rocm_root();
    let hipcc = rocm.join("bin/hipcc");
    let kernel_src = repo_root.join("crates/airig-hip/kernels/gfx1201_ops.hip");
    let include_dir = repo_root.join("crates/airig-hip/kernels");
    let arch = std::env::var("AIRIG_HIP_ARCH").unwrap_or_else(|_| "gfx1201".into());

    let mut cmd = Command::new(&hipcc);
    if Path::new("/usr/lib/gcc/x86_64-linux-gnu/13").exists() {
        let prev = std::env::var("LIBRARY_PATH").unwrap_or_default();
        let lib_path = if prev.is_empty() {
            "/usr/lib/gcc/x86_64-linux-gnu/13:/usr/lib/x86_64-linux-gnu".to_owned()
        } else {
            format!("/usr/lib/gcc/x86_64-linux-gnu/13:/usr/lib/x86_64-linux-gnu:{prev}")
        };
        cmd.env("LIBRARY_PATH", lib_path);
        cmd.arg("--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13");
    }
    cmd.arg("--genco")
        .arg(format!("--offload-arch={arch}"))
        .arg("-O3")
        .arg("-I")
        .arg(&include_dir)
        .arg(&kernel_src)
        .arg("-o")
        .arg(out_path);

    let out = cmd
        .output()
        .map_err(|e| format!("spawn hipcc failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "hipcc failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out_path.to_path_buf())
}

fn unbundle_to_temp_elf(hsaco_path: &Path, arch: &str) -> Result<(PathBuf, Option<PathBuf>), String> {
    let bytes = fs::read(hsaco_path)
        .map_err(|e| format!("read hsaco {}: {e}", hsaco_path.display()))?;
    if !bytes.starts_with(b"__CLANG_OFFLOAD_BUNDLE__") {
        return Ok((hsaco_path.to_path_buf(), None));
    }
    let rocm = resolve_rocm_root();
    let bundler = rocm.join("llvm/bin/clang-offload-bundler");
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let rnd: u32 = rand::random();
    let tmp_file = std::env::temp_dir().join(format!(
        "airig_hsaco_{}_{}_{:08x}.o",
        std::process::id(),
        ts,
        rnd
    ));
    let out = Command::new(&bundler)
        .arg("--unbundle")
        .arg("--type=o")
        .arg(format!("--targets=hipv4-amdgcn-amd-amdhsa--{arch}"))
        .arg(format!("--input={}", hsaco_path.display()))
        .arg(format!("--output={}", tmp_file.display()))
        .output()
        .map_err(|e| format!("spawn clang-offload-bundler failed: {e}"))?;
    if !out.status.success() {
        let _ = fs::remove_file(&tmp_file);
        return Err(format!(
            "clang-offload-bundler failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok((tmp_file.clone(), Some(tmp_file)))
}

pub fn parse_amdgpu_notes_yaml(notes_output: &str, max_lds_bytes: u32) -> Vec<HsacoKernelMetrics> {
    let mut kernels = Vec::new();
    let Some(start_idx) = notes_output.find("amdhsa.kernels:") else {
        return kernels;
    };
    let body = &notes_output[start_idx..];

    let mut blocks: Vec<&str> = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (idx, line) in body.match_indices('\n') {
        let _ = line;
        let after = &body[idx + 1..];
        if after.starts_with("  - .") {
            if let Some(s) = cur_start {
                blocks.push(&body[s..idx]);
            }
            cur_start = Some(idx + 1);
        }
    }
    if let Some(s) = cur_start {
        blocks.push(&body[s..]);
    }

    for block in blocks {
        let mut kv: HashMap<&str, &str> = HashMap::new();
        for ln in block.lines() {
            let trimmed = ln.trim().trim_start_matches("- ").trim();
            if let Some(rest) = trimmed.strip_prefix('.')
                && let Some((k, v)) = rest.split_once(':')
            {
                kv.insert(k.trim(), v.trim());
            }
        }
        let Some(&name) = kv.get("name") else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let get_u32 = |key: &str, fallback: u32| -> u32 {
            kv.get(key)
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(fallback)
        };
        let get_bool = |key: &str| -> bool {
            kv.get(key).is_some_and(|v| *v == "true")
        };

        let vgpr_count = get_u32("vgpr_count", 0);
        let sgpr_count = get_u32("sgpr_count", 0);
        let lds_bytes = get_u32("group_segment_fixed_size", 0);
        let scratch_bytes = get_u32("private_segment_fixed_size", 0);
        let vgpr_spills = get_u32("vgpr_spill_count", 0);
        let sgpr_spills = get_u32("sgpr_spill_count", 0);
        let wavefront_size = get_u32("wavefront_size", 32);
        let max_flat_workgroup_size = get_u32("max_flat_workgroup_size", 1024);
        let wgp_mode = get_u32("workgroup_processor_mode", 1);
        let uses_dynamic_stack = get_bool("uses_dynamic_stack");

        let cu_lds_bytes = 65_536u32;
        let est_max_wg_per_cu_by_lds = if lds_bytes == 0 {
            16
        } else {
            16.min(cu_lds_bytes / lds_bytes)
        };
        let vgpr_alloc = 8.max(vgpr_count.div_ceil(8) * 8);
        let est_max_waves_per_simd_by_vgpr = 16.min(1.max(256 / vgpr_alloc));

        kernels.push(HsacoKernelMetrics {
            name: name.to_owned(),
            vgpr_count,
            sgpr_count,
            lds_bytes,
            scratch_bytes,
            vgpr_spills,
            sgpr_spills,
            wavefront_size,
            max_flat_workgroup_size,
            wgp_mode,
            uses_dynamic_stack,
            est_max_wg_per_cu_by_lds,
            est_max_waves_per_simd_by_vgpr,
            lds_gate_ok: lds_bytes <= max_lds_bytes,
            spill_gate_ok: scratch_bytes == 0
                && vgpr_spills == 0
                && sgpr_spills == 0
                && !uses_dynamic_stack,
        });
    }
    kernels
}

fn disassemble_kernel(
    elf_path: &Path,
    kernel_name: &str,
    max_lines: usize,
) -> Result<HsacoDisasmSummary, String> {
    let rocm = resolve_rocm_root();
    let objdump = rocm.join("llvm/bin/llvm-objdump");
    let out = Command::new(&objdump)
        .arg("-d")
        .arg("--mcpu=gfx1201")
        .arg(format!("--disassemble-symbols={kernel_name}"))
        .arg(elf_path)
        .output()
        .map_err(|e| format!("spawn llvm-objdump failed: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "llvm-objdump failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }

    let raw = String::from_utf8_lossy(&out.stdout);
    let re_wmma = Regex::new(r"(?i)\bv_wmma_").unwrap();
    let re_dual = Regex::new(r"(?i)\bv_dual_").unwrap();
    let re_lds = Regex::new(r"(?i)\bds_(load|store|read|write|bpermute|swizzle)").unwrap();
    let re_gmem = Regex::new(r"(?i)\b(global|buffer|flat)_(load|store|atomic)").unwrap();
    let re_wait = Regex::new(r"(?i)\bs_wait").unwrap();

    let mut inst_lines = Vec::new();
    let mut wmma_count = 0usize;
    let mut vopd_dual_issue_count = 0usize;
    let mut lds_ops_count = 0usize;
    let mut global_mem_ops_count = 0usize;
    let mut waitcnt_count = 0usize;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.ends_with(':')
            || trimmed.starts_with("file format")
            || trimmed.starts_with("Disassembly")
        {
            continue;
        }
        if re_wmma.is_match(trimmed) {
            wmma_count += 1;
        }
        if re_dual.is_match(trimmed) {
            vopd_dual_issue_count += 1;
        }
        if re_lds.is_match(trimmed) {
            lds_ops_count += 1;
        }
        if re_gmem.is_match(trimmed) {
            global_mem_ops_count += 1;
        }
        if re_wait.is_match(trimmed) {
            waitcnt_count += 1;
        }
        inst_lines.push(trimmed.to_owned());
    }

    let snippet = inst_lines
        .iter()
        .take(max_lines)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");

    Ok(HsacoDisasmSummary {
        kernel: kernel_name.to_owned(),
        total_instructions: inst_lines.len(),
        wmma_count,
        vopd_dual_issue_count,
        lds_ops_count,
        global_mem_ops_count,
        waitcnt_count,
        snippet,
    })
}

pub fn inspect_hsaco(opts: InspectHsacoOptions<'_>) -> Result<HsacoInspectionReport, String> {
    let rocm = resolve_rocm_root();
    let readelf = rocm.join("llvm/bin/llvm-readelf");
    let max_lds_bytes = opts.max_lds_bytes.unwrap_or(16_384);
    let arch = std::env::var("AIRIG_HIP_ARCH").unwrap_or_else(|_| "gfx1201".into());

    let mut temp_compiled: Option<PathBuf> = None;
    let target_hsaco = if opts.compile_fresh {
        let tmp = std::env::temp_dir().join(format!(
            "airig_fresh_{}_{}.hsaco",
            std::process::id(),
            rand::random::<u32>()
        ));
        let compiled = compile_standalone_hsaco(opts.repo_root, &tmp)?;
        temp_compiled = Some(tmp);
        compiled
    } else if let Some(p) = opts.hsaco_path {
        p.to_path_buf()
    } else if let Some(found) = find_latest_hsaco(opts.repo_root) {
        found
    } else {
        let tmp = std::env::temp_dir().join(format!(
            "airig_fresh_{}_{}.hsaco",
            std::process::id(),
            rand::random::<u32>()
        ));
        let compiled = compile_standalone_hsaco(opts.repo_root, &tmp)?;
        temp_compiled = Some(tmp);
        compiled
    };

    let res = (|| -> Result<HsacoInspectionReport, String> {
        let (elf_path, cleanup_elf) = unbundle_to_temp_elf(&target_hsaco, &arch)?;
        let inner = (|| -> Result<HsacoInspectionReport, String> {
            let out = Command::new(&readelf)
                .arg("--notes")
                .arg(&elf_path)
                .output()
                .map_err(|e| format!("spawn llvm-readelf failed: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "llvm-readelf failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            let notes_raw = String::from_utf8_lossy(&out.stdout);
            let all_kernels = parse_amdgpu_notes_yaml(&notes_raw, max_lds_bytes);
            let lds_violations: Vec<HsacoKernelMetrics> = all_kernels
                .iter()
                .filter(|k| !k.lds_gate_ok)
                .cloned()
                .collect();
            let spill_violations: Vec<HsacoKernelMetrics> = all_kernels
                .iter()
                .filter(|k| !k.spill_gate_ok)
                .cloned()
                .collect();

            let needle = opts
                .filter
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_ascii_lowercase);
            let filtered: Vec<HsacoKernelMetrics> = match needle {
                Some(ref n) => all_kernels
                    .iter()
                    .filter(|k| k.name.to_ascii_lowercase().contains(n))
                    .cloned()
                    .collect(),
                None => all_kernels.clone(),
            };

            let disasm = match opts.disasm_kernel.map(str::trim).filter(|s| !s.is_empty()) {
                Some(sym) => Some(disassemble_kernel(
                    &elf_path,
                    sym,
                    opts.disasm_max_lines.unwrap_or(140),
                )?),
                None => None,
            };

            Ok(HsacoInspectionReport {
                hsaco_path: if opts.compile_fresh {
                    "<freshly-compiled-gfx1201_ops.hip>".into()
                } else {
                    target_hsaco.display().to_string()
                },
                total_kernels: all_kernels.len(),
                max_lds_limit_bytes: max_lds_bytes,
                lds_violations,
                spill_violations,
                kernels: filtered,
                disasm,
            })
        })();
        if let Some(tmp_elf) = cleanup_elf {
            let _ = fs::remove_file(tmp_elf);
        }
        inner
    })();

    if let Some(tmp_hsaco) = temp_compiled {
        let _ = fs::remove_file(tmp_hsaco);
    }
    res
}
