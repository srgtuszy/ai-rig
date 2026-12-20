use std::env;
use std::path::PathBuf;
use std::process::Command;

fn resolve_rocm_root() -> PathBuf {
    if let Ok(p) = env::var("ROCM_PATH") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    let default_rocm = PathBuf::from("/opt/rocm");
    if default_rocm.exists() {
        return default_rocm;
    }
    if let Ok(entries) = std::fs::read_dir("/opt") {
        let mut versioned: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|s| s.starts_with("rocm-"))
            })
            .collect();
        versioned.sort();
        if let Some(latest) = versioned.pop() {
            return latest;
        }
    }
    default_rocm
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/gfx1201_ops.hip");
    println!("cargo:rerun-if-changed=kernels/gfx1201_vision.hiph");
    println!("cargo:rerun-if-changed=kernels/quant_tables.cuh");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=AIRIG_HIP_ARCH");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let hsaco_path = out_dir.join("gfx1201_ops.hsaco");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let kernel_src = manifest_dir.join("kernels/gfx1201_ops.hip");
    let include_dir = manifest_dir.join("kernels");

    let rocm_root = resolve_rocm_root();
    let rocm_hipcc = rocm_root.join("bin/hipcc");
    let hipcc = if rocm_hipcc.exists() {
        rocm_hipcc
    } else {
        PathBuf::from("hipcc")
    };
    let offload_arch = env::var("AIRIG_HIP_ARCH").unwrap_or_else(|_| "gfx1201".to_owned());

    let mut cmd = Command::new(&hipcc);
    let gcc13_dir = PathBuf::from("/usr/lib/gcc/x86_64-linux-gnu/13");
    if gcc13_dir.exists() {
        let existing_lib_path = env::var("LIBRARY_PATH").unwrap_or_default();
        let lib_path = if existing_lib_path.is_empty() {
            "/usr/lib/gcc/x86_64-linux-gnu/13:/usr/lib/x86_64-linux-gnu".to_owned()
        } else {
            format!("/usr/lib/gcc/x86_64-linux-gnu/13:/usr/lib/x86_64-linux-gnu:{existing_lib_path}")
        };
        cmd.env("LIBRARY_PATH", lib_path);
        cmd.arg("--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13");
    }

    let status = cmd
        .arg("--genco")
        .arg(format!("--offload-arch={offload_arch}"))
        .arg("-O3")
        .arg("-I")
        .arg(&include_dir)
        .arg(&kernel_src)
        .arg("-o")
        .arg(&hsaco_path)
        .status()
        .expect("Failed to spawn hipcc to build gfx1201_ops.hsaco");

    if !status.success() {
        panic!("hipcc --genco failed with exit status: {status}");
    }

    let rocm_lib = rocm_root.join("lib");
    if rocm_lib.exists() {
        println!("cargo:rustc-link-search=native={}", rocm_lib.display());
    }
    println!("cargo:rustc-link-lib=amdhip64");
    println!("cargo:rustc-env=AIRIG_HIP_HSACO={}", hsaco_path.display());
}
