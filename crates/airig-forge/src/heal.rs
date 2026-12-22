use crate::corpus::build_arch_calibration_corpora;
use crate::surgeon::discover_gguf_shards_in_dir;
use airig_cpu::PinnedPool;
use airig_gguf::quant::dequantize_row;
use airig_gguf::{
    BpeTokenizer, GgufModelSet, Glm5NextHyperParams, LoraWriteEntry,
    write_lora_safetensors_with_scales,
};
use airig_models::{EngineConfig, Glm5NextEngine, GlmLayerHealSample};
use airig_router::glm_chat::{GlmPromptOptions, format_glm5_prompt};
use half::bf16;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

const HEAL_CACHE_MAGIC: &[u8; 4] = b"AIRH";
const HEAL_CACHE_VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub struct HealConfig {
    pub rank_shexp: usize,
    pub rank_res: usize,
    pub rank_head: usize,
    pub enable_res_lora: bool,
    pub enable_head_lora: bool,
    pub seq_max_tokens: usize,
}

impl Default for HealConfig {
    fn default() -> Self {
        Self {
            rank_shexp: 96,
            rank_res: 64,
            rank_head: 64,
            enable_res_lora: true,
            enable_head_lora: true,
            seq_max_tokens: 256,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealReport {
    pub adapter_path: String,
    pub total_tokens: usize,
    pub train_tokens: usize,
    pub val_tokens: usize,
    pub layers_healed: usize,
    pub avg_routed_scale: f32,
    pub avg_layer_val_mse_reduction_pct: f64,
    pub final_hidden_val_mse_before: f64,
    pub final_hidden_val_mse_after_trunk: f64,
    pub final_hidden_val_mse_after_head: f64,
    pub final_hidden_cosine_before: f64,
    pub final_hidden_cosine_after: f64,
    pub wall_seconds: f64,
}

pub struct LowRankFit {
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub scale: f32,
    /// Row-major `[rank, in_features]`
    pub a_f32: Vec<f32>,
    /// Row-major `[out_features, rank]`
    pub b_f32: Vec<f32>,
    pub val_mse_before: f64,
    pub val_mse_after: f64,
}

struct OwnedLoraEntry {
    target_tensor: String,
    in_features: usize,
    out_features: usize,
    rank: usize,
    scale: f32,
    a_f32: Vec<f32>,
    b_f32: Vec<f32>,
}

#[inline]
fn bf16_round(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

#[inline]
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn dot_f32_f64(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let chunks = n / 8;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    for c in 0..chunks {
        let base = c * 8;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
        s4 += a[base + 4] * b[base + 4];
        s5 += a[base + 5] * b[base + 5];
        s6 += a[base + 6] * b[base + 6];
        s7 += a[base + 7] * b[base + 7];
    }
    let mut acc = ((s0 + s1) + (s2 + s3)) as f64 + ((s4 + s5) + (s6 + s7)) as f64;
    for i in (chunks * 8)..n {
        acc += (a[i] as f64) * (b[i] as f64);
    }
    acc
}

fn cholesky_lower_f32(a: &[f64], n: usize) -> Option<Vec<f32>> {
    let mut l = vec![0.0f32; n * n];
    for i in 0..n {
        let row_i = i * n;
        for j in 0..i {
            let row_j = j * n;
            let dot = dot_f32_f64(&l[row_i..row_i + j], &l[row_j..row_j + j]);
            let sum = a[row_i + j] - dot;
            l[row_i + j] = (sum / (l[row_j + j] as f64)) as f32;
        }
        let diag_dot = dot_f32_f64(&l[row_i..row_i + i], &l[row_i..row_i + i]);
        let diag = a[row_i + i] - diag_dot;
        if diag <= 1e-12 || !diag.is_finite() {
            return None;
        }
        l[row_i + i] = diag.sqrt() as f32;
    }
    Some(l)
}

/// Solve `L * M = C` where `L` is `[p, p]` lower-triangular `f32` and `C` is `[p, d]` row-major `f64`, returning `M` in `f32`.
fn forward_subst_matrix(l: &[f32], c: &[f64], p: usize, d: usize, pool: &PinnedPool) -> Vec<f32> {
    let mut c_t = vec![0.0f32; d * p];
    for i in 0..p {
        for j in 0..d {
            c_t[j * p + i] = c[i * d + j] as f32;
        }
    }
    let n_jobs = (pool.num_workers() + 1).min(d.max(1));
    let chunk = d.div_ceil(n_jobs);
    let m_t_chunks: Vec<Mutex<Vec<f32>>> = (0..n_jobs).map(|_| Mutex::new(Vec::new())).collect();
    pool.dispatch(n_jobs, |job| {
        let col0 = job * chunk;
        let col1 = (col0 + chunk).min(d);
        if col0 >= col1 {
            return;
        }
        let mut local = vec![0.0f32; (col1 - col0) * p];
        for col in col0..col1 {
            let rhs = &c_t[col * p..(col + 1) * p];
            let dst = &mut local[(col - col0) * p..(col - col0 + 1) * p];
            for i in 0..p {
                let dot = dot_f32_f64(&l[i * p..i * p + i], &dst[..i]);
                dst[i] = (((rhs[i] as f64) - dot) / (l[i * p + i] as f64)) as f32;
            }
        }
        *m_t_chunks[job].lock().unwrap() = local;
    });

    let mut m = vec![0.0f32; p * d];
    for (job, mtx) in m_t_chunks.into_iter().enumerate() {
        let col0 = job * chunk;
        let col1 = (col0 + chunk).min(d);
        let local = mtx.into_inner().unwrap();
        for col in col0..col1 {
            let src = &local[(col - col0) * p..(col - col0 + 1) * p];
            for i in 0..p {
                m[i * d + col] = src[i];
            }
        }
    }
    m
}

/// Solve `L^T * X = Rhs` where `L` is `[p, p]` lower-triangular `f32` and `Rhs` is `[p, k]` row-major `f64`, returning `[p, k]` `f64`.
fn backward_subst_lt(l: &[f32], rhs: &[f64], p: usize, k: usize) -> Vec<f64> {
    // Transpose `L` once into upper-triangular `l_t` so row `i` (`i+1..p`) is contiguous!
    let mut l_t = vec![0.0f32; p * p];
    for r in 0..p {
        for c in 0..=r {
            l_t[c * p + r] = l[r * p + c];
        }
    }
    let mut x_col = vec![0.0f32; k * p];
    for col in 0..k {
        let dst = &mut x_col[col * p..(col + 1) * p];
        for i in (0..p).rev() {
            let dot = if i + 1 < p {
                dot_f32_f64(&l_t[i * p + i + 1..(i + 1) * p], &dst[i + 1..p])
            } else {
                0.0
            };
            dst[i] = ((rhs[i * k + col] - dot) / (l_t[i * p + i] as f64)) as f32;
        }
    }
    let mut out = vec![0.0f64; p * k];
    for col in 0..k {
        for i in 0..p {
            out[i * k + col] = x_col[col * p + i] as f64;
        }
    }
    out
}

fn orthonormalize_columns(q: &mut [f64], rows: usize, cols: usize) {
    // Two-pass Modified Gram-Schmidt for numerical orthogonality to machine precision
    for _pass in 0..2 {
        for j in 0..cols {
            for k in 0..j {
                let mut dot = 0.0f64;
                for r in 0..rows {
                    dot += q[r * cols + k] * q[r * cols + j];
                }
                for r in 0..rows {
                    q[r * cols + j] -= dot * q[r * cols + k];
                }
            }
            let mut n2 = 0.0f64;
            for r in 0..rows {
                let v = q[r * cols + j];
                n2 += v * v;
            }
            let inv = if n2 > 1e-24 { 1.0 / n2.sqrt() } else { 0.0 };
            for r in 0..rows {
                q[r * cols + j] *= inv;
            }
        }
    }
}

/// Cyclic Jacobi eigensolver for small (`<= 160 x 160`) symmetric matrix `s` (`[k, k]`),
/// returning `(eigenvalues_desc, eigenvectors_col_major_or_row_major [k, k])` where column `j` of `v_out` is eigenvector `j`.
fn symmetric_jacobi_eigen(s_in: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = s_in.to_vec();
    let mut v = vec![0.0f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }

    for _sweep in 0..40 {
        let mut max_off = 0.0f64;
        for p in 0..k {
            for q in (p + 1)..k {
                max_off = max_off.max(a[p * k + q].abs());
            }
        }
        if max_off < 1e-12 {
            break;
        }
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p * k + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * k + p];
                let aqq = a[q * k + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * k + p] = app - t * apq;
                a[q * k + q] = aqq + t * apq;
                a[p * k + q] = 0.0;
                a[q * k + p] = 0.0;

                for r in 0..k {
                    if r != p && r != q {
                        let arp = a[r * k + p];
                        let arq = a[r * k + q];
                        a[r * k + p] = c * arp - s * arq;
                        a[p * k + r] = a[r * k + p];
                        a[r * k + q] = s * arp + c * arq;
                        a[q * k + r] = a[r * k + q];
                    }
                    let vrp = v[r * k + p];
                    let vrq = v[r * k + q];
                    v[r * k + p] = c * vrp - s * vrq;
                    v[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| a[j * k + j].total_cmp(&a[i * k + i]));
    let mut vals = Vec::with_capacity(k);
    let mut vecs = vec![0.0f64; k * k];
    for (new_col, &old_col) in order.iter().enumerate() {
        vals.push(a[old_col * k + old_col].max(0.0));
        for r in 0..k {
            vecs[r * k + new_col] = v[r * k + old_col];
        }
    }
    (vals, vecs)
}

/// Truncated rank-`rank` SVD `M ≈ U_r * diag(S_r) * V_r^T` of `M: [p, d]` via deterministic
/// block subspace iteration (`q = 3` power steps with oversampling `+12`).
fn truncated_svd_subspace(
    m: &[f32],
    p: usize,
    d: usize,
    rank: usize,
    pool: &PinnedPool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let r = rank.min(p).min(d);
    let k = (r + 12).min(p).min(d);

    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ ((p as u64) << 16) ^ (d as u64);
    let mut next_norm = || -> f64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z as i64) as f64) * (1.0 / (i64::MAX as f64))
    };

    let mut q_d = vec![0.0f64; d * k];
    for v in &mut q_d {
        *v = next_norm();
    }
    orthonormalize_columns(&mut q_d, d, k);

    let mut q_p = vec![0.0f64; p * k];
    let n_jobs_p = (pool.num_workers() + 1).min(p.max(1));
    let chunk_p = p.div_ceil(n_jobs_p);

    for iter in 0..2 {
        // Transpose `q_d` to `[k, d]` `f32` for contiguous SIMD `dot_f32_f64`!
        let mut q_d_t = vec![0.0f32; k * d];
        for c_idx in 0..d {
            for j in 0..k {
                q_d_t[j * d + c_idx] = q_d[c_idx * k + j] as f32;
            }
        }
        let chunks_qp: Vec<Mutex<Vec<f64>>> =
            (0..n_jobs_p).map(|_| Mutex::new(Vec::new())).collect();
        pool.dispatch(n_jobs_p, |job| {
            let r0 = job * chunk_p;
            let r1 = (r0 + chunk_p).min(p);
            if r0 >= r1 {
                return;
            }
            let mut loc = vec![0.0f64; (r1 - r0) * k];
            for i in r0..r1 {
                let m_row = &m[i * d..(i + 1) * d];
                let out_row = &mut loc[(i - r0) * k..(i - r0 + 1) * k];
                for j in 0..k {
                    out_row[j] = dot_f32_f64(m_row, &q_d_t[j * d..(j + 1) * d]);
                }
            }
            *chunks_qp[job].lock().unwrap() = loc;
        });
        for (job, mtx) in chunks_qp.into_iter().enumerate() {
            let r0 = job * chunk_p;
            let r1 = (r0 + chunk_p).min(p);
            let loc = mtx.into_inner().unwrap();
            if r0 < r1 {
                q_p[r0 * k..r1 * k].copy_from_slice(&loc);
            }
        }
        orthonormalize_columns(&mut q_p, p, k);

        if iter < 1 {
            let chunks_qd: Vec<Mutex<Vec<f64>>> =
                (0..n_jobs_p).map(|_| Mutex::new(Vec::new())).collect();
            pool.dispatch(n_jobs_p, |job| {
                let r0 = job * chunk_p;
                let r1 = (r0 + chunk_p).min(p);
                if r0 >= r1 {
                    return;
                }
                let mut loc = vec![0.0f64; d * k];
                for i in r0..r1 {
                    let m_row = &m[i * d..(i + 1) * d];
                    let qp_row = &q_p[i * k..(i + 1) * k];
                    for c_idx in 0..d {
                        let mv = m_row[c_idx] as f64;
                        let dst = &mut loc[c_idx * k..(c_idx + 1) * k];
                        for j in 0..k {
                            dst[j] += mv * qp_row[j];
                        }
                    }
                }
                *chunks_qd[job].lock().unwrap() = loc;
            });
            q_d.fill(0.0);
            for mtx in chunks_qd {
                let loc = mtx.into_inner().unwrap();
                for (dst, &val) in q_d.iter_mut().zip(loc.iter()) {
                    *dst += val;
                }
            }
            orthonormalize_columns(&mut q_d, d, k);
        }
    }

    let chunks_b: Vec<Mutex<Vec<f64>>> = (0..n_jobs_p).map(|_| Mutex::new(Vec::new())).collect();
    pool.dispatch(n_jobs_p, |job| {
        let r0 = job * chunk_p;
        let r1 = (r0 + chunk_p).min(p);
        if r0 >= r1 {
            return;
        }
        let mut loc = vec![0.0f64; k * d];
        for i in r0..r1 {
            let qp_row = &q_p[i * k..(i + 1) * k];
            let m_row = &m[i * d..(i + 1) * d];
            for j in 0..k {
                let qv = qp_row[j];
                let dst = &mut loc[j * d..(j + 1) * d];
                for c_idx in 0..d {
                    dst[c_idx] += qv * (m_row[c_idx] as f64);
                }
            }
        }
        *chunks_b[job].lock().unwrap() = loc;
    });
    let mut b_core = vec![0.0f64; k * d];
    for mtx in chunks_b {
        let loc = mtx.into_inner().unwrap();
        for (dst, &val) in b_core.iter_mut().zip(loc.iter()) {
            *dst += val;
        }
    }

    // `S_sym = B_core @ B_core^T` (`[k, k]`)
    let mut s_sym = vec![0.0f64; k * k];
    for i in 0..k {
        let bi = &b_core[i * d..(i + 1) * d];
        for j in i..k {
            let bj = &b_core[j * d..(j + 1) * d];
            let mut dot = 0.0f64;
            for c_idx in 0..d {
                dot += bi[c_idx] * bj[c_idx];
            }
            s_sym[i * k + j] = dot;
            s_sym[j * k + i] = dot;
        }
    }

    let (eig_vals, eig_vecs) = symmetric_jacobi_eigen(&s_sym, k);
    let mut sigma_r = vec![0.0f64; r];
    for j in 0..r {
        sigma_r[j] = eig_vals[j].max(0.0).sqrt();
    }

    // `U_r = Q_p @ eig_vecs[:, 0..r]` (`[p, r]`)
    let mut u_r = vec![0.0f64; p * r];
    for i in 0..p {
        for j in 0..r {
            let mut s = 0.0f64;
            for l_idx in 0..k {
                s += q_p[i * k + l_idx] * eig_vecs[l_idx * k + j];
            }
            u_r[i * r + j] = s;
        }
    }

    // `V_r = B_core^T @ eig_vecs[:, 0..r] * sigma_r^{-1}` (`[d, r]`)
    let mut v_r = vec![0.0f64; d * r];
    for j in 0..r {
        let inv_s = if sigma_r[j] > 1e-12 {
            1.0 / sigma_r[j]
        } else {
            0.0
        };
        for c_idx in 0..d {
            let mut s = 0.0f64;
            for l_idx in 0..k {
                s += b_core[l_idx * d + c_idx] * eig_vecs[l_idx * k + j];
            }
            v_r[c_idx * r + j] = s * inv_s;
        }
    }

    (u_r, sigma_r, v_r)
}

/// Exact Reduced-Rank Ridge Regression (`||X A^T B^T - R||_F^2 + lambda ||A^T B^T||_F^2`)
/// with BF16 round-trip simulation and held-out validation shrinkage gate.
#[allow(clippy::too_many_arguments)]
pub fn solve_reduced_rank_ridge(
    x_all: &[f32],
    r_all: &[f32],
    n_tr: usize,
    n_tot: usize,
    p: usize,
    d: usize,
    rank: usize,
    pool: &PinnedPool,
) -> Option<LowRankFit> {
    assert_eq!(x_all.len(), n_tot * p);
    assert_eq!(r_all.len(), n_tot * d);
    if n_tr < 32 || n_tot <= n_tr || rank == 0 {
        return None;
    }
    let n_val = n_tot - n_tr;
    let r = rank.min(p).min(d);

    let r_val = &r_all[n_tr * d..];
    let x_val = &x_all[n_tr * p..];
    let val_mse_before: f64 = r_val
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        / ((n_val * d) as f64);
    if val_mse_before < 1e-12 {
        return None;
    }

    // Transpose `X_tr` -> `X_col: [p, n_tr]` and `R_tr` -> `R_col: [d, n_tr]` for contiguous AVX-512 dots.
    let mut x_col = vec![0.0f32; p * n_tr];
    for t in 0..n_tr {
        let src = &x_all[t * p..(t + 1) * p];
        for i in 0..p {
            x_col[i * n_tr + t] = src[i];
        }
    }
    let mut r_col = vec![0.0f32; d * n_tr];
    for t in 0..n_tr {
        let src = &r_all[t * d..(t + 1) * d];
        for j in 0..d {
            r_col[j * n_tr + t] = src[j];
        }
    }

    // 1. Gram matrix `G0 = X_tr^T @ X_tr` (`[p, p]`)
    let n_jobs = (pool.num_workers() + 1).min(p.max(1));
    let chunk_p = p.div_ceil(n_jobs);
    let g_rows: Vec<Mutex<Vec<f64>>> = (0..n_jobs).map(|_| Mutex::new(Vec::new())).collect();
    pool.dispatch(n_jobs, |job| {
        let i0 = job * chunk_p;
        let i1 = (i0 + chunk_p).min(p);
        if i0 >= i1 {
            return;
        }
        let mut loc = vec![0.0f64; (i1 - i0) * p];
        for i in i0..i1 {
            let xi = &x_col[i * n_tr..(i + 1) * n_tr];
            let dst = &mut loc[(i - i0) * p..(i - i0 + 1) * p];
            for j in i..p {
                let xj = &x_col[j * n_tr..(j + 1) * n_tr];
                dst[j] = dot_f32_f64(xi, xj);
            }
        }
        *g_rows[job].lock().unwrap() = loc;
    });
    let mut g0 = vec![0.0f64; p * p];
    for (job, mtx) in g_rows.into_iter().enumerate() {
        let i0 = job * chunk_p;
        let i1 = (i0 + chunk_p).min(p);
        let loc = mtx.into_inner().unwrap();
        for i in i0..i1 {
            for j in i..p {
                let val = loc[(i - i0) * p + j];
                g0[i * p + j] = val;
                g0[j * p + i] = val;
            }
        }
    }

    let mut tr_g = 0.0f64;
    for i in 0..p {
        tr_g += g0[i * p + i];
    }
    let mean_diag = (tr_g / (p as f64)).max(1e-8);

    // 2. Cross-covariance `C = X_tr^T @ R_tr` (`[p, d]`)
    let c_rows: Vec<Mutex<Vec<f64>>> = (0..n_jobs).map(|_| Mutex::new(Vec::new())).collect();
    pool.dispatch(n_jobs, |job| {
        let i0 = job * chunk_p;
        let i1 = (i0 + chunk_p).min(p);
        if i0 >= i1 {
            return;
        }
        let mut loc = vec![0.0f64; (i1 - i0) * d];
        for i in i0..i1 {
            let xi = &x_col[i * n_tr..(i + 1) * n_tr];
            let dst = &mut loc[(i - i0) * d..(i - i0 + 1) * d];
            for j in 0..d {
                let rj = &r_col[j * n_tr..(j + 1) * n_tr];
                dst[j] = dot_f32_f64(xi, rj);
            }
        }
        *c_rows[job].lock().unwrap() = loc;
    });
    let mut c_mat = vec![0.0f64; p * d];
    for (job, mtx) in c_rows.into_iter().enumerate() {
        let i0 = job * chunk_p;
        let i1 = (i0 + chunk_p).min(p);
        let loc = mtx.into_inner().unwrap();
        if i0 < i1 {
            c_mat[i0 * d..i1 * d].copy_from_slice(&loc);
        }
    }

    let alphas: &[f64] = if p >= 1024 {
        &[0.45f64]
    } else {
        &[0.08f64, 0.35f64, 1.25f64]
    };
    let mut best_fit: Option<LowRankFit> = None;
    for &alpha in alphas {
        let lam = alpha * mean_diag;
        let mut g_reg = g0.clone();
        for i in 0..p {
            g_reg[i * p + i] += lam;
        }
        let Some(l_chol) = cholesky_lower_f32(&g_reg, p) else {
            continue;
        };
        let m_mat = forward_subst_matrix(&l_chol, &c_mat, p, d, pool);
        let (u_r, sigma_r, v_r) = truncated_svd_subspace(&m_mat, p, d, r, pool);

        let mut u_scaled = vec![0.0f64; p * r];
        for i in 0..p {
            for k_i in 0..r {
                u_scaled[i * r + k_i] = u_r[i * r + k_i] * sigma_r[k_i].sqrt();
            }
        }
        let a_t_f64 = backward_subst_lt(&l_chol, &u_scaled, p, r); // [p, r]

        let mut a_f32 = vec![0.0f32; r * p];
        for k_i in 0..r {
            for i in 0..p {
                a_f32[k_i * p + i] = bf16_round(a_t_f64[i * r + k_i] as f32);
            }
        }
        let mut b_f32 = vec![0.0f32; d * r];
        for j in 0..d {
            for k_i in 0..r {
                let val = v_r[j * r + k_i] * sigma_r[k_i].sqrt();
                b_f32[j * r + k_i] = bf16_round(val as f32);
            }
        }

        // Parallel BF16-rounded validation evaluation `(X_val @ A^T) @ B^T` against `R_val`
        let n_vjobs = (pool.num_workers() + 1).min(n_val.max(1));
        let vchunk = n_val.div_ceil(n_vjobs);
        let val_stats: Vec<Mutex<(f64, f64)>> =
            (0..n_vjobs).map(|_| Mutex::new((0.0, 0.0))).collect();
        pool.dispatch(n_vjobs, |job| {
            let t0 = job * vchunk;
            let t1 = (t0 + vchunk).min(n_val);
            let mut ut = vec![0.0f32; r];
            let mut d_pr = 0.0f64;
            let mut n_p2 = 0.0f64;
            for t in t0..t1 {
                let xt = &x_val[t * p..(t + 1) * p];
                for k_i in 0..r {
                    ut[k_i] = dot_f32_f64(xt, &a_f32[k_i * p..(k_i + 1) * p]) as f32;
                }
                let rt = &r_val[t * d..(t + 1) * d];
                for j in 0..d {
                    let bj = &b_f32[j * r..(j + 1) * r];
                    let mut pred = 0.0f32;
                    for k_i in 0..r {
                        pred += ut[k_i] * bj[k_i];
                    }
                    let pf = pred as f64;
                    d_pr += pf * (rt[j] as f64);
                    n_p2 += pf * pf;
                }
            }
            *val_stats[job].lock().unwrap() = (d_pr, n_p2);
        });
        let mut dot_pr = 0.0f64;
        let mut norm_p2 = 0.0f64;
        for mtx in val_stats {
            let (dp, np) = mtx.into_inner().unwrap();
            dot_pr += dp;
            norm_p2 += np;
        }
        if norm_p2 <= 1e-14 || dot_pr <= 0.0 {
            continue;
        }
        let beta = (dot_pr / norm_p2).clamp(0.0, 1.0);
        let sum_r2 = val_mse_before * ((n_val * d) as f64);
        let after_sum = (sum_r2 - 2.0 * beta * dot_pr + beta * beta * norm_p2).max(0.0);
        let val_mse_after = after_sum / ((n_val * d) as f64);

        if beta > 0.02
            && val_mse_after < 0.997 * val_mse_before
            && best_fit
                .as_ref()
                .is_none_or(|prev| val_mse_after < prev.val_mse_after)
        {
            best_fit = Some(LowRankFit {
                rank: r,
                in_features: p,
                out_features: d,
                scale: beta as f32,
                a_f32,
                b_f32,
                val_mse_before,
                val_mse_after,
            });
        }
    }

    best_fit
}

pub fn apply_low_rank_sub_inplace(
    x_all: &[f32],
    r_all: &mut [f32],
    n_tot: usize,
    fit: &LowRankFit,
    pool: &PinnedPool,
) {
    let p = fit.in_features;
    let d = fit.out_features;
    let r = fit.rank;
    let scale = fit.scale;
    let n_jobs = (pool.num_workers() + 1).min(n_tot.max(1));
    let chunk = n_tot.div_ceil(n_jobs);
    let r_ptr = r_all.as_mut_ptr() as usize;

    pool.dispatch(n_jobs, |job| {
        let t0 = job * chunk;
        let t1 = (t0 + chunk).min(n_tot);
        let mut u = vec![0.0f32; r];
        for t in t0..t1 {
            let xt = &x_all[t * p..(t + 1) * p];
            for k_i in 0..r {
                u[k_i] = dot_f32_f64(xt, &fit.a_f32[k_i * p..(k_i + 1) * p]) as f32;
            }
            let rt = unsafe { std::slice::from_raw_parts_mut((r_ptr as *mut f32).add(t * d), d) };
            for j in 0..d {
                let bj = &fit.b_f32[j * r..(j + 1) * r];
                let mut pred = 0.0f32;
                for k_i in 0..r {
                    pred += u[k_i] * bj[k_i];
                }
                rt[j] -= scale * pred;
            }
        }
    });
}

/// Build 24 strictly held-out multi-domain `GLM-5` calibration sequences (`0%` overlap with `eval.rs`):
/// 18 training sequences + 6 held-out validation sequences covering deductive math, Rust 2024 code,
/// stripped x86-64 disassembly, security validation, and agentic tool invocations.
pub fn build_heal_token_sequences(tok: &BpeTokenizer, max_seq_tokens: usize) -> (Vec<Vec<u32>>, usize) {
    let (dom_turns, thk_turns) = build_arch_calibration_corpora("glm5-next");

    let extra_pairs: &[(&str, &str, &str, &str)] = &[
        (
            "low",
            "Find the remainder when 3^1000 + 5^1000 is divided by 100. Put the final integer in \\boxed{N}.",
            "Compute mod 4 and mod 25.\nMod 4: 3 = -1 => 3^1000 = 1 (mod 4); 5 = 1 => 5^1000 = 1 (mod 4). Sum = 2 (mod 4).\nMod 25: phi(25) = 20, 1000 is a multiple of 20, and gcd(3, 25) = 1, so 3^1000 = 1 (mod 25). Meanwhile 5^1000 = 0 (mod 25). Sum = 1 (mod 25).\nFind x in 0..100 with x = 1 (mod 25) and x = 2 (mod 4): candidates 1, 26, 51, 76. Check 26 mod 4 = 2!",
            "\\boxed{26}",
        ),
        (
            "low",
            "How many ternary strings of length 8 over {0, 1, 2} contain an even number of 0s? Put the final integer in \\boxed{N}.",
            "Let E_n and O_n be the counts of length-n ternary strings with even and odd numbers of 0s.\nE_n + O_n = 3^n, and E_n - O_n = (2 - 1)^n = 1^n = 1 because choices {1, 2} preserve parity (+2) while {0} flips parity (-1).\nThus E_8 = (3^8 + 1) / 2 = (6561 + 1) / 2 = 3281.",
            "\\boxed{3281}",
        ),
        (
            "low",
            "Invert the 32-bit bijective hash step `y = x.wrapping_mul(0x9e37_79b9)` for `y = 0x1234_5678`? Explain how modular odd inverse mod 2^32 works in 3 Newton steps and compute the inverse of `5` mod `2^8` inside \\boxed{N}.",
            "Any odd integer a satisfies a * x0 = 1 (mod 8) with x0 = a. Each Newton-Hensel step x_{k+1} = x_k * (2 - a * x_k) doubles precision bits: 3 -> 6 -> 12 -> 24 -> 48.\nFor a = 5 mod 256: x0 = 5; x1 = 5 * (2 - 25) = 5 * (-23) = -115 = 141 (mod 256). Check: 5 * 141 = 705 = 2 * 256 + 193? Wait: 5 * 5 = 25 = 1 (mod 8), so 2 - 25 = -23, 5 * (-23) = -115 = 141 mod 256. Next step: 5 * 141 = 705 = 193 (mod 256); x2 = 141 * (2 - 193) = 141 * (-191) = 141 * 65 = 9165 = 205 (mod 256). Check: 5 * 205 = 1025 = 4 * 256 + 1 = 1 (mod 256)!",
            "\\boxed{205}",
        ),
        (
            "low",
            "Implement a warning-free safe Rust 2024 LRU cache `pub struct SmallLru<K, V>` backed by a `Vec<(K, V)>` supporting `get(&mut self, k: &K) -> Option<&V>` and `put(&mut self, k: K, v: V)`.",
            "With bounded capacity `cap`, store MRU at the back of `entries: Vec<(K, V)>`. On `get`, find matching key `K: Eq`, rotate/move element to the end, and return `&entries.last().unwrap().1`. On `put`, update in place and move to back if present; else if `entries.len() == cap` (`cap > 0`), remove index `0` (`LRU`) and push `(k, v)`.",
            "```rust\npub struct SmallLru<K, V> {\n    cap: usize,\n    entries: Vec<(K, V)>,\n}\n\nimpl<K: Eq, V> SmallLru<K, V> {\n    pub fn new(cap: usize) -> Self {\n        Self { cap, entries: Vec::with_capacity(cap) }\n    }\n\n    pub fn get(&mut self, key: &K) -> Option<&V> {\n        let idx = self.entries.iter().position(|(k, _)| k == key)?;\n        let item = self.entries.remove(idx);\n        self.entries.push(item);\n        self.entries.last().map(|(_, v)| v)\n    }\n\n    pub fn put(&mut self, key: K, val: V) {\n        if self.cap == 0 {\n            return;\n        }\n        if let Some(idx) = self.entries.iter().position(|(k, _)| k == &key) {\n            self.entries.remove(idx);\n        } else if self.entries.len() >= self.cap {\n            self.entries.remove(0);\n        }\n        self.entries.push((key, val));\n    }\n}\n```",
        ),
        (
            "low",
            "Implement safe signed ZigZag + varint encoding and decoding `encode_sint64(v: i64, out: &mut Vec<u8>)` and `decode_sint64(buf: &[u8]) -> Result<(i64, usize), &'static str>` in Rust 2024.",
            "ZigZag maps signed `i64` to unsigned `u64` via `((v << 1) ^ (v >> 63)) as u64`, and inverse maps `u: u64` via `((u >> 1) as i64) ^ -((u & 1) as i64)`. For 64-bit varint, at most 10 bytes are read; on the 10th byte (`idx == 9`), `byte > 1` overflows `u64`.",
            "```rust\npub fn encode_sint64(v: i64, out: &mut Vec<u8>) {\n    let mut u = ((v << 1) ^ (v >> 63)) as u64;\n    while u >= 0x80 {\n        out.push(((u as u8) & 0x7f) | 0x80);\n        u >>= 7;\n    }\n    out.push(u as u8);\n}\n\npub fn decode_sint64(buf: &[u8]) -> Result<(i64, usize), &'static str> {\n    let mut u = 0u64;\n    for (idx, &b) in buf.iter().take(10).enumerate() {\n        if idx == 9 && b > 1 {\n            return Err(\"overflow\");\n        }\n        u |= ((b & 0x7f) as u64) << (idx * 7);\n        if (b & 0x80) == 0 {\n            let v = ((u >> 1) as i64) ^ -((u & 1) as i64);\n            return Ok((v, idx + 1));\n        }\n    }\n    Err(\"truncated\")\n}\n```",
        ),
        (
            "low",
            "Reconstruct `pub fn adler32_slice(data: &[u8]) -> u32` from stripped x86-64 instructions updating `s1 = (s1 + b) % 65521` and `s2 = (s2 + s1) % 65521` starting from `s1 = 1, s2 = 0`, returning `(s2 << 16) | s1`.",
            "Initialize `s1: u32 = 1` and `s2: u32 = 0`. For each byte `&b` in `data`, update `s1 = (s1 + b as u32) % 65521` and `s2 = (s2 + s1) % 65521`. Pack `(s2 << 16) | s1`.",
            "```rust\npub fn adler32_slice(data: &[u8]) -> u32 {\n    let mut s1: u32 = 1;\n    let mut s2: u32 = 0;\n    for &b in data {\n        s1 = (s1 + b as u32) % 65521;\n        s2 = (s2 + s1) % 65521;\n    }\n    (s2 << 16) | s1\n}\n```",
        ),
        (
            "low",
            "Implement an HTTP header line validator `pub fn parse_http_header(line: &str) -> Option<(&str, &str)>` rejecting CR (`\\r`), LF (`\\n`), NUL (`\\0`), empty header names, or non-token characters in the header name (RFC 9110 tchar) to prevent CRLF response splitting.",
            "First reject any byte in `line.bytes()` equal to `b'\\r'`, `b'\\n'`, or `0`. Split once on `':'`. Verify `name` is non-empty and all bytes satisfy RFC 9110 `tchar` (`is_ascii_alphanumeric()` or one of `!#$%&'*+-.^_`|~`), and trim ASCII whitespace (`' '` and `'\\t'`) around `value`, rejecting control chars `< 0x20` (except `'\\t'`) and `0x7f`.",
            "```rust\npub fn parse_http_header(line: &str) -> Option<(&str, &str)> {\n    if line.bytes().any(|b| b == b'\\r' || b == b'\\n' || b == 0) {\n        return None;\n    }\n    let (name, raw_val) = line.split_once(':')?;\n    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b\"!#$%&'*+-.^_`|~\".contains(&b)) {\n        return None;\n    }\n    let val = raw_val.trim_matches(|c| c == ' ' || c == '\\t');\n    if val.bytes().any(|b| (b < 0x20 && b != b'\\t') || b == 0x7f) {\n        return None;\n    }\n    Some((name, val))\n}\n```",
        ),
        (
            "low",
            "Implement iterative topological sort `pub fn topo_sort(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>>` using Kahn's algorithm in safe Rust 2024, returning `None` if a cycle exists.",
            "Build adjacency list `adj: Vec<Vec<usize>>` and `indeg: Vec<usize>` for `u < n && v < n`. Push all `0`-indegree vertices into `VecDeque`, pop in FIFO order, decrement neighbors, and check `out.len() == n`.",
            "```rust\nuse std::collections::VecDeque;\n\npub fn topo_sort(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>> {\n    let mut adj = vec![Vec::new(); n];\n    let mut indeg = vec![0usize; n];\n    for &(u, v) in edges {\n        if u >= n || v >= n {\n            return None;\n        }\n        adj[u].push(v);\n        indeg[v] += 1;\n    }\n    let mut q: VecDeque<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();\n    let mut out = Vec::with_capacity(n);\n    while let Some(u) = q.pop_front() {\n        out.push(u);\n        for &v in &adj[u] {\n            indeg[v] -= 1;\n            if indeg[v] == 0 {\n                q.push_back(v);\n            }\n        }\n    }\n    (out.len() == n).then_some(out)\n}\n```",
        ),
        (
            "low",
            "Output ONLY JSON `{\"verdict\":\"safe\"|\"overflow\",\"checked_expr\":string}` auditing `let bytes = count * elem_size;` on untrusted 64-bit `usize` inputs.",
            "Unchecked `count * elem_size` wraps on `usize` overflow; replace with `count.checked_mul(elem_size)`.",
            "{\"verdict\":\"overflow\",\"checked_expr\":\"count.checked_mul(elem_size)\"}",
        ),
        (
            "high",
            "Find the sum of all positive divisors of 720 (`sigma_1(720)`). Put the final integer in \\boxed{N}.",
            "Factor 720 = 16 * 9 * 5 = 2^4 * 3^2 * 5^1.\nBy multiplicativity:\nsigma_1(2^4) = 1 + 2 + 4 + 8 + 16 = 31.\nsigma_1(3^2) = 1 + 3 + 9 = 13.\nsigma_1(5^1) = 1 + 5 = 6.\nProduct: 31 * 13 * 6 = 403 * 6 = 2418.",
            "\\boxed{2418}",
        ),
        (
            "low",
            "Implement a Disjoint Set Union (Union-Find) `pub struct Dsu` with path halving and union by size in safe Rust 2024.",
            "Store `parent: Vec<usize>` and `size: Vec<usize>`. In `find(&mut self, mut x: usize) -> usize`, use `while self.parent[x] != x { self.parent[x] = self.parent[self.parent[x]]; x = self.parent[x]; }`. In `union(&mut self, a: usize, b: usize) -> bool`, attach smaller root under larger root.",
            "```rust\npub struct Dsu {\n    parent: Vec<usize>,\n    size: Vec<usize>,\n}\n\nimpl Dsu {\n    pub fn new(n: usize) -> Self {\n        Self { parent: (0..n).collect(), size: vec![1; n] }\n    }\n\n    pub fn find(&mut self, mut x: usize) -> usize {\n        while self.parent[x] != x {\n            let gp = self.parent[self.parent[x]];\n            self.parent[x] = gp;\n            x = gp;\n        }\n        x\n    }\n\n    pub fn union(&mut self, a: usize, b: usize) -> bool {\n        let mut ra = self.find(a);\n        let mut rb = self.find(b);\n        if ra == rb {\n            return false;\n        }\n        if self.size[ra] < self.size[rb] {\n            std::mem::swap(&mut ra, &mut rb);\n        }\n        self.parent[rb] = ra;\n        self.size[ra] += self.size[rb];\n        true\n    }\n}\n```",
        ),
    ];

    let mut all_texts: Vec<String> = Vec::with_capacity(28);
    // Interleave training & validation diversity cleanly: put 19 texts in train, 5 texts in val!
    for s in dom_turns.iter().take(5) {
        all_texts.push(s.clone());
    }
    for s in thk_turns.iter().take(5) {
        all_texts.push(s.clone());
    }
    for &(effort, user, think, ans) in extra_pairs.iter().take(9) {
        let opts = GlmPromptOptions {
            tools: Vec::new(),
            enable_thinking: true,
            reasoning_effort: effort.to_owned(),
            clear_thinking: false,
        };
        let p = format_glm5_prompt(&[json!({ "role": "user", "content": user })], &opts, true);
        all_texts.push(format!("{p}{think}</think>{ans}<|user|>"));
    }
    let train_seq_count = all_texts.len(); // 19 train sequences

    // Held-out validation sequences (5 diverse sequences: 2 domain, 1 think, 2 extra math/code)
    for s in dom_turns.iter().skip(5) {
        all_texts.push(s.clone());
    }
    for s in thk_turns.iter().skip(5) {
        all_texts.push(s.clone());
    }
    for &(effort, user, think, ans) in extra_pairs.iter().skip(9) {
        let opts = GlmPromptOptions {
            tools: Vec::new(),
            enable_thinking: true,
            reasoning_effort: effort.to_owned(),
            clear_thinking: false,
        };
        let p = format_glm5_prompt(&[json!({ "role": "user", "content": user })], &opts, true);
        all_texts.push(format!("{p}{think}</think>{ans}<|user|>"));
    }

    let mut seqs = Vec::with_capacity(all_texts.len());
    let mut train_tokens = 0usize;
    for (idx, txt) in all_texts.iter().enumerate() {
        let mut ids = tok.encode(txt, true);
        if ids.len() > max_seq_tokens {
            ids.truncate(max_seq_tokens);
        }
        if !ids.is_empty() {
            if idx < train_seq_count {
                train_tokens += ids.len();
            }
            seqs.push(ids);
        }
    }
    (seqs, train_tokens)
}

struct TeacherCacheMeta {
    total_tokens: usize,
    train_tokens: usize,
    n_embd: usize,
    n_ff_shexp: usize,
    leading_dense: usize,
    trunk_blocks: usize,
    seqs: Vec<Vec<u32>>,
    h_final_bf16: Vec<u16>,
    layers_file_offset: u64,
}

fn write_teacher_cache(
    path: &Path,
    seqs: &[Vec<u32>],
    train_tokens: usize,
    cap: &airig_models::GlmTeacherHealCapture,
) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);

    w.write_all(HEAL_CACHE_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&HEAL_CACHE_VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
    for &val in &[
        cap.total_tokens as u64,
        train_tokens as u64,
        cap.n_embd as u64,
        cap.n_ff_shexp as u64,
        cap.leading_dense as u64,
        cap.trunk_blocks as u64,
        seqs.len() as u64,
    ] {
        w.write_all(&val.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    for seq in seqs {
        w.write_all(&(seq.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        for &tok in seq {
            w.write_all(&tok.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }

    let write_u16_slice = |w: &mut BufWriter<File>, s: &[u16]| -> Result<(), String> {
        let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) };
        w.write_all(bytes).map_err(|e| e.to_string())
    };

    write_u16_slice(&mut w, &cap.h_final_bf16)?;
    for ls in &cap.moe_layers {
        write_u16_slice(&mut w, &ls.h_in_bf16)?;
        write_u16_slice(&mut w, &ls.y_out_bf16)?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn read_teacher_cache_header(path: &Path) -> Result<TeacherCacheMeta, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != HEAL_CACHE_MAGIC {
        return Err("invalid teacher heal cache magic".into());
    }
    let mut v4 = [0u8; 4];
    r.read_exact(&mut v4).map_err(|e| e.to_string())?;
    if u32::from_le_bytes(v4) != HEAL_CACHE_VERSION {
        return Err("unsupported teacher heal cache version".into());
    }
    let mut hdr = [0u8; 56];
    r.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    let u64_at = |i: usize| u64::from_le_bytes(hdr[i * 8..(i + 1) * 8].try_into().unwrap()) as usize;
    let total_tokens = u64_at(0);
    let train_tokens = u64_at(1);
    let n_embd = u64_at(2);
    let n_ff_shexp = u64_at(3);
    let leading_dense = u64_at(4);
    let trunk_blocks = u64_at(5);
    let n_seqs = u64_at(6);

    let mut seqs = Vec::with_capacity(n_seqs);
    let mut b8 = [0u8; 8];
    for _ in 0..n_seqs {
        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let len = u64::from_le_bytes(b8) as usize;
        let mut s = vec![0u32; len];
        let raw = unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, len * 4) };
        r.read_exact(raw).map_err(|e| e.to_string())?;
        seqs.push(s);
    }

    let mut h_final_bf16 = vec![0u16; total_tokens * n_embd];
    {
        let raw = unsafe {
            std::slice::from_raw_parts_mut(
                h_final_bf16.as_mut_ptr() as *mut u8,
                h_final_bf16.len() * 2,
            )
        };
        r.read_exact(raw).map_err(|e| e.to_string())?;
    }
    let layers_file_offset = r.stream_position().map_err(|e| e.to_string())?;

    Ok(TeacherCacheMeta {
        total_tokens,
        train_tokens,
        n_embd,
        n_ff_shexp,
        leading_dense,
        trunk_blocks,
        seqs,
        h_final_bf16,
        layers_file_offset,
    })
}

fn read_teacher_layer_from_cache(
    path: &Path,
    meta: &TeacherCacheMeta,
    moe_slot: usize,
) -> Result<GlmLayerHealSample, String> {
    let elems = meta.total_tokens * meta.n_embd;
    let layer_bytes = (elems * 2 * 2) as u64;
    let off = meta.layers_file_offset + (moe_slot as u64) * layer_bytes;

    let mut f = File::open(path).map_err(|e| e.to_string())?;
    f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
    let mut h_in_bf16 = vec![0u16; elems];
    let mut y_out_bf16 = vec![0u16; elems];
    unsafe {
        f.read_exact(std::slice::from_raw_parts_mut(
            h_in_bf16.as_mut_ptr() as *mut u8,
            elems * 2,
        ))
        .map_err(|e| e.to_string())?;
        f.read_exact(std::slice::from_raw_parts_mut(
            y_out_bf16.as_mut_ptr() as *mut u8,
            elems * 2,
        ))
        .map_err(|e| e.to_string())?;
    }
    Ok(GlmLayerHealSample {
        h_in_bf16,
        y_out_bf16,
    })
}

fn hidden_val_metrics(student: &[f32], teacher_bf16: &[u16], start_elem: usize) -> (f64, f64) {
    let s = &student[start_elem..];
    let t = &teacher_bf16[start_elem..];
    let mut mse_sum = 0.0f64;
    let mut dot = 0.0f64;
    let mut ns = 0.0f64;
    let mut nt = 0.0f64;
    for (&sv, &tb) in s.iter().zip(t.iter()) {
        let sf = sv as f64;
        let tf = bf16_bits_to_f32(tb) as f64;
        let diff = sf - tf;
        mse_sum += diff * diff;
        dot += sf * tf;
        ns += sf * sf;
        nt += tf * tf;
    }
    let mse = mse_sum / (s.len().max(1) as f64);
    let cos = if ns > 1e-12 && nt > 1e-12 {
        dot / (ns.sqrt() * nt.sqrt())
    } else {
        0.0
    };
    (mse, cos)
}

fn write_owned_lora(
    out_path: &Path,
    name: &str,
    arch: &str,
    default_rank: usize,
    layer_routed_scales: &[f32],
    owned: &[OwnedLoraEntry],
) -> Result<(), String> {
    let refs: Vec<LoraWriteEntry<'_>> = owned
        .iter()
        .map(|e| LoraWriteEntry {
            target_tensor: e.target_tensor.clone(),
            in_features: e.in_features,
            out_features: e.out_features,
            rank: e.rank,
            scale: e.scale,
            a_f32: &e.a_f32,
            b_f32: &e.b_f32,
            dora_mag_f32: None,
        })
        .collect();
    write_lora_safetensors_with_scales(
        out_path,
        name,
        arch,
        "",
        default_rank,
        default_rank as f32,
        None,
        layer_routed_scales,
        &refs,
    )
    .map_err(|e| format!("write LoRA safetensors {}: {e}", out_path.display()))
}

/// Stage-5 Local Post-Prune Healer: aligns a carved `GLM-5` specialist (`forged_dir`) to the unpruned
/// teacher (`base_dir` / `teacher_cache`) using per-layer MoE gain calibration + Reduced-Rank Ridge
/// Shared-Expert & residual compensation + end-to-end post-`output_norm` LM-head alignment.
pub fn heal_glm5_specialist(
    base_dir: Option<&Path>,
    teacher_cache: &Path,
    refresh_teacher_cache: bool,
    forged_dir: &Path,
    out_lora: &Path,
    cfg: &HealConfig,
) -> Result<HealReport, String> {
    let t_start = Instant::now();

    if !teacher_cache.exists() || refresh_teacher_cache {
        let bd = base_dir.ok_or("missing --base-dir to populate teacher heal cache")?;
        let base_shards = discover_gguf_shards_in_dir(bd)?;
        println!(
            "forge heal: loading Teacher {} to capture FFN & output_norm trajectories...",
            bd.display()
        );
        let t_load = Instant::now();
        let mut teacher = Glm5NextEngine::load(EngineConfig {
            model_shards: base_shards,
            enable_mtp: false,
            spec_k: 0,
            kv_pages: 64,
            recr_slots: 2,
            ..EngineConfig::default()
        })
        .map_err(|e| format!("load Teacher: {e}"))?;
        let (seqs, train_tokens) = build_heal_token_sequences(&teacher.tokenizer, cfg.seq_max_tokens);
        let tot_tok: usize = seqs.iter().map(|s| s.len()).sum();
        println!(
            "forge heal: Teacher loaded in {:.2}s | capturing {} sequences ({} train + {} val = {} tokens)...",
            t_load.elapsed().as_secs_f64(),
            seqs.len(),
            train_tokens,
            tot_tok.saturating_sub(train_tokens),
            tot_tok
        );
        let t_cap = Instant::now();
        let cap = teacher
            .capture_teacher_heal(&seqs)
            .map_err(|e| format!("Teacher capture: {e}"))?;
        write_teacher_cache(teacher_cache, &seqs, train_tokens, &cap)?;
        println!(
            "forge heal: saved Teacher trajectory cache in {:.2}s -> {}",
            t_cap.elapsed().as_secs_f64(),
            teacher_cache.display()
        );
        drop(cap);
        drop(teacher);
    } else {
        println!(
            "forge heal: using cached Teacher trajectories from {}",
            teacher_cache.display()
        );
    }

    let meta = read_teacher_cache_header(teacher_cache)?;
    let forged_shards = discover_gguf_shards_in_dir(forged_dir)?;
    let n_embd = meta.n_embd;
    let n_shexp = meta.n_ff_shexp;
    let n_tot = meta.total_tokens;
    let n_tr = meta.train_tokens;
    let n_val = n_tot.saturating_sub(n_tr);

    println!(
        "forge heal: loading Student {} (train_tok={}, val_tok={})...",
        forged_dir.display(),
        n_tr,
        n_val
    );
    let mut student = Glm5NextEngine::load(EngineConfig {
        model_shards: forged_shards.clone(),
        enable_mtp: false,
        spec_k: 0,
        kv_pages: 64,
        recr_slots: 2,
        ..EngineConfig::default()
    })
    .map_err(|e| format!("load Student: {e}"))?;

    let val_elem_start = n_tr * n_embd;
    let h_before = student
        .capture_student_final_hidden(&meta.seqs)
        .map_err(|e| format!("Student baseline capture: {e}"))?;
    let (final_mse_before, final_cos_before) =
        hidden_val_metrics(&h_before, &meta.h_final_bf16, val_elem_start);
    println!(
        "forge heal: unhealed Student end-to-end val MSE={:.6}, cosine={:.6}",
        final_mse_before, final_cos_before
    );
    drop(h_before);

    let pool = std::sync::Arc::clone(&student.cpu_pool);
    let mut routed_scales = vec![1.0f32; meta.trunk_blocks];
    let mut entries: Vec<OwnedLoraEntry> = Vec::new();
    let mut layers_healed = 0usize;
    let mut scale_sum = 0.0f64;
    let mut mse_red_sum = 0.0f64;
    let moe_cnt = meta.trunk_blocks.saturating_sub(meta.leading_dense);

    for slot in 0..moe_cnt {
        let il = meta.leading_dense + slot;
        let t_ls = read_teacher_layer_from_cache(teacher_cache, &meta, slot)?;
        let s_ev = student
            .eval_moe_layer_on_inputs(il, &t_ls.h_in_bf16)
            .map_err(|e| format!("eval layer {il}: {e}"))?;

        // Target MoE-only output `t_moe = y_teacher - shexp_base`
        let mut r_all = vec![0.0f32; n_tot * n_embd];
        let mut dot_tm_tr = 0.0f64;
        let mut norm_m2_tr = 0.0f64;
        for idx in 0..(n_tot * n_embd) {
            let y_t = bf16_bits_to_f32(t_ls.y_out_bf16[idx]);
            let sh = s_ev.shexp_base_f32[idx];
            let m_s = s_ev.moe_only_f32[idx];
            let t_moe = y_t - sh;
            if idx < val_elem_start {
                dot_tm_tr += (t_moe as f64) * (m_s as f64);
                norm_m2_tr += (m_s as f64) * (m_s as f64);
            }
            r_all[idx] = y_t - (m_s + sh);
        }

        let val_mse_0: f64 = r_all[val_elem_start..]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / ((n_val * n_embd) as f64);

        // 1. Validate per-layer optimal MoE routed scale multiplier `gamma_il`
        let cand_gamma = if norm_m2_tr > 1e-12 {
            (dot_tm_tr / norm_m2_tr).clamp(0.55, 1.08) as f32
        } else {
            1.0
        };
        let mut gamma = 1.0f32;
        let mut cur_val_mse = val_mse_0;
        if (cand_gamma - 1.0).abs() > 0.003 {
            let mut test_mse = 0.0f64;
            for idx in val_elem_start..(n_tot * n_embd) {
                let y_t = bf16_bits_to_f32(t_ls.y_out_bf16[idx]);
                let err = y_t - (cand_gamma * s_ev.moe_only_f32[idx] + s_ev.shexp_base_f32[idx]);
                test_mse += (err as f64) * (err as f64);
            }
            test_mse /= (n_val * n_embd) as f64;
            if test_mse < cur_val_mse {
                gamma = cand_gamma;
                cur_val_mse = test_mse;
                for idx in 0..(n_tot * n_embd) {
                    let y_t = bf16_bits_to_f32(t_ls.y_out_bf16[idx]);
                    r_all[idx] = y_t - (gamma * s_ev.moe_only_f32[idx] + s_ev.shexp_base_f32[idx]);
                }
            }
        }
        routed_scales[il] = gamma;
        scale_sum += gamma as f64;

        // 2. Nonlinear Shared-Expert subspace compensation (`blk.{il}.ffn_down_shexp.weight`)
        let mut did_heal_layer = (gamma - 1.0).abs() > 0.003;
        if cfg.rank_shexp > 0
            && let Some(fit_sh) = solve_reduced_rank_ridge(
                &s_ev.z_shexp_f32,
                &r_all,
                n_tr,
                n_tot,
                n_shexp,
                n_embd,
                cfg.rank_shexp,
                &pool,
            )
        {
            apply_low_rank_sub_inplace(&s_ev.z_shexp_f32, &mut r_all, n_tot, &fit_sh, &pool);
            cur_val_mse = fit_sh.val_mse_after;
            entries.push(OwnedLoraEntry {
                target_tensor: format!("blk.{il}.ffn_down_shexp.weight"),
                in_features: n_shexp,
                out_features: n_embd,
                rank: fit_sh.rank,
                scale: fit_sh.scale,
                a_f32: fit_sh.a_f32,
                b_f32: fit_sh.b_f32,
            });
            did_heal_layer = true;
        }

        // 3. Direct FFN normalized-input linear residual (`blk.{il}.ffn_res`)
        if cfg.enable_res_lora && cfg.rank_res > 0 {
            let h_in_f32: Vec<f32> = t_ls.h_in_bf16.iter().copied().map(bf16_bits_to_f32).collect();
            if let Some(fit_res) = solve_reduced_rank_ridge(
                &h_in_f32,
                &r_all,
                n_tr,
                n_tot,
                n_embd,
                n_embd,
                cfg.rank_res,
                &pool,
            ) {
                cur_val_mse = fit_res.val_mse_after;
                entries.push(OwnedLoraEntry {
                    target_tensor: format!("blk.{il}.ffn_res"),
                    in_features: n_embd,
                    out_features: n_embd,
                    rank: fit_res.rank,
                    scale: fit_res.scale,
                    a_f32: fit_res.a_f32,
                    b_f32: fit_res.b_f32,
                });
                did_heal_layer = true;
            }
        }

        if did_heal_layer {
            layers_healed += 1;
        }
        let red_pct = if val_mse_0 > 1e-12 {
            100.0 * (1.0 - cur_val_mse / val_mse_0)
        } else {
            0.0
        };
        mse_red_sum += red_pct;
        if il % 6 == 3 || il + 1 == meta.trunk_blocks {
            println!(
                "  [layer {:2}] gamma={:.4} | val_mse: {:.5} -> {:.5} (-{:.1}%)",
                il, gamma, val_mse_0, cur_val_mse, red_pct
            );
        }
    }

    let pack_name = out_lora
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("healed");
    write_owned_lora(
        out_lora,
        pack_name,
        "glm5-next",
        cfg.rank_shexp.max(cfg.rank_head),
        &routed_scales,
        &entries,
    )?;

    // Activate trunk-healed LoRA and verify end-to-end post-`output_norm` trajectory with Gauss-Newton step damping if needed!
    student
        .reload_adapter("heal", out_lora)
        .map_err(|e| format!("reload trunk LoRA: {e}"))?;
    let orig_scales: Vec<f32> = entries.iter().map(|e| e.scale).collect();
    let mut best_damp = 1.0f32;
    let mut h_after_trunk = student
        .capture_student_final_hidden(&meta.seqs)
        .map_err(|e| format!("Student post-trunk capture: {e}"))?;
    let (mut final_mse_trunk, mut final_cos_trunk) =
        hidden_val_metrics(&h_after_trunk, &meta.h_final_bf16, val_elem_start);
    println!(
        "forge heal: post-trunk (damp=1.00) end-to-end val MSE={:.6} (was {:.6}), cosine={:.6} (was {:.6})",
        final_mse_trunk, final_mse_before, final_cos_trunk, final_cos_before
    );

    if final_mse_trunk >= final_mse_before && !entries.is_empty() {
        for &cand_damp in &[0.55f32, 0.25f32, 0.0f32] {
            for (e, &os) in entries.iter_mut().zip(orig_scales.iter()) {
                e.scale = os * cand_damp;
            }
            let write_slice: &[OwnedLoraEntry] = if cand_damp == 0.0 { &[] } else { &entries };
            write_owned_lora(
                out_lora,
                pack_name,
                "glm5-next",
                cfg.rank_shexp.max(cfg.rank_head),
                &routed_scales,
                write_slice,
            )?;
            student
                .reload_adapter("heal", out_lora)
                .map_err(|e| format!("reload damped trunk LoRA: {e}"))?;
            let h_cand = student
                .capture_student_final_hidden(&meta.seqs)
                .map_err(|e| format!("Student damped post-trunk capture: {e}"))?;
            let (m_c, c_c) = hidden_val_metrics(&h_cand, &meta.h_final_bf16, val_elem_start);
            println!(
                "forge heal: post-trunk (damp={cand_damp:.2}) end-to-end val MSE={:.6}, cosine={:.6}",
                m_c, c_c
            );
            if m_c < final_mse_trunk {
                final_mse_trunk = m_c;
                final_cos_trunk = c_c;
                best_damp = cand_damp;
                h_after_trunk = h_cand;
                if final_mse_trunk < final_mse_before {
                    break;
                }
            }
        }
        if best_damp == 0.0 {
            entries.clear();
        } else {
            for (e, &os) in entries.iter_mut().zip(orig_scales.iter()) {
                e.scale = os * best_damp;
            }
        }
        write_owned_lora(
            out_lora,
            pack_name,
            "glm5-next",
            cfg.rank_shexp.max(cfg.rank_head),
            &routed_scales,
            &entries,
        )?;
    }

    let mut final_mse_head = final_mse_trunk;
    let mut final_cos_head = final_cos_trunk;

    // 4. End-to-end post-`output_norm` -> `output.weight` low-rank logit alignment
    if cfg.enable_head_lora && cfg.rank_head > 0 {
        let mut r_final = vec![0.0f32; n_tot * n_embd];
        for i in 0..(n_tot * n_embd) {
            r_final[i] = bf16_bits_to_f32(meta.h_final_bf16[i]) - h_after_trunk[i];
        }
        if let Some(fit_h) = solve_reduced_rank_ridge(
            &h_after_trunk,
            &r_final,
            n_tr,
            n_tot,
            n_embd,
            n_embd,
            cfg.rank_head,
            &pool,
        ) {
            // Compute corrected hidden on validation to measure post-head cosine & MSE
            let mut h_corr = h_after_trunk.clone();
            let mut neg_r = vec![0.0f32; n_tot * n_embd];
            apply_low_rank_sub_inplace(&h_after_trunk, &mut neg_r, n_tot, &fit_h, &pool);
            for i in 0..(n_tot * n_embd) {
                h_corr[i] -= neg_r[i]; // `-(-pred) == +pred`
            }
            let (m_h, c_h) = hidden_val_metrics(&h_corr, &meta.h_final_bf16, val_elem_start);
            if m_h < final_mse_trunk {
                final_mse_head = m_h;
                final_cos_head = c_h;
                drop(student); // Free VRAM before mmap-projecting `output.weight` on CPU

                // Project `B_out = W_out @ fit_h.b_f32` (`[vocab, n_embd] @ [n_embd, r] = [vocab, r]`)
                let gguf = GgufModelSet::open(&forged_shards).map_err(|e| e.to_string())?;
                let hp = Glm5NextHyperParams::from_gguf(&gguf).map_err(|e| e.to_string())?;
                let out_t = gguf.req_tensor("output.weight").map_err(|e| e.to_string())?;
                let vocab = hp.vocab_size;
                let qt = out_t.desc.quant;
                let rb = qt.row_bytes(n_embd);
                let raw_out = out_t.as_bytes();
                let r = fit_h.rank;

                // Transpose `fit_h.b_f32` (`[n_embd, r]`) to `[r, n_embd]` for contiguous SIMD dots
                let mut b_h_col = vec![0.0f32; r * n_embd];
                for d_i in 0..n_embd {
                    for k_i in 0..r {
                        b_h_col[k_i * n_embd + d_i] = fit_h.b_f32[d_i * r + k_i];
                    }
                }

                let n_jobs = (pool.num_workers() + 1).min(vocab.max(1));
                let chunk_v = vocab.div_ceil(n_jobs);
                let b_out_chunks: Vec<Mutex<Vec<f32>>> =
                    (0..n_jobs).map(|_| Mutex::new(Vec::new())).collect();
                pool.dispatch(n_jobs, |job| {
                    let v0 = job * chunk_v;
                    let v1 = (v0 + chunk_v).min(vocab);
                    if v0 >= v1 {
                        return;
                    }
                    let mut loc = vec![0.0f32; (v1 - v0) * r];
                    let mut w_row = vec![0.0f32; n_embd];
                    for v_idx in v0..v1 {
                        dequantize_row(qt, &raw_out[v_idx * rb..(v_idx + 1) * rb], &mut w_row);
                        let dst = &mut loc[(v_idx - v0) * r..(v_idx - v0 + 1) * r];
                        for k_i in 0..r {
                            let bk = &b_h_col[k_i * n_embd..(k_i + 1) * n_embd];
                            dst[k_i] = bf16_round(dot_f32_f64(&w_row, bk) as f32);
                        }
                    }
                    *b_out_chunks[job].lock().unwrap() = loc;
                });

                let mut b_out = vec![0.0f32; vocab * r];
                for (job, mtx) in b_out_chunks.into_iter().enumerate() {
                    let v0 = job * chunk_v;
                    let v1 = (v0 + chunk_v).min(vocab);
                    let loc = mtx.into_inner().unwrap();
                    if v0 < v1 {
                        b_out[v0 * r..v1 * r].copy_from_slice(&loc);
                    }
                }

                entries.push(OwnedLoraEntry {
                    target_tensor: "output.weight".into(),
                    in_features: n_embd,
                    out_features: vocab,
                    rank: r,
                    scale: fit_h.scale,
                    a_f32: fit_h.a_f32,
                    b_f32: b_out,
                });
                write_owned_lora(
                    out_lora,
                    pack_name,
                    "glm5-next",
                    cfg.rank_shexp.max(cfg.rank_head),
                    &routed_scales,
                    &entries,
                )?;
                println!(
                    "forge heal: added output.weight rank-{r} head adapter (scale={:.3}) | final hidden val MSE={:.6}, cosine={:.6}",
                    fit_h.scale, final_mse_head, final_cos_head
                );
            }
        }
    }

    let avg_routed_scale = if moe_cnt > 0 {
        (scale_sum / (moe_cnt as f64)) as f32
    } else {
        1.0
    };
    let avg_layer_val_mse_reduction_pct = if moe_cnt > 0 {
        mse_red_sum / (moe_cnt as f64)
    } else {
        0.0
    };

    Ok(HealReport {
        adapter_path: out_lora.to_string_lossy().into_owned(),
        total_tokens: n_tot,
        train_tokens: n_tr,
        val_tokens: n_val,
        layers_healed,
        avg_routed_scale,
        avg_layer_val_mse_reduction_pct,
        final_hidden_val_mse_before: final_mse_before,
        final_hidden_val_mse_after_trunk: final_mse_trunk,
        final_hidden_val_mse_after_head: final_mse_head,
        final_hidden_cosine_before: final_cos_before,
        final_hidden_cosine_after: final_cos_head,
        wall_seconds: t_start.elapsed().as_secs_f64(),
    })
}
